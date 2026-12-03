// Copyright Contributors to the OpenVDB Project
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Config.h"
#if GSPLAT_BUILD_LOSSES
#    include "StageImageForRendering.h"
#    include "ImagePartition.h"

#    include <c10/cuda/CUDAException.h>
#    include <c10/cuda/CUDAGuard.h>
#    include <c10/cuda/CUDAStream.h>
#    include <c10/util/irange.h>

#    include <algorithm>
#    include <cstdint>
#    include <limits>
#    include <utility>
#    include <vector>

namespace gsplat
{
namespace
{
    void checkImage(const at::Tensor &image, c10::Device device)
    {
        TORCH_CHECK_VALUE(
            image.is_cpu() || image.device().type() == device.type(),
            "Image copy requires a CPU source or a source on the destination backend"
        );
        TORCH_CHECK_VALUE(
            image.layout() == at::kStrided && image.dim() == 4 && image.is_contiguous(),
            "Image copy expects contiguous NCHW storage"
        );
        TORCH_CHECK_VALUE(!image.requires_grad(), "Image copy does not support source gradients");
        TORCH_CHECK_VALUE(image.numel(), "Image copy requires nonempty image batches");
        TORCH_CHECK_VALUE(image.numel() <= std::numeric_limits<int>::max(), "Image copy batch is too large");
        for(const auto size: image.sizes())
        {
            TORCH_CHECK_VALUE(
                size <= std::numeric_limits<int>::max() - kImageBlockHeight, "Image copy dimension is too large"
            );
        }
    }

    // Byte offsets and sizes of this GPU's rows in contiguous NCHW storage.
    std::vector<std::pair<size_t, size_t>> imageCopyRanges(const at::Tensor &image, ImageBlockChunk tiles)
    {
        std::vector<std::pair<size_t, size_t>> ranges;
        if(!tiles.tileRowCount)
        {
            return ranges;
        }
        const size_t C = image.size(1), H = image.size(2), W = image.size(3);
        const size_t rowsPerImage = (H + kImageBlockHeight - 1) / kImageBlockHeight;
        const size_t rowEnd       = tiles.tileRowOffset + tiles.tileRowCount;
        const size_t scalarSize   = image.element_size();
        const size_t firstBatch   = tiles.tileRowOffset / rowsPerImage;
        const size_t lastBatch    = (rowEnd - 1) / rowsPerImage;
        for(size_t batch = firstBatch; batch <= lastBatch; ++batch)
        {
            const size_t batchOffset = batch * rowsPerImage;
            const size_t firstRow    = (std::max(tiles.tileRowOffset, batchOffset) - batchOffset) * kImageBlockHeight;
            const size_t lastRow
                = std::min((std::min(rowEnd, batchOffset + rowsPerImage) - batchOffset) * kImageBlockHeight, H);
            for(size_t channel = 0; channel < C; ++channel)
            {
                const size_t offset = ((batch * C + channel) * H + firstRow) * W * scalarSize;
                const size_t size   = (lastRow - firstRow) * W * scalarSize;
                if(!ranges.empty() && ranges.back().first + ranges.back().second == offset)
                {
                    ranges.back().second += size;
                }
                else
                {
                    ranges.emplace_back(offset, size);
                }
            }
        }
        return ranges;
    }
} // namespace

at::Tensor stage_image_for_rendering_cuda(const at::Tensor &image, c10::Device device)
{
    checkImage(image, device);
    return image.to(device);
}

at::Tensor stage_image_for_rendering_privateuseone(const at::Tensor &image, c10::Device device)
{
    checkImage(image, device);
    const c10::cuda::CUDAGuard guard(c10::cuda::current_device());
    auto result = at::empty(image.sizes(), image.options().device(device));
    const int B = image.size(0), H = image.size(2), W = image.size(3);
    const auto *source = static_cast<const uint8_t *>(image.const_data_ptr());
    auto *target       = static_cast<uint8_t *>(result.data_ptr());
    for(const auto deviceId: c10::irange(c10::cuda::device_count()))
    {
        C10_CUDA_CHECK(cudaSetDevice(deviceId));
        auto stream = c10::cuda::getCurrentCUDAStream(deviceId);
        for(const auto &[offset, size]: imageCopyRanges(image, imageBlockChunk(B, H, W, deviceId)))
        {
            C10_CUDA_CHECK(cudaMemcpyAsync(target + offset, source + offset, size, cudaMemcpyDefault, stream));
        }
    }
    // SSIM may immediately consume halo rows uploaded on neighboring GPU streams.
    merge_streams();
    return result;
}
} // namespace gsplat
#endif
