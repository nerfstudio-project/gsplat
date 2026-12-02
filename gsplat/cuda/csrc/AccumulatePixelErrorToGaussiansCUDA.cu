/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "Config.h"

#if GSPLAT_BUILD_3DGS

#    include <c10/cuda/CUDAException.h>
#    include <c10/cuda/CUDAStream.h>
#    include <c10/util/irange.h>
#    include <cuda/cmath>
#    include <torch/csrc/cuda/nccl.h>

#    include <algorithm>
#    include <limits>
#    include <vector>

#    include "AccumulatePixelErrorToGaussians.h"
#    include "ImagePartition.h"
#    include "RasterizeToPixels3DGSMedianDepth.h"
#    include "Utils.h"

namespace gsplat
{
namespace
{
    template<int OutputStride>
    __global__ void accumulate_pixel_error_to_gaussians_kernel(
        const float *__restrict__ means,
        const float *__restrict__ conic,
        const float *__restrict__ opacity,
        const int *__restrict__ ids,
        const int *__restrict__ offsets,
        const float *__restrict__ pixel_error,
        float *__restrict__ err,
        float *__restrict__ wsum,
        const int width,
        const int height,
        const int tiles_x,
        const int tile_offset,
        const int64_t gaussian_count,
        const int devices
    )
    {
        const int tile  = tile_offset + blockIdx.x;
        const int local = threadIdx.x;
        const int x     = (tile % tiles_x) * median_depth::TILE_SIZE + (local & median_depth::TILE_MASK);
        const int y     = (tile / tiles_x) * median_depth::TILE_SIZE + (local >> median_depth::TILE_SHIFT);
        if(x >= width || y >= height)
        {
            return;
        }
        const int p   = y * width + x;
        const float e = pixel_error[p];
        if(!(e == e))
        {
            return;
        }
        const int begin = offsets[tile];
        const int stop  = offsets[tile + 1];
        float T         = 1.f;
        for(int j = begin; j < stop; ++j)
        {
            const int i    = ids[j];
            const float dx = static_cast<float>(x) - means[2 * i];
            const float dy = static_cast<float>(y) - means[2 * i + 1];
            const float power
                = -.5f * (conic[3 * i] * dx * dx + 2.f * conic[3 * i + 1] * dx * dy + conic[3 * i + 2] * dy * dy);
            if(power > 0.f)
            {
                continue;
            }
            const float a = fminf(.99f, opacity[i] * expf(power));
            if(a < 1.f / 255.f)
            {
                continue;
            }
            const float next = T * (1.f - a);
            if(next < 1e-4f)
            {
                break;
            }
            const float w       = T * a;
            const auto output_i = partition::packed_index(1, gaussian_count, devices, i);
            atomicAdd(err + OutputStride * output_i, w * e);
            atomicAdd(wsum + OutputStride * output_i, w);
            T = next;
        }
    }

    __global__ void publish_pixel_error_sums_kernel(
        const float *__restrict__ sums,
        float *__restrict__ err,
        float *__restrict__ wsum,
        const int64_t offset,
        const int64_t count
    )
    {
        const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if(i < count)
        {
            err[offset + i]  = sums[2 * i];
            wsum[offset + i] = sums[2 * i + 1];
        }
    }
} // namespace

void launch_accumulate_pixel_error_to_gaussians_kernel(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    const at::Tensor &pixel_error,
    int64_t width,
    int64_t height,
    at::Tensor &err,
    at::Tensor &wsum
)
{
    const int tiles_x = ::cuda::ceil_div<int>(width, median_depth::TILE_SIZE);
    const int tiles_y = ::cuda::ceil_div<int>(height, median_depth::TILE_SIZE);
    auto stream       = c10::cuda::getCurrentCUDAStream();
    accumulate_pixel_error_to_gaussians_kernel<1><<<tiles_x * tiles_y, median_depth::CTA_SIZE, 0, stream>>>(
        means.const_data_ptr<float>(),
        conic.const_data_ptr<float>(),
        opacity.const_data_ptr<float>(),
        ids.const_data_ptr<int>(),
        offsets.const_data_ptr<int>(),
        pixel_error.const_data_ptr<float>(),
        err.data_ptr<float>(),
        wsum.data_ptr<float>(),
        static_cast<int>(width),
        static_cast<int>(height),
        tiles_x,
        0,
        means.size(0),
        1
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_accumulate_pixel_error_to_gaussians_kernels(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    const at::Tensor &pixel_error,
    int64_t width,
    int64_t height,
    at::Tensor &err,
    at::Tensor &wsum
)
{
    const int tiles_x = ::cuda::ceil_div<int>(width, median_depth::TILE_SIZE);
    const int64_t n   = means.size(0);
    if(n == 0)
    {
        return;
    }

    const int64_t shard_size = partition::slot_size(1, n, c10::cuda::device_count());
    TORCH_CHECK(
        shard_size <= std::numeric_limits<int64_t>::max() / c10::cuda::device_count() / 2
            && shard_size <= std::numeric_limits<size_t>::max() / c10::cuda::device_count() / 2 / sizeof(float),
        "pixel-error accumulation padded buffer size overflow"
    );
    const int64_t padded_n     = partition::padded_size(1, n, c10::cuda::device_count());
    const size_t partial_bytes = static_cast<size_t>(padded_n) * 2 * sizeof(float);

    // PrivateUse1 storage is shared, but every traversal writes only to device-local
    // CUDA scratch. Interleave the two sums and pack balanced Gaussian ranges into
    // equal-sized NCCL slots, each with its own zero padding.
    std::vector<at::Tensor> partials, reduced;
    partials.reserve(c10::cuda::device_count());
    reduced.reserve(c10::cuda::device_count());

    for(const auto device_id: c10::irange(c10::cuda::device_count()))
    {
        C10_CUDA_CHECK(cudaSetDevice(device_id));
        auto stream        = c10::cuda::getCurrentCUDAStream(device_id);
        const auto options = means.options().device(c10::DeviceType::CUDA, device_id);
        // Empty image shards must also contribute zeroes, including NCCL padding.
        float *sums        = nullptr;
        C10_CUDA_CHECK(cudaMallocAsync(&sums, partial_bytes, stream));
        C10_CUDA_CHECK(cudaMemsetAsync(sums, 0, partial_bytes, stream));
        partials.push_back(at::from_blob(sums, {padded_n, 2}, options));
        float *reduced_sums = nullptr;
        C10_CUDA_CHECK(cudaMallocAsync(&reduced_sums, static_cast<size_t>(shard_size) * 2 * sizeof(float), stream));
        reduced.push_back(at::from_blob(reduced_sums, {shard_size, 2}, options));

        const auto tiles = imageBlockChunk(1, height, width, device_id);
        if(tiles.count > 0)
        {
            accumulate_pixel_error_to_gaussians_kernel<2><<<tiles.count, median_depth::CTA_SIZE, 0, stream>>>(
                means.const_data_ptr<float>(),
                conic.const_data_ptr<float>(),
                opacity.const_data_ptr<float>(),
                ids.const_data_ptr<int>(),
                offsets.const_data_ptr<int>(),
                pixel_error.const_data_ptr<float>(),
                sums,
                sums + 1,
                static_cast<int>(width),
                static_cast<int>(height),
                tiles_x,
                tiles.offset,
                n,
                c10::cuda::device_count()
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }

    // NCCL uses each device's current stream, after its tile traversal.
    torch::cuda::nccl::reduce_scatter(partials, reduced);
    for(const auto device_id: c10::irange(c10::cuda::device_count()))
    {
        C10_CUDA_CHECK(cudaSetDevice(device_id));
        auto stream = c10::cuda::getCurrentCUDAStream(device_id);
        C10_CUDA_CHECK(cudaFreeAsync(partials[device_id].data_ptr<float>(), stream));
        const int64_t offset = partition::offset(1, n, c10::cuda::device_count(), device_id);
        const int64_t count  = partition::count(1, n, c10::cuda::device_count(), device_id);
        if(count > 0)
        {
            publish_pixel_error_sums_kernel<<<
                ::cuda::ceil_div<int64_t>(count, median_depth::CTA_SIZE),
                median_depth::CTA_SIZE,
                0,
                stream
            >>>(
                reduced[device_id].const_data_ptr<float>(), err.data_ptr<float>(), wsum.data_ptr<float>(), offset, count
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        C10_CUDA_CHECK(cudaFreeAsync(reduced[device_id].data_ptr<float>(), stream));
    }
    merge_streams();
}
} // namespace gsplat

#endif // GSPLAT_BUILD_3DGS
