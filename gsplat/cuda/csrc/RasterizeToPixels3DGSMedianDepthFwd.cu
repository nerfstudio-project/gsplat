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

#    include "Dispatch.h"
#    include "ImagePartition.h"
#    include "RasterizeToPixels3DGSMedianDepth.cuh"
#    include "Utils.h"

namespace gsplat
{
namespace
{
    // Features per Gaussian: C colour channels, depth, 3 oriented normals,
    // 3 shortest-axis normals, and depth squared. Alpha is capped at 0.99,
    // fragments below 1/255 are skipped, and a pixel stops once the next
    // transmittance would fall below 1e-4. Median depth is the first Gaussian
    // at which transmittance crosses one half.
    template<int C>
    __global__ void rasterize_to_pixels_3dgs_median_depth_fwd_kernel(
        const float *__restrict__ means,
        const float *__restrict__ conic,
        const float *__restrict__ features,
        const float *__restrict__ opacity,
        const int *__restrict__ ids,
        const int *__restrict__ offsets,
        float *__restrict__ out,
        float *__restrict__ out_alpha,
        float *__restrict__ out_median_depth,
        float *__restrict__ out_mean_depth,
        float *__restrict__ out_variance,
        float *__restrict__ remaining,
        int *__restrict__ last,
        int *__restrict__ median_id,
        int *__restrict__ contributors,
        const int width,
        const int height,
        const int tiles_x,
        const int tile_offset
    )
    {
        constexpr int F   = C + 8;
        constexpr int O   = F + 2;
        const int tile    = tile_offset + blockIdx.x;
        const int local   = threadIdx.x;
        const int x       = (tile % tiles_x) * median_depth::TILE_SIZE + (local & median_depth::TILE_MASK);
        const int y       = (tile / tiles_x) * median_depth::TILE_SIZE + (local >> median_depth::TILE_SHIFT);
        // Boundary and terminated pixels must still participate in batch loads
        // and barriers for the other pixels in this tile.
        const bool inside = x < width && y < height;
        bool done         = !inside;
        const int pixel   = inside ? y * width + x : 0;
        const int begin   = offsets[tile];
        const int stop    = offsets[tile + 1];
        float T           = 1.f;
        float sum[F];
#    pragma unroll
        for(int c = 0; c < F; ++c)
        {
            sum[c] = 0.f;
        }
        int end      = begin;
        int med      = -1;
        int blended  = 0;
        float median = __int_as_float(0x7FC00000);
        __shared__ median_depth::GaussianBatch<F> batch;
        for(int batch_begin = begin; batch_begin < stop;)
        {
            // Also waits for all readers before overwriting the previous batch.
            if(__syncthreads_count(done) == median_depth::CTA_SIZE)
            {
                break;
            }
            const int batch_count = min(median_depth::CTA_SIZE, stop - batch_begin);
            if(local < batch_count)
            {
                batch.load(local, ids[batch_begin + local], means, conic, features, opacity);
            }
            __syncthreads();
            for(int t = 0; t < batch_count && !done; ++t)
            {
                const float dx = static_cast<float>(x) - batch.mean[0][t];
                const float dy = static_cast<float>(y) - batch.mean[1][t];
                const float power
                    = -.5f
                    * (batch.conic[0][t] * dx * dx + 2.f * batch.conic[1][t] * dx * dy + batch.conic[2][t] * dy * dy);
                if(power > 0.f)
                {
                    continue;
                }
                const float a = fminf(.99f, batch.opacity[t] * expf(power));
                if(a < 1.f / 255.f)
                {
                    continue;
                }
                const float next = T * (1.f - a);
                if(next < 1e-4f)
                {
                    done = true;
                    break;
                }
                const float w = T * a;
#    pragma unroll
                for(int c = 0; c < F; ++c)
                {
                    sum[c] += w * batch.feature[c][t];
                }
                if(med < 0 && T > .5f && next <= .5f)
                {
                    med    = batch.ids[t];
                    median = batch.feature[C][t];
                }
                T        = next;
                end      = batch_begin + t + 1;
                blended += 1;
            }
            batch_begin += batch_count;
        }
        if(!inside)
        {
            return;
        }
#    pragma unroll
        for(int c = 0; c < F; ++c)
        {
            out[O * pixel + c] = sum[c];
        }
        const float alpha      = 1.f - T;
        out[O * pixel + F]     = alpha;
        out[O * pixel + F + 1] = median;
        remaining[pixel]       = T;
        last[pixel]            = end;
        median_id[pixel]       = med;
        contributors[pixel]    = blended;

        // Write the scalar image outputs from registers; colors and normals are views into out.
        const float safe_alpha     = alpha < 1e-8f ? 1e-8f : alpha;
        const float mean_depth     = __fdiv_rn(sum[C], safe_alpha);
        const float depth_variance = __fsub_rn(__fdiv_rn(sum[C + 7], safe_alpha), __fmul_rn(mean_depth, mean_depth));
        out_alpha[pixel]           = alpha;
        out_median_depth[pixel]    = median;
        out_mean_depth[pixel]      = alpha > 1e-8f ? mean_depth : __int_as_float(0x7FC00000);
        out_variance[pixel]        = alpha > 1e-8f ? (depth_variance < 0.f ? 0.f : depth_variance) : 0.f;
    }
} // namespace

void launch_rasterize_to_pixels_3dgs_median_depth_fwd_kernel(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &features,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    int64_t width,
    int64_t height,
    at::Tensor &out,
    at::Tensor &alpha,
    at::Tensor &median_depth,
    at::Tensor &mean_depth,
    at::Tensor &variance,
    at::Tensor &remaining,
    at::Tensor &last,
    at::Tensor &median_id,
    at::Tensor &contributors
)
{
    const int channels = static_cast<int>(features.size(1) - 8);
    const int tiles_x  = ::cuda::ceil_div<int>(width, median_depth::TILE_SIZE);
    const int tiles_y  = ::cuda::ceil_div<int>(height, median_depth::TILE_SIZE);
    auto stream        = c10::cuda::getCurrentCUDAStream();
    auto launch_kernel = [&]<typename ChannelsT>()
    {
        constexpr int C = ChannelsT::value;
        rasterize_to_pixels_3dgs_median_depth_fwd_kernel<C><<<tiles_x * tiles_y, median_depth::CTA_SIZE, 0, stream>>>(
            means.const_data_ptr<float>(),
            conic.const_data_ptr<float>(),
            features.const_data_ptr<float>(),
            opacity.const_data_ptr<float>(),
            ids.const_data_ptr<int>(),
            offsets.const_data_ptr<int>(),
            out.data_ptr<float>(),
            alpha.data_ptr<float>(),
            median_depth.data_ptr<float>(),
            mean_depth.data_ptr<float>(),
            variance.data_ptr<float>(),
            remaining.data_ptr<float>(),
            last.data_ptr<int>(),
            median_id.data_ptr<int>(),
            contributors.data_ptr<int>(),
            static_cast<int>(width),
            static_cast<int>(height),
            tiles_x,
            0
        );
    };
    const bool dispatched = dispatch::dispatch(dispatch::IntParam<1, 3>{channels}, std::move(launch_kernel));
    TORCH_CHECK(dispatched, "dispatch failed: no matching compile-time instantiation for runtime parameters");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_rasterize_to_pixels_3dgs_median_depth_fwd_kernels(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &features,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    int64_t width,
    int64_t height,
    at::Tensor &out,
    at::Tensor &alpha,
    at::Tensor &median_depth,
    at::Tensor &mean_depth,
    at::Tensor &variance,
    at::Tensor &remaining,
    at::Tensor &last,
    at::Tensor &median_id,
    at::Tensor &contributors
)
{
    const int channels = static_cast<int>(features.size(1) - 8);
    const int tiles_x  = ::cuda::ceil_div<int>(width, median_depth::TILE_SIZE);

    auto launch_kernel = [&]<typename ChannelsT>()
    {
        constexpr int C = ChannelsT::value;
        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            C10_CUDA_CHECK(cudaSetDevice(device_id));
            auto stream = c10::cuda::getCurrentCUDAStream(device_id);

            const auto tiles = imageBlockChunk(1, height, width, device_id);
            if(tiles.count > 0)
            {
                rasterize_to_pixels_3dgs_median_depth_fwd_kernel<C><<<tiles.count, median_depth::CTA_SIZE, 0, stream>>>(
                    means.const_data_ptr<float>(),
                    conic.const_data_ptr<float>(),
                    features.const_data_ptr<float>(),
                    opacity.const_data_ptr<float>(),
                    ids.const_data_ptr<int>(),
                    offsets.const_data_ptr<int>(),
                    out.data_ptr<float>(),
                    alpha.data_ptr<float>(),
                    median_depth.data_ptr<float>(),
                    mean_depth.data_ptr<float>(),
                    variance.data_ptr<float>(),
                    remaining.data_ptr<float>(),
                    last.data_ptr<int>(),
                    median_id.data_ptr<int>(),
                    contributors.data_ptr<int>(),
                    static_cast<int>(width),
                    static_cast<int>(height),
                    tiles_x,
                    tiles.offset
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        }
    };
    const bool dispatched = dispatch::dispatch(dispatch::IntParam<1, 3>{channels}, std::move(launch_kernel));
    TORCH_CHECK(dispatched, "dispatch failed: no matching compile-time instantiation for runtime parameters");
    merge_streams();
}
} // namespace gsplat

#endif // GSPLAT_BUILD_3DGS
