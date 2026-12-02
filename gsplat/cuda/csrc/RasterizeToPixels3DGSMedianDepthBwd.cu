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

#    include <ATen/Context.h>
#    include <ATen/core/Tensor.h>
#    include <c10/cuda/CUDAException.h>
#    include <c10/cuda/CUDAStream.h>
#    include <c10/util/irange.h>
#    include <cooperative_groups.h>
#    include <cooperative_groups/reduce.h>
#    include <cuda/cmath>
#    include <cuda/std/chrono>
#    include <cuda_runtime.h>
#    include <torch/csrc/cuda/nccl.h>

#    include <algorithm>
#    include <array>
#    include <limits>
#    include <optional>
#    include <vector>

#    include "Common.h"
#    include "Dispatch.h"
#    include "ImagePartition.h"
#    include "RasterizeToPixels3DGSMedianDepth.cuh"
#    include "Utils.h"

namespace gsplat
{
namespace
{
    namespace cg = cooperative_groups;

    inline __device__ float sanitize_gradient(float value)
    {
        // Match float32 torch.nan_to_num, including +/- infinity. Inspect bits so
        // fast-math compilation cannot assume away the nonfinite cases.
        const unsigned int bits      = __float_as_uint(value);
        const unsigned int magnitude = bits & 0x7FFFFFFFu;
        if(magnitude > 0x7F800000u)
        {
            return 0.f;
        }
        if(magnitude == 0x7F800000u)
        {
            return __uint_as_float((bits & 0x80000000u) | 0x7F7FFFFFu);
        }
        return value;
    }

    struct ImageGradient
    {
        const float *data  = nullptr;
        int64_t row_stride = 0, column_stride = 0, channel_stride = 0;

        __device__ float get(int y, int x, int c = 0) const
        {
            return data ? data[y * row_stride + x * column_stride + c * channel_stride] : 0.f;
        }
    };

    struct WrappingImageGradients
    {
        ImageGradient rgb, alpha, median_depth, mean_depth, variance, normal, axis_normal;
    };

    // Packed pixel: RGB (C), depth sum, normal (3), axis normal (3),
    // squared-depth sum, alpha, median depth. The sums use compositing weights.
    __forceinline__ __device__ void compute_packed_gradients(
        const float *pixel, const WrappingImageGradients &gradients, int y, int x, int C, float *grad_packed
    )
    {
        const int depth_sum_offset         = C;
        const int normal_offset            = C + 1;
        const int axis_normal_offset       = C + 4;
        const int depth_squared_sum_offset = C + 7;
        const int alpha_offset             = C + 8;
        const int median_depth_offset      = C + 9;
#    pragma unroll
        for(int c = 0; c < C; ++c)
        {
            grad_packed[c] = gradients.rgb.get(y, x, c);
        }
#    pragma unroll
        for(int c = 0; c < 3; ++c)
        {
            grad_packed[normal_offset + c]      = gradients.normal.get(y, x, c);
            grad_packed[axis_normal_offset + c] = gradients.axis_normal.get(y, x, c);
        }
        float grad_depth_sum         = 0.f;
        float grad_depth_squared_sum = 0.f;
        float grad_alpha             = gradients.alpha.get(y, x);
        const float alpha            = pixel[alpha_offset];
        if(alpha > 1e-8f)
        {
            const float mean_depth      = __fdiv_rn(pixel[depth_sum_offset], alpha);
            const float second_moment   = __fdiv_rn(pixel[depth_squared_sum_offset], alpha);
            const float grad_variance   = __fsub_rn(second_moment, __fmul_rn(mean_depth, mean_depth)) > 0.f
                                            ? gradients.variance.get(y, x)
                                            : 0.f;
            const float grad_mean_depth = gradients.mean_depth.get(y, x);
            grad_depth_sum              = (grad_mean_depth - 2.f * mean_depth * grad_variance) / alpha;
            grad_depth_squared_sum      = grad_variance / alpha;
            grad_alpha
                += (-grad_mean_depth * mean_depth + grad_variance * (2.f * mean_depth * mean_depth - second_moment))
                 / alpha;
        }
        grad_packed[depth_sum_offset]         = grad_depth_sum;
        grad_packed[depth_squared_sum_offset] = grad_depth_squared_sum;
        grad_packed[alpha_offset]             = grad_alpha;
        grad_packed[median_depth_offset]      = gradients.median_depth.get(y, x);
    }

    inline ImageGradient image_gradient(
        const std::optional<at::Tensor> &grad, const at::Tensor &packed, int64_t H, int64_t W, int64_t C, bool scalar
    )
    {
        if(!grad)
        {
            return {};
        }
        const auto &g = *grad;
        CHECK_DENSE(g);
        TORCH_CHECK(
            g.device() == packed.device()
                && g.scalar_type() == at::kFloat
                && g.dim() == (scalar ? 2 : 3)
                && g.size(0) == H
                && g.size(1) == W
                && (scalar || g.size(2) == C),
            "image gradient has incorrect shape, dtype, or device"
        );
        return {g.const_data_ptr<float>(), g.stride(0), g.stride(1), scalar ? 0 : g.stride(2)};
    }

    inline WrappingImageGradients image_gradients(
        const at::Tensor &packed,
        int64_t H,
        int64_t W,
        const std::optional<at::Tensor> &grad_rgb,
        const std::optional<at::Tensor> &grad_alpha,
        const std::optional<at::Tensor> &grad_median_depth,
        const std::optional<at::Tensor> &grad_mean_depth,
        const std::optional<at::Tensor> &grad_variance,
        const std::optional<at::Tensor> &grad_normal,
        const std::optional<at::Tensor> &grad_axis_normal
    )
    {
        return {
            image_gradient(grad_rgb, packed, H, W, packed.size(1) - 10, false),
            image_gradient(grad_alpha, packed, H, W, 1, false),
            image_gradient(grad_median_depth, packed, H, W, 1, true),
            image_gradient(grad_mean_depth, packed, H, W, 1, true),
            image_gradient(grad_variance, packed, H, W, 1, true),
            image_gradient(grad_normal, packed, H, W, 3, false),
            image_gradient(grad_axis_normal, packed, H, W, 3, false)
        };
    }

    at::Tensor make_local_gradient(at::IntArrayRef shape, const at::TensorOptions &options, cudaStream_t stream)
    {
        const size_t bytes = c10::multiply_integers(shape) * sizeof(float);
        float *data        = nullptr;
        C10_CUDA_CHECK(cudaMallocAsync(&data, bytes, stream));
        // Each fixed NCCL slot holds a balanced Gaussian range and zero padding.
        // Empty image shards also contribute zero across every slot.
        C10_CUDA_CHECK(cudaMemsetAsync(data, 0, bytes, stream));
        return at::from_blob(data, shape, options);
    }

    void reduce_gradient(const std::vector<at::Tensor> &local, int64_t shard_size)
    {
        // NCCL reduces in place when each receive buffer is at its rank's offset.
        std::vector<at::Tensor> shards;
        shards.reserve(c10::cuda::device_count());
        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            shards.push_back(local[device_id].narrow(0, device_id * shard_size, shard_size));
        }
        torch::cuda::nccl::reduce_scatter(local, shards);
    }

    // Keep work pending before prefetch to reduce idle-stream host submission stalls.
    __global__ void prefetch_delay_kernel()
    {
        const auto start = ::cuda::std::chrono::system_clock::now();
        do
        {
            __nanosleep(1000);
        } while(::cuda::std::chrono::system_clock::now() - start < ::cuda::std::chrono::microseconds(50));
    }

    template<int C>
    __global__ void rasterize_to_pixels_3dgs_median_depth_bwd_kernel(
        const float *__restrict__ means,
        const float *__restrict__ conic,
        const float *__restrict__ features,
        const float *__restrict__ opacity,
        const int *__restrict__ ids,
        const int *__restrict__ offsets,
        const float *__restrict__ remaining,
        const int *__restrict__ last,
        const int *__restrict__ median_id,
        const float *__restrict__ out,
        WrappingImageGradients grad_images,
        at::PackedTensorAccessor64<float, 2, at::RestrictPtrTraits> v_means,
        at::PackedTensorAccessor64<float, 2, at::RestrictPtrTraits> v_conics,
        at::PackedTensorAccessor64<float, 2, at::RestrictPtrTraits> v_features,
        at::PackedTensorAccessor64<float, 1, at::RestrictPtrTraits> v_opacities,
        const int width,
        const int height,
        const int tiles_x,
        const int tile_offset,
        const int64_t gaussian_count,
        const int devices
    )
    {
        constexpr int F   = C + 8;
        constexpr int O   = F + 2;
        const int tile    = tile_offset + blockIdx.x;
        const int local   = threadIdx.x;
        const int x       = (tile % tiles_x) * median_depth::TILE_SIZE + (local & median_depth::TILE_MASK);
        const int y       = (tile / tiles_x) * median_depth::TILE_SIZE + (local >> median_depth::TILE_SHIFT);
        const bool inside = x < width && y < height;
        const int p       = inside ? y * width + x : 0;
        const int med     = inside ? median_id[p] : -1;
        float g[O]        = {};
        if(inside)
        {
            // Apply the image chain rule directly to this pixel's registers.
            compute_packed_gradients(out + O * p, grad_images, y, x, C, g);
            // Sanitize after the chain rule, matching unpack followed by raster backward.
#    pragma unroll
            for(int c = 0; c < O; ++c)
            {
                g[c] = sanitize_gradient(g[c]);
            }
        }
        if(med >= 0)
        {
            atomicAdd(&v_features[partition::packed_index(1, gaussian_count, devices, med)][C], g[F + 1]);
        }
        const float ga   = g[F];
        float T          = inside ? remaining[p] : 1.f;
        // Contract the feature/alpha suffix with this pixel's fixed upstream
        // gradients instead of maintaining F feature suffixes and an alpha suffix.
        float suffix_dot = 0.f;
        const int begin  = offsets[tile];
        const int end    = inside ? last[p] : begin;

        // Every lane in a warp must visit the same Gaussian before reduction.
        // Retain each pixel's end to mask the portion it did not blend forward.
        constexpr int WARPS = median_depth::CTA_SIZE / 32;
        static_assert(median_depth::CTA_SIZE % 32 == 0);
        auto warp          = cg::tiled_partition<32>(cg::this_thread_block());
        const int warp_end = cg::reduce(warp, end, cg::greater<int>());
        __shared__ int warp_ends[WARPS];
        __shared__ median_depth::GaussianBatch<F> batch;
        if(warp.thread_rank() == 0)
        {
            warp_ends[local / 32] = warp_end;
        }
        __syncthreads();
        int tile_end = begin;
#    pragma unroll
        for(int w = 0; w < WARPS; ++w)
        {
            tile_end = max(tile_end, warp_ends[w]);
        }
        for(int batch_end = tile_end; batch_end > begin;)
        {
            const int batch_count = min(median_depth::CTA_SIZE, batch_end - begin);
            if(local < batch_count)
            {
                batch.load(local, ids[batch_end - 1 - local], means, conic, features, opacity);
            }
            __syncthreads();
            const int first = max(0, batch_end - warp_end);
            for(int t = first; t < batch_count; ++t)
            {
                bool valid = inside && batch_end - 1 - t < end;
                float dx = 0.f, dy = 0.f;
                float aa = 0.f, bb = 0.f, cc = 0.f;
                float e = 0.f, raw = 0.f, a = 0.f;
                if(valid)
                {
                    dx                = static_cast<float>(x) - batch.mean[0][t];
                    dy                = static_cast<float>(y) - batch.mean[1][t];
                    aa                = batch.conic[0][t];
                    bb                = batch.conic[1][t];
                    cc                = batch.conic[2][t];
                    const float power = -.5f * (aa * dx * dx + 2.f * bb * dx * dy + cc * dy * dy);
                    if(power > 0.f)
                    {
                        valid = false;
                    }
                    else
                    {
                        e   = expf(power);
                        raw = batch.opacity[t] * e;
                        a   = fminf(.99f, raw);
                        if(a < 1.f / 255.f)
                        {
                            valid = false;
                        }
                    }
                }
                if(!warp.any(valid))
                {
                    continue;
                }

                float weight = 0.f;
                float grad_o = 0.f, grad_x = 0.f, grad_y = 0.f;
                float grad_aa = 0.f, grad_bb = 0.f, grad_cc = 0.f;
                if(valid)
                {
                    T       /= (1.f - a);
                    weight   = T * a;
                    float q  = ga;
#    pragma unroll
                    for(int c = 0; c < F; ++c)
                    {
                        q += g[c] * batch.feature[c][t];
                    }
                    const float da = T * (q - suffix_dot);
                    if(raw < .99f)
                    {
                        const float v = da * raw;
                        grad_o        = da * e;
                        grad_x        = v * (aa * dx + bb * dy);
                        grad_y        = v * (bb * dx + cc * dy);
                        grad_aa       = -.5f * v * dx * dx;
                        grad_bb       = -v * dx * dy;
                        grad_cc       = -.5f * v * dy * dy;
                    }
                    suffix_dot = a * q + (1.f - a) * suffix_dot;
                }

                const auto output_i = partition::packed_index(1, gaussian_count, devices, batch.ids[t]);
#    pragma unroll
                for(int c = 0; c < F; ++c)
                {
                    const float grad_f = cg::reduce(warp, weight * g[c], cg::plus<float>());
                    if(warp.thread_rank() == 0)
                    {
                        atomicAdd(&v_features[output_i][c], grad_f);
                    }
                }
                if(warp.any(valid && raw < .99f))
                {
                    grad_o  = cg::reduce(warp, grad_o, cg::plus<float>());
                    grad_x  = cg::reduce(warp, grad_x, cg::plus<float>());
                    grad_y  = cg::reduce(warp, grad_y, cg::plus<float>());
                    grad_aa = cg::reduce(warp, grad_aa, cg::plus<float>());
                    grad_bb = cg::reduce(warp, grad_bb, cg::plus<float>());
                    grad_cc = cg::reduce(warp, grad_cc, cg::plus<float>());
                    if(warp.thread_rank() == 0)
                    {
                        atomicAdd(&v_opacities[output_i], grad_o);
                        atomicAdd(&v_means[output_i][0], grad_x);
                        atomicAdd(&v_means[output_i][1], grad_y);
                        atomicAdd(&v_conics[output_i][0], grad_aa);
                        atomicAdd(&v_conics[output_i][1], grad_bb);
                        atomicAdd(&v_conics[output_i][2], grad_cc);
                    }
                }
            }
            // Even boundary pixels and warps with no contributors must wait
            // for all readers before the next cooperative load.
            __syncthreads();
            batch_end -= batch_count;
        }
    }
} // namespace

void launch_rasterize_to_pixels_3dgs_median_depth_bwd_kernel(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &features,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    const at::Tensor &remaining,
    const at::Tensor &last,
    const at::Tensor &median_id,
    const at::Tensor &out,
    int64_t width,
    int64_t height,
    const std::optional<at::Tensor> &grad_rgb,
    const std::optional<at::Tensor> &grad_alpha,
    const std::optional<at::Tensor> &grad_median_depth,
    const std::optional<at::Tensor> &grad_mean_depth,
    const std::optional<at::Tensor> &grad_variance,
    const std::optional<at::Tensor> &grad_normal,
    const std::optional<at::Tensor> &grad_axis_normal,
    at::Tensor &v_means,
    at::Tensor &v_conics,
    at::Tensor &v_features,
    at::Tensor &v_opacities
)
{
    const auto gradients = image_gradients(
        out,
        height,
        width,
        grad_rgb,
        grad_alpha,
        grad_median_depth,
        grad_mean_depth,
        grad_variance,
        grad_normal,
        grad_axis_normal
    );
    const int channels = static_cast<int>(features.size(1) - 8);
    const int tiles_x  = ::cuda::ceil_div<int>(width, median_depth::TILE_SIZE);
    const int tiles_y  = ::cuda::ceil_div<int>(height, median_depth::TILE_SIZE);
    auto stream        = c10::cuda::getCurrentCUDAStream();
    auto launch_kernel = [&]<typename ChannelsT>()
    {
        constexpr int C = ChannelsT::value;
        rasterize_to_pixels_3dgs_median_depth_bwd_kernel<C><<<tiles_x * tiles_y, median_depth::CTA_SIZE, 0, stream>>>(
            means.const_data_ptr<float>(),
            conic.const_data_ptr<float>(),
            features.const_data_ptr<float>(),
            opacity.const_data_ptr<float>(),
            ids.const_data_ptr<int>(),
            offsets.const_data_ptr<int>(),
            remaining.const_data_ptr<float>(),
            last.const_data_ptr<int>(),
            median_id.const_data_ptr<int>(),
            out.const_data_ptr<float>(),
            gradients,
            v_means.packed_accessor64<float, 2, at::RestrictPtrTraits>(),
            v_conics.packed_accessor64<float, 2, at::RestrictPtrTraits>(),
            v_features.packed_accessor64<float, 2, at::RestrictPtrTraits>(),
            v_opacities.packed_accessor64<float, 1, at::RestrictPtrTraits>(),
            static_cast<int>(width),
            static_cast<int>(height),
            tiles_x,
            0,
            means.size(0),
            1
        );
    };
    const bool dispatched = dispatch::dispatch(dispatch::IntParam<1, 3>{channels}, std::move(launch_kernel));
    TORCH_CHECK(dispatched, "dispatch failed: no matching compile-time instantiation for runtime parameters");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_rasterize_to_pixels_3dgs_median_depth_bwd_kernels(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &features,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    const at::Tensor &remaining,
    const at::Tensor &last,
    const at::Tensor &median_id,
    const at::Tensor &out,
    int64_t width,
    int64_t height,
    const std::optional<at::Tensor> &grad_rgb,
    const std::optional<at::Tensor> &grad_alpha,
    const std::optional<at::Tensor> &grad_median_depth,
    const std::optional<at::Tensor> &grad_mean_depth,
    const std::optional<at::Tensor> &grad_variance,
    const std::optional<at::Tensor> &grad_normal,
    const std::optional<at::Tensor> &grad_axis_normal,
    at::Tensor &v_means,
    at::Tensor &v_conics,
    at::Tensor &v_features,
    at::Tensor &v_opacities
)
{
    const auto gradients = image_gradients(
        out,
        height,
        width,
        grad_rgb,
        grad_alpha,
        grad_median_depth,
        grad_mean_depth,
        grad_variance,
        grad_normal,
        grad_axis_normal
    );
    const int channels = static_cast<int>(features.size(1) - 8);
    const int tiles_x  = ::cuda::ceil_div<int>(width, median_depth::TILE_SIZE);
    const int64_t n    = means.size(0);
    if(n == 0)
    {
        return;
    }
    const int feature_count  = static_cast<int>(features.size(1));
    const int64_t shard_size = partition::slot_size(1, n, c10::cuda::device_count());
    TORCH_CHECK(
        shard_size <= std::numeric_limits<int64_t>::max() / c10::cuda::device_count() / feature_count
            && shard_size
                   <= std::numeric_limits<size_t>::max() / c10::cuda::device_count() / feature_count / sizeof(float),
        "median-depth backward padded gradient size overflow"
    );
    const int64_t padded_n = partition::padded_size(1, n, c10::cuda::device_count());

    // Capture prior work before launching rasterization into device-local buffers.
    // Only the final managed outputs are discarded, using the reduce-scatter's Gaussian ownership.
    std::vector<cudaStream_t> prefetch_streams(c10::cuda::device_count());
    std::vector<cudaEvent_t> prefetch_events(c10::cuda::device_count());
    for(const auto device_id: c10::irange(c10::cuda::device_count()))
    {
        C10_CUDA_CHECK(cudaSetDevice(device_id));
        auto stream                 = c10::cuda::getCurrentCUDAStream(device_id);
        prefetch_streams[device_id] = c10::cuda::getStreamFromPool(false, device_id);
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&prefetch_events[device_id], cudaEventDisableTiming));
        C10_CUDA_CHECK(cudaEventRecord(prefetch_events[device_id], stream));
        C10_CUDA_CHECK(cudaStreamWaitEvent(prefetch_streams[device_id], prefetch_events[device_id]));
    }

    std::vector<at::Tensor> v_means_local(c10::cuda::device_count());
    std::vector<at::Tensor> v_conics_local(c10::cuda::device_count());
    std::vector<at::Tensor> v_features_local(c10::cuda::device_count());
    std::vector<at::Tensor> v_opacities_local(c10::cuda::device_count());
    auto launch_kernel = [&]<typename ChannelsT>()
    {
        constexpr int C = ChannelsT::value;
        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            C10_CUDA_CHECK(cudaSetDevice(device_id));
            auto stream                  = c10::cuda::getCurrentCUDAStream(device_id);
            const auto options           = means.options().device(c10::DeviceType::CUDA, device_id);
            v_means_local[device_id]     = make_local_gradient({padded_n, 2}, options, stream);
            v_conics_local[device_id]    = make_local_gradient({padded_n, 3}, options, stream);
            v_features_local[device_id]  = make_local_gradient({padded_n, feature_count}, options, stream);
            v_opacities_local[device_id] = make_local_gradient({padded_n}, options, stream);

            const auto tiles = imageBlockChunk(1, height, width, device_id);
            if(tiles.count > 0)
            {
                rasterize_to_pixels_3dgs_median_depth_bwd_kernel<C><<<tiles.count, median_depth::CTA_SIZE, 0, stream>>>(
                    means.const_data_ptr<float>(),
                    conic.const_data_ptr<float>(),
                    features.const_data_ptr<float>(),
                    opacity.const_data_ptr<float>(),
                    ids.const_data_ptr<int>(),
                    offsets.const_data_ptr<int>(),
                    remaining.const_data_ptr<float>(),
                    last.const_data_ptr<int>(),
                    median_id.const_data_ptr<int>(),
                    out.const_data_ptr<float>(),
                    gradients,
                    v_means_local[device_id].packed_accessor64<float, 2, at::RestrictPtrTraits>(),
                    v_conics_local[device_id].packed_accessor64<float, 2, at::RestrictPtrTraits>(),
                    v_features_local[device_id].packed_accessor64<float, 2, at::RestrictPtrTraits>(),
                    v_opacities_local[device_id].packed_accessor64<float, 1, at::RestrictPtrTraits>(),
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
    };
    const bool dispatched = dispatch::dispatch(dispatch::IntParam<1, 3>{channels}, std::move(launch_kernel));
    TORCH_CHECK(dispatched, "dispatch failed: no matching compile-time instantiation for runtime parameters");
    // Submit after every GPU has started rasterization, and let reduction overlap prefetch.
    for(const auto device_id: c10::irange(c10::cuda::device_count()))
    {
        const auto offset = partition::offset(1, n, c10::cuda::device_count(), device_id);
        const auto count  = partition::count(1, n, c10::cuda::device_count(), device_id);
        if(count == 0)
        {
            continue;
        }
        C10_CUDA_CHECK(cudaSetDevice(device_id));
        std::array<void *, 4> pointers
            = {v_means.data_ptr<float>() + offset * 2,
               v_conics.data_ptr<float>() + offset * 3,
               v_features.data_ptr<float>() + offset * feature_count,
               v_opacities.data_ptr<float>() + offset};
        std::array<size_t, 4> sizes
            = {count * 2 * sizeof(float),
               count * 3 * sizeof(float),
               count * feature_count * sizeof(float),
               count * sizeof(float)};
        cudaMemLocation location = {cudaMemLocationTypeDevice, device_id};
        size_t location_index    = 0;
        prefetch_delay_kernel<<<1, 1, 0, prefetch_streams[device_id]>>>();
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        C10_CUDA_CHECK(cudaMemDiscardAndPrefetchBatchAsync(
            pointers.data(),
            sizes.data(),
            pointers.size(),
            &location,
            &location_index,
            1,
            0,
            prefetch_streams[device_id]
        ));
        C10_CUDA_CHECK(cudaEventRecord(prefetch_events[device_id], prefetch_streams[device_id]));
    }
    // Resolve the shared device-ordered communicator cache before grouping collectives;
    // communicator initialization cannot be aggregated with the reductions.
    torch::cuda::nccl::detail::get_communicators(v_means_local);
    {
        torch::cuda::nccl::AutoNcclGroup group;
        reduce_gradient(v_means_local, shard_size);
        reduce_gradient(v_conics_local, shard_size);
        reduce_gradient(v_features_local, shard_size);
        reduce_gradient(v_opacities_local, shard_size);
    }
    for(const auto device_id: c10::irange(c10::cuda::device_count()))
    {
        C10_CUDA_CHECK(cudaSetDevice(device_id));
        auto stream              = c10::cuda::getCurrentCUDAStream(device_id);
        const auto offset        = partition::offset(1, n, c10::cuda::device_count(), device_id);
        const auto count         = partition::count(1, n, c10::cuda::device_count(), device_id);
        const auto packed_offset = partition::packed_offset(1, n, c10::cuda::device_count(), device_id);
        if(count > 0)
        {
            C10_CUDA_CHECK(cudaStreamWaitEvent(stream, prefetch_events[device_id]));
            C10_CUDA_CHECK(cudaMemcpyAsync(
                v_means.data_ptr<float>() + offset * 2,
                v_means_local[device_id].const_data_ptr<float>() + packed_offset * 2,
                count * 2 * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
            C10_CUDA_CHECK(cudaMemcpyAsync(
                v_conics.data_ptr<float>() + offset * 3,
                v_conics_local[device_id].const_data_ptr<float>() + packed_offset * 3,
                count * 3 * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
            C10_CUDA_CHECK(cudaMemcpyAsync(
                v_features.data_ptr<float>() + offset * feature_count,
                v_features_local[device_id].const_data_ptr<float>() + packed_offset * feature_count,
                count * feature_count * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
            C10_CUDA_CHECK(cudaMemcpyAsync(
                v_opacities.data_ptr<float>() + offset,
                v_opacities_local[device_id].const_data_ptr<float>() + packed_offset,
                count * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
        }
        C10_CUDA_CHECK(cudaFreeAsync(v_means_local[device_id].data_ptr<float>(), stream));
        C10_CUDA_CHECK(cudaFreeAsync(v_conics_local[device_id].data_ptr<float>(), stream));
        C10_CUDA_CHECK(cudaFreeAsync(v_features_local[device_id].data_ptr<float>(), stream));
        C10_CUDA_CHECK(cudaFreeAsync(v_opacities_local[device_id].data_ptr<float>(), stream));
        C10_CUDA_CHECK(cudaEventDestroy(prefetch_events[device_id]));
    }
    merge_streams();
}
} // namespace gsplat

#endif // GSPLAT_BUILD_3DGS
