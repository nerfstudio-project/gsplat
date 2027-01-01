/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Config.h"

#if GSPLAT_BUILD_3DGS || GSPLAT_BUILD_3DGUT
#    include <ATen/Dispatch_v2.h>
#    include <ATen/Functions.h>
#    include <ATen/native/cuda/GridSampler.cuh>
#    include <c10/cuda/CUDAException.h>
#    include <c10/cuda/CUDAStream.h>
#    include <c10/util/irange.h>
#    include <cuda/cmath>
#    include <torch/library.h>
#    include <climits>

#    include "Common.h"
#    include "Utils.h"

namespace gsplat
{
namespace
{
    using RayTexture = at::PackedTensorAccessor64<const float, 4, at::RestrictPtrTraits>;

    struct SamplingPoint
    {
        int64_t batch;
        int x0, y0;
        float tx, ty, gx, gy;
    };

    struct ChannelSample
    {
        float value, dx, dy;
    };

    __device__ float normalized_pixel(double pixel, int size)
    {
        // Keep the existing separate float64 multiply/subtract and float32 grid cast.
        return static_cast<float>(__dsub_rn(__dmul_rn(pixel, 2.0 / (size - 1)), 1.));
    }

    __device__ float normalized_pixel(float pixel, int size)
    {
        return __fsub_rn(__fmul_rn(pixel, static_cast<float>(2.0 / (size - 1))), 1.f);
    }

    __device__ SamplingPoint
        sampling_point(float gx, float gy, int64_t q, int64_t queries_per_batch, int height, int width)
    {
        using namespace at::native;
        SamplingPoint point;
        point.batch   = q / queries_per_batch;
        point.gx      = gx;
        point.gy      = gy;
        const float x = grid_sampler_compute_source_index(point.gx, width, GridSamplerPadding::Border, true);
        const float y = grid_sampler_compute_source_index(point.gy, height, GridSamplerPadding::Border, true);
        point.x0      = int(floorf(x));
        point.y0      = int(floorf(y));
        point.tx      = x - point.x0;
        point.ty      = y - point.y0;
        return point;
    }

    __device__ ChannelSample sample_channel(RayTexture rays, const SamplingPoint &point, int channel)
    {
        float taps[4];
#    pragma unroll
        for(int tap = 0; tap < 4; ++tap)
        {
            const int x = point.x0 + (tap & 1), y = point.y0 + (tap >> 1);
            taps[tap] = at::native::within_bounds_2d(y, x, rays.size(1), rays.size(2))
                          ? rays[point.batch][y][x][channel]
                          : 0.f;
        }
        const float tx = point.tx, ty = point.ty;
        ChannelSample result;
        result.value  = taps[0] * ((1.f - tx) * (1.f - ty));
        result.value += taps[1] * (tx * (1.f - ty));
        result.value += taps[2] * ((1.f - tx) * ty);
        result.value += taps[3] * (tx * ty);
        result.dx     = -taps[0] * (1.f - ty) + taps[1] * (1.f - ty) - taps[2] * ty + taps[3] * ty;
        result.dy     = -taps[0] * (1.f - tx) - taps[1] * tx + taps[2] * (1.f - tx) + taps[3] * tx;
        return result;
    }

    template<typename scalar_t>
    __global__ void sample_rays_fwd_kernel(
        RayTexture rays,
        const scalar_t *__restrict__ pixels,
        double *__restrict__ samples,
        int64_t queries_per_batch,
        int64_t offset,
        int64_t count
    )
    {
        const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if(idx >= count)
        {
            return;
        }
        const int64_t q  = offset + idx;
        const auto point = sampling_point(
            normalized_pixel(pixels[2 * q], rays.size(2)),
            normalized_pixel(pixels[2 * q + 1], rays.size(1)),
            q,
            queries_per_batch,
            rays.size(1),
            rays.size(2)
        );
        double values[6];
#    pragma unroll
        for(int c = 0; c < 6; ++c)
        {
            values[c] = sample_channel(rays, point, c).value;
        }
        const double norm  = sqrt(values[3] * values[3] + values[4] * values[4] + values[5] * values[5]);
        const double denom = norm < 1e-12 ? 1e-12 : norm;
#    pragma unroll
        for(int c = 0; c < 6; ++c)
        {
            samples[6 * q + c] = c < 3 ? values[c] : values[c] / denom;
        }
    }

    template<typename scalar_t>
    __global__ void sample_rays_bwd_kernel(
        RayTexture rays,
        const scalar_t *__restrict__ pixels,
        const double *__restrict__ grad_samples,
        scalar_t *__restrict__ grad_pixels,
        int64_t queries_per_batch,
        int64_t offset,
        int64_t count
    )
    {
        using namespace at::native;
        const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if(idx >= count)
        {
            return;
        }
        const int64_t q  = offset + idx;
        const int height = rays.size(1), width = rays.size(2);
        const auto point = sampling_point(
            normalized_pixel(pixels[2 * q], width),
            normalized_pixel(pixels[2 * q + 1], height),
            q,
            queries_per_batch,
            height,
            width
        );
        ChannelSample values[6];
#    pragma unroll
        for(int c = 0; c < 6; ++c)
        {
            values[c] = sample_channel(rays, point, c);
        }
        const double norm = sqrt(
            double(values[3].value) * values[3].value
            + double(values[4].value) * values[4].value
            + double(values[5].value) * values[5].value
        );
        const double denom = norm < 1e-12 ? 1e-12 : norm;
        double dot         = 0.;
#    pragma unroll
        for(int c = 3; c < 6; ++c)
        {
            dot += grad_samples[6 * q + c] * (double(values[c].value) / denom);
        }
        float grad_x = 0.f, grad_y = 0.f;
#    pragma unroll
        for(int c = 0; c < 6; ++c)
        {
            double grad = grad_samples[6 * q + c];
            if(c >= 3)
            {
                grad = (grad - (norm >= 1e-12 ? double(values[c].value) / denom * dot : 0.)) / denom;
            }
            // Normalization is float64; interpolation receives float32 gradients.
            grad_x += values[c].dx * static_cast<float>(grad);
            grad_y += values[c].dy * static_cast<float>(grad);
        }
        float multiplier_x, multiplier_y;
        grid_sampler_compute_source_index_set_grad(point.gx, width, GridSamplerPadding::Border, true, &multiplier_x);
        grid_sampler_compute_source_index_set_grad(point.gy, height, GridSamplerPadding::Border, true, &multiplier_y);
        grad_pixels[2 * q] = static_cast<scalar_t>(grad_x * multiplier_x) * static_cast<scalar_t>(2.0 / (width - 1));
        grad_pixels[2 * q + 1]
            = static_cast<scalar_t>(grad_y * multiplier_y) * static_cast<scalar_t>(2.0 / (height - 1));
    }

    void check_inputs(const at::Tensor &rays, const at::Tensor &pixels)
    {
        CHECK_DENSE(rays);
        CHECK_DENSE(pixels);
        TORCH_CHECK(
            rays.dim() == 4 && rays.size(3) == 6 && rays.size(1) >= 2 && rays.size(2) >= 2,
            "rays must be [B,H,W,6], H and W >= 2"
        );
        TORCH_CHECK(rays.size(1) < INT_MAX && rays.size(2) < INT_MAX, "ray dimensions exceed kernel limits");
        TORCH_CHECK(rays.scalar_type() == at::kFloat && rays.stride(3) == 1, "rays must be float32 NHWC");
        TORCH_CHECK(!rays.requires_grad(), "sample_rays requires fixed ray textures");
        TORCH_CHECK(
            pixels.device() == rays.device()
                && pixels.dim() == 3
                && pixels.size(0) == rays.size(0)
                && pixels.size(2) == 2
                && pixels.is_contiguous(),
            "pixels must be contiguous [B,N,2] on the ray device"
        );
        TORCH_CHECK(
            pixels.scalar_type() == at::kFloat || pixels.scalar_type() == at::kDouble,
            "pixels must be float32 or float64"
        );
    }

    void check_grad_samples(const at::Tensor &rays, const at::Tensor &pixels, const at::Tensor &grad_samples)
    {
        TORCH_CHECK(
            grad_samples.device() == rays.device()
                && grad_samples.scalar_type() == at::kDouble
                && grad_samples.is_contiguous()
                && grad_samples.sizes() == at::IntArrayRef({pixels.size(0), pixels.size(1), 6}),
            "grad_samples must be contiguous float64 [B,N,6] on the ray device"
        );
    }

    at::Tensor sample_rays_fwd(const at::Tensor &rays, const at::Tensor &pixels)
    {
        check_inputs(rays, pixels);
        DEVICE_GUARD(rays);
        auto output         = at::empty({pixels.size(0), pixels.size(1), 6}, rays.options().dtype(at::kDouble));
        const int64_t count = pixels.numel() / 2;
        constexpr unsigned int threads = 256;
        if(count)
        {
            const auto blocks = ::cuda::ceil_div<int64_t>(count, threads);
            auto stream       = c10::cuda::getCurrentCUDAStream();
            AT_DISPATCH_V2(
                pixels.scalar_type(),
                "sample_rays_fwd",
                AT_WRAP(
                    [&]
                    {
                        sample_rays_fwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
                            rays.packed_accessor64<const float, 4, at::RestrictPtrTraits>(),
                            pixels.const_data_ptr<scalar_t>(),
                            output.data_ptr<double>(),
                            pixels.size(1),
                            0,
                            count
                        );
                    }
                ),
                at::kFloat,
                at::kDouble
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return output;
    }

    at::Tensor sample_rays_bwd(const at::Tensor &rays, const at::Tensor &pixels, const at::Tensor &grad_samples)
    {
        check_inputs(rays, pixels);
        check_grad_samples(rays, pixels, grad_samples);
        DEVICE_GUARD(rays);
        auto output                    = at::empty(pixels.sizes(), pixels.options());
        const int64_t count            = pixels.numel() / 2;
        constexpr unsigned int threads = 256;
        if(count)
        {
            const auto blocks = ::cuda::ceil_div<int64_t>(count, threads);
            auto stream       = c10::cuda::getCurrentCUDAStream();
            AT_DISPATCH_V2(
                pixels.scalar_type(),
                "sample_rays_bwd",
                AT_WRAP(
                    [&]
                    {
                        sample_rays_bwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
                            rays.packed_accessor64<const float, 4, at::RestrictPtrTraits>(),
                            pixels.const_data_ptr<scalar_t>(),
                            grad_samples.const_data_ptr<double>(),
                            output.data_ptr<scalar_t>(),
                            pixels.size(1),
                            0,
                            count
                        );
                    }
                ),
                at::kFloat,
                at::kDouble
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return output;
    }

    at::Tensor sample_rays_fwd_privateuseone(const at::Tensor &rays, const at::Tensor &pixels)
    {
        check_inputs(rays, pixels);
        auto output           = at::empty({pixels.size(0), pixels.size(1), 6}, rays.options().dtype(at::kDouble));
        const int64_t queries = pixels.numel() / 2;
        constexpr unsigned int threads = 256;
        if(!queries)
        {
            return output;
        }
        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            C10_CUDA_CHECK(cudaSetDevice(device_id));
            auto stream                = c10::cuda::getCurrentCUDAStream(device_id);
            const auto [offset, count] = partition::range(queries, device_id);
            if(count)
            {
                const auto blocks = ::cuda::ceil_div<int64_t>(count, threads);
                AT_DISPATCH_V2(
                    pixels.scalar_type(),
                    "sample_rays_fwd_privateuseone",
                    AT_WRAP(
                        [&]
                        {
                            sample_rays_fwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
                                rays.packed_accessor64<const float, 4, at::RestrictPtrTraits>(),
                                pixels.const_data_ptr<scalar_t>(),
                                output.data_ptr<double>(),
                                pixels.size(1),
                                offset,
                                count
                            );
                        }
                    ),
                    at::kFloat,
                    at::kDouble
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        }
        merge_streams();
        return output;
    }

    at::Tensor sample_rays_bwd_privateuseone(
        const at::Tensor &rays, const at::Tensor &pixels, const at::Tensor &grad_samples
    )
    {
        check_inputs(rays, pixels);
        check_grad_samples(rays, pixels, grad_samples);
        auto output                    = at::empty(pixels.sizes(), pixels.options());
        const int64_t queries          = pixels.numel() / 2;
        constexpr unsigned int threads = 256;
        if(!queries)
        {
            return output;
        }
        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            C10_CUDA_CHECK(cudaSetDevice(device_id));
            auto stream                = c10::cuda::getCurrentCUDAStream(device_id);
            const auto [offset, count] = partition::range(queries, device_id);
            if(count)
            {
                const auto blocks = ::cuda::ceil_div<int64_t>(count, threads);
                AT_DISPATCH_V2(
                    pixels.scalar_type(),
                    "sample_rays_bwd_privateuseone",
                    AT_WRAP(
                        [&]
                        {
                            sample_rays_bwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
                                rays.packed_accessor64<const float, 4, at::RestrictPtrTraits>(),
                                pixels.const_data_ptr<scalar_t>(),
                                grad_samples.const_data_ptr<double>(),
                                output.data_ptr<scalar_t>(),
                                pixels.size(1),
                                offset,
                                count
                            );
                        }
                    ),
                    at::kFloat,
                    at::kDouble
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        }
        merge_streams();
        return output;
    }
} // namespace
} // namespace gsplat

TORCH_LIBRARY_FRAGMENT(gsplat, m)
{
    m.def("sample_rays(Tensor rays, Tensor pixels) -> Tensor");
    m.def("sample_rays_bwd(Tensor rays, Tensor pixels, Tensor grad_samples) -> Tensor");
}

TORCH_LIBRARY_IMPL(gsplat, CUDA, m)
{
    m.impl("sample_rays", &gsplat::sample_rays_fwd);
    m.impl("sample_rays_bwd", &gsplat::sample_rays_bwd);
}

TORCH_LIBRARY_IMPL(gsplat, PrivateUse1, m)
{
    m.impl("sample_rays", &gsplat::sample_rays_fwd_privateuseone);
    m.impl("sample_rays_bwd", &gsplat::sample_rays_bwd_privateuseone);
}
#endif
