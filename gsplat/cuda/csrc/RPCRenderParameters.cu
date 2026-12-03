/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Config.h"

#if GSPLAT_BUILD_3DGS || GSPLAT_BUILD_3DGUT
#    include <ATen/Dispatch_v2.h>
#    include <ATen/Functions.h>
#    include <c10/cuda/CUDAException.h>
#    include <c10/cuda/CUDAStream.h>
#    include <c10/util/irange.h>
#    include <cuda/cmath>
#    include <torch/library.h>
#    include <optional>
#    include <tuple>

#    include "Common.h"
#    include "Utils.h"

namespace gsplat
{
namespace
{
    template<typename T>
    __global__ void rpc_render_parameters_fwd_kernel(
        at::PackedTensorAccessor64<const T, 2, at::RestrictPtrTraits> means,
        at::PackedTensorAccessor64<const double, 2, at::RestrictPtrTraits> pixels,
        at::PackedTensorAccessor64<const double, 3, at::RestrictPtrTraits> covariance,
        at::PackedTensorAccessor64<const double, 2, at::RestrictPtrTraits> samples,
        at::PackedTensorAccessor64<const double, 2, at::RestrictPtrTraits> geodetic,
        T *out_pixels,
        T *out_covariance,
        T *depths,
        T *valid,
        bool check_height,
        double height_min,
        double height_max,
        int64_t offset,
        int64_t count
    )
    {
        const int64_t local = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if(local >= count)
        {
            return;
        }
        const int64_t row = offset + local;
        // Compare the float64 depth before casting the renderer's output.
        double depth = 0;
#    pragma unroll
        for(int axis = 0; axis < 3; ++axis)
        {
            const double delta = __dsub_rn(static_cast<double>(means[row][axis]), samples[row][axis]);
            depth              = __dadd_rn(depth, __dmul_rn(delta, samples[row][axis + 3]));
        }
        bool inside = depth >= 0;
        if(check_height)
        {
            const double height = geodetic[row][2];
            inside              = inside && height >= height_min && height <= height_max;
        }
        depths[row] = static_cast<T>(depth);
        valid[row]  = static_cast<T>(inside);
#    pragma unroll
        for(int i = 0; i < 2; ++i)
        {
            out_pixels[row * 2 + i] = static_cast<T>(pixels[row][i]);
#    pragma unroll
            for(int j = 0; j < 2; ++j)
            {
                out_covariance[row * 4 + i * 2 + j] = static_cast<T>(covariance[row][i][j]);
            }
        }
    }

    template<typename T>
    struct OutputGradients
    {
        const T *pixels              = nullptr;
        const T *covariance          = nullptr;
        const T *depths              = nullptr;
        int64_t pixel_stride[2]      = {};
        int64_t covariance_stride[3] = {};
        int64_t depth_stride         = 0;
    };

    template<typename T>
    __global__ void rpc_render_parameters_bwd_kernel(
        at::PackedTensorAccessor64<const T, 2, at::RestrictPtrTraits> means,
        at::PackedTensorAccessor64<const double, 2, at::RestrictPtrTraits> samples,
        OutputGradients<T> grad,
        T *v_means,
        double *v_pixels,
        double *v_covariance,
        double *v_samples,
        int64_t offset,
        int64_t count
    )
    {
        const int64_t local = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if(local >= count)
        {
            return;
        }
        const int64_t row = offset + local;
        if(grad.depths && (v_means || v_samples))
        {
            const double g = static_cast<double>(grad.depths[row * grad.depth_stride]);
#    pragma unroll
            for(int axis = 0; axis < 3; ++axis)
            {
                const double value = __dmul_rn(g, samples[row][axis + 3]);
                if(v_means)
                {
                    v_means[row * 3 + axis] = static_cast<T>(value);
                }
                if(v_samples)
                {
                    v_samples[row * 6 + axis] = -value;
                    v_samples[row * 6 + axis + 3]
                        = __dmul_rn(g, __dsub_rn(static_cast<double>(means[row][axis]), samples[row][axis]));
                }
            }
        }
#    pragma unroll
        for(int i = 0; i < 2; ++i)
        {
            if(v_pixels)
            {
                v_pixels[row * 2 + i]
                    = static_cast<double>(grad.pixels[row * grad.pixel_stride[0] + i * grad.pixel_stride[1]]);
            }
            if(v_covariance)
            {
#    pragma unroll
                for(int j = 0; j < 2; ++j)
                {
                    const auto index                = row * grad.covariance_stride[0]
                                                      + i * grad.covariance_stride[1]
                                                      + j * grad.covariance_stride[2];
                    v_covariance[row * 4 + i * 2 + j] = static_cast<double>(grad.covariance[index]);
                }
            }
        }
    }

    void check_tensor(const at::Tensor &value, const at::Tensor &means, at::IntArrayRef shape, at::ScalarType dtype)
    {
        CHECK_DENSE(value);
        TORCH_CHECK(value.device() == means.device(), "RPC render parameters must share a device");
        TORCH_CHECK(value.scalar_type() == dtype, "Unexpected RPC render parameter dtype");
        TORCH_CHECK(value.sizes() == shape, "Unexpected RPC render parameter shape");
    }

    void check_means(const at::Tensor &means)
    {
        CHECK_DENSE(means);
        TORCH_CHECK(means.dim() == 2 && means.size(1) == 3, "means must have shape [N, 3]");
        TORCH_CHECK(
            means.scalar_type() == at::kFloat || means.scalar_type() == at::kDouble, "means must be float32 or float64"
        );
    }

    std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rpc_render_parameters_fwd(
        const at::Tensor &means,
        const at::Tensor &pixels,
        const at::Tensor &covariance,
        const at::Tensor &samples,
        const at::Tensor &geodetic,
        std::optional<double> height_min,
        std::optional<double> height_max
    )
    {
        check_means(means);
        const auto n = means.size(0);
        check_tensor(pixels, means, {n, 2}, at::kDouble);
        check_tensor(covariance, means, {n, 2, 2}, at::kDouble);
        check_tensor(samples, means, {n, 6}, at::kDouble);
        check_tensor(geodetic, means, {n, 3}, at::kDouble);
        TORCH_CHECK(height_min.has_value() == height_max.has_value(), "Both height bounds are required");
        auto out_pixels     = at::empty({n, 2}, means.options());
        auto out_covariance = at::empty({n, 2, 2}, means.options());
        auto depths         = at::empty({n}, means.options());
        auto valid          = at::empty({n}, means.options());
        if(n)
        {
            C10_CUDA_CHECK(cudaSetDevice(means.get_device()));
            auto stream       = c10::cuda::getCurrentCUDAStream(means.get_device());
            const auto blocks = ::cuda::ceil_div<int64_t>(n, 256);
            AT_DISPATCH_V2(
                means.scalar_type(),
                "rpc_render_parameters_fwd",
                AT_WRAP(
                    [&]
                    {
                        rpc_render_parameters_fwd_kernel<scalar_t><<<blocks, 256, 0, stream>>>(
                            means.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                            pixels.packed_accessor64<const double, 2, at::RestrictPtrTraits>(),
                            covariance.packed_accessor64<const double, 3, at::RestrictPtrTraits>(),
                            samples.packed_accessor64<const double, 2, at::RestrictPtrTraits>(),
                            geodetic.packed_accessor64<const double, 2, at::RestrictPtrTraits>(),
                            out_pixels.data_ptr<scalar_t>(),
                            out_covariance.data_ptr<scalar_t>(),
                            depths.data_ptr<scalar_t>(),
                            valid.data_ptr<scalar_t>(),
                            height_min.has_value(),
                            height_min.value_or(0),
                            height_max.value_or(0),
                            0,
                            n
                        );
                    }
                ),
                at::kFloat,
                at::kDouble
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return {out_pixels, out_covariance, depths, valid};
    }

    std::tuple<
        std::optional<at::Tensor>,
        std::optional<at::Tensor>,
        std::optional<at::Tensor>,
        std::optional<at::Tensor>
    >
    rpc_render_parameters_bwd(
        const at::Tensor &means,
        const at::Tensor &samples,
        const std::optional<at::Tensor> &grad_pixels,
        const std::optional<at::Tensor> &grad_covariance,
        const std::optional<at::Tensor> &grad_depths,
        bool means_requires_grad,
        bool samples_requires_grad
    )
    {
        check_means(means);
        const auto n = means.size(0);
        check_tensor(samples, means, {n, 6}, at::kDouble);
        at::Tensor v_means, v_pixels, v_covariance, v_samples;
        if(grad_pixels)
        {
            check_tensor(*grad_pixels, means, {n, 2}, means.scalar_type());
            v_pixels = at::empty({n, 2}, samples.options());
        }
        if(grad_covariance)
        {
            check_tensor(*grad_covariance, means, {n, 2, 2}, means.scalar_type());
            v_covariance = at::empty({n, 2, 2}, samples.options());
        }
        if(grad_depths)
        {
            check_tensor(*grad_depths, means, {n}, means.scalar_type());
            if(means_requires_grad)
            {
                v_means = at::empty({n, 3}, means.options());
            }
            if(samples_requires_grad)
            {
                v_samples = at::empty({n, 6}, samples.options());
            }
        }
        if(n && (v_pixels.defined() || v_covariance.defined() || v_means.defined() || v_samples.defined()))
        {
            C10_CUDA_CHECK(cudaSetDevice(means.get_device()));
            auto stream       = c10::cuda::getCurrentCUDAStream(means.get_device());
            const auto blocks = ::cuda::ceil_div<int64_t>(n, 256);
            AT_DISPATCH_V2(
                means.scalar_type(),
                "rpc_render_parameters_bwd",
                AT_WRAP(
                    [&]
                    {
                        OutputGradients<scalar_t> grad;
                        if(grad_pixels)
                        {
                            grad.pixels = grad_pixels->const_data_ptr<scalar_t>();
                            for(int i = 0; i < 2; ++i)
                            {
                                grad.pixel_stride[i] = grad_pixels->stride(i);
                            }
                        }
                        if(grad_covariance)
                        {
                            grad.covariance = grad_covariance->const_data_ptr<scalar_t>();
                            for(int i = 0; i < 3; ++i)
                            {
                                grad.covariance_stride[i] = grad_covariance->stride(i);
                            }
                        }
                        if(grad_depths)
                        {
                            grad.depths       = grad_depths->const_data_ptr<scalar_t>();
                            grad.depth_stride = grad_depths->stride(0);
                        }
                        rpc_render_parameters_bwd_kernel<scalar_t><<<blocks, 256, 0, stream>>>(
                            means.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                            samples.packed_accessor64<const double, 2, at::RestrictPtrTraits>(),
                            grad,
                            v_means.defined() ? v_means.data_ptr<scalar_t>() : nullptr,
                            v_pixels.defined() ? v_pixels.data_ptr<double>() : nullptr,
                            v_covariance.defined() ? v_covariance.data_ptr<double>() : nullptr,
                            v_samples.defined() ? v_samples.data_ptr<double>() : nullptr,
                            0,
                            n
                        );
                    }
                ),
                at::kFloat,
                at::kDouble
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return {
            v_means.defined() ? std::make_optional(v_means) : std::nullopt,
            v_pixels.defined() ? std::make_optional(v_pixels) : std::nullopt,
            v_covariance.defined() ? std::make_optional(v_covariance) : std::nullopt,
            v_samples.defined() ? std::make_optional(v_samples) : std::nullopt
        };
    }

    std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rpc_render_parameters_fwd_privateuseone(
        const at::Tensor &means,
        const at::Tensor &pixels,
        const at::Tensor &covariance,
        const at::Tensor &samples,
        const at::Tensor &geodetic,
        std::optional<double> height_min,
        std::optional<double> height_max
    )
    {
        check_means(means);
        const auto n = means.size(0);
        check_tensor(pixels, means, {n, 2}, at::kDouble);
        check_tensor(covariance, means, {n, 2, 2}, at::kDouble);
        check_tensor(samples, means, {n, 6}, at::kDouble);
        check_tensor(geodetic, means, {n, 3}, at::kDouble);
        TORCH_CHECK(height_min.has_value() == height_max.has_value(), "Both height bounds are required");
        auto out_pixels     = at::empty({n, 2}, means.options());
        auto out_covariance = at::empty({n, 2, 2}, means.options());
        auto depths         = at::empty({n}, means.options());
        auto valid          = at::empty({n}, means.options());
        if(n)
        {
            for(const auto device_id: c10::irange(c10::cuda::device_count()))
            {
                C10_CUDA_CHECK(cudaSetDevice(device_id));
                auto stream               = c10::cuda::getCurrentCUDAStream(device_id);
                const auto [offset, count] = partition::range(n, device_id);
                if(count)
                {
                    const auto blocks = ::cuda::ceil_div<int64_t>(count, 256);
                    AT_DISPATCH_V2(
                        means.scalar_type(),
                        "rpc_render_parameters_fwd_privateuseone",
                        AT_WRAP(
                            [&]
                            {
                                rpc_render_parameters_fwd_kernel<scalar_t><<<blocks, 256, 0, stream>>>(
                                    means.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                                    pixels.packed_accessor64<const double, 2, at::RestrictPtrTraits>(),
                                    covariance.packed_accessor64<const double, 3, at::RestrictPtrTraits>(),
                                    samples.packed_accessor64<const double, 2, at::RestrictPtrTraits>(),
                                    geodetic.packed_accessor64<const double, 2, at::RestrictPtrTraits>(),
                                    out_pixels.data_ptr<scalar_t>(),
                                    out_covariance.data_ptr<scalar_t>(),
                                    depths.data_ptr<scalar_t>(),
                                    valid.data_ptr<scalar_t>(),
                                    height_min.has_value(),
                                    height_min.value_or(0),
                                    height_max.value_or(0),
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
        }
        return {out_pixels, out_covariance, depths, valid};
    }

    std::tuple<
        std::optional<at::Tensor>,
        std::optional<at::Tensor>,
        std::optional<at::Tensor>,
        std::optional<at::Tensor>
    >
    rpc_render_parameters_bwd_privateuseone(
        const at::Tensor &means,
        const at::Tensor &samples,
        const std::optional<at::Tensor> &grad_pixels,
        const std::optional<at::Tensor> &grad_covariance,
        const std::optional<at::Tensor> &grad_depths,
        bool means_requires_grad,
        bool samples_requires_grad
    )
    {
        check_means(means);
        const auto n = means.size(0);
        check_tensor(samples, means, {n, 6}, at::kDouble);
        at::Tensor v_means, v_pixels, v_covariance, v_samples;
        if(grad_pixels)
        {
            check_tensor(*grad_pixels, means, {n, 2}, means.scalar_type());
            v_pixels = at::empty({n, 2}, samples.options());
        }
        if(grad_covariance)
        {
            check_tensor(*grad_covariance, means, {n, 2, 2}, means.scalar_type());
            v_covariance = at::empty({n, 2, 2}, samples.options());
        }
        if(grad_depths)
        {
            check_tensor(*grad_depths, means, {n}, means.scalar_type());
            if(means_requires_grad)
            {
                v_means = at::empty({n, 3}, means.options());
            }
            if(samples_requires_grad)
            {
                v_samples = at::empty({n, 6}, samples.options());
            }
        }
        if(n && (v_pixels.defined() || v_covariance.defined() || v_means.defined() || v_samples.defined()))
        {
            for(const auto device_id: c10::irange(c10::cuda::device_count()))
            {
                C10_CUDA_CHECK(cudaSetDevice(device_id));
                auto stream               = c10::cuda::getCurrentCUDAStream(device_id);
                const auto [offset, count] = partition::range(n, device_id);
                if(count)
                {
                    const auto blocks = ::cuda::ceil_div<int64_t>(count, 256);
                    AT_DISPATCH_V2(
                        means.scalar_type(),
                        "rpc_render_parameters_bwd_privateuseone",
                        AT_WRAP(
                            [&]
                            {
                                OutputGradients<scalar_t> grad;
                                if(grad_pixels)
                                {
                                    grad.pixels = grad_pixels->const_data_ptr<scalar_t>();
                                    for(int i = 0; i < 2; ++i)
                                    {
                                        grad.pixel_stride[i] = grad_pixels->stride(i);
                                    }
                                }
                                if(grad_covariance)
                                {
                                    grad.covariance = grad_covariance->const_data_ptr<scalar_t>();
                                    for(int i = 0; i < 3; ++i)
                                    {
                                        grad.covariance_stride[i] = grad_covariance->stride(i);
                                    }
                                }
                                if(grad_depths)
                                {
                                    grad.depths       = grad_depths->const_data_ptr<scalar_t>();
                                    grad.depth_stride = grad_depths->stride(0);
                                }
                                rpc_render_parameters_bwd_kernel<scalar_t><<<blocks, 256, 0, stream>>>(
                                    means.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                                    samples.packed_accessor64<const double, 2, at::RestrictPtrTraits>(),
                                    grad,
                                    v_means.defined() ? v_means.data_ptr<scalar_t>() : nullptr,
                                    v_pixels.defined() ? v_pixels.data_ptr<double>() : nullptr,
                                    v_covariance.defined() ? v_covariance.data_ptr<double>() : nullptr,
                                    v_samples.defined() ? v_samples.data_ptr<double>() : nullptr,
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
        }
        return {
            v_means.defined() ? std::make_optional(v_means) : std::nullopt,
            v_pixels.defined() ? std::make_optional(v_pixels) : std::nullopt,
            v_covariance.defined() ? std::make_optional(v_covariance) : std::nullopt,
            v_samples.defined() ? std::make_optional(v_samples) : std::nullopt
        };
    }
} // namespace
} // namespace gsplat

TORCH_LIBRARY_FRAGMENT(gsplat, m)
{
    m.def(
        "rpc_render_parameters(Tensor means, Tensor pixels, Tensor covariance, Tensor samples, "
        "Tensor geodetic, float? height_min, float? height_max) -> (Tensor, Tensor, Tensor, Tensor)"
    );
    m.def(
        "rpc_render_parameters_bwd(Tensor means, Tensor samples, Tensor? grad_pixels, "
        "Tensor? grad_covariance, Tensor? grad_depths, bool means_requires_grad, bool samples_requires_grad) "
        "-> (Tensor?, Tensor?, Tensor?, Tensor?)"
    );
}

TORCH_LIBRARY_IMPL(gsplat, CUDA, m)
{
    m.impl("rpc_render_parameters", &gsplat::rpc_render_parameters_fwd);
    m.impl("rpc_render_parameters_bwd", &gsplat::rpc_render_parameters_bwd);
}

TORCH_LIBRARY_IMPL(gsplat, PrivateUse1, m)
{
    m.impl("rpc_render_parameters", &gsplat::rpc_render_parameters_fwd_privateuseone);
    m.impl("rpc_render_parameters_bwd", &gsplat::rpc_render_parameters_bwd_privateuseone);
}
#endif
