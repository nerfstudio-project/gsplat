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
#    include <algorithm>
#    include <climits>

#    include "Common.h"
#    include "Utils.h"

namespace gsplat
{
namespace
{
    template<typename T>
    using Rows = at::PackedTensorAccessor64<const T, 2, at::RestrictPtrTraits>;

    // Preserve argmin's first-NaN behavior even in fast-math builds.
    __device__ bool is_nan(float value)
    {
        return (__float_as_uint(value) & 0x7FFFFFFFu) > 0x7F800000u;
    }

    __device__ bool is_nan(double value)
    {
        return (static_cast<unsigned long long>(__double_as_longlong(value)) & 0x7FFF'FFFF'FFFF'FFFFull)
             > 0x7FF0'0000'0000'0000ull;
    }

    __device__ float divide(float numerator, float denominator)
    {
        return __fdiv_rn(numerator, denominator);
    }

    __device__ double divide(double numerator, double denominator)
    {
        return __ddiv_rn(numerator, denominator);
    }

    __device__ float square_root(float value)
    {
        return __fsqrt_rn(value);
    }

    __device__ double square_root(double value)
    {
        return __dsqrt_rn(value);
    }

    template<typename T, int D>
    __device__ T normalize(T (&value)[D])
    {
        T squared = 0;
#    pragma unroll
        for(int c = 0; c < D; ++c)
        {
            squared += value[c] * value[c];
        }
        const T length = square_root(squared);
        const T denom  = length < T(1e-12) ? T(1e-12) : length;
#    pragma unroll
        for(int c = 0; c < D; ++c)
        {
            // Accurate division also preserves exactly zero columns when the
            // quaternion is below epsilon and its normalized length is < 1.
            value[c] = divide(value[c], denom);
        }
        return length;
    }

    template<typename T, int D>
    __device__ void normalize_vjp(const T (&unit)[D], T length, T (&grad)[D])
    {
        const T denom = length < T(1e-12) ? T(1e-12) : length;
        T dot         = 0;
#    pragma unroll
        for(int c = 0; c < D; ++c)
        {
            dot += unit[c] * grad[c];
        }
#    pragma unroll
        for(int c = 0; c < D; ++c)
        {
            // clamp_min passes the norm derivative at the epsilon boundary.
            grad[c] = divide(grad[c] - (length >= T(1e-12) ? unit[c] * dot : T(0)), denom);
        }
    }

    template<typename T>
    struct AxisNormal
    {
        T q[4], normal[3], quat_length, axis_length;
        int axis;

        __device__ AxisNormal(Rows<T> quats, Rows<T> scales, int64_t row)
        {
#    pragma unroll
            for(int c = 0; c < 4; ++c)
            {
                q[c] = quats[row][c];
            }
            quat_length = normalize(q);
            axis        = 0;
            T smallest  = scales[row][0];
#    pragma unroll
            for(int c = 1; c < 3; ++c)
            {
                const T candidate = scales[row][c];
                if(!is_nan(smallest) && (is_nan(candidate) || candidate < smallest))
                {
                    smallest = candidate;
                    axis     = c;
                }
            }
            // Cyclic coordinates select a column of R(w,x,y,z) directly.
            const int j = (axis + 1) % 3, k = (axis + 2) % 3;
            const T w = q[0], a = q[axis + 1], b = q[j + 1], c = q[k + 1];
            normal[axis] = T(1) - T(2) * (b * b + c * c);
            normal[j]    = T(2) * (a * b + w * c);
            normal[k]    = T(2) * (a * c - w * b);
            axis_length  = normalize(normal);
        }

        __device__ void backward(T (&grad)[3], T (&grad_q)[4]) const
        {
            normalize_vjp(normal, axis_length, grad);
            const int j = (axis + 1) % 3, k = (axis + 2) % 3;
            const T w = q[0], a = q[axis + 1], b = q[j + 1], c = q[k + 1];
            grad_q[0]        = T(2) * (c * grad[j] - b * grad[k]);
            grad_q[axis + 1] = T(2) * (b * grad[j] + c * grad[k]);
            grad_q[j + 1]    = -T(4) * b * grad[axis] + T(2) * (a * grad[j] - w * grad[k]);
            grad_q[k + 1]    = -T(4) * c * grad[axis] + T(2) * (w * grad[j] + a * grad[k]);
            normalize_vjp(q, quat_length, grad_q);
        }
    };

    template<typename scalar_t>
    __global__ void shortest_axis_normals_fwd_kernel(
        Rows<scalar_t> quats, Rows<scalar_t> scales, scalar_t *__restrict__ output, int64_t offset, int64_t count
    )
    {
        const int64_t stride = int64_t(blockDim.x) * gridDim.x;
        for(int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride)
        {
            const int64_t row = offset + i;
            const AxisNormal<scalar_t> value(quats, scales, row);
#    pragma unroll
            for(int c = 0; c < 3; ++c)
            {
                output[3 * row + c] = value.normal[c];
            }
        }
    }

    template<typename scalar_t>
    __global__ void shortest_axis_normals_bwd_kernel(
        Rows<scalar_t> quats,
        Rows<scalar_t> scales,
        Rows<scalar_t> grad_normals,
        scalar_t *__restrict__ grad_quats,
        int64_t offset,
        int64_t count
    )
    {
        const int64_t stride = int64_t(blockDim.x) * gridDim.x;
        for(int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride)
        {
            const int64_t row = offset + i;
            const AxisNormal<scalar_t> value(quats, scales, row);
            scalar_t grad[3], grad_q[4];
#    pragma unroll
            for(int c = 0; c < 3; ++c)
            {
                grad[c] = grad_normals[row][c];
            }
            value.backward(grad, grad_q);
#    pragma unroll
            for(int c = 0; c < 4; ++c)
            {
                grad_quats[4 * row + c] = grad_q[c];
            }
        }
    }

    void check_inputs(const at::Tensor &quats, const at::Tensor &scales)
    {
        CHECK_DEVICE(quats);
        CHECK_DENSE(quats);
        CHECK_DENSE(scales);
        TORCH_CHECK(
            quats.dim() == 2
                && quats.size(1) == 4
                && scales.dim() == 2
                && scales.size(0) == quats.size(0)
                && scales.size(1) == 3,
            "quats and scales must have shapes [N,4] and [N,3]"
        );
        TORCH_CHECK(
            (quats.scalar_type() == at::kFloat || quats.scalar_type() == at::kDouble)
                && scales.scalar_type() == quats.scalar_type()
                && scales.device() == quats.device(),
            "quats and scales must share a float32 or float64 dtype and device"
        );
    }

    void check_grad_normals(const at::Tensor &quats, const at::Tensor &grad_normals)
    {
        CHECK_DENSE(grad_normals);
        TORCH_CHECK(
            grad_normals.device() == quats.device()
                && grad_normals.scalar_type() == quats.scalar_type()
                && grad_normals.sizes() == at::IntArrayRef({quats.size(0), 3}),
            "grad_normals must have shape [N,3] and match the quaternion dtype and device"
        );
    }

    at::Tensor shortest_axis_normals_fwd(const at::Tensor &quats, const at::Tensor &scales)
    {
        check_inputs(quats, scales);
        DEVICE_GUARD(quats);
        auto output                    = at::empty({quats.size(0), 3}, quats.options());
        const int64_t count            = quats.size(0);
        constexpr unsigned int threads = 256;
        if(count)
        {
            const auto blocks = std::min<int64_t>(::cuda::ceil_div<int64_t>(count, threads), INT_MAX);
            auto stream       = c10::cuda::getCurrentCUDAStream();
            AT_DISPATCH_V2(
                quats.scalar_type(),
                "shortest_axis_normals_fwd",
                AT_WRAP(
                    [&]
                    {
                        shortest_axis_normals_fwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
                            quats.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                            scales.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                            output.data_ptr<scalar_t>(),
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

    at::Tensor shortest_axis_normals_bwd(
        const at::Tensor &quats, const at::Tensor &scales, const at::Tensor &grad_normals
    )
    {
        check_inputs(quats, scales);
        check_grad_normals(quats, grad_normals);
        DEVICE_GUARD(quats);
        auto output                    = at::empty(quats.sizes(), quats.options());
        const int64_t count            = quats.size(0);
        constexpr unsigned int threads = 256;
        if(count)
        {
            const auto blocks = std::min<int64_t>(::cuda::ceil_div<int64_t>(count, threads), INT_MAX);
            auto stream       = c10::cuda::getCurrentCUDAStream();
            AT_DISPATCH_V2(
                quats.scalar_type(),
                "shortest_axis_normals_bwd",
                AT_WRAP(
                    [&]
                    {
                        shortest_axis_normals_bwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
                            quats.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                            scales.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                            grad_normals.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                            output.data_ptr<scalar_t>(),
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

    at::Tensor shortest_axis_normals_fwd_privateuseone(const at::Tensor &quats, const at::Tensor &scales)
    {
        check_inputs(quats, scales);
        auto output                    = at::empty({quats.size(0), 3}, quats.options());
        const int64_t n                = quats.size(0);
        constexpr unsigned int threads = 256;
        if(!n)
        {
            return output;
        }
        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            C10_CUDA_CHECK(cudaSetDevice(device_id));
            auto stream                = c10::cuda::getCurrentCUDAStream(device_id);
            const auto [offset, count] = partition::range(n, device_id);
            if(count)
            {
                const auto blocks = std::min<int64_t>(::cuda::ceil_div<int64_t>(count, threads), INT_MAX);
                AT_DISPATCH_V2(
                    quats.scalar_type(),
                    "shortest_axis_normals_fwd_privateuseone",
                    AT_WRAP(
                        [&]
                        {
                            shortest_axis_normals_fwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
                                quats.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                                scales.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                                output.data_ptr<scalar_t>(),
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

    at::Tensor shortest_axis_normals_bwd_privateuseone(
        const at::Tensor &quats, const at::Tensor &scales, const at::Tensor &grad_normals
    )
    {
        check_inputs(quats, scales);
        check_grad_normals(quats, grad_normals);
        auto output                    = at::empty(quats.sizes(), quats.options());
        const int64_t n                = quats.size(0);
        constexpr unsigned int threads = 256;
        if(!n)
        {
            return output;
        }
        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            C10_CUDA_CHECK(cudaSetDevice(device_id));
            auto stream                = c10::cuda::getCurrentCUDAStream(device_id);
            // Match forward ownership by complete Gaussian rows.
            const auto [offset, count] = partition::range(n, device_id);
            if(count)
            {
                const auto blocks = std::min<int64_t>(::cuda::ceil_div<int64_t>(count, threads), INT_MAX);
                AT_DISPATCH_V2(
                    quats.scalar_type(),
                    "shortest_axis_normals_bwd_privateuseone",
                    AT_WRAP(
                        [&]
                        {
                            shortest_axis_normals_bwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
                                quats.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                                scales.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                                grad_normals.packed_accessor64<const scalar_t, 2, at::RestrictPtrTraits>(),
                                output.data_ptr<scalar_t>(),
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
    m.def("shortest_axis_normals(Tensor quats, Tensor scales) -> Tensor");
    m.def("shortest_axis_normals_bwd(Tensor quats, Tensor scales, Tensor grad_normals) -> Tensor");
}

TORCH_LIBRARY_IMPL(gsplat, CUDA, m)
{
    m.impl("shortest_axis_normals", &gsplat::shortest_axis_normals_fwd);
    m.impl("shortest_axis_normals_bwd", &gsplat::shortest_axis_normals_bwd);
}

TORCH_LIBRARY_IMPL(gsplat, PrivateUse1, m)
{
    m.impl("shortest_axis_normals", &gsplat::shortest_axis_normals_fwd_privateuseone);
    m.impl("shortest_axis_normals_bwd", &gsplat::shortest_axis_normals_bwd_privateuseone);
}
#endif
