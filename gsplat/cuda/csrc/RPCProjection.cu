/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Config.h"

#if GSPLAT_BUILD_3DGS || GSPLAT_BUILD_3DGUT
#    include <ATen/Functions.h>
#    include <ATen/ops/from_blob.h>
#    include <c10/cuda/CUDAException.h>
#    include <c10/cuda/CUDAStream.h>
#    include <c10/util/irange.h>
#    include <cuda/cmath>
#    include <torch/csrc/cuda/nccl.h>

#    include "Common.h"
#    include "Projection.h"
#    include "Utils.h"

namespace gsplat
{
namespace
{
    constexpr double A   = 6378137.0;
    constexpr double F   = 1.0 / 298.257223563;
    constexpr double E2  = F * (2.0 - F);
    constexpr double DEG = 0.017453292519943295;

    // RPC00B monomials, matching rpc.py::_monomials exactly.
    __device__ __constant__ int powers[20][3] = {
        {0, 0, 0},
        {1, 0, 0},
        {0, 1, 0},
        {0, 0, 1},
        {1, 1, 0},
        {1, 0, 1},
        {0, 1, 1},
        {2, 0, 0},
        {0, 2, 0},
        {0, 0, 2},
        {1, 1, 1},
        {3, 0, 0},
        {1, 2, 0},
        {1, 0, 2},
        {2, 1, 0},
        {0, 3, 0},
        {0, 1, 2},
        {2, 0, 1},
        {0, 2, 1},
        {0, 0, 3}
    };

    __device__ void rotation(const double *geo, double r[3][3])
    {
        const double lon = geo[0] * DEG, lat = geo[1] * DEG;
        const double sl = sin(lon), cl = cos(lon), sp = sin(lat), cp = cos(lat);
        r[0][0] = -sl;
        r[0][1] = -sp * cl;
        r[0][2] = cp * cl;
        r[1][0] = cl;
        r[1][1] = -sp * sl;
        r[1][2] = cp * sl;
        r[2][0] = 0.;
        r[2][1] = cp;
        r[2][2] = sp;
    }

    __device__ bool rpc_enu_to_geodetic(const double *mean, const double *origin, double geo[3])
    {
        double r[3][3];
        rotation(origin, r);
        const double lon = origin[0] * DEG, lat = origin[1] * DEG;
        const double s = sin(lat), c = cos(lat);
        const double prime = A / sqrt(1. - E2 * s * s);
        double xyz[3]      = {
            (prime + origin[2]) * c * cos(lon), (prime + origin[2]) * c * sin(lon), (prime * (1. - E2) + origin[2]) * s
        };
        for(int i = 0; i < 3; ++i)
        {
            double delta = 0.;
            for(int j = 0; j < 3; ++j)
            {
                delta += mean[j] * r[i][j];
            }
            xyz[i] += delta;
        }
        const double planar = hypot(xyz[0], xyz[1]);
        if(planar < 1.)
        {
            return false;
        }
        const double longitude = atan2(xyz[1], xyz[0]);
        double latitude        = atan2(xyz[2], planar * (1. - E2));
        for(int i = 0; i < 8; ++i)
        {
            const double sine   = sin(latitude);
            const double radius = A / sqrt(1. - E2 * sine * sine);
            latitude            = atan2(xyz[2] + E2 * radius * sine, planar);
        }
        const double sine = sin(latitude), cosine = cos(latitude);
        const double radius = A / sqrt(1. - E2 * sine * sine);
        geo[0]              = longitude / DEG;
        geo[1]              = latitude / DEG;
        geo[2]              = planar * cosine + xyz[2] * sine - radius * (1. - E2 * sine * sine);
        return true;
    }

    __device__ void metric(const double geo[3], double factors[3], double derivative[3][3])
    {
        const double s = sin(geo[1] * DEG), c = cos(geo[1] * DEG);
        const double w     = 1. - E2 * s * s;
        const double prime = A / sqrt(w), meridian = A * (1. - E2) / pow(w, 1.5);
        factors[0] = 1. / ((prime + geo[2]) * c * DEG);
        factors[1] = 1. / ((meridian + geo[2]) * DEG);
        factors[2] = 1.;
        for(int i = 0; i < 3; ++i)
        {
            for(int j = 0; j < 3; ++j)
            {
                derivative[i][j] = 0.;
            }
        }
        const double prime_lat    = A * E2 * s * c * DEG / pow(w, 1.5);
        const double meridian_lat = 3. * A * (1. - E2) * E2 * s * c * DEG / pow(w, 2.5);
        derivative[0][1]          = factors[0] * (s / c * DEG - prime_lat / (prime + geo[2]));
        derivative[1][1]          = -factors[1] * meridian_lat / (meridian + geo[2]);
        derivative[0][2]          = -factors[0] / (prime + geo[2]);
        derivative[1][2]          = -factors[1] / (meridian + geo[2]);
    }

    struct Polynomials
    {
        double value[4];
        double gradient[4][3];
    };

    __device__ bool project(
        const double geo[3],
        const double *camera,
        double means2d[2],
        double geographic[2][3],
        double hessian[2][3][3],
        Polynomials *polys = nullptr
    )
    {
        double p[3][4];
        for(int i = 0; i < 3; ++i)
        {
            const double x = (geo[i] - camera[i]) / camera[3 + i];
            p[i][0]        = 1.;
            p[i][1]        = x;
            p[i][2]        = x * x;
            p[i][3]        = x * x * x;
        }
        double value[4] = {}, gradient[4][3] = {}, second[4][3][3] = {};
        for(int term = 0; term < 20; ++term)
        {
            const int x = powers[term][0], y = powers[term][1], z = powers[term][2];
            const double monomial = p[0][x] * p[1][y] * p[2][z];
            double first[3], hess[3][3];
            for(int axis = 0; axis < 3; ++axis)
            {
                const int exponent = powers[term][axis];
                double v           = exponent;
                for(int j = 0; j < 3; ++j)
                {
                    v *= p[j][max(0, powers[term][j] - (axis == j))];
                }
                first[axis] = v;
                if(hessian)
                {
                    for(int other = 0; other < 3; ++other)
                    {
                        double d = exponent * (powers[term][other] - (axis == other));
                        for(int j = 0; j < 3; ++j)
                        {
                            d *= p[j][max(0, powers[term][j] - (axis == j) - (other == j))];
                        }
                        hess[axis][other] = d;
                    }
                }
            }
            for(int poly = 0; poly < 4; ++poly)
            {
                const double coeff  = camera[6 + 20 * poly + term];
                value[poly]        += coeff * monomial;
                for(int axis = 0; axis < 3; ++axis)
                {
                    gradient[poly][axis] += coeff * first[axis];
                    if(hessian)
                    {
                        for(int other = 0; other < 3; ++other)
                        {
                            second[poly][axis][other] += coeff * hess[axis][other];
                        }
                    }
                }
            }
        }
        if(polys)
        {
            for(int poly = 0; poly < 4; ++poly)
            {
                polys->value[poly] = value[poly];
                for(int axis = 0; axis < 3; ++axis)
                {
                    polys->gradient[poly][axis] = gradient[poly][axis];
                }
            }
        }
        for(int row = 0; row < 2; ++row)
        {
            const int n = 2 * row, d = n + 1;
            if(fabs(value[d]) < 1e-10)
            {
                return false;
            }
            const double ratio = value[n] / value[d], image_scale = camera[86 + row];
            means2d[row] = ratio * image_scale + camera[88 + row];
            double quotient_gradient[3];
            for(int axis = 0; axis < 3; ++axis)
            {
                // Match the reference quotient expression before scaling.
                quotient_gradient[axis]
                    = (gradient[n][axis] * value[d] - value[n] * gradient[d][axis]) / (value[d] * value[d]);
                geographic[row][axis] = quotient_gradient[axis] * image_scale / camera[3 + axis];
            }
            if(hessian)
            {
                for(int axis = 0; axis < 3; ++axis)
                {
                    for(int other = 0; other < 3; ++other)
                    {
                        hessian[row][axis][other] = (second[n][axis][other]
                                                     - ratio * second[d][axis][other]
                                                     - quotient_gradient[axis] * gradient[d][other]
                                                     - quotient_gradient[other] * gradient[d][axis])
                                                  / value[d]
                                                  * image_scale
                                                  / camera[3 + axis]
                                                  / camera[3 + other];
                    }
                }
            }
        }
        return true;
    }

    __global__ void rpc_projection_fwd_kernel(
        const float *means,
        const float *covars,
        const double *camera,
        const double *origin,
        double *means2d,
        double *covars2d,
        double *geodetic,
        uint8_t *status,
        double blur,
        int64_t offset,
        int64_t count
    )
    {
        const int64_t local = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if(local >= count)
        {
            return;
        }
        const int64_t q = offset + local;
        double mean[3], geo[3], uv[2], g[2][3], factors[3], df[3][3];
        for(int axis = 0; axis < 3; ++axis)
        {
            mean[axis] = static_cast<double>(means[3 * q + axis]);
        }
        status[q] = 0;
        if(!rpc_enu_to_geodetic(mean, origin, geo))
        {
            status[q] = 1;
            return;
        }
        for(int i = 0; i < 3; ++i)
        {
            geodetic[3 * q + i] = geo[i];
        }
        if(!project(geo, camera, uv, g, nullptr))
        {
            status[q] = 2;
            return;
        }
        metric(geo, factors, df);
        // The reference metric is diag(factors) R(geo)^T R(geo).
        // Orthogonality leaves diag(factors), with no origin-frame substitution.
        double jac[2][3];
        for(int row = 0; row < 2; ++row)
        {
            means2d[2 * q + row] = uv[row];
            for(int axis = 0; axis < 3; ++axis)
            {
                jac[row][axis] = g[row][axis] * factors[axis];
            }
        }
        for(int row = 0; row < 2; ++row)
        {
            for(int col = 0; col < 2; ++col)
            {
                double v = 0.;
                for(int a = 0; a < 3; ++a)
                {
                    double jc = 0.;
                    for(int b = 0; b < 3; ++b)
                    {
                        jc += jac[row][b] * static_cast<double>(covars[9 * q + 3 * b + a]);
                    }
                    v += jc * jac[col][a];
                }
                covars2d[4 * q + 2 * row + col] = v + (row == col ? blur : 0.);
            }
        }
    }

    __device__ void accumulate_shared(double *shared, int index, double value, bool active)
    {
        value = active ? value : 0.;
        for(int delta = 16; delta; delta /= 2)
        {
            value += __shfl_down_sync(0xFFFFFFFF, value, delta);
        }
        if(threadIdx.x % 32 == 0)
        {
            atomicAdd(shared + index, value);
        }
    }

    __global__ void rpc_projection_bwd_kernel(
        const float *means,
        const float *covars,
        const double *camera,
        const double *origin,
        const double *geodetic,
        const double *v_means2d,
        const double *v_covars2d,
        const double *v_geodetic,
        float *v_means,
        float *v_covars,
        double *shared,
        bool camera_requires_grad,
        bool origin_requires_grad,
        int64_t offset,
        int64_t count
    )
    {
        const int64_t local = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        const bool active   = local < count;
        // Keep every lane participating in warp reductions when shared gradients are requested.
        if(!active && !shared)
        {
            return;
        }
        const int64_t q   = offset + min(local, count - 1);
        const double *geo = geodetic + 3 * q;
        double uv[2], g[2][3], h[2][3][3], factors[3], df[3][3], jac[2][3];
        Polynomials polys;
        project(geo, camera, uv, g, v_covars2d ? h : nullptr, shared && camera_requires_grad ? &polys : nullptr);
        metric(geo, factors, df);
        for(int row = 0; row < 2; ++row)
        {
            for(int axis = 0; axis < 3; ++axis)
            {
                jac[row][axis] = g[row][axis] * factors[axis];
            }
        }
        double geo_grad[3] = {};
        for(int axis = 0; axis < 3; ++axis)
        {
            if(v_geodetic)
            {
                geo_grad[axis] = v_geodetic[3 * q + axis];
            }
            if(v_means2d)
            {
                for(int row = 0; row < 2; ++row)
                {
                    geo_grad[axis] += v_means2d[2 * q + row] * g[row][axis];
                }
            }
        }
        for(int a = 0; a < 3; ++a)
        {
            for(int b = 0; b < 3; ++b)
            {
                double v = 0.;
                if(v_covars2d)
                {
                    for(int row = 0; row < 2; ++row)
                    {
                        for(int col = 0; col < 2; ++col)
                        {
                            v += jac[row][a] * v_covars2d[4 * q + 2 * row + col] * jac[col][b];
                        }
                    }
                }
                if(active)
                {
                    v_covars[9 * q + 3 * a + b] = static_cast<float>(v);
                }
            }
        }
        double g_gradient[2][3] = {};
        if(v_covars2d)
        {
            for(int row = 0; row < 2; ++row)
            {
                for(int a = 0; a < 3; ++a)
                {
                    double v = 0.;
                    for(int col = 0; col < 2; ++col)
                    {
                        for(int b = 0; b < 3; ++b)
                        {
                            v += v_covars2d[4 * q + 2 * row + col] * jac[col][b]
                                     * static_cast<double>(covars[9 * q + 3 * a + b])
                               + v_covars2d[4 * q + 2 * col + row] * jac[col][b]
                                     * static_cast<double>(covars[9 * q + 3 * b + a]);
                        }
                    }
                    g_gradient[row][a] = v * factors[a];
                    for(int axis = 0; axis < 3; ++axis)
                    {
                        geo_grad[axis] += v * (h[row][a][axis] * factors[a] + g[row][a] * df[a][axis]);
                    }
                }
            }
        }
        // Match _ECEFToGeodetic.backward's analytic inverse Jacobian, rather
        // than differentiating the eight fixed latitude iterations.
        double local_rotation[3][3], origin_rotation[3][3];
        rotation(geo, local_rotation);
        rotation(origin, origin_rotation);
        for(int a = 0; a < 3; ++a)
        {
            double v = 0.;
            for(int axis = 0; axis < 3; ++axis)
            {
                for(int b = 0; b < 3; ++b)
                {
                    v += geo_grad[axis] * factors[axis] * local_rotation[b][axis] * origin_rotation[b][a];
                }
            }
            if(active)
            {
                v_means[3 * q + a] = static_cast<float>(v);
            }
        }
        if(shared)
        {
            if(camera_requires_grad)
            {
                for(int axis = 0; axis < 3; ++axis)
                {
                    double v = 0., explicit_scale = 0.;
                    for(int row = 0; row < 2; ++row)
                    {
                        if(v_means2d)
                        {
                            v += v_means2d[2 * q + row] * g[row][axis];
                        }
                        if(v_covars2d)
                        {
                            for(int a = 0; a < 3; ++a)
                            {
                                v += g_gradient[row][a] * h[row][a][axis];
                            }
                        }
                        explicit_scale += g_gradient[row][axis] * g[row][axis] / camera[3 + axis];
                    }
                    accumulate_shared(shared, axis, -v, active);
                    accumulate_shared(
                        shared, 3 + axis, -(geo[axis] - camera[axis]) / camera[3 + axis] * v - explicit_scale, active
                    );
                }
                double p[3][4];
                for(int axis = 0; axis < 3; ++axis)
                {
                    const double x = (geo[axis] - camera[axis]) / camera[3 + axis];
                    p[axis][0]     = 1.;
                    p[axis][1]     = x;
                    p[axis][2]     = x * x;
                    p[axis][3]     = x * x * x;
                }
                for(int row = 0; row < 2; ++row)
                {
                    const int n = 2 * row, d = n + 1;
                    const double numerator = polys.value[n], denominator = polys.value[d], s = camera[86 + row];
                    const double upstream = v_means2d ? v_means2d[2 * q + row] : 0.;
                    double dn             = upstream * s / denominator;
                    double dd             = -upstream * s * numerator / (denominator * denominator);
                    double dng[3], ddg[3], ds = upstream * numerator / denominator;
                    for(int axis = 0; axis < 3; ++axis)
                    {
                        const double t  = g_gradient[row][axis] * s / camera[3 + axis];
                        dn             -= t * polys.gradient[d][axis] / (denominator * denominator);
                        dd += t
                            * (-polys.gradient[n][axis] / (denominator * denominator)
                               + 2. * numerator * polys.gradient[d][axis] / (denominator * denominator * denominator));
                        dng[axis]  = t / denominator;
                        ddg[axis]  = -t * numerator / (denominator * denominator);
                        ds        += g_gradient[row][axis] * g[row][axis] / s;
                    }
                    for(int term = 0; term < 20; ++term)
                    {
                        const double monomial = p[0][powers[term][0]] * p[1][powers[term][1]] * p[2][powers[term][2]];
                        double cn = dn * monomial, cd = dd * monomial;
                        for(int axis = 0; axis < 3; ++axis)
                        {
                            double derivative = powers[term][axis];
                            for(int a = 0; a < 3; ++a)
                            {
                                derivative *= p[a][max(0, powers[term][a] - (a == axis))];
                            }
                            cn += dng[axis] * derivative;
                            cd += ddg[axis] * derivative;
                        }
                        accumulate_shared(shared, 6 + 20 * n + term, cn, active);
                        accumulate_shared(shared, 6 + 20 * d + term, cd, active);
                    }
                    accumulate_shared(shared, 86 + row, ds, active);
                    accumulate_shared(shared, 88 + row, upstream, active);
                }
            }
            if(origin_requires_grad)
            {
                double ecef_grad[3] = {};
                for(int b = 0; b < 3; ++b)
                {
                    for(int axis = 0; axis < 3; ++axis)
                    {
                        ecef_grad[b] += geo_grad[axis] * factors[axis] * local_rotation[b][axis];
                    }
                }
                const double lon = origin[0] * DEG, lat = origin[1] * DEG;
                const double sl = sin(lon), cl = cos(lon), sp = sin(lat), cp = cos(lat);
                const double w = 1. - E2 * sp * sp, prime = A / sqrt(w);
                const double prime_lat = A * E2 * sp * cp / pow(w, 1.5);
                double mean[3];
                for(int axis = 0; axis < 3; ++axis)
                {
                    mean[axis] = static_cast<double>(means[3 * q + axis]);
                }
                double dl[3]
                    = {-(prime + origin[2]) * cp * sl - mean[0] * cl + mean[1] * sp * sl - mean[2] * cp * sl,
                       (prime + origin[2]) * cp * cl - mean[0] * sl - mean[1] * sp * cl + mean[2] * cp * cl,
                       0.};
                double dp[3]
                    = {(prime_lat * cp - (prime + origin[2]) * sp) * cl - mean[1] * cp * cl - mean[2] * sp * cl,
                       (prime_lat * cp - (prime + origin[2]) * sp) * sl - mean[1] * cp * sl - mean[2] * sp * sl,
                       prime_lat * (1. - E2) * sp + (prime * (1. - E2) + origin[2]) * cp - mean[1] * sp + mean[2] * cp};
                double dl_grad = 0., dp_grad = 0., dh_grad = 0.;
                for(int b = 0; b < 3; ++b)
                {
                    dl_grad += ecef_grad[b] * dl[b] * DEG;
                    dp_grad += ecef_grad[b] * dp[b] * DEG;
                    dh_grad += ecef_grad[b] * origin_rotation[b][2];
                }
                accumulate_shared(shared, 90, dl_grad, active);
                accumulate_shared(shared, 91, dp_grad, active);
                accumulate_shared(shared, 92, dh_grad, active);
            }
        }
    }

    void launch_rpc_projection_bwd(
        const at::Tensor &means,
        const at::Tensor &covars,
        const at::Tensor &camera,
        const at::Tensor &origin,
        const at::Tensor &geodetic,
        const at::optional<at::Tensor> &v_means2d,
        const at::optional<at::Tensor> &v_covars2d,
        const at::optional<at::Tensor> &v_geodetic,
        bool camera_requires_grad,
        bool origin_requires_grad,
        const at::Tensor &v_means,
        const at::Tensor &v_covars,
        const at::Tensor &partial,
        int64_t offset,
        int64_t count
    )
    {
        if(!count)
        {
            return;
        }
        const bool shared_gradient = camera_requires_grad || origin_requires_grad;
        auto stream                = c10::cuda::getCurrentCUDAStream();
        const auto blocks          = ::cuda::ceil_div<int64_t>(count, 128);
        rpc_projection_bwd_kernel<<<blocks, 128, 0, stream>>>(
            means.const_data_ptr<float>(),
            covars.const_data_ptr<float>(),
            camera.const_data_ptr<double>(),
            origin.const_data_ptr<double>(),
            geodetic.const_data_ptr<double>(),
            v_means2d ? v_means2d->const_data_ptr<double>() : nullptr,
            v_covars2d ? v_covars2d->const_data_ptr<double>() : nullptr,
            v_geodetic ? v_geodetic->const_data_ptr<double>() : nullptr,
            v_means.data_ptr<float>(),
            v_covars.data_ptr<float>(),
            shared_gradient ? partial.data_ptr<double>() : nullptr,
            camera_requires_grad,
            origin_requires_grad,
            offset,
            count
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
} // namespace

void launch_rpc_projection_fwd_kernel(
    // inputs
    const at::Tensor means,  // [N, 3]
    const at::Tensor covars, // [N, 3, 3]
    const at::Tensor camera, // [90]
    const at::Tensor origin, // [3]
    double blur,
    // outputs
    at::Tensor means2d,  // [N, 2]
    at::Tensor covars2d, // [N, 2, 2]
    at::Tensor geodetic, // [N, 3]
    at::Tensor status    // [N]
)
{
    const int64_t n      = means.size(0);
    const int64_t offset = 0, count = n;
    auto stream = c10::cuda::getCurrentCUDAStream();
    if(count)
    {
        const auto blocks = ::cuda::ceil_div<int64_t>(count, 128);
        rpc_projection_fwd_kernel<<<blocks, 128, 0, stream>>>(
            means.const_data_ptr<float>(),
            covars.const_data_ptr<float>(),
            camera.const_data_ptr<double>(),
            origin.const_data_ptr<double>(),
            means2d.data_ptr<double>(),
            covars2d.data_ptr<double>(),
            geodetic.data_ptr<double>(),
            status.data_ptr<uint8_t>(),
            blur,
            offset,
            count
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void launch_rpc_projection_fwd_kernels(
    // inputs
    const at::Tensor means,  // [N, 3]
    const at::Tensor covars, // [N, 3, 3]
    const at::Tensor camera, // [90]
    const at::Tensor origin, // [3]
    double blur,
    // outputs
    at::Tensor means2d,  // [N, 2]
    at::Tensor covars2d, // [N, 2, 2]
    at::Tensor geodetic, // [N, 3]
    at::Tensor status    // [N]
)
{
    const int64_t n = means.size(0);
    for(const auto device_id: c10::irange(c10::cuda::device_count()))
    {
        C10_CUDA_CHECK(cudaSetDevice(device_id));
        auto stream                = c10::cuda::getCurrentCUDAStream(device_id);
        const auto [offset, count] = partition::range(n, device_id);
        if(count)
        {
            const auto blocks = ::cuda::ceil_div<int64_t>(count, 128);
            rpc_projection_fwd_kernel<<<blocks, 128, 0, stream>>>(
                means.const_data_ptr<float>(),
                covars.const_data_ptr<float>(),
                camera.const_data_ptr<double>(),
                origin.const_data_ptr<double>(),
                means2d.data_ptr<double>(),
                covars2d.data_ptr<double>(),
                geodetic.data_ptr<double>(),
                status.data_ptr<uint8_t>(),
                blur,
                offset,
                count
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }
    merge_streams();
}

void launch_rpc_projection_bwd_kernel(
    // fwd inputs
    const at::Tensor means,  // [N, 3]
    const at::Tensor covars, // [N, 3, 3]
    const at::Tensor camera, // [90]
    const at::Tensor origin, // [3]
    // fwd outputs
    const at::Tensor geodetic, // [N, 3]
    // grad outputs
    const at::optional<at::Tensor> v_means2d,  // [N, 2]
    const at::optional<at::Tensor> v_covars2d, // [N, 2, 2]
    const at::optional<at::Tensor> v_geodetic, // [N, 3]
    bool camera_requires_grad,
    bool origin_requires_grad,
    // grad inputs
    at::Tensor v_means,  // [N, 3]
    at::Tensor v_covars, // [N, 3, 3]
    at::Tensor shared    // [93]: packed camera and origin gradients
)
{
    launch_rpc_projection_bwd(
        means,
        covars,
        camera,
        origin,
        geodetic,
        v_means2d,
        v_covars2d,
        v_geodetic,
        camera_requires_grad,
        origin_requires_grad,
        v_means,
        v_covars,
        shared,
        0,
        geodetic.size(0)
    );
}

void launch_rpc_projection_bwd_kernels(
    // fwd inputs
    const at::Tensor means,  // [N, 3]
    const at::Tensor covars, // [N, 3, 3]
    const at::Tensor camera, // [90]
    const at::Tensor origin, // [3]
    // fwd outputs
    const at::Tensor geodetic, // [N, 3]
    // grad outputs
    const at::optional<at::Tensor> v_means2d,  // [N, 2]
    const at::optional<at::Tensor> v_covars2d, // [N, 2, 2]
    const at::optional<at::Tensor> v_geodetic, // [N, 3]
    bool camera_requires_grad,
    bool origin_requires_grad,
    // grad inputs
    at::Tensor v_means,  // [N, 3]
    at::Tensor v_covars, // [N, 3, 3]
    at::Tensor shared    // [93]: packed camera and origin gradients
)
{
    const bool shared_gradient = camera_requires_grad || origin_requires_grad;
    std::vector<double *> partials(c10::cuda::device_count(), nullptr);
    for(const auto device_id: c10::irange(c10::cuda::device_count()))
    {
        C10_CUDA_CHECK(cudaSetDevice(device_id));
        at::Tensor partial;
        if(shared_gradient)
        {
            auto stream        = c10::cuda::getCurrentCUDAStream(device_id);
            const auto options = geodetic.options().device(c10::DeviceType::CUDA, device_id);
            C10_CUDA_CHECK(cudaMallocAsync(&partials[device_id], 93 * sizeof(double), stream));
            C10_CUDA_CHECK(cudaMemsetAsync(partials[device_id], 0, 93 * sizeof(double), stream));
            partial = at::from_blob(partials[device_id], {93}, options);
        }
        const auto [offset, count] = partition::range(geodetic.size(0), device_id);
        launch_rpc_projection_bwd(
            means,
            covars,
            camera,
            origin,
            geodetic,
            v_means2d,
            v_covars2d,
            v_geodetic,
            camera_requires_grad,
            origin_requires_grad,
            v_means,
            v_covars,
            partial,
            offset,
            count
        );
    }
    if(shared_gradient)
    {
        std::vector<at::Tensor> partial_views;
        partial_views.reserve(partials.size());
        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            C10_CUDA_CHECK(cudaSetDevice(device_id));
            const auto options = geodetic.options().device(c10::DeviceType::CUDA, device_id);
            partial_views.push_back(at::from_blob(partials[device_id], {93}, options));
        }
        torch::cuda::nccl::all_reduce(partial_views, partial_views);
        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            C10_CUDA_CHECK(cudaSetDevice(device_id));
            auto stream                = c10::cuda::getCurrentCUDAStream(device_id);
            const auto [offset, count] = partition::range(int64_t(93), device_id);
            if(count)
            {
                C10_CUDA_CHECK(cudaMemcpyAsync(
                    shared.data_ptr<double>() + offset,
                    partials[device_id] + offset,
                    count * sizeof(double),
                    cudaMemcpyDeviceToDevice,
                    stream
                ));
            }
            C10_CUDA_CHECK(cudaFreeAsync(partials[device_id], stream));
        }
    }
    merge_streams();
}
} // namespace gsplat
#endif // GSPLAT_BUILD_3DGS || GSPLAT_BUILD_3DGUT
