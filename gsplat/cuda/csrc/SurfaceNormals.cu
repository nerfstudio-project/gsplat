/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Config.h"

#if GSPLAT_BUILD_3DGS || GSPLAT_BUILD_3DGUT
#    include "Common.h"
#    include "ImagePartition.h"
#    include <ATen/Functions.h>
#    include <c10/cuda/CUDAException.h>
#    include <c10/cuda/CUDAStream.h>
#    include <c10/util/irange.h>
#    include <torch/library.h>
#    include <climits>

namespace gsplat
{
namespace
{
    using DepthImage  = at::PackedTensorAccessor64<const float, 3, at::RestrictPtrTraits>;
    using VectorImage = at::PackedTensorAccessor64<const float, 4, at::RestrictPtrTraits>;

    struct Pixel
    {
        int b, y, x;
    };

    __device__ Pixel image_pixel(int H, int W, int tile_offset)
    {
        const int columns = (W + 15) / 16, rows = (H + 15) / 16;
        const int tile = tile_offset + blockIdx.x;
        return {
            tile / (rows * columns),
            tile / columns % rows * 16 + int(threadIdx.x) / 16,
            tile % columns * 16 + int(threadIdx.x) % 16
        };
    }

    __device__ vec3 ray_point(DepthImage depth, VectorImage rays, int b, int y, int x)
    {
        vec3 result;
        for(int c = 0; c < 3; ++c)
        {
            result[c] = __fadd_rn(rays[b][y][x][c], __fmul_rn(depth[b][y][x], rays[b][y][x][c + 3]));
        }
        return result;
    }

    __device__ bool finite_point(vec3 point)
    {
        return isfinite(point.x) && isfinite(point.y) && isfinite(point.z);
    }

    __device__ bool normal_vectors(DepthImage depth, VectorImage rays, Pixel p, vec3 &dx, vec3 &dy)
    {
        if(p.y == 0 || p.x == 0 || p.y + 1 == depth.size(1) || p.x + 1 == depth.size(2))
        {
            return false;
        }
        const vec3 down  = ray_point(depth, rays, p.b, p.y + 1, p.x);
        const vec3 up    = ray_point(depth, rays, p.b, p.y - 1, p.x);
        const vec3 right = ray_point(depth, rays, p.b, p.y, p.x + 1);
        const vec3 left  = ray_point(depth, rays, p.b, p.y, p.x - 1);
        dx               = down - up;
        dy               = right - left;
        return finite_point(down) && finite_point(up) && finite_point(right) && finite_point(left);
    }

    __device__ vec3 direction(VectorImage rays, Pixel p)
    {
        return vec3(rays[p.b][p.y][p.x][3], rays[p.b][p.y][p.x][4], rays[p.b][p.y][p.x][5]);
    }

    __global__ void surface_normals_fwd_kernel(
        DepthImage depth, VectorImage rays, float *normals, bool *valid, int tile_offset
    )
    {
        const int H = depth.size(1), W = depth.size(2);
        const Pixel p = image_pixel(H, W, tile_offset);
        if(p.y >= H || p.x >= W)
        {
            return;
        }
        const int64_t index = (int64_t(p.b) * H + p.y) * W + p.x;
        vec3 dx, dy, normal(0.f);
        const bool usable = normal_vectors(depth, rays, p, dx, dy);
        if(usable)
        {
            const vec3 cross   = glm::cross(dx, dy);
            const float length = glm::length(cross);
            normal             = cross / (length < 1e-12f ? 1e-12f : length);
            if(glm::dot(normal, direction(rays, p)) > 0.f)
            {
                normal = -normal;
            }
        }
        for(int c = 0; c < 3; ++c)
        {
            normals[index * 3 + c] = normal[c];
        }
        valid[index] = usable;
    }

    __global__ void surface_normals_partials_kernel(
        DepthImage depth, VectorImage rays, VectorImage grad_normals, float *partials, int tile_offset
    )
    {
        const int H = depth.size(1), W = depth.size(2);
        const Pixel p = image_pixel(H, W, tile_offset);
        if(p.y >= H || p.x >= W)
        {
            return;
        }
        const int64_t index = (int64_t(p.b) * H + p.y) * W + p.x;
        vec3 dx, dy, gx(0.f), gy(0.f);
        if(normal_vectors(depth, rays, p, dx, dy))
        {
            const vec3 cross   = glm::cross(dx, dy);
            const float length = glm::length(cross);
            const float denom  = length < 1e-12f ? 1e-12f : length;
            const vec3 unit    = cross / denom;
            vec3 grad(grad_normals[p.b][p.y][p.x][0], grad_normals[p.b][p.y][p.x][1], grad_normals[p.b][p.y][p.x][2]);
            if(glm::dot(unit, direction(rays, p)) > 0.f)
            {
                grad = -grad;
            }
            const vec3 grad_cross = (grad - (length >= 1e-12f ? unit * glm::dot(unit, grad) : vec3(0.f))) / denom;
            gx                    = glm::cross(dy, grad_cross);
            gy                    = glm::cross(grad_cross, dx);
        }
        for(int c = 0; c < 3; ++c)
        {
            partials[index * 6 + c]     = gx[c];
            partials[index * 6 + 3 + c] = gy[c];
        }
    }

    __global__ void surface_normals_gather_kernel(
        VectorImage rays, const float *partials, float *grad_depth, int tile_offset
    )
    {
        const int H = rays.size(1), W = rays.size(2);
        const Pixel p = image_pixel(H, W, tile_offset);
        if(p.y >= H || p.x >= W)
        {
            return;
        }
        const int64_t index = (int64_t(p.b) * H + p.y) * W + p.x;
        vec3 grad_point(0.f);
        for(int c = 0; c < 3; ++c)
        {
            if(p.y > 0)
            {
                grad_point[c] += partials[(index - W) * 6 + c];
            }
            if(p.y + 1 < H)
            {
                grad_point[c] -= partials[(index + W) * 6 + c];
            }
            if(p.x > 0)
            {
                grad_point[c] += partials[(index - 1) * 6 + 3 + c];
            }
            if(p.x + 1 < W)
            {
                grad_point[c] -= partials[(index + 1) * 6 + 3 + c];
            }
        }
        // Invalid ray points have no incident valid stencils.
        grad_depth[index] = grad_point == vec3(0.f) ? 0.f : glm::dot(grad_point, direction(rays, p));
    }

    void check_inputs(const at::Tensor &depth, const at::Tensor &rays)
    {
        CHECK_DENSE(depth);
        CHECK_DENSE(rays);
        TORCH_CHECK(
            depth.dim() == 3 && depth.size(0) > 0 && depth.size(1) >= 3 && depth.size(2) >= 3,
            "depth must be [B,H,W], H and W >= 3"
        );
        TORCH_CHECK(
            depth.size(1) < INT_MAX - 15 && depth.size(2) < INT_MAX - 15 && depth.numel() <= INT_MAX,
            "image dimensions exceed kernel limits"
        );
        TORCH_CHECK(
            depth.scalar_type() == at::kFloat
                && rays.scalar_type() == at::kFloat
                && rays.device() == depth.device()
                && rays.sizes() == at::IntArrayRef({depth.size(0), depth.size(1), depth.size(2), 6}),
            "rays must be float32 [B,H,W,6] on the float32 depth device"
        );
        TORCH_CHECK(!rays.requires_grad(), "surface_normals requires fixed ray textures");
    }

    void check_gradient(const at::Tensor &depth, const at::Tensor &grad)
    {
        CHECK_DENSE(grad);
        TORCH_CHECK(
            grad.device() == depth.device()
                && grad.scalar_type() == at::kFloat
                && grad.sizes() == at::IntArrayRef({depth.size(0), depth.size(1), depth.size(2), 3}),
            "grad_normals must be float32 [B,H,W,3] on the depth device"
        );
    }

    std::tuple<at::Tensor, at::Tensor> surface_normals_fwd(const at::Tensor &depth, const at::Tensor &rays)
    {
        check_inputs(depth, rays);
        DEVICE_GUARD(depth);
        const int B = depth.size(0), H = depth.size(1), W = depth.size(2);
        auto normals          = at::empty({B, H, W, 3}, depth.options());
        auto valid            = at::empty({B, H, W}, depth.options().dtype(at::kBool));
        const int blocks      = B * ((H + 15) / 16) * ((W + 15) / 16);
        constexpr int threads = 256;
        auto stream           = c10::cuda::getCurrentCUDAStream();
        surface_normals_fwd_kernel<<<blocks, threads, 0, stream>>>(
            depth.packed_accessor64<const float, 3, at::RestrictPtrTraits>(),
            rays.packed_accessor64<const float, 4, at::RestrictPtrTraits>(),
            normals.data_ptr<float>(),
            valid.data_ptr<bool>(),
            0
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {normals, valid};
    }

    std::tuple<at::Tensor, at::Tensor> surface_normals_fwd_privateuseone(
        const at::Tensor &depth, const at::Tensor &rays
    )
    {
        check_inputs(depth, rays);
        const int B = depth.size(0), H = depth.size(1), W = depth.size(2);
        auto normals          = at::empty({B, H, W, 3}, depth.options());
        auto valid            = at::empty({B, H, W}, depth.options().dtype(at::kBool));
        constexpr int threads = 256;
        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            C10_CUDA_CHECK(cudaSetDevice(device_id));
            auto stream      = c10::cuda::getCurrentCUDAStream(device_id);
            const auto tiles = imageBlockChunk(B, H, W, device_id);
            if(tiles.count)
            {
                const int blocks = tiles.count;
                surface_normals_fwd_kernel<<<blocks, threads, 0, stream>>>(
                    depth.packed_accessor64<const float, 3, at::RestrictPtrTraits>(),
                    rays.packed_accessor64<const float, 4, at::RestrictPtrTraits>(),
                    normals.data_ptr<float>(),
                    valid.data_ptr<bool>(),
                    tiles.offset
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        }
        merge_streams();
        return {normals, valid};
    }

    at::Tensor surface_normals_bwd(const at::Tensor &depth, const at::Tensor &rays, const at::Tensor &grad)
    {
        check_inputs(depth, rays);
        check_gradient(depth, grad);
        DEVICE_GUARD(depth);
        const int B = depth.size(0), H = depth.size(1), W = depth.size(2);
        auto partials         = at::empty({B, H, W, 6}, depth.options());
        auto output           = at::empty({B, H, W}, depth.options());
        const int blocks      = B * ((H + 15) / 16) * ((W + 15) / 16);
        constexpr int threads = 256;
        auto stream           = c10::cuda::getCurrentCUDAStream();
        surface_normals_partials_kernel<<<blocks, threads, 0, stream>>>(
            depth.packed_accessor64<const float, 3, at::RestrictPtrTraits>(),
            rays.packed_accessor64<const float, 4, at::RestrictPtrTraits>(),
            grad.packed_accessor64<const float, 4, at::RestrictPtrTraits>(),
            partials.data_ptr<float>(),
            0
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        surface_normals_gather_kernel<<<blocks, threads, 0, stream>>>(
            rays.packed_accessor64<const float, 4, at::RestrictPtrTraits>(),
            partials.const_data_ptr<float>(),
            output.data_ptr<float>(),
            0
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return output;
    }

    at::Tensor surface_normals_bwd_privateuseone(
        const at::Tensor &depth, const at::Tensor &rays, const at::Tensor &grad
    )
    {
        check_inputs(depth, rays);
        check_gradient(depth, grad);
        const int B = depth.size(0), H = depth.size(1), W = depth.size(2);
        auto partials         = at::empty({B, H, W, 6}, depth.options());
        auto output           = at::empty({B, H, W}, depth.options());
        constexpr int threads = 256;
        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            C10_CUDA_CHECK(cudaSetDevice(device_id));
            auto stream      = c10::cuda::getCurrentCUDAStream(device_id);
            const auto tiles = imageBlockChunk(B, H, W, device_id);
            if(tiles.count)
            {
                const int blocks = tiles.count;
                surface_normals_partials_kernel<<<blocks, threads, 0, stream>>>(
                    depth.packed_accessor64<const float, 3, at::RestrictPtrTraits>(),
                    rays.packed_accessor64<const float, 4, at::RestrictPtrTraits>(),
                    grad.packed_accessor64<const float, 4, at::RestrictPtrTraits>(),
                    partials.data_ptr<float>(),
                    tiles.offset
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        }
        // The gather reads one halo row of partials from the neighboring owner.
        merge_streams();
        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            C10_CUDA_CHECK(cudaSetDevice(device_id));
            auto stream      = c10::cuda::getCurrentCUDAStream(device_id);
            const auto tiles = imageBlockChunk(B, H, W, device_id);
            if(tiles.count)
            {
                const int blocks = tiles.count;
                surface_normals_gather_kernel<<<blocks, threads, 0, stream>>>(
                    rays.packed_accessor64<const float, 4, at::RestrictPtrTraits>(),
                    partials.const_data_ptr<float>(),
                    output.data_ptr<float>(),
                    tiles.offset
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
    m.def("surface_normals(Tensor depth, Tensor rays) -> (Tensor, Tensor)");
    m.def("surface_normals_bwd(Tensor depth, Tensor rays, Tensor grad_normals) -> Tensor");
}

TORCH_LIBRARY_IMPL(gsplat, CUDA, m)
{
    m.impl("surface_normals", &gsplat::surface_normals_fwd);
    m.impl("surface_normals_bwd", &gsplat::surface_normals_bwd);
}

TORCH_LIBRARY_IMPL(gsplat, PrivateUse1, m)
{
    m.impl("surface_normals", &gsplat::surface_normals_fwd_privateuseone);
    m.impl("surface_normals_bwd", &gsplat::surface_normals_bwd_privateuseone);
}
#endif
