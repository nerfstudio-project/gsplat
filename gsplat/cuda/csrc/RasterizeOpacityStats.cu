// SPDX-License-Identifier: Apache-2.0

#include "Config.h"

#if GSPLAT_BUILD_3DGS

#    include <ATen/ops/zeros.h>
#    include <torch/library.h>

#    include "RasterizeContributingLaunch.cuh"

namespace gsplat
{
namespace
{
    // Walk the same accepted hits as the RGB renderer. The ordinary backward
    // already sums opacity gradients across pixels, losing their second moment.
    template<uint32_t P>
    struct OpacityStats
    {
        const vec3 *colors;
        const float *opacities;
        const vec3 *render;
        const vec3 *grad;
        const bool *mask;
        vec4 *stats;
        int64_t n_gaussians;

        int32_t first_gaussian;
        float T[P];
        vec3 front[P];

        __device__ void init_image(uint32_t image, uint32_t width, uint32_t height)
        {
            first_gaussian        = image * n_gaussians;
            colors               += first_gaussian;
            opacities            += first_gaussian;
            const int64_t offset  = static_cast<int64_t>(image) * width * height;
            render               += offset;
            grad                 += offset;
            if(mask)
            {
                mask += offset;
            }
        }

        __device__ void init_shared(void *) { }

        __device__ int32_t local_id(int32_t g) const
        {
            // Dense IDs include the image index. All views share one stats row per Gaussian.
            return g - first_gaussian;
        }

        __device__ float transmittance(uint32_t p) const
        {
            return T[p];
        }

        __device__ void finalize(uint32_t, uint32_t, int32_t) { }

        int64_t extra_shmem_bytes(uint32_t) const
        {
            return 0;
        }

        __device__ void init(uint32_t p, uint32_t, int32_t)
        {
            T[p]     = 1.f;
            front[p] = vec3(0.f);
        }

        __device__ void on_hit(uint32_t p, uint32_t, int32_t pixel, int32_t g, float alpha, float before, float after)
        {
            T[p] = after;
            if(mask && !mask[pixel])
            {
                return;
            }

            // Removing the accumulated foreground leaves this hit and everything
            // behind it. Differentiate the blend with respect to its pixel alpha.
            const vec3 color  = colors[g];
            const vec3 slope  = (before * color - (render[pixel] - front[p])) / (1.f - alpha);
            front[p]         += (alpha * before) * color;

            // Alpha is linear opacity times the Gaussian falloff until it saturates.
            const float opacity = opacities[g];
            const float d
                = alpha < MAX_ALPHA || opacity <= MAX_ALPHA ? glm::dot(slope, grad[pixel]) * alpha / opacity : 0.f;
            const float sensitivity = opacity * (slope.x + slope.y + slope.z);

            atomicAdd(&stats[g].x, 1.f);
            atomicAdd(&stats[g].y, d);
            atomicAdd(&stats[g].z, d * d);
            atomicAdd(&stats[g].w, sensitivity * sensitivity);
        }
    };

    at::Tensor rasterize_opacity_stats(
        const at::Tensor &means2d,
        const at::Tensor &conics,
        const at::Tensor &opacities,
        const at::Tensor &offsets,
        const at::Tensor &ids,
        const at::Tensor &colors,
        const at::Tensor &render,
        const at::Tensor &grad,
        const std::optional<at::Tensor> &mask,
        int64_t tile_size
    )
    {
        DEVICE_GUARD(means2d);
        TORCH_CHECK(tile_size == 4 || tile_size == 16, "Expected tile size 4 or 16");
        TORCH_CHECK(render.dim() == 4 && render.size(0) > 0 && render.size(3) == 3, "Expected a batch of RGB images");
        const auto images = render.size(0);
        const auto h = render.size(1), w = render.size(2), n = means2d.size(1);
        TORCH_CHECK(w > 0 && h > 0, "Expected a nonempty image");

        auto check = [&](const at::Tensor &t, at::IntArrayRef shape, at::ScalarType dtype)
        {
            CHECK_INPUT(t);
            TORCH_CHECK(t.device() == means2d.device() && t.scalar_type() == dtype, "Unexpected device or dtype");
            TORCH_CHECK(t.sizes() == shape, "Expected ", shape, ", got ", t.sizes());
        };
        check(means2d, {images, n, 2}, at::kFloat);
        check(conics, {images, n, 3}, at::kFloat);
        check(opacities, {images, n}, at::kFloat);
        check(offsets, {images, (h + tile_size - 1) / tile_size, (w + tile_size - 1) / tile_size}, at::kLong);
        check(ids, {ids.numel()}, at::kInt);
        check(colors, {images, n, 3}, at::kFloat);
        check(render, {images, h, w, 3}, at::kFloat);
        check(grad, render.sizes(), at::kFloat);
        if(mask)
        {
            check(*mask, {images, h, w}, at::kBool);
        }

        auto stats = at::zeros({n, 4}, means2d.options());
        launch_contributing_dense(
            means2d,
            conics,
            opacities,
            images,
            w,
            h,
            tile_size,
            offsets,
            ids,
            [&]<uint32_t P>()
            {
                return OpacityStats<P>{
                    reinterpret_cast<const vec3 *>(colors.const_data_ptr<float>()),
                    opacities.const_data_ptr<float>(),
                    reinterpret_cast<const vec3 *>(render.const_data_ptr<float>()),
                    reinterpret_cast<const vec3 *>(grad.const_data_ptr<float>()),
                    mask ? mask->const_data_ptr<bool>() : nullptr,
                    reinterpret_cast<vec4 *>(stats.data_ptr<float>()),
                    n
                };
            }
        );
        return stats;
    }
} // namespace

TORCH_LIBRARY_FRAGMENT(gsplat, m)
{
    m.def(
        "rasterize_opacity_stats(Tensor means2d, Tensor conics, Tensor opacities, Tensor offsets, Tensor ids, "
        "Tensor colors, Tensor render, Tensor grad, Tensor? mask, int tile_size) -> Tensor",
        torch::dispatch(c10::DispatchKey::CUDA, &rasterize_opacity_stats)
    );
}
} // namespace gsplat

#endif
