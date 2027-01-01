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

#    include <ATen/Functions.h>

#    include <limits>

#    include "Common.h"
#    include "RasterizeToPixels3DGSMedianDepth.h"
#    include "RasterizeToPixels3DGSMedianDepthValidation.h"

namespace gsplat
{
namespace
{
    void check_features(const at::Tensor &features, const at::Tensor &means, int64_t pixels)
    {
        median_depth::check_tensor(features, means, at::kFloat, "features");
        TORCH_CHECK(
            features.dim() == 2
                && features.size(0) == means.size(0)
                && (features.size(1) == 9 || features.size(1) == 11),
            "features must have shape [N, C + 8] with C equal to 1 or 3"
        );
        constexpr int64_t max_index = std::numeric_limits<int>::max();
        TORCH_CHECK(
            features.numel() <= max_index && pixels <= max_index / (features.size(1) + 2),
            "feature or output size exceeds the kernel's 32-bit indexing limit"
        );
    }

    void check_backward_state(
        const at::Tensor &means,
        const at::Tensor &features,
        const at::Tensor &remaining,
        const at::Tensor &last,
        const at::Tensor &median_id,
        const at::Tensor &out,
        int64_t width,
        int64_t height
    )
    {
        median_depth::check_tensor(remaining, means, at::kFloat, "remaining");
        median_depth::check_tensor(last, means, at::kInt, "last");
        median_depth::check_tensor(median_id, means, at::kInt, "median_id");
        median_depth::check_tensor(out, means, at::kFloat, "out");
        TORCH_CHECK(
            remaining.sizes() == at::IntArrayRef({width * height}), "remaining must have shape [height * width]"
        );
        TORCH_CHECK(last.sizes() == at::IntArrayRef({width * height}), "last must have shape [height * width]");
        TORCH_CHECK(
            median_id.sizes() == at::IntArrayRef({width * height}), "median_id must have shape [height * width]"
        );
        TORCH_CHECK(
            out.sizes() == at::IntArrayRef({width * height, features.size(1) + 2}),
            "out must have shape [height * width, C + 10]"
        );
    }
} // namespace

RasterizeToPixels3DGSMedianDepthFwdResult rasterize_to_pixels_3dgs_median_depth_fwd(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &features,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    int64_t width,
    int64_t height
)
{
    median_depth::check_raster_inputs(means, conic, opacity, ids, offsets, width, height);
    check_features(features, means, width * height);
    DEVICE_GUARD(means);
    const int64_t channels = features.size(1) - 8;
    auto options           = means.options();
    auto out               = at::empty({height * width, channels + 10}, options);
    auto remaining         = at::empty({height * width}, options);
    auto last              = at::empty({height * width}, options.dtype(at::kInt));
    auto median_id         = at::empty({height * width}, options.dtype(at::kInt));
    auto contributors      = at::empty({height * width}, options.dtype(at::kInt));
    auto alpha             = at::empty({height, width, 1}, options);
    auto median_depth      = at::empty({height, width}, options);
    auto mean_depth        = at::empty({height, width}, options);
    auto variance          = at::empty({height, width}, options);
    launch_rasterize_to_pixels_3dgs_median_depth_fwd_kernel(
        means,
        conic,
        features,
        opacity,
        ids,
        offsets,
        width,
        height,
        out,
        alpha,
        median_depth,
        mean_depth,
        variance,
        remaining,
        last,
        median_id,
        contributors
    );
    return {
        out.slice(1, 0, channels).view({height, width, channels}),
        alpha,
        median_depth,
        mean_depth,
        variance,
        out.slice(1, channels + 1, channels + 4).view({height, width, 3}),
        out.slice(1, channels + 4, channels + 7).view({height, width, 3}),
        out,
        remaining,
        last,
        median_id,
        contributors
    };
}

RasterizeToPixels3DGSMedianDepthFwdResult rasterize_to_pixels_3dgs_median_depth_fwd_privateuseone(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &features,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    int64_t width,
    int64_t height
)
{
    median_depth::check_raster_inputs(means, conic, opacity, ids, offsets, width, height);
    check_features(features, means, width * height);
    DEVICE_GUARD(means);
    const int64_t channels = features.size(1) - 8;
    auto options           = means.options();
    auto out               = at::empty({height * width, channels + 10}, options);
    auto remaining         = at::empty({height * width}, options);
    auto last              = at::empty({height * width}, options.dtype(at::kInt));
    auto median_id         = at::empty({height * width}, options.dtype(at::kInt));
    auto contributors      = at::empty({height * width}, options.dtype(at::kInt));
    auto alpha             = at::empty({height, width, 1}, options);
    auto median_depth      = at::empty({height, width}, options);
    auto mean_depth        = at::empty({height, width}, options);
    auto variance          = at::empty({height, width}, options);
    launch_rasterize_to_pixels_3dgs_median_depth_fwd_kernels(
        means,
        conic,
        features,
        opacity,
        ids,
        offsets,
        width,
        height,
        out,
        alpha,
        median_depth,
        mean_depth,
        variance,
        remaining,
        last,
        median_id,
        contributors
    );
    return {
        out.slice(1, 0, channels).view({height, width, channels}),
        alpha,
        median_depth,
        mean_depth,
        variance,
        out.slice(1, channels + 1, channels + 4).view({height, width, 3}),
        out.slice(1, channels + 4, channels + 7).view({height, width, 3}),
        out,
        remaining,
        last,
        median_id,
        contributors
    };
}

RasterizeToPixels3DGSMedianDepthBwdResult rasterize_to_pixels_3dgs_median_depth_bwd(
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
    const std::optional<at::Tensor> &grad_axis_normal
)
{
    median_depth::check_raster_inputs(means, conic, opacity, ids, offsets, width, height);
    check_features(features, means, width * height);
    check_backward_state(means, features, remaining, last, median_id, out, width, height);
    DEVICE_GUARD(means);
    auto grad_means    = at::zeros_like(means);
    auto grad_conic    = at::zeros_like(conic);
    auto grad_features = at::zeros_like(features);
    auto grad_opacity  = at::zeros_like(opacity);
    launch_rasterize_to_pixels_3dgs_median_depth_bwd_kernel(
        means,
        conic,
        features,
        opacity,
        ids,
        offsets,
        remaining,
        last,
        median_id,
        out,
        width,
        height,
        grad_rgb,
        grad_alpha,
        grad_median_depth,
        grad_mean_depth,
        grad_variance,
        grad_normal,
        grad_axis_normal,
        grad_means,
        grad_conic,
        grad_features,
        grad_opacity
    );
    return {grad_means, grad_conic, grad_features, grad_opacity};
}

RasterizeToPixels3DGSMedianDepthBwdResult rasterize_to_pixels_3dgs_median_depth_bwd_privateuseone(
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
    const std::optional<at::Tensor> &grad_axis_normal
)
{
    median_depth::check_raster_inputs(means, conic, opacity, ids, offsets, width, height);
    check_features(features, means, width * height);
    check_backward_state(means, features, remaining, last, median_id, out, width, height);
    DEVICE_GUARD(means);
    auto grad_means    = at::empty_like(means);
    auto grad_conic    = at::empty_like(conic);
    auto grad_features = at::empty_like(features);
    auto grad_opacity  = at::empty_like(opacity);
    launch_rasterize_to_pixels_3dgs_median_depth_bwd_kernels(
        means,
        conic,
        features,
        opacity,
        ids,
        offsets,
        remaining,
        last,
        median_id,
        out,
        width,
        height,
        grad_rgb,
        grad_alpha,
        grad_median_depth,
        grad_mean_depth,
        grad_variance,
        grad_normal,
        grad_axis_normal,
        grad_means,
        grad_conic,
        grad_features,
        grad_opacity
    );
    return {grad_means, grad_conic, grad_features, grad_opacity};
}
} // namespace gsplat

#endif // GSPLAT_BUILD_3DGS
