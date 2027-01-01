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

#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace gsplat
{
namespace median_depth
{
    // Fixed tile layout shared by the compositor and pixel-error accumulator.
    static constexpr int TILE_SIZE  = 16;
    static constexpr int TILE_MASK  = TILE_SIZE - 1;
    static constexpr int TILE_SHIFT = __builtin_ctz(TILE_SIZE);
    static constexpr int CTA_SIZE   = TILE_SIZE * TILE_SIZE;
    static_assert((TILE_SIZE & TILE_MASK) == 0, "TILE_SIZE must be a power of 2 (TILE_MASK/TILE_SHIFT rely on this)");
} // namespace median_depth

// Feature compositor used by Gaussian Wrapping (Gomez, Guedon et al., arXiv:2604.07337).
// Projection happens before these calls; depth selects the first Gaussian
// where transmittance crosses 0.5.
// Seven image outputs followed by the packed output and rasterization state.
using RasterizeToPixels3DGSMedianDepthFwdResult = std::tuple<
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor
>;
using RasterizeToPixels3DGSMedianDepthBwdResult = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

RasterizeToPixels3DGSMedianDepthFwdResult rasterize_to_pixels_3dgs_median_depth_fwd(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &features,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    int64_t width,
    int64_t height
);

RasterizeToPixels3DGSMedianDepthFwdResult rasterize_to_pixels_3dgs_median_depth_fwd_privateuseone(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &features,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    int64_t width,
    int64_t height
);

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
);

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
);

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
);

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
);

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
    at::Tensor &grad_means,
    at::Tensor &grad_conic,
    at::Tensor &grad_features,
    at::Tensor &grad_opacity
);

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
    at::Tensor &grad_means,
    at::Tensor &grad_conic,
    at::Tensor &grad_features,
    at::Tensor &grad_opacity
);
} // namespace gsplat
