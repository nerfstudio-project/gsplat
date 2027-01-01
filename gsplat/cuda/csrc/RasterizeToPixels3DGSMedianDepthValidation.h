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
#include <c10/util/Exception.h>

#include <cstdint>
#include <limits>

#include "RasterizeToPixels3DGSMedianDepth.h"

namespace gsplat::median_depth
{
inline void check_tensor(const at::Tensor &tensor, const at::Tensor &means, at::ScalarType dtype, const char *name)
{
    TORCH_CHECK(tensor.is_cuda() || tensor.is_privateuseone(), name, " must be a CUDA or PrivateUse1 tensor");
    TORCH_CHECK(tensor.device() == means.device(), name, " must be on the same device as means");
    TORCH_CHECK(tensor.layout() == c10::kStrided && tensor.is_contiguous(), name, " must be dense and contiguous");
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " must have dtype ", dtype);
}

// The compositor and error accumulator share TILE_SIZE-pixel tiles and int32 offsets
// with an end sentinel, unlike the standard rasterization intersection layout.
inline void check_raster_inputs(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    int64_t width,
    int64_t height
)
{
    check_tensor(means, means, at::kFloat, "means");
    check_tensor(conic, means, at::kFloat, "conic");
    check_tensor(opacity, means, at::kFloat, "opacity");
    check_tensor(ids, means, at::kInt, "ids");
    check_tensor(offsets, means, at::kInt, "offsets");
    TORCH_CHECK(means.dim() == 2 && means.size(1) == 2, "means must have shape [N, 2]");
    const int64_t n = means.size(0);
    TORCH_CHECK(conic.sizes() == at::IntArrayRef({n, 3}), "conic must have shape [N, 3]");
    TORCH_CHECK(opacity.sizes() == at::IntArrayRef({n}), "opacity must have shape [N]");
    TORCH_CHECK(ids.dim() == 1, "ids must be one-dimensional");
    TORCH_CHECK(width > 0 && height > 0, "width and height must be positive");
    constexpr int64_t max_index = std::numeric_limits<int>::max();
    TORCH_CHECK(
        width <= max_index - TILE_MASK && height <= max_index - TILE_MASK && width <= max_index / height,
        "image dimensions exceed the kernel's 32-bit indexing limit"
    );
    TORCH_CHECK(
        conic.numel() <= max_index && ids.numel() <= max_index,
        "Gaussian or intersection count exceeds the kernel's 32-bit indexing limit"
    );
    const int64_t tiles = ((width + TILE_MASK) / TILE_SIZE) * ((height + TILE_MASK) / TILE_SIZE);
    TORCH_CHECK(
        offsets.sizes() == at::IntArrayRef({tiles + 1}), "offsets must have one entry per tile plus an end offset"
    );
}
} // namespace gsplat::median_depth
