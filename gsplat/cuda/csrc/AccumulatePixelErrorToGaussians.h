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
#include <tuple>

namespace gsplat
{
// Accumulate pixel errors and weights onto Gaussians using alpha blending.
std::tuple<at::Tensor, at::Tensor> accumulate_pixel_error_to_gaussians(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    const at::Tensor &pixel_error,
    int64_t width,
    int64_t height
);

std::tuple<at::Tensor, at::Tensor> accumulate_pixel_error_to_gaussians_privateuseone(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    const at::Tensor &pixel_error,
    int64_t width,
    int64_t height
);

void launch_accumulate_pixel_error_to_gaussians_kernel(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    const at::Tensor &pixel_error,
    int64_t width,
    int64_t height,
    at::Tensor &err,
    at::Tensor &wsum
);

void launch_accumulate_pixel_error_to_gaussians_kernels(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    const at::Tensor &pixel_error,
    int64_t width,
    int64_t height,
    at::Tensor &err,
    at::Tensor &wsum
);
} // namespace gsplat
