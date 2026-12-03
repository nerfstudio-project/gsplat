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
#include <torch/types.h>
#include <optional>
#include <tuple>

namespace gsplat
{
using WrappingLossForward = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;
using WrappingLossBackward = std::tuple<
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>>;

// Auxiliary forward outputs are saved by the registered autograd formula.
WrappingLossForward fused_wrapping_loss(
    const at::Tensor &rgb,
    const at::Tensor &target_rgb,
    const at::Tensor &variance,
    const at::Tensor &normals,
    const at::Tensor &target_normals,
    const at::Tensor &alpha,
    double l1_weight,
    double ssim_weight,
    double distortion_weight,
    double normal_weight,
    double min_alpha,
    bool strict,
    bool normalize_target,
    bool return_pixel_error,
    const std::optional<at::Tensor> &axis_normals,
    double axis_weight
);

WrappingLossForward fused_wrapping_loss_privateuseone(
    const at::Tensor &rgb,
    const at::Tensor &target_rgb,
    const at::Tensor &variance,
    const at::Tensor &normals,
    const at::Tensor &target_normals,
    const at::Tensor &alpha,
    double l1_weight,
    double ssim_weight,
    double distortion_weight,
    double normal_weight,
    double min_alpha,
    bool strict,
    bool normalize_target,
    bool return_pixel_error,
    const std::optional<at::Tensor> &axis_normals,
    double axis_weight
);
WrappingLossBackward fused_wrapping_loss_bwd(
    const at::Tensor &rgb,
    const at::Tensor &target_rgb,
    const at::Tensor &variance,
    const at::Tensor &normals,
    const at::Tensor &target_normals,
    const at::Tensor &alpha,
    const at::Tensor &stats,
    const at::Tensor &dmu,
    const at::Tensor &dsigma,
    const at::Tensor &dcross,
    const at::Tensor &grad_loss,
    double l1_weight,
    double ssim_weight,
    double distortion_weight,
    double normal_weight,
    double min_alpha,
    bool strict,
    bool normalize_target,
    bool compute_grad_rgb                       = true,
    bool compute_grad_variance                  = true,
    bool compute_grad_normals                   = true,
    bool compute_grad_target_normals            = true,
    const std::optional<at::Tensor> &axis_normals = std::nullopt,
    double axis_weight                          = 0.0,
    bool compute_grad_axis_normals              = true
);

WrappingLossBackward fused_wrapping_loss_bwd_privateuseone(
    const at::Tensor &rgb,
    const at::Tensor &target_rgb,
    const at::Tensor &variance,
    const at::Tensor &normals,
    const at::Tensor &target_normals,
    const at::Tensor &alpha,
    const at::Tensor &stats,
    const at::Tensor &dmu,
    const at::Tensor &dsigma,
    const at::Tensor &dcross,
    const at::Tensor &grad_loss,
    double l1_weight,
    double ssim_weight,
    double distortion_weight,
    double normal_weight,
    double min_alpha,
    bool strict,
    bool normalize_target,
    bool compute_grad_rgb                       = true,
    bool compute_grad_variance                  = true,
    bool compute_grad_normals                   = true,
    bool compute_grad_target_normals            = true,
    const std::optional<at::Tensor> &axis_normals = std::nullopt,
    double axis_weight                          = 0.0,
    bool compute_grad_axis_normals              = true
);
} // namespace gsplat
