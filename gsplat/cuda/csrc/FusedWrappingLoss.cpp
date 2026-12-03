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
#if GSPLAT_BUILD_LOSSES
#    include "FusedWrappingLoss.h"
#    include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(gsplat, m)
{
    m.def(
        "fused_wrapping_loss(Tensor rgb, Tensor target_rgb, Tensor variance, Tensor normals, "
        "Tensor target_normals, Tensor alpha, float l1_weight=0.8, float ssim_weight=0.2, "
        "float distortion_weight=0.0001, float normal_weight=0.05, float min_alpha=0.5, "
        "bool strict=True, bool normalize_target=False, bool return_pixel_error=False, "
        "Tensor? axis_normals=None, float axis_weight=0.0) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    );
    m.def(
        "fused_wrapping_loss_bwd(Tensor rgb, Tensor target_rgb, Tensor variance, Tensor normals, "
        "Tensor target_normals, Tensor alpha, Tensor stats, Tensor dmu, Tensor dsigma, "
        "Tensor dcross, Tensor grad_loss, float l1_weight, float ssim_weight, "
        "float distortion_weight, float normal_weight, float min_alpha, bool strict, "
        "bool normalize_target, bool compute_grad_rgb=True, bool compute_grad_variance=True, "
        "bool compute_grad_normals=True, bool compute_grad_target_normals=True, "
        "Tensor? axis_normals=None, float axis_weight=0.0, bool compute_grad_axis_normals=True) "
        "-> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
    );
}

TORCH_LIBRARY_IMPL(gsplat, CUDA, m)
{
    m.impl("fused_wrapping_loss", &gsplat::fused_wrapping_loss);
    m.impl("fused_wrapping_loss_bwd", &gsplat::fused_wrapping_loss_bwd);
}

TORCH_LIBRARY_IMPL(gsplat, PrivateUse1, m)
{
    m.impl("fused_wrapping_loss", &gsplat::fused_wrapping_loss_privateuseone);
    m.impl("fused_wrapping_loss_bwd", &gsplat::fused_wrapping_loss_bwd_privateuseone);
}
#endif
