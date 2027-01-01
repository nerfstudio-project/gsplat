// Copyright Contributors to the OpenVDB Project
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <torch/types.h>

namespace gsplat
{
// Stage contiguous NCHW CPU or same-backend GPU storage without changing shape or dtype.
// No source gradients. PrivateUse1 assigns full-width tile rows to each GPU. Pinned CPU
// sources must stay alive and unchanged until the copies finish on the current CUDA streams.
at::Tensor stage_image_for_rendering_cuda(const at::Tensor &image, c10::Device device);
at::Tensor stage_image_for_rendering_privateuseone(const at::Tensor &image, c10::Device device);
} // namespace gsplat
