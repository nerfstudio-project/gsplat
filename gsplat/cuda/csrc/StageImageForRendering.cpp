// Copyright Contributors to the OpenVDB Project
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Config.h"
#if GSPLAT_BUILD_LOSSES
#    include "StageImageForRendering.h"
#    include <ATen/core/dispatch/Dispatcher.h>
#    include <torch/library.h>

namespace
{
at::Tensor stage_image_for_rendering(const at::Tensor &image, c10::Device device)
{
    TORCH_CHECK_VALUE(
        device.is_cuda() || device.type() == c10::DeviceType::PrivateUse1,
        "Image copy requires a CUDA or DGX destination"
    );
    // Select the destination backend instead of dispatching on the CPU source.
    const auto key = device.is_cuda() ? c10::DispatchKey::CUDA : c10::DispatchKey::PrivateUse1;
    static auto op = c10::Dispatcher::singleton()
                         .findSchemaOrThrow("gsplat::stage_image_for_rendering", "")
                         .typed<at::Tensor(const at::Tensor &, c10::Device)>();
    return op.redispatch(c10::DispatchKeySet(key), image, device);
}
} // namespace

TORCH_LIBRARY_FRAGMENT(gsplat, m)
{
    m.def("stage_image_for_rendering(Tensor image, Device device) -> Tensor");
}

TORCH_LIBRARY_IMPL(gsplat, BackendSelect, m)
{
    m.impl("stage_image_for_rendering", &stage_image_for_rendering);
}

TORCH_LIBRARY_IMPL(gsplat, CUDA, m)
{
    m.impl("stage_image_for_rendering", &gsplat::stage_image_for_rendering_cuda);
}

TORCH_LIBRARY_IMPL(gsplat, PrivateUse1, m)
{
    m.impl("stage_image_for_rendering", &gsplat::stage_image_for_rendering_privateuseone);
}
#endif
