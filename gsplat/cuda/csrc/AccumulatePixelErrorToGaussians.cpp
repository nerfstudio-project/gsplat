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
#    include <torch/library.h>

#    include "AccumulatePixelErrorToGaussians.h"
#    include "Common.h"
#    include "RasterizeToPixels3DGSMedianDepthValidation.h"
#    include "TorchUtils.h"

namespace gsplat
{
std::tuple<at::Tensor, at::Tensor> accumulate_pixel_error_to_gaussians(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    const at::Tensor &pixel_error,
    int64_t width,
    int64_t height
)
{
    median_depth::check_raster_inputs(means, conic, opacity, ids, offsets, width, height);
    median_depth::check_tensor(pixel_error, means, at::kFloat, "pixel_error");
    TORCH_CHECK(
        pixel_error.sizes() == at::IntArrayRef({width * height}), "pixel_error must have shape [height * width]"
    );
    DEVICE_GUARD(means);
    const int64_t n = means.size(0);
    auto err        = at::zeros({n}, means.options());
    auto wsum       = at::zeros({n}, means.options());
    launch_accumulate_pixel_error_to_gaussians_kernel(
        means, conic, opacity, ids, offsets, pixel_error, width, height, err, wsum
    );
    return {err, wsum};
}

std::tuple<at::Tensor, at::Tensor> accumulate_pixel_error_to_gaussians_privateuseone(
    const at::Tensor &means,
    const at::Tensor &conic,
    const at::Tensor &opacity,
    const at::Tensor &ids,
    const at::Tensor &offsets,
    const at::Tensor &pixel_error,
    int64_t width,
    int64_t height
)
{
    median_depth::check_raster_inputs(means, conic, opacity, ids, offsets, width, height);
    median_depth::check_tensor(pixel_error, means, at::kFloat, "pixel_error");
    TORCH_CHECK(
        pixel_error.sizes() == at::IntArrayRef({width * height}), "pixel_error must have shape [height * width]"
    );
    DEVICE_GUARD(means);
    const int64_t n = means.size(0);
    // Each Gaussian output is written once after reducing the device-local sums.
    auto err        = at::empty({n}, means.options());
    auto wsum       = at::empty({n}, means.options());
    launch_accumulate_pixel_error_to_gaussians_kernels(
        means, conic, opacity, ids, offsets, pixel_error, width, height, err, wsum
    );
    return {err, wsum};
}

void register_accumulate_pixel_error_to_gaussians_cuda_impl(torch::Library &m)
{
    m.impl("accumulate_pixel_error_to_gaussians", to_torch_op<&accumulate_pixel_error_to_gaussians>);
}

void register_accumulate_pixel_error_to_gaussians_privateuseone_impl(torch::Library &m)
{
    m.impl("accumulate_pixel_error_to_gaussians", to_torch_op<&accumulate_pixel_error_to_gaussians_privateuseone>);
}
} // namespace gsplat

#endif // GSPLAT_BUILD_3DGS
