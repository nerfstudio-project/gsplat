/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#if defined(C10_API) || defined(TORCH_API)
#    error "CudaCompat.h must be included before Torch or ATen headers"
#endif

#include <cuda/cmath>
#include <cuda/std/functional>

// NVCC-generated MSVC host code can make the global cuda namespace ambiguous
// with c10::cuda after Torch headers are parsed. Capture only the CCCL names we
// need before that point and expose them under gsplat with their original leaf
// names. Keep this list selective rather than aliasing the complete namespace.
namespace gsplat
{
using ::cuda::ceil_div;

// This must be a concrete wrapper rather than a type alias: cudafe emits the
// canonical type name for kernel arguments, which would expose cuda::std::less
// to the same ambiguous lookup in generated MSVC host code.
template<typename T = void>
struct less : ::cuda::std::less<T>
{
};
} // namespace gsplat
