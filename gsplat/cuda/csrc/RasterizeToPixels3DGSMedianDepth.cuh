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

#include "RasterizeToPixels3DGSMedianDepth.h"

namespace gsplat::median_depth
{
// One thread loads each Gaussian; all pixels in the tile reuse its attributes.
// Separate feature planes give each warp a shared-memory broadcast while blending.
template<int F>
struct GaussianBatch
{
    int ids[CTA_SIZE];
    float mean[2][CTA_SIZE];
    float conic[3][CTA_SIZE];
    float opacity[CTA_SIZE];
    float feature[F][CTA_SIZE];

    inline __device__ void load(
        int slot, int id, const float *means, const float *conics, const float *features, const float *opacities
    )
    {
        ids[slot]     = id;
        mean[0][slot] = means[2 * id];
        mean[1][slot] = means[2 * id + 1];
#pragma unroll
        for(int c = 0; c < 3; ++c)
        {
            conic[c][slot] = conics[3 * id + c];
        }
        opacity[slot] = opacities[id];
#pragma unroll
        for(int c = 0; c < F; ++c)
        {
            feature[c][slot] = features[F * id + c];
        }
    }
};
} // namespace gsplat::median_depth
