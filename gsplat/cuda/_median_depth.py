# SPDX-FileCopyrightText: Copyright 2024-2026 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared tensor preparation for median-depth rasterization."""

import torch
from torch import Tensor

from ._constants import ALPHA_THRESHOLD


@torch.no_grad()
def _median_depth_tile_inputs(
    means: Tensor,
    covariance: Tensor,
    opacity: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Prepare binning centers, integer radii, and unmasked output radii."""
    c00, c11, c01 = covariance[:, 0, 0], covariance[:, 1, 1], covariance[:, 0, 1]
    mid = 0.5 * (c00 + c11)
    det = c00 * c11 - c01 * c01
    disc = torch.sqrt((mid * mid - det).clamp(min=0.1))
    radius = torch.ceil(3 * torch.sqrt((mid + disc).clamp(min=0)))
    radii = torch.where(opacity < ALPHA_THRESHOLD, torch.zeros_like(radius), radius)
    radii = radii.to(torch.int32)[:, None].expand(-1, 2)
    # For integer radii, floor((mean + radius + 15) / 16) is equivalent to
    # ceil((floor(mean) + radius) / 16). Floor only the binning centers to
    # preserve the median-depth tile bounds; rasterization uses the originals.
    return means.floor().float(), radii, radius.float()


def _inverse_cov2d(covariance: Tensor) -> Tensor:
    a = covariance[:, 0, 0]
    b = covariance[:, 0, 1]
    d = covariance[:, 1, 1]
    det = (a * d - b * b).clamp(min=1e-12)
    return torch.stack((d, -b, a), dim=-1) / det[:, None]
