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

"""Satellite gradient clone/split.

The score is the rpcgs_min viewport gradient of the projected means. Gaussians
below the threshold are left alone. The highest scores that still fit under
the cap are cloned, or split when their longest axis exceeds the spacing
``sqrt(footprint / N)``. Flip clones of the top fraction by splatted ``L_N``
live here too. ``DefaultStrategy`` is not used.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .strategy.ops import duplicate, flip_sign_clone, prune_long_axis, remove, split

GRADIENT_THRESHOLD = 0.0002


class ViewportDensity:
    """Accumulates one normalised viewport gradient per visible Gaussian."""

    def __init__(self) -> None:
        self.total: Tensor | None = None
        self.count: Tensor | None = None

    def reset(self, count: int, device: torch.device, dtype: torch.dtype) -> None:
        self.total = torch.zeros(count, device=device, dtype=dtype)
        self.count = torch.zeros(count, device=device, dtype=dtype)

    def pad(self, added: int) -> None:
        if added <= 0 or self.total is None or self.count is None:
            return
        zeros = torch.zeros(added, device=self.total.device, dtype=self.total.dtype)
        self.total = torch.cat((self.total, zeros))
        self.count = torch.cat((self.count, zeros))

    @torch.no_grad()
    def observe(
        self,
        means2d: Tensor,
        radius: Tensor,
        width: int,
        height: int,
        pixels: Tensor | None = None,
    ) -> None:
        """Add one view. ``means2d.grad`` is in pixels; the score matches rpcgs_min.

        With no ``pixels``, visibility is the full frame and the score is the
        gradient norm. Passing the view's pixel grid uses that grid's bounding
        box and multiplies by ``len(pixels) / (width * height)``. A dense grid
        of every pixel is the same score.
        """

        if means2d.grad is None:
            return
        count = means2d.shape[0]
        if self.total is None or self.total.shape[0] != count:
            self.reset(count, means2d.device, means2d.dtype)
        assert self.total is not None and self.count is not None
        if pixels is None:
            lower = means2d.new_tensor([0.0, 0.0])
            upper = means2d.new_tensor([float(width - 1), float(height - 1)])
            area_scale = 1.0
        else:
            grid = pixels.reshape(-1, 2).to(means2d.device, dtype=means2d.dtype)
            lower = grid.min(dim=0).values
            upper = grid.max(dim=0).values
            area_scale = float(grid.shape[0]) / float(width * height)
        reach = radius.to(means2d.dtype)
        if reach.ndim == 1:
            reach = reach[:, None]
        centre = means2d.detach()
        visible = ((centre + reach >= lower) & (centre - reach <= upper)).all(dim=-1)
        scaled = means2d.grad[:, :2] * means2d.new_tensor([width / 2.0, height / 2.0])
        score = torch.linalg.norm(scaled, dim=-1) * area_scale
        self.total[visible] = self.total[visible] + score[visible]
        self.count[visible] = self.count[visible] + 1.0


@torch.no_grad()
def gradient_adapt(
    params: torch.nn.ParameterDict,
    optimizers: dict[str, torch.optim.Optimizer],
    state: dict[str, Tensor],
    total: Tensor,
    count: Tensor,
    *,
    footprint: float,
    cap: int,
    threshold: float = GRADIENT_THRESHOLD,
    prune_opacity: float = 0.005,
    extent: float | None = None,
    prune_large: bool = False,
    noise_layout: str = "batch",
) -> None:
    """Clone or split the highest gradients that fit in ``cap``, then prune.

    Each selected Gaussian adds one Gaussian: a clone adds a copy, and a split
    replaces one Gaussian with two. Scores below ``threshold`` are not used.
    """

    if footprint <= 0 or cap < 1 or threshold < 0:
        raise ValueError("footprint, cap, and threshold must be positive")
    device = params["means"].device
    population = params["means"].shape[0]
    scales = torch.exp(params["scales"])
    spacing = math.sqrt(footprint / max(population, 1))
    score = total / count.clamp_min(1.0)
    eligible = torch.where(count > 0)[0]
    candidates = eligible[score[eligible] >= threshold]
    capacity = max(0, int(cap) - population)
    if capacity == 0 or candidates.numel() == 0:
        chosen = candidates[:0]
    else:
        chosen = candidates[score[candidates].argsort(descending=True)[:capacity]]
    large = (
        scales[chosen].amax(dim=-1) > spacing
        if chosen.numel()
        else chosen.new_zeros(0, dtype=torch.bool)
    )
    clone_index = chosen[~large] if chosen.numel() else chosen
    split_index = chosen[large] if chosen.numel() else chosen
    if clone_index.numel():
        mask = torch.zeros(population, dtype=torch.bool, device=device)
        mask[clone_index] = True
        duplicate(params, optimizers, state, mask)
    if split_index.numel():
        mask = torch.zeros(params["means"].shape[0], dtype=torch.bool, device=device)
        mask[split_index] = True
        split(
            params,
            optimizers,
            state,
            mask,
            noise_layout=noise_layout,
            selection=split_index if noise_layout == "point" else None,
        )
    opacity = torch.sigmoid(params["opacities"])
    prune = opacity < prune_opacity
    if int(prune.sum()) < opacity.numel() and bool(prune.any()):
        remove(params, optimizers, state, prune)
    if prune_large and extent is not None and params["means"].shape[0] > 0:
        prune_long_axis(params, optimizers, state, extent)


def flip_parents(err: Tensor, wsum: Tensor, fraction: float, room: int) -> Tensor:
    """Covered Gaussians with the highest mean splatted ``L_N``, rpcgs_min ``FlipDensifier``.

    ``K = min(max(1, round(fraction * covered)), room)``. Nothing is chosen when
    no Gaussian is covered or there is no room under the cap.
    """

    covered = torch.where(wsum > 1e-6)[0]
    if covered.numel() == 0 or room <= 0:
        return covered[:0]
    count = min(max(1, int(round(fraction * covered.numel()))), int(room))
    score = err[covered] / wsum[covered]
    return covered[score.argsort(descending=True)[:count]]


@torch.no_grad()
def flip_top_fraction(
    params: nn.ParameterDict,
    optimizers: dict[str, torch.optim.Optimizer],
    err: Tensor,
    wsum: Tensor,
    *,
    fraction: float,
    cap: int,
) -> int:
    """Clone the top ``fraction`` by mean ``L_N``. Only the clone's sign is negated."""

    population = params["means"].shape[0]
    parents = flip_parents(err, wsum, fraction, int(cap) - population)
    if parents.numel() == 0:
        return 0
    mask = torch.zeros(population, dtype=torch.bool, device=params["means"].device)
    mask[parents] = True
    return flip_sign_clone(params, optimizers, {}, mask)
