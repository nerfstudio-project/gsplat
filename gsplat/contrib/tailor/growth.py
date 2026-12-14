# SPDX-License-Identifier: Apache-2.0
"""Collect per-pixel opacity gradients for Tailor."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from gsplat import spherical_harmonics


@torch.no_grad()
def track_statistics(params, state: dict[str, Any], info: dict[str, Any]) -> None:
    """Accumulate per-pixel opacity derivatives during a growth epoch."""
    sh = spherical_harmonics(
        info["sh_degree"],
        params["means"],
        torch.linalg.inv_ex(info["camtoworlds"]).inverse,
        torch.cat([params["sh0"], params["shN"]], dim=1),
        masks=(info["radii"] > 0).all(-1),
    )
    # Keep only detached tensors in the hook. The image gradient passes
    # through unchanged to gsplat's ordinary backward.
    inputs = (
        info["means2d"].detach().contiguous(),
        info["conics"].detach().contiguous(),
        info["opacities"].detach().contiguous(),
        info["isect_offsets"].long().contiguous(),
        info["flatten_ids"].contiguous(),
        (sh[0] + 0.5).clamp_min_(0),
        info["rgb"].detach().contiguous(),
    )
    mask = info.get("masks")
    if mask is not None:
        mask = mask.contiguous()
    tile_size = info["tile_size"]

    @torch.no_grad()
    def collect(grad: Tensor) -> None:
        stats = torch.ops.gsplat.rasterize_opacity_stats(
            *inputs, grad.contiguous(), mask, tile_size
        )
        if state["stats"] is None:
            state["stats"] = stats
        else:
            state["stats"].add_(stats)

    info["rgb"].register_hook(collect)
