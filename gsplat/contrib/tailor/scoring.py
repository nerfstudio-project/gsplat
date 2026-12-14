# SPDX-License-Identifier: Apache-2.0
"""Single-view RGB importance for a fixed set of teacher contributions."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from gsplat import (
    rasterize_contributing_gaussian_ids,
    rasterize_num_contributing_gaussians,
    spherical_harmonics,
)


def _sum_behind(values: Tensor) -> Tensor:
    """Sum strictly later contributors along the front-to-back axis."""
    return values.flip(-2).cumsum(-2).flip(-2) - values


def _score_contributors(
    ids: Tensor,
    weights: Tensor,
    accumulated_alpha: Tensor,
    colors: Tensor,
    background: Tensor,
    *,
    out: Tensor | None = None,
    scale: float = 1.0,
) -> Tensor:
    """Add scaled squared RGB changes per teacher row from padded hits."""
    scores = colors.new_zeros(len(colors), dtype=torch.float64) if out is None else out
    if ids.numel() == 0:
        return scores

    valid = ids >= 0
    rows = ids[valid].long()
    rgb = colors.new_zeros((*ids.shape, 3))
    rgb[valid] = colors[rows]

    # Native weights are T_before * alpha_i. Normalize the remaining radiance
    # by its own transmittance to recover the color seen behind each hit.
    weight = weights.double().unsqueeze(-1)
    background_weight = (1.0 - accumulated_alpha.double())[..., None, None]
    transmittance = _sum_behind(weight) + background_weight
    radiance = _sum_behind(weight * rgb) + background_weight * background
    color_behind = radiance / transmittance
    delta = weight * (rgb - color_behind)
    scores.index_add_(0, rows, delta.square().sum(dim=-1)[valid], alpha=scale)
    return scores


@torch.no_grad()
def score_view(
    info: dict[str, Any],
    *,
    means: Tensor,
    viewmat: Tensor,
    sh_coeffs: Tensor,
    sh_degree: int,
    background: Tensor | None = None,
) -> Tensor:
    """Return unweighted RGB importance per Gaussian for one small image.

    Use the metadata from a classic RGB render with ``packed=False``, its
    [N, 3] means, [4, 4] world-to-camera matrix, [N, K, 3] SH coefficients,
    active degree and [3] background (default black).

    The dense query pads every pixel to the largest contributor count.
    Scores use the teacher's recorded hits. Removing an occluder in a new
    render can expose additional hits after early termination.
    """
    if info["means2d"].shape != (1, len(means), 2):
        raise ValueError("Tailor scoring requires one view rendered with packed=False")

    projection = (
        info["means2d"],
        info["conics"],
        info["opacities"],
        info["isect_offsets"],
        info["flatten_ids"],
        info["width"],
        info["height"],
        info["tile_size"],
    )
    counts, alpha = rasterize_num_contributing_gaussians(*projection)
    ids, weights = rasterize_contributing_gaussian_ids(*projection, counts)

    # Match the renderer's SH visibility mask, color bias and lower clamp.
    sh = spherical_harmonics(
        sh_degree, means, viewmat[None], sh_coeffs, masks=(info["radii"] > 0).all(-1)
    )
    colors = (sh[0] + 0.5).clamp_min(0.0)
    if background is None:
        background = colors.new_zeros(3)
    return _score_contributors(ids, weights, alpha, colors, background)
