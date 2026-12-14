# SPDX-License-Identifier: Apache-2.0
"""Accumulate RGB importance across training cameras in bounded batches."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from gsplat import (
    build_sparse_tile_layout,
    rasterization,
    rasterize_contributing_gaussian_ids_sparse,
    rasterize_num_contributing_gaussians,
    spherical_harmonics,
)

from .scoring import _score_contributors

# Each hit needs three float64 channels. Bound each padded RGB buffer to 96 MiB.
_MAX_PADDED_HITS = 4 * 1024 * 1024


@dataclass(frozen=True)
class ScoringView:
    """One fixed training camera with an optional [H, W] valid-pixel mask."""

    viewmat: Tensor  # [4, 4], world to camera
    K: Tensor  # [3, 3], intrinsics at the scoring resolution
    width: int
    height: int
    mask: Tensor | None = None
    background: Tensor | None = None  # [3], defaults to black


def _tile_ranges(
    depths: list[int], tile_size: int, max_tiles: int
) -> Iterator[tuple[int, int]]:
    """Group consecutive nonempty tiles so their intersections form one slice."""
    start = 0
    while start < len(depths):
        if depths[start] == 0:
            start += 1
            continue
        stop = start
        peak = 0
        limit = min(start + max_tiles, len(depths))
        while stop < limit and depths[stop]:
            peak = max(peak, depths[stop])
            if (stop - start + 1) * tile_size**2 * peak > _MAX_PADDED_HITS:
                break
            stop += 1
        if stop == start:
            raise ValueError("A single tile exceeds the contributor budget")
        yield start, stop
        start = stop


def _accumulate_view(
    scores: Tensor,
    info: dict[str, Any],
    colors: Tensor,
    background: Tensor,
    mask: Tensor | None,
    scale: float,
    max_tiles: int,
) -> None:
    width, height = info["width"], info["height"]
    size, tw, th = info["tile_size"], info["tile_width"], info["tile_height"]
    projection = (info["means2d"], info["conics"], info["opacities"])
    offsets, flatten_ids = info["isect_offsets"], info["flatten_ids"]
    counts, alpha = rasterize_num_contributing_gaussians(
        *projection, offsets, flatten_ids, width, height, size
    )
    if mask is not None:
        counts.masked_fill_(~mask.to(counts.device), 0)

    # Zero padding excludes the unused part of the right and bottom tiles.
    padded = F.pad(counts[0], (0, tw * size - width, 0, th * size - height))
    tiles = padded.view(th, size, tw, size).transpose(1, 2).reshape(-1, size, size)
    depths = tiles.amax(dim=(1, 2)).tolist()

    # Dense offsets give tile starts. Append the final end for the sparse API.
    offsets = F.pad(offsets.flatten().long(), (0, 1), value=len(flatten_ids))
    bounds = offsets.tolist()
    for start, stop in _tile_ranges(depths, size, max_tiles):
        tile, y, x = torch.where(tiles[start:stop] > 0)
        tile += start
        y += (tile // tw) * size
        x += (tile % tw) * size
        pixels = torch.stack([y, x], dim=-1).int()
        active, _, bits, cumsum, pixel_map = build_sparse_tile_layout(
            pixels, pixels.new_zeros(len(pixels)), 1, size, tw, th
        )
        # Every tile in this range contributes. Rebase its intersection offsets
        # to the batch slice and preserve the renderer's exact depth order.
        first, last = bounds[start], bounds[stop]
        rows, weights = rasterize_contributing_gaussian_ids_sparse(
            *projection,
            active,
            offsets[start : stop + 1] - first,
            flatten_ids[first:last],
            bits,
            cumsum,
            pixel_map,
            counts[0, y, x],
            width,
            height,
            size,
            tw,
            th,
        )
        _score_contributors(
            rows, weights, alpha[0, y, x], colors, background, out=scores, scale=scale
        )


@torch.no_grad()
def score_teacher(
    views: Mapping[str, ScoringView],
    weights_by_filename: Mapping[str, float],
    *,
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    opacities: Tensor,
    sh_coeffs: Tensor,
    sh_degree: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    max_tiles: int = 64,
) -> Tensor:
    """Score every teacher row in float64, visiting training filenames in order.

    Supply the same activated scales, opacities and SH inputs as for classic
    RGB rasterization. Cameras are independent of the training sampler.
    """
    if max_tiles <= 0:
        raise ValueError("max_tiles must be positive")
    if not views or views.keys() != weights_by_filename.keys():
        raise ValueError("Expected one coverage weight per training view")

    scores = means.new_zeros(len(means), dtype=torch.float64)
    for name in sorted(views):
        view = views[name]
        if view.mask is not None and (
            view.mask.dtype != torch.bool
            or view.mask.shape != (view.height, view.width)
        ):
            raise ValueError(f"Expected a boolean [H, W] mask for {name!r}")
        viewmats = view.viewmat.to(means)[None]
        background = (
            means.new_zeros(3) if view.background is None else view.background.to(means)
        )
        # Evaluate SH once for both the render and the contributor reduction.
        colors = spherical_harmonics(sh_degree, means, viewmats, sh_coeffs)[0]
        colors.add_(0.5).clamp_min_(0.0)
        _, _, info = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmats,
            Ks=view.K.to(means)[None],
            width=view.width,
            height=view.height,
            near_plane=near_plane,
            far_plane=far_plane,
            packed=False,
            backgrounds=background[None],
        )
        scale = weights_by_filename[name] / math.sqrt(view.width * view.height)
        _accumulate_view(scores, info, colors, background, view.mask, scale, max_tiles)
        del info  # Release this projection before rendering the next camera.
    return scores
