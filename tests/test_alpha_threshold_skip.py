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
"""Regression guards for the warp-level ALPHA_THRESHOLD null-class skip.

The optimized forward/query paths may skip a Gaussian for a warp only when
the original alpha predicate would reject every pixel sample in that warp.
The pure-Python test pins the log-domain threshold equivalence and its
conservative margin; the CUDA test compares the rasterizer against a scalar
reference using the original predicate, including samples immediately on both
sides of the boundary.
"""

import math

import numpy as np
import pytest
import torch

from gsplat.cuda._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)

SIGMA_MARGIN = 1e-4


def _old_valid(opac: float, sigma: float) -> bool:
    if sigma < 0.0:
        return False
    alpha = min(MAX_ALPHA, opac * math.exp(-sigma))
    return alpha >= ALPHA_THRESHOLD


def _fast_valid(opac: float, sigma: float) -> bool:
    if opac < ALPHA_THRESHOLD:
        return False
    if not math.isfinite(opac):
        return _old_valid(opac, sigma)
    cutoff = math.log(opac / ALPHA_THRESHOLD)
    if sigma < 0.0 or sigma > cutoff + SIGMA_MARGIN:
        return False
    return _old_valid(opac, sigma)


def test_sigma_cutoff_matches_alpha_threshold_semantics():
    for opac in [
        ALPHA_THRESHOLD,
        ALPHA_THRESHOLD * (1.0 + 1e-6),
        0.01,
        0.5,
        0.99,
        1.0,
        1.5,
    ]:
        cutoff = math.log(opac / ALPHA_THRESHOLD)
        for delta in [
            -2.0,
            -10.0 * SIGMA_MARGIN,
            -SIGMA_MARGIN,
            0.0,
            SIGMA_MARGIN,
            10.0 * SIGMA_MARGIN,
            2.0,
        ]:
            sigma = cutoff + delta
            assert _fast_valid(opac, sigma) == _old_valid(opac, sigma)

    # Just above/below the exact boundary falls through to the old predicate.
    for opac in [0.25, 0.5, 0.9]:
        cutoff = math.log(opac / ALPHA_THRESHOLD)
        for delta in [-1e-6, -1e-7, -1e-8, 0.0, 1e-8, 1e-7, 1e-6]:
            sigma = cutoff + delta
            assert _fast_valid(opac, sigma) == _old_valid(opac, sigma)

    # Finite opacities below the threshold are never valid.
    for opac in [0.0, -0.1, ALPHA_THRESHOLD * 0.5]:
        for sigma in [-1.0, 0.0, 1.0, 100.0]:
            assert _fast_valid(opac, sigma) == _old_valid(opac, sigma)

    # Non-finite opacities must fall back to the original predicate.
    assert _fast_valid(float("nan"), 0.0) == _old_valid(float("nan"), 0.0)
    assert _fast_valid(float("inf"), 0.0) == _old_valid(float("inf"), 0.0)
    assert _fast_valid(float("inf"), 8.0) == _old_valid(float("inf"), 8.0)


def _make_boundary_scene(device):
    width = height = 16

    # G1 is just above threshold at pixel (7, 5); G2 is just below at pixel
    # (12, 5); G3 sits exactly on the threshold at pixel (0, 0); G4/G5 are
    # always invalid (sub-threshold opacity / negative opacity). G0 is a normal
    # broad Gaussian that makes the transmittance non-trivial.
    cutoff = math.log(0.5 / ALPHA_THRESHOLD)
    sigma_above = cutoff - 1e-3
    sigma_below = cutoff + 1e-3
    conic_above = 2.0 * sigma_above / 4.0  # dx = -2 at pixel (7, 5)
    conic_below = 2.0 * sigma_below / 4.0  # dx = -2 at pixel (12, 5)

    means2d = torch.tensor(
        [
            [
                [8.5, 8.5],  # G0 normal broad
                [5.5, 5.5],  # G1 boundary above
                [10.5, 5.5],  # G2 boundary below
                [0.5, 0.5],  # G3 exact threshold at pixel (0, 0)
                [14.5, 2.5],  # G4 low opacity
                [2.5, 14.5],  # G5 negative opacity
            ]
        ],
        device=device,
        dtype=torch.float32,
    )
    conics = torch.tensor(
        [
            [
                [0.08, 0.0, 0.08],
                [conic_above, 0.0, conic_above],
                [conic_below, 0.0, conic_below],
                [0.1, 0.0, 0.1],
                [0.08, 0.0, 0.08],
                [0.08, 0.0, 0.08],
            ]
        ],
        device=device,
        dtype=torch.float32,
    )
    colors = torch.tensor(
        [
            [
                [0.3, 0.4, 0.5],
                [10.0, 0.0, 0.0],
                [0.0, 10.0, 0.0],
                [0.0, 0.0, 10.0],
                [0.0, 10.0, 10.0],
                [10.0, 10.0, 0.0],
            ]
        ],
        device=device,
        dtype=torch.float32,
    )
    opacities = torch.tensor(
        [
            [
                0.6,
                0.5,
                0.5,
                ALPHA_THRESHOLD,
                ALPHA_THRESHOLD * 0.5,
                -0.5,
            ]
        ],
        device=device,
        dtype=torch.float32,
    )
    # Depth order puts the boundary samples before the broad Gaussian.
    depths = torch.tensor(
        [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]], device=device, dtype=torch.float32
    )
    radii = torch.full((1, 6, 2), 16, dtype=torch.int32, device=device)
    return width, height, means2d, conics, colors, opacities, depths, radii


def _scalar_reference(width, height, means2d, conics, colors, opacities, depths):
    # Every Gaussian covers this 16x16 scene, so the kernel order within every
    # tile is the global depth order.
    order = torch.argsort(depths[0]).detach().cpu().tolist()
    m = means2d[0].detach().cpu().numpy()
    c = conics[0].detach().cpu().numpy()
    col = colors[0].detach().cpu().numpy()
    op = opacities[0].detach().cpu().numpy()

    ref_colors = np.zeros((height, width, 3), dtype=np.float32)
    ref_alphas = np.zeros((height, width, 1), dtype=np.float32)
    ref_counts = np.zeros((height, width), dtype=np.int32)
    for y in range(height):
        for x in range(width):
            px, py = float(x) + 0.5, float(y) + 0.5
            T = 1.0
            acc = np.zeros(3, dtype=np.float32)
            count = 0
            for g in order:
                dx = float(m[g, 0]) - px
                dy = float(m[g, 1]) - py
                a, b, cz = float(c[g, 0]), float(c[g, 1]), float(c[g, 2])
                sigma = 0.5 * (a * dx * dx + cz * dy * dy) + b * dx * dy
                vis = math.exp(-sigma)
                alpha = min(MAX_ALPHA, float(op[g]) * vis)
                if sigma < 0.0 or alpha < ALPHA_THRESHOLD:
                    continue
                next_T = T * (1.0 - alpha)
                if next_T <= TRANSMITTANCE_THRESHOLD:
                    break
                acc += (alpha * T) * col[g]
                T = next_T
                count += 1
            ref_colors[y, x] = acc
            ref_alphas[y, x, 0] = 1.0 - T
            ref_counts[y, x] = count
    return ref_colors, ref_alphas, ref_counts


def _all_pixels(width, height, device):
    rows, cols = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    pixels = torch.stack([rows.flatten(), cols.flatten()], dim=-1).to(torch.int32)
    image_ids = torch.zeros((pixels.shape[0],), dtype=torch.int32, device=device)
    return pixels.contiguous(), image_ids


def _sparse_layout(means2d, radii, depths, pixels, image_ids, tile_size):
    from gsplat import build_sparse_tile_layout, isect_tiles_sparse

    width = height = 16
    tw = th = math.ceil(width / tile_size)
    (
        active_tiles,
        active_tile_mask,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
    ) = build_sparse_tile_layout(pixels, image_ids, 1, tile_size, tw, th)
    tile_offsets, sparse_flatten = isect_tiles_sparse(
        means2d,
        radii,
        depths,
        active_tile_mask,
        active_tiles,
        1,
        tile_size,
        tw,
        th,
    )
    return (
        active_tiles,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_offsets,
        sparse_flatten,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="rasterizer is CUDA-only")
@pytest.mark.parametrize("tile_size", [4, 16])
def test_rasterize_boundary_samples_match_scalar_reference(tile_size):
    from gsplat import (
        isect_offset_encode,
        isect_tiles,
        rasterize_to_pixels,
    )

    device = torch.device("cuda:0")
    (
        width,
        height,
        means2d,
        conics,
        colors,
        opacities,
        depths,
        radii,
    ) = _make_boundary_scene(device)
    tw = th = math.ceil(width / tile_size)

    _tiles_per_gauss, isect_ids, flatten_ids = isect_tiles(
        means2d, radii, depths, tile_size, tw, th, n_images=1
    )
    isect_offsets = isect_offset_encode(isect_ids, 1, tw, th)
    colors_out, alphas_out = rasterize_to_pixels(
        means2d,
        conics,
        colors,
        opacities,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
    )

    ref_colors, ref_alphas, _ = _scalar_reference(
        width, height, means2d, conics, colors, opacities, depths
    )

    torch.testing.assert_close(
        colors_out[0].cpu(),
        torch.from_numpy(ref_colors),
        atol=1e-4,
        rtol=1e-4,
    )
    torch.testing.assert_close(
        alphas_out[0].cpu(),
        torch.from_numpy(ref_alphas),
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="rasterizer is CUDA-only")
@pytest.mark.parametrize("tile_size", [4, 16])
@pytest.mark.parametrize("subset", ["all", "one"])
def test_sparse_boundary_matches_dense(tile_size, subset):
    from gsplat import (
        isect_offset_encode,
        isect_tiles,
        rasterize_to_pixels,
        rasterize_to_pixels_sparse,
    )

    device = torch.device("cuda:0")
    (
        width,
        height,
        means2d,
        conics,
        colors,
        opacities,
        depths,
        radii,
    ) = _make_boundary_scene(device)
    tw = th = math.ceil(width / tile_size)

    _tiles_per_gauss, isect_ids, flatten_ids = isect_tiles(
        means2d, radii, depths, tile_size, tw, th, n_images=1
    )
    isect_offsets = isect_offset_encode(isect_ids, 1, tw, th)
    dense_colors, dense_alphas = rasterize_to_pixels(
        means2d,
        conics,
        colors,
        opacities,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
    )

    if subset == "all":
        pixels, image_ids = _all_pixels(width, height, device)
    else:
        pixels = torch.tensor([[5, 8]], dtype=torch.int32, device=device)
        image_ids = torch.zeros((1,), dtype=torch.int32, device=device)
    (
        active_tiles,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_offsets,
        sparse_flatten,
    ) = _sparse_layout(means2d, radii, depths, pixels, image_ids, tile_size)
    sparse_colors, sparse_alphas = rasterize_to_pixels_sparse(
        means2d,
        conics,
        colors,
        opacities,
        image_ids,
        active_tiles,
        tile_offsets,
        sparse_flatten,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        width,
        height,
        tile_size,
        tw,
        th,
    )

    rows, cols = pixels[:, 0].long(), pixels[:, 1].long()
    torch.testing.assert_close(
        sparse_colors,
        dense_colors[0, rows, cols],
        atol=1e-4,
        rtol=1e-4,
    )
    torch.testing.assert_close(
        sparse_alphas,
        dense_alphas[0, rows, cols],
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="rasterizer is CUDA-only")
@pytest.mark.parametrize("tile_size", [4, 16])
def test_contributing_boundary_matches_scalar(tile_size):
    from gsplat import (
        isect_offset_encode,
        isect_tiles,
        rasterize_num_contributing_gaussians,
        rasterize_num_contributing_gaussians_sparse,
    )

    device = torch.device("cuda:0")
    (
        width,
        height,
        means2d,
        conics,
        colors,
        opacities,
        depths,
        radii,
    ) = _make_boundary_scene(device)
    tw = th = math.ceil(width / tile_size)

    _tiles_per_gauss, isect_ids, flatten_ids = isect_tiles(
        means2d, radii, depths, tile_size, tw, th, n_images=1
    )
    isect_offsets = isect_offset_encode(isect_ids, 1, tw, th)
    dense_counts, dense_alphas = rasterize_num_contributing_gaussians(
        means2d,
        conics,
        opacities,
        isect_offsets,
        flatten_ids,
        width,
        height,
        tile_size,
    )

    _, ref_alphas, ref_counts = _scalar_reference(
        width, height, means2d, conics, colors, opacities, depths
    )
    assert torch.equal(dense_counts[0].cpu(), torch.from_numpy(ref_counts)), (
        dense_counts[0].cpu(),
        ref_counts,
    )
    torch.testing.assert_close(
        dense_alphas[0].cpu(),
        torch.from_numpy(ref_alphas[..., 0]),
        atol=1e-4,
        rtol=1e-4,
    )

    pixels, image_ids = _all_pixels(width, height, device)
    (
        active_tiles,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_offsets,
        sparse_flatten,
    ) = _sparse_layout(means2d, radii, depths, pixels, image_ids, tile_size)
    sparse_counts, sparse_alphas = rasterize_num_contributing_gaussians_sparse(
        means2d,
        conics,
        opacities,
        active_tiles,
        tile_offsets,
        sparse_flatten,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        width,
        height,
        tile_size,
        tw,
        th,
    )
    rows, cols = pixels[:, 0].long(), pixels[:, 1].long()
    assert torch.equal(sparse_counts, dense_counts[0, rows, cols])
    torch.testing.assert_close(
        sparse_alphas,
        dense_alphas[0, rows, cols],
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="rasterizer is CUDA-only")
def test_rasterize_overflowing_det_keeps_valid_pixel():
    """Regression: overflow in conic det must not collapse the warp mask."""
    from gsplat import (
        isect_offset_encode,
        isect_tiles,
        rasterize_num_contributing_gaussians,
        rasterize_num_contributing_gaussians_sparse,
        rasterize_to_pixels,
        rasterize_to_pixels_sparse,
    )

    device = torch.device("cuda:0")
    means2d = torch.tensor([[[8.4, 5.5]]], device=device, dtype=torch.float32)
    # det = 1000 * 1e36 overflows float32 to +inf. The pixel (8, 5) still has
    # sigma = 0.5 * 1000 * 0.1^2 = 5.0 < log(1 / ALPHA_THRESHOLD), so it is a
    # valid contributor in the original predicate.
    conics = torch.tensor([[[1000.0, 0.0, 1e36]]], device=device, dtype=torch.float32)
    colors = torch.ones((1, 1, 3), device=device, dtype=torch.float32)
    opacities = torch.ones((1, 1), device=device, dtype=torch.float32)
    depths = torch.ones((1, 1), device=device, dtype=torch.float32)
    radii = torch.full((1, 1, 2), 16, dtype=torch.int32, device=device)

    expected = torch.tensor(math.exp(-5.0), dtype=torch.float32)
    assert float(expected) > ALPHA_THRESHOLD

    _tiles_per_gauss, isect_ids, flatten_ids = isect_tiles(
        means2d, radii, depths, 16, 1, 1, n_images=1
    )
    isect_offsets = isect_offset_encode(isect_ids, 1, 1, 1)
    colors_out, alphas_out = rasterize_to_pixels(
        means2d,
        conics,
        colors,
        opacities,
        16,
        16,
        16,
        isect_offsets,
        flatten_ids,
    )
    torch.testing.assert_close(
        alphas_out[0, 5, 8, 0].cpu(), expected, atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        colors_out[0, 5, 8].cpu(), expected.expand(3), atol=1e-4, rtol=1e-4
    )

    counts, contrib_alphas = rasterize_num_contributing_gaussians(
        means2d,
        conics,
        opacities,
        isect_offsets,
        flatten_ids,
        16,
        16,
        16,
    )
    assert int(counts[0, 5, 8]) == 1
    torch.testing.assert_close(
        contrib_alphas[0, 5, 8].cpu(), expected, atol=1e-4, rtol=1e-4
    )

    pixels, image_ids = _all_pixels(16, 16, device)
    (
        active_tiles,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_offsets,
        sparse_flatten,
    ) = _sparse_layout(means2d, radii, depths, pixels, image_ids, 16)
    sparse_colors, sparse_alphas = rasterize_to_pixels_sparse(
        means2d,
        conics,
        colors,
        opacities,
        image_ids,
        active_tiles,
        tile_offsets,
        sparse_flatten,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        16,
        16,
        16,
        1,
        1,
    )
    idx = 5 * 16 + 8
    torch.testing.assert_close(
        sparse_alphas[idx, 0].cpu(), expected, atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        sparse_colors[idx].cpu(), expected.expand(3), atol=1e-4, rtol=1e-4
    )

    sparse_counts, sparse_contrib_alphas = rasterize_num_contributing_gaussians_sparse(
        means2d,
        conics,
        opacities,
        active_tiles,
        tile_offsets,
        sparse_flatten,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        16,
        16,
        16,
        1,
        1,
    )
    assert int(sparse_counts[idx]) == 1
    torch.testing.assert_close(
        sparse_contrib_alphas[idx].cpu(), expected, atol=1e-4, rtol=1e-4
    )
