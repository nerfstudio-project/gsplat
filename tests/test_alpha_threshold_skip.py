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
"""Regression guards for the warp-level ALPHA_THRESHOLD null-class skip."""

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
W = H = 16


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
        for delta in [-2.0, -1e-3, -SIGMA_MARGIN, 0.0, SIGMA_MARGIN, 1e-3, 2.0]:
            sigma = cutoff + delta
            assert _fast_valid(opac, sigma) == _old_valid(opac, sigma)

    for opac in [0.25, 0.5, 0.9]:
        cutoff = math.log(opac / ALPHA_THRESHOLD)
        for delta in [-1e-6, -1e-7, -1e-8, 0.0, 1e-8, 1e-7, 1e-6]:
            sigma = cutoff + delta
            assert _fast_valid(opac, sigma) == _old_valid(opac, sigma)

    for opac in [0.0, -0.1, ALPHA_THRESHOLD * 0.5]:
        for sigma in [-1.0, 0.0, 1.0, 100.0]:
            assert _fast_valid(opac, sigma) == _old_valid(opac, sigma)

    for opac in [float("nan"), float("inf")]:
        for sigma in [0.0, 8.0]:
            assert _fast_valid(opac, sigma) == _old_valid(opac, sigma)


def _make_boundary_scene(device):
    """16x16 scene with samples straddling the threshold and invalid inputs."""
    cutoff = math.log(0.5 / ALPHA_THRESHOLD)
    ca = 2.0 * (cutoff - 1e-3) / 4.0  # above at pixel (7, 5), dx = -2
    cb = 2.0 * (cutoff + 1e-3) / 4.0  # below at pixel (12, 5), dx = -2
    means = torch.tensor(
        [[[8.5, 8.5], [5.5, 5.5], [10.5, 5.5], [0.5, 0.5], [14.5, 2.5], [2.5, 14.5]]],
        device=device,
        dtype=torch.float32,
    )
    conics = torch.tensor(
        [
            [
                [0.08, 0.0, 0.08],
                [ca, 0.0, ca],
                [cb, 0.0, cb],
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
        [[0.6, 0.5, 0.5, ALPHA_THRESHOLD, ALPHA_THRESHOLD * 0.5, -0.5]],
        device=device,
        dtype=torch.float32,
    )
    depths = torch.tensor(
        [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]], device=device, dtype=torch.float32
    )
    radii = torch.full((1, 6, 2), 16, dtype=torch.int32, device=device)
    return means, conics, colors, opacities, depths, radii


def _scalar_reference(scene):
    m, c, col, op, depths, _ = scene
    order = torch.argsort(depths[0]).cpu().tolist()
    m, c, col, op = (x[0].detach().cpu().numpy() for x in (m, c, col, op))
    ref_colors = np.zeros((H, W, 3), dtype=np.float32)
    ref_alphas = np.zeros((H, W, 1), dtype=np.float32)
    ref_counts = np.zeros((H, W), dtype=np.int32)
    for y in range(H):
        for x in range(W):
            px, py = x + 0.5, y + 0.5
            T, count = 1.0, 0
            acc = np.zeros(3, dtype=np.float32)
            for g in order:
                dx, dy = float(m[g, 0]) - px, float(m[g, 1]) - py
                a, b, cz = (float(v) for v in c[g])
                sigma = 0.5 * (a * dx * dx + cz * dy * dy) + b * dx * dy
                alpha = min(MAX_ALPHA, float(op[g]) * math.exp(-sigma))
                if sigma < 0.0 or alpha < ALPHA_THRESHOLD:
                    continue
                next_T = T * (1.0 - alpha)
                if next_T <= TRANSMITTANCE_THRESHOLD:
                    break
                acc += (alpha * T) * col[g]
                T, count = next_T, count + 1
            ref_colors[y, x], ref_alphas[y, x, 0], ref_counts[y, x] = (
                acc,
                1.0 - T,
                count,
            )
    return ref_colors, ref_alphas, ref_counts


def _dense_setup(scene, tile_size):
    from gsplat import isect_offset_encode, isect_tiles

    means, _, _, _, depths, radii = scene
    tw = th = W // tile_size
    _, isect_ids, flatten_ids = isect_tiles(
        means, radii, depths, tile_size, tw, th, n_images=1
    )
    offsets = isect_offset_encode(isect_ids, 1, tw, th)
    return offsets, flatten_ids, tw, th


def _all_pixels(device):
    rows, cols = torch.meshgrid(
        torch.arange(H, device=device),
        torch.arange(W, device=device),
        indexing="ij",
    )
    pixels = torch.stack([rows.flatten(), cols.flatten()], dim=-1).to(torch.int32)
    return pixels, torch.zeros((W * H,), dtype=torch.int32, device=device)


def _sparse_layout(scene, pixels, image_ids, tile_size):
    from gsplat import build_sparse_tile_layout, isect_tiles_sparse

    means, _, _, _, depths, radii = scene
    tw = th = W // tile_size
    (
        active_tiles,
        active_tile_mask,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
    ) = build_sparse_tile_layout(pixels, image_ids, 1, tile_size, tw, th)
    tile_offsets, sparse_flatten = isect_tiles_sparse(
        means,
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


def _single_scene(device, conic, mean, opacity, radius=32):
    return (
        torch.tensor([[list(mean)]], device=device, dtype=torch.float32),
        torch.tensor([[list(conic)]], device=device, dtype=torch.float32),
        torch.ones((1, 1, 3), device=device, dtype=torch.float32),
        torch.tensor([[opacity]], device=device, dtype=torch.float32),
        torch.ones((1, 1), device=device, dtype=torch.float32),
        torch.full((1, 1, 2), radius, dtype=torch.int32, device=device),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="rasterizer is CUDA-only")
@pytest.mark.parametrize("tile_size", [4, 16])
def test_dense_boundary_matches_scalar(tile_size):
    from gsplat import rasterize_to_pixels

    device = torch.device("cuda:0")
    scene = _make_boundary_scene(device)
    offsets, flatten_ids, _, _ = _dense_setup(scene, tile_size)
    colors, alphas = rasterize_to_pixels(
        scene[0],
        scene[1],
        scene[2],
        scene[3],
        W,
        H,
        tile_size,
        offsets,
        flatten_ids,
    )
    ref_colors, ref_alphas, _ = _scalar_reference(scene)
    torch.testing.assert_close(
        colors[0].cpu(), torch.from_numpy(ref_colors), atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        alphas[0].cpu(), torch.from_numpy(ref_alphas), atol=1e-4, rtol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="rasterizer is CUDA-only")
@pytest.mark.parametrize("tile_size", [4, 16])
@pytest.mark.parametrize("subset", ["all", "one"])
def test_sparse_boundary_matches_dense(tile_size, subset):
    from gsplat import rasterize_to_pixels, rasterize_to_pixels_sparse

    device = torch.device("cuda:0")
    scene = _make_boundary_scene(device)
    offsets, flatten_ids, tw, th = _dense_setup(scene, tile_size)
    dense_colors, dense_alphas = rasterize_to_pixels(
        scene[0],
        scene[1],
        scene[2],
        scene[3],
        W,
        H,
        tile_size,
        offsets,
        flatten_ids,
    )
    if subset == "all":
        pixels, image_ids = _all_pixels(device)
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
    ) = _sparse_layout(scene, pixels, image_ids, tile_size)
    colors, alphas = rasterize_to_pixels_sparse(
        scene[0],
        scene[1],
        scene[2],
        scene[3],
        image_ids,
        active_tiles,
        tile_offsets,
        sparse_flatten,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        W,
        H,
        tile_size,
        tw,
        th,
    )
    rows, cols = pixels[:, 0].long(), pixels[:, 1].long()
    torch.testing.assert_close(
        colors, dense_colors[0, rows, cols], atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        alphas, dense_alphas[0, rows, cols], atol=1e-4, rtol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="rasterizer is CUDA-only")
@pytest.mark.parametrize("tile_size", [4, 16])
def test_contributing_boundary_matches_scalar(tile_size):
    from gsplat import (
        rasterize_num_contributing_gaussians,
        rasterize_num_contributing_gaussians_sparse,
    )

    device = torch.device("cuda:0")
    scene = _make_boundary_scene(device)
    offsets, flatten_ids, tw, th = _dense_setup(scene, tile_size)
    counts, alphas = rasterize_num_contributing_gaussians(
        scene[0], scene[1], scene[3], offsets, flatten_ids, W, H, tile_size
    )
    _, ref_alphas, ref_counts = _scalar_reference(scene)
    assert torch.equal(counts[0].cpu(), torch.from_numpy(ref_counts))
    torch.testing.assert_close(
        alphas[0].cpu(),
        torch.from_numpy(ref_alphas[..., 0]),
        atol=1e-4,
        rtol=1e-4,
    )

    pixels, image_ids = _all_pixels(device)
    (
        active_tiles,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_offsets,
        sparse_flatten,
    ) = _sparse_layout(scene, pixels, image_ids, tile_size)
    sparse_counts, sparse_alphas = rasterize_num_contributing_gaussians_sparse(
        scene[0],
        scene[1],
        scene[3],
        active_tiles,
        tile_offsets,
        sparse_flatten,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        W,
        H,
        tile_size,
        tw,
        th,
    )
    rows, cols = pixels[:, 0].long(), pixels[:, 1].long()
    assert torch.equal(sparse_counts, counts[0, rows, cols])
    torch.testing.assert_close(
        sparse_alphas, alphas[0, rows, cols], atol=1e-4, rtol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="rasterizer is CUDA-only")
def test_rasterize_overflowing_det_keeps_valid_pixel():
    """Regression: overflow in conic det must not collapse the warp mask."""
    from gsplat import (
        rasterize_num_contributing_gaussians,
        rasterize_num_contributing_gaussians_sparse,
        rasterize_to_pixels,
        rasterize_to_pixels_sparse,
    )

    device = torch.device("cuda:0")
    # det = 1000 * 1e36 -> +inf, but pixel (8, 5) has sigma = 5.0.
    scene = _single_scene(device, (1000.0, 0.0, 1e36), (8.4, 5.5), 1.0, 16)
    offsets, flatten_ids, tw, th = _dense_setup(scene, 16)
    expected = torch.tensor(math.exp(-5.0), dtype=torch.float32)
    assert float(expected) > ALPHA_THRESHOLD

    colors, alphas = rasterize_to_pixels(
        scene[0], scene[1], scene[2], scene[3], W, H, 16, offsets, flatten_ids
    )
    torch.testing.assert_close(alphas[0, 5, 8, 0].cpu(), expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        colors[0, 5, 8].cpu(), expected.expand(3), atol=1e-4, rtol=1e-4
    )

    counts, contrib_alphas = rasterize_num_contributing_gaussians(
        scene[0], scene[1], scene[3], offsets, flatten_ids, W, H, 16
    )
    assert int(counts[0, 5, 8]) == 1
    torch.testing.assert_close(
        contrib_alphas[0, 5, 8].cpu(), expected, atol=1e-4, rtol=1e-4
    )

    pixels, image_ids = _all_pixels(device)
    (
        active_tiles,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_offsets,
        sparse_flatten,
    ) = _sparse_layout(scene, pixels, image_ids, 16)
    colors, alphas = rasterize_to_pixels_sparse(
        scene[0],
        scene[1],
        scene[2],
        scene[3],
        image_ids,
        active_tiles,
        tile_offsets,
        sparse_flatten,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        W,
        H,
        16,
        tw,
        th,
    )
    idx = 5 * W + 8
    torch.testing.assert_close(alphas[idx, 0].cpu(), expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        colors[idx].cpu(), expected.expand(3), atol=1e-4, rtol=1e-4
    )
    sparse_counts, sparse_alphas = rasterize_num_contributing_gaussians_sparse(
        scene[0],
        scene[1],
        scene[3],
        active_tiles,
        tile_offsets,
        sparse_flatten,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        W,
        H,
        16,
        tw,
        th,
    )
    assert int(sparse_counts[idx]) == 1
    torch.testing.assert_close(sparse_alphas[idx].cpu(), expected, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="rasterizer is CUDA-only")
@pytest.mark.parametrize(
    "conic,mean,opacity",
    [
        (
            (37752992.0, 17589968.0, 8195562.5),
            (-1.3480358123779297, 7.6126813888549805),
            0.9605357646942139,
        ),
        (
            (615728.4375, 368092.28125, 220051.46875),
            (-11.371569633483887, 25.376501083374023),
            1.0,
        ),
    ],
)
def test_ill_conditioned_conic_matches_predicate_oracle(conic, mean, opacity):
    """Cancellation-heavy PD conics must not be pruned by the warp mask."""
    from gsplat import rasterize_to_indices_in_range, rasterize_to_pixels

    device = torch.device("cuda:0")
    scene = _single_scene(device, conic, mean, opacity)
    offsets, flatten_ids, _, _ = _dense_setup(scene, 16)
    _, alphas = rasterize_to_pixels(
        scene[0], scene[1], scene[2], scene[3], W, H, 16, offsets, flatten_ids
    )
    # Original per-sample predicate, without the warp mask.
    gauss_ids, pixel_ids, _ = rasterize_to_indices_in_range(
        0,
        2**30,
        torch.ones((1, H, W), device=device),
        scene[0],
        scene[1],
        scene[3],
        W,
        H,
        16,
        offsets,
        flatten_ids,
    )
    expected = torch.zeros(H * W, dtype=torch.bool, device=device)
    expected[pixel_ids.long()] = True
    actual = alphas[0, :, :, 0].reshape(-1) > 0
    assert bool(actual.any())
    assert torch.equal(actual, expected), (gauss_ids, pixel_ids)
