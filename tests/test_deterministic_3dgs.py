# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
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

"""Tests for deterministic 3DGS backward rasterization."""

import math
import os
from typing import Dict, Optional, Tuple
import warnings

import pytest
import torch

import gsplat
from gsplat.cuda._backend import _C

if _C is None:
    pytest.skip("gsplat CUDA extension not available", allow_module_level=True)

if not torch.cuda.is_available():
    pytest.skip("CUDA device not available", allow_module_level=True)

if not gsplat.has_3dgs():
    pytest.skip("3DGS kernels not built", allow_module_level=True)

from gsplat._helper import load_test_data
from gsplat.cuda._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from gsplat.cuda._wrapper import (
    isect_offset_encode,
    isect_tiles,
    rasterize_to_pixels,
    spherical_harmonics,
    spherical_harmonics_l1_plus,
)
from gsplat.rendering import rasterization

device = torch.device("cuda:0")

MIN_ONE_MINUS_ALPHA = 1e-6


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit-for-bit equality check that also treats identical NaN payloads as equal."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(
        a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)
    )


def _prepare_rasterize_inputs(
    width: int,
    height: int,
    num_gaussians: int,
    channels: int,
    packed: bool,
    batch_dims: Tuple[int, ...],
    tile_size: int = 16,
    with_backgrounds: bool = True,
    seed: int = 42,
    radius_range: Tuple[float, float] = (4.0, 20.0),
) -> Dict[str, object]:
    """Build valid overlapping 2D Gaussians and tile intersections for rasterize_to_pixels."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    C = 1
    image_dims = batch_dims + (C,)
    I = math.prod(image_dims)
    N = num_gaussians

    # Spread Gaussians across the image with strong overlap across tiles/warps.
    mx = torch.rand(image_dims + (N,), generator=gen, device=device) * float(width)
    my = torch.rand(image_dims + (N,), generator=gen, device=device) * float(height)
    means2d = torch.stack([mx, my], dim=-1).contiguous()

    # Build well-conditioned SPD 2D covariances and invert to conics.
    r_lo, r_hi = radius_range
    sx = (
        torch.rand(image_dims + (N,), generator=gen, device=device) * (r_hi - r_lo)
        + r_lo
    )
    sy = (
        torch.rand(image_dims + (N,), generator=gen, device=device) * (r_hi - r_lo)
        + r_lo
    )
    theta = torch.rand(image_dims + (N,), generator=gen, device=device) * math.pi
    ct = torch.cos(theta)
    st = torch.sin(theta)
    var_x = (sx / 3.0) ** 2
    var_y = (sy / 3.0) ** 2
    cov_xx = ct * ct * var_x + st * st * var_y
    cov_xy = ct * st * (var_x - var_y)
    cov_yy = st * st * var_x + ct * ct * var_y
    det = cov_xx * cov_yy - cov_xy * cov_xy
    conics = torch.stack(
        [cov_yy / det, -cov_xy / det, cov_xx / det], dim=-1
    ).contiguous()

    radii_val = torch.ceil(torch.maximum(sx, sy)).to(torch.int32)
    radii = torch.stack([radii_val, radii_val], dim=-1).contiguous()
    depths = torch.rand(image_dims + (N,), generator=gen, device=device) * 10.0 + 1.0
    colors = torch.rand(image_dims + (N, channels), generator=gen, device=device)
    opacities = torch.rand(image_dims + (N,), generator=gen, device=device) * 0.8 + 0.1
    backgrounds = (
        torch.rand(image_dims + (channels,), generator=gen, device=device)
        if with_backgrounds
        else None
    )

    tile_width = math.ceil(width / float(tile_size))
    tile_height = math.ceil(height / float(tile_size))

    if packed:
        # Pack all visible Gaussians into flat [nnz, ...] tensors with image_ids and gaussian_ids.
        nnz = I * N
        image_ids = (
            torch.arange(I, device=device, dtype=torch.int64)
            .repeat_interleave(N)
            .contiguous()
        )
        gaussian_ids = (
            torch.arange(N, device=device, dtype=torch.int64).repeat(I).contiguous()
        )
        means2d_in = means2d.reshape(nnz, 2).contiguous()
        conics_in = conics.reshape(nnz, 3).contiguous()
        colors_in = colors.reshape(nnz, channels).contiguous()
        opacities_in = opacities.reshape(nnz).contiguous()
        radii_in = radii.reshape(nnz, 2).contiguous()
        depths_in = depths.reshape(nnz).contiguous()
        _, isect_ids, flatten_ids = isect_tiles(
            means2d_in,
            radii_in,
            depths_in,
            tile_size,
            tile_width,
            tile_height,
            packed=True,
            n_images=I,
            image_ids=image_ids,
            gaussian_ids=gaussian_ids,
        )
    else:
        means2d_in = means2d
        conics_in = conics
        colors_in = colors
        opacities_in = opacities
        _, isect_ids, flatten_ids = isect_tiles(
            means2d_in,
            radii,
            depths,
            tile_size,
            tile_width,
            tile_height,
            packed=False,
        )

    isect_offsets = isect_offset_encode(isect_ids, I, tile_width, tile_height)
    isect_offsets = isect_offsets.reshape(image_dims + (tile_height, tile_width))

    v_render_colors = torch.randn(
        image_dims + (height, width, channels), generator=gen, device=device
    )
    v_render_alphas = torch.randn(
        image_dims + (height, width, 1), generator=gen, device=device
    )

    return {
        "means2d": means2d_in,
        "conics": conics_in,
        "colors": colors_in,
        "opacities": opacities_in,
        "backgrounds": backgrounds,
        "isect_offsets": isect_offsets,
        "flatten_ids": flatten_ids,
        "v_render_colors": v_render_colors,
        "v_render_alphas": v_render_alphas,
        "width": width,
        "height": height,
        "tile_size": tile_size,
    }


def _run_rasterize_bwd(
    inputs: Dict[str, object],
    packed: bool,
    absgrad: bool,
    deterministic: bool,
) -> Dict[str, Optional[torch.Tensor]]:
    """Run one forward + backward pass of rasterize_to_pixels and return detached grads."""
    means2d = inputs["means2d"].detach().clone().requires_grad_(True)
    conics = inputs["conics"].detach().clone().requires_grad_(True)
    colors = inputs["colors"].detach().clone().requires_grad_(True)
    opacities = inputs["opacities"].detach().clone().requires_grad_(True)
    backgrounds_raw = inputs["backgrounds"]
    backgrounds = (
        backgrounds_raw.detach().clone().requires_grad_(True)
        if backgrounds_raw is not None
        else None
    )

    render_colors, render_alphas = rasterize_to_pixels(
        means2d,
        conics,
        colors,
        opacities,
        inputs["width"],
        inputs["height"],
        inputs["tile_size"],
        inputs["isect_offsets"],
        inputs["flatten_ids"],
        backgrounds=backgrounds,
        masks=inputs.get("masks"),
        packed=packed,
        absgrad=absgrad,
        deterministic=deterministic,
    )

    v_render_colors = inputs["v_render_colors"]
    v_render_alphas = inputs["v_render_alphas"]
    grad_targets = [means2d, conics, colors, opacities]
    if backgrounds is not None:
        grad_targets.append(backgrounds)

    grads = torch.autograd.grad(
        outputs=(render_colors, render_alphas),
        inputs=grad_targets,
        grad_outputs=(v_render_colors, v_render_alphas),
    )

    out: Dict[str, Optional[torch.Tensor]] = {
        "render_colors": render_colors.detach(),
        "render_alphas": render_alphas.detach(),
        "v_means2d": grads[0].detach(),
        "v_conics": grads[1].detach(),
        "v_colors": grads[2].detach(),
        "v_opacities": grads[3].detach(),
        "v_backgrounds": grads[4].detach() if backgrounds is not None else None,
        "v_means2d_abs": means2d.absgrad.detach().clone() if absgrad else None,
    }
    return out


@torch.no_grad()
def rasterize_to_pixels_bwd_ref_fp64(
    means2d: torch.Tensor,
    conics: torch.Tensor,
    colors: torch.Tensor,
    opacities: torch.Tensor,
    backgrounds: Optional[torch.Tensor],
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: torch.Tensor,
    flatten_ids: torch.Tensor,
    v_render_colors: torch.Tensor,
    v_render_alphas: torch.Tensor,
    absgrad: bool = False,
    masks: Optional[torch.Tensor] = None,
) -> Dict[str, Optional[torch.Tensor]]:
    """Exact pure-PyTorch float64 reference for 3DGS forward & backward tile blending."""
    dev = means2d.device
    channels = colors.shape[-1]
    tile_height, tile_width = isect_offsets.shape[-2], isect_offsets.shape[-1]
    image_dims = v_render_colors.shape[:-3]
    I = math.prod(image_dims)
    total_gaussians = means2d.numel() // 2

    m2d = means2d.reshape(total_gaussians, 2).to(torch.float64)
    con = conics.reshape(total_gaussians, 3).to(torch.float64)
    col = colors.reshape(total_gaussians, channels).to(torch.float64)
    opa = opacities.reshape(total_gaussians).to(torch.float64)
    bg = (
        backgrounds.reshape(I, channels).to(torch.float64)
        if backgrounds is not None
        else None
    )

    v_rc = v_render_colors.reshape(I, image_height, image_width, channels).to(
        torch.float64
    )
    v_ra = v_render_alphas.reshape(I, image_height, image_width).to(torch.float64)
    offsets_flat = isect_offsets.reshape(I * tile_height * tile_width).cpu().tolist()
    n_isects = int(flatten_ids.numel())
    flat_ids_cpu = flatten_ids.cpu().tolist()
    masks_cpu = (
        masks.reshape(I, tile_height, tile_width).to(torch.bool).cpu().tolist()
        if masks is not None
        else None
    )

    v_means2d = torch.zeros((total_gaussians, 2), dtype=torch.float64, device=dev)
    v_means2d_abs = (
        torch.zeros((total_gaussians, 2), dtype=torch.float64, device=dev)
        if absgrad
        else None
    )
    v_conics = torch.zeros((total_gaussians, 3), dtype=torch.float64, device=dev)
    v_colors = torch.zeros((total_gaussians, channels), dtype=torch.float64, device=dev)
    v_opacities = torch.zeros((total_gaussians,), dtype=torch.float64, device=dev)
    render_alphas = torch.zeros(
        (I, image_height, image_width, 1), dtype=torch.float64, device=dev
    )

    for img_id in range(I):
        bg_img = bg[img_id] if bg is not None else None
        for ty in range(tile_height):
            y0 = ty * tile_size
            y1 = min(y0 + tile_size, image_height)
            for tx in range(tile_width):
                if masks_cpu is not None and not masks_cpu[img_id][ty][tx]:
                    continue
                x0 = tx * tile_size
                x1 = min(x0 + tile_size, image_width)
                linear_tile = img_id * tile_height * tile_width + ty * tile_width + tx
                range_start = offsets_flat[linear_tile]
                range_end = (
                    n_isects
                    if linear_tile == I * tile_height * tile_width - 1
                    else offsets_flat[linear_tile + 1]
                )
                if range_start == range_end:
                    continue

                ys = torch.arange(y0, y1, dtype=torch.float64, device=dev) + 0.5
                xs = torch.arange(x0, x1, dtype=torch.float64, device=dev) + 0.5
                gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                px = gx.reshape(-1)
                py = gy.reshape(-1)
                P = px.numel()

                # Forward pass over tile to determine exact T_final and last_id per pixel.
                T_fwd = torch.ones((P,), dtype=torch.float64, device=dev)
                done = torch.zeros((P,), dtype=torch.bool, device=dev)
                last_id = torch.full((P,), -1, dtype=torch.int64, device=dev)

                num_tile_isects = range_end - range_start
                for local_idx in range(num_tile_isects):
                    if bool(done.all()):
                        break
                    g = flat_ids_cpu[range_start + local_idx]
                    dx = m2d[g, 0] - px
                    dy = m2d[g, 1] - py
                    cx, cy, cz = con[g, 0], con[g, 1], con[g, 2]
                    sigma = 0.5 * (cx * dx * dx + cz * dy * dy) + cy * dx * dy
                    vis = torch.exp(-sigma)
                    alpha = torch.clamp(opa[g] * vis, max=MAX_ALPHA)
                    valid = (~done) & (~((sigma < 0.0) | (alpha < ALPHA_THRESHOLD)))
                    next_T = T_fwd * (1.0 - alpha)
                    sat = valid & (next_T <= TRANSMITTANCE_THRESHOLD)
                    done = done | sat
                    contrib = valid & (~sat)
                    T_fwd = torch.where(contrib, next_T, T_fwd)
                    last_id = torch.where(
                        contrib, torch.full_like(last_id, local_idx), last_id
                    )

                render_alphas[img_id, y0:y1, x0:x1, 0] = (1.0 - T_fwd).reshape(
                    y1 - y0, x1 - x0
                )

                # Backward pass back-to-front over tile matching RasterizeToPixels3DGSDevice.cuh.
                T_final = T_fwd.clone()
                T = T_final.clone()
                buf = torch.zeros((P, channels), dtype=torch.float64, device=dev)
                v_rc_tile = v_rc[img_id, y0:y1, x0:x1, :].reshape(P, channels)
                v_ra_tile = v_ra[img_id, y0:y1, x0:x1].reshape(P)

                max_last = int(last_id.max().item())
                for local_idx in range(max_last, -1, -1):
                    g = flat_ids_cpu[range_start + local_idx]
                    dx = m2d[g, 0] - px
                    dy = m2d[g, 1] - py
                    cx, cy, cz = con[g, 0], con[g, 1], con[g, 2]
                    sigma = 0.5 * (cx * dx * dx + cz * dy * dy) + cy * dx * dy
                    vis = torch.exp(-sigma)
                    alpha = torch.clamp(opa[g] * vis, max=MAX_ALPHA)
                    valid = (local_idx <= last_id) & (
                        ~((sigma < 0.0) | (alpha < ALPHA_THRESHOLD))
                    )
                    if not bool(valid.any()):
                        continue

                    idx = torch.nonzero(valid, as_tuple=True)[0]
                    alpha_v = alpha[idx]
                    vis_v = vis[idx]
                    dx_v = dx[idx]
                    dy_v = dy[idx]
                    ra = 1.0 / torch.clamp(1.0 - alpha_v, min=MIN_ONE_MINUS_ALPHA)
                    T_v = T[idx] * ra
                    T[idx] = T_v
                    fac = alpha_v * T_v

                    v_rc_v = v_rc_tile[idx]
                    v_ra_v = v_ra_tile[idx]
                    T_fin_v = T_final[idx]
                    buf_v = buf[idx]
                    rgb_g = col[g]

                    v_rgb_pix = fac[:, None] * v_rc_v
                    v_colors[g] += v_rgb_pix.sum(dim=0)

                    v_alpha = (
                        (rgb_g[None, :] * T_v[:, None] - buf_v * ra[:, None]) * v_rc_v
                    ).sum(dim=-1)
                    v_alpha = v_alpha + T_fin_v * ra * v_ra_v
                    if bg_img is not None:
                        bg_dot = (bg_img[None, :] * v_rc_v).sum(dim=-1)
                        v_alpha = v_alpha - T_fin_v * ra * bg_dot

                    unclamped = (opa[g] * vis_v) <= MAX_ALPHA
                    if bool(unclamped.any()):
                        u = torch.nonzero(unclamped, as_tuple=True)[0]
                        va_u = v_alpha[u]
                        vis_u = vis_v[u]
                        dx_u = dx_v[u]
                        dy_u = dy_v[u]
                        v_sigma = -opa[g] * vis_u * va_u
                        v_conics[g, 0] += (0.5 * v_sigma * dx_u * dx_u).sum()
                        v_conics[g, 1] += (v_sigma * dx_u * dy_u).sum()
                        v_conics[g, 2] += (0.5 * v_sigma * dy_u * dy_u).sum()
                        vx = v_sigma * (cx * dx_u + cy * dy_u)
                        vy = v_sigma * (cy * dx_u + cz * dy_u)
                        v_means2d[g, 0] += vx.sum()
                        v_means2d[g, 1] += vy.sum()
                        if v_means2d_abs is not None:
                            v_means2d_abs[g, 0] += vx.abs().sum()
                            v_means2d_abs[g, 1] += vy.abs().sum()
                        v_opacities[g] += (vis_u * va_u).sum()

                    buf[idx] = buf_v + rgb_g[None, :] * fac[:, None]

    v_backgrounds = None
    if backgrounds is not None:
        v_backgrounds = (
            (v_rc * (1.0 - render_alphas)).sum(dim=(-3, -2)).reshape(backgrounds.shape)
        )

    return {
        "v_means2d": v_means2d.reshape(means2d.shape),
        "v_conics": v_conics.reshape(conics.shape),
        "v_colors": v_colors.reshape(colors.shape),
        "v_opacities": v_opacities.reshape(opacities.shape),
        "v_backgrounds": v_backgrounds,
        "v_means2d_abs": (
            v_means2d_abs.reshape(means2d.shape) if v_means2d_abs is not None else None
        ),
    }


@pytest.mark.parametrize("channels", [3, 8, 24, 32])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("batch_dims", [(), (2,)])
@pytest.mark.parametrize("absgrad", [False, True])
def test_rasterize_to_pixels_deterministic_bit_exact(
    channels: int,
    packed: bool,
    batch_dims: Tuple[int, ...],
    absgrad: bool,
):
    """10-run bit-for-bit equality for all backward outputs across configs."""
    inputs = _prepare_rasterize_inputs(
        width=128,
        height=128,
        num_gaussians=1200,
        channels=channels,
        packed=packed,
        batch_dims=batch_dims,
        tile_size=16,
        with_backgrounds=True,
        seed=100 + channels,
    )

    ref = _run_rasterize_bwd(inputs, packed=packed, absgrad=absgrad, deterministic=True)
    keys = ["v_means2d", "v_conics", "v_colors", "v_opacities", "v_backgrounds"]
    if absgrad:
        keys.append("v_means2d_abs")

    for k in keys:
        assert ref[k] is not None
        assert torch.isfinite(ref[k]).all(), f"{k} produced non-finite values"

    for run_idx in range(9):
        cur = _run_rasterize_bwd(
            inputs, packed=packed, absgrad=absgrad, deterministic=True
        )
        for k in keys:
            assert _bit_equal(ref[k], cur[k]), (
                f"Run {run_idx + 1} diverged bit-wise on {k} "
                f"(channels={channels}, packed={packed}, batch_dims={batch_dims}, absgrad={absgrad})"
            )


@pytest.mark.parametrize("channels", [3, 8, 24, 32])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("absgrad", [False, True])
@pytest.mark.parametrize("with_backgrounds", [False, True])
def test_rasterize_to_pixels_deterministic_accuracy_vs_fp64(
    channels: int,
    packed: bool,
    absgrad: bool,
    with_backgrounds: bool,
):
    """Verify deterministic backward matches float64 reference and baseline float32."""
    inputs = _prepare_rasterize_inputs(
        width=64,
        height=64,
        num_gaussians=250,
        channels=channels,
        packed=packed,
        batch_dims=(),
        tile_size=16,
        with_backgrounds=with_backgrounds,
        seed=200 + channels,
        radius_range=(3.0, 12.0),
    )

    det = _run_rasterize_bwd(inputs, packed=packed, absgrad=absgrad, deterministic=True)
    base = _run_rasterize_bwd(
        inputs, packed=packed, absgrad=absgrad, deterministic=False
    )
    ref64 = rasterize_to_pixels_bwd_ref_fp64(
        inputs["means2d"],
        inputs["conics"],
        inputs["colors"],
        inputs["opacities"],
        inputs["backgrounds"],
        inputs["width"],
        inputs["height"],
        inputs["tile_size"],
        inputs["isect_offsets"],
        inputs["flatten_ids"],
        inputs["v_render_colors"],
        inputs["v_render_alphas"],
        absgrad=absgrad,
    )

    keys = ["v_means2d", "v_conics", "v_colors", "v_opacities"]
    if with_backgrounds:
        keys.append("v_backgrounds")
    if absgrad:
        keys.append("v_means2d_abs")

    for k in keys:
        det_val = det[k].to(torch.float64)
        base_val = base[k].to(torch.float64)
        ref_val = ref64[k]
        # Deterministic fixed-point accumulation should match float64 closely
        # (typically tighter than float32 atomicAdd due to higher accumulator precision).
        torch.testing.assert_close(
            det_val, ref_val, rtol=1e-4, atol=1e-4, msg=f"{k} vs fp64"
        )
        torch.testing.assert_close(
            det_val, base_val, rtol=2e-4, atol=2e-4, msg=f"{k} vs baseline"
        )


def test_rasterize_to_pixels_deterministic_dynamic_range_scales():
    """Stress test tiny L1 grads, large sum() grads, RGB+D depth scales, and huge background Gaussians."""
    # 1. Tiny L1-scale grads (1e-7) and 2. Large sum()-scale grads (1.0).
    for label, grad_scale in [("tiny_l1_1e-7", 1e-7), ("large_sum_1.0", 1.0)]:
        inputs = _prepare_rasterize_inputs(
            width=64,
            height=64,
            num_gaussians=300,
            channels=3,
            packed=False,
            batch_dims=(),
            seed=301,
        )
        inputs["v_render_colors"] = inputs["v_render_colors"] * grad_scale
        inputs["v_render_alphas"] = inputs["v_render_alphas"] * grad_scale

        ref = _run_rasterize_bwd(inputs, packed=False, absgrad=True, deterministic=True)
        for _ in range(9):
            cur = _run_rasterize_bwd(
                inputs, packed=False, absgrad=True, deterministic=True
            )
            for k in [
                "v_means2d",
                "v_conics",
                "v_colors",
                "v_opacities",
                "v_means2d_abs",
            ]:
                assert _bit_equal(ref[k], cur[k]), f"{label}: bit mismatch on {k}"

        ref64 = rasterize_to_pixels_bwd_ref_fp64(
            inputs["means2d"],
            inputs["conics"],
            inputs["colors"],
            inputs["opacities"],
            inputs["backgrounds"],
            inputs["width"],
            inputs["height"],
            inputs["tile_size"],
            inputs["isect_offsets"],
            inputs["flatten_ids"],
            inputs["v_render_colors"],
            inputs["v_render_alphas"],
            absgrad=True,
        )
        for k in ["v_means2d", "v_conics", "v_colors", "v_opacities", "v_means2d_abs"]:
            ref_scale = max(ref64[k].abs().max().item(), grad_scale)
            torch.testing.assert_close(
                ref[k].to(torch.float64),
                ref64[k],
                rtol=2e-4,
                atol=1e-4 * ref_scale,
                msg=f"{label}: {k} vs fp64",
            )

    # 3. RGB+D depth channel at 1e5 alongside RGB in [0, 1] with small 1e-5 RGB grads.
    inputs_rgbd = _prepare_rasterize_inputs(
        width=64,
        height=64,
        num_gaussians=250,
        channels=4,
        packed=False,
        batch_dims=(),
        seed=302,
    )
    inputs_rgbd["colors"][..., 3] = inputs_rgbd["colors"][..., 3] * 1e5 + 1e4
    inputs_rgbd["backgrounds"][..., 3] = 1e5
    inputs_rgbd["v_render_colors"][..., :3] *= 1e-5
    inputs_rgbd["v_render_colors"][..., 3] *= 1.0

    ref_rgbd = _run_rasterize_bwd(
        inputs_rgbd, packed=False, absgrad=False, deterministic=True
    )
    for _ in range(9):
        cur = _run_rasterize_bwd(
            inputs_rgbd, packed=False, absgrad=False, deterministic=True
        )
        for k in ["v_means2d", "v_conics", "v_colors", "v_opacities"]:
            assert _bit_equal(ref_rgbd[k], cur[k]), f"RGB+D: bit mismatch on {k}"

    ref64_rgbd = rasterize_to_pixels_bwd_ref_fp64(
        inputs_rgbd["means2d"],
        inputs_rgbd["conics"],
        inputs_rgbd["colors"],
        inputs_rgbd["opacities"],
        inputs_rgbd["backgrounds"],
        inputs_rgbd["width"],
        inputs_rgbd["height"],
        inputs_rgbd["tile_size"],
        inputs_rgbd["isect_offsets"],
        inputs_rgbd["flatten_ids"],
        inputs_rgbd["v_render_colors"],
        inputs_rgbd["v_render_alphas"],
        absgrad=False,
    )
    # Per-channel exponents must preserve tiny RGB color grads despite 1e5 depth channel.
    torch.testing.assert_close(
        ref_rgbd["v_colors"][..., :3].to(torch.float64),
        ref64_rgbd["v_colors"][..., :3],
        rtol=2e-4,
        atol=1e-9,
        msg="RGB+D: RGB channel precision degraded by large depth channel",
    )
    torch.testing.assert_close(
        ref_rgbd["v_colors"][..., 3].to(torch.float64),
        ref64_rgbd["v_colors"][..., 3],
        rtol=2e-4,
        atol=1e-4,
        msg="RGB+D: depth channel vs fp64",
    )

    # 4. Huge background Gaussians (extreme small conics -> huge sigma_xx and huge v_conics).
    inputs_huge = _prepare_rasterize_inputs(
        width=64,
        height=64,
        num_gaussians=120,
        channels=3,
        packed=False,
        batch_dims=(),
        seed=303,
        radius_range=(2.0, 8.0),
    )
    # Replace first 5 Gaussians with huge low-conic background splats covering the whole image.
    conics_huge = inputs_huge["conics"].clone()
    conics_huge[0, :5, 0] = 1e-6
    conics_huge[0, :5, 1] = 2e-7
    conics_huge[0, :5, 2] = 1e-6
    inputs_huge["conics"] = conics_huge
    radii_huge = torch.full((1, 120, 2), 10, dtype=torch.int32, device=device)
    radii_huge[0, :5, :] = 128
    depths_huge = torch.linspace(1.0, 10.0, 120, device=device).unsqueeze(0)
    depths_huge[0, :5] = 20.0
    tw = math.ceil(64 / 16.0)
    th = math.ceil(64 / 16.0)
    _, isect_ids, flatten_ids = isect_tiles(
        inputs_huge["means2d"], radii_huge, depths_huge, 16, tw, th, packed=False
    )
    inputs_huge["isect_offsets"] = isect_offset_encode(isect_ids, 1, tw, th).reshape(
        1, th, tw
    )
    inputs_huge["flatten_ids"] = flatten_ids

    ref_huge = _run_rasterize_bwd(
        inputs_huge, packed=False, absgrad=True, deterministic=True
    )
    for _ in range(9):
        cur = _run_rasterize_bwd(
            inputs_huge, packed=False, absgrad=True, deterministic=True
        )
        for k in ["v_means2d", "v_conics", "v_colors", "v_opacities", "v_means2d_abs"]:
            assert _bit_equal(ref_huge[k], cur[k]), f"huge_bg: bit mismatch on {k}"

    ref64_huge = rasterize_to_pixels_bwd_ref_fp64(
        inputs_huge["means2d"],
        inputs_huge["conics"],
        inputs_huge["colors"],
        inputs_huge["opacities"],
        inputs_huge["backgrounds"],
        inputs_huge["width"],
        inputs_huge["height"],
        inputs_huge["tile_size"],
        inputs_huge["isect_offsets"],
        inputs_huge["flatten_ids"],
        inputs_huge["v_render_colors"],
        inputs_huge["v_render_alphas"],
        absgrad=True,
    )
    for k in ["v_means2d", "v_conics", "v_colors", "v_opacities", "v_means2d_abs"]:
        torch.testing.assert_close(
            ref_huge[k].to(torch.float64),
            ref64_huge[k],
            rtol=5e-4,
            atol=5e-4,
            msg=f"huge_bg: {k} vs fp64",
        )


def test_rasterize_to_pixels_deterministic_fallback_non_spd_and_nonfinite():
    """Explicitly trigger and verify the automatic exact 2-pass fallback."""
    # Case A: Non-SPD conics (det = cx*cz - cy^2 <= 0) must trigger 2-pass fallback cleanly.
    inputs_nonspd = _prepare_rasterize_inputs(
        width=64,
        height=64,
        num_gaussians=120,
        channels=3,
        packed=False,
        batch_dims=(),
        seed=401,
    )
    conics_bad = inputs_nonspd["conics"].clone()
    # Make first 10 Gaussians have det <= 0 (saddle/degenerate conics).
    conics_bad[0, :5, 0] = 0.05
    conics_bad[0, :5, 1] = 0.10  # det = 0.05*0.05 - 0.10^2 < 0
    conics_bad[0, :5, 2] = 0.05
    conics_bad[0, 5:10, 0] = 0.04
    conics_bad[0, 5:10, 1] = 0.04  # det = 0
    conics_bad[0, 5:10, 2] = 0.04
    inputs_nonspd["conics"] = conics_bad

    ref_nonspd = _run_rasterize_bwd(
        inputs_nonspd, packed=False, absgrad=True, deterministic=True
    )
    for _ in range(9):
        cur = _run_rasterize_bwd(
            inputs_nonspd, packed=False, absgrad=True, deterministic=True
        )
        for k in ["v_means2d", "v_conics", "v_colors", "v_opacities", "v_means2d_abs"]:
            assert _bit_equal(
                ref_nonspd[k], cur[k]
            ), f"non_spd fallback diverged on {k}"

    ref64_nonspd = rasterize_to_pixels_bwd_ref_fp64(
        inputs_nonspd["means2d"],
        inputs_nonspd["conics"],
        inputs_nonspd["colors"],
        inputs_nonspd["opacities"],
        inputs_nonspd["backgrounds"],
        inputs_nonspd["width"],
        inputs_nonspd["height"],
        inputs_nonspd["tile_size"],
        inputs_nonspd["isect_offsets"],
        inputs_nonspd["flatten_ids"],
        inputs_nonspd["v_render_colors"],
        inputs_nonspd["v_render_alphas"],
        absgrad=True,
    )
    for k in ["v_means2d", "v_conics", "v_colors", "v_opacities", "v_means2d_abs"]:
        torch.testing.assert_close(
            ref_nonspd[k].to(torch.float64),
            ref64_nonspd[k],
            rtol=2e-4,
            atol=2e-4,
            msg=f"non_spd fallback {k} vs fp64",
        )

    # Case B: NaN, +Inf, -Inf in v_render_colors and colors -> exact non-finite propagation.
    inputs_nf = _prepare_rasterize_inputs(
        width=64,
        height=64,
        num_gaussians=120,
        channels=3,
        packed=False,
        batch_dims=(),
        seed=402,
        radius_range=(6.0, 16.0),
    )
    vrc_nf = inputs_nf["v_render_colors"].clone()
    vrc_nf[0, 8, 8, 0] = float("nan")
    vrc_nf[0, 24, 24, 1] = float("inf")
    vrc_nf[0, 40, 40, 2] = float("-inf")
    # Inject both +Inf and -Inf into the same channel on nearby pixels to test Inf + (-Inf) -> NaN.
    vrc_nf[0, 50, 50, 0] = float("inf")
    vrc_nf[0, 51, 51, 0] = float("-inf")
    inputs_nf["v_render_colors"] = vrc_nf

    ref_nf = _run_rasterize_bwd(
        inputs_nf, packed=False, absgrad=True, deterministic=True
    )
    for _ in range(9):
        cur = _run_rasterize_bwd(
            inputs_nf, packed=False, absgrad=True, deterministic=True
        )
        for k in ["v_means2d", "v_conics", "v_colors", "v_opacities", "v_means2d_abs"]:
            assert _bit_equal(ref_nf[k], cur[k]), f"nonfinite fallback diverged on {k}"

    ref64_nf = rasterize_to_pixels_bwd_ref_fp64(
        inputs_nf["means2d"],
        inputs_nf["conics"],
        inputs_nf["colors"],
        inputs_nf["opacities"],
        inputs_nf["backgrounds"],
        inputs_nf["width"],
        inputs_nf["height"],
        inputs_nf["tile_size"],
        inputs_nf["isect_offsets"],
        inputs_nf["flatten_ids"],
        inputs_nf["v_render_colors"],
        inputs_nf["v_render_alphas"],
        absgrad=True,
    )

    for k in ["v_means2d", "v_conics", "v_colors", "v_opacities", "v_means2d_abs"]:
        got = ref_nf[k]
        exp = ref64_nf[k]
        assert torch.equal(
            torch.isnan(got), torch.isnan(exp)
        ), f"nonfinite {k}: isnan mask mismatch"
        assert torch.equal(
            torch.isposinf(got), torch.isposinf(exp)
        ), f"nonfinite {k}: +inf mask mismatch"
        assert torch.equal(
            torch.isneginf(got), torch.isneginf(exp)
        ), f"nonfinite {k}: -inf mask mismatch"
        finite_mask = torch.isfinite(exp)
        if bool(finite_mask.any()):
            torch.testing.assert_close(
                got[finite_mask].to(torch.float64),
                exp[finite_mask],
                rtol=2e-4,
                atol=2e-4,
                msg=f"nonfinite {k}: finite entries vs fp64",
            )


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("sh_degree", [None, 3])
@pytest.mark.parametrize("absgrad", [False, True])
def test_rasterization_end_to_end_deterministic(
    packed: bool,
    sh_degree: Optional[int],
    absgrad: bool,
):
    """End-to-end single-camera rasterization(..., sh_degree=3, deterministic=True) is 10-run bit-exact."""
    torch.manual_seed(42)
    (
        means,
        quats,
        scales,
        opacities,
        rgb_colors,
        viewmats,
        Ks,
        width,
        height,
    ) = load_test_data(
        device=device,
        data_path=os.path.join(os.path.dirname(__file__), "../assets/test_garden.npz"),
    )
    # Single-camera view (C = 1) matching standard 3DGS training.
    viewmats = viewmats[:1].contiguous()
    Ks = Ks[:1].contiguous()
    # Downscale resolution slightly so the 8-combination parametrized test runs quickly.
    scale_factor = 4
    width = width // scale_factor
    height = height // scale_factor
    Ks = Ks.clone()
    Ks[:, :2, :] /= scale_factor

    N = means.shape[0]
    if sh_degree is not None:
        K = (sh_degree + 1) ** 2
        colors_base = torch.randn((N, K, 3), device=device) * 0.25
        colors_base[:, 0, :] = rgb_colors
    else:
        colors_base = rgb_colors

    gen = torch.Generator(device=device)
    gen.manual_seed(123)
    target_img = torch.rand((1, height, width, 3), generator=gen, device=device)

    def run_once(deterministic: bool) -> Dict[str, Optional[torch.Tensor]]:
        m = means.detach().clone().requires_grad_(True)
        q = quats.detach().clone().requires_grad_(True)
        s = scales.detach().clone().requires_grad_(True)
        o = opacities.detach().clone().requires_grad_(True)
        c = colors_base.detach().clone().requires_grad_(True)

        render_colors, render_alphas, meta = rasterization(
            means=m,
            quats=q,
            scales=s,
            opacities=o,
            colors=c,
            viewmats=viewmats,
            Ks=Ks,
            width=width,
            height=height,
            sh_degree=sh_degree,
            packed=packed,
            absgrad=absgrad,
            deterministic=deterministic,
        )
        loss = torch.abs(render_colors - target_img).mean() + 0.1 * render_alphas.mean()
        loss.backward()
        return {
            "render_colors": render_colors.detach(),
            "v_means": m.grad.detach().clone(),
            "v_quats": q.grad.detach().clone(),
            "v_scales": s.grad.detach().clone(),
            "v_opacities": o.grad.detach().clone(),
            "v_colors": c.grad.detach().clone(),
            "v_means2d_abs": (
                meta["means2d"].absgrad.detach().clone() if absgrad else None
            ),
        }

    ref = run_once(deterministic=True)
    base = run_once(deterministic=False)

    grad_keys = ["v_means", "v_quats", "v_scales", "v_opacities", "v_colors"]
    if absgrad:
        grad_keys.append("v_means2d_abs")

    for k in grad_keys:
        assert ref[k] is not None and torch.isfinite(ref[k]).all(), f"{k} non-finite"
        torch.testing.assert_close(
            ref[k], base[k], rtol=5e-4, atol=5e-4, msg=f"end-to-end {k} vs baseline"
        )

    for run_idx in range(9):
        cur = run_once(deterministic=True)
        for k in grad_keys:
            assert _bit_equal(ref[k], cur[k]), (
                f"End-to-end run {run_idx + 1} diverged on {k} "
                f"(packed={packed}, sh_degree={sh_degree}, absgrad={absgrad})"
            )


@pytest.mark.parametrize("packed", [False, True])
def test_rasterization_end_to_end_deterministic_batched_two_cameras(packed: bool):
    """End-to-end rasterization(..., sh_degree=3, deterministic=True) with C=2 and batch_dims=(2,)."""
    torch.manual_seed(43)
    (
        means,
        quats,
        scales,
        opacities,
        rgb_colors,
        viewmats,
        Ks,
        width,
        height,
    ) = load_test_data(
        device=device,
        data_path=os.path.join(os.path.dirname(__file__), "../assets/test_garden.npz"),
    )

    B = 2
    C = 2
    sh_degree = 3
    scale_factor = 4
    width = width // scale_factor
    height = height // scale_factor
    Ks = Ks[:C].clone()
    Ks[:, :2, :] /= scale_factor

    means_b = means.unsqueeze(0).expand(B, -1, -1).clone()
    means_b[1] = means_b[1] + 0.01
    means_b = means_b.contiguous()
    quats_b = quats.unsqueeze(0).expand(B, -1, -1).clone().contiguous()
    scales_b = scales.unsqueeze(0).expand(B, -1, -1).clone().contiguous()
    opacities_b = opacities.unsqueeze(0).expand(B, -1).clone().contiguous()
    viewmats_b = viewmats[:C].unsqueeze(0).expand(B, -1, -1, -1).clone()
    viewmats_b[1, :, :3, 3] = viewmats_b[1, :, :3, 3] + 0.05
    viewmats_b = viewmats_b.contiguous()
    Ks_b = Ks.unsqueeze(0).expand(B, -1, -1, -1).clone().contiguous()

    N = means.shape[0]
    K = (sh_degree + 1) ** 2
    colors_base = torch.randn((N, K, 3), device=device) * 0.25
    colors_base[:, 0, :] = rgb_colors

    gen = torch.Generator(device=device)
    gen.manual_seed(456)
    target_img = torch.rand((B, C, height, width, 3), generator=gen, device=device)

    def run_once(deterministic: bool) -> Dict[str, torch.Tensor]:
        m = means_b.detach().clone().requires_grad_(True)
        q = quats_b.detach().clone().requires_grad_(True)
        s = scales_b.detach().clone().requires_grad_(True)
        o = opacities_b.detach().clone().requires_grad_(True)
        c = colors_base.detach().clone().requires_grad_(True)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            render_colors, render_alphas, meta = rasterization(
                means=m,
                quats=q,
                scales=s,
                opacities=o,
                colors=c,
                viewmats=viewmats_b,
                Ks=Ks_b,
                width=width,
                height=height,
                sh_degree=sh_degree,
                packed=packed,
                absgrad=True,
                deterministic=deterministic,
            )
        assert (
            len(caught) == 0
        ), f"Unexpected warning for C=2 without viewmats grad: {[str(w.message) for w in caught]}"
        assert render_colors.shape == (B, C, height, width, 3)
        assert render_alphas.shape == (B, C, height, width, 1)

        loss = torch.abs(render_colors - target_img).mean() + 0.1 * render_alphas.mean()
        loss.backward()
        return {
            "v_means": m.grad.detach().clone(),
            "v_quats": q.grad.detach().clone(),
            "v_scales": s.grad.detach().clone(),
            "v_opacities": o.grad.detach().clone(),
            "v_colors": c.grad.detach().clone(),
            "v_means2d_abs": meta["means2d"].absgrad.detach().clone(),
        }

    ref = run_once(deterministic=True)
    base = run_once(deterministic=False)

    grad_keys = [
        "v_means",
        "v_quats",
        "v_scales",
        "v_opacities",
        "v_colors",
        "v_means2d_abs",
    ]
    for k in grad_keys:
        assert torch.isfinite(ref[k]).all(), f"batched C=2 {k} non-finite"
        torch.testing.assert_close(
            ref[k],
            base[k],
            rtol=5e-4,
            atol=5e-4,
            msg=f"batched C=2 {k} vs baseline (packed={packed})",
        )

    for run_idx in range(9):
        cur = run_once(deterministic=True)
        for k in grad_keys:
            assert _bit_equal(ref[k], cur[k]), (
                f"Batched C=2 run {run_idx + 1} diverged on {k} " f"(packed={packed})"
            )


def test_deterministic_validation_and_edge_cases():
    """Verify default backwards compatibility, with_eval3d rejection, and empty intersections."""
    inputs = _prepare_rasterize_inputs(
        width=64,
        height=64,
        num_gaussians=64,
        channels=3,
        packed=False,
        batch_dims=(),
        seed=501,
    )

    # 1. Direct torch.ops call with legacy 13 positional arguments still succeeds (default deterministic=False).
    out_legacy = torch.ops.gsplat.rasterize_to_pixels_3dgs(
        inputs["means2d"],
        inputs["conics"],
        inputs["colors"],
        inputs["opacities"],
        inputs["backgrounds"],
        None,
        inputs["width"],
        inputs["height"],
        inputs["tile_size"],
        inputs["isect_offsets"],
        inputs["flatten_ids"],
        False,
        False,
    )
    assert len(out_legacy) == 4

    # 2. Empty intersections (n_isects == 0) with deterministic=True produces exact zeros.
    empty_inputs = dict(inputs)
    empty_inputs["isect_offsets"] = torch.zeros_like(inputs["isect_offsets"])
    empty_inputs["flatten_ids"] = torch.empty((0,), dtype=torch.int32, device=device)
    empty_out = _run_rasterize_bwd(
        empty_inputs, packed=False, absgrad=True, deterministic=True
    )
    for k in ["v_means2d", "v_conics", "v_colors", "v_opacities", "v_means2d_abs"]:
        assert _bit_equal(
            empty_out[k], torch.zeros_like(empty_out[k])
        ), f"empty isects {k} was not exact zeros"

    # 3. Legacy torch.ops calls for spherical_harmonics and spherical_harmonics_l1_plus
    # omitting viewmats_rs and deterministic still succeed.
    sh_means = torch.randn((32, 3), device=device)
    sh_viewmats = torch.eye(4, device=device).unsqueeze(0)
    sh_coeffs = torch.randn((32, 16, 3), device=device)
    sh_out = torch.ops.gsplat.spherical_harmonics(
        3, sh_means, sh_viewmats, sh_coeffs, None, None, None, None
    )
    assert sh_out.shape == (1, 32, 3)
    sh_l1_out = torch.ops.gsplat.spherical_harmonics_l1_plus(
        3,
        sh_means,
        sh_viewmats,
        sh_coeffs[:, 1:, :].contiguous(),
        None,
        None,
        None,
        None,
    )
    assert sh_l1_out.shape == (1, 32, 3)

    # 4. with_eval3d=True + deterministic=True is rejected cleanly.
    means_small = torch.randn((16, 3), device=device)
    means_small[:, 2] = means_small[:, 2].abs() + 2.0
    quats_small = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).repeat(16, 1)
    scales_small = torch.full((16, 3), 0.1, device=device)
    opacities_small = torch.full((16,), 0.5, device=device)
    colors_small = torch.rand((16, 3), device=device)
    viewmats_1 = torch.eye(4, device=device).unsqueeze(0)
    Ks_1 = torch.tensor(
        [[[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]]], device=device
    )
    if gsplat.has_3dgut():
        with pytest.raises(RuntimeError, match="with_eval3d"):
            rasterization(
                means_small,
                quats_small,
                scales_small,
                opacities_small,
                colors_small,
                viewmats_1,
                Ks_1,
                64,
                64,
                with_eval3d=True,
                deterministic=True,
            )

    # 5. Non-deterministic end-to-end configs emit UserWarning when deterministic=True.
    viewmats_3 = viewmats_1.expand(3, 4, 4).contiguous()
    Ks_3 = Ks_1.expand(3, 3, 3).contiguous()
    with pytest.warns(UserWarning, match="C=3 > 2"):
        rasterization(
            means_small,
            quats_small,
            scales_small,
            opacities_small,
            colors_small,
            viewmats_3,
            Ks_3,
            64,
            64,
            deterministic=True,
        )

    viewmats_grad = viewmats_1.clone().requires_grad_(True)
    with pytest.warns(UserWarning, match="viewmats.requires_grad=True"):
        rasterization(
            means_small,
            quats_small,
            scales_small,
            opacities_small,
            colors_small,
            viewmats_grad,
            Ks_1,
            64,
            64,
            deterministic=True,
        )


@pytest.mark.parametrize("channels", [3, 8, 24, 32, 128])
@pytest.mark.parametrize("packed", [False, True])
def test_rasterize_to_pixels_deterministic_tile_size_4(channels: int, packed: bool):
    """Verify tile_size=4 (16-thread CTA) accuracy, non-dropped channels, and bit-exactness."""
    inputs = _prepare_rasterize_inputs(
        width=32,
        height=32,
        num_gaussians=120,
        channels=channels,
        packed=packed,
        batch_dims=(),
        tile_size=4,
        with_backgrounds=True,
        seed=600 + channels,
        radius_range=(2.0, 8.0),
    )

    det = _run_rasterize_bwd(inputs, packed=packed, absgrad=True, deterministic=True)
    base = _run_rasterize_bwd(inputs, packed=packed, absgrad=True, deterministic=False)
    ref64 = rasterize_to_pixels_bwd_ref_fp64(
        inputs["means2d"],
        inputs["conics"],
        inputs["colors"],
        inputs["opacities"],
        inputs["backgrounds"],
        inputs["width"],
        inputs["height"],
        inputs["tile_size"],
        inputs["isect_offsets"],
        inputs["flatten_ids"],
        inputs["v_render_colors"],
        inputs["v_render_alphas"],
        absgrad=True,
    )

    keys = [
        "v_means2d",
        "v_conics",
        "v_colors",
        "v_opacities",
        "v_backgrounds",
        "v_means2d_abs",
    ]
    # Every color channel must carry gradient (regression guard against 16-lane channel drop).
    assert (
        det["v_colors"].abs().amax(dim=tuple(range(det["v_colors"].ndim - 1))) > 0
    ).all()

    for k in keys:
        assert det[k] is not None and torch.isfinite(det[k]).all()
        torch.testing.assert_close(
            det[k].to(torch.float64), ref64[k], rtol=1e-4, atol=1e-4, msg=f"{k} vs fp64"
        )
        torch.testing.assert_close(
            det[k].to(torch.float64),
            base[k].to(torch.float64),
            rtol=2e-4,
            atol=2e-4,
            msg=f"{k} vs baseline",
        )

    for run_idx in range(9):
        cur = _run_rasterize_bwd(
            inputs, packed=packed, absgrad=True, deterministic=True
        )
        for k in keys:
            assert _bit_equal(det[k], cur[k]), (
                f"tile_size=4 run {run_idx + 1} diverged on {k} "
                f"(channels={channels}, packed={packed})"
            )

    # Also exercise the exact 2-pass fallback under tile_size=4 (WARP_SIZE=16).
    if channels == 24 and not packed:
        fb_inputs = dict(inputs)
        conics_bad = inputs["conics"].clone()
        conics_bad[0, :4, 0] = 0.05
        conics_bad[0, :4, 1] = 0.10
        conics_bad[0, :4, 2] = 0.05
        fb_inputs["conics"] = conics_bad

        fb_ref = _run_rasterize_bwd(
            fb_inputs, packed=False, absgrad=True, deterministic=True
        )
        for run_idx in range(9):
            fb_cur = _run_rasterize_bwd(
                fb_inputs, packed=False, absgrad=True, deterministic=True
            )
            for k in [
                "v_means2d",
                "v_conics",
                "v_colors",
                "v_opacities",
                "v_means2d_abs",
            ]:
                assert _bit_equal(
                    fb_ref[k], fb_cur[k]
                ), f"tile_size=4 fallback run {run_idx + 1} diverged on {k}"

        fb_ref64 = rasterize_to_pixels_bwd_ref_fp64(
            fb_inputs["means2d"],
            fb_inputs["conics"],
            fb_inputs["colors"],
            fb_inputs["opacities"],
            fb_inputs["backgrounds"],
            fb_inputs["width"],
            fb_inputs["height"],
            fb_inputs["tile_size"],
            fb_inputs["isect_offsets"],
            fb_inputs["flatten_ids"],
            fb_inputs["v_render_colors"],
            fb_inputs["v_render_alphas"],
            absgrad=True,
        )
        for k in ["v_means2d", "v_conics", "v_colors", "v_opacities", "v_means2d_abs"]:
            torch.testing.assert_close(
                fb_ref[k].to(torch.float64),
                fb_ref64[k],
                rtol=2e-4,
                atol=2e-4,
                msg=f"tile_size=4 fallback {k} vs fp64",
            )


@pytest.mark.parametrize("packed", [False, True])
def test_rasterize_to_pixels_deterministic_non_pow2_channels(packed: bool):
    """Verify non-power-of-2 channels > 8 (CDIM=21) exercising Pass 0 reduction and fast path."""
    inputs = _prepare_rasterize_inputs(
        width=64,
        height=64,
        num_gaussians=200,
        channels=21,
        packed=packed,
        batch_dims=(),
        tile_size=16,
        with_backgrounds=True,
        seed=701,
        radius_range=(3.0, 12.0),
    )

    det = _run_rasterize_bwd(inputs, packed=packed, absgrad=True, deterministic=True)
    base = _run_rasterize_bwd(inputs, packed=packed, absgrad=True, deterministic=False)
    ref64 = rasterize_to_pixels_bwd_ref_fp64(
        inputs["means2d"],
        inputs["conics"],
        inputs["colors"],
        inputs["opacities"],
        inputs["backgrounds"],
        inputs["width"],
        inputs["height"],
        inputs["tile_size"],
        inputs["isect_offsets"],
        inputs["flatten_ids"],
        inputs["v_render_colors"],
        inputs["v_render_alphas"],
        absgrad=True,
    )

    keys = [
        "v_means2d",
        "v_conics",
        "v_colors",
        "v_opacities",
        "v_backgrounds",
        "v_means2d_abs",
    ]
    assert (
        det["v_colors"].abs().amax(dim=tuple(range(det["v_colors"].ndim - 1))) > 0
    ).all()

    for k in keys:
        assert det[k] is not None and torch.isfinite(det[k]).all()
        torch.testing.assert_close(
            det[k].to(torch.float64), ref64[k], rtol=1e-4, atol=1e-4, msg=f"{k} vs fp64"
        )
        torch.testing.assert_close(
            det[k].to(torch.float64),
            base[k].to(torch.float64),
            rtol=2e-4,
            atol=2e-4,
            msg=f"{k} vs baseline",
        )

    for run_idx in range(9):
        cur = _run_rasterize_bwd(
            inputs, packed=packed, absgrad=True, deterministic=True
        )
        for k in keys:
            assert _bit_equal(
                det[k], cur[k]
            ), f"channels=21 run {run_idx + 1} diverged on {k} (packed={packed})"


def test_rasterize_to_pixels_deterministic_masks_and_masked_nan():
    """Verify tile masks with deterministic=True, including NaN/Inf inside masked-out tiles."""
    inputs = _prepare_rasterize_inputs(
        width=64,
        height=64,
        num_gaussians=200,
        channels=3,
        packed=False,
        batch_dims=(),
        tile_size=16,
        with_backgrounds=False,
        seed=801,
        radius_range=(4.0, 14.0),
    )

    # 4x4 grid of 16x16 tiles: mask out tiles (0, 0), (1, 2), and (3, 3).
    masks = torch.ones((1, 4, 4), dtype=torch.bool, device=device)
    masks[0, 0, 0] = False
    masks[0, 1, 2] = False
    masks[0, 3, 3] = False
    inputs["masks"] = masks

    # Inject NaN and Inf strictly inside masked-out tiles; per-tile Pass 0 skips
    # masked tiles directly so gradients stay finite and deterministic on the fast path.
    vrc = inputs["v_render_colors"].clone()
    vra = inputs["v_render_alphas"].clone()
    vrc[0, 4, 4, 0] = float("nan")
    vra[0, 5, 5, 0] = float("nan")
    vrc[0, 20, 36, 1] = float("inf")
    vrc[0, 21, 37, 2] = float("-inf")
    inputs["v_render_colors"] = vrc
    inputs["v_render_alphas"] = vra

    det = _run_rasterize_bwd(inputs, packed=False, absgrad=True, deterministic=True)
    base = _run_rasterize_bwd(inputs, packed=False, absgrad=True, deterministic=False)
    ref64 = rasterize_to_pixels_bwd_ref_fp64(
        inputs["means2d"],
        inputs["conics"],
        inputs["colors"],
        inputs["opacities"],
        inputs["backgrounds"],
        inputs["width"],
        inputs["height"],
        inputs["tile_size"],
        inputs["isect_offsets"],
        inputs["flatten_ids"],
        inputs["v_render_colors"],
        inputs["v_render_alphas"],
        absgrad=True,
        masks=masks,
    )

    keys = ["v_means2d", "v_conics", "v_colors", "v_opacities", "v_means2d_abs"]
    for k in keys:
        assert det[k] is not None
        assert torch.isfinite(det[k]).all(), f"masked tile NaN leaked into {k}"
        assert (
            det[k].abs().max() > 0
        ), f"expected non-zero grad on unmasked tiles for {k}"
        torch.testing.assert_close(
            det[k].to(torch.float64), ref64[k], rtol=1e-4, atol=1e-4, msg=f"{k} vs fp64"
        )
        torch.testing.assert_close(
            det[k].to(torch.float64),
            base[k].to(torch.float64),
            rtol=2e-4,
            atol=2e-4,
            msg=f"{k} vs baseline",
        )

    for run_idx in range(9):
        cur = _run_rasterize_bwd(inputs, packed=False, absgrad=True, deterministic=True)
        for k in keys:
            assert _bit_equal(
                det[k], cur[k]
            ), f"masked NaN run {run_idx + 1} diverged on {k}"

    # All-False tile mask with NaN in v_render_colors must emit exact zeros.
    all_masked_inputs = dict(inputs)
    all_masked_inputs["masks"] = torch.zeros((1, 4, 4), dtype=torch.bool, device=device)
    zero_out = _run_rasterize_bwd(
        all_masked_inputs, packed=False, absgrad=True, deterministic=True
    )
    for k in keys:
        assert _bit_equal(
            zero_out[k], torch.zeros_like(zero_out[k])
        ), f"all-masked {k} was not exact zeros"


def test_rasterize_to_pixels_deterministic_unrasterized_garbage_invariance():
    """Unrasterized rows (packed=False) must never affect rasterized grads or trigger fallback."""
    width, height, tile_size = 64, 64, 16
    num_rasterized = 100
    num_unrasterized = 20
    N = num_rasterized + num_unrasterized
    channels = 3

    inputs = _prepare_rasterize_inputs(
        width=width,
        height=height,
        num_gaussians=N,
        channels=channels,
        packed=False,
        batch_dims=(),
        tile_size=tile_size,
        with_backgrounds=True,
        seed=850,
        radius_range=(4.0, 12.0),
    )

    # Rebuild tile intersections with radii=0 for the last num_unrasterized Gaussians
    # so they are completely absent from flatten_ids (matching culled rows in packed=False).
    tw = math.ceil(width / float(tile_size))
    th = math.ceil(height / float(tile_size))
    radii = torch.full((1, N, 2), 8, dtype=torch.int32, device=device)
    radii[0, num_rasterized:, :] = 0
    depths = torch.linspace(1.0, 10.0, N, device=device).unsqueeze(0)
    _, isect_ids, flatten_ids = isect_tiles(
        inputs["means2d"], radii, depths, tile_size, tw, th, packed=False
    )
    assert bool((flatten_ids < num_rasterized).all())
    assert flatten_ids.numel() > 0
    inputs["isect_offsets"] = isect_offset_encode(isect_ids, 1, tw, th).reshape(
        1, th, tw
    )
    inputs["flatten_ids"] = flatten_ids

    ref = _run_rasterize_bwd(inputs, packed=False, absgrad=True, deterministic=True)
    ref64 = rasterize_to_pixels_bwd_ref_fp64(
        inputs["means2d"],
        inputs["conics"],
        inputs["colors"],
        inputs["opacities"],
        inputs["backgrounds"],
        width,
        height,
        tile_size,
        inputs["isect_offsets"],
        inputs["flatten_ids"],
        inputs["v_render_colors"],
        inputs["v_render_alphas"],
        absgrad=True,
    )

    keys = ["v_means2d", "v_conics", "v_colors", "v_opacities", "v_means2d_abs"]
    for k in keys:
        assert torch.isfinite(ref[k]).all()
        torch.testing.assert_close(
            ref[k].to(torch.float64),
            ref64[k],
            rtol=1e-4,
            atol=1e-4,
            msg=f"clean baseline {k} vs fp64",
        )

    # Inject extreme finite values, NaN, +Inf, and non-SPD garbage conics strictly into
    # unrasterized rows; rasterized gradients must remain bit-for-bit identical to ref
    # (proving Pass 0 never reads unrasterized rows and never triggers overflow fallback).
    garbage_cases = [
        ("large_1e3", 1e3, (-1.0, 5.0, -1.0)),
        ("huge_1e30", 1e30, (0.0, 0.0, 0.0)),
        ("nan", float("nan"), (float("nan"), float("nan"), float("nan"))),
        ("posinf", float("inf"), (float("inf"), float("-inf"), float("inf"))),
    ]
    for label, color_fill, conic_fill in garbage_cases:
        dirty = dict(inputs)
        colors_dirty = inputs["colors"].clone()
        colors_dirty[0, num_rasterized:, :] = color_fill
        conics_dirty = inputs["conics"].clone()
        conics_dirty[0, num_rasterized:, 0] = conic_fill[0]
        conics_dirty[0, num_rasterized:, 1] = conic_fill[1]
        conics_dirty[0, num_rasterized:, 2] = conic_fill[2]
        dirty["colors"] = colors_dirty
        dirty["conics"] = conics_dirty

        out = _run_rasterize_bwd(dirty, packed=False, absgrad=True, deterministic=True)
        for k in keys:
            assert _bit_equal(
                out[k][:, :num_rasterized], ref[k][:, :num_rasterized]
            ), f"unrasterized garbage ({label}) perturbed rasterized {k}"
            assert _bit_equal(
                out[k][:, num_rasterized:], torch.zeros_like(out[k][:, num_rasterized:])
            ), f"unrasterized garbage ({label}) produced non-zero grad on culled {k}"


def test_rasterize_to_pixels_deterministic_outlier_pixel_locality():
    """An outlier v_render_alpha in one tile must not degrade precision in other tiles."""
    width, height, tile_size = 64, 64, 16
    tw = math.ceil(width / float(tile_size))
    th = math.ceil(height / float(tile_size))
    channels = 3
    n_corner = 8
    n_clean = 40
    N = n_corner + n_clean

    gen = torch.Generator(device=device)
    gen.manual_seed(860)

    # Place corner Gaussians strictly inside tile (0, 0) and clean Gaussians strictly
    # inside tiles (2..3, 2..3) with radius 4 so their tile footprints are disjoint.
    mx_corner = torch.rand((1, n_corner), generator=gen, device=device) * 6.0 + 5.0
    my_corner = torch.rand((1, n_corner), generator=gen, device=device) * 6.0 + 5.0
    mx_clean = torch.rand((1, n_clean), generator=gen, device=device) * 20.0 + 38.0
    my_clean = torch.rand((1, n_clean), generator=gen, device=device) * 20.0 + 38.0
    means2d = torch.stack(
        [
            torch.cat([mx_corner, mx_clean], dim=1),
            torch.cat([my_corner, my_clean], dim=1),
        ],
        dim=-1,
    ).contiguous()

    conics = torch.zeros((1, N, 3), device=device)
    conics[..., 0] = 0.25
    conics[..., 2] = 0.25
    radii = torch.full((1, N, 2), 4, dtype=torch.int32, device=device)
    depths = torch.rand((1, N), generator=gen, device=device) * 5.0 + 1.0
    colors = torch.rand((1, N, channels), generator=gen, device=device)
    opacities = torch.rand((1, N), generator=gen, device=device) * 0.6 + 0.2

    _, isect_ids, flatten_ids = isect_tiles(
        means2d, radii, depths, tile_size, tw, th, packed=False
    )
    isect_offsets = isect_offset_encode(isect_ids, 1, tw, th).reshape(1, th, tw)

    t0_start = int(isect_offsets[0, 0, 0].item())
    t0_end = int(isect_offsets[0, 0, 1].item())
    assert t0_end > t0_start
    assert bool((flatten_ids[t0_start:t0_end] < n_corner).all())

    v_render_colors = (
        torch.randn((1, height, width, channels), generator=gen, device=device) * 1e-4
    )
    v_render_alphas_base = (
        torch.randn((1, height, width, 1), generator=gen, device=device) * 1e-4
    )

    base_inputs = {
        "means2d": means2d,
        "conics": conics,
        "colors": colors,
        "opacities": opacities,
        "backgrounds": None,
        "isect_offsets": isect_offsets,
        "flatten_ids": flatten_ids,
        "v_render_colors": v_render_colors,
        "v_render_alphas": v_render_alphas_base,
        "width": width,
        "height": height,
        "tile_size": tile_size,
    }
    clean_det = _run_rasterize_bwd(
        base_inputs, packed=False, absgrad=True, deterministic=True
    )

    keys = ["v_means2d", "v_conics", "v_colors", "v_opacities", "v_means2d_abs"]
    # Test both a moderate corner outlier (0.2) and an extreme expected-depth D/alpha^2
    # spike (1e8) in tile (0, 0): non-outlier tiles must retain tight relative accuracy
    # vs float64 and stay bit-identical to the clean no-outlier run.
    for spike in [0.2, 1e8]:
        outlier_inputs = dict(base_inputs)
        vra = v_render_alphas_base.clone()
        vra[0, 8, 8, 0] = spike
        outlier_inputs["v_render_alphas"] = vra

        det = _run_rasterize_bwd(
            outlier_inputs, packed=False, absgrad=True, deterministic=True
        )
        ref64 = rasterize_to_pixels_bwd_ref_fp64(
            means2d,
            conics,
            colors,
            opacities,
            None,
            width,
            height,
            tile_size,
            isect_offsets,
            flatten_ids,
            v_render_colors,
            vra,
            absgrad=True,
        )
        for k in keys:
            assert torch.isfinite(det[k]).all(), f"spike={spike}: non-finite {k}"
            clean_got = det[k][:, n_corner:]
            clean_ref64 = ref64[k][:, n_corner:]
            ref_scale = clean_ref64.abs().max().item()
            assert ref_scale > 0.0
            torch.testing.assert_close(
                clean_got.to(torch.float64),
                clean_ref64,
                rtol=1e-4,
                atol=1e-4 * ref_scale,
                msg=f"spike={spike}: non-outlier {k} degraded vs fp64",
            )
            assert _bit_equal(
                clean_got, clean_det[k][:, n_corner:]
            ), f"spike={spike}: corner tile outlier perturbed non-outlier {k}"


@pytest.mark.parametrize("sh_degree", [1, 3, 4])
@pytest.mark.parametrize("channels", [1, 3, 4, 5, 8])
@pytest.mark.parametrize("batch_dims", [(), (2,)])
def test_spherical_harmonics_deterministic_backward(
    sh_degree: int,
    channels: int,
    batch_dims: Tuple[int, ...],
):
    """Verify bit-exact backward determinism for spherical_harmonics and spherical_harmonics_l1_plus with viewmats grads."""
    torch.manual_seed(900 + sh_degree * 10 + channels)

    N = 1000
    C = 2
    K = (4 + 1) ** 2
    coeffs_base = torch.randn((N, K, channels), device=device)
    shN_base = coeffs_base[:, 1:, :].contiguous()
    means_base = torch.randn(*batch_dims, N, 3, device=device)
    viewmats_base = torch.eye(4, device=device).expand(*batch_dims, C, 4, 4).clone()
    angles = torch.randn(*batch_dims, C, device=device)
    viewmats_base[..., 0, 0] = angles.cos()
    viewmats_base[..., 0, 1] = -angles.sin()
    viewmats_base[..., 1, 0] = angles.sin()
    viewmats_base[..., 1, 1] = angles.cos()
    viewmats_base[..., :3, 3] = torch.randn(*batch_dims, C, 3, device=device)
    viewmats_base = viewmats_base.contiguous()
    v_colors = torch.randn(*batch_dims, C, N, channels, device=device)

    def run_sh(op_fn, src_coeffs: torch.Tensor, deterministic: bool):
        c = src_coeffs.detach().clone().requires_grad_(True)
        m = means_base.detach().clone().requires_grad_(True)
        vm = viewmats_base.detach().clone().requires_grad_(True)
        out = op_fn(sh_degree, m, vm, c, deterministic=deterministic)
        v_c, v_m, v_vm = torch.autograd.grad(
            outputs=out, inputs=(c, m, vm), grad_outputs=v_colors
        )
        return v_c.detach(), v_m.detach(), v_vm.detach()

    for label, op_fn, src_coeffs, base_kernel, per_gaussian_kernel in [
        (
            "spherical_harmonics",
            spherical_harmonics,
            coeffs_base,
            "spherical_harmonics_bwd_kernel",
            "spherical_harmonics_bwd_per_gaussian_kernel",
        ),
        (
            "spherical_harmonics_l1_plus",
            spherical_harmonics_l1_plus,
            shN_base,
            "spherical_harmonics_l1_plus_bwd_kernel",
            "spherical_harmonics_l1_plus_bwd_per_gaussian_kernel",
        ),
    ]:
        det_ref = run_sh(op_fn, src_coeffs, deterministic=True)
        base_ref = run_sh(op_fn, src_coeffs, deterministic=False)

        for name, det_g, base_g, atol in [
            ("v_coeffs", det_ref[0], base_ref[0], 1e-4),
            ("v_means", det_ref[1], base_ref[1], 1e-4),
            ("v_viewmats", det_ref[2], base_ref[2], 2e-3),
        ]:
            assert torch.isfinite(det_g).all(), f"{label} {name} non-finite"
            torch.testing.assert_close(
                det_g, base_g, rtol=1e-4, atol=atol, msg=f"{label} {name} vs baseline"
            )

        for run_idx in range(9):
            cur = run_sh(op_fn, src_coeffs, deterministic=True)
            for idx, name in enumerate(["v_coeffs", "v_means", "v_viewmats"]):
                assert _bit_equal(det_ref[idx], cur[idx]), (
                    f"{label} run {run_idx + 1} diverged on {name} "
                    f"(sh_degree={sh_degree}, channels={channels}, batch_dims={batch_dims})"
                )

        # Deterministic SH backward is gated explicitly on deterministic=True:
        # toggling torch.use_deterministic_algorithms must leave deterministic=False
        # on the baseline kernel, while deterministic=True launches the per-Gaussian
        # kernel for all channel counts D (including divisors of 32).
        if sh_degree == 3 and batch_dims == ():
            prev_det = torch.are_deterministic_algorithms_enabled()
            prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
            try:
                torch.use_deterministic_algorithms(True)
                torch.cuda.synchronize()
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as prof_non_det:
                    non_det_under_global = run_sh(
                        op_fn, src_coeffs, deterministic=False
                    )
                    torch.cuda.synchronize()
                non_det_kernels = [evt.key for evt in prof_non_det.key_averages()]
                assert any(base_kernel in name for name in non_det_kernels), (
                    f"{label} did not launch {base_kernel} with deterministic=False "
                    f"(channels={channels}); saw {non_det_kernels}"
                )
                assert not any(
                    per_gaussian_kernel in name for name in non_det_kernels
                ), (
                    f"{label} unexpectedly launched {per_gaussian_kernel} with "
                    f"deterministic=False under global deterministic mode "
                    f"(channels={channels})"
                )

                torch.cuda.synchronize()
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as prof_det:
                    det_under_global = run_sh(op_fn, src_coeffs, deterministic=True)
                    torch.cuda.synchronize()
                det_kernels = [evt.key for evt in prof_det.key_averages()]
                assert any(per_gaussian_kernel in name for name in det_kernels), (
                    f"{label} did not launch {per_gaussian_kernel} with "
                    f"deterministic=True (channels={channels}); saw {det_kernels}"
                )
                assert not any(base_kernel in name for name in det_kernels), (
                    f"{label} unexpectedly launched {base_kernel} with "
                    f"deterministic=True (channels={channels})"
                )
            finally:
                torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
            for idx, (name, atol) in enumerate(
                [("v_coeffs", 1e-4), ("v_means", 1e-4), ("v_viewmats", 2e-3)]
            ):
                assert torch.isfinite(non_det_under_global[idx]).all()
                torch.testing.assert_close(
                    non_det_under_global[idx],
                    base_ref[idx],
                    rtol=1e-4,
                    atol=atol,
                    msg=f"{label} deterministic=False under global flag {name}",
                )
                assert _bit_equal(
                    det_ref[idx], det_under_global[idx]
                ), f"{label} explicit deterministic=True diverged under global flag on {name}"
