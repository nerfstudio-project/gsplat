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

"""Satellite-only RPC render with an expected hit-distance depth map.

:func:`rpc_expected_depth_rasterization` is an opt-in alternative to the RPC
branch of :func:`gsplat.rendering.wrapping_rasterization`. Each Gaussian is
evaluated in 3D along the explicit per-pixel RPC ray (the eval3d response), and
the depth map is the alpha-composited expected hit distance
``sum_i w_i t_i / sum_i w_i``. That is the ``RGB-Ed`` quantity of the earlier
``camera_model="rpc", with_ut=True, with_eval3d=True`` renderer.

The footprint used for tile binning and the sort depth come from the analytic
RPC Jacobian in :mod:`gsplat.rpc`, not from an unscented transform. There is
no RPC ``CameraModelType``; the eval3d kernel reads the explicit rays.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor

from .cuda._constants import ALPHA_THRESHOLD, MAX_ALPHA, TRANSMITTANCE_THRESHOLD
from .rendering import (
    face_axis_normals,
    oriented_normals,
    project_rpc_gaussians,
    shortest_axis_normals,
)

# rgb 3, oriented normal 3, shortest-axis normal 3, sort depth, its square,
# 4 zero pads, then the hit distance. The eval3d kernel writes the hit
# distance into the last channel, and 16 is a compiled channel count.
_FEATURE_CHANNELS = 16
_HIT_CHANNEL = _FEATURE_CHANNELS - 1


def rpc_tile_radii(
    means2d: Float[Tensor, "N 2"],
    cov2d: Float[Tensor, "N 2 2"],
    opacities: Float[Tensor, "N"],
    width: int,
    height: int,
    *,
    pad: float = 1.15,
) -> Int[Tensor, "N 2"]:
    """Opacity-aware pixel radii, scaled by ``pad``, zero for culled Gaussians.

    The bound is the 3DGUT one: ``min(3.33, sqrt(2 log(opacity / (1/255))))``
    standard deviations, limited by the larger eigenvalue, then multiplied by
    the RPC footprint pad. ``means2d`` is in gsplat pixel coordinates, where
    pixel ``(i, j)`` covers ``[i, i + 1) x [j, j + 1)``.
    """

    cov2d = cov2d.detach()
    opacities = opacities.detach()
    det = cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1] * cov2d[:, 1, 0]
    diag = torch.diagonal(cov2d, dim1=-2, dim2=-1)
    visible = (opacities >= ALPHA_THRESHOLD) & (det > 0) & (diag > 0).all(dim=-1)
    extend = torch.sqrt(
        2.0 * torch.log((opacities / ALPHA_THRESHOLD).clamp(min=1.0))
    ).clamp(max=3.33)
    half_trace = 0.5 * diag.sum(dim=-1)
    largest = half_trace + torch.sqrt((half_trace.square() - det).clamp(min=0.01))
    radius = torch.minimum(
        extend[:, None] * diag.clamp(min=0.0).sqrt(),
        (extend * largest.clamp(min=0.0).sqrt())[:, None],
    )
    radius = torch.ceil(torch.ceil(radius) * pad)
    bounds = radius.new_tensor([float(width), float(height)])
    centres = means2d.detach().to(radius.dtype)
    inside = ((centres + radius > 0) & (centres - radius < bounds)).all(dim=-1)
    keep = visible & inside & (radius.amax(dim=-1) > 0)
    return torch.where(keep[:, None], radius, 0).to(torch.int32)


def _gaussian_space_rays(
    means: Tensor, quats: Tensor, scales: Tensor, origins: Tensor, directions: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Squared ray-to-centre distance, hit distance, and a behind-origin mask.

    This is the eval3d kernel's math. ``origins`` and ``directions`` are
    ``[P, 1, 3]``; the Gaussians are ``[N, ...]``. Returns ``[P, N]`` tensors.
    """

    from .utils import normalized_quat_to_rotmat

    rotation = normalized_quat_to_rotmat(F.normalize(quats, dim=-1))
    inverse = rotation.transpose(-1, -2) / scales[..., :, None]
    gro = torch.einsum("nij,pnj->pni", inverse, origins - means[None])
    grd = F.normalize(
        torch.einsum("nij,pnj->pni", inverse, directions.expand_as(gro)), dim=-1
    )
    hit_t = (grd * -gro).sum(dim=-1)
    distance = torch.linalg.cross(grd, gro, dim=-1).square().sum(dim=-1)
    hit = torch.linalg.vector_norm(scales[None] * grd * hit_t[..., None], dim=-1)
    return distance, hit, hit_t < 0


def _eval3d_reference(
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    opacities: Tensor,
    features: Tensor,
    rays: Tensor,
    tile_means2d: Tensor,
    radii: Tensor,
    depths: Tensor,
    tile_size: int,
    pixel_chunk: int = 4096,
) -> tuple[Tensor, Tensor]:
    """Dense torch eval3d composite with the CUDA culling and termination rules.

    A Gaussian reaches a pixel only when the pixel's tile is inside its tile
    box. Gaussians are taken front to back by ``depths``. Alpha is clamped to
    ``MAX_ALPHA``, dropped below ``ALPHA_THRESHOLD``, and a pixel stops at the
    first Gaussian whose next transmittance is at or below
    ``TRANSMITTANCE_THRESHOLD``. The last feature channel is replaced per
    sample by the hit distance. Autograd provides the backward.
    """

    height, width = rays.shape[:2]
    active = (radii > 0).all(dim=-1).nonzero().squeeze(-1)
    active = active[torch.argsort(depths.detach()[active], stable=True)]
    channels = features.shape[-1]
    colors = features.new_zeros(height * width, channels)
    alphas = features.new_zeros(height * width)
    if active.numel() == 0:
        return colors.view(height, width, channels), alphas.view(height, width)
    tile_width = math.ceil(width / tile_size)
    tile_height = math.ceil(height / tile_size)
    centre = tile_means2d.detach()[active] / tile_size
    extent = radii[active].to(centre.dtype) / tile_size
    limits = centre.new_tensor([tile_width, tile_height])
    tile_min = torch.minimum(torch.floor(centre - extent).clamp(min=0), limits)
    tile_max = torch.minimum(torch.ceil(centre + extent).clamp(min=0), limits)
    mean, quat, scale = means[active], quats[active], scales[active]
    opacity, feature = opacities[active], features[active]
    rays = rays.reshape(-1, 6).to(means.dtype)
    row, col = torch.meshgrid(
        torch.arange(height, device=means.device),
        torch.arange(width, device=means.device),
        indexing="ij",
    )
    pixel_tiles = torch.stack(
        (col.reshape(-1) // tile_size, row.reshape(-1) // tile_size), dim=-1
    ).to(centre.dtype)
    pieces, coverage = [], []
    for start in range(0, height * width, pixel_chunk):
        stop = min(start + pixel_chunk, height * width)
        tiles = pixel_tiles[start:stop, None]
        covered = ((tiles >= tile_min[None]) & (tiles < tile_max[None])).all(dim=-1)
        distance, hit, behind = _gaussian_space_rays(
            mean,
            quat,
            scale,
            rays[start:stop, None, :3],
            rays[start:stop, None, 3:],
        )
        response = torch.exp(-0.5 * torch.where(behind, 0.0, distance))
        alpha = (opacity[None] * response).clamp(max=MAX_ALPHA)
        alpha = torch.where(covered & ~behind & (alpha >= ALPHA_THRESHOLD), alpha, 0.0)
        transmittance = torch.cumprod(
            torch.cat((alpha.new_ones(alpha.shape[0], 1), 1.0 - alpha[:, :-1]), dim=1),
            dim=1,
        )
        keep = transmittance.detach() * (1.0 - alpha.detach()) > (
            TRANSMITTANCE_THRESHOLD
        )
        weight = torch.where(keep, alpha * transmittance, 0.0)
        blended = weight @ feature[:, :-1]
        hit_blend = (weight * hit).sum(dim=-1, keepdim=True)
        pieces.append(torch.cat((blended, hit_blend), dim=-1))
        coverage.append(weight.sum(dim=-1))
    colors = torch.cat(pieces, dim=0)
    alphas = torch.cat(coverage, dim=0)
    return colors.view(height, width, channels), alphas.view(height, width)


def _eval3d_cuda(
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    opacities: Tensor,
    features: Tensor,
    rays: Tensor,
    isect_offsets: Tensor,
    flatten_ids: Tensor,
    tile_size: int,
) -> tuple[Tensor, Tensor]:
    """gsplat's eval3d kernel with explicit rays and the hit-distance channel."""

    from .cuda._wrapper import rasterize_to_pixels_eval3d

    height, width = rays.shape[:2]
    # The kernel loads the explicit rays and does not run this camera. The
    # pinhole enum only selects a valid dispatch.
    viewmat = torch.eye(4, device=means.device, dtype=torch.float32)[None]
    intrinsics = torch.tensor(
        [[1.0, 0.0, width / 2.0], [0.0, 1.0, height / 2.0], [0.0, 0.0, 1.0]],
        device=means.device,
    )[None]
    colors, alphas = rasterize_to_pixels_eval3d(
        means.float().contiguous(),
        F.normalize(quats, dim=-1).float().contiguous(),
        scales.float().contiguous(),
        features.float()[None].contiguous(),
        opacities.float()[None].contiguous(),
        viewmat,
        intrinsics,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
        rays=rays.float()[None].contiguous(),
        camera_model="pinhole",
        use_hit_distance=True,
    )
    return colors[0], alphas[0, ..., 0]


@torch.no_grad()
def accumulate_pixel_error_to_gaussians_eval3d(
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    opacities: Tensor,
    rays: Tensor,
    pixel_error: Tensor,
    isect_offsets: Tensor,
    flatten_ids: Tensor,
    tile_size: int = 16,
) -> tuple[Tensor, Tensor]:
    """Accumulate errors using the CUDA eval3d render's per-ray blending weights.

    Inputs describe one view and reuse its culled opacities and intersections.
    NaN pixels contribute neither error nor weight. Both outputs are detached
    tensors of shape [N]; existing parameter gradients are left untouched.

    Feature gradients are weighted pixel sums. Replay the render with two
    zero feature channels and a hit-distance channel, then apply error and
    validity as their adjoints. This reuses eval3d's response, alpha cutoff,
    and transmittance termination without a separate accumulation kernel.
    """

    pixel_error = pixel_error.detach().reshape(rays.shape[:2]).float()
    scored = ~torch.isnan(pixel_error)
    grad_colors = torch.stack(
        (torch.where(scored, pixel_error, 0.0), scored, torch.zeros_like(pixel_error)),
        dim=-1,
    )
    with torch.enable_grad():
        features = means.new_zeros(
            (means.shape[0], 3), dtype=torch.float32, requires_grad=True
        )
        colors, _ = _eval3d_cuda(
            means.detach(),
            quats.detach(),
            scales.detach(),
            opacities.detach(),
            features,
            rays.detach(),
            isect_offsets,
            flatten_ids,
            tile_size,
        )
        (sums,) = torch.autograd.grad(colors, features, grad_outputs=grad_colors)
    return sums[:, 0], sums[:, 1]


def rpc_expected_depth_rasterization(
    means: Float[Tensor, "N 3"],
    quats: Float[Tensor, "N 4"],
    scales: Float[Tensor, "N 3"],
    opacities: Float[Tensor, "N"],
    colors: Float[Tensor, "N 3"],
    width: int,
    height: int,
    *,
    rpc,
    origin: Float[Tensor, "3"],
    rays: Float[Tensor, "H W 6"],
    normal_direction: Optional[Float[Tensor, "N 3"]] = None,
    normal_sign: Optional[Float[Tensor, "N"]] = None,
    height_range: Optional[tuple[float, float]] = None,
    blur_variance: float = 0.3,
    radius_pad: float = 1.15,
    tile_size: int = 16,
    backend: str = "auto",
) -> tuple[Tensor, Tensor, dict[str, Tensor | int]]:
    """RPC view rendered with eval3d alpha and the expected hit distance as depth.

    ``scales`` and ``opacities`` are activated values in metric ENU. ``rays`` is
    the ``origin + t * unit direction`` image from
    :func:`gsplat.rpc.rays_from_height_bank`; ray ``[row, column]`` belongs to RPC
    pixel ``(column, row)``.

    Projection reuses :func:`gsplat.rendering.project_rpc_gaussians`: the centre
    goes through the exact RPC, the covariance through its ENU Jacobian plus
    ``blur_variance``, and the sort depth is the centre's distance along the ray
    at its pixel. Gaussians outside ``height_range`` or behind the ray origin
    are culled. That footprint only bins tiles; per-pixel alpha is the 3D
    response ``opacity * exp(-d^2 / 2)`` along the pixel's ray.

    Returns ``(render_colors, render_alphas, info)`` in NHWC. Colors have shape
    [1, height, width, 3] and alphas [1, height, width, 1]. Info contains
    ``depth`` (expected hit distance, divided by alpha
    clamped at 1e-10), ``mean_depth`` (the same map), ``depth_variance`` (of the
    per-Gaussian sort depth under the same weights), ``normal``, ``axis_normal``,
    ``means2d``, ``radii``, and image/tile dimensions. CUDA renders also provide
    ``means``, ``quats``, ``scales``, culled ``opacities``, ``rays``,
    ``isect_offsets``, and ``flatten_ids`` for eval3d error accumulation.
    Scalar maps have shape [1, height, width, 1], normal maps
    [1, height, width, 3], and ``rays`` [1, height, width, 6]. Gaussian
    attributes and intersection metadata retain their existing shapes.
    ``backend`` is ``"cuda"`` for the eval3d kernel,
    ``"reference"`` for the dense torch version, or ``"auto"``, which picks the
    kernel for CUDA tensors.
    """

    if backend not in ("auto", "cuda", "reference"):
        raise ValueError(f"Unknown backend {backend}")
    if rays.shape != (height, width, 6):
        raise ValueError(
            f"rays must be [{height}, {width}, 6], got {tuple(rays.shape)}"
        )
    if colors.shape != (means.shape[0], 3):
        raise ValueError(f"colors must be [N, 3], got {tuple(colors.shape)}")
    use_cuda = backend == "cuda" or (backend == "auto" and means.is_cuda)
    if use_cuda and not means.is_cuda:
        raise RuntimeError("The eval3d kernel needs CUDA tensors")
    means2d, cov2d, depths, valid, directions = project_rpc_gaussians(
        means,
        quats,
        scales,
        rpc,
        origin,
        rays,
        blur_variance=blur_variance,
        height_range=height_range,
    )
    opacities = opacities * valid.to(dtype=opacities.dtype)
    if normal_direction is None or normal_sign is None:
        normals = means.new_zeros(means.shape[0], 3)
    else:
        normals = oriented_normals(normal_direction, normal_sign)
    axis_normals = shortest_axis_normals(quats, scales)
    axis_normals = face_axis_normals(
        axis_normals, directions.to(dtype=axis_normals.dtype)
    )
    tile_means2d = means2d + 0.5
    radii = rpc_tile_radii(
        tile_means2d, cov2d, opacities, width, height, pad=radius_pad
    )
    sort_depth = depths.detach()
    features = torch.cat(
        (
            colors,
            normals.to(colors.dtype),
            axis_normals.to(colors.dtype),
            depths[:, None].to(colors.dtype),
            depths[:, None].square().to(colors.dtype),
            colors.new_zeros(means.shape[0], _HIT_CHANNEL - 11),
            colors.new_zeros(means.shape[0], 1),
        ),
        dim=-1,
    )
    info = {}
    if use_cuda:
        from .cuda._wrapper import isect_offset_encode, isect_tiles

        tile_width = math.ceil(width / tile_size)
        tile_height = math.ceil(height / tile_size)
        isect_ids, flatten_ids = isect_tiles(
            tile_means2d.detach().float()[None],
            radii[None],
            sort_depth.float()[None],
            tile_size,
            tile_width,
            tile_height,
        )
        isect_offsets = isect_offset_encode(isect_ids, 1, tile_width, tile_height)
        out, alpha = _eval3d_cuda(
            means,
            quats,
            scales,
            opacities,
            features,
            rays,
            isect_offsets,
            flatten_ids,
            tile_size,
        )
        info.update(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            rays=rays[None],
            isect_offsets=isect_offsets,
            flatten_ids=flatten_ids,
        )
    else:
        out, alpha = _eval3d_reference(
            means,
            quats,
            scales,
            opacities,
            features,
            rays,
            tile_means2d,
            radii,
            sort_depth,
            tile_size,
        )
    out = out[None]
    alpha = alpha[None, ..., None]
    safe = alpha.clamp(min=1e-10)
    depth = out[..., _HIT_CHANNEL:] / safe
    centre_mean = out[..., 9:10] / safe
    variance = (out[..., 10:11] / safe - centre_mean.square()).clamp(min=0)
    variance = torch.where(alpha > 1e-8, variance, torch.zeros_like(variance))
    info.update(
        {
            "depth": depth,
            "mean_depth": depth,
            "depth_variance": variance,
            "normal": out[..., 3:6],
            "axis_normal": out[..., 6:9],
            "means2d": means2d,
            "radii": radii,
            "image_width": width,
            "image_height": height,
            "tile_size": tile_size,
        }
    )
    return out[..., :3], alpha, info


def normal_stencil_alpha_mask(
    alpha: Float[Tensor, "*batch H W"], min_alpha: float = 0.5
) -> Bool[Tensor, "*batch H W"]:
    """True where the pixel and its up, down, left, and right neighbours reach ``min_alpha``.

    This is the central-difference stencil of
    :func:`gsplat.rpc.ray_surface_normals` and :func:`gsplat.utils.depth_to_normal`,
    which difference rows ``i - 1, i + 1`` and columns ``j - 1, j + 1``. Border
    pixels have no full stencil and are always False. Diagonal neighbours are
    not part of the stencil and are not checked.
    """

    covered = alpha.detach() >= min_alpha
    mask = torch.zeros_like(covered)
    if alpha.shape[-1] < 3 or alpha.shape[-2] < 3:
        return mask
    mask[..., 1:-1, 1:-1] = (
        covered[..., 1:-1, 1:-1]
        & covered[..., :-2, 1:-1]
        & covered[..., 2:, 1:-1]
        & covered[..., 1:-1, :-2]
        & covered[..., 1:-1, 2:]
    )
    return mask


def mask_normals_to_alpha_stencil(
    normals: Float[Tensor, "*batch H W 3"],
    alpha: Float[Tensor, "*batch H W"],
    min_alpha: float = 0.5,
) -> tuple[Float[Tensor, "*batch H W 3"], Bool[Tensor, "*batch H W"]]:
    """Zero finite-difference normal targets whose stencil is not fully covered.

    Returns the masked targets and the mask: :func:`normal_stencil_alpha_mask`
    and a non-zero target. :func:`gsplat.losses.oriented_normal_loss` and
    :func:`gsplat.losses.shortest_axis_normal_loss` skip zero targets, so with
    these targets they score exactly the returned mask. Alpha is not altered.
    """

    mask = normal_stencil_alpha_mask(alpha, min_alpha) & (normals.norm(dim=-1) > 0)
    return torch.where(mask[..., None], normals, torch.zeros_like(normals)), mask
