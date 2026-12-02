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
"""SfM-free point-cloud initialization ported from G-SHARP v0.2.

Public API:

- :func:`multi_frame_depth_unprojection` — unproject masked depth maps from
  multiple frames into a shared world-space point cloud + per-point RGB.
  Ported from ``accumulate_multiframe_pointcloud`` in
  ``holohub/applications/surgical_scene_recon/training/gsplat_train.py``
  (lines 2036–2159 in the source).
- :func:`knn_scale_init` — per-Gaussian initial log-scale based on the mean
  distance to the ``k`` nearest neighbours in the point cloud. Pure-torch
  (uses ``torch.cdist`` + ``topk``) so the core library has no sklearn
  dependency. Numerically matches the G-SHARP path
  ``sqrt((knn(points, k+1)[:, 1:] ** 2).mean(dim=-1)).clamp_min(eps).log()``
  inside ``create_splats_with_optimizers`` (lines 1832–1838 in the source).
- :func:`plane_sweep_seeds` — NCC plane-sweep seeds on a metric ENU scene box.
  Opacity, quaternion, and colour are separate arguments of
  :func:`seed_gaussian_attributes` and :func:`median_projected_color`.
"""

from __future__ import annotations

import math
from dataclasses import fields, replace
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor


def multi_frame_depth_unprojection(
    images: Tensor,
    depths: Tensor,
    masks: Tensor,
    poses: Tensor,
    intrinsics: Tensor,
    max_points: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """Multi-frame depth unprojection into a shared world-space point cloud.

    For each frame, identifies valid pixels (``mask != 0`` AND ``depth > 0``),
    unprojects them to camera space using the per-frame pinhole intrinsics,
    and transforms to world space via the camera-to-world pose. All per-frame
    point sets are concatenated and (optionally) random-subsampled to
    ``max_points``.

    Args:
        images: ``(N, H, W, 3)`` RGB. ``uint8`` is normalized to ``[0, 1]``;
            float inputs are taken as-is.
        depths: ``(N, H, W)`` metric depth (zero = no measurement).
        masks: ``(N, H, W)`` mask (``!= 0`` = keep pixel).
        poses: ``(N, 4, 4)`` camera-to-world transforms.
        intrinsics: ``(N, 3, 3)`` per-frame pinhole intrinsics.
        max_points: Optional cap; a random subset is returned if exceeded.

    Returns:
        Tuple ``(xyz, rgb)``:

        - ``xyz`` ``(P, 3)`` — world-space coordinates.
        - ``rgb`` ``(P, 3)`` — float ``[0, 1]`` colors at the source pixels.

        Both are ``(0, 3)`` if no pixel passes the mask + valid-depth gate.

    Raises:
        ValueError: if leading dimensions disagree across the inputs.
    """
    n = images.shape[0]
    for name, t in (
        ("depths", depths),
        ("masks", masks),
        ("poses", poses),
        ("intrinsics", intrinsics),
    ):
        if t.shape[0] != n:
            raise ValueError(
                f"multi_frame_depth_unprojection: leading dim mismatch — "
                f"images has {n} frames but {name} has {t.shape[0]}."
            )

    h, w = images.shape[1:3]
    device = images.device

    images_f = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()
    depths_f = depths.float()
    masks_b = masks != 0

    v_coords, u_coords = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )

    xyz_chunks: list[Tensor] = []
    rgb_chunks: list[Tensor] = []

    for i in range(n):
        valid = masks_b[i] & (depths_f[i] > 0)
        if not bool(valid.any()):
            continue

        u_i = u_coords[valid]
        v_i = v_coords[valid]
        d_i = depths_f[i][valid]
        rgb_i = images_f[i][valid]

        k = intrinsics[i]
        fx, fy = k[0, 0], k[1, 1]
        cx, cy = k[0, 2], k[1, 2]

        x_cam = (u_i - cx) * d_i / fx
        y_cam = (v_i - cy) * d_i / fy
        z_cam = d_i

        cam_h = torch.stack(
            [x_cam, y_cam, z_cam, torch.ones_like(z_cam)], dim=-1
        )  # (P_i, 4)
        world_h = cam_h @ poses[i].T.float()  # (P_i, 4)
        xyz_chunks.append(world_h[:, :3])
        rgb_chunks.append(rgb_i)

    if not xyz_chunks:
        empty = torch.zeros(0, 3, device=device)
        return empty, empty.clone()

    xyz = torch.cat(xyz_chunks, dim=0)
    rgb = torch.cat(rgb_chunks, dim=0)

    if max_points is not None and xyz.shape[0] > max_points:
        idx = torch.randperm(xyz.shape[0], device=device)[:max_points]
        xyz = xyz[idx]
        rgb = rgb[idx]

    return xyz, rgb


def knn_scale_init(
    xyz: Tensor, k: int = 3, eps: float = 1e-7, chunk_size: int = 1024
) -> Tensor:
    """Per-point initial log-scale based on the mean distance to the *k* nearest neighbours.

    Pure-torch implementation (``cdist`` + ``topk``) — no sklearn dependency.
    For each point, computes the Euclidean distances to its *k* nearest other
    points (excluding self), takes the root-mean-square of those distances,
    clamps to *eps* (so duplicate points don't yield ``-inf`` after the log),
    then returns the natural log.

    The output is shape ``(N,)`` and is intended to be broadcast to a
    ``(N, 3)`` log-scale tensor by the caller (typical use:
    ``scales = result.unsqueeze(-1).repeat(1, 3)``), matching the convention
    in G-SHARP's ``create_splats_with_optimizers``.

    Args:
        xyz: Point cloud ``(N, 3)``.
        k: Number of nearest neighbours per point, excluding self
            (default ``3``).
        eps: Minimum distance clamp before the log; default ``1e-7``.
        chunk_size: Row-block size for the pairwise distance scan. Memory
            is ``O(chunk_size * N)`` per block; default 1024 fits comfortably
            on a 12 GB consumer GPU at ``N = 50_000``.

    Returns:
        ``(N,)`` per-point log-distance.

    Raises:
        ValueError: if ``N <= k`` (need at least ``k + 1`` points so each
            point has *k* neighbours after excluding self).
    """
    n = xyz.shape[0]
    if n <= k:
        raise ValueError(f"knn_scale_init: need at least k+1={k + 1} points, got {n}.")

    # Chunked pairwise KNN: a single (N, N) cdist is ~N^2 * 4 bytes, which is
    # ~10 GB at N=50_000 (fits on an A100, OOMs on a 12-16 GB consumer card).
    # Loop over query rows in blocks; per block we only allocate (chunk, N)
    # distances, then top-k.  Memory drops from O(N^2) to O(chunk * N).
    chunk = max(1, min(chunk_size, n))
    out = torch.empty(n, device=xyz.device, dtype=xyz.dtype)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        block_dists = torch.cdist(xyz[start:end], xyz)  # (chunk, N)
        knn_dists, _ = block_dists.topk(k + 1, largest=False)  # (chunk, k+1)
        neighbor_dists = knn_dists[:, 1:]  # drop self → (chunk, k)
        rms = neighbor_dists.pow(2).mean(dim=-1).sqrt()
        out[start:end] = rms
    return out.clamp_min(eps).log()


def _reflect_box(values: Float[Tensor, "H W"], size: int) -> Float[Tensor, "H W"]:
    """Separable box mean with reflect padding. ``size`` is odd."""

    if size <= 1:
        return values
    pad = size // 2
    kernel = torch.ones(size, device=values.device, dtype=values.dtype) / size
    blurred = values[None, None]
    blurred = F.pad(blurred, (pad, pad, pad, pad), mode="reflect")
    blurred = F.conv2d(blurred, kernel.view(1, 1, 1, size))
    blurred = F.conv2d(blurred, kernel.view(1, 1, size, 1))
    return blurred[0, 0]


def _gray_images(images: Tensor) -> Tensor:
    if images.ndim == 3:
        return images[:, None]
    if images.ndim == 4:
        return images.mean(dim=-1)[:, None]
    raise ValueError(
        f"images must be [V, H, W] or [V, H, W, C], got {tuple(images.shape)}"
    )


def plane_sweep_seeds(
    images: Float[Tensor, "V H W"] | Float[Tensor, "V H W C"],
    rpcs: Sequence,
    origin: Float[Tensor, "3"],
    east_m: float,
    north_m: float,
    height_range: tuple[float, float],
    *,
    count: int = 16000,
    resolution_m: float = 2.0,
    height_step_m: float = 0.5,
    window: int = 9,
    min_score: float = 0.5,
    smooth_cells: int = 15,
    vertical_jitter_m: float = 1.0,
    pin_margin_m: float = 1.0,
    seed: int = 42,
    frame: str = "enu",
    sampler: str = "torch",
) -> Float[Tensor, "N 3"]:
    """Draw ENU seeds from a multi-view NCC plane sweep.

    The scene box is ``±east_m`` by ``±north_m`` around ``origin``, and
    ``height_range`` is ellipsoidal metres. Cells stuck on either end of that
    bank are removed before the 15-cell smooth. The returned points are metric
    ENU. Scale, opacity, and colour are not chosen here.

    ``frame="enu"`` and ``sampler="torch"`` are the original path. ``frame="flat"``
    places the grid with 111320 cos(latitude) and 110540 metres per degree.
    ``sampler="numpy"`` draws cells with ``numpy`` Generator ``seed`` and jitters
    each one by half a cell. A zero ``vertical_jitter_m`` adds no height noise.
    """

    from .rpc import enu_to_geodetic, geodetic_to_enu, rpc_project

    n_images = len(images) if isinstance(images, (list, tuple)) else images.shape[0]
    if len(rpcs) != n_images:
        raise ValueError(f"{len(rpcs)} RPCs for {n_images} images")
    if count <= 0 or resolution_m <= 0 or height_step_m <= 0:
        raise ValueError("count, resolution, and height step must be positive")
    if window % 2 == 0 or smooth_cells % 2 == 0 or window < 1 or smooth_cells < 1:
        raise ValueError("NCC window and smooth size must be odd and positive")
    low, high = float(height_range[0]), float(height_range[1])
    if low >= high:
        raise ValueError("plane-sweep height range is empty")
    east_axis = torch.arange(
        -east_m + resolution_m / 2.0, east_m, resolution_m, dtype=torch.float64
    )
    north_axis = torch.arange(
        -north_m + resolution_m / 2.0, north_m, resolution_m, dtype=torch.float64
    )
    if east_axis.numel() < 2 or north_axis.numel() < 2:
        raise ValueError("plane-sweep ground grid is smaller than 2 cells")
    if frame not in {"enu", "flat"}:
        raise ValueError(f"plane-sweep frame must be 'enu' or 'flat', got {frame}")
    if sampler not in {"torch", "numpy"}:
        raise ValueError(
            f"plane-sweep sampler must be 'torch' or 'numpy', got {sampler}"
        )
    north_grid, east_grid = torch.meshgrid(north_axis.flip(0), east_axis, indexing="ij")
    rows, cols = east_grid.shape
    if frame == "flat":
        longitude0 = float(origin.detach().cpu()[0])
        latitude0 = float(origin.detach().cpu()[1])
        east_per_degree = 111320.0 * math.cos(math.radians(latitude0))
        north_per_degree = 110540.0
        longitude = (longitude0 + east_grid / east_per_degree).reshape(-1)
        latitude = (latitude0 + north_grid / north_per_degree).reshape(-1)
    else:
        ground = torch.stack(
            (east_grid, north_grid, torch.zeros_like(east_grid)), dim=-1
        )
        geographic = enu_to_geodetic(ground.reshape(-1, 3), origin.double())
        longitude, latitude = geographic[:, 0], geographic[:, 1]
        east_per_degree = north_per_degree = longitude0 = latitude0 = None
    if isinstance(images, (list, tuple)):
        views = [_gray_images(image[None])[0] for image in images]
    else:
        views = list(_gray_images(images))
    textures = [view.to(dtype=torch.float32) for view in views]
    if any(texture.shape[-2] < 2 or texture.shape[-1] < 2 for texture in textures):
        raise ValueError("plane sweep needs images of at least 2x2")
    device = textures[0].device
    longitude = longitude.to(device)
    latitude = latitude.to(device)
    # rpc_project stacks camera metadata on its source device before moving
    # it to the point grid. Upload once, not for every view at every height.
    rpcs = [
        replace(
            rpc,
            **{
                field.name: getattr(rpc, field.name).to(
                    device=device, dtype=torch.float64
                )
                for field in fields(rpc)
            },
        )
        for rpc in rpcs
    ]
    best = torch.full((rows, cols), -2.0, device=device)
    height = torch.full((rows, cols), float("nan"), dtype=torch.float64, device=device)
    altitudes = torch.arange(
        low, high + height_step_m / 2.0, height_step_m, dtype=torch.float64
    )

    def box(values: Tensor) -> Tensor:
        return F.avg_pool2d(
            values, window, stride=1, padding=window // 2, count_include_pad=False
        )

    for altitude in altitudes.tolist():
        geodetic = torch.stack(
            (longitude, latitude, torch.full_like(longitude, float(altitude))), dim=-1
        )
        warped = []
        for texture, rpc in zip(textures, rpcs):
            _channel, image_h, image_w = texture.shape
            pixels = rpc_project(rpc, geodetic).reshape(rows, cols, 2)
            grid = torch.stack(
                (
                    pixels[..., 0] / ((image_w - 1) / 2.0) - 1.0,
                    pixels[..., 1] / ((image_h - 1) / 2.0) - 1.0,
                ),
                dim=-1,
            ).float()
            warped.append(
                F.grid_sample(
                    texture[None], grid[None], align_corners=True, padding_mode="zeros"
                )[0, 0]
            )
        views = torch.stack(warped)[:, None]
        reference = views.median(dim=0).values[None]
        mu_v, mu_r = box(views), box(reference)
        covariance = box(views * reference) - mu_v * mu_r
        var_v = (box(views * views) - mu_v.square()).clamp(min=1e-6)
        var_r = (box(reference * reference) - mu_r.square()).clamp(min=1e-6)
        score = (covariance / (var_v * var_r).sqrt()).mean(dim=0)[0]
        better = score > best
        best = torch.where(better, score, best)
        height = torch.where(better, torch.full_like(height, float(altitude)), height)
    height = torch.where(
        best < min_score, torch.full_like(height, float("nan")), height
    )
    pinned = (height < low + pin_margin_m) | (height > high - pin_margin_m)
    finite = torch.isfinite(height) & ~pinned
    blurred_value = _reflect_box(
        torch.where(finite, height, 0.0).float(), smooth_cells
    ).double()
    blurred_weight = _reflect_box(finite.float(), smooth_cells).double()
    height = torch.where(
        blurred_weight > 0.3,
        blurred_value / blurred_weight.clamp(min=1e-9),
        torch.full_like(blurred_value, float("nan")),
    )
    valid = torch.where(torch.isfinite(height).reshape(-1))[0]
    if valid.numel() == 0:
        raise ValueError("plane sweep found no cells the views agree on")
    if sampler == "numpy":
        import numpy as np

        generator_np = np.random.default_rng(int(seed))
        valid_np = valid.detach().cpu().numpy()
        picked = generator_np.choice(
            valid_np, size=min(count, int(valid_np.size)), replace=False
        )
        choice = torch.as_tensor(picked, dtype=torch.long)
        east = east_grid.reshape(-1)[choice].cpu()
        north = north_grid.reshape(-1)[choice].cpu()
        altitude = height.reshape(-1)[choice.to(device)].detach().cpu()
        drawn = choice.numel()
        east = (
            east
            + torch.as_tensor(
                generator_np.uniform(-0.5, 0.5, drawn), dtype=torch.float64
            )
            * resolution_m
        )
        north = (
            north
            + torch.as_tensor(
                generator_np.uniform(-0.5, 0.5, drawn), dtype=torch.float64
            )
            * resolution_m
        )
        if vertical_jitter_m:
            altitude = altitude + torch.as_tensor(
                generator_np.normal(0.0, vertical_jitter_m, drawn),
                dtype=torch.float64,
            )
            altitude = altitude.clamp(low, high)
    else:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        choice = valid.cpu()[
            torch.randperm(valid.numel(), generator=generator)[
                : min(count, int(valid.numel()))
            ]
        ]
        east = east_grid.reshape(-1)[choice]
        north = north_grid.reshape(-1)[choice]
        altitude = height.reshape(-1)[choice.to(device)].cpu()
        drawn = choice.numel()
        east = east + (torch.rand(drawn, generator=generator) - 0.5) * resolution_m
        north = north + (torch.rand(drawn, generator=generator) - 0.5) * resolution_m
        altitude = (
            altitude + torch.randn(drawn, generator=generator) * vertical_jitter_m
        ).clamp(low, high)
    if frame == "flat":
        geodetic = torch.stack(
            (
                longitude0 + east / east_per_degree,
                latitude0 + north / north_per_degree,
                altitude.double(),
            ),
            dim=-1,
        )
    else:
        geodetic = enu_to_geodetic(
            torch.stack((east, north, torch.zeros(drawn, dtype=torch.float64)), dim=-1),
            origin.double(),
        )
        geodetic = torch.stack(
            (geodetic[:, 0], geodetic[:, 1], altitude.double()), dim=-1
        )
    return geodetic_to_enu(geodetic, origin.double()).to(dtype=torch.float32)


def median_projected_color(
    points: Float[Tensor, "N 3"],
    images: Float[Tensor, "V H W"] | Float[Tensor, "V H W C"],
    rpcs: Sequence,
    origin: Float[Tensor, "3"],
) -> Float[Tensor, "N C"]:
    """Median colour of ``points`` projected into every view, ignoring misses."""

    from .rpc import enu_to_geodetic, rpc_project

    if not isinstance(images, (list, tuple)):
        if images.ndim == 3 and images.shape[-1] not in (1, 2, 3, 4):
            images = [images[index] for index in range(images.shape[0])]
        else:
            images = [images]
    geodetic = enu_to_geodetic(points.double(), origin.double())
    samples = []
    for image, rpc in zip(images, rpcs):
        if image.ndim == 2:
            image = image[..., None]
        image_h, image_w = image.shape[0], image.shape[1]
        pixels = rpc_project(rpc, geodetic)
        grid = torch.stack(
            (
                pixels[:, 0] / ((image_w - 1) / 2.0) - 1.0,
                pixels[:, 1] / ((image_h - 1) / 2.0) - 1.0,
            ),
            dim=-1,
        ).float()
        texture = image.permute(2, 0, 1)[None].float()
        sampled = F.grid_sample(
            texture, grid[None, None], align_corners=True, padding_mode="border"
        )[0, :, 0, :]
        inside = grid.abs().amax(dim=-1) <= 1
        samples.append(
            torch.where(inside[None], sampled, torch.full_like(sampled, float("nan")))
        )
    stacked = torch.stack(samples)
    color = stacked.nanmedian(dim=0).values
    return color.nan_to_num(0.5).clamp(0.0, 1.0).T.contiguous()


def seed_gaussian_attributes(
    points: Float[Tensor, "N 3"],
    *,
    opacity: float = 0.1,
    quaternion: Float[Tensor, "4"] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Log-scales from :func:`knn_scale_init`, plus the requested opacity and quaternion.

    The quaternion defaults to the identity ``wxyz``. Opacity is the activated
    value, not a logit. Both stay arguments so the plane sweep does not decide them.
    """

    if not 0.0 < opacity < 1.0:
        raise ValueError(f"opacity must be in (0, 1), got {opacity}")
    log_scale = knn_scale_init(points)
    scales = log_scale[:, None].expand(-1, 3).contiguous()
    if quaternion is None:
        quaternion = points.new_tensor([1.0, 0.0, 0.0, 0.0])
    if quaternion.shape != (4,):
        raise ValueError(
            f"quaternion must have shape [4], got {tuple(quaternion.shape)}"
        )
    quats = (
        quaternion.to(device=points.device, dtype=points.dtype)[None]
        .expand(points.shape[0], 4)
        .contiguous()
    )
    opacities = torch.full(
        (points.shape[0],), float(opacity), device=points.device, dtype=points.dtype
    )
    return scales, quats, opacities
