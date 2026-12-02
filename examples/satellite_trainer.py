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

"""Train a Gaussian scene on every image in a satellite directory.

RPC projection, square mid-bank crops, luminance-matched bundle adjustment, the
wrapping compositor, the gsplat appearance MLP, and the rpcgs per-view gain
and bias are on. ``--no-rpc``, ``--no-wrapping``, ``--no-app-opt``, and
``--no-rpcgs-appearance`` turn those off. ``--shadows`` stays off unless passed. Density follows the rpcgs_min viewport clone/split, opacity
reset, and flip-clone schedule. ``--mcmc`` relocates dead Gaussians and grows
the cloud by 5 percent on the densify steps instead. Image loss is
``0.8 L1 + 0.2 (1 - SSIM)`` with the 11x11 same-padded window, and the density
steps scale with ``steps / 30000``.

Image reading and this CLI are optional. Install them with
``pip install --no-build-isolation -e '.[satellite]'`` from the repository root.
The core package does not gain those dependencies.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import torch
import tqdm
import tyro
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn

from datasets.satellite import SatelliteParser, margin_ground_half_extents
from gsplat.losses import (
    apply_in_shadow_color,
    create_ssim_window,
    depth_distortion_loss,
    oriented_normal_loss,
    shortest_axis_normal_loss,
    sun_shadow_factor,
    torch_ssim_loss,
)
from gsplat.rendering import (
    rasterization,
    wrapping_rasterization,
    wrapping_surface_normals,
)
from gsplat.rpc import rpc_project_enu
from gsplat import stage_image_for_rendering, export_splats, fused_wrapping_loss
from gsplat.satellite_rendering import (
    accumulate_pixel_error_to_gaussians_eval3d,
    mask_normals_to_alpha_stencil,
    rpc_expected_depth_rasterization,
)
from gsplat.cuda._wrapper import accumulate_pixel_error_to_gaussians
from gsplat.satellite_density import (
    GRADIENT_THRESHOLD,
    ViewportDensity,
    flip_top_fraction,
    gradient_adapt,
)
from gsplat.strategy.mcmc import MCMCStrategy
from gsplat.strategy.ops import remove, reset_opa
from utils import (
    SH_C0,
    AppearanceOptModule,
    rgb_to_sh,
)


# Milestones of the 30k-step recipe, stored as fractions of the run length.
REFERENCE_STEPS = 30_000
NORMAL_START_FRACTION = 7 / 30
DENSIFY_START_FRACTION = 500 / REFERENCE_STEPS
DENSIFY_END_FRACTION = 15_000 / REFERENCE_STEPS
DENSIFY_INTERVAL_FRACTION = 100 / REFERENCE_STEPS
OPACITY_RESET_FRACTION = 3_000 / REFERENCE_STEPS
SHADOW_START_FRACTION = 1_000 / REFERENCE_STEPS
SURFACE_PROTECT_FRACTION = 400 / REFERENCE_STEPS
REFERENCE_HALF_M = 640.0
# The ±640 m counts were 200,000 Gaussians and 16,000 seeds. Each density is
# that rate per 10 m², rounded up to one decimal place. Lidar init uses the
# same seed density; examples/dc_lidar.py passes 6.2.
SPLATS_PER_10M2 = 1.3
SEEDS_PER_10M2 = 0.1


def fraction_step(steps: int, fraction: float) -> int:
    """The training step at ``fraction`` of ``steps``, rounded to an integer."""

    return int(round(float(fraction) * steps))


def satellite_schedule(
    steps: int,
    *,
    normal_start_fraction: float = NORMAL_START_FRACTION,
    densify_interval_fraction: float = DENSIFY_INTERVAL_FRACTION,
    shadow_start_fraction: float = SHADOW_START_FRACTION,
    distortion: float = 0.1,
    normal: float = 0.01,
    dn: float = 0.01,
    photometric_l1: float = 0.8,
    photometric_ssim: float = 0.2,
) -> dict[str, float]:
    """Step counts for ``steps`` iterations, each a fraction of the run length.

    The fractions are the 30k-step recipe. A 10,000-step run densifies on the
    same share of training as a 30,000-step run, including the interval between
    those steps. ``normal`` weights ``L_N`` and ``dn`` weights ``L_DN``.
    """

    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    for name, fraction, lower in (
        ("normal_start_fraction", normal_start_fraction, 0.0),
        ("shadow_start_fraction", shadow_start_fraction, 0.0),
        ("densify_interval_fraction", densify_interval_fraction, 0.0),
    ):
        if not lower <= fraction <= 1.0:
            raise ValueError(f"{name} must be in [{lower:g}, 1], got {fraction}")
    if densify_interval_fraction <= 0.0:
        raise ValueError(
            "densify_interval_fraction must be in (0, 1], "
            f"got {densify_interval_fraction}"
        )

    return {
        "normal_start": fraction_step(steps, normal_start_fraction),
        "densify_start": fraction_step(steps, DENSIFY_START_FRACTION),
        "densify_end": fraction_step(steps, DENSIFY_END_FRACTION),
        "densify_interval": max(1, fraction_step(steps, densify_interval_fraction)),
        "opacity_reset": max(1, fraction_step(steps, OPACITY_RESET_FRACTION)),
        "prune_opacity": 0.005,
        "gradient_threshold": GRADIENT_THRESHOLD,
        "flip_fraction": 0.05,
        "cap": 200000,
        "shadow_start": fraction_step(steps, shadow_start_fraction),
        "surface_protect": max(1, fraction_step(steps, SURFACE_PROTECT_FRACTION)),
        "distortion": distortion,
        "normal": normal,
        "dn": dn,
        "photometric_l1": photometric_l1,
        "photometric_ssim": photometric_ssim,
    }


ADAM_EPS = 1e-15
POSITION_LR_PER_METRE = 0.00016
OPACITY_RESET_VALUE = 0.01


def clamp_axis_length(scales: Tensor, max_metres: float) -> None:
    """Clamp every log-scale so no axis exceeds ``max_metres``. Zero leaves them free."""

    if max_metres > 0:
        scales.clamp_(max=math.log(max_metres))


SURFACE_PRUNE_PROTECT = 400
SURFACE_PRUNE_MIN_KEEP = 20_000
SURFACE_PRUNE_OPACITY_LOGIT = -6.0
SURFACE_SNAP_LIMIT_M = 50.0


def surface_snap_due(step: int, start: int, stop: int, every: int) -> bool:
    """True on the densify grid inside ``[start, stop)``. ``step`` is 1-based.

    For 5,000 steps that is 1,200, 1,300, and so on through 2,400. Step 1,167
    is the window start and is not itself a snap, because it is not a multiple
    of 100.
    """

    return every > 0 and start <= step < stop and step % every == 0


def surface_prune_due(step: int, start: int, stop: int, every: int) -> bool:
    """True on prune steps strictly inside ``[start, stop)``. ``step`` is 1-based.

    For 5,000 steps the window is 1,167 through 2,500, and the deletions are
    1,267, 1,367, and so on through 2,467.
    """

    return every > 0 and start < step < stop and (step - start) % every == 0


def surface_prune_mask(
    opacities: Float[Tensor, "N"],
    last_seen: Int[Tensor, "N"],
    *,
    step: int,
    opacity_logit: float = SURFACE_PRUNE_OPACITY_LOGIT,
    unseen_after: int,
    protect_steps: int = SURFACE_PRUNE_PROTECT,
    min_keep: int = SURFACE_PRUNE_MIN_KEEP,
) -> Bool[Tensor, "N"]:
    """Drop transparent or never-visible Gaussians, and keep a recent visible hit.

    ``last_seen`` is the 1-based step when each Gaussian last closed a visible
    ray, or -1 if it never has. A hit within ``protect_steps`` is kept. The
    returned mask is empty when the cloud is already at or below ``min_keep``.
    """

    opacity = opacities.reshape(-1)
    seen = last_seen.reshape(-1).to(dtype=torch.int64)
    if opacity.numel() != seen.numel():
        raise ValueError(
            f"opacity count {opacity.numel()} does not match last-seen count {seen.numel()}"
        )
    if opacity.numel() == 0 or opacity.numel() <= min_keep:
        return torch.zeros(opacity.numel(), dtype=torch.bool, device=opacity.device)
    protected = (seen >= 0) & ((step - seen) <= protect_steps)
    dead = opacity < opacity_logit
    never = (seen < 0) & (step >= unseen_after)
    mask = (~protected) & (dead | never)
    survivors = int((~mask).sum().item())
    if survivors < min_keep:
        need = min(min_keep - survivors, int(mask.sum().item()))
        candidates = torch.where(mask)[0]
        rank = torch.where(
            seen[candidates] >= 0,
            seen[candidates].float(),
            torch.full((candidates.numel(),), -1.0e9, device=opacity.device),
        )
        rank = rank * 1.0e6 + opacity[candidates]
        keep_idx = candidates[torch.topk(rank, k=need).indices]
        mask = mask.clone()
        mask[keep_idx] = False
    if bool(mask.all()):
        mask = mask.clone()
        mask[int(torch.argmax(opacity).item())] = False
    return mask


def last_visible_gaussians(
    last: Int[Tensor, "H W"],
    alpha: Float[Tensor, "H W"],
    ids: Int[Tensor, "M"],
    offsets: Int[Tensor, "T"],
    min_alpha: float = 0.5,
) -> Int[Tensor, "K"]:
    """Gaussian ids that closed a pixel whose alpha is at least ``min_alpha``.

    ``last`` is the wrapping compositor's end index into ``ids``. A pixel that
    blended nothing keeps ``last`` equal to its tile begin, and is ignored.
    """

    height, width = alpha.shape[-2:]
    tiles_x = (width + 15) // 16
    row = torch.arange(height, device=last.device)[:, None]
    col = torch.arange(width, device=last.device)[None, :]
    tile = (row // 16) * tiles_x + (col // 16)
    begin = offsets.to(device=last.device)[tile.reshape(-1).long()].reshape(
        height, width
    )
    take = (last > begin) & (alpha >= min_alpha)
    index = (last - 1).clamp(min=0).reshape(-1).long()
    chosen = ids.to(device=last.device)[index].reshape(height, width)
    return chosen[take].unique()


def _sample_ray_grid(
    rays: Float[Tensor, "H W 6"], pixels: Float[Tensor, "N 2"]
) -> tuple[Float[Tensor, "N 3"], Float[Tensor, "N 3"]]:
    """Bilinear origin and unit direction at floating-point ``(column, row)`` pixels."""

    height, width = rays.shape[:2]
    normalized = (
        pixels.double()
        * pixels.new_tensor(
            [2.0 / (width - 1), 2.0 / (height - 1)], dtype=torch.float64
        )
        - 1.0
    )
    texture = rays.permute(2, 0, 1)[None].double()
    sampled = F.grid_sample(
        texture,
        normalized.reshape(1, 1, -1, 2),
        align_corners=True,
        padding_mode="border",
    )
    values = sampled[0, :, 0].T
    return values[:, :3], F.normalize(values[:, 3:], dim=-1)


@torch.no_grad()
def snap_to_median_depth(
    means: Float[Tensor, "N 3"],
    means2d: Float[Tensor, "N 2"],
    depth: Float[Tensor, "H W"],
    alpha: Float[Tensor, "H W"],
    rays: Float[Tensor, "H W 6"],
    limit_m: float = SURFACE_SNAP_LIMIT_M,
) -> int:
    """Move visible centres along the pixel ray onto the median-depth surface.

    The move is capped at ``limit_m`` metres. A centre whose pixel is outside
    the frame, or whose pixel has alpha below 0.5 or a non-finite depth, stays
    put. ``means`` is updated in place.
    """

    height, width = depth.shape[-2:]
    column = means2d[:, 0]
    row = means2d[:, 1]
    inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
    column_i = column.long().clamp(0, width - 1)
    row_i = row.long().clamp(0, height - 1)
    pixel = row_i * width + column_i
    flat_depth = depth.reshape(-1)
    flat_alpha = alpha.reshape(-1)
    visible = inside & torch.isfinite(flat_depth[pixel]) & (flat_alpha[pixel] >= 0.5)
    chosen = torch.where(visible)[0]
    if chosen.numel() == 0:
        return 0
    origins, directions = _sample_ray_grid(rays, means2d[chosen])
    current = ((means[chosen].double() - origins) * directions).sum(-1)
    delta = (flat_depth[pixel[chosen]].double() - current).clamp(-limit_m, limit_m)
    means[chosen] = (means[chosen].double() + directions * delta[:, None]).to(
        means.dtype
    )
    return int(chosen.numel())


def satellite_mcmc(schedule: dict[str, float]) -> MCMCStrategy:
    """MCMC density for one satellite run. Position noise stays off.

    Dead Gaussians, opacity at or below 0.005, are teleported onto live ones.
    Each densify step then grows the cloud by 5 percent, and growth stops at
    ``densify_end`` or at the cap. The gap between those steps is
    ``densify_interval``, a fraction of the run. The 30,000-step recipe uses
    an interval of 100.
    """

    return MCMCStrategy(
        cap_max=int(schedule["cap"]),
        noise_lr=0.0,
        refine_start_iter=int(schedule["densify_start"]),
        refine_stop_iter=int(schedule["densify_end"]),
        refine_every=int(schedule["densify_interval"]),
        min_opacity=float(schedule["prune_opacity"]),
        verbose=True,
    )


def seed_extent(means: Tensor) -> float:
    """Farthest seed from the seed centroid, in metres."""

    centre = means.detach().mean(dim=0)
    return float(
        torch.linalg.norm(means.detach() - centre, dim=-1).max().clamp_min(1.0)
    )


def seed_footprint(means: Tensor) -> float:
    """Product of the 1st–99th percentile east and north spans, in square metres."""

    xy = means.detach()[:, :2].float()
    lower, upper = torch.quantile(xy, xy.new_tensor([0.01, 0.99]), dim=0)
    span = (upper - lower).clamp_min(1e-12)
    return float(span.prod())


def view_order(count: int, steps: int, seed: int) -> list[int]:
    """A fresh permutation of the views whenever the previous one is used up."""

    if count < 1 or steps < 1:
        raise ValueError("count and steps must be positive")
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    pending: list[int] = []
    order = []
    for _ in range(steps):
        if not pending:
            pending = torch.randperm(count, generator=generator).tolist()
        order.append(pending.pop())
    return order


def opacity_reset_due(
    step: int, densify_end: int, interval: int, final_step: int
) -> bool:
    """True on reset steps inside the densify window, never on the saved step.

    ``step`` is 1-based. For 5,000 steps the resets are 500, 1,000, 1,500, and
    2,000. The endpoint of the window is not included.
    """

    return (
        step < densify_end
        and interval > 0
        and step % interval == 0
        and step != final_step
    )


def rpcgs_density_due(step: int, start: int, stop: int, interval: int) -> bool:
    """True on rpcgs clone/split steps. ``step`` is 1-based.

    For 5,000 steps the window is after step 83 and before step 2,500, so the
    events are 100, 200, and so on through 2,400.
    """

    return interval > 0 and start < step < stop and step % interval == 0


def count_for_scene(east_m: float, north_m: float, per_10m2: float) -> int:
    """How many splats cover the scene box at ``per_10m2`` splats per 10 m².

    The ±640 m box is 1,638,400 m². At 1.3 per 10 m² that box holds 212,992
    Gaussians. At 0.1 it holds 16,384 seeds. At 6.2 a ±320 m box holds 253,952
    seeds.
    """

    if float(per_10m2) <= 0.0:
        raise ValueError(f"splats per 10 m² must be positive, got {per_10m2}")
    if float(east_m) <= 0.0 or float(north_m) <= 0.0:
        raise ValueError(
            f"east_m and north_m must be positive, got {east_m} and {north_m}"
        )
    area = 4.0 * float(east_m) * float(north_m)
    return max(1, int(round(float(per_10m2) * area / 10.0)))


def projected_scene_box_mask(
    rpc: object,
    origin: Tensor,
    east_m: float,
    north_m: float,
    height_range: tuple[float, float],
    height: int,
    width: int,
) -> Bool[Tensor, "height width"]:
    """Mask image pixels whose rays can see the scene box at its height bank."""

    from matplotlib.path import Path as Polygon
    from scipy.spatial import ConvexHull

    corners = torch.tensor(
        [
            (east, north, altitude)
            for altitude in height_range
            for east in (-east_m, east_m)
            for north in (-north_m, north_m)
        ],
        dtype=torch.float64,
    )
    pixels = rpc_project_enu(rpc, corners, origin.double()).detach().cpu().numpy()
    hull = pixels[ConvexHull(pixels).vertices]
    columns = torch.arange(width, dtype=torch.float64)
    rows = torch.arange(height, dtype=torch.float64)
    row, column = torch.meshgrid(rows, columns, indexing="ij")
    grid = torch.stack((column, row), dim=-1).reshape(-1, 2).numpy()
    inside = Polygon(hull).contains_points(grid, radius=0.5)
    return torch.from_numpy(inside.reshape(height, width))


def masked_psnr(
    prediction: Float[Tensor, "height width channels"],
    target: Float[Tensor, "height width channels"],
    mask: Bool[Tensor, "height width"],
) -> float:
    """PSNR in dB over image pixels selected by ``mask``."""

    count = int(mask.sum())
    if count == 0:
        return float("nan")
    squared = (prediction - target).square()
    mse = (squared * mask[..., None]).sum() / (count * squared.shape[-1])
    return float(-10.0 * torch.log10(mse))


def las_crop_count(
    scene_east_m: float,
    scene_north_m: float,
    seed_east_m: float,
    seed_north_m: float,
    count: int,
) -> int:
    """How many lidar returns to draw so the seed rectangle matches the scene-box density.

    ``count`` 0 keeps every return. A positive count is the number inside the
    scene box, spread over the larger seed rectangle at the same density.
    """

    if count <= 0:
        return 0
    scene_area = 4.0 * float(scene_east_m) * float(scene_north_m)
    seed_area = 4.0 * float(seed_east_m) * float(seed_north_m)
    return max(int(count), int(round(int(count) * seed_area / scene_area)))


def scene_box_mask(means: Tensor, east_m: float, north_m: float) -> Tensor:
    """True where east and north are inside the scene box."""

    return (means[:, 0].abs() <= float(east_m)) & (means[:, 1].abs() <= float(north_m))


def las_anchor_penalty(means: Tensor, anchor: Tensor, radius_m: float) -> Tensor:
    """Mean metres by which centres sit outside a free ball around ``anchor``.

    A centre inside ``radius_m`` contributes 0, and the gradient there is 0.
    """

    extra = torch.linalg.norm(means - anchor, dim=-1) - float(radius_m)
    return extra.clamp_min(0).mean()


def position_learning_rate(step: int, steps: int, start: float) -> float:
    """Cosine decay from ``start`` metres at step 0 down to 1 percent."""

    fraction = min(max(step, 0) / max(steps, 1), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
    return start * (0.01 + 0.99 * cosine)


def composite_random_background(
    image: Tensor, alpha: Tensor, background: Tensor
) -> Tensor:
    """Composite ``image`` over one RGB colour. ``alpha`` 0 shows the colour."""

    if alpha.ndim == image.ndim - 1:
        alpha = alpha.unsqueeze(-1)
    view = background.reshape(*([1] * (image.ndim - 1)), background.shape[-1])
    return image + view * (1.0 - alpha)


def prepare_fused_targets(images: list[Tensor], device: torch.device) -> list[Tensor]:
    """Cache immutable NCHW loss inputs without changing canonical image storage.

    Retain the returned pinned buffers until all asynchronous DGX uploads finish.
    """
    targets = []
    for image in images:
        height, width, channels = image.shape
        planar = torch.empty(
            (1, channels, height, width),
            dtype=image.dtype,
            device="cpu",
            pin_memory=device.type == "dgx",
        )
        planar.copy_(image[None].permute(0, 3, 1, 2))
        targets.append(planar)
    return targets


def photometric_loss(
    pred: Float[Tensor, "B H W C"],
    target: Float[Tensor, "B H W C"],
    window: Float[Tensor, "C 1 11 11"] | None = None,
    mask: Bool[Tensor, "B H W 1"] | None = None,
    l1: float = 0.8,
    ssim_weight: float = 0.2,
) -> Tensor:
    """``l1 * L1 + ssim_weight * (1 - SSIM)`` with the 11x11 sigma-1.5 window.

    Images are ``[B,H,W,C]`` and ``mask`` is ``[B,H,W,1]``. The mask keeps
    pixels greater than 0. With no mask the means cover the whole frame.
    The SSIM window can still see neighbours across a mask edge.
    """

    pred_nchw = pred.permute(0, 3, 1, 2)
    target_nchw = target.permute(0, 3, 1, 2)
    if window is None:
        window = create_ssim_window(11, int(pred.shape[-1]), pred.device)
    ssim = torch_ssim_loss(pred_nchw, target_nchw, window, 11, int(pred.shape[-1]))
    absolute = (pred_nchw - target_nchw).abs()
    if mask is None:
        return l1 * absolute.mean() + ssim_weight * (1.0 - ssim.mean())
    kept = mask.to(device=pred.device, dtype=torch.bool)
    if not bool(kept.any()):
        return pred.sum() * 0.0
    kept = kept.permute(0, 3, 1, 2).expand_as(absolute)
    return l1 * absolute[kept].mean() + ssim_weight * (1.0 - ssim[kept].mean())


def sun_ortho_camera(
    means: Tensor, direction: Tensor, width: int, height: int
) -> tuple[Tensor, Tensor]:
    """World-to-camera ortho view whose +z points toward the sun, plus ``K``."""

    sun = F.normalize(direction.reshape(3).to(means), dim=0)
    reference = torch.tensor([0.0, 0.0, 1.0], device=means.device, dtype=means.dtype)
    if float(sun[2].abs()) > 0.95:
        reference = torch.tensor(
            [0.0, 1.0, 0.0], device=means.device, dtype=means.dtype
        )
    right = F.normalize(torch.linalg.cross(reference, sun), dim=0)
    down = torch.linalg.cross(sun, right)
    rotation = torch.stack((right, down, sun), dim=0)
    center = means.detach().mean(dim=0)
    view = torch.eye(4, device=means.device, dtype=means.dtype)
    view[:3, :3] = rotation
    view[:3, 3] = -rotation @ center
    local = (means.detach() - center) @ rotation.T
    half_x = local[:, 0].abs().amax().clamp_min(1.0) * 1.15
    half_y = local[:, 1].abs().amax().clamp_min(1.0) * 1.15
    intrinsics = torch.eye(3, device=means.device, dtype=means.dtype)
    intrinsics[0, 0] = (width - 1) * 0.5 / half_x
    intrinsics[1, 1] = (height - 1) * 0.5 / half_y
    intrinsics[0, 2] = (width - 1) * 0.5
    intrinsics[1, 2] = (height - 1) * 0.5
    return view, intrinsics


@dataclass
class Config:
    """Train a Gaussian scene from satellite images and RPC sidecars.

    Defaults use RPC projection, luminance-matched bundle adjustment, square
    mid-bank crops, plane-sweep initialization, and wrapping losses. The gsplat
    appearance MLP and rpcgs gain/bias head are enabled. Shadows and a height
    loss are opt-in. Supply the image directory, ENU origin, and scene extents.
    Training requires CUDA; use --backend dgx for single-process multi-GPU training.
    """

    data_dir: Annotated[
        str,
        tyro.conf.arg(
            help="Directory of satellite images. .tif and .tiff are the satellite case. The loader also accepts .png, .jpg, .jpeg, .ppm, and .npy. RPC sidecars sit beside each image unless --rpc-dir is set. Every image in the directory is trained unless --image-list names a subset."
        ),
    ]
    origin_lon: Annotated[
        float,
        tyro.conf.arg(
            help="Longitude of the metric ENU origin, in degrees. This is not read from a filename."
        ),
    ]
    origin_lat: Annotated[
        float,
        tyro.conf.arg(help="Latitude of the metric ENU origin, in degrees."),
    ]
    origin_alt: Annotated[
        float,
        tyro.conf.arg(
            help="Ellipsoidal height of the metric ENU origin, in metres. East and north are zero here."
        ),
    ]
    east_m: Annotated[
        float,
        tyro.conf.arg(
            help="Half-width of the scene box along east, in metres. The box runs from -east-m to +east-m."
        ),
    ]
    north_m: Annotated[
        float,
        tyro.conf.arg(
            help="Half-width of the scene box along north, in metres. The box runs from -north-m to +north-m."
        ),
    ]
    crop_mode: Annotated[
        Literal["overlap", "square"],
        tyro.conf.arg(
            help="Crop geometry. Default square is one even square per view around the mid-bank box, plus --crop-margin-px. overlap keeps the common-overlap window."
        ),
    ] = "square"
    crop_margin_px: Annotated[
        int,
        tyro.conf.arg(
            help="Extra pixels around the square mid-bank crop. Default 24. Ignored when --crop-mode is overlap."
        ),
    ] = 24
    render_scale: Annotated[
        int,
        tyro.conf.arg(
            help="Render each training view this many times finer than its crop. Default 1. A value of 2 renders a 954-pixel crop at 1908 and compares it with the bilinearly upsampled photo. Crop pixel p lands on (p + 0.5) * scale - 0.5. Seeds are drawn at the crop size."
        ),
    ] = 1
    match_luminance: Annotated[
        bool,
        tyro.conf.arg(
            help="Derive an omitted height bank and its bundle-adjustment offsets from luminance-matched flat windows. Default on. Pass --no-match-luminance for the ENU overlap solve."
        ),
    ] = True
    height_min: Annotated[
        float | None,
        tyro.conf.arg(
            help=(
                "Lower end of the ellipsoidal height bank, in metres. Default None derives it from the "
                "tie-point ground, 30 m below that median. Pass both heights to keep an explicit bank. "
                "With --no-bundle-adjust, supply both heights or a ties file to derive the bank. "
                "The image pixel shifts still come from the usual solve."
            )
        ),
    ] = None
    height_max: Annotated[
        float | None,
        tyro.conf.arg(
            help=(
                "Upper end of the ellipsoidal height bank, in metres. Default None derives it from the "
                "tie-point ground, 35 m above that median. Pass both heights, or neither. With "
                "--no-bundle-adjust, supply both heights or a ties file to derive the bank."
            )
        ),
    ] = None
    result_dir: Annotated[
        str,
        tyro.conf.arg(
            help=(
                "Directory for checkpoint.pt, point_cloud.ply, views.json, and scene.json. Default "
                "results/satellite. scene.json records the ENU origin, scene box, height bank, image "
                "conventions, seed counts, loss weights, and schedule fractions. With a height loss it "
                "also records the raster path and weight. --init-cop30 caches its mosaic here."
            )
        ),
    ] = "results/satellite"
    backend: Annotated[
        Literal["cuda", "dgx"],
        tyro.conf.arg(
            help="Training backend. Default cuda. Use dgx for torch-dgx single-process multi-GPU training."
        ),
    ] = "cuda"
    image_list: Annotated[
        str | None,
        tyro.conf.arg(
            help="Text file of image filenames, one per line. Default None trains every image in --data-dir. Each line is a filename such as a .tif, not a path to a separate folder."
        ),
    ] = None
    rpc_dir: Annotated[
        str | None,
        tyro.conf.arg(
            help="Directory of RPC files matched to each image stem. Accepted names are stem.json, stem_RPC.json, stem_rpc.json, stem_RPC.TXT, stem_rpc.txt, stem.RPC.TXT, stem.rpc, and stem.rpc_adj. Default None reads that sidecar beside the image."
        ),
    ] = None
    ties: Annotated[
        str | None,
        tyro.conf.arg(
            help="JSON tie file, a list of objects with view, lon, lat, alt, column, and row. Default None uses data-dir/ties.json when that file exists, and otherwise matches the images. The altitudes still set an omitted height bank."
        ),
    ] = None
    no_bundle_adjust: Annotated[
        bool,
        tyro.conf.arg(
            help=(
                "Use the loaded RPC offsets as they are. Default off. Pass this when --rpc-dir already "
                "contains another method's adjusted RPCs, so a second pixel correction is not applied. "
                "Supply both --height-min and --height-max, or a ties file from which to derive "
                "the height bank."
            )
        ),
    ] = False
    steps: Annotated[
        int,
        tyro.conf.arg(
            help="Training steps. Default 10000. Density, opacity reset, the normal-loss start, the shadow start, and the surface-prune window are fractions of this length, taken from the 30000-step recipe."
        ),
    ] = 10000
    save_every: Annotated[
        int,
        tyro.conf.arg(
            help="Write checkpoint_STEP.pt and point_cloud_STEP.ply every this many steps, as well as the final checkpoint.pt and point_cloud.ply. Default 0 writes only the final pair."
        ),
    ] = 0
    distortion_lambda: Annotated[
        float,
        tyro.conf.arg(
            help="Weight on the wrapping depth-distortion loss, in square metres. Default 0.1. It is applied on every wrapping step. Pass 0 to drop the term."
        ),
    ] = 0.1
    normal_lambda: Annotated[
        float,
        tyro.conf.arg(
            help="Weight on the oriented normal loss L_N. Default 0.01. The term starts at --normal-start-fraction of the run. Pass 0 to drop it. Needs --wrapping."
        ),
    ] = 0.01
    dn_lambda: Annotated[
        float,
        tyro.conf.arg(
            help="Weight on the depth-normal loss L_DN, which pulls the shortest Gaussian axis toward the surface normal. Default 0.01. It starts with L_N. Pass 0 to drop it. Needs --wrapping."
        ),
    ] = 0.01
    photometric_l1: Annotated[
        float,
        tyro.conf.arg(
            help="Weight on the L1 term of the photometric loss. Default 0.8. The SSIM term uses --photometric-ssim. Both apply on every step."
        ),
    ] = 0.8
    photometric_ssim: Annotated[
        float,
        tyro.conf.arg(
            help=(
                "Weight on one minus SSIM in the photometric loss, using an 11x11 same-padded window. "
                "Default 0.2. Together with --photometric-l1, the default loss is 0.8 L1 + 0.2 (1 - "
                "SSIM). Both apply on every step to the raw render unless --random-bkgd is set."
            )
        ),
    ] = 0.2
    normal_start_fraction: Annotated[
        float,
        tyro.conf.arg(
            help="Fraction of training when L_N, L_DN, surface snap, and surface prune begin. Default 7/30, which is step 2333 of 10000 and step 1167 of 5000. Pass a value in [0, 1]."
        ),
    ] = NORMAL_START_FRACTION
    densify_interval_fraction: Annotated[
        float,
        tyro.conf.arg(
            help="Fraction of the run between clone, split, and MCMC growth steps. Default 100/30000. A 10000-step run grows every 33 steps. Pass a value in (0, 1]."
        ),
    ] = DENSIFY_INTERVAL_FRACTION
    shadow_start_fraction: Annotated[
        float,
        tyro.conf.arg(
            help="Fraction of training when the learned in-shadow colour begins. Default 1000/30000. A 10000-step run starts it at step 333. Used only when --shadows is on. Pass a value in [0, 1]."
        ),
    ] = SHADOW_START_FRACTION
    report_psnr: Annotated[
        bool,
        tyro.conf.arg(
            help=(
                "After the last step, render each training view and write psnr.json with whole-crop "
                "train_psnr_db, scene-box scene_psnr_db, and per-view values for each. The scene mask is "
                "the projected hull of the box at both ends of the height bank. Default off. The "
                "checkpoint is written either way."
            )
        ),
    ] = False
    seed: Annotated[
        int,
        tyro.conf.arg(
            help=(
                "Seed for the plane sweep, DSM and lidar subsampling, and vertical jitter. Default 42."
            )
        ),
    ] = 42
    no_rpc: Annotated[
        bool,
        tyro.conf.arg(
            help="Use the fitted pinhole cameras. Default off, so RPC projection is on unless this flag is passed."
        ),
    ] = False
    wrapping: Annotated[
        bool,
        tyro.conf.arg(
            help="Enable the wrapping compositor, oriented normals, L_N, L_DN, and depth distortion. Default on. Pass --no-wrapping for RGB only."
        ),
    ] = True
    rpc_expected_depth: Annotated[
        bool,
        tyro.conf.arg(
            help=(
                "Render RPC training views with the 3D ray-Gaussian (eval3d) compositor instead of the "
                "wrapping compositor. Depth is the alpha-weighted expected hit distance along each RPC "
                "ray, the RGB-Ed map, and feeds L_N, L_DN, depth distortion, and shadows. Default off, "
                "which keeps the wrapping median depth. Needs --wrapping and RPC, so it is not combined "
                "with --no-rpc. The sun-view shadow render keeps the wrapping compositor. Depth variance "
                "uses the per-Gaussian sort depths, not a hit-distance second moment."
            )
        ),
    ] = False
    strict_normal_stencil_alpha: Annotated[
        bool,
        tyro.conf.arg(
            help=(
                "Score L_N and L_DN only where the pixel and its four finite-difference neighbours (up, "
                "down, left, right) all have rendered alpha of at least 0.5. Border pixels are not "
                "scored. Default on. Pass --no-strict-normal-stencil-alpha to check the centre pixel "
                "only. Ignored when --no-wrapping is set. Applies to both median-depth and RPC "
                "expected-depth renders. It leaves alpha unchanged for depth distortion."
            )
        ),
    ] = True
    app_opt: Annotated[
        bool,
        tyro.conf.arg(
            help="Train gsplat's appearance MLP, one embedding per view, on top of the base colour. Default on. Pass --no-app-opt to leave it out."
        ),
    ] = True
    rpcgs_appearance: Annotated[
        bool,
        tyro.conf.arg(
            help=(
                "Train the rpcgs per-view gain and bias head. Default on. With the appearance MLP, gain and bias are applied to that colour. With --no-app-opt, they are applied to the base colour. The exported point_cloud.ply bakes view min(6, N-1) into the DC colour, where N is the number of views. Pass --no-rpcgs-appearance to turn the head off."
            )
        ),
    ] = True
    shadows: Annotated[
        bool,
        tyro.conf.arg(
            help="Learn an in-shadow colour from each view's sun. Default off. The term starts at --shadow-start-fraction of the run, which defaults to 1000/30000. A sidecar named stem_sun.json supplies azimuth_deg and elevation_deg, or an ISO timestamp. The lit colour is unchanged."
        ),
    ] = False
    color_mode: Annotated[
        Literal["rpcgs", "asinh"],
        tyro.conf.arg(
            help="Colour path applied before the photometric loss. rpcgs reads red, green, and blue by band name and applies --color-scale. asinh maps each band's 2nd–98th percentile onto 0.15–0.72 and compresses the bright tail. Default rpcgs."
        ),
    ] = "rpcgs"
    band_order: Annotated[
        Literal["rgb", "bgr"],
        tyro.conf.arg(
            help=(
                "Band order for images without named RGB bands. Default rgb. Named GeoTIFF RGB bands take"
                " precedence in either colour path. Saved in scene.json; pass the same order when "
                "resuming or filling holes."
            )
        ),
    ] = "rgb"
    pan_mix: Annotated[
        tuple[float, float] | None,
        tyro.conf.arg(
            help=(
                "Weights for two-band PAN input, in stored band order. Required for two-band images; "
                "omitted for RGB or single-band imagery. No weights are inferred for generic input. Saved"
                " in scene.json; pass the same weights when resuming or filling holes."
            )
        ),
    ] = None
    color_scale: Annotated[
        Literal["percentile", "band-window", "shared-range", "toar", "none"],
        tyro.conf.arg(
            help=(
                "Colour scale of the rpcgs path. percentile, the default, maps each view's 2nd–98th "
                "percentile per band onto 0.15–0.85. The next three use top-of-atmosphere reflectance, DN"
                " times coefficients supplied by a data-source adapter. band-window maps each band's 1st "
                "percentile, pooled over the training views, to 0 and its 99th to 1. shared-range keeps "
                "those floors and divides every band by the widest of the three windows. toar clips "
                "reflectance to 0–1. none trains on the stored numbers. Percentiles ignore zeros. Ignored"
                " when --color-mode is asinh. The generic loader does not infer reflectance coefficients "
                "from vendor metadata."
            )
        ),
    ] = "percentile"
    seeds_per_10m2: Annotated[
        float,
        tyro.conf.arg(
            help="Seeds per 10 m² of the scene box, used when --seed-count is 0. Default 0.1, which is 16384 seeds on a ±640 m box and 4096 on a ±320 m box. This is the plane-sweep init, the DSM subsample, and the lidar subset. Also used when --init-dsm-all is off."
        ),
    ] = SEEDS_PER_10M2
    splats_per_10m2: Annotated[
        float,
        tyro.conf.arg(
            help="Gaussian cap per 10 m² of the scene box, used when --max-gaussians is 0. Default 1.3, which is 212992 Gaussians on a ±640 m box and 53248 on a ±320 m box. Clone, split, flip clones, and MCMC growth stop at the resulting count."
        ),
    ] = SPLATS_PER_10M2
    seed_count: Annotated[
        int,
        tyro.conf.arg(
            help=(
                "Number of seeds inside the scene box. Default 0 uses --seeds-per-10m2. A positive value "
                "is that count for the plane sweep, DSM subsample, or lidar subset. Lidar returns are "
                "sampled uniformly using --seed, with the margin drawn at the same density. Seeds above "
                "--max-gaussians are retained; growth does not add past the cap."
            )
        ),
    ] = 0
    max_gaussians: Annotated[
        int,
        tyro.conf.arg(
            help=(
                "Upper bound for growing the Gaussian cloud. Default 0 uses --splats-per-10m2 over the "
                "scene box. A positive value is a fixed count on any box. Clone, split, flip clones, and "
                "MCMC growth stop at this count. Initialization may exceed it; the cap does not delete "
                "those seeds."
            )
        ),
    ] = 0
    plane_resolution_m: Annotated[
        float,
        tyro.conf.arg(help="Ground spacing of the plane sweep, in metres. Default 2."),
    ] = 2.0
    plane_height_step_m: Annotated[
        float,
        tyro.conf.arg(help="Height step of the plane sweep, in metres. Default 0.5."),
    ] = 0.5
    plane_window: Annotated[
        int,
        tyro.conf.arg(help="NCC window of the plane sweep, in pixels. Default 9."),
    ] = 9
    plane_min_score: Annotated[
        float,
        tyro.conf.arg(help="Minimum NCC score kept by the plane sweep. Default 0.5."),
    ] = 0.5
    plane_smooth: Annotated[
        int,
        tyro.conf.arg(
            help="Smoothing width of the plane sweep, in cells. Default 15. Cells pinned to the height-bank ends are dropped before smoothing."
        ),
    ] = 15
    plane_jitter_m: Annotated[
        float,
        tyro.conf.arg(
            help="Vertical jitter added to plane-sweep and DSM seeds, in metres. Default 1. Heights are then clamped to the height bank."
        ),
    ] = 1.0
    opacity: Annotated[
        float,
        tyro.conf.arg(
            help="Initial opacity of each seed, as an activated value in (0, 1). Default 0.1."
        ),
    ] = 0.1
    means_lr: Annotated[
        float | None,
        tyro.conf.arg(
            help="Position learning rate at step 0, in metres. Default None uses 0.00016 times the farthest initial seed from the seed centroid. A cosine takes it down to 1 percent of that value. Pass a number to override."
        ),
    ] = None
    scales_lr: Annotated[
        float,
        tyro.conf.arg(help="Learning rate of the log scales. Default 0.005."),
    ] = 0.005
    quats_lr: Annotated[
        float,
        tyro.conf.arg(help="Learning rate of the quaternions. Default 0.001."),
    ] = 0.001
    opacities_lr: Annotated[
        float,
        tyro.conf.arg(help="Learning rate of the opacity logits. Default 0.05."),
    ] = 0.05
    normal_lr: Annotated[
        float,
        tyro.conf.arg(
            help="Learning rate of the oriented-normal direction and sign. Default 0.001. Used when --wrapping is on."
        ),
    ] = 0.001
    sh_lr: Annotated[
        float,
        tyro.conf.arg(
            help="Learning rate of the degree-0 colour coefficients. Default 0.0025."
        ),
    ] = 0.0025
    app_embed_dim: Annotated[
        int,
        tyro.conf.arg(
            help="Embedding size of AppearanceOptModule. Default 16. Used only when --app-opt is on."
        ),
    ] = 16
    app_feature_dim: Annotated[
        int,
        tyro.conf.arg(
            help="Per-Gaussian feature size of AppearanceOptModule. Default 8. Used only when --app-opt is on."
        ),
    ] = 8
    app_opt_lr: Annotated[
        float,
        tyro.conf.arg(
            help="Learning rate of AppearanceOptModule. Default 0.001. Used only when --app-opt is on."
        ),
    ] = 1e-3
    shadow_color: Annotated[
        float,
        tyro.conf.arg(
            help="Initial in-shadow colour, one value copied to every channel. Default 0.05. Used only when --shadows is on."
        ),
    ] = 0.05
    shadow_falloff: Annotated[
        float,
        tyro.conf.arg(
            help="Sun shadow falloff. Default 0.4. The factor is exp(falloff * clip(camera altitude minus sun altitude, max=0))."
        ),
    ] = 0.4
    mcmc_noise_lr: Annotated[
        float,
        tyro.conf.arg(
            help="MCMC position-noise learning rate, in metres. Default 0. The satellite recipe raises if this is not 0."
        ),
    ] = 0.0
    axis_length_cap: Annotated[
        bool,
        tyro.conf.arg(
            help="Axis-length cap used by some gsplat strategies. Default off. The satellite recipe raises if this is turned on."
        ),
    ] = False
    max_scale: Annotated[
        float,
        tyro.conf.arg(
            help="Upper bound on every Gaussian axis, in metres, applied after every step. Default 5 clamps each axis to 5 m. Pass 0 to leave the axes free, so a Gaussian can grow across the scene."
        ),
    ] = 5.0
    mcmc: Annotated[
        bool,
        tyro.conf.arg(
            help="Relocate dead Gaussians and grow the cloud by 5 percent on the densify steps. Default off. The default grows with the rpcgs_min schedule: viewport clone/split at gradient 0.0002 from 500/30000 of the run until 15000/30000, every --densify-interval-fraction, opacity reset to 0.01 every 3000/30000, long-axis prune after the first reset, and flip clones of the top 5 percent by splatted L_N from the normal-loss start. Growth stops at --max-gaussians. Needs --wrapping."
        ),
    ] = False
    surface_snap: Annotated[
        bool,
        tyro.conf.arg(
            help="On each densify step from the normal-loss start until densify end, move visible centres onto that view's median-depth surface along the pixel ray. The move is capped at 50 m. Default off. Needs --wrapping and the wrapping median depth, so it is not combined with --rpc-expected-depth."
        ),
    ] = False
    surface_prune: Annotated[
        bool,
        tyro.conf.arg(
            help=(
                "From the normal-loss start until densify end, delete Gaussians that are "
                "transparent or never close a visible ray. A hit in the last 400 steps is kept, "
                "and the cloud is not thinned below 20000. Never-visible Gaussians become "
                "eligible after a grace period of 400/30000 of the run from the normal-loss "
                "start. Default off. Needs --wrapping. For 10000 steps the window is 2333 "
                "through 5000 and the grace period is 133 steps."
            )
        ),
    ] = False
    resume: Annotated[
        str | None,
        tyro.conf.arg(
            help=(
                "checkpoint.pt to keep training instead of seeding. The splats and the appearance modules"
                " are loaded, so lidar, a DSM, and the plane sweep are not read. The run uses the "
                "checkpoint's views, and --image-list must name the same images in the same order. The "
                "appearance flags must match the run that wrote it. A checkpoint with a held mask, such "
                "as the one examples/fill_holes.py writes, freezes those rows and does not grow the "
                "cloud. Default None seeds a new scene. Not combined with --init-las, --init-dsm, or "
                "--init-cop30. --las-anchor-m holds the loaded centres rather than the original seed "
                "positions."
            )
        ),
    ] = None
    init_dsm: Annotated[
        str | None,
        tyro.conf.arg(
            help=(
                "Single-band GeoTIFF with a CRS, used as the seed surface instead of the plane sweep. "
                ".tif and .tiff are read. Seeds still use --plane-jitter-m and the height-bank clamp. "
                "Ellipsoidal height needs no offset. An orthometric raster needs --dsm-height-offset. "
                "Default None. Not combined with --init-cop30 or --init-las."
            )
        ),
    ] = None
    init_dsm_all: Annotated[
        bool,
        tyro.conf.arg(
            help="Keep every valid DSM cell inside the scene box. Default off, which subsamples to --seed-count. The trainer prints the seed count, which can exceed the training cap."
        ),
    ] = False
    dsm_height_offset: Annotated[
        float,
        tyro.conf.arg(
            help="Metres added to a height raster before it is used. Default 0, which is right for an ellipsoidal GeoTIFF. An orthometric raster needs the geoid offset here. The same value shifts --init-dsm and --height-raster."
        ),
    ] = 0.0
    init_cop30: Annotated[
        bool,
        tyro.conf.arg(
            help=(
                "Download Copernicus GLO-30 over the scene box, shift EGM2008 orthometric height to "
                "ellipsoidal height, and cache the mosaic under the result directory. Replaces the plane "
                "sweep; seeds still use --plane-jitter-m and the height-bank clamp. Default off. Not "
                "combined with --init-dsm or --init-las. It is not an implicit height-loss target: pass "
                "the cached GeoTIFF as --height-raster to use it there. The run stops if the PROJ geoid "
                "grid is missing."
            )
        ),
    ] = False
    init_las: Annotated[
        str | None,
        tyro.conf.arg(
            help=(
                "Directory of LAS 1.4 tiles, point formats 6 through 10, searched recursively and used as"
                " seeds instead of the plane sweep. Compressed .laz and COPC files are not read. Each "
                "tile's WKT supplies the horizontal CRS and vertical datum. Classes 7 and 18 and withheld"
                " points are dropped. Returns are not binned into a surface, jittered, or height-clamped;"
                " rendering still culls outside the height bank. Seeds cover the scene box plus "
                "--crop-margin-px. The saved point_cloud.ply is cut back to the box; the checkpoint keeps"
                " the margin. scene.json records las_seed_east_m and las_seed_north_m. Ellipsoidal "
                "heights pass through. NAVD88 GEOID18 needs us_noaa_g2018u0.tif on the PROJ data path. "
                "Default None. Not combined with --init-dsm or --init-cop30."
            )
        ),
    ] = None
    las_anchor_m: Annotated[
        float,
        tyro.conf.arg(
            help="Free radius, in metres, around each --init-las seed. Default 0 leaves the centres free. A positive value penalizes movement past that radius and skips clone, split, flip clones, and long-axis prune, so the Gaussians stay the lidar returns. Needs --init-las or --resume. On --resume the radius is around the loaded centres, or only the held rows when the checkpoint has a held mask."
        ),
    ] = 0.0
    las_anchor_weight: Annotated[
        float,
        tyro.conf.arg(
            help="Weight on the mean metres each centre sits outside --las-anchor-m. Default 1. Inside the radius the penalty is zero. One metre of average overrun then costs 1 on the loss. Used only when --las-anchor-m is positive."
        ),
    ] = 1.0
    height_raster: Annotated[
        str | None,
        tyro.conf.arg(
            help="Single-band GeoTIFF of ground-truth height, with a CRS. .tif and .tiff are read. Each Gaussian is pulled toward the ellipsoidal height at its longitude and latitude. Default None. An orthometric raster needs --dsm-height-offset. Not read when --height-loss is 0."
        ),
    ] = None
    height_loss: Annotated[
        float,
        tyro.conf.arg(
            help=(
                "Weight on the mean absolute height error, in metres, between each Gaussian centre and "
                "--height-raster. Default 0 leaves the centres free and does not read the raster. A "
                "positive value uses --init-dsm if --height-raster is omitted. Applied on every step, "
                "including --no-wrapping. Centres outside the raster or touching nodata cells are "
                "excluded; no valid centres contributes zero. Negative weights are rejected."
            )
        ),
    ] = 0.0
    random_bkgd: Annotated[
        bool,
        tyro.conf.arg(
            help="Composite each training view over a new random RGB colour before the photometric loss. Default off, so the loss compares the raw render with the photograph. Pass --random-bkgd to hide uncovered pixels behind a new colour. Depth and normal losses still use the rendered alpha."
        ),
    ] = False


def resolve_scene_counts(cfg: Config) -> None:
    """Fill a zero cap or seed count from the scene-box densities.

    ``--max-gaussians 0`` uses ``--splats-per-10m2``. ``--seed-count 0`` uses
    ``--seeds-per-10m2`` for the plane sweep, a DSM subsample, or lidar.
    A positive count is left as written.
    """

    if cfg.splats_per_10m2 <= 0.0:
        raise ValueError(
            f"--splats-per-10m2 must be positive, got {cfg.splats_per_10m2}"
        )
    if cfg.seeds_per_10m2 <= 0.0:
        raise ValueError(f"--seeds-per-10m2 must be positive, got {cfg.seeds_per_10m2}")
    if cfg.max_gaussians < 0:
        raise ValueError(f"--max-gaussians must be >= 0, got {cfg.max_gaussians}")
    if cfg.seed_count < 0:
        raise ValueError(f"--seed-count must be >= 0, got {cfg.seed_count}")
    if cfg.max_gaussians == 0:
        cfg.max_gaussians = count_for_scene(
            cfg.east_m, cfg.north_m, cfg.splats_per_10m2
        )
    if cfg.seed_count == 0:
        cfg.seed_count = count_for_scene(cfg.east_m, cfg.north_m, cfg.seeds_per_10m2)


def scene_parser(
    cfg: Config,
    saved_names: list[str] | None,
    device: torch.device,
    *,
    parser_factory=SatelliteParser,
) -> SatelliteParser:
    """Crop the training views at their crop size, as the trainer seeds them.

    ``saved_names`` are a checkpoint's view file names. They are used when
    ``--image-list`` is omitted, and must match its file names when it is passed.
    """

    names = None
    if cfg.image_list:
        names = [
            line.strip()
            for line in Path(cfg.image_list).read_text().splitlines()
            if line.strip()
        ]
    if saved_names is not None:
        listed = None if names is None else [Path(name).name for name in names]
        if listed is not None and listed != list(saved_names):
            raise ValueError(
                "--image-list does not name the checkpoint's views in the same order"
            )
        if names is None:
            names = list(saved_names)
    return parser_factory(
        cfg.data_dir,
        (cfg.origin_lon, cfg.origin_lat, cfg.origin_alt),
        cfg.east_m,
        cfg.north_m,
        cfg.height_min,
        cfg.height_max,
        image_names=names,
        use_rpc=not cfg.no_rpc,
        bundle_adjust=not cfg.no_bundle_adjust,
        rpc_dir=cfg.rpc_dir,
        ties_path=cfg.ties,
        color_mode=cfg.color_mode,
        color_scale=cfg.color_scale,
        band_order=cfg.band_order,
        pan_mix=cfg.pan_mix,
        crop_mode=cfg.crop_mode,
        crop_margin_px=cfg.crop_margin_px,
        match_luminance=cfg.match_luminance,
        ray_device=device,
    )


def splat_parameters(
    cfg: Config,
    points: Tensor,
    colors: Tensor,
    scales: Tensor,
    quats: Tensor,
    opacities: Tensor,
) -> dict[str, Tensor]:
    """Every per-Gaussian tensor the configured colour and normal paths train.

    ``scales`` are log values and ``opacities`` are activated. ``colors`` are
    RGB in [0, 1].
    """

    params = {
        "means": points,
        "scales": scales,
        "quats": quats,
        "opacities": torch.logit(opacities),
        "sh0": rgb_to_sh(colors)[:, None, :],
    }
    if cfg.rpcgs_appearance:
        from satellite_utils import init_color_logits

        if not cfg.app_opt:
            params["color_logits"] = init_color_logits(colors.float())
        params["gaussian_embedding"] = (
            torch.randn(points.shape[0], 8, device=points.device) * 0.01
        )
    if cfg.wrapping:
        params["normal_direction"] = (
            torch.tensor([0.0, 0.0, 1.0], device=points.device)
            .expand(points.shape[0], 3)
            .contiguous()
        )
        params["normal_sign"] = torch.full(
            (points.shape[0],), 2.0, device=points.device
        )
    if cfg.app_opt:
        params["features"] = torch.zeros(
            points.shape[0], cfg.app_feature_dim, device=points.device
        )
        params["colors"] = torch.logit(colors.clamp(1e-4, 1 - 1e-4))
    return params


class SatelliteTrainer:
    """One satellite directory, every image, metric ENU."""

    def __init__(self, cfg: Config, *, parser_factory=SatelliteParser) -> None:
        if cfg.init_dsm is not None and cfg.init_cop30:
            raise ValueError("--init-dsm and --init-cop30 cannot be combined")
        if cfg.init_las is not None and (cfg.init_dsm is not None or cfg.init_cop30):
            raise ValueError(
                "--init-las cannot be combined with --init-dsm or --init-cop30"
            )
        if cfg.las_anchor_m < 0.0:
            raise ValueError(f"--las-anchor-m must be >= 0, got {cfg.las_anchor_m}")
        if cfg.las_anchor_weight < 0.0:
            raise ValueError(
                f"--las-anchor-weight must be >= 0, got {cfg.las_anchor_weight}"
            )
        if cfg.resume is not None and (
            cfg.init_las is not None or cfg.init_dsm is not None or cfg.init_cop30
        ):
            raise ValueError(
                "--resume replaces the seeds, so it is not combined with "
                "--init-las, --init-dsm, or --init-cop30"
            )
        if cfg.resume is not None and not Path(cfg.resume).is_file():
            raise FileNotFoundError(f"No checkpoint at {cfg.resume}")
        if cfg.render_scale < 1:
            raise ValueError(f"--render-scale must be >= 1, got {cfg.render_scale}")
        if cfg.las_anchor_m > 0.0 and cfg.init_las is None and cfg.resume is None:
            raise ValueError("--las-anchor-m needs --init-las or --resume")
        if cfg.las_anchor_m > 0.0 and (cfg.surface_snap or cfg.surface_prune):
            raise ValueError(
                "--las-anchor-m cannot be combined with --surface-snap or --surface-prune"
            )
        if cfg.init_dsm_all and cfg.init_dsm is None and not cfg.init_cop30:
            raise ValueError("--init-dsm-all needs --init-dsm or --init-cop30")
        if cfg.height_loss < 0.0:
            raise ValueError(f"--height-loss must be >= 0, got {cfg.height_loss}")
        self.height_raster_path = cfg.height_raster or cfg.init_dsm
        if cfg.height_loss > 0.0 and self.height_raster_path is None:
            raise ValueError(
                "--height-loss requires --height-raster or --init-dsm. "
                "--init-cop30 is not used unless that cached GeoTIFF is passed."
            )
        if cfg.mcmc_noise_lr != 0.0:
            raise ValueError(
                "The satellite recipe keeps the MCMC noise learning rate at 0"
            )
        if cfg.axis_length_cap:
            raise ValueError("The satellite recipe leaves the axis-length cap off")
        resolve_scene_counts(cfg)
        if cfg.max_gaussians < 1:
            raise ValueError("--max-gaussians must be positive")
        for name, weight in (
            ("--distortion-lambda", cfg.distortion_lambda),
            ("--normal-lambda", cfg.normal_lambda),
            ("--dn-lambda", cfg.dn_lambda),
            ("--photometric-l1", cfg.photometric_l1),
            ("--photometric-ssim", cfg.photometric_ssim),
        ):
            if weight < 0.0:
                raise ValueError(f"{name} must be >= 0, got {weight}")
        if cfg.save_every < 0:
            raise ValueError("--save-every must be >= 0")
        if cfg.rpc_expected_depth and not cfg.wrapping:
            raise ValueError("--rpc-expected-depth needs --wrapping")
        if cfg.rpc_expected_depth and cfg.no_rpc:
            raise ValueError(
                "--rpc-expected-depth renders RPC rays and cannot be combined with --no-rpc"
            )
        if (cfg.surface_snap or cfg.surface_prune) and not cfg.wrapping:
            raise ValueError("Surface snap and off-surface pruning need --wrapping")
        if cfg.surface_snap and cfg.rpc_expected_depth:
            raise ValueError(
                "Surface snap uses the wrapping median depth, so it is not combined with --rpc-expected-depth"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("SatelliteTrainer requires CUDA for training.")
        self.cfg = cfg
        self._surface_seen = None
        self.device = torch.device(cfg.backend)
        resumed = None
        if cfg.resume is not None:
            resumed = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        self.parser = scene_parser(
            cfg,
            None if resumed is None else resumed["names"],
            self.device,
            parser_factory=parser_factory,
        )
        self.ssim_window = create_ssim_window(11, 3, self.device)
        self.schedule = satellite_schedule(
            cfg.steps,
            normal_start_fraction=cfg.normal_start_fraction,
            densify_interval_fraction=cfg.densify_interval_fraction,
            shadow_start_fraction=cfg.shadow_start_fraction,
            distortion=cfg.distortion_lambda,
            normal=cfg.normal_lambda,
            dn=cfg.dn_lambda,
            photometric_l1=cfg.photometric_l1,
            photometric_ssim=cfg.photometric_ssim,
        )
        self.schedule["cap"] = int(cfg.max_gaussians)
        self.las_seed_east_m: float | None = None
        self.las_seed_north_m: float | None = None
        self.held_rows: Tensor | None = None
        if resumed is None:
            self._build_splats()
        else:
            self._load_splats(resumed)
        self.parser.scale_views(cfg.render_scale)
        if self.device.type == "dgx":
            # Match rasterization's tile-row ownership once, retaining NHWC rays.
            for index, rays in enumerate(self.parser.rays):
                if rays is not None:
                    self.parser.rays[index] = stage_image_for_rendering(
                        rays[None], self.device, channels_last=True
                    )[0]
        self.fused_targets = (
            prepare_fused_targets(self.parser.images, self.device)
            if cfg.wrapping
            else None
        )
        self.extent = seed_extent(self.splats["means"])
        self.footprint = seed_footprint(self.splats["means"])
        self.density = ViewportDensity()
        self._reset_growth_statistics()
        self.position_lr = (
            float(cfg.means_lr)
            if cfg.means_lr is not None
            else POSITION_LR_PER_METRE * self.extent
        )
        self.mcmc = satellite_mcmc(self.schedule)
        self.appearance = None
        self.rpcgs_color = None
        self.in_shadow = None
        if cfg.rpcgs_appearance:
            from satellite_utils import RpcgsAppearance

            self.rpcgs_color = RpcgsAppearance(len(self.parser)).to(self.device)
        if cfg.app_opt:
            self.appearance = AppearanceOptModule(
                len(self.parser), cfg.app_feature_dim, cfg.app_embed_dim, sh_degree=0
            ).to(self.device)
        if cfg.shadows:
            if any(direction is None for direction in self.parser.sun):
                missing = [
                    name
                    for name, direction in zip(self.parser.names, self.parser.sun)
                    if direction is None
                ]
                raise FileNotFoundError(f"--shadows needs a sun sidecar for {missing}")
            self.in_shadow = nn.Parameter(
                torch.full((len(self.parser), 3), cfg.shadow_color, device=self.device)
            )
        self.height_grid = None
        if cfg.height_loss > 0.0:
            from gsplat.dsm import load_height_grid

            self.height_grid = load_height_grid(
                self.height_raster_path,
                self.parser.origin,
                cfg.east_m,
                cfg.north_m,
                height_offset=cfg.dsm_height_offset,
            ).to(self.device)
            print(
                f"height loss={cfg.height_loss:g} against {self.height_raster_path}",
                flush=True,
            )
        if resumed is not None:
            self._load_modules(resumed)
        self.optimizers = self._optimizers()
        self.strategy_state = self.mcmc.initialize_state()

    def _build_splats(self) -> None:
        from gsplat.init_utils import median_projected_color, seed_gaussian_attributes

        cfg = self.cfg
        points = self._seed_points()
        if self.parser.use_rpc and self.parser.bank_culling:
            from gsplat.rpc import enu_to_geodetic

            height = enu_to_geodetic(points.double(), self.parser.origin.double())[:, 2]
            low, high = self.parser.height_range
            keep = (height >= low) & (height <= high)
            points = points[keep.to(points.device)]
        self.las_anchor = None
        if cfg.init_las is not None and cfg.las_anchor_m > 0.0:
            self.las_anchor = points.detach().clone()
            print(
                f"las anchor radius={cfg.las_anchor_m:g} m "
                f"weight={cfg.las_anchor_weight:g} gaussians={points.shape[0]}",
                flush=True,
            )
        colors = median_projected_color(
            points.cpu(),
            [image.cpu() for image in self.parser.images],
            self.parser.rpcs,
            self.parser.origin,
        ).to(self.device)
        scales, quats, opacities = seed_gaussian_attributes(points, opacity=cfg.opacity)
        params = splat_parameters(cfg, points, colors, scales, quats, opacities)
        self.splats = nn.ParameterDict(
            {name: nn.Parameter(value) for name, value in params.items()}
        ).to(self.device)

    def _load_splats(self, payload: dict) -> None:
        """Install a checkpoint's splats and its optional held mask.

        Held rows keep every value they were saved with. With a positive
        ``--las-anchor-m`` the anchor is the loaded centres, limited to the
        held rows when there is a mask.
        """

        cfg = self.cfg
        self.splats = nn.ParameterDict(
            {
                name: nn.Parameter(value.to(self.device))
                for name, value in payload["splats"].items()
            }
        )
        means = self.splats["means"]
        held = payload.get("held")
        if held is not None:
            if held.shape != (means.shape[0],):
                raise ValueError(
                    f"The held mask has {held.shape[0]} rows for {means.shape[0]} splats"
                )
            if cfg.surface_snap or cfg.surface_prune:
                raise ValueError(
                    "A held mask cannot be combined with --surface-snap or --surface-prune"
                )
            self.held_rows = held.to(device=self.device, dtype=torch.bool)
        self.las_anchor = None
        if cfg.las_anchor_m > 0.0:
            anchored = means if self.held_rows is None else means[self.held_rows]
            self.las_anchor = anchored.detach().clone()
        new = 0 if self.held_rows is None else int((~self.held_rows).sum())
        print(
            f"resumed gaussians={means.shape[0]} new={new} "
            f"anchor={cfg.las_anchor_m:g} m from {cfg.resume}",
            flush=True,
        )

    def _load_modules(self, payload: dict) -> None:
        """Load the appearance modules this run trains from a checkpoint."""

        modules = {
            "rpcgs_appearance": self.rpcgs_color,
            "appearance": self.appearance,
        }
        for key, module in modules.items():
            if module is None:
                continue
            if key not in payload:
                raise KeyError(f"The checkpoint has no {key} module")
            module.load_state_dict(payload[key])
        if self.in_shadow is not None:
            if "in_shadow" not in payload:
                raise KeyError("The checkpoint has no in_shadow colour")
            self.in_shadow.data.copy_(payload["in_shadow"].to(self.device))

    def _seed_points(self) -> Tensor:
        from gsplat.dsm import dsm_seed_points, fetch_cop30_hae
        from gsplat.init_utils import plane_sweep_seeds

        cfg = self.cfg
        if cfg.init_las is not None:
            from gsplat.las_points import las_seed_points

            seed_east, seed_north = cfg.east_m, cfg.north_m
            if self.parser.use_rpc:
                seed_east, seed_north = margin_ground_half_extents(
                    self.parser.rpcs,
                    self.parser.origin,
                    cfg.east_m,
                    cfg.north_m,
                    self.parser.height_range,
                    cfg.crop_margin_px,
                )
            self.las_seed_east_m = seed_east
            self.las_seed_north_m = seed_north
            draw_count = las_crop_count(
                cfg.east_m, cfg.north_m, seed_east, seed_north, cfg.seed_count
            )
            points = las_seed_points(
                cfg.init_las,
                self.parser.origin,
                seed_east,
                seed_north,
                count=draw_count,
                seed=cfg.seed,
            ).to(self.device)
            print(
                f"las seeds={points.shape[0]} count={cfg.seed_count} "
                f"drawn={draw_count} seed_box={seed_east:.1f}x{seed_north:.1f} m "
                f"training_cap={int(self.schedule['cap'])}",
                flush=True,
            )
            return points
        if cfg.init_dsm is None and not cfg.init_cop30:
            frames = self.parser.sweep_images
            if frames is None:
                frames = [image.mean(dim=-1) for image in self.parser.images]
            return plane_sweep_seeds(
                [image.to(self.device) for image in frames],
                self.parser.rpcs,
                self.parser.origin,
                cfg.east_m,
                cfg.north_m,
                self.parser.height_range,
                count=cfg.seed_count,
                resolution_m=cfg.plane_resolution_m,
                height_step_m=cfg.plane_height_step_m,
                window=cfg.plane_window,
                min_score=cfg.plane_min_score,
                smooth_cells=cfg.plane_smooth,
                vertical_jitter_m=cfg.plane_jitter_m,
                seed=cfg.seed,
                frame="flat",
                sampler="numpy",
            ).to(self.device)
        path = cfg.init_dsm
        if cfg.init_cop30:
            path = str(
                fetch_cop30_hae(
                    self.parser.origin,
                    cfg.east_m,
                    cfg.north_m,
                    cfg.result_dir,
                )
            )
        points = dsm_seed_points(
            path,
            self.parser.origin,
            cfg.east_m,
            cfg.north_m,
            self.parser.height_range[0],
            self.parser.height_range[1],
            height_offset=cfg.dsm_height_offset,
            count=cfg.seed_count,
            all_cells=cfg.init_dsm_all,
            vertical_jitter_m=cfg.plane_jitter_m,
            seed=cfg.seed,
        ).to(self.device)
        cap = int(self.schedule["cap"])
        print(
            f"dsm seeds={points.shape[0]} all_cells={cfg.init_dsm_all} "
            f"training_cap={cap}",
            flush=True,
        )
        return points

    def _optimizers(self) -> dict[str, torch.optim.Optimizer]:
        cfg = self.cfg
        rates = {
            "means": self.position_lr,
            "scales": cfg.scales_lr,
            "quats": cfg.quats_lr,
            "opacities": cfg.opacities_lr,
            "sh0": cfg.sh_lr,
            "normal_direction": cfg.normal_lr,
            "normal_sign": cfg.normal_lr,
            "features": cfg.app_opt_lr,
            "colors": cfg.sh_lr,
            "color_logits": 0.0025,
            "gaussian_embedding": 0.0025,
        }
        optimizers = {
            name: torch.optim.Adam([param], lr=rates[name], eps=ADAM_EPS, fused=True)
            for name, param in self.splats.items()
            if name in rates
        }
        if self.rpcgs_color is not None:
            optimizers["rpcgs_appearance"] = torch.optim.Adam(
                [
                    {"params": [self.rpcgs_color.view_embedding], "lr": 0.0025},
                    {
                        "params": list(self.rpcgs_color.mlp.parameters()),
                        "lr": 0.001,
                    },
                ],
                eps=ADAM_EPS,
                fused=True,
            )
        if self.appearance is not None:
            optimizers["appearance"] = torch.optim.Adam(
                self.appearance.parameters(),
                lr=cfg.app_opt_lr,
                eps=ADAM_EPS,
                fused=True,
            )
        if self.in_shadow is not None:
            optimizers["in_shadow"] = torch.optim.Adam(
                [self.in_shadow], lr=cfg.app_opt_lr, eps=ADAM_EPS, fused=True
            )
        return optimizers

    def _colors(self, index: int, camtoworld: Tensor, step: int) -> Tensor:
        camtoworld = camtoworld.to(self.device)
        if self.cfg.app_opt:
            dirs = self.splats["means"][None] - camtoworld[None, :3, 3]
            residual = self.appearance(
                self.splats["features"],
                torch.tensor([index], device=self.device),
                dirs,
                0,
            )[0]
            rgb = torch.sigmoid(self.splats["colors"] + residual)
        elif self.rpcgs_color is not None:
            rgb = torch.sigmoid(self.splats["color_logits"])
        else:
            rgb = (self.splats["sh0"][:, 0] * SH_C0 + 0.5).clamp(0.0, 1.0)
        if self.rpcgs_color is not None:
            rgb = self.rpcgs_color(rgb, self.splats["gaussian_embedding"], index)
        return rgb

    def _baked_rgb_sh(self) -> tuple[Tensor, Tensor]:
        """Bake one training view's rendered colour into the DC spherical harmonic.

        The view is ``min(6, N - 1)``. Its colour includes the gsplat appearance
        correction followed by that view's gain and bias.
        """

        index = min(6, len(self.parser) - 1)
        camera = self.parser[index]["camtoworld"]
        with torch.no_grad():
            rgb = self._colors(index, camera, self.cfg.steps)
        sh0 = rgb_to_sh(rgb)[:, None, :]
        return sh0, sh0[:, :0, :]

    def _batch(self, index: int) -> dict:
        """Load one NHWC training view and reuse its rays on the training device."""
        batch = self.parser[index]
        batch["image"] = batch["image"][None]
        if batch["rays"] is not None:
            batch["rays"] = batch["rays"][None]
        return batch

    def _render(self, batch: dict, colors: Tensor) -> tuple[Tensor, Tensor, dict]:
        means = self.splats["means"]
        quats = F.normalize(self.splats["quats"], dim=-1)
        scales = torch.exp(self.splats["scales"])
        opacities = torch.sigmoid(self.splats["opacities"])
        height, width = batch["image"].shape[1:3]
        if self.cfg.wrapping:
            render = wrapping_rasterization
            kwargs = {
                "normal_direction": self.splats["normal_direction"],
                "normal_sign": self.splats["normal_sign"],
            }
            if batch["rays"] is not None:
                kwargs.update(
                    rpc=batch["rpc"],
                    origin=self.parser.origin.to(self.device),
                    rays=batch["rays"][0],
                    height_range=(
                        self.parser.height_range if self.parser.bank_culling else None
                    ),
                )
                if self.cfg.rpc_expected_depth:
                    render = rpc_expected_depth_rasterization
                    kwargs["backend"] = (
                        "reference" if self.device.type == "cpu" else "auto"
                    )
            else:
                kwargs.update(
                    viewmats=batch["viewmat"].to(self.device),
                    Ks=batch["K"].to(self.device),
                    camera_model="pinhole",
                )
            return render(
                means,
                quats,
                scales,
                opacities,
                colors,
                width,
                height,
                **kwargs,
            )
        render_colors, render_alphas, info = rasterization(
            means,
            quats,
            scales,
            opacities,
            colors,
            batch["viewmat"].to(self.device)[None],
            batch["K"].to(self.device)[None],
            width,
            height,
            camera_model="pinhole",
            render_mode="RGB+ED",
        )
        info["depth"] = render_colors[..., 3:4]
        return render_colors[..., :3], render_alphas, info

    def _shade(self, rgb: Tensor, batch: dict, info: dict, step: int) -> Tensor:
        if self.in_shadow is None or step < self.schedule["shadow_start"]:
            return rgb
        sun = batch["sun_direction"].to(self.device)
        view, intrinsics = sun_ortho_camera(
            self.splats["means"], sun, rgb.shape[2], rgb.shape[1]
        )
        sun_values = (self.splats["means"] * F.normalize(sun, dim=0)).sum(dim=-1)
        sun_colors, _sun_alphas, _sun_info = self._render(
            {**batch, "viewmat": view, "K": intrinsics, "rays": None, "rpc": None},
            sun_values[:, None].expand(-1, 3),
        )
        if batch["rays"] is not None:
            from gsplat.rpc import ray_points

            points = ray_points(batch["rays"], info["depth"][..., 0])
        else:
            from gsplat.utils import depth_to_points

            points = depth_to_points(
                info["depth"],
                batch["camtoworld"].to(self.device)[None],
                batch["K"].to(self.device)[None],
            )
        camera = points @ view[:3, :3].T + view[:3, 3]
        sun_pixels = torch.stack(
            (
                intrinsics[0, 0] * camera[..., 0] + intrinsics[0, 2],
                intrinsics[1, 1] * camera[..., 1] + intrinsics[1, 2],
            ),
            dim=-1,
        )
        height, width = rgb.shape[1:3]
        grid = torch.stack(
            (
                sun_pixels[..., 0] / ((width - 1) / 2.0) - 1.0,
                sun_pixels[..., 1] / ((height - 1) / 2.0) - 1.0,
            ),
            dim=-1,
        )
        sampled = F.grid_sample(
            sun_colors.mean(dim=-1, keepdim=True).permute(0, 3, 1, 2),
            grid,
            align_corners=True,
            padding_mode="border",
        )[:, 0]
        shadow = sun_shadow_factor(points[..., 2], sampled, self.cfg.shadow_falloff)
        return apply_in_shadow_color(rgb, shadow, self.in_shadow[batch["index"]])

    def _height_loss(self) -> Tensor:
        from gsplat.dsm import height_mae

        assert self.height_grid is not None
        return self.cfg.height_loss * height_mae(
            self.splats["means"], self.parser.origin, self.height_grid
        )

    def _losses(
        self,
        render_colors: Tensor,
        render_alphas: Tensor,
        info: dict,
        batch: dict,
        step: int,
    ) -> Tensor:
        target = batch["image"]
        image = render_colors
        if getattr(self.cfg, "random_bkgd", False):
            background = torch.rand(
                image.shape[-1], device=image.device, dtype=image.dtype
            )
            image = composite_random_background(
                image, render_alphas[..., 0], background
            )
        # Squeeze keeps backward a view; selecting channel zero allocates a
        # generic slice gradient and loses tile-row ownership.
        alpha = render_alphas.squeeze(-1)
        use_fused = self.cfg.wrapping and image.device.type in ("cuda", "dgx")
        normal_active = self.cfg.wrapping and step >= self.schedule["normal_start"]
        target_normal = None
        if normal_active:
            target_normal, _valid = wrapping_surface_normals(
                info["depth"].squeeze(-1),
                camtoworlds=(
                    None
                    if batch["rays"] is not None
                    else batch["camtoworld"].to(self.device)[None]
                ),
                Ks=(
                    None
                    if batch["rays"] is not None
                    else batch["K"].to(self.device)[None]
                ),
                rays=batch["rays"],
            )
            if self.cfg.strict_normal_stencil_alpha and not use_fused:
                target_normal, _valid = mask_normals_to_alpha_stencil(
                    target_normal, alpha
                )

        l1_weight = float(self.schedule.get("photometric_l1", 0.8))
        ssim_weight = float(self.schedule.get("photometric_ssim", 0.2))
        if use_fused:
            # Both normal losses use the fused alpha stencil. Before they start,
            # reuse an image with the correct partition as the unused target.
            surface = target_normal if normal_active else info["normal"].detach()
            target_nchw = self.fused_targets[batch["index"]]
            # Preserve the existing batch stride for the optimized pitched
            # NHWC -> NCHW copies. Scalar interfaces consume BHW views.
            result = fused_wrapping_loss(
                image.permute(0, 3, 1, 2),
                stage_image_for_rendering(target_nchw, self.device),
                info["depth_variance"].squeeze(-1),
                info["normal"].permute(0, 3, 1, 2),
                surface.permute(0, 3, 1, 2),
                alpha,
                l1_weight=l1_weight,
                ssim_weight=ssim_weight,
                distortion_weight=self.schedule["distortion"],
                normal_weight=self.schedule["normal"] if normal_active else 0.0,
                strict_normal_stencil_alpha=self.cfg.strict_normal_stencil_alpha,
                return_pixel_error=normal_active,
                axis_normals=(
                    info["axis_normal"].permute(0, 3, 1, 2) if normal_active else None
                ),
                axis_weight=(
                    self.schedule.get("dn", self.schedule["normal"])
                    if normal_active
                    else 0.0
                ),
            )
            if normal_active:
                loss, pixel_error = result
                info["pixel_error"] = pixel_error[..., None]
            else:
                loss = result
        else:
            loss = photometric_loss(
                image,
                target.to(self.device),
                getattr(self, "ssim_window", None),
                l1=l1_weight,
                ssim_weight=ssim_weight,
            )
            if self.cfg.wrapping:
                loss = loss + self.schedule["distortion"] * depth_distortion_loss(
                    info["depth_variance"][..., 0], alpha
                )
            if normal_active:
                normal_loss, pixel_error = oriented_normal_loss(
                    info["normal"], target_normal, alpha
                )
                info["pixel_error"] = pixel_error[..., None]
                loss = loss + self.schedule["normal"] * normal_loss
                axis_loss = shortest_axis_normal_loss(
                    info["axis_normal"], target_normal, alpha
                )
                loss = (
                    loss + self.schedule.get("dn", self.schedule["normal"]) * axis_loss
                )
        if getattr(self, "height_grid", None) is not None:
            loss = loss + self._height_loss()
        if getattr(self, "las_anchor", None) is not None:
            means = self.splats["means"]
            if getattr(self, "held_rows", None) is not None:
                means = means[self.held_rows]
            loss = loss + self.cfg.las_anchor_weight * las_anchor_penalty(
                means, self.las_anchor, self.cfg.las_anchor_m
            )
        return loss

    def _zero_held_gradients(self) -> None:
        """Drop every gradient on the held rows, so only the other rows train."""

        if self.held_rows is None:
            return
        for param in self.splats.values():
            if param.grad is not None:
                param.grad[self.held_rows] = 0

    @torch.no_grad()
    def _snap_surface(
        self, step: int, render_alphas: Tensor, info: dict, batch: dict
    ) -> None:
        """Pull visible centres onto this view's median depth. ``step`` is 1-based."""

        if not self.cfg.surface_snap or batch["rays"] is None:
            return
        schedule = self.schedule
        if not surface_snap_due(
            step,
            int(schedule["normal_start"]),
            int(schedule["densify_end"]),
            int(schedule["densify_interval"]),
        ):
            return
        moved = snap_to_median_depth(
            self.splats["means"],
            info["means2d"].detach(),
            info["depth"][0, ..., 0].detach(),
            render_alphas[0, ..., 0].detach(),
            batch["rays"][0],
        )
        tqdm.tqdm.write(
            f"step {step}/{self.cfg.steps} surface snap moved {moved} Gaussians"
        )

    @torch.no_grad()
    def _prune_surface(self, step: int, render_alphas: Tensor, info: dict) -> None:
        """Record visible hits, then delete Gaussians that miss the surface.

        ``step`` is 1-based. Recording covers the normal-loss window. Deletion
        is the offset grid inside that window, 1,267 through 2,467 for 5,000
        steps. New Gaussians appended by MCMC start unseen.
        """

        if not self.cfg.surface_prune:
            return
        schedule = self.schedule
        start = int(schedule["normal_start"])
        stop = int(schedule["densify_end"])
        every = int(schedule["densify_interval"])
        count = self.splats["means"].shape[0]
        seen = self._surface_seen
        if (
            seen is None
            or seen.numel() != count
            or seen.device != self.splats["means"].device
        ):
            resized = torch.full((count,), -1, dtype=torch.int32, device=self.device)
            if seen is not None and seen.numel() < count:
                resized[: seen.numel()] = seen.to(resized.device)
            seen = resized
        if start <= step < stop and "flatten_ids" in info and "last_ids" in info:
            visible = last_visible_gaussians(
                info["last_ids"][0, ..., 0].detach(),
                render_alphas[0, ..., 0].detach(),
                info["flatten_ids"].detach(),
                info["isect_offsets"].detach(),
            )
            visible = visible[(visible >= 0) & (visible < count)]
            if visible.numel():
                seen[visible] = step
        if surface_prune_due(step, start, stop, every):
            mask = surface_prune_mask(
                self.splats["opacities"].detach(),
                seen,
                step=step,
                unseen_after=start + int(self.schedule["surface_protect"]),
            )
            removed = int(mask.sum().item())
            if removed:
                seen = seen[~mask]
                remove(self.splats, self.optimizers, {}, mask)
            tqdm.tqdm.write(
                f"step {step}/{self.cfg.steps} surface prune removed {removed} "
                f"gaussians={self.splats['means'].shape[0]}"
            )
        self._surface_seen = seen

    def _reset_growth_statistics(self) -> None:
        count = self.splats["means"].shape[0]
        self.density.reset(count, self.device, self.splats["means"].dtype)
        self.flip_err = torch.zeros(count, device=self.device)
        self.flip_wsum = torch.zeros(count, device=self.device)

    @torch.no_grad()
    def _observe_flip(self, info: dict, pixel_error: Tensor) -> None:
        if self.cfg.rpc_expected_depth:
            err, weight = accumulate_pixel_error_to_gaussians_eval3d(
                means=info["means"],
                quats=info["quats"],
                scales=info["scales"],
                opacities=info["opacities"],
                rays=info["rays"][0],
                pixel_error=pixel_error[0, ..., 0],
                isect_offsets=info["isect_offsets"],
                flatten_ids=info["flatten_ids"],
                tile_size=info["tile_size"],
            )
        else:
            err, weight = accumulate_pixel_error_to_gaussians(
                means2d=info["means2d"],
                conics=info["conics"],
                opacities=info["opacities"],
                pixel_error=pixel_error,
                image_width=info["image_width"],
                image_height=info["image_height"],
                isect_offsets=info["isect_offsets"],
                flatten_ids=info["flatten_ids"],
            )
        self.flip_err += err.to(self.flip_err)
        self.flip_wsum += weight.to(self.flip_wsum)

    @torch.no_grad()
    def _rpcgs_grow(self, info: dict, batch: dict, step: int) -> None:
        """rpcgs_min density update. ``step`` is 1-based and still inside the window.

        Flip clones run first on a densify step once the normal loss is on, then
        viewport clone/split, then the opacity reset on its own interval.
        """

        schedule = self.schedule
        if step >= int(schedule["normal_start"]) and "pixel_error" in info:
            self._observe_flip(info, info["pixel_error"])
        height, width = batch["image"].shape[1:3]
        self.density.observe(info["means2d"], info["radii"], width, height)
        if rpcgs_density_due(
            step,
            int(schedule["densify_start"]),
            int(schedule["densify_end"]),
            int(schedule["densify_interval"]),
        ):
            if step >= int(schedule["normal_start"]):
                added = flip_top_fraction(
                    self.splats,
                    self.optimizers,
                    self.flip_err,
                    self.flip_wsum,
                    fraction=float(schedule["flip_fraction"]),
                    cap=int(schedule["cap"]),
                )
                self.density.pad(added)
            assert self.density.total is not None and self.density.count is not None
            gradient_adapt(
                self.splats,
                self.optimizers,
                {},
                self.density.total,
                self.density.count,
                footprint=self.footprint,
                cap=int(schedule["cap"]),
                threshold=float(schedule["gradient_threshold"]),
                prune_opacity=float(schedule["prune_opacity"]),
                extent=self.extent,
                prune_large=step > int(schedule["opacity_reset"]),
                noise_layout="point",
            )
            self._reset_growth_statistics()
        if opacity_reset_due(
            step,
            int(schedule["densify_end"]),
            int(schedule["opacity_reset"]),
            self.cfg.steps,
        ):
            reset_opa(self.splats, self.optimizers, {}, value=OPACITY_RESET_VALUE)

    def train(self) -> dict:
        cfg = self.cfg
        result = Path(cfg.result_dir)
        result.mkdir(parents=True, exist_ok=True)
        self._write_scene(result / "scene.json")
        # A held mask indexes the loaded rows, so the cloud cannot grow or shrink.
        held = cfg.las_anchor_m > 0.0 or self.held_rows is not None
        surface = cfg.surface_snap or cfg.surface_prune
        print(
            f"satellite views={len(self.parser)} gaussians={self.splats['means'].shape[0]} "
            f"wrapping={cfg.wrapping} mcmc={cfg.mcmc} "
            f"growth={'held' if held else 'mcmc' if cfg.mcmc else 'rpcgs'} "
            f"render_scale={cfg.render_scale} "
            f"appearance={self.appearance is not None} "
            f"rpcgs_color={self.rpcgs_color is not None} "
            f"device={self.device}",
            flush=True,
        )
        order = view_order(len(self.parser), cfg.steps, cfg.seed)
        progress = tqdm.trange(
            cfg.steps, desc="Training", unit="step", dynamic_ncols=True
        )
        for step in progress:
            done = step + 1
            self.optimizers["means"].param_groups[0]["lr"] = position_learning_rate(
                done, cfg.steps, self.position_lr
            )
            batch = self._batch(order[step])
            for optimizer in self.optimizers.values():
                optimizer.zero_grad(set_to_none=True)
            colors = self._colors(batch["index"], batch["camtoworld"], step)
            render_colors, render_alphas, info = self._render(batch, colors)
            shaded = self._shade(render_colors, batch, info, step)
            loss = self._losses(shaded, render_alphas, info, batch, step)
            growing = (
                (not held)
                and (not cfg.mcmc)
                and done < int(self.schedule["densify_end"])
            )
            if growing:
                if not cfg.wrapping:
                    raise RuntimeError(
                        "--no-mcmc grows with the rpcgs viewport schedule and needs --wrapping."
                    )
                info["means2d"].retain_grad()
            loss.backward()
            self._zero_held_gradients()
            if growing:
                self._rpcgs_grow(info, batch, done)
            if cfg.mcmc and not surface and not held:
                self.mcmc.step_post_backward(
                    self.splats,
                    self.optimizers,
                    self.strategy_state,
                    done,
                    {},
                    lr=self.position_lr,
                )
            if done < cfg.steps:
                for optimizer in self.optimizers.values():
                    optimizer.step()
            clamp_axis_length(self.splats["scales"].data, cfg.max_scale)
            if surface:
                self._snap_surface(done, render_alphas, info, batch)
                if cfg.mcmc:
                    self.mcmc.step_post_backward(
                        self.splats,
                        self.optimizers,
                        self.strategy_state,
                        done,
                        {},
                        lr=self.position_lr,
                    )
                self._prune_surface(done, render_alphas, info)
            if done == 1 or done == cfg.steps or done % 50 == 0:
                progress.set_postfix(
                    loss=f"{float(loss.detach()):.4f}",
                    gaussians=str(self.splats["means"].shape[0]),
                    refresh=False,
                )
            if cfg.save_every > 0 and done % cfg.save_every == 0:
                self._write_export(
                    result,
                    f"checkpoint_{done:05d}.pt",
                    f"point_cloud_{done:05d}.ply",
                )
        payload = self._write_export(result, "checkpoint.pt", "point_cloud.ply")
        (result / "views.json").write_text(
            json.dumps(self.parser.names, indent=2) + "\n"
        )
        if cfg.report_psnr:
            self._write_psnr(result / "psnr.json")
        return payload

    @torch.no_grad()
    def _write_psnr(self, path: Path) -> None:
        """Render each training view once and write crop and scene-box PSNR."""

        from satellite_utils import psnr

        per_view = {}
        per_view_scene = {}
        for index in range(len(self.parser)):
            batch = self._batch(index)
            colors = self._colors(
                batch["index"],
                batch["camtoworld"],
                self.cfg.steps,
            )
            render_colors, render_alphas, info = self._render(batch, colors)
            image = self._shade(render_colors, batch, info, self.cfg.steps)
            target = batch["image"].to(self.device)
            per_view[self.parser.names[index]] = psnr(image, target)
            height, width = target.shape[1:3]
            mask = projected_scene_box_mask(
                self.parser.rpcs[index],
                self.parser.origin,
                self.cfg.east_m,
                self.cfg.north_m,
                self.parser.height_range,
                height,
                width,
            )
            per_view_scene[self.parser.names[index]] = masked_psnr(
                image, target, mask.to(self.device)
            )
        mean = float(sum(per_view.values()) / max(len(per_view), 1))
        scene_mean = float(sum(per_view_scene.values()) / max(len(per_view_scene), 1))
        path.write_text(
            json.dumps(
                {
                    "train_psnr_db": mean,
                    "per_view_psnr_db": per_view,
                    "scene_psnr_db": scene_mean,
                    "per_view_scene_psnr_db": per_view_scene,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"train_psnr_db={mean:.3f} scene_psnr_db={scene_mean:.3f}", flush=True)

    def _write_export(self, result: Path, checkpoint_name: str, ply_name: str) -> dict:
        """Write one checkpoint and the matching baked-colour PLY.

        Lidar seeds cover the training crops, past the scene box. The
        checkpoint keeps those centres. The ply drops any centre whose east
        or north finished outside the box. A resumed run is cut the same way,
        because its checkpoint can hold that margin.
        """

        payload = self.state_dict()
        torch.save(payload, result / checkpoint_name)
        sh0, shN = self._baked_rgb_sh()
        means = self.splats["means"].detach().cpu()
        scales = self.splats["scales"].detach().cpu()
        quats = self.splats["quats"].detach().cpu()
        opacities = self.splats["opacities"].detach().cpu()
        sh0 = sh0.detach().cpu()
        shN = shN.detach().cpu()
        trained = means.shape[0]
        if self.cfg.init_las is not None or self.cfg.resume is not None:
            keep = scene_box_mask(means, self.cfg.east_m, self.cfg.north_m)
            means, scales, quats = means[keep], scales[keep], quats[keep]
            opacities, sh0, shN = opacities[keep], sh0[keep], shN[keep]
        export_splats(
            means=means,
            scales=scales,
            quats=quats,
            opacities=opacities,
            sh0=sh0,
            shN=shN,
            format="ply",
            save_to=str(result / ply_name),
        )
        tqdm.tqdm.write(
            f"saved {checkpoint_name} and {ply_name} "
            f"gaussians={means.shape[0]} of {trained}"
        )
        return payload

    def _write_scene(self, path: Path) -> None:
        cfg = self.cfg
        payload = {
            "origin_lon": cfg.origin_lon,
            "origin_lat": cfg.origin_lat,
            "origin_alt": cfg.origin_alt,
            "east_m": cfg.east_m,
            "north_m": cfg.north_m,
            "height_min": self.parser.height_range[0],
            "height_max": self.parser.height_range[1],
            "height_bank_source": self.parser.height_bank_source,
            "data_dir": cfg.data_dir,
            "image_list": cfg.image_list,
            "rpc_dir": cfg.rpc_dir,
            "ties": cfg.ties,
            "bundle_adjust": not cfg.no_bundle_adjust,
            "use_rpc": not cfg.no_rpc,
            "height_raster": self.height_raster_path if cfg.height_loss > 0.0 else None,
            "height_loss": cfg.height_loss,
            "distortion_lambda": cfg.distortion_lambda,
            "normal_lambda": cfg.normal_lambda,
            "dn_lambda": cfg.dn_lambda,
            "photometric_l1": cfg.photometric_l1,
            "photometric_ssim": cfg.photometric_ssim,
            "normal_start_fraction": cfg.normal_start_fraction,
            "densify_interval_fraction": cfg.densify_interval_fraction,
            "shadow_start_fraction": cfg.shadow_start_fraction,
            "splats_per_10m2": cfg.splats_per_10m2,
            "seeds_per_10m2": cfg.seeds_per_10m2,
            "seed_count": cfg.seed_count,
            "max_gaussians": cfg.max_gaussians,
            "crop_mode": cfg.crop_mode,
            "crop_margin_px": cfg.crop_margin_px,
            "match_luminance": cfg.match_luminance,
            "random_bkgd": cfg.random_bkgd,
            "color_mode": cfg.color_mode,
            "color_scale": cfg.color_scale,
            "band_order": cfg.band_order,
            "pan_mix": cfg.pan_mix,
            "render_scale": cfg.render_scale,
            "resume": cfg.resume,
            "init_las": cfg.init_las,
            "las_seed_east_m": self.las_seed_east_m,
            "las_seed_north_m": self.las_seed_north_m,
            "las_anchor_m": cfg.las_anchor_m,
            "las_anchor_weight": cfg.las_anchor_weight,
        }
        path.write_text(json.dumps(payload, indent=2) + "\n")

    def state_dict(self) -> dict:
        payload = {
            "step": self.cfg.steps,
            "splats": self.splats.state_dict(),
            "names": self.parser.names,
        }
        if self.rpcgs_color is not None:
            payload["rpcgs_appearance"] = self.rpcgs_color.state_dict()
        if self.appearance is not None:
            payload["appearance"] = self.appearance.state_dict()
        if self.in_shadow is not None:
            payload["in_shadow"] = self.in_shadow.detach().cpu()
        return payload


def main() -> None:
    cfg = tyro.cli(Config)
    if cfg.backend == "dgx":
        import torch_dgx  # noqa: F401

    torch.manual_seed(cfg.seed)
    SatelliteTrainer(cfg).train()


if __name__ == "__main__":
    main()
