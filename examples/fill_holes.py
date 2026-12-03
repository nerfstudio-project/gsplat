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

"""Fill the see-through gaps of a finished satellite run, then train the fills.

The finished cloud is rendered straight down on a ``--nadir-m`` grid and from
every training view at ``--render-scale``. A hole is a pixel with alpha under
``--alpha``. A hole within ``--touch-m`` of a pixel with alpha over 0.85 gets
a splat at that neighbour's depth. A hole farther out gets one on ``--dsm``.
New splats closer than ``--merge-m`` to each other or to the cloud collapse.
Each is a ``--sphere-m`` sphere at ``--opacity`` with the median colour of
the views.

The seed is written to ``seed_checkpoint.pt`` in ``--result-dir`` with a held
mask over the original rows. ``satellite_trainer.py --resume`` then trains it:
the original rows stay frozen, nothing is cloned or split, and the new rows
can move, stretch, and fade. Every other argument goes to the trainer. Unless
the caller passes them, the trainer gets ``--render-scale 2``,
``--max-scale 3``, ``--las-anchor-m 1``, ``--steps 2500``, and
``--random-bkgd``.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tyro

EXAMPLES = Path(__file__).resolve().parent
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

from satellite_trainer import Config, scene_parser, splat_parameters  # noqa: E402

TRAINER = EXAMPLES / "satellite_trainer.py"
COVERED_ALPHA = 0.85
NADIR_TILE = 2048
FILL_DEFAULTS = (
    ("--render-scale", "2"),
    ("--max-scale", "3"),
    ("--las-anchor-m", "1"),
    ("--steps", "2500"),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Seed the holes of a finished satellite checkpoint and train the "
            "seeds with satellite_trainer.py --resume. Arguments not listed "
            "here go to the trainer, which needs the same scene and appearance "
            "flags as the run that wrote the checkpoint. Original rows stay "
            "frozen; new rows can move, stretch, and fade, without cloning or "
            "splitting. Unless overridden, the trainer receives --render-scale 2, "
            "--max-scale 3, --las-anchor-m 1, --steps 2500, and --random-bkgd. "
            "See satellite_trainer.py --help for those options."
        )
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="satellite_trainer checkpoint.pt to fill. It is read, not changed.",
    )
    parser.add_argument(
        "--dsm",
        required=True,
        help=(
            "Single-band ground GeoTIFF with a CRS. Holes farther than --touch-m "
            "from the cloud are seeded on it. An orthometric raster needs "
            "--dsm-height-offset, which is read from the trainer flags."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.6,
        help="A pixel with rendered alpha under this is a hole. Default 0.6.",
    )
    parser.add_argument(
        "--touch-m",
        type=float,
        default=0.6,
        help=(
            "A hole within this many metres of a covered pixel takes that "
            "pixel's depth. Default 0.6. Farther holes use --dsm."
        ),
    )
    parser.add_argument(
        "--sphere-m",
        type=float,
        default=0.3,
        help="Radius of each new splat on every axis, in metres. Default 0.3.",
    )
    parser.add_argument(
        "--opacity",
        type=float,
        default=0.5,
        help="Starting opacity of each new splat, in (0, 1). Default 0.5.",
    )
    parser.add_argument(
        "--nadir-m",
        type=float,
        default=0.1,
        help="Ground spacing of the downward render, in metres. Default 0.1.",
    )
    parser.add_argument(
        "--merge-m",
        type=float,
        default=0.25,
        help=(
            "New splats closer than this, to each other or to the cloud, "
            "collapse to one or are dropped. Default 0.25 m."
        ),
    )
    return parser


def fill_default_args(argv: list[str]) -> list[str]:
    """Trainer flags of the fill recipe, skipping flags the caller already set."""

    extra: list[str] = []
    for flag, value in FILL_DEFAULTS:
        if flag not in argv:
            extra.extend((flag, value))
    if "--random-bkgd" not in argv and "--no-random-bkgd" not in argv:
        extra.append("--random-bkgd")
    return extra


def split_holes(
    alpha: np.ndarray, hole_alpha: float, touch_px: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Holes next to a covered pixel, holes farther out, and each nearest covered pixel."""

    from scipy.ndimage import distance_transform_edt

    covered = alpha > COVERED_ALPHA
    hole = alpha < hole_alpha
    if not covered.any():
        return np.zeros_like(hole), hole, None
    distance, nearest = distance_transform_edt(~covered, return_indices=True)
    edge = hole & (distance <= touch_px)
    return edge, hole & ~edge, nearest


def ground_height(grid, origin: torch.Tensor, east: torch.Tensor, north: torch.Tensor):
    """``--dsm`` height under each east and north, and whether the cell is valid."""

    from gsplat.rpc import enu_to_geodetic

    up = torch.zeros_like(east, dtype=torch.float64)
    enu = torch.stack((east.double(), north.double(), up), dim=-1)
    geodetic = enu_to_geodetic(enu, origin.to(east.device))
    return grid.sample(geodetic[:, 0], geodetic[:, 1])


def render_alpha(splats: dict, width: int, height: int, **camera):
    """Alpha and median depth of one view, from the trainer's rasterizer."""

    from gsplat.rendering import wrapping_rasterization

    colors = torch.ones_like(splats["means"])
    _rgb, alpha, info = wrapping_rasterization(
        splats["means"],
        splats["quats"],
        splats["scales"],
        splats["opacities"],
        colors,
        width,
        height,
        **camera,
    )
    return alpha[0, ..., 0].cpu().numpy(), info["depth"][0, ..., 0].cpu().numpy()


def nadir_holes(splats: dict, parser, grid, args, device) -> list[torch.Tensor]:
    """Seed points from a downward orthographic render of the scene box."""

    pixel_m = args.nadir_m
    columns = int(math.ceil(2.0 * parser.east_m / pixel_m))
    rows = int(math.ceil(2.0 * parser.north_m / pixel_m))
    touch_px = max(1, int(round(args.touch_m / pixel_m)))
    pad = touch_px + 1
    top = parser.height_range[1] + 100.0
    view = torch.tensor(
        [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, top], [0, 0, 0, 1]],
        dtype=torch.float32,
        device=device,
    )
    found = []
    for row0 in range(0, rows, NADIR_TILE):
        for col0 in range(0, columns, NADIR_TILE):
            row_lo, col_lo = max(0, row0 - pad), max(0, col0 - pad)
            row_hi = min(rows, row0 + NADIR_TILE + pad)
            col_hi = min(columns, col0 + NADIR_TILE + pad)
            intrinsics = torch.tensor(
                [
                    [1.0 / pixel_m, 0.0, columns / 2.0 - col_lo],
                    [0.0, 1.0 / pixel_m, rows / 2.0 - row_lo],
                    [0.0, 0.0, 1.0],
                ],
                dtype=torch.float32,
                device=device,
            )
            alpha, depth = render_alpha(
                splats,
                col_hi - col_lo,
                row_hi - row_lo,
                viewmats=view[None],
                Ks=intrinsics[None],
                camera_model="ortho",
            )
            edge, far, nearest = split_holes(alpha, args.alpha, touch_px)
            tile_row = np.arange(row_lo, row_hi)[:, None]
            tile_col = np.arange(col_lo, col_hi)[None, :]
            core = (
                (tile_row >= row0)
                & (tile_row < min(rows, row0 + NADIR_TILE))
                & (tile_col >= col0)
                & (tile_col < min(columns, col0 + NADIR_TILE))
            )
            for mask, on_cloud in ((edge & core, True), (far & core, False)):
                if not mask.any():
                    continue
                pick_row, pick_col = np.nonzero(mask)
                east = (pick_col + col_lo + 0.5 - columns / 2.0) * pixel_m
                north = -(pick_row + row_lo + 0.5 - rows / 2.0) * pixel_m
                east = torch.as_tensor(east, device=device)
                north = torch.as_tensor(north, device=device)
                if on_cloud:
                    near = depth[nearest[0][mask], nearest[1][mask]]
                    up = torch.as_tensor(top - near, device=device)
                    valid = torch.isfinite(up)
                else:
                    up, valid = ground_height(grid, parser.origin, east, north)
                points = torch.stack((east, north, up.double()), dim=-1)
                found.append(points[valid].float())
    return found


def view_holes(
    splats: dict, parser, index: int, grid, args, device
) -> list[torch.Tensor]:
    """Seed points along the rays of one training view at its render size."""

    image = parser.images[index]
    rays = parser.rays[index]
    height, width = image.shape[:2]
    alpha, depth = render_alpha(
        splats,
        width,
        height,
        rpc=parser.rpcs[index],
        origin=parser.origin.to(device),
        rays=rays,
        height_range=parser.height_range if parser.bank_culling else None,
    )
    middle = 0.5 * (parser.height_range[0] + parser.height_range[1])
    reach = (middle - rays[..., 2]) / rays[..., 5].clamp(max=-1e-4)
    ground = rays[..., :2] + reach[..., None] * rays[..., 3:5]
    pixel_m = float(torch.linalg.norm(ground[0, 1] - ground[0, 0]))
    touch_px = max(1, int(round(args.touch_m / pixel_m)))
    edge, far, nearest = split_holes(alpha, args.alpha, touch_px)
    found = []
    if edge.any():
        chosen = rays[torch.as_tensor(edge, device=device)]
        hit = torch.as_tensor(
            depth[nearest[0][edge], nearest[1][edge]], device=device
        ).float()
        points = chosen[:, :3] + hit[:, None] * chosen[:, 3:]
        found.append(points[torch.isfinite(points).all(dim=-1) & (hit > 0)])
    if far.any():
        mask = torch.as_tensor(far, device=device)
        chosen = rays[mask]
        xy = ground[mask]
        up, valid = ground_height(grid, parser.origin, xy[:, 0], xy[:, 1])
        hit = (up.float() - chosen[:, 2]) / chosen[:, 5]
        points = chosen[:, :3] + hit[:, None] * chosen[:, 3:]
        found.append(points[valid & torch.isfinite(points).all(dim=-1)])
    return found


def inside_scene(points: torch.Tensor, parser) -> torch.Tensor:
    """Points inside the scene box and the height bank."""

    from gsplat.rpc import enu_to_geodetic

    height = enu_to_geodetic(points.double(), parser.origin.to(points.device))[:, 2]
    low, high = parser.height_range
    keep = (
        (points[:, 0].abs() <= parser.east_m)
        & (points[:, 1].abs() <= parser.north_m)
        & (height >= low)
        & (height <= high)
    )
    return points[keep]


def merge_points(points: np.ndarray, cloud: np.ndarray, merge_m: float) -> np.ndarray:
    """One point per ``merge_m`` cell, dropping any within ``merge_m`` of ``cloud``."""

    from scipy.spatial import cKDTree

    if points.shape[0] == 0:
        return points
    _, first = np.unique(
        np.round(points / merge_m).astype(np.int64), axis=0, return_index=True
    )
    points = points[np.sort(first)]
    distance, _ = cKDTree(cloud).query(points, workers=-1)
    return points[distance > merge_m].astype(np.float32)


def main() -> None:
    args, trainer_args = build_parser().parse_known_args()
    if "--resume" in trainer_args:
        raise SystemExit("fill_holes.py sets --resume. Pass --checkpoint instead.")
    if not 0.0 < args.opacity < 1.0:
        raise SystemExit(f"--opacity must be in (0, 1), got {args.opacity}")
    trainer_args = [*fill_default_args(trainer_args), *trainer_args]
    cfg = tyro.cli(Config, args=trainer_args)
    device = torch.device("cuda")

    from gsplat.dsm import load_height_grid
    from gsplat.init_utils import median_projected_color

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    parser = scene_parser(cfg, payload["names"], device)
    parser.scale_views(cfg.render_scale)
    saved = payload["splats"]
    splats = {
        "means": saved["means"].float().to(device),
        "quats": F.normalize(saved["quats"].float(), dim=-1).to(device),
        "scales": torch.exp(saved["scales"].float()).to(device),
        "opacities": torch.sigmoid(saved["opacities"].float()).to(device),
    }
    grid = load_height_grid(
        args.dsm,
        parser.origin,
        cfg.east_m,
        cfg.north_m,
        height_offset=cfg.dsm_height_offset,
    ).to(device)
    print(
        f"hole alpha under {args.alpha:g} touch {args.touch_m:g} m "
        f"render_scale={cfg.render_scale} from {args.checkpoint}",
        flush=True,
    )
    with torch.no_grad():
        found = nadir_holes(splats, parser, grid, args, device)
        for index in range(len(parser)):
            found.extend(view_holes(splats, parser, index, grid, args, device))
        points = torch.cat(found) if found else torch.zeros((0, 3), device=device)
        points = inside_scene(points, parser).cpu().numpy()
    cloud = saved["means"].float().numpy()
    points = merge_points(points, cloud, args.merge_m)
    if points.shape[0] == 0:
        raise SystemExit("No holes were found, so there is nothing to fill")
    points = torch.as_tensor(points)
    colors = median_projected_color(
        points, [image.cpu() for image in parser.images], parser.rpcs, parser.origin
    )
    count = points.shape[0]
    scales = torch.full((count, 3), math.log(args.sphere_m))
    quats = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(count, 4).contiguous()
    opacities = torch.full((count,), args.opacity)
    rows = splat_parameters(cfg, points, colors, scales, quats, opacities)
    if set(rows) != set(saved):
        raise SystemExit(
            "The trainer flags do not match the checkpoint's splats: "
            f"expected {sorted(saved)}, the flags train {sorted(rows)}"
        )
    held = saved["means"].shape[0]
    seed = dict(payload)
    seed["splats"] = {
        name: torch.cat((value, rows[name].to(value.dtype)))
        for name, value in saved.items()
    }
    seed["held"] = torch.cat(
        (torch.ones(held, dtype=torch.bool), torch.zeros(count, dtype=torch.bool))
    )
    result = Path(cfg.result_dir)
    result.mkdir(parents=True, exist_ok=True)
    seed_path = result / "seed_checkpoint.pt"
    torch.save(seed, seed_path)
    print(
        f"wrote {seed_path} held={held} new={count} total={held + count}",
        flush=True,
    )
    os.execv(
        sys.executable,
        [sys.executable, str(TRAINER), *trainer_args, "--resume", str(seed_path)],
    )


if __name__ == "__main__":
    main()
