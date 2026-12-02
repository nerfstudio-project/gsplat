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

"""Score satellite splat surfaces against a lidar GeoTIFF.

The three surfaces are ``multi_view_mean`` (rpcgs_min per-view mean depth),
``topdown_crossing`` (the occupancy crossing previously called a vacancy mesh),
and ``nadir`` (one downward ortho, median depth). Copernicus is not an input.
Each surface is written as a GeoTIFF on the lidar grid. Scores are printed raw
and again after subtracting the median signed error. ``--save-figure`` also
writes a lidar / prediction / error PNG. It is off unless passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EXAMPLES = Path(__file__).resolve().parent
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

SURFACES = ("multi_view_mean", "topdown_crossing", "nadir")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare splat DSM surfaces to a lidar GeoTIFF. "
            "Writes one GeoTIFF per surface, plus metrics.json. Errors are "
            "predicted height minus lidar height. Reports RMSE, MAE, "
            "completeness, and coverage before and after subtracting the "
            "median signed error. The lidar file is not modified."
        )
    )
    parser.add_argument(
        "--ckpt",
        required=True,
        help=(
            "satellite_trainer checkpoint.pt. Scales are log values and "
            "opacities are logits. The script activates both before rendering."
        ),
    )
    parser.add_argument(
        "--scene",
        default=None,
        help=(
            "scene.json written beside the checkpoint. Default is scene.json in "
            "the checkpoint directory. It supplies the ENU origin, the scene box, "
            "the height bank, the image directory, and whether RPC was on."
        ),
    )
    parser.add_argument(
        "--lidar",
        required=True,
        help=(
            "Single-band GeoTIFF with a CRS, lidar height in metres. .tif and .tiff "
            "are read. An ellipsoidal raster needs no offset. An orthometric raster "
            "needs the same shift training applies with --dsm-height-offset, because "
            "this script scores the file as stored. The crop is the scene box."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory for the predicted GeoTIFFs, metrics.json, and optional PNGs. "
            "Default is a dsm directory next to the checkpoint."
        ),
    )
    parser.add_argument(
        "--surfaces",
        nargs="+",
        default=list(SURFACES),
        choices=SURFACES,
        help=(
            "Which splat surfaces to score. Default is all three: "
            "multi_view_mean, topdown_crossing, and nadir. "
            "multi_view_mean reloads the training views. "
            "topdown_crossing is the top-down transmittance-0.5 crossing. "
            "nadir is one downward ortho through the wrapping compositor. "
            "multi_view_mean and nadir require CUDA; topdown_crossing also supports CPU."
        ),
    )
    parser.add_argument(
        "--save-figure",
        action="store_true",
        help=(
            "Also write a PNG per surface with lidar, the predicted DSM, and the "
            "signed error side by side. Off unless this flag is passed. "
            "The GeoTIFFs and metrics.json are written either way."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=1.0,
        help=(
            "Completeness threshold in metres. Default 1. A predicted cell counts "
            "as complete when its absolute error is strictly under this value."
        ),
    )
    return parser


def write_surface_report(
    output_dir: str | Path,
    name: str,
    predicted: np.ndarray,
    lidar: np.ndarray,
    lidar_valid: np.ndarray,
    profile: dict,
    *,
    save_figure: bool,
    threshold: float,
) -> dict:
    """Write one surface GeoTIFF and its scores. The PNG is optional."""

    from gsplat.dsm import render_comparison_png, score_pair, write_height_geotiff

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    predicted = np.asarray(predicted, dtype=np.float64)
    scores = score_pair(
        predicted,
        lidar,
        np.isfinite(predicted),
        lidar_valid,
        threshold=threshold,
    )
    write_height_geotiff(output / f"{name}.tif", predicted, profile)
    if save_figure:
        render_comparison_png(
            output / f"{name}.png",
            np.where(lidar_valid, lidar, np.nan),
            predicted,
            title=name,
        )
    _print_scores(name, scores)
    return scores


def score_checkpoint(args: argparse.Namespace) -> dict:
    """Render the requested surfaces and write metrics.json."""

    from gsplat.dsm import (
        enu_height_to_hae,
        load_lidar_grid,
        nadir_median,
        topdown_crossing,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and any(
        name in {"multi_view_mean", "nadir"} for name in args.surfaces
    ):
        raise RuntimeError(
            "DSM surfaces multi_view_mean and nadir require CUDA. "
            "Use --surfaces topdown_crossing for CPU scoring."
        )
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    scene_path = (
        Path(args.scene) if args.scene else Path(args.ckpt).parent / "scene.json"
    )
    scene = json.loads(scene_path.read_text())
    origin = torch.tensor(
        [scene["origin_lon"], scene["origin_lat"], scene["origin_alt"]],
        dtype=torch.float64,
    )
    output = (
        Path(args.output_dir) if args.output_dir else Path(args.ckpt).parent / "dsm"
    )
    lidar = load_lidar_grid(args.lidar, origin, scene["east_m"], scene["north_m"])
    east = torch.tensor(lidar["east"], dtype=torch.float32, device=device)
    north = torch.tensor(lidar["north"], dtype=torch.float32, device=device)
    splats = _activated(checkpoint["splats"], device)
    reports = {}
    for name in args.surfaces:
        if name == "multi_view_mean":
            heights = _multi_view(splats, scene, origin, east, north)
        elif name == "topdown_crossing":
            z_min, z_max, z_step = _column_range(scene, origin, east)
            heights = topdown_crossing(
                splats["means"],
                splats["quats"],
                splats["scales"],
                splats["opacities"],
                east,
                north,
                z_min=z_min,
                z_max=z_max,
                z_step=z_step,
            )
            heights = torch.tensor(
                enu_height_to_hae(east, north, heights, origin),
                dtype=torch.float32,
            )
        elif name == "nadir":
            heights = nadir_median(
                splats["means"],
                splats["quats"],
                splats["scales"],
                splats["opacities"],
                east,
                north,
            )
            heights = torch.tensor(
                enu_height_to_hae(east, north, heights, origin),
                dtype=torch.float32,
            )
        else:
            raise ValueError(f"Unknown surface {name}")
        reports[name] = write_surface_report(
            output,
            name,
            heights.detach().cpu().numpy(),
            lidar["heights"],
            lidar["valid"],
            lidar["profile"],
            save_figure=args.save_figure,
            threshold=args.threshold,
        )
    (output / "metrics.json").write_text(json.dumps(reports, indent=2) + "\n")
    return reports


def main(argv: list[str] | None = None) -> None:
    score_checkpoint(build_parser().parse_args(argv))


def _activated(splats: dict, device: torch.device) -> dict:
    out = {
        "means": splats["means"].to(device).float(),
        "quats": F.normalize(splats["quats"].to(device).float(), dim=-1),
        "scales": torch.exp(splats["scales"].to(device).float()),
        "opacities": torch.sigmoid(splats["opacities"].to(device).float()),
    }
    if "normal_direction" in splats and "normal_sign" in splats:
        out["normal_direction"] = splats["normal_direction"].to(device).float()
        out["normal_sign"] = splats["normal_sign"].to(device).float()
    if "sh0" in splats:
        out["colors"] = (
            splats["sh0"].to(device).float()[:, 0, :] * 0.28209479177387814 + 0.5
        ).clamp(0, 1)
    else:
        out["colors"] = torch.ones_like(out["means"])
    return out


def _column_range(
    scene: dict, origin: torch.Tensor, east: torch.Tensor
) -> tuple[float, float, float]:
    from gsplat.rpc import geodetic_to_enu

    corners = torch.tensor(
        [
            [scene["origin_lon"], scene["origin_lat"], scene["height_min"]],
            [scene["origin_lon"], scene["origin_lat"], scene["height_max"]],
        ],
        dtype=torch.float64,
    )
    up = geodetic_to_enu(corners, origin.double().cpu())[:, 2]
    step = east[0, 1] - east[0, 0] if east.shape[1] > 1 else east.new_tensor(1.0)
    z_step = max(float(step.abs()), 0.25)
    return float(up[0]) - 6.0, float(up[1]) + 6.0, z_step


def _multi_view(splats, scene, origin, east, north) -> torch.Tensor:
    from datasets.satellite import SatelliteParser
    from gsplat.dsm import multi_view_mean

    names = None
    if scene.get("image_list"):
        names = [
            line.strip()
            for line in Path(scene["image_list"]).read_text().splitlines()
            if line.strip()
        ]
    parser = SatelliteParser(
        scene["data_dir"],
        (scene["origin_lon"], scene["origin_lat"], scene["origin_alt"]),
        scene["east_m"],
        scene["north_m"],
        scene["height_min"],
        scene["height_max"],
        image_names=names,
        use_rpc=bool(scene.get("use_rpc", True)),
        bundle_adjust=bool(scene.get("bundle_adjust", True)),
        rpc_dir=scene.get("rpc_dir"),
        ties_path=scene.get("ties"),
        band_order=scene.get("band_order", "rgb"),
        pan_mix=scene.get("pan_mix"),
    )
    views = [parser[index] for index in range(len(parser))]
    return multi_view_mean(
        splats["means"],
        splats["quats"],
        splats["scales"],
        splats["opacities"],
        splats["colors"],
        views,
        origin.to(splats["means"].device),
        east,
        north,
        normal_direction=splats.get("normal_direction"),
        normal_sign=splats.get("normal_sign"),
        height_range=(scene["height_min"], scene["height_max"]),
    )


def _print_scores(name: str, scores: dict) -> None:
    print(f"{name} median_bias_m={scores['median_bias_m']:.4f}", flush=True)
    for label in ("raw", "debiased"):
        row = scores[label]
        print(
            f"  {label} rmse={row['rmse']:.4f} mae={row['mae']:.4f} "
            f"completeness={row['completeness']:.4f} coverage={row['coverage']:.4f} "
            f"median_abs={row['median_abs']:.4f} bias={row['bias']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
