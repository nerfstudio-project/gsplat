# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Height rasters, DSM generation, export, and scoring."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from gsplat.dsm import (
    LonLatHeightGrid,
    cop30_tile_names,
    dsm_metrics,
    dsm_seed_points,
    fetch_cop30_hae,
    height_mae,
    load_height_grid,
    multi_view_mean,
    nadir_median,
    topdown_crossing,
)
from gsplat.rpc import enu_to_geodetic, geodetic_to_enu


# DSM I/O and scoring


def _write_height_raster(path: Path, origin_lon: float, origin_lat: float) -> None:
    import rasterio
    from rasterio.transform import from_origin

    height = np.full((11, 11), 12.0, dtype=np.float32)
    height[0, 0] = -9999.0
    transform = from_origin(origin_lon - 0.0011, origin_lat + 0.0011, 0.0002, 0.0002)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=11,
        width=11,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(height, 1)


def _origin(lon: float, lat: float) -> torch.Tensor:
    return torch.tensor([lon, lat, 0.0], dtype=torch.float64)


def test_dsm_sampling_offset_subsample_and_all_cells(tmp_path: Path) -> None:
    raster = tmp_path / "heights.tif"
    longitude, latitude = -77.01, 38.87
    _write_height_raster(raster, longitude, latitude)
    origin = _origin(longitude, latitude)
    common = dict(
        height_min=-50.0,
        height_max=80.0,
        vertical_jitter_m=0.0,
        seed=7,
    )
    offset = dsm_seed_points(
        raster,
        origin,
        40.0,
        40.0,
        height_offset=5.0,
        count=3,
        all_cells=False,
        **common,
    )
    assert offset.shape == (3, 3)
    again = dsm_seed_points(
        raster,
        origin,
        40.0,
        40.0,
        height_offset=5.0,
        count=3,
        all_cells=False,
        **common,
    )
    assert torch.equal(offset, again)
    geodetic = enu_to_geodetic(offset.double(), origin)
    assert torch.allclose(
        geodetic[:, 2], torch.full((3,), 17.0, dtype=torch.float64), atol=1e-4
    )

    every = dsm_seed_points(
        raster,
        origin,
        40.0,
        40.0,
        height_offset=0.0,
        count=3,
        all_cells=True,
        **common,
    )
    assert every.shape[0] > 3
    full_height = enu_to_geodetic(every.double(), origin)[:, 2]
    assert torch.allclose(
        full_height, torch.full((every.shape[0],), 12.0, dtype=torch.float64), atol=1e-4
    )


def test_height_mae_matches_a_cell_and_drops_nodata_and_outside() -> None:
    grid = LonLatHeightGrid(
        torch.tensor([[10.0, 20.0], [30.0, 40.0]]),
        torch.tensor([[1.0, 0.0], [1.0, 1.0]]),
        lon_first=-77.056,
        lon_last=-77.055,
        lat_first=38.872,
        lat_last=38.871,
    )
    origin = torch.tensor([-77.0555, 38.8715, 0.0], dtype=torch.float64)
    known = geodetic_to_enu(
        torch.tensor([[-77.056, 38.872, 15.0]], dtype=torch.float64), origin
    )
    blended = geodetic_to_enu(
        torch.tensor([[-77.0555, 38.872, 15.0]], dtype=torch.float64), origin
    )
    outside = geodetic_to_enu(
        torch.tensor([[-70.0, 30.0, 15.0]], dtype=torch.float64), origin
    )
    assert float(height_mae(known, origin, grid)) == pytest.approx(5.0, abs=1e-3)
    # The midpoint blends the nodata neighbour, so it does not change the mean.
    assert float(
        height_mae(torch.cat((known, blended)), origin, grid)
    ) == pytest.approx(5.0, abs=1e-3)
    assert float(height_mae(blended, origin, grid)) == 0.0
    assert float(height_mae(outside, origin, grid)) == 0.0

    means = known.clone().requires_grad_(True)
    loss = height_mae(means, origin, grid)
    loss.backward()
    assert means.grad is not None
    assert float(means.grad.abs().sum()) > 0.0


def test_load_height_grid_reads_the_cell_under_the_origin(tmp_path: Path) -> None:
    raster = tmp_path / "heights.tif"
    longitude, latitude = -77.01, 38.87
    _write_height_raster(raster, longitude, latitude)
    origin = _origin(longitude, latitude)
    grid = load_height_grid(raster, origin, 40.0, 40.0, height_offset=5.0)
    means = torch.zeros((1, 3), dtype=torch.float64)
    means[0, 2] = 17.0
    assert float(height_mae(means, origin, grid)) == pytest.approx(0.0, abs=1e-2)
    outside = torch.tensor([[1.0e6, 1.0e6, 17.0]], dtype=torch.float64)
    assert float(height_mae(outside, origin, grid)) == 0.0


def test_cop30_tiles_and_stubbed_geoid_shift(tmp_path: Path) -> None:
    one = cop30_tile_names(-77.06, -77.01, 38.86, 38.90)
    assert one == ["Copernicus_DSM_COG_10_N38_00_W078_00_DEM"]
    crossed = cop30_tile_names(-77.2, -76.8, 38.86, 38.90)
    assert "Copernicus_DSM_COG_10_N38_00_W078_00_DEM" in crossed
    assert "Copernicus_DSM_COG_10_N38_00_W077_00_DEM" in crossed

    def download(url: str, destination: Path) -> None:
        import rasterio
        from rasterio.transform import from_origin

        values = np.full((100, 100), 100.0, dtype=np.float32)
        transform = from_origin(-77.2, 39.0, 0.002, 0.002)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            destination,
            "w",
            driver="GTiff",
            height=100,
            width=100,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
        ) as dst:
            dst.write(values, 1)

    def shift(longitude, latitude, orthometric):
        return np.asarray(orthometric, dtype=np.float64) + 30.0

    origin = _origin(-77.05, 38.87)
    mosaic = fetch_cop30_hae(
        origin,
        500.0,
        500.0,
        tmp_path / "cache",
        download=download,
        shift=shift,
    )
    import rasterio

    with rasterio.open(mosaic) as source:
        data = source.read(1)
    assert np.nanmax(data) == pytest.approx(130.0)
    assert mosaic.name == "cop30_hae.tif"

    def broken(longitude, latitude, orthometric):
        raise RuntimeError("missing geoid")

    failed = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="missing geoid"):
        fetch_cop30_hae(
            origin,
            500.0,
            500.0,
            failed,
            download=download,
            shift=broken,
        )
    assert not (failed / "cop30_hae.tif").exists()


def test_flat_layer_surfaces_and_hand_computed_scores(monkeypatch) -> None:
    from gsplat.cuda._torch_impl import _rasterize_to_pixels_3dgs_median_depth

    monkeypatch.setattr(
        "gsplat.cuda._wrapper.rasterize_to_pixels_3dgs_median_depth",
        _rasterize_to_pixels_3dgs_median_depth,
    )
    axis = (torch.arange(9) - 4) * 2.0
    east = axis.view(1, -1).expand(9, 9).contiguous()
    north = axis.flip(0).view(-1, 1).expand(9, 9).contiguous()
    means = torch.tensor([[0.0, 0.0, 12.0]])
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    scales = torch.tensor([[3.0, 3.0, 0.3]])
    opacities = torch.tensor([0.95])
    crossing = topdown_crossing(
        means,
        quats,
        scales,
        opacities,
        east,
        north,
        z_min=0.0,
        z_max=30.0,
        z_step=0.5,
    )
    nadir = nadir_median(means, quats, scales, opacities, east, north)
    assert abs(float(crossing[4, 4]) - 12.0) < 1.0
    assert abs(float(nadir[4, 4]) - 12.0) < 1.0

    predicted = np.array([[10.0, 11.0], [12.0, np.nan]])
    lidar = np.array([[10.0, 10.0], [10.0, 10.0]])
    scores = dsm_metrics(
        predicted,
        lidar,
        np.isfinite(predicted),
        np.ones_like(lidar, dtype=bool),
    )
    assert scores["rmse"] == pytest.approx(math.sqrt(5.0 / 3.0))
    assert scores["mae"] == pytest.approx(1.0)
    assert scores["completeness"] == pytest.approx(1.0 / 3.0)
    assert scores["coverage"] == pytest.approx(0.75)


@pytest.mark.parametrize("rpc", [False, True])
def test_multi_view_mean_reads_nhwc_depth_and_alpha(monkeypatch, rpc):
    image = torch.zeros(3, 5, 3)
    alpha = torch.zeros(1, 3, 5, 1)
    alpha[:, 1, 2] = 1.0
    alpha[:, 1, 3] = 1.0
    depth = torch.full_like(alpha, 8.0)
    depth[:, 1, 3] = torch.nan
    monkeypatch.setattr(
        "gsplat.rendering.wrapping_rasterization",
        lambda *args, **kwargs: (image[None], alpha, {"mean_depth": depth}),
    )
    viewmat = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))
    viewmat[2, 3] = 10.0
    rays = torch.tensor([0.0, 0.0, 10.0, 0.0, 0.0, -1.0]).expand(3, 5, 6)
    view = {
        "image": image,
        "rpc": object() if rpc else None,
        "rays": rays if rpc else None,
        "viewmat": viewmat,
        "K": torch.tensor([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]),
    }
    north, east = torch.meshgrid(
        torch.arange(1.0, -2.0, -1.0), torch.arange(-2.0, 3.0), indexing="ij"
    )
    heights = multi_view_mean(
        torch.zeros(1, 3),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        torch.ones(1, 3),
        torch.ones(1),
        torch.ones(1, 3),
        [view],
        _origin(0.0, 0.0),
        east,
        north,
    )
    assert heights.shape == east.shape
    assert torch.isfinite(heights).sum() == 1
    assert heights[1, 2].item() == pytest.approx(2.0, abs=1e-5)


def test_comparison_png_follows_the_save_figure_flag(tmp_path: Path) -> None:
    from score_satellite_dsm import write_surface_report

    lidar = np.array([[1.0, 2.0], [3.0, 4.0]])
    predicted = lidar + 0.2
    profile = {
        "driver": "GTiff",
        "height": 2,
        "width": 2,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": [0.001, 0.0, 0.0, 0.0, -0.001, 1.0],
    }
    quiet = tmp_path / "quiet"
    quiet_scores = write_surface_report(
        quiet,
        "nadir",
        predicted,
        lidar,
        np.ones_like(lidar, dtype=bool),
        profile,
        save_figure=False,
        threshold=1.0,
    )
    assert (quiet / "nadir.tif").is_file()
    assert not (quiet / "nadir.png").exists()
    shown = tmp_path / "shown"
    shown_scores = write_surface_report(
        shown,
        "nadir",
        predicted,
        lidar,
        np.ones_like(lidar, dtype=bool),
        profile,
        save_figure=True,
        threshold=1.0,
    )
    assert (shown / "nadir.png").is_file()
    assert shown_scores == quiet_scores
    assert quiet_scores["raw"]["rmse"] == pytest.approx(0.2)
    assert quiet_scores["debiased"]["rmse"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "surfaces",
    [["multi_view_mean"], ["nadir"], ["topdown_crossing", "nadir"]],
)
def test_score_requires_cuda_before_loading_checkpoint(monkeypatch, surfaces):
    from score_satellite_dsm import build_parser, score_checkpoint

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = build_parser().parse_args(
        ["--ckpt", "missing.pt", "--lidar", "missing.tif", "--surfaces", *surfaces]
    )
    with pytest.raises(RuntimeError, match="require CUDA"):
        score_checkpoint(args)


def test_score_topdown_crossing_on_cpu(tmp_path, monkeypatch):
    from score_satellite_dsm import build_parser, score_checkpoint

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "splats": {
                "means": torch.tensor([[0.0, 0.0, 12.0]]),
                "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                "scales": torch.tensor([[30.0, 30.0, 10.0]]).log(),
                "opacities": torch.logit(torch.tensor([0.95])),
            }
        },
        checkpoint,
    )
    (tmp_path / "scene.json").write_text(
        json.dumps(
            dict(
                origin_lon=-77.01,
                origin_lat=38.87,
                origin_alt=0.0,
                east_m=40.0,
                north_m=40.0,
                height_min=0.0,
                height_max=30.0,
            )
        )
    )
    lidar = tmp_path / "lidar.tif"
    _write_height_raster(lidar, -77.01, 38.87)
    args = build_parser().parse_args(
        [
            "--ckpt",
            str(checkpoint),
            "--lidar",
            str(lidar),
            "--surfaces",
            "topdown_crossing",
        ]
    )
    reports = score_checkpoint(args)
    assert set(reports) == {"topdown_crossing"}
    assert (tmp_path / "dsm" / "topdown_crossing.tif").is_file()
    assert json.loads((tmp_path / "dsm" / "metrics.json").read_text()) == reports
