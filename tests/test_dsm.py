# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Height rasters, DSM generation, export, and scoring."""

from pathlib import Path

import numpy as np
import pytest
import torch

from gsplat.dsm import LonLatHeightGrid, dsm_seed_points, height_mae, load_height_grid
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
