# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider-independent imagery, bundle adjustment, initialization, and LAS inputs."""

from pathlib import Path
import struct

import numpy as np
import pytest
import torch

from gsplat.las_points import las_seed_points

WGS84 = (
    'GEOGCS["WGS 84",'
    'DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
    'PRIMEM["Greenwich",0],'
    'UNIT["degree",0.0174532925199433],'
    'AXIS["Lon",EAST],AXIS["Lat",NORTH]]'
)

GEOID18 = (
    'COMPD_CS["sample + NAVD88 height - Geoid18 (Meters)",'
    + WGS84
    + ","
    + 'VERT_CS["NAVD88 height - Geoid18 (Meters)",'
    'VERT_DATUM["North American Vertical Datum 1988",2005],'
    'UNIT["metre",1],AXIS["Up",UP]]]'
)


# LAS inputs


def _write_las(
    path: Path,
    points: np.ndarray,
    classes: np.ndarray,
    *,
    wkt: str = WGS84,
    withheld: np.ndarray | None = None,
) -> None:
    """LAS 1.4 point format 6. ``points`` are longitude, latitude, height."""

    points = np.asarray(points, dtype=np.float64)
    classes = np.asarray(classes, dtype=np.uint8)
    withheld = (
        np.zeros(len(points), dtype=bool)
        if withheld is None
        else np.asarray(withheld, dtype=bool)
    )
    scale = np.array([1e-7, 1e-7, 0.001])
    stored = np.rint(points / scale).astype("<i4")
    records = np.zeros((len(points), 30), dtype=np.uint8)
    records[:, 0:12] = stored.view(np.uint8).reshape(len(points), 12)
    records[:, 16] = classes
    records[withheld, 15] = 0x04
    wkt_bytes = wkt.encode("ascii") + b"\x00"
    header = bytearray(375)
    header[0:4] = b"LASF"
    header[24] = 1
    header[25] = 4
    struct.pack_into("<H", header, 94, 375)
    point_offset = 375 + 54 + len(wkt_bytes)
    struct.pack_into("<I", header, 96, point_offset)
    struct.pack_into("<I", header, 100, 1)
    header[104] = 6
    struct.pack_into("<H", header, 105, 30)
    struct.pack_into("<Q", header, 247, len(points))
    struct.pack_into("<3d", header, 131, *scale.tolist())
    maximum = points.max(axis=0)
    minimum = points.min(axis=0)
    struct.pack_into(
        "<6d",
        header,
        179,
        maximum[0],
        minimum[0],
        maximum[1],
        minimum[1],
        maximum[2],
        minimum[2],
    )
    vlr = struct.pack("<H16sHH32s", 0, b"LASF_Projection", 2112, len(wkt_bytes), b"")
    path.write_bytes(bytes(header) + vlr + wkt_bytes + records.tobytes())


def test_box_keeps_real_returns_and_drops_noise_and_withheld(tmp_path: Path):
    _write_las(
        tmp_path / "tile.las",
        np.array(
            [
                [0.0, 0.0, 10.0],
                [1.0, 0.0, 10.0],
                [0.0, 0.0, 4.0],
                [0.001, 0.0, 12.0],
            ]
        ),
        np.array([2, 2, 7, 2], dtype=np.uint8),
        withheld=np.array([False, False, False, False]),
    )
    _write_las(
        tmp_path / "held.las",
        np.array([[0.0, 0.0, 3.0]]),
        np.array([2], dtype=np.uint8),
        withheld=np.array([True]),
    )
    points = las_seed_points(tmp_path, torch.tensor([0.0, 0.0, 0.0]), 20_000, 20_000)
    assert points.shape == (2, 3)
    height = points[:, 2]
    assert torch.any(torch.isclose(height, torch.tensor(10.0), atol=0.01))
    assert torch.any(torch.isclose(height, torch.tensor(12.0), atol=0.01))


def test_uniform_subset_repeats_for_the_same_seed(tmp_path: Path):
    longitude = np.linspace(-0.01, 0.01, 20)
    points = np.stack((longitude, np.zeros(20), np.full(20, 8.0)), axis=1)
    _write_las(tmp_path / "many.las", points, np.full(20, 2, dtype=np.uint8))
    origin = torch.tensor([0.0, 0.0, 0.0])
    first = las_seed_points(tmp_path, origin, 20_000, 20_000, count=5, seed=3)
    second = las_seed_points(tmp_path, origin, 20_000, 20_000, count=5, seed=3)
    assert first.shape == (5, 3)
    assert torch.equal(first, second)


def test_count_above_the_tile_returns_every_point(tmp_path: Path):
    _write_las(
        tmp_path / "two.las",
        np.array([[0.0, 0.0, 1.0], [0.001, 0.0, 2.0]]),
        np.array([2, 2], dtype=np.uint8),
    )
    points = las_seed_points(
        tmp_path, torch.tensor([0.0, 0.0, 0.0]), 20_000, 20_000, count=10, seed=1
    )
    assert points.shape == (2, 3)


def test_geoid18_without_the_grid_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _write_las(
        tmp_path / "ortho.las",
        np.array([[0.0, 0.0, 5.0]]),
        np.array([2], dtype=np.uint8),
        wkt=GEOID18,
    )
    monkeypatch.setattr("gsplat.las_points._find_grid", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="us_noaa_g2018u0.tif"):
        las_seed_points(tmp_path, torch.tensor([0.0, 0.0, 0.0]), 20_000, 20_000)
