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

"""LAS point seeds for a metric ENU scene box.

Tiles are LAS 1.4 point formats 6 through 10. The file's WKT supplies the
horizontal CRS and, when present, the vertical datum. Points are clipped to
the same east/north rectangle the trainer uses. This is not a surface raster
and it is not the spinning-lidar sensor model.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor

from .dsm import scene_lonlat_bounds
from .rpc import geodetic_to_enu

# ASPRS low noise (7) and high noise (18). Withheld is a classification flag.
NOISE_CLASSES = frozenset({7, 18})
WITHHELD_FLAG = 0x04
GEOID18_GRID = "us_noaa_g2018u0.tif"
_CHUNK = 1_000_000
# Header rejection uses the longitude/latitude rectangle, which is slightly
# larger than the ENU box, plus this pad so a tile on the edge is not skipped.
_HEADER_PAD_M = 50.0


@dataclass(frozen=True)
class _Tile:
    path: Path
    count: int
    point_offset: int
    record_length: int
    scale: np.ndarray
    offset: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    wkt: str


def las_seed_points(
    directory: str | Path,
    origin: Float[Tensor, "3"],
    east_m: float,
    north_m: float,
    *,
    count: int = 0,
    seed: int = 42,
) -> Float[Tensor, "N 3"]:
    """ENU seeds from LAS returns inside the scene box.

    ``count`` 0 keeps every return in the box. A positive ``count`` draws a
    uniform subset of that size, each return equally likely, using ``seed``.
    Fewer returns than ``count`` returns all of them. Classes 7 and 18 and
    withheld points are dropped. An ellipsoidal file passes its heights
    through. NAVD88 GEOID18 is shifted with ``us_noaa_g2018u0.tif``.
    """

    if east_m <= 0 or north_m <= 0:
        raise ValueError("The scene box needs positive ground extents")
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    root = Path(directory).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"No LAS directory at {root}")
    tiles = _tiles(root)
    if not tiles:
        laz = list(root.rglob("*.laz"))
        extra = " Compressed .laz tiles are not read." if laz else ""
        raise FileNotFoundError(f"No LAS tiles in {root}.{extra}")
    lon_min, lon_max, lat_min, lat_max = scene_lonlat_bounds(origin, east_m, north_m)
    anchor = origin.detach().double().cpu()
    pieces: list[np.ndarray] = []
    chosen: np.ndarray | None = None
    filled = 0
    seen = 0
    rng = np.random.default_rng(int(seed))
    used = 0
    for tile in tiles:
        horizontal, vertical = _crs_parts(tile.wkt)
        to_xy, to_lonlat = _horizontal_transforms(horizontal)
        if not _header_meets_box(
            tile, to_xy, horizontal, lon_min, lon_max, lat_min, lat_max
        ):
            continue
        used += 1
        for chunk in _chunks(tile):
            if chunk.size == 0:
                continue
            geodetic = _geodetic(chunk, to_lonlat, vertical, tile.wkt)
            enu = geodetic_to_enu(
                torch.tensor(geodetic, dtype=torch.float64), anchor
            )
            inside = (enu[:, 0].abs() <= float(east_m)) & (
                enu[:, 1].abs() <= float(north_m)
            )
            kept = enu[inside].numpy()
            if kept.size == 0:
                continue
            if count == 0:
                pieces.append(kept)
                continue
            chosen, filled, seen = _reservoir(chosen, filled, seen, kept, count, rng)
    if used == 0:
        raise ValueError(f"No LAS tile meets the scene box in {root}")
    if count == 0:
        if not pieces:
            raise ValueError(
                f"LAS tiles in {root} have no returns inside the scene box"
            )
        stacked = np.concatenate(pieces, axis=0)
    else:
        if chosen is None or filled == 0:
            raise ValueError(
                f"LAS tiles in {root} have no returns inside the scene box"
            )
        stacked = chosen[:filled]
    return torch.tensor(stacked, dtype=torch.float32)


def _tiles(root: Path) -> list[_Tile]:
    paths = sorted({*root.rglob("*.las"), *root.rglob("*.LAS")})
    return [_open_tile(path) for path in paths]


def _open_tile(path: Path) -> _Tile:
    with path.open("rb") as handle:
        header = handle.read(375)
        if len(header) < 227 or header[:4] != b"LASF":
            raise ValueError(f"{path} is not a LAS file")
        version = (header[24], header[25])
        point_format = header[104]
        record_length = struct.unpack_from("<H", header, 105)[0]
        if version != (1, 4) or not 6 <= point_format <= 10 or record_length < 30:
            raise ValueError(
                f"{path.name} is LAS {version[0]}.{version[1]} point format "
                f"{point_format}. Only LAS 1.4 formats 6 through 10 are read."
            )
        header_size = struct.unpack_from("<H", header, 94)[0]
        point_offset = struct.unpack_from("<I", header, 96)[0]
        n_vlr = struct.unpack_from("<I", header, 100)[0]
        legacy = struct.unpack_from("<I", header, 107)[0]
        extended = (
            struct.unpack_from("<Q", header, 247)[0] if len(header) >= 255 else 0
        )
        count = int(extended or legacy)
        scale = np.array(struct.unpack_from("<3d", header, 131), dtype=np.float64)
        offset = np.array(struct.unpack_from("<3d", header, 155), dtype=np.float64)
        # LAS stores max X, min X, max Y, min Y, max Z, min Z.
        bounds = struct.unpack_from("<6d", header, 179)
        wkt = _projection_wkt(handle, header_size, n_vlr)
    if count < 1:
        raise ValueError(f"{path.name} has no points")
    if not wkt:
        raise ValueError(f"{path.name} has no LASF_Projection WKT")
    return _Tile(
        path=path,
        count=count,
        point_offset=point_offset,
        record_length=record_length,
        scale=scale,
        offset=offset,
        minimum=np.array([bounds[1], bounds[3], bounds[5]], dtype=np.float64),
        maximum=np.array([bounds[0], bounds[2], bounds[4]], dtype=np.float64),
        wkt=wkt,
    )


def _projection_wkt(handle, header_size: int, n_vlr: int) -> str:
    """OGC WKT from LASF_Projection record 2112."""

    handle.seek(header_size)
    found = ""
    for _ in range(n_vlr):
        raw = handle.read(54)
        if len(raw) < 54:
            break
        _reserved, user, record_id, length, _description = struct.unpack(
            "<H16sHH32s", raw
        )
        payload = handle.read(length)
        user_name = user.split(b"\x00", 1)[0]
        if user_name == b"LASF_Projection" and record_id == 2112:
            found = payload.split(b"\x00", 1)[0].decode("utf-8", "replace")
    return found


def _crs_parts(wkt: str):
    from pyproj import CRS

    crs = CRS.from_wkt(wkt)
    if crs.is_compound:
        horizontal, vertical = crs.sub_crs_list
        return horizontal, vertical
    return crs, None


def _horizontal_transforms(horizontal):
    from pyproj import Transformer

    to_lonlat = Transformer.from_crs(horizontal, "EPSG:4326", always_xy=True)
    to_xy = Transformer.from_crs("EPSG:4326", horizontal, always_xy=True)
    return to_xy, to_lonlat


def _header_meets_box(
    tile: _Tile,
    to_xy,
    horizontal,
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
) -> bool:
    xs, ys = to_xy.transform(
        [lon_min, lon_max, lon_min, lon_max],
        [lat_min, lat_min, lat_max, lat_max],
    )
    # Projected tiles are in metres. A geographic tile stores degrees, so the
    # same pad would be fifty degrees and would not reject anything.
    pad = 0.001 if horizontal.is_geographic else _HEADER_PAD_M
    return not (
        tile.maximum[0] < min(xs) - pad
        or tile.minimum[0] > max(xs) + pad
        or tile.maximum[1] < min(ys) - pad
        or tile.minimum[1] > max(ys) + pad
    )


def _chunks(tile: _Tile):
    record = tile.record_length
    with tile.path.open("rb") as handle:
        handle.seek(tile.point_offset)
        remaining = tile.count
        while remaining:
            take = min(_CHUNK, remaining)
            raw = np.fromfile(handle, dtype=np.uint8, count=take * record)
            if raw.size != take * record:
                raise ValueError(f"{tile.path.name} ended before {tile.count} points")
            table = raw.reshape(take, record)
            # Formats 6-10 share the first 30 bytes: XYZ int32, then flags, then class.
            xyz = np.frombuffer(np.ascontiguousarray(table[:, 0:12]), dtype="<i4")
            xyz = xyz.reshape(-1, 3).astype(np.float64) * tile.scale + tile.offset
            classification = table[:, 16]
            withheld = (table[:, 15] & WITHHELD_FLAG) != 0
            keep = ~withheld & ~np.isin(classification, list(NOISE_CLASSES))
            yield xyz[keep]
            remaining -= take


def _geodetic(xyz: np.ndarray, to_lonlat, vertical, wkt: str) -> np.ndarray:
    if xyz.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    longitude, latitude = to_lonlat.transform(xyz[:, 0], xyz[:, 1])
    height = _ellipsoidal_height(vertical, wkt, longitude, latitude, xyz[:, 2])
    return np.stack(
        (
            np.asarray(longitude, dtype=np.float64),
            np.asarray(latitude, dtype=np.float64),
            np.asarray(height, dtype=np.float64),
        ),
        axis=-1,
    )


def _ellipsoidal_height(
    vertical, wkt: str, longitude, latitude, orthometric
) -> np.ndarray:
    """Shift an orthometric height to ellipsoidal metres. Ellipsoidal input passes through."""

    if vertical is None or _is_ellipsoidal(vertical):
        return np.asarray(orthometric, dtype=np.float64)
    name = f"{vertical.name} {wkt}".lower()
    if "geoid18" in name or "geoid 18" in name:
        grid = _find_grid(GEOID18_GRID)
        if grid is None:
            raise FileNotFoundError(
                "NAVD88 GEOID18 heights need the PROJ grid "
                f"{GEOID18_GRID} on the PROJ data path."
            )
        return _apply_geoid18(grid, longitude, latitude, orthometric)
    raise ValueError(
        f"Vertical datum {vertical.name!r} has no ellipsoidal-height shift. "
        "An ellipsoidal LAS file, or NAVD88 GEOID18, can be read."
    )


def _is_ellipsoidal(vertical) -> bool:
    name = (vertical.name or "").lower()
    return "ellipsoidal" in name or "ellipsoid" in name


def _find_grid(name: str) -> Path | None:
    from pyproj import datadir

    candidates = [Path(datadir.get_data_dir()) / name]
    for key in ("PROJ_DATA", "PROJ_LIB"):
        raw = os.environ.get(key)
        if not raw:
            continue
        for part in raw.split(os.pathsep):
            candidates.append(Path(part) / name)
    for path in candidates:
        if path.is_file():
            return path
    return None


def _apply_geoid18(grid: Path, longitude, latitude, orthometric) -> np.ndarray:
    """Add the GEOID18 undulation. Ellipsoidal height is orthometric height plus N."""

    from pyproj import Transformer

    pipeline = (
        "+proj=pipeline "
        "+step +proj=unitconvert +xy_in=deg +xy_out=rad "
        f"+step +proj=vgridshift +grids={grid} +multiplier=1 "
        "+step +proj=unitconvert +xy_in=rad +xy_out=deg"
    )
    transformer = Transformer.from_pipeline(pipeline)
    _lon, _lat, height = transformer.transform(longitude, latitude, orthometric)
    return np.asarray(height, dtype=np.float64)


def _reservoir(
    chosen: np.ndarray | None,
    filled: int,
    seen: int,
    points: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, int]:
    """Algorithm R. ``seen`` is how many in-box returns have already been considered."""

    if chosen is None:
        chosen = np.empty((count, 3), dtype=np.float64)
    if filled < count:
        need = count - filled
        take = min(need, points.shape[0])
        chosen[filled : filled + take] = points[:take]
        filled += take
        seen += take
        points = points[take:]
    if points.shape[0] == 0:
        return chosen, filled, seen
    position = np.arange(seen + 1, seen + points.shape[0] + 1)
    slots = rng.integers(0, position)
    replace = slots < count
    chosen[slots[replace]] = points[replace]
    return chosen, filled, seen + points.shape[0]
