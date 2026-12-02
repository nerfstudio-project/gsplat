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

"""Height rasters for satellite initialization, the training height loss, and DSM scoring.

A georeferenced single-band raster is sampled by transforming the scene's
longitude and latitude into the raster CRS. There is no horizontal alignment
search. Copernicus GLO-30 is an optional initializer: its public 30 m COGs are
EGM2008 orthometric heights and are shifted to WGS84 ellipsoidal height before
use. The three scored surfaces follow rpcgs_min's per-view mean depth
(``multi_view_mean``) and the wrapping occupancy crossing previously called a
vacancy mesh (``topdown_crossing``), plus a nadir median through the wrapping
compositor.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable
from urllib.request import urlretrieve

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from .rpc import enu_to_geodetic, geodetic_to_enu

COP30_BUCKET = "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com"
COMPLETENESS_M = 1.0


def scene_lonlat_bounds(
    origin: Float[Tensor, "3"], east_m: float, north_m: float
) -> tuple[float, float, float, float]:
    """Longitude and latitude extent of the metric ENU scene rectangle.

    Returns ``(lon_min, lon_max, lat_min, lat_max)`` in degrees. The rectangle
    is sampled along its boundary because longitude and latitude are not linear
    in east and north.
    """

    if east_m <= 0 or north_m <= 0:
        raise ValueError("The scene box extents must be positive")
    steps = 9
    edge = torch.linspace(-1.0, 1.0, steps, dtype=torch.float64)
    ones = torch.ones(steps, dtype=torch.float64)
    east = torch.cat((edge, edge, -ones, ones)) * float(east_m)
    north = torch.cat((-ones, ones, edge, edge)) * float(north_m)
    enu = torch.stack((east, north, torch.zeros_like(east)), dim=-1)
    geodetic = enu_to_geodetic(enu, origin.detach().double().cpu())
    longitude = geodetic[:, 0]
    latitude = geodetic[:, 1]
    return (
        float(longitude.min()),
        float(longitude.max()),
        float(latitude.min()),
        float(latitude.max()),
    )


class LonLatHeightGrid:
    """DSM heights on a regular longitude/latitude grid.

    Training converts each Gaussian from local ENU to WGS84 and bilinearly
    reads the surface height. A sample that blends a nodata neighbour, or that
    falls outside the grid, is left out of the loss.
    """

    def __init__(
        self,
        heights: Tensor,
        valid: Tensor,
        *,
        lon_first: float,
        lon_last: float,
        lat_first: float,
        lat_last: float,
    ) -> None:
        if heights.ndim != 2 or valid.shape != heights.shape:
            raise ValueError("DSM height grid and validity mask must be [H, W]")
        if lon_first == lon_last or lat_first == lat_last:
            raise ValueError("DSM height grid has zero geographic extent")
        self.heights = heights.float()
        self.valid = valid.float()
        self.lon_first = float(lon_first)
        self.lon_last = float(lon_last)
        self.lat_first = float(lat_first)
        self.lat_last = float(lat_last)

    def to(self, device: torch.device | str) -> "LonLatHeightGrid":
        self.heights = self.heights.to(device)
        self.valid = self.valid.to(device)
        return self

    def sample(self, longitude: Tensor, latitude: Tensor) -> tuple[Tensor, Tensor]:
        """Return bilinear heights and a boolean mask of fully valid samples."""

        if longitude.shape != latitude.shape:
            raise ValueError("longitude and latitude must have the same shape")
        height, width = self.heights.shape
        x = (longitude - self.lon_first) / (self.lon_last - self.lon_first)
        y = (latitude - self.lat_first) / (self.lat_last - self.lat_first)
        # align_corners=True maps -1 and 1 to the centers of the corner pixels.
        x = x * 2.0 - 1.0
        y = y * 2.0 - 1.0
        grid = torch.stack((x, y), dim=-1).reshape(1, 1, -1, 2)
        sampled = F.grid_sample(
            self.heights.view(1, 1, height, width),
            grid.to(dtype=self.heights.dtype),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).reshape(longitude.shape)
        coverage = F.grid_sample(
            self.valid.view(1, 1, height, width),
            grid.to(dtype=self.valid.dtype),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).reshape(longitude.shape)
        inside = (x.abs() <= 1.0) & (y.abs() <= 1.0)
        return sampled, inside & (coverage > 0.999)


def height_mae(
    means: Float[Tensor, "N 3"],
    origin: Float[Tensor, "3"],
    grid: LonLatHeightGrid,
) -> Tensor:
    """Mean |ellipsoidal height − raster| in metres for centres on the grid.

    Centres outside the grid, or on a cell that touches nodata, contribute
    nothing. An empty valid set returns zero.
    """

    longitude, latitude, altitude = enu_to_geodetic(means, origin).unbind(-1)
    sampled, valid = grid.sample(longitude, latitude)
    if not bool(valid.any()):
        return means.new_zeros(())
    return (altitude - sampled).abs()[valid].mean()


def load_height_grid(
    path: str | Path,
    origin: Float[Tensor, "3"],
    east_m: float,
    north_m: float,
    *,
    height_offset: float = 0.0,
    pad_fraction: float = 0.02,
    max_side: int = 2048,
) -> LonLatHeightGrid:
    """Reproject one single-band GeoTIFF onto a lon/lat grid over the scene box.

    ``height_offset`` is metres added to stored heights. Use 0 when the file is
    already ellipsoidal. The grid is padded by ``pad_fraction`` of the box and
    capped at ``max_side`` pixels on each side.
    """

    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject, transform_bounds

    lon_min, lon_max, lat_min, lat_max = scene_lonlat_bounds(origin, east_m, north_m)
    dsm_path = Path(path).expanduser().resolve()
    if not dsm_path.is_file():
        raise FileNotFoundError(f"Height raster does not exist: {dsm_path}")
    if lon_min >= lon_max or lat_min >= lat_max:
        raise ValueError("Scene longitude/latitude bounds are empty")

    lon_pad = (lon_max - lon_min) * pad_fraction
    lat_pad = (lat_max - lat_min) * pad_fraction
    west = lon_min - lon_pad
    east = lon_max + lon_pad
    south = lat_min - lat_pad
    north = lat_max + lat_pad

    with rasterio.open(dsm_path) as source:
        if source.crs is None:
            raise ValueError(f"Height raster has no CRS: {dsm_path}")
        if source.count < 1:
            raise ValueError(f"Height raster has no bands: {dsm_path}")
        src_west, src_south, src_east, src_north = transform_bounds(
            source.crs, CRS.from_epsg(4326), *source.bounds, densify_pts=21
        )
        pixel_lon = max((src_east - src_west) / max(source.width, 1), 1e-12)
        pixel_lat = max((src_north - src_south) / max(source.height, 1), 1e-12)
        width = int(np.ceil((east - west) / pixel_lon))
        height = int(np.ceil((north - south) / pixel_lat))
        width = min(max(width, 2), max_side)
        height = min(max(height, 2), max_side)
        transform = from_bounds(west, south, east, north, width, height)
        destination = np.full((height, width), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(source, 1),
            destination=destination,
            src_transform=source.transform,
            src_crs=source.crs,
            dst_transform=transform,
            dst_crs=CRS.from_epsg(4326),
            resampling=Resampling.bilinear,
            src_nodata=source.nodata,
            dst_nodata=np.nan,
        )

    valid = np.isfinite(destination)
    if not np.any(valid):
        raise ValueError(f"Height raster has no valid cells over the scene: {dsm_path}")
    destination = np.where(valid, destination + float(height_offset), 0.0)
    pixel_w = (east - west) / width
    pixel_h = (north - south) / height
    return LonLatHeightGrid(
        torch.from_numpy(destination.astype(np.float32)),
        torch.from_numpy(valid.astype(np.float32)),
        lon_first=west + 0.5 * pixel_w,
        lon_last=east - 0.5 * pixel_w,
        lat_first=north - 0.5 * pixel_h,
        lat_last=south + 0.5 * pixel_h,
    )


def dsm_pixels_in_bounds(
    path: str | Path,
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    *,
    height_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Valid raster cells whose centres lie inside a longitude/latitude box.

    ``height_offset`` is added to the stored heights before they are returned.
    Nodata cells are omitted. A raster that only covers part of the box
    contributes the cells it has.
    """

    import rasterio
    from rasterio.crs import CRS
    from rasterio.warp import transform as transform_coordinates

    dsm_path = Path(path).expanduser().resolve()
    if not dsm_path.is_file():
        raise FileNotFoundError(f"Height raster does not exist: {dsm_path}")
    if lon_min >= lon_max or lat_min >= lat_max:
        raise ValueError("The longitude/latitude box is empty")
    with rasterio.open(dsm_path) as source:
        if source.crs is None:
            raise ValueError(f"Height raster has no CRS: {dsm_path}")
        if source.count < 1:
            raise ValueError(f"Height raster has no bands: {dsm_path}")
        corner_x, corner_y = transform_coordinates(
            CRS.from_epsg(4326),
            source.crs,
            [lon_min, lon_max, lon_min, lon_max],
            [lat_min, lat_min, lat_max, lat_max],
        )
        corner_col, corner_row = _apply_affine(~source.transform, corner_x, corner_y)
        col0 = max(0, int(np.floor(np.min(corner_col))) - 1)
        col1 = min(source.width, int(np.ceil(np.max(corner_col))) + 2)
        row0 = max(0, int(np.floor(np.min(corner_row))) - 1)
        row1 = min(source.height, int(np.ceil(np.max(corner_row))) + 2)
        if col0 >= col1 or row0 >= row1:
            raise ValueError(f"Height raster does not meet the scene box: {dsm_path}")
        window = rasterio.windows.Window(col0, row0, col1 - col0, row1 - row0)
        data = source.read(1, window=window).astype(np.float64)
        valid = _valid_heights(data, source.nodata)
        rows, cols = np.nonzero(valid)
        if rows.size == 0:
            raise ValueError(
                f"Height raster has no valid cells in the scene box: {dsm_path}"
            )
        center_col = cols.astype(np.float64) + col0 + 0.5
        center_row = rows.astype(np.float64) + row0 + 0.5
        center_x, center_y = _apply_affine(source.transform, center_col, center_row)
        longitude, latitude = transform_coordinates(
            source.crs,
            CRS.from_epsg(4326),
            np.asarray(center_x).tolist(),
            np.asarray(center_y).tolist(),
        )
        longitude = np.asarray(longitude, dtype=np.float64)
        latitude = np.asarray(latitude, dtype=np.float64)
        heights = data[rows, cols] + float(height_offset)
        inside = (
            (longitude >= lon_min)
            & (longitude <= lon_max)
            & (latitude >= lat_min)
            & (latitude <= lat_max)
            & np.isfinite(heights)
        )
        if not np.any(inside):
            raise ValueError(
                f"Height raster cells fall outside the scene box: {dsm_path}"
            )
        return longitude[inside], latitude[inside], heights[inside]


def dsm_seed_points(
    path: str | Path,
    origin: Float[Tensor, "3"],
    east_m: float,
    north_m: float,
    height_min: float,
    height_max: float,
    *,
    height_offset: float = 0.0,
    count: int = 16000,
    all_cells: bool = False,
    vertical_jitter_m: float = 1.0,
    seed: int = 42,
) -> Float[Tensor, "N 3"]:
    """ENU seeds from valid cells of a georeferenced height raster.

    ``all_cells`` keeps every valid cell inside the scene box. Otherwise the
    cells are subsampled to ``count``. Heights are shifted by ``height_offset``,
    jittered by ``vertical_jitter_m`` metres, and clamped to the ellipsoidal
    height bank before the conversion to metric ENU.
    """

    if count < 1:
        raise ValueError(f"count must be positive, got {count}")
    if height_min >= height_max:
        raise ValueError("The height bank is empty")
    lon_min, lon_max, lat_min, lat_max = scene_lonlat_bounds(origin, east_m, north_m)
    longitude, latitude, heights = dsm_pixels_in_bounds(
        path,
        lon_min,
        lon_max,
        lat_min,
        lat_max,
        height_offset=height_offset,
    )
    total = int(longitude.shape[0])
    if not all_cells and total > count:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        choice = torch.randperm(total, generator=generator)[:count].numpy()
        longitude = longitude[choice]
        latitude = latitude[choice]
        heights = heights[choice]
    geodetic = torch.tensor(
        np.stack((longitude, latitude, heights), axis=-1), dtype=torch.float64
    )
    if vertical_jitter_m:
        generator = torch.Generator()
        generator.manual_seed(int(seed) + 1)
        geodetic[:, 2] = geodetic[:, 2] + torch.randn(
            geodetic.shape[0], generator=generator
        ) * float(vertical_jitter_m)
    geodetic[:, 2] = geodetic[:, 2].clamp(float(height_min), float(height_max))
    return geodetic_to_enu(geodetic, origin.detach().double().cpu()).to(
        dtype=torch.float32
    )


def cop30_tile_names(
    lon_min: float, lon_max: float, lat_min: float, lat_max: float
) -> list[str]:
    """Public GLO-30 COG names covering a longitude/latitude box.

    Each name is the southwest corner of a 1 degree tile, for example
    ``Copernicus_DSM_COG_10_N38_00_W078_00_DEM``.
    """

    if lon_min >= lon_max or lat_min >= lat_max:
        raise ValueError("The longitude/latitude box is empty")
    names = []
    lat0 = math.floor(lat_min)
    lat1 = math.floor(lat_max - 1e-12)
    lon0 = math.floor(lon_min)
    lon1 = math.floor(lon_max - 1e-12)
    for lat in range(lat0, lat1 + 1):
        for lon in range(lon0, lon1 + 1):
            names.append(
                "Copernicus_DSM_COG_10_"
                f"{_axis_tag(lat, 'N', 'S', 2)}_00_"
                f"{_axis_tag(lon, 'E', 'W', 3)}_00_DEM"
            )
    return names


def cop30_tile_url(name: str) -> str:
    """HTTPS URL of one public Copernicus GLO-30 COG."""

    return f"{COP30_BUCKET}/{name}/{name}.tif"


def shift_egm2008_to_hae(
    longitude: np.ndarray, latitude: np.ndarray, orthometric: np.ndarray
) -> np.ndarray:
    """Convert EGM2008 orthometric metres to WGS84 ellipsoidal metres.

    Raises if the PROJ EGM2008 grid is missing. Orthometric heights are not
    returned in that case.
    """

    try:
        from pyproj import Transformer
    except ImportError as exc:
        raise ImportError(
            "pyproj is required to shift Copernicus heights to ellipsoidal height. "
            'Install it with pip install "gsplat[satellite]".'
        ) from exc
    try:
        transformer = Transformer.from_crs(
            "EPSG:4326+3855",
            "EPSG:4979",
            always_xy=True,
            only_best=True,
        )
        _lon, _lat, hae = transformer.transform(longitude, latitude, orthometric)
    except Exception as exc:
        raise RuntimeError(
            "The EGM2008 geoid grid is not available to PROJ, so Copernicus "
            "orthometric heights cannot be shifted to ellipsoidal height. "
            "Install that PROJ grid and retry. Training will not use the "
            "orthometric heights."
        ) from exc
    return np.asarray(hae, dtype=np.float64)


def fetch_cop30_hae(
    origin: Float[Tensor, "3"],
    east_m: float,
    north_m: float,
    cache_dir: str | Path,
    *,
    download: Callable[[str, Path], None] | None = None,
    shift: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> Path:
    """Download the GLO-30 tiles over the scene box and cache an HAE mosaic.

    The mosaic is ``cache_dir/cop30_hae.tif``. A later call reuses that file.
    ``download`` and ``shift`` replace the network fetch and the geoid shift
    in tests. The default shift refuses to continue when the geoid grid is
    missing.
    """

    import rasterio
    from rasterio.merge import merge
    from rasterio.transform import from_origin

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    mosaic_path = cache / "cop30_hae.tif"
    if mosaic_path.is_file():
        return mosaic_path
    lon_min, lon_max, lat_min, lat_max = scene_lonlat_bounds(origin, east_m, north_m)
    names = cop30_tile_names(lon_min, lon_max, lat_min, lat_max)
    fetch = download or _download_url
    convert = shift or shift_egm2008_to_hae
    shifted_paths = []
    for name in names:
        destination = cache / f"{name}.tif"
        if not destination.is_file():
            fetch(cop30_tile_url(name), destination)
        shifted_paths.append(
            _shift_raster(destination, cache / f"{name}_hae.tif", convert)
        )
    datasets = [rasterio.open(path) for path in shifted_paths]
    try:
        mosaic, transform = merge(
            datasets,
            bounds=(lon_min, lat_min, lon_max, lat_max),
            nodata=np.nan,
        )
    finally:
        for dataset in datasets:
            dataset.close()
    height = mosaic[0].astype(np.float32)
    if height.size == 0 or min(height.shape) == 0:
        raise ValueError("The Copernicus mosaic does not cover the scene box")
    profile = {
        "driver": "GTiff",
        "height": height.shape[0],
        "width": height.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": transform
        if transform is not None
        else from_origin(lon_min, lat_max, 1 / 3600, 1 / 3600),
        "nodata": np.nan,
        "compress": "lzw",
    }
    with rasterio.open(mosaic_path, "w", **profile) as dst:
        dst.write(height, 1)
        dst.set_band_description(1, "ellipsoidal_height_m")
    return mosaic_path




















def _apply_affine(transform: Any, xs: Any, ys: Any) -> tuple[np.ndarray, np.ndarray]:
    """Apply a rasterio affine to arrays without the deprecated ``*`` product."""

    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    return (
        transform.a * xs + transform.b * ys + transform.c,
        transform.d * xs + transform.e * ys + transform.f,
    )


def _axis_tag(value: int, positive: str, negative: str, width: int) -> str:
    if value < 0:
        return f"{negative}{abs(value):0{width}d}"
    return f"{positive}{value:0{width}d}"


def _valid_heights(data: np.ndarray, nodata: float | None) -> np.ndarray:
    valid = np.isfinite(data)
    if nodata is not None and np.isfinite(nodata):
        valid &= data != float(nodata)
    return valid


def _download_url(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, destination)


def _shift_raster(
    source_path: Path,
    destination: Path,
    shift: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
) -> Path:
    import rasterio
    from rasterio.crs import CRS
    from rasterio.warp import transform as transform_coordinates

    with rasterio.open(source_path) as source:
        data = source.read(1).astype(np.float64)
        valid = _valid_heights(data, source.nodata)
        height, width = data.shape
        row_grid, col_grid = np.indices((height, width))
        xs, ys = _apply_affine(source.transform, col_grid + 0.5, row_grid + 0.5)
        longitude = np.broadcast_to(
            np.asarray(xs, dtype=np.float64), (height, width)
        ).copy()
        latitude = np.broadcast_to(
            np.asarray(ys, dtype=np.float64), (height, width)
        ).copy()
        if source.crs is not None and source.crs.to_epsg() != 4326:
            flat_lon, flat_lat = transform_coordinates(
                source.crs,
                CRS.from_epsg(4326),
                longitude.ravel().tolist(),
                latitude.ravel().tolist(),
            )
            longitude = np.asarray(flat_lon, dtype=np.float64).reshape(height, width)
            latitude = np.asarray(flat_lat, dtype=np.float64).reshape(height, width)
        shifted = np.full_like(data, np.nan)
        if np.any(valid):
            shifted[valid] = shift(longitude[valid], latitude[valid], data[valid])
        profile = source.profile.copy()
        profile.update(dtype="float32", nodata=np.nan, compress="lzw", count=1)
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
    with rasterio.open(destination, "w", **profile) as dst:
        dst.write(shifted.astype(np.float32), 1)
    return destination


def _scene_window(
    source: Any, lon_min: float, lon_max: float, lat_min: float, lat_max: float
):
    import rasterio
    from rasterio.crs import CRS
    from rasterio.warp import transform as transform_coordinates

    corner_x, corner_y = transform_coordinates(
        CRS.from_epsg(4326),
        source.crs,
        [lon_min, lon_max, lon_min, lon_max],
        [lat_min, lat_min, lat_max, lat_max],
    )
    corner_col, corner_row = _apply_affine(~source.transform, corner_x, corner_y)
    col0 = max(0, int(np.floor(np.min(corner_col))) - 1)
    col1 = min(source.width, int(np.ceil(np.max(corner_col))) + 2)
    row0 = max(0, int(np.floor(np.min(corner_row))) - 1)
    row1 = min(source.height, int(np.ceil(np.max(corner_row))) + 2)
    if col0 >= col1 or row0 >= row1:
        raise ValueError("Lidar raster does not meet the scene box")
    return rasterio.windows.Window(col0, row0, col1 - col0, row1 - row0)
