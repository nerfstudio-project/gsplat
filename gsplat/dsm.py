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


def load_lidar_grid(
    path: str | Path,
    origin: Float[Tensor, "3"],
    east_m: float,
    north_m: float,
) -> dict[str, Any]:
    """Crop a lidar GeoTIFF to the scene box and express its cells in ENU.

    Heights stay in the raster's vertical datum. East and north are metres
    relative to ``origin``.
    """

    import rasterio

    lon_min, lon_max, lat_min, lat_max = scene_lonlat_bounds(origin, east_m, north_m)
    dsm_path = Path(path)
    with rasterio.open(dsm_path) as source:
        if source.crs is None:
            raise ValueError(f"Lidar raster has no CRS: {dsm_path}")
        window = _scene_window(source, lon_min, lon_max, lat_min, lat_max)
        data = source.read(1, window=window).astype(np.float64)
        transform = source.window_transform(window)
        valid = _valid_heights(data, source.nodata)
        height, width = data.shape
        rows, cols = np.indices((height, width))
        xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
        longitude = np.asarray(xs, dtype=np.float64).reshape(height, width)
        latitude = np.asarray(ys, dtype=np.float64).reshape(height, width)
        if source.crs.to_epsg() != 4326:
            from rasterio.crs import CRS
            from rasterio.warp import transform as transform_coordinates

            flat_lon, flat_lat = transform_coordinates(
                source.crs,
                CRS.from_epsg(4326),
                longitude.ravel().tolist(),
                latitude.ravel().tolist(),
            )
            longitude = np.asarray(flat_lon, dtype=np.float64).reshape(height, width)
            latitude = np.asarray(flat_lat, dtype=np.float64).reshape(height, width)
        profile = source.profile.copy()
        profile.update(
            height=height,
            width=width,
            transform=transform,
            count=1,
            dtype="float32",
            nodata=np.nan,
            compress="lzw",
        )
    sample_height = np.where(valid, data, float(origin[2]))
    geodetic = torch.tensor(
        np.stack(
            (longitude, latitude, sample_height),
            axis=-1,
        ).reshape(-1, 3),
        dtype=torch.float64,
    )
    enu = geodetic_to_enu(geodetic, origin.detach().double().cpu()).reshape(
        height, width, 3
    )
    return {
        "heights": data,
        "valid": valid,
        "east": enu[..., 0].numpy(),
        "north": enu[..., 1].numpy(),
        "profile": profile,
    }


def dsm_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    pred_valid: np.ndarray,
    gt_valid: np.ndarray,
    *,
    threshold: float = COMPLETENESS_M,
    dz: float = 0.0,
) -> dict[str, float]:
    """RMSE, MAE, completeness, and coverage of a predicted height raster.

    The error on a cell is predicted height minus lidar height, minus ``dz``.
    Completeness is the fraction of predicted cells whose absolute error is
    under ``threshold`` metres. Coverage is the fraction of valid lidar cells
    that received a prediction. RMSE is the root mean square of the signed
    error. MAE is the mean of the absolute error.
    """

    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    overlap = (
        np.asarray(pred_valid, dtype=bool)
        & np.asarray(gt_valid, dtype=bool)
        & np.isfinite(pred)
        & np.isfinite(gt)
    )
    gt_count = max(
        int(np.count_nonzero(np.asarray(gt_valid, dtype=bool) & np.isfinite(gt))), 1
    )
    error = pred[overlap] - gt[overlap] - float(dz)
    empty = {
        "count": 0.0,
        "coverage": 0.0,
        "rmse": float("nan"),
        "mae": float("nan"),
        "median_abs": float("nan"),
        "bias": float("nan"),
        "completeness": float("nan"),
        "gt_completeness": 0.0,
        "threshold_m": float(threshold),
        "shift_dz_m": float(dz),
    }
    if error.size == 0:
        return empty
    absolute = np.abs(error)
    within = absolute < float(threshold)
    return {
        "count": float(error.size),
        "coverage": float(error.size / gt_count),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "mae": float(np.mean(absolute)),
        "median_abs": float(np.median(absolute)),
        "bias": float(np.mean(error)),
        "completeness": float(np.mean(within)),
        "gt_completeness": float(np.count_nonzero(within) / gt_count),
        "threshold_m": float(threshold),
        "shift_dz_m": float(dz),
    }


def score_pair(
    pred: np.ndarray,
    gt: np.ndarray,
    pred_valid: np.ndarray,
    gt_valid: np.ndarray,
    *,
    threshold: float = COMPLETENESS_M,
) -> dict[str, Any]:
    """Raw scores and the same scores after removing the median vertical error."""

    raw = dsm_metrics(pred, gt, pred_valid, gt_valid, threshold=threshold)
    overlap = (
        np.asarray(pred_valid, dtype=bool)
        & np.asarray(gt_valid, dtype=bool)
        & np.isfinite(pred)
        & np.isfinite(gt)
    )
    signed = (
        np.asarray(pred, dtype=np.float64)[overlap]
        - np.asarray(gt, dtype=np.float64)[overlap]
    )
    dz = float(np.median(signed)) if signed.size else 0.0
    debiased = dsm_metrics(pred, gt, pred_valid, gt_valid, threshold=threshold, dz=dz)
    return {"raw": raw, "debiased": debiased, "median_bias_m": dz}


def render_comparison_png(
    path: str | Path,
    gt: np.ndarray,
    pred: np.ndarray,
    *,
    title: str,
) -> None:
    """Save lidar, prediction, and signed error side by side."""

    import matplotlib.pyplot as plt

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    truth = np.asarray(gt, dtype=np.float64)
    predicted = np.asarray(pred, dtype=np.float64)
    error = predicted - truth
    finite_gt = truth[np.isfinite(truth)]
    low = float(np.percentile(finite_gt, 2)) if finite_gt.size else 0.0
    high = float(np.percentile(finite_gt, 98)) if finite_gt.size else 1.0
    finite_err = error[np.isfinite(error)]
    limit = float(np.percentile(np.abs(finite_err), 98)) if finite_err.size else 1.0
    limit = max(limit, 1e-3)
    figure, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), constrained_layout=True)
    axes[0].imshow(truth, cmap="terrain", vmin=low, vmax=high, origin="upper")
    axes[0].set_title("Lidar")
    axes[1].imshow(predicted, cmap="terrain", vmin=low, vmax=high, origin="upper")
    axes[1].set_title("Predicted DSM")
    axes[2].imshow(error, cmap="coolwarm", vmin=-limit, vmax=limit, origin="upper")
    axes[2].set_title("Error (pred - lidar)")
    for axis in axes:
        axis.set_axis_off()
    figure.suptitle(title)
    figure.savefig(output, dpi=140)
    plt.close(figure)


def write_height_geotiff(
    path: str | Path, heights: np.ndarray, profile: dict[str, Any]
) -> None:
    """Write one float32 height band with ``profile``'s georeference."""

    import rasterio

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(heights, dtype=np.float32)
    stored = profile.copy()
    stored.update(count=1, dtype="float32", nodata=np.nan, compress="lzw")
    with rasterio.open(output, "w", **stored) as dst:
        dst.write(np.where(np.isfinite(data), data, np.nan).astype(np.float32), 1)


def topdown_crossing(
    means: Float[Tensor, "N 3"],
    quats: Float[Tensor, "N 4"],
    scales: Float[Tensor, "N 3"],
    opacities: Float[Tensor, "N"],
    east: Float[Tensor, "H W"],
    north: Float[Tensor, "H W"],
    *,
    z_min: float,
    z_max: float,
    z_step: float,
    threshold: float = 0.5,
) -> Float[Tensor, "H W"]:
    """Height where column transmittance first falls through ``threshold``.

    Occupancy is splatted into vertical columns. The walk starts at ``z_max``
    and moves downward. This is the surface previously called the vacancy mesh;
    the DSM is the crossing height, not a triangle mesh.
    """

    if z_step <= 0 or z_min >= z_max:
        raise ValueError("The vertical column range is empty")
    height, width = east.shape
    device = means.device
    origin_e = east[0, 0]
    origin_n = north[0, 0]
    step_e = east[0, 1] - east[0, 0] if width > 1 else means.new_tensor(1.0)
    step_n = north[1, 0] - north[0, 0] if height > 1 else means.new_tensor(1.0)
    cov = _covariance(quats, scales)
    xy_precision = _xy_precision(cov[:, :2, :2])
    sigma_z = cov[:, 2, 2].clamp_min(1e-8).sqrt()
    n_z = max(int(math.ceil((z_max - z_min) / z_step)), 2)
    log_vacancy = means.new_zeros((n_z, height, width))
    col0 = torch.round((means[:, 0] - origin_e) / step_e).long()
    row0 = torch.round((means[:, 1] - origin_n) / step_n).long()
    z_of = z_max - (torch.arange(n_z, device=device, dtype=means.dtype) + 0.5) * z_step
    for di in range(-2, 3):
        for dj in range(-2, 3):
            row = row0 + di
            col = col0 + dj
            inside = (row >= 0) & (row < height) & (col >= 0) & (col < width)
            if not bool(inside.any()):
                continue
            cell_e = origin_e + col[inside].to(means.dtype) * step_e
            cell_n = origin_n + row[inside].to(means.dtype) * step_n
            selected = means[inside]
            de = cell_e - selected[:, 0]
            dn = cell_n - selected[:, 1]
            precision = xy_precision[inside]
            maha = (
                de.square() * precision[:, 0, 0]
                + 2.0 * de * dn * precision[:, 0, 1]
                + dn.square() * precision[:, 1, 1]
            )
            xy = torch.exp(-0.5 * maha)
            dz = z_of[:, None] - selected[:, 2]
            z_weight = torch.exp(-0.5 * (dz / sigma_z[inside]).square())
            alpha = (opacities[inside] * xy * z_weight).clamp(0.0, 0.99)
            flat = (row[inside] * width + col[inside]).long()
            contribution = torch.log1p(-alpha)
            log_vacancy.view(n_z, -1).scatter_add_(
                1, flat[None].expand(n_z, -1), contribution
            )
    occupancy = (1.0 - torch.exp(log_vacancy.clamp(max=0.0))).clamp(0.0, 0.99)
    return _crossing_height(occupancy, z_max, z_step, threshold)


def nadir_median(
    means: Float[Tensor, "N 3"],
    quats: Float[Tensor, "N 4"],
    scales: Float[Tensor, "N 3"],
    opacities: Float[Tensor, "N"],
    east: Float[Tensor, "H W"],
    north: Float[Tensor, "H W"],
) -> Float[Tensor, "H W"]:
    """Downward ortho median depth, lifted to ENU height with ``ray_points``.

    One pixel is one grid cell. The median is the Gaussian where transmittance
    crosses 0.5. Cells with alpha below 0.5 stay NaN.
    """

    from .rendering import wrapping_rasterization
    from .rpc import ray_points

    height, width = east.shape
    if height < 2 or width < 2:
        raise ValueError("The nadir grid needs at least 2 by 2 cells")
    z_cam = float(means[:, 2].max().detach()) + 50.0
    step_e = east[0, 1] - east[0, 0]
    step_n = north[0, 0] - north[1, 0]
    gsd_e = float(step_e.abs().clamp_min(1e-3))
    gsd_n = float(step_n.abs().clamp_min(1e-3))
    view, intrinsics = _nadir_camera(east, north, z_cam, gsd_e, gsd_n)
    colors = means.new_ones((means.shape[0], 3))
    _render_colors, render_alphas, info = wrapping_rasterization(
        means,
        quats,
        scales,
        opacities,
        colors,
        width,
        height,
        viewmats=view[None],
        Ks=intrinsics[None],
        camera_model="ortho",
    )
    rays = torch.stack(
        (
            east,
            north,
            torch.full_like(east, z_cam),
            torch.zeros_like(east),
            torch.zeros_like(east),
            -torch.ones_like(east),
        ),
        dim=-1,
    )
    points = ray_points(rays, info["depth"][0, ..., 0])
    supported = render_alphas[0, ..., 0] >= 0.5
    return torch.where(
        supported, points[..., 2], torch.full_like(points[..., 2], float("nan"))
    )


def multi_view_mean(
    means: Float[Tensor, "N 3"],
    quats: Float[Tensor, "N 4"],
    scales: Float[Tensor, "N 3"],
    opacities: Float[Tensor, "N"],
    colors: Float[Tensor, "N 3"],
    views: list[dict[str, Any]],
    origin: Float[Tensor, "3"],
    east: Float[Tensor, "H W"],
    north: Float[Tensor, "H W"],
    *,
    normal_direction: Float[Tensor, "N 3"] | None = None,
    normal_sign: Float[Tensor, "N"] | None = None,
    height_range: tuple[float, float] | None = None,
) -> Float[Tensor, "H W"]:
    """Mean of per-view mean depths, binned onto the lidar grid.

    Each view lifts pixels with alpha at least 0.5 at that view's mean depth.
    This is the rpcgs_min DSM readout. Cells no view supports stay NaN.
    The returned heights are ellipsoidal metres.
    """

    from .rendering import wrapping_rasterization
    from .rpc import ray_points

    surfaces = []
    for view in views:
        image = view["image"]
        kwargs = dict(
            normal_direction=normal_direction,
            normal_sign=normal_sign,
            height_range=height_range,
        )
        if view.get("rpc") is not None and view.get("rays") is not None:
            _render_colors, render_alphas, info = wrapping_rasterization(
                means,
                quats,
                scales,
                opacities,
                colors,
                image.shape[1],
                image.shape[0],
                rpc=view["rpc"],
                origin=origin,
                rays=view["rays"].to(means.device),
                **kwargs,
            )
            rays = view["rays"].to(means.device)
        else:
            viewmat = view["viewmat"].to(means.device)
            intrinsics = view["K"].to(means.device)
            _render_colors, render_alphas, info = wrapping_rasterization(
                means,
                quats,
                scales,
                opacities,
                colors,
                image.shape[1],
                image.shape[0],
                viewmats=viewmat[None],
                Ks=intrinsics[None],
                camera_model="pinhole",
                **kwargs,
            )
            rays = _pinhole_rays(viewmat, intrinsics, image.shape[0], image.shape[1])
        alpha = render_alphas[0, ..., 0]
        depth = info["mean_depth"][0, ..., 0]
        supported = (alpha >= 0.5) & torch.isfinite(depth)
        if rays is None or not bool(supported.any()):
            continue
        points = ray_points(rays, depth)[supported]
        geodetic = enu_to_geodetic(points.double(), origin.detach().double())
        surfaces.append(
            _bin_hae(
                points[:, 0],
                points[:, 1],
                geodetic[:, 2].to(points.dtype),
                east,
                north,
            )
        )
    if not surfaces:
        return torch.full(
            east.shape, float("nan"), device=means.device, dtype=means.dtype
        )
    stacked = torch.stack(surfaces)
    count = torch.isfinite(stacked).sum(dim=0)
    total = torch.nan_to_num(stacked, nan=0.0).sum(dim=0)
    return torch.where(
        count > 0, total / count.clamp_min(1), torch.full_like(total, float("nan"))
    )


def enu_height_to_hae(
    east: Float[Tensor, "H W"],
    north: Float[Tensor, "H W"],
    up: Float[Tensor, "H W"],
    origin: Float[Tensor, "3"],
) -> np.ndarray:
    """Ellipsoidal height of an ENU height field. NaN up stays NaN."""

    finite = torch.isfinite(up)
    geodetic = torch.zeros(*up.shape, 3, dtype=torch.float64)
    if bool(finite.any()):
        enu = torch.stack((east, north, up), dim=-1)
        converted = enu_to_geodetic(
            enu[finite].double(), origin.detach().double().cpu()
        )
        geodetic.view(-1, 3)[finite.cpu().reshape(-1)] = converted.cpu()
    hae = geodetic[..., 2].numpy()
    hae = np.where(finite.detach().cpu().numpy(), hae, np.nan)
    return hae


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


def _xy_precision(cov_xy: Tensor) -> Tensor:
    a = cov_xy[:, 0, 0]
    b = cov_xy[:, 0, 1]
    c = cov_xy[:, 1, 1]
    det = (a * c - b * b).clamp_min(1e-8)
    precision = cov_xy.new_empty(cov_xy.shape[0], 2, 2)
    precision[:, 0, 0] = c / det
    precision[:, 0, 1] = -b / det
    precision[:, 1, 0] = -b / det
    precision[:, 1, 1] = a / det
    return precision


def _covariance(quats: Tensor, scales: Tensor) -> Tensor:
    quat = F.normalize(quats, dim=-1)
    w, x, y, z = quat.unbind(-1)
    rotation = torch.stack(
        (
            torch.stack(
                (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
                dim=-1,
            ),
            torch.stack(
                (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
                dim=-1,
            ),
            torch.stack(
                (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
                dim=-1,
            ),
        ),
        dim=-2,
    )
    return torch.einsum("nij,nj,nkj->nik", rotation, scales.square(), rotation)


def _crossing_height(
    occupancy: Tensor, z_max: float, z_step: float, threshold: float
) -> Tensor:
    _n_z, height, width = occupancy.shape
    transmittance = torch.ones(
        height, width, device=occupancy.device, dtype=occupancy.dtype
    )
    surface = torch.full(
        (height, width), float("nan"), device=occupancy.device, dtype=occupancy.dtype
    )
    found = torch.zeros(height, width, dtype=torch.bool, device=occupancy.device)
    for index in range(occupancy.shape[0]):
        alpha = occupancy[index]
        nxt = transmittance * (1.0 - alpha)
        crossed = (~found) & (transmittance >= threshold) & (nxt < threshold)
        denom = (transmittance - nxt).clamp_min(1e-8)
        frac = ((transmittance - threshold) / denom).clamp(0.0, 1.0)
        z_hit = z_max - (float(index) + frac) * z_step
        surface = torch.where(crossed, z_hit, surface)
        found = found | crossed
        transmittance = nxt
    return surface


def _nadir_camera(
    east: Tensor, north: Tensor, z_cam: float, gsd_e: float, gsd_n: float
) -> tuple[Tensor, Tensor]:
    height, width = east.shape
    rotation = east.new_tensor([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    center_e = east.detach().reshape(-1).median()
    center_n = north.detach().reshape(-1).median()
    center = torch.stack((center_e, center_n, east.new_tensor(z_cam)))
    view = torch.eye(4, device=east.device, dtype=east.dtype)
    view[:3, :3] = rotation
    view[:3, 3] = -rotation @ center
    intrinsics = torch.eye(3, device=east.device, dtype=east.dtype)
    intrinsics[0, 0] = 1.0 / gsd_e
    intrinsics[1, 1] = 1.0 / gsd_n
    intrinsics[0, 2] = (width - 1) * 0.5
    intrinsics[1, 2] = (height - 1) * 0.5
    # The camera centre must sit on the grid centre so pixel (cx, cy) is that cell.
    cam_e = east[0, 0] + intrinsics[0, 2] * (east[0, 1] - east[0, 0])
    cam_n = north[0, 0] + intrinsics[1, 2] * (north[1, 0] - north[0, 0])
    camera = torch.stack((cam_e, cam_n, east.new_tensor(z_cam)))
    view[:3, 3] = -rotation @ camera
    return view, intrinsics


def _pinhole_rays(
    viewmat: Tensor, intrinsics: Tensor, height: int, width: int
) -> Tensor:
    """Camera rays whose hit distance is the pinhole camera depth."""

    rotation = viewmat[:3, :3]
    center = -rotation.T @ viewmat[:3, 3]
    cols = torch.arange(width, device=viewmat.device, dtype=viewmat.dtype)
    rows = torch.arange(height, device=viewmat.device, dtype=viewmat.dtype)
    grid_row, grid_col = torch.meshgrid(rows, cols, indexing="ij")
    camera = torch.stack(
        (
            (grid_col - intrinsics[0, 2]) / intrinsics[0, 0],
            (grid_row - intrinsics[1, 2]) / intrinsics[1, 1],
            torch.ones_like(grid_col),
        ),
        dim=-1,
    )
    direction = camera @ rotation
    origin = center.view(1, 1, 3).expand(height, width, 3)
    return torch.cat((origin, direction), dim=-1)


def _bin_hae(
    east: Tensor,
    north: Tensor,
    hae: Tensor,
    grid_east: Tensor,
    grid_north: Tensor,
) -> Tensor:
    height, width = grid_east.shape
    origin_e = grid_east[0, 0]
    origin_n = grid_north[0, 0]
    step_e = grid_east[0, 1] - grid_east[0, 0] if width > 1 else east.new_tensor(1.0)
    step_n = (
        grid_north[1, 0] - grid_north[0, 0] if height > 1 else north.new_tensor(1.0)
    )
    col = torch.round((east - origin_e) / step_e).long()
    row = torch.round((north - origin_n) / step_n).long()
    inside = (
        (row >= 0) & (row < height) & (col >= 0) & (col < width) & torch.isfinite(hae)
    )
    total = torch.zeros(height * width, device=east.device, dtype=east.dtype)
    count = torch.zeros(height * width, device=east.device, dtype=east.dtype)
    if bool(inside.any()):
        flat = row[inside] * width + col[inside]
        total.scatter_add_(0, flat, hae[inside])
        count.scatter_add_(0, flat, torch.ones_like(hae[inside]))
    mean = torch.full(
        (height, width), float("nan"), device=east.device, dtype=east.dtype
    )
    filled = count.view(height, width) > 0
    mean = torch.where(filled, (total / count.clamp_min(1)).view(height, width), mean)
    return mean
