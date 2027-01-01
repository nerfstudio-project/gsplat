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

"""Satellite image loader.

Every image in the directory is a training view. There is no holdout. RPC
geometry follows EOGS++ (arXiv:2606.06690); the PAN mix, percentile stretch,
common-overlap crop, tie-point offsets, and height bank are the parts of that
recipe kept from rpcgs_min. The loader does not infer a site or vendor from a
filename.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from gsplat.losses import sun_direction_enu, sun_direction_from_timestamp
from .bundle_adjust import (
    CROP_PAD_M,
    MATCH_HEIGHT,
    MATCH_MARGIN_PX,
    bundle_adjust_rgb_luminance,
    bundle_adjust_rpcs,
    flat_corner_windows,
    metres_per_degree,
    ground_height,
    height_bank_from_ground,
)
from gsplat.rpc import (
    RPCModel,
    approximate_pinhole,
    geodetic_to_enu,
    enu_to_geodetic,
    load_rpc,
    rays_from_height_bank,
    rpc_localize,
    rpc_project,
    rpc_with_pixel_offset,
    rpc_with_pixel_scale,
)

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".ppm", ".npy"}


def mix_pan_bands(image: np.ndarray, weights: tuple[float, float]) -> np.ndarray:
    """Mix two panchromatic bands. A zero sample is the empty edge of that band."""

    if image.ndim != 3 or image.shape[-1] != 2:
        raise ValueError(f"PAN mix expects [H, W, 2], got {image.shape}")
    band0 = image[..., 0].astype(np.float32, copy=False)
    band1 = image[..., 1].astype(np.float32, copy=False)
    valid0 = band0 > 0
    valid1 = band1 > 0
    merged = np.zeros(band0.shape, dtype=np.float32)
    both = valid0 & valid1
    merged[both] = weights[0] * band0[both] + weights[1] * band1[both]
    merged[valid0 & ~valid1] = band0[valid0 & ~valid1]
    merged[valid1 & ~valid0] = band1[valid1 & ~valid0]
    return merged


def stretch_percentiles(
    image: np.ndarray,
    percentiles: tuple[float, float] = (2.0, 98.0),
    output_range: tuple[float, float] = (0.15, 0.85),
) -> np.ndarray:
    """Map each band's percentile range into ``output_range`` and clip to [0, 1]."""

    low, high = percentiles
    if not 0.0 <= low < high <= 100.0:
        raise ValueError(
            f"percentiles must satisfy 0 <= low < high <= 100, got {percentiles}"
        )
    out_low, out_high = output_range
    array = np.asarray(image, dtype=np.float32)
    squeezed = array.ndim == 1
    if array.ndim == 1:
        array = array[:, None]
    elif array.ndim == 2:
        array = array[..., None]
    stretched = np.empty_like(array)
    for channel in range(array.shape[-1]):
        band = array[..., channel]
        lo, hi = np.percentile(band, (low, high))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            raise ValueError(
                f"Cannot stretch a constant band, percentiles {(float(lo), float(hi))}"
            )
        stretched[..., channel] = (band - lo) / (hi - lo) * (
            out_high - out_low
        ) + out_low
    stretched = np.clip(stretched, 0.0, 1.0).astype(np.float32)
    if squeezed:
        return stretched[:, 0]
    if image.ndim == 2:
        return stretched[..., 0]
    return stretched


def scale_satellite_training_crop(
    image: np.ndarray, *, labels: list[str] | None = None, band_order: str = "rgb"
) -> np.ndarray:
    """Scale an explicitly ordered RGB crop into the asinh training range."""

    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 3 or array.shape[-1] < 3:
        raise ValueError(
            f"Satellite crop scaling expects [H, W, >=3], got {array.shape}"
        )
    rgb = to_rgb(array, labels, band_order=band_order)
    scaled = np.empty_like(rgb)
    for channel in range(3):
        band = rgb[..., channel]
        p2, p98 = np.percentile(band, (2.0, 98.0))
        if not np.isfinite(p2) or not np.isfinite(p98) or p98 <= p2:
            raise ValueError(
                "Cannot scale a constant satellite crop, "
                f"percentiles {(float(p2), float(p98))}"
            )
        t = (band - p2) / (p98 - p2)
        linear = 0.15 + 0.57 * t
        highlights = 0.72 + 0.26 * np.arcsinh(t - 1.0) / (np.arcsinh(t - 1.0) + 1.0)
        scaled[..., channel] = np.where(t <= 1.0, linear, highlights)
    return np.maximum(scaled, 0.0).astype(np.float32)


def to_rgb(
    image: np.ndarray, labels: list[str] | None = None, *, band_order: str = "rgb"
) -> np.ndarray:
    """Red, green, blue from stored bands.

    GeoTIFF descriptions win when they name those three bands. Unlabelled
    images use the explicitly selected order (RGB by default).
    """

    if band_order not in {"rgb", "bgr"}:
        raise ValueError(f"band_order must be 'rgb' or 'bgr', got {band_order}")
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] < 3:
        raise ValueError(f"RGB conversion expects [H, W, >=3], got {array.shape}")
    if labels:
        names = [item.strip().lower() for item in labels]
        wanted = ("red", "green", "blue")
        if all(name in names for name in wanted):
            index = [names.index(name) for name in wanted]
            if max(index) < array.shape[-1]:
                return np.stack([array[..., channel] for channel in index], axis=-1)
    order = [0, 1, 2] if band_order == "rgb" else [2, 1, 0]
    return np.ascontiguousarray(array[..., order])


def rec709_luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 luminance of red, green, blue. A zero channel makes the pixel 0."""

    array = np.asarray(rgb, dtype=np.float64)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"Luminance expects [H, W, 3], got {array.shape}")
    valid = (array > 0).all(axis=-1)
    value = 0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2]
    return np.where(valid, value, 0.0).astype(np.float32)


def _stretch_positive_percentile(band: np.ndarray) -> np.ndarray:
    """Map the 2nd and 98th percentiles of positive samples onto 0.15 and 0.85."""

    sample = band[band > 0]
    if sample.size == 0:
        sample = np.asarray(band).reshape(-1)
    low, high = np.percentile(np.asarray(sample, dtype=np.float64), (2.0, 98.0))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise ValueError(
            "Cannot stretch a constant band, "
            f"percentiles {(float(low), float(high))}"
        )
    return np.clip(
        0.15 + 0.7 * (np.asarray(band, dtype=np.float64) - low) / (high - low),
        0.0,
        1.0,
    ).astype(np.float32)


def stretch_rpcgs_rgb(rgb: np.ndarray) -> np.ndarray:
    """Per-band 2/98 stretch of an RGB crop onto 0.15–0.85, clipped to [0, 1].

    ``rgb`` is red, green, blue. Percentiles ignore zeros. This is the
    pansharpened training map; :func:`scale_satellite_training_crop` is unchanged.
    """

    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"rpcgs RGB stretch expects [H, W, 3], got {array.shape}")
    return np.stack(
        [_stretch_positive_percentile(array[..., channel]) for channel in range(3)],
        axis=-1,
    )


def stretch_rpcgs_luminance(luminance: np.ndarray) -> np.ndarray:
    """2/98 stretch of one luminance image onto 0.15–0.85, clipped to [0, 1]."""

    array = np.asarray(luminance)
    if array.ndim != 2:
        raise ValueError(f"Luminance stretch expects [H, W], got {array.shape}")
    return _stretch_positive_percentile(array)


COLOR_SCALES = ("percentile", "band-window", "shared-range", "toar", "none")
# These scales start from top-of-atmosphere reflectance instead of the stored DN.
REFLECTANCE_SCALES = ("band-window", "shared-range", "toar")


def _pooled_positive_percentile(rgbs: list[np.ndarray], q: float) -> np.ndarray:
    """Red, green, and blue percentile of the positive samples of every crop."""

    values = []
    for channel in range(3):
        pooled = np.concatenate(
            [rgb[..., channel][rgb[..., channel] > 0] for rgb in rgbs]
        )
        if pooled.size == 0:
            raise ValueError("Cannot scale a band with no positive samples")
        values.append(np.percentile(pooled.astype(np.float64), q))
    return np.asarray(values, dtype=np.float64)


def scale_rgb_views(rgbs: list[np.ndarray], color_scale: str) -> list[np.ndarray]:
    """Map every RGB crop of one scene with the same ``color_scale``.

    ``percentile`` is :func:`stretch_rpcgs_rgb` on each view. The other three
    take reflectance. ``band-window`` maps each band's 1st percentile, pooled
    over every view, to 0 and its 99th to 1. ``shared-range`` keeps those
    floors and divides every band by the widest of the three windows. ``toar``
    clips reflectance to [0, 1]. ``none`` returns the crops unchanged.
    Percentiles ignore zeros.
    """

    if color_scale not in COLOR_SCALES:
        raise ValueError(
            f"color_scale must be one of {COLOR_SCALES}, got {color_scale}"
        )
    arrays = [np.asarray(rgb, dtype=np.float32) for rgb in rgbs]
    if color_scale == "percentile":
        return [stretch_rpcgs_rgb(rgb) for rgb in arrays]
    if color_scale == "none":
        return arrays
    if color_scale == "toar":
        return [np.clip(rgb, 0.0, 1.0) for rgb in arrays]
    floor = _pooled_positive_percentile(arrays, 1.0)
    window = _pooled_positive_percentile(arrays, 99.0) - floor
    if color_scale == "shared-range":
        window = np.full(3, window.max())
    if not np.all(window > 0.0):
        raise ValueError(f"Cannot scale a constant band, windows {window.tolist()}")
    return [
        np.clip((rgb - floor) / window, 0.0, 1.0).astype(np.float32) for rgb in arrays
    ]


def _read_ppm(path: Path) -> np.ndarray:
    text = path.read_text().split()
    if text[0] != "P3":
        raise ValueError(f"{path} is not an ASCII PPM")
    width, height, scale = int(text[1]), int(text[2]), float(text[3])
    values = np.asarray(text[4:], dtype=np.float32).reshape(height, width, 3)
    return values / scale


def _apply_window(
    image: np.ndarray, window: tuple[int, int, int, int] | None
) -> np.ndarray:
    if window is None:
        return image
    x0, y0, x1, y1 = window
    return np.ascontiguousarray(image[y0:y1, x0:x1])


def _read_geotiff(path: Path, window: tuple[int, int, int, int] | None) -> np.ndarray:
    """Read a TIFF crop, retaining its stored band order.

    ``window`` is ``(column0, row0, column1, row1)``. Only that rectangle is
    decoded, which is what makes a full-frame satellite TIFF usable.
    """

    import rasterio
    from rasterio.windows import Window

    with rasterio.open(path) as source:
        bands = list(source.indexes[: min(3, source.count)])
        raster_window = None
        if window is not None:
            x0, y0, x1, y1 = window
            raster_window = Window(x0, y0, x1 - x0, y1 - y0)
        image = source.read(bands, window=raster_window)
    image = np.moveaxis(image, 0, -1).astype(np.float32)
    if image.shape[-1] == 1:
        return image[..., 0]
    return image


def band_labels(path: Path) -> list[str] | None:
    """GeoTIFF band descriptions, or None when the file has none."""

    if path.suffix.lower() not in {".tif", ".tiff"}:
        return None
    try:
        import rasterio
    except ImportError:
        return None
    with rasterio.open(path) as source:
        return [str(item or "") for item in source.descriptions]


def image_size(path: Path) -> tuple[int, int]:
    """Width and height without decoding a large TIFF."""

    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        import rasterio

        with rasterio.open(path) as source:
            return int(source.width), int(source.height)
    image = read_image(path)
    return int(image.shape[1]), int(image.shape[0])


def read_image(
    path: Path, window: tuple[int, int, int, int] | None = None
) -> np.ndarray:
    """Read an image as float ``[H, W]`` or ``[H, W, C]``. ``.npy`` is accepted."""

    suffix = path.suffix.lower()
    if suffix == ".npy":
        return _apply_window(np.asarray(np.load(path)), window)
    if suffix == ".ppm":
        return _apply_window(_read_ppm(path), window)
    if suffix in {".tif", ".tiff"}:
        try:
            return _read_geotiff(path, window)
        except ImportError:
            pass
    try:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        array = np.asarray(Image.open(path))
    except ImportError:
        import imageio.v2 as imageio

        array = np.asarray(imageio.imread(path))
    return _apply_window(array.astype(np.float32), window)


def _rpc_names(stem: str) -> tuple[str, ...]:
    return (
        f"{stem}.json",
        f"{stem}_RPC.json",
        f"{stem}_rpc.json",
        f"{stem}_RPC.TXT",
        f"{stem}_rpc.txt",
        f"{stem}.RPC.TXT",
        f"{stem}.rpc",
        f"{stem}.rpc_adj",
    )


def _rpc_path(image_path: Path, rpc_dir: Path | None = None) -> Path:
    """RPC for one image, beside it or in an optional directory.

    ``rpc_dir`` is a folder of JSON, IKONOS text, ``.rpc``, or ``.rpc_adj``
    files. The match is the image stem, so the RPC does not have to sit next
    to the image. An already adjusted file is used as stored.
    """

    directory = image_path.parent if rpc_dir is None else rpc_dir
    for name in _rpc_names(image_path.stem):
        candidate = directory / name
        if candidate.is_file() and candidate.name != "ties.json":
            return candidate
    location = "beside the image" if rpc_dir is None else str(rpc_dir)
    raise FileNotFoundError(f"No RPC for {image_path.name} in {location}")


def _sun_direction(image_path: Path, origin: Tensor) -> Tensor | None:
    sidecar = image_path.with_name(image_path.stem + "_sun.json")
    if not sidecar.is_file():
        return None
    payload = json.loads(sidecar.read_text())
    if "azimuth_deg" in payload and "elevation_deg" in payload:
        return sun_direction_enu(payload["azimuth_deg"], payload["elevation_deg"])
    if "timestamp" in payload:
        from datetime import datetime, timezone

        stamp = datetime.fromisoformat(payload["timestamp"].replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return sun_direction_from_timestamp(
            float(origin[0]), float(origin[1]), stamp.timestamp()
        )
    raise ValueError(f"{sidecar} needs azimuth_deg/elevation_deg or timestamp")


def _pad_window(
    window: tuple[int, int, int, int], size: tuple[int, int], margin: int
) -> tuple[int, int, int, int]:
    """Grow a crop so a few-pixel bundle-adjustment search stays inside it."""

    x0, y0, x1, y1 = window
    width, height = size
    return (
        max(0, x0 - margin),
        max(0, y0 - margin),
        min(width, x1 + margin),
        min(height, y1 + margin),
    )


def discover_images(image_dir: Path, image_names: list[str] | None) -> list[Path]:
    """Every image in the directory, or every name in an optional list."""

    if image_names is None:
        paths = [
            path
            for path in sorted(image_dir.iterdir())
            if path.suffix.lower() in _IMAGE_SUFFIXES
        ]
    else:
        paths = [image_dir / name for name in image_names]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing satellite images: {missing}")
    if not paths:
        raise FileNotFoundError(f"No satellite images in {image_dir}")
    return paths


def common_overlap_windows(
    rpcs: list[RPCModel],
    sizes: list[tuple[int, int]],
    origin: Tensor,
    east_m: float,
    north_m: float,
    height_range: tuple[float, float],
) -> list[tuple[int, int, int, int]]:
    """Pixel windows that cover the same ground box, including both bank ends."""

    corners = []
    for east in (-east_m, east_m):
        for north in (-north_m, north_m):
            for height in height_range:
                enu = torch.tensor([[east, north, 0.0]], dtype=torch.float64)
                geodetic = enu_to_geodetic(enu, origin.double()).clone()
                geodetic[:, 2] = height
                corners.append(geodetic)
    geodetic = torch.cat(corners, dim=0)
    windows = []
    for rpc, (width, height) in zip(rpcs, sizes):
        pixels = rpc_project(rpc, geodetic)
        finite = torch.isfinite(pixels).all(dim=-1)
        if not bool(finite.any()):
            raise ValueError("The scene box does not project into a view")
        seen = pixels[finite]
        x0 = max(int(torch.floor(seen[:, 0].min()).item()), 0)
        y0 = max(int(torch.floor(seen[:, 1].min()).item()), 0)
        x1 = min(int(torch.ceil(seen[:, 0].max()).item()) + 1, width)
        y1 = min(int(torch.ceil(seen[:, 1].max()).item()) + 1, height)
        if x0 >= x1 or y0 >= y1:
            raise ValueError(f"Empty common-overlap crop {(x0, y0, x1, y1)}")
        windows.append((x0, y0, x1, y1))
    return windows


def square_midbank_windows(
    rpcs: list[RPCModel],
    sizes: list[tuple[int, int]],
    origin: Tensor,
    east_m: float,
    north_m: float,
    height_range: tuple[float, float],
    margin_px: int,
) -> list[tuple[int, int, int, int]]:
    """One even square per view, centred on the box at mid-bank.

    The side length is shared. It covers every corner of the ground box at both
    ends of ``height_range``, plus ``margin_px``. The box and the margin are
    arguments. A square that leaves its frame is an error.
    """

    if margin_px < 0:
        raise ValueError(f"crop margin must be non-negative, got {margin_px}")
    low, high = float(height_range[0]), float(height_range[1])
    mid = 0.5 * (low + high)

    longitude, latitude, _altitude = (float(item) for item in origin.detach().cpu())
    east_scale, north_scale = metres_per_degree(latitude)

    def project(rpc: RPCModel, east: float, north: float, height: float) -> Tensor:
        geodetic = torch.tensor(
            [[longitude + east / east_scale, latitude + north / north_scale, height]],
            dtype=torch.float64,
        )
        return rpc_project(rpc, geodetic)[0]

    half = 0.0
    centres = []
    for rpc in rpcs:
        centre = project(rpc, 0.0, 0.0, mid)
        centres.append(centre)
        for east in (-east_m, east_m):
            for north in (-north_m, north_m):
                for level in (low, high):
                    pixel = project(rpc, east, north, level)
                    half = max(half, float((pixel - centre).abs().max()))
    size = int(2 * math.ceil(half + margin_px))
    size += size % 2
    windows = []
    for centre, (width, height) in zip(centres, sizes):
        column = int(math.floor(float(centre[0]) - (size - 1) / 2.0))
        row = int(math.floor(float(centre[1]) - (size - 1) / 2.0))
        if column < 0 or row < 0 or column + size > width or row + size > height:
            raise ValueError(
                f"Square crop of {size} px at ({column}, {row}) "
                f"leaves the {width}x{height} frame"
            )
        windows.append((column, row, column + size, row + size))
    return windows


def margin_ground_half_extents(
    rpcs: list[RPCModel],
    origin: Tensor,
    east_m: float,
    north_m: float,
    height_range: tuple[float, float],
    margin_px: int,
) -> tuple[float, float]:
    """Largest east and north of the scene box plus ``margin_px``.

    Each corner is projected at both ends of ``height_range`` and stepped
    outward from the mid-bank origin by ``margin_px`` in column and row. A
    margin of 0 is the scene box. The result is never smaller than the box.
    """

    if margin_px < 0:
        raise ValueError(f"crop margin must be non-negative, got {margin_px}")
    low, high = float(height_range[0]), float(height_range[1])
    mid = 0.5 * (low + high)
    longitude, latitude, _altitude = (float(item) for item in origin.detach().cpu())
    east_scale, north_scale = metres_per_degree(latitude)
    origin = origin.detach().double().cpu()
    margin = float(margin_px)

    def project(rpc: RPCModel, east: float, north: float, height: float) -> Tensor:
        geodetic = torch.tensor(
            [[longitude + east / east_scale, latitude + north / north_scale, height]],
            dtype=torch.float64,
        )
        return rpc_project(rpc, geodetic)[0]

    east_max = float(east_m)
    north_max = float(north_m)
    for rpc in rpcs:
        centre = project(rpc, 0.0, 0.0, mid)
        for level in (low, high):
            pixels = []
            for east in (-float(east_m), float(east_m)):
                for north in (-float(north_m), float(north_m)):
                    pixel = project(rpc, east, north, level)
                    pixels.append(pixel + torch.sign(pixel - centre) * margin)
            enu = geodetic_to_enu(rpc_localize(rpc, torch.stack(pixels), level), origin)
            east_max = max(east_max, float(enu[:, 0].abs().max()))
            north_max = max(north_max, float(enu[:, 1].abs().max()))
    return east_max, north_max






def _tie_geodetic(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text())
    return np.asarray(
        [
            [float(item["lon"]), float(item["lat"]), float(item["alt"])]
            for item in payload
        ],
        dtype=np.float64,
    )


def offsets_from_ties(path: Path, rpcs: list[RPCModel]) -> list[tuple[float, float]]:
    """Least-squares pixel offsets from a ``ties.json`` list, mean removed."""

    payload = json.loads(path.read_text())
    totals = [torch.zeros(2, dtype=torch.float64) for _ in rpcs]
    counts = [0 for _ in rpcs]
    for item in payload:
        view = int(item["view"])
        geodetic = torch.tensor(
            [[item["lon"], item["lat"], item["alt"]]], dtype=torch.float64
        )
        residual = (
            torch.tensor([item["column"], item["row"]], dtype=torch.float64)
            - rpc_project(rpcs[view], geodetic)[0]
        )
        totals[view] = totals[view] + residual
        counts[view] += 1
    offsets = torch.stack(
        [total / count if count else total for total, count in zip(totals, counts)]
    )
    centered = offsets - offsets.mean(dim=0)
    return [(float(item[0]), float(item[1])) for item in centered]






class SatelliteParser:
    """All satellite views, cropped to one scene box.

    ``origin`` is ``(longitude, latitude, ellipsoidal height)``. ``east_m`` and
    ``north_m`` are the half-widths of the ground rectangle. RPC projection is
    prepared unless ``use_rpc`` is false, in which case only the fitted pinhole
    camera is kept. ``ray_device`` selects where to compute and retain the ray
    grids. The prepared images are stored on the CPU.
    """

    def __init__(
        self,
        image_dir: str | Path,
        origin: tuple[float, float, float],
        east_m: float,
        north_m: float,
        height_min: float | None,
        height_max: float | None,
        *,
        image_names: list[str] | None = None,
        use_rpc: bool = True,
        pan_mix: tuple[float, float] | None = None,
        percentiles: tuple[float, float] = (2.0, 98.0),
        stretch_range: tuple[float, float] = (0.15, 0.85),
        crop_common_overlap: bool = True,
        bundle_adjust: bool = True,
        height_bank: bool = True,
        bank_culling: bool = True,
        rpc_dir: str | Path | None = None,
        ties_path: str | Path | None = None,
        color_mode: str = "asinh",
        color_scale: str = "percentile",
        band_order: str = "rgb",
        reflectance_loader: Callable[[Path], np.ndarray] | None = None,
        crop_mode: str = "overlap",
        crop_margin_px: int | None = None,
        match_luminance: bool = False,
        ray_device: torch.device | str = "cpu",
    ) -> None:
        if color_mode not in {"asinh", "rpcgs"}:
            raise ValueError(f"color_mode must be 'asinh' or 'rpcgs', got {color_mode}")
        if color_scale not in COLOR_SCALES:
            raise ValueError(
                f"color_scale must be one of {COLOR_SCALES}, got {color_scale}"
            )
        if band_order not in {"rgb", "bgr"}:
            raise ValueError(f"band_order must be 'rgb' or 'bgr', got {band_order}")
        if (
            color_mode == "rpcgs"
            and color_scale in REFLECTANCE_SCALES
            and reflectance_loader is None
        ):
            raise ValueError(
                "Reflectance scaling requires a data-source adapter supplying per-band coefficients"
            )
        if crop_mode not in {"overlap", "square"}:
            raise ValueError(
                f"crop_mode must be 'overlap' or 'square', got {crop_mode}"
            )
        if east_m <= 0 or north_m <= 0:
            raise ValueError("The scene box needs positive ground extents")
        if (height_min is None) != (height_max is None):
            raise ValueError("Pass both height_min and height_max, or neither")
        if height_min is not None and height_min >= height_max:
            raise ValueError("height_min must be below height_max")
        self.image_dir = Path(image_dir)
        self.origin = torch.tensor(origin, dtype=torch.float64)
        self.east_m = float(east_m)
        self.north_m = float(north_m)
        self.use_rpc = use_rpc
        self.bank_culling = bank_culling
        self.paths = discover_images(self.image_dir, image_names)
        self.rpc_dir = None if rpc_dir is None else Path(rpc_dir)
        self.ties_path = self._resolve_ties(ties_path)
        self.bundle_adjust = bundle_adjust
        self.color_mode = color_mode
        self.color_scale = color_scale
        self.band_order = band_order
        self.pan_mix = pan_mix
        self.crop_mode = crop_mode
        self.crop_margin_px = crop_margin_px
        self.match_luminance = match_luminance
        self.sweep_images: list[Tensor] | None = None
        self.rpcs = [load_rpc(_rpc_path(path, self.rpc_dir)) for path in self.paths]
        sizes = [image_size(path) for path in self.paths]
        self.offsets = [(0.0, 0.0) for _ in self.paths]
        self.height_bank_source = "cli"
        crop_pad = 0.0
        explicit_bank = height_min is not None and height_max is not None
        if not explicit_bank:
            height_min, height_max = self._derive_height_bank(bundle_adjust)
            crop_pad = CROP_PAD_M
        elif self.use_rpc and bundle_adjust and self.ties_path is None:
            # The passed range replaces the tie-point bank. The pixel shifts
            # still come from the same solve the omitted bank would have used.
            self._derive_height_bank(bundle_adjust)
            self.height_bank_source = "explicit"
        self.height_range = (float(height_min), float(height_max))
        crop_range = (
            self.height_range[0] - crop_pad,
            self.height_range[1] + crop_pad,
        )
        self.crops = [(0, 0, width, height) for width, height in sizes]
        if crop_mode == "square":
            margin = 24 if crop_margin_px is None else int(crop_margin_px)
            square_rpcs = [
                rpc_with_pixel_offset(rpc, column, row)
                for rpc, (column, row) in zip(self.rpcs, self.offsets)
            ]
            self.crops = square_midbank_windows(
                square_rpcs,
                sizes,
                self.origin,
                east_m,
                north_m,
                crop_range,
                margin,
            )
        elif crop_common_overlap:
            self.crops = [
                _pad_window(window, size, margin=8)
                for window, size in zip(
                    common_overlap_windows(
                        self.rpcs,
                        sizes,
                        self.origin,
                        east_m,
                        north_m,
                        crop_range,
                    ),
                    sizes,
                )
            ]
        raw = [
            read_image(path, window=crop) for path, crop in zip(self.paths, self.crops)
        ]
        self.rpcs = [
            rpc_with_pixel_offset(rpc, -x0, -y0)
            for rpc, (x0, y0, _x1, _y1) in zip(self.rpcs, self.crops)
        ]
        prepared = []
        sweep = []
        rgb_views = []
        for path, image in zip(self.paths, raw):
            if image.ndim == 3 and image.shape[-1] == 2:
                if pan_mix is None:
                    raise ValueError(
                        f"{path} has two bands; supply explicit pan_mix weights to treat them as PAN"
                    )
                image = mix_pan_bands(image, pan_mix)[..., None]
            if image.ndim == 2 or (image.ndim == 3 and image.shape[-1] == 1):
                band = stretch_percentiles(
                    image if image.ndim == 2 else image[..., 0],
                    percentiles,
                    stretch_range,
                )
                image = np.repeat(band[..., None], 3, axis=-1)
            elif image.ndim == 3 and image.shape[-1] >= 3:
                if self.color_mode == "rpcgs":
                    rgb = to_rgb(image, band_labels(path), band_order=self.band_order)
                    sweep.append(stretch_rpcgs_luminance(rec709_luminance(rgb)))
                    if color_scale in REFLECTANCE_SCALES:
                        coefficients = np.asarray(
                            reflectance_loader(path), dtype=np.float64
                        )
                        if (
                            coefficients.ndim != 1
                            or not np.isfinite(coefficients).all()
                        ):
                            raise ValueError(
                                f"{path} requires finite, one-dimensional reflectance coefficients"
                            )
                        if coefficients.shape[0] < image.shape[-1]:
                            raise ValueError(
                                f"{path} has {coefficients.shape[0]} reflectance "
                                f"coefficients for {image.shape[-1]} bands"
                            )
                        reflectance = image * coefficients[: image.shape[-1]]
                        rgb = to_rgb(
                            reflectance, band_labels(path), band_order=self.band_order
                        )
                    rgb_views.append(len(prepared))
                    image = rgb
                else:
                    image = scale_satellite_training_crop(
                        image, labels=band_labels(path), band_order=self.band_order
                    )
            else:
                raise ValueError(f"Unsupported image shape {image.shape}")
            prepared.append(image)
        # band-window and shared-range pool their percentiles over every view.
        scaled = scale_rgb_views([prepared[index] for index in rgb_views], color_scale)
        for index, rgb in zip(rgb_views, scaled):
            prepared[index] = rgb
        if sweep:
            self.sweep_images = [
                torch.as_tensor(image, dtype=torch.float32) for image in sweep
            ]
        if use_rpc and bundle_adjust and self.height_bank_source in {"cli", "ties"}:
            if self.ties_path is not None:
                self.offsets = offsets_from_ties(self.ties_path, self.rpcs)
            else:
                self.offsets, _points = bundle_adjust_rpcs(
                    raw, self.rpcs, self.origin, east_m, north_m
                )
        if use_rpc and bundle_adjust:
            self.rpcs = [
                rpc_with_pixel_offset(rpc, column, row)
                for rpc, (column, row) in zip(self.rpcs, self.offsets)
            ]
        self.images = [
            torch.as_tensor(image, dtype=torch.float32) for image in prepared
        ]
        self.intrinsics = []
        self.camtoworlds = []
        for rpc, image in zip(self.rpcs, self.images):
            intrinsics, pose = approximate_pinhole(
                rpc, self.origin, image.shape[1], image.shape[0]
            )
            self.intrinsics.append(intrinsics.float())
            self.camtoworlds.append(pose.float())
        self.rays: list[Tensor | None] = [None] * len(self.images)
        if use_rpc and height_bank:
            for index, (rpc, image) in enumerate(zip(self.rpcs, self.images)):
                self.rays[index] = rays_from_height_bank(
                    rpc,
                    self.origin,
                    image.shape[0],
                    image.shape[1],
                    height_min,
                    height_max,
                    device=ray_device,
                )
        self.sun = [_sun_direction(path, self.origin) for path in self.paths]
        self.names = [path.name for path in self.paths]

    def _resolve_ties(self, ties_path: str | Path | None) -> Path | None:
        if ties_path is not None:
            path = Path(ties_path)
            if not path.is_file():
                raise FileNotFoundError(f"No tie file at {path}")
            return path
        sidecar = self.image_dir / "ties.json"
        return sidecar if sidecar.is_file() else None

    def _derive_height_bank(self, bundle_adjust: bool) -> tuple[float, float]:
        if not self.use_rpc:
            raise ValueError(
                "An omitted height bank needs RPC views or explicit heights"
            )
        if self.ties_path is not None:
            self.height_bank_source = "ties"
            return height_bank_from_ground(
                ground_height(
                    _tie_geodetic(self.ties_path),
                    self.origin,
                    self.east_m,
                    self.north_m,
                )
            )
        if not bundle_adjust:
            raise ValueError(
                "An omitted height bank needs a ties file or bundle adjustment"
            )
        self.height_bank_source = "bundle_adjust"
        sizes = [image_size(path) for path in self.paths]
        if self.match_luminance:
            windows = flat_corner_windows(
                self.rpcs,
                sizes,
                self.origin,
                self.east_m,
                self.north_m,
                MATCH_HEIGHT,
                MATCH_MARGIN_PX,
            )
        else:
            windows = [
                _pad_window(window, size, margin=8)
                for window, size in zip(
                    common_overlap_windows(
                        self.rpcs,
                        sizes,
                        self.origin,
                        self.east_m,
                        self.north_m,
                        MATCH_HEIGHT,
                    ),
                    sizes,
                )
            ]
        matched = [
            read_image(path, window=crop) for path, crop in zip(self.paths, windows)
        ]
        match_rpcs = [
            rpc_with_pixel_offset(rpc, -x0, -y0)
            for rpc, (x0, y0, _x1, _y1) in zip(self.rpcs, windows)
        ]
        if self.match_luminance:
            matched = [
                to_rgb(image, band_labels(path), band_order=self.band_order)
                for image, path in zip(matched, self.paths)
            ]
            self.offsets, points = bundle_adjust_rgb_luminance(
                matched, match_rpcs, self.origin, self.east_m, self.north_m
            )
        else:
            self.offsets, points = bundle_adjust_rpcs(
                matched, match_rpcs, self.origin, self.east_m, self.north_m
            )
        return height_bank_from_ground(
            ground_height(points, self.origin, self.east_m, self.north_m)
        )

    def scale_views(self, scale: int) -> None:
        """Render every view ``scale`` times finer than its crop.

        Each image and sweep image is upsampled bilinearly. The RPC, the
        pinhole fit, and the rays move to that grid, where crop pixel ``p``
        lands on ``(p + 0.5) * scale - 0.5``. ``scale`` 1 leaves the views as
        they are.
        """

        if scale < 1:
            raise ValueError(f"scale must be >= 1, got {scale}")
        if scale == 1:
            return

        def upsample(image: Tensor) -> Tensor:
            planar = image.permute(2, 0, 1) if image.ndim == 3 else image[None]
            fine = F.interpolate(
                planar[None],
                scale_factor=scale,
                mode="bilinear",
                align_corners=False,
            )[0]
            return (fine.permute(1, 2, 0) if image.ndim == 3 else fine[0]).contiguous()

        self.rpcs = [rpc_with_pixel_scale(rpc, scale) for rpc in self.rpcs]
        self.images = [upsample(image) for image in self.images]
        if self.sweep_images is not None:
            self.sweep_images = [upsample(image) for image in self.sweep_images]
        self.intrinsics = []
        self.camtoworlds = []
        for rpc, image in zip(self.rpcs, self.images):
            intrinsics, pose = approximate_pinhole(
                rpc, self.origin, image.shape[1], image.shape[0]
            )
            self.intrinsics.append(intrinsics.float())
            self.camtoworlds.append(pose.float())
        for index, (rpc, image) in enumerate(zip(self.rpcs, self.images)):
            if self.rays[index] is not None:
                self.rays[index] = rays_from_height_bank(
                    rpc,
                    self.origin,
                    image.shape[0],
                    image.shape[1],
                    self.height_range[0],
                    self.height_range[1],
                    device=self.rays[index].device,
                )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict:
        viewmat = torch.linalg.inv(self.camtoworlds[index])
        return {
            "image": self.images[index],
            "K": self.intrinsics[index],
            "camtoworld": self.camtoworlds[index],
            "viewmat": viewmat,
            "rays": self.rays[index],
            "rpc": self.rpcs[index] if self.use_rpc else None,
            "name": self.names[index],
            "index": index,
            "sun_direction": self.sun[index],
            "crop": self.crops[index],
        }
