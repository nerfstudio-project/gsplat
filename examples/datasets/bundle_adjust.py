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

"""Tie-point bundle adjustment for satellite RPCs.

The matching and the Huber solve follow rpcgs_min. Views are warped through
their own RPCs onto one 0.5 m grid, pairs without stereo baseline are dropped,
and the gauge keeps the smallest per-view pixel correction. The median
ellipsoidal height of the surviving tie points is the ground height. The
temporary match range is not the training height bank.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from gsplat.rpc import (
    RPCModel,
    enu_to_geodetic,
    geodetic_to_enu,
    rpc_project,
)

BANK_BELOW_M = 30.0
BANK_ABOVE_M = 35.0
CROP_PAD_M = 25.0
MATCH_HEIGHT = (-100.0, 200.0)
MATCH_MARGIN_PX = 16
ORTHO_RESOLUTION_M = 0.5


def height_bank_from_ground(ground: float) -> tuple[float, float]:
    """Training bank, 30 m below the tie-point ground and 35 m above it."""

    return float(ground) - BANK_BELOW_M, float(ground) + BANK_ABOVE_M


def ground_height(
    geodetic: np.ndarray,
    origin: Tensor,
    east_m: float,
    north_m: float,
) -> float:
    """Median ellipsoidal height of the tie points that fall inside the box."""

    points = np.asarray(geodetic, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError(
            "Tie points must be an [N, 3] longitude, latitude, height array"
        )
    enu = geodetic_to_enu(
        torch.tensor(points, dtype=torch.float64), origin.detach().double().cpu()
    )
    inside = (enu[:, 0].abs() <= float(east_m)) & (enu[:, 1].abs() <= float(north_m))
    chosen = points[inside.numpy()] if bool(inside.any()) else points
    return float(np.median(chosen[:, 2]))


def solve_tie_points(
    rpcs: list[RPCModel],
    origin: Tensor,
    view: np.ndarray,
    pixel: np.ndarray,
    point: np.ndarray,
    start: np.ndarray,
    *,
    iterations: int = 40,
    huber: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Newton on east, north, and ellipsoidal height, plus per-view offsets.

    Returns offsets ``[V, 2]``, tie points ``[N, 3]`` as longitude, latitude,
    and height, and the maximum residual of each tie point.
    """

    if iterations < 1 or huber <= 0:
        raise ValueError("iterations and huber must be positive")
    view_index = torch.as_tensor(view, dtype=torch.long)
    point_index = torch.as_tensor(point, dtype=torch.long)
    observed = torch.as_tensor(pixel, dtype=torch.float64)
    position = torch.as_tensor(start, dtype=torch.float64).clone()
    offset = torch.zeros(len(rpcs), 2, dtype=torch.float64)
    gauge = _gauge(rpcs, origin, float(position[:, 2].mean()))

    for _ in range(iterations):
        residual, jacobian = _residuals(
            rpcs, origin, view_index, point_index, position, offset, observed
        )
        weight = (huber / residual.norm(dim=-1).clamp_min(huber))[:, None, None]
        normal = torch.zeros(position.shape[0], 3, 3, dtype=torch.float64)
        rhs = torch.zeros(position.shape[0], 3, dtype=torch.float64)
        weighted = weight * jacobian.transpose(1, 2)
        normal.index_add_(0, point_index, weighted @ jacobian)
        rhs.index_add_(0, point_index, (weighted @ residual[..., None])[..., 0])
        position = position - torch.linalg.solve(
            normal + 1e-2 * torch.eye(3, dtype=torch.float64), rhs
        )
        residual, _jacobian = _residuals(
            rpcs, origin, view_index, point_index, position, offset, observed
        )
        point_weight = huber / residual.norm(dim=-1).clamp_min(huber)
        for index in range(len(rpcs)):
            selected = view_index == index
            if not bool(selected.any()):
                continue
            offset[index] = (
                offset[index]
                - (point_weight[selected, None] * residual[selected]).sum(0)
                / point_weight[selected].sum()
            )
        correction = torch.linalg.lstsq(gauge, -offset.reshape(-1, 1)).solution[:, 0]
        offset = offset + (gauge @ correction).reshape(len(rpcs), 2)
        position = position - correction
    residual, _jacobian = _residuals(
        rpcs, origin, view_index, point_index, position, offset, observed
    )
    error = torch.zeros(position.shape[0], dtype=torch.float64).scatter_reduce(
        0, point_index, residual.norm(dim=-1), reduce="amax", include_self=False
    )
    return offset.numpy(), _geodetic(origin, position).numpy(), error.numpy()


def bundle_adjust_rpcs(
    images: list[np.ndarray],
    rpcs: list[RPCModel],
    origin: Tensor,
    east_m: float,
    north_m: float,
    *,
    match_height: tuple[float, float] = MATCH_HEIGHT,
    min_parallax: float = 0.2,
    max_error: float = 2.0,
) -> tuple[list[tuple[float, float]], np.ndarray]:
    """Per-view ``(column, row)`` offsets and the kept tie points.

    ``images`` are the grayscale frames the RPC pixel coordinates address.
    OpenCV SIFT is required. A missing SIFT build stops the run.
    """

    if len(images) != len(rpcs) or len(rpcs) < 2:
        raise ValueError(
            "Bundle adjustment needs one image per RPC and at least two views"
        )
    reference = float(np.mean(match_height))
    view, pixel, point, start = _match(
        images, rpcs, origin, east_m, north_m, reference, min_parallax
    )
    keep = np.ones(len(start), dtype=bool)
    state = np.asarray(start, dtype=np.float64)
    offset = np.zeros((len(rpcs), 2), dtype=np.float64)
    geodetic = np.zeros((len(start), 3), dtype=np.float64)
    error = np.zeros(len(start), dtype=np.float64)
    for round_index in range(2):
        alive = keep[point]
        remap = np.cumsum(keep) - 1
        offset, solved, error = solve_tie_points(
            rpcs,
            origin,
            view[alive],
            pixel[alive],
            remap[point[alive]],
            state[keep],
        )
        geodetic = np.zeros((len(keep), 3), dtype=np.float64)
        geodetic[keep] = solved
        state = _enh(origin, geodetic)
        if round_index == 0:
            kept_ids = np.flatnonzero(keep)
            keep[kept_ids[error > max_error]] = False
    surviving = np.zeros(len(keep), dtype=bool)
    surviving[np.flatnonzero(keep)] = error <= max_error
    return (
        [(float(item[0]), float(item[1])) for item in offset],
        geodetic[surviving],
    )


def metres_per_degree(latitude: float) -> tuple[float, float]:
    """East and north metres per degree on the flat tile frame."""

    return 111320.0 * math.cos(math.radians(latitude)), 110540.0


def flat_corner_windows(
    rpcs: list[RPCModel],
    sizes: list[tuple[int, int]],
    origin: Tensor,
    east_m: float,
    north_m: float,
    height_range: tuple[float, float],
    margin_px: int,
) -> list[tuple[int, int, int, int]]:
    """Per-view window around the flat-frame box corners, plus ``margin_px``.

    Columns and rows are ``[start, stop)``. The corners use 111320 cos(latitude)
    and 110540 metres per degree, at every height in ``height_range``.
    """

    longitude, latitude, _altitude = (float(item) for item in origin.detach().cpu())
    east_scale, north_scale = metres_per_degree(latitude)
    corners = [
        [
            longitude + east_sign * east_m / east_scale,
            latitude + north_sign * north_m / north_scale,
            height,
        ]
        for east_sign in (-1.0, 1.0)
        for north_sign in (-1.0, 1.0)
        for height in height_range
    ]
    geodetic = torch.tensor(corners, dtype=torch.float64)
    windows = []
    for rpc, (width, height) in zip(rpcs, sizes):
        pixels = rpc_project(rpc, geodetic).numpy()
        column0, row0 = np.maximum(np.floor(pixels.min(0)).astype(int) - margin_px, 0)
        column1, row1 = np.minimum(
            np.ceil(pixels.max(0)).astype(int) + margin_px, [width, height]
        )
        if column0 >= column1 or row0 >= row1:
            raise ValueError(
                f"Empty flat match window {(int(column0), int(row0), int(column1), int(row1))}"
            )
        windows.append((int(column0), int(row0), int(column1), int(row1)))
    return windows


def bundle_adjust_rgb_luminance(
    images: list[np.ndarray],
    rpcs: list[RPCModel],
    origin: Tensor,
    east_m: float,
    north_m: float,
) -> tuple[list[tuple[float, float]], np.ndarray]:
    """Tie-point solve on Rec.709 luminance in the flat tile frame.

    ``images`` are ``[H, W, 3]`` in red, green, blue order, and the RPC pixel
    coordinates address those images. A pixel with any zero channel is dropped.
    Matching and the Huber update follow the flat-earth tie solve.
    :func:`bundle_adjust_rpcs` is unchanged.
    """

    frames = [_luminance_frame(image) for image in images]
    reference = float(np.mean(MATCH_HEIGHT))
    view, pixel, point, start = _match_flat(
        frames, rpcs, origin, east_m, north_m, reference
    )
    # Each round starts on the match plane. The gauge is the mean of that
    # height; warming up from the previous heights moves the gauge.
    start = np.asarray(start, dtype=np.float64)
    keep = np.ones(len(start), dtype=bool)
    offset = np.zeros((len(rpcs), 2), dtype=np.float64)
    solved = np.zeros((0, 3), dtype=np.float64)
    error = np.zeros(0, dtype=np.float64)
    for round_index in range(2):
        alive = keep[point]
        remap = np.cumsum(keep) - 1
        offset, solved, error = _solve_flat(
            rpcs,
            origin,
            view[alive],
            pixel[alive],
            remap[point[alive]],
            start[keep],
        )
        if round_index == 0:
            kept_ids = np.flatnonzero(keep)
            keep[kept_ids[error > 2.0]] = False
    return (
        [(float(item[0]), float(item[1])) for item in offset],
        solved[error <= 2.0],
    )


def _luminance_frame(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float64)
    if array.ndim != 3 or array.shape[-1] < 3:
        raise ValueError(
            f"Luminance bundle adjustment expects [H, W, >=3], got {array.shape}"
        )
    rgb = array[..., :3]
    valid = (rgb > 0).all(axis=-1)
    luminance = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.where(valid, luminance, np.nan).astype(np.float32)


def _solve_flat(
    rpcs: list[RPCModel],
    origin: Tensor,
    view: np.ndarray,
    pixel: np.ndarray,
    point: np.ndarray,
    start: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Newton in flat east, north, and ellipsoidal height."""

    longitude, latitude, _height = (float(item) for item in origin.detach().cpu())
    east_scale, north_scale = metres_per_degree(latitude)
    view_index = torch.as_tensor(view, dtype=torch.long)
    point_index = torch.as_tensor(point, dtype=torch.long)
    observed = torch.as_tensor(pixel, dtype=torch.float64)
    position = torch.as_tensor(start, dtype=torch.float64).clone()
    offset = torch.zeros(len(rpcs), 2, dtype=torch.float64)
    to_degree = torch.tensor(
        [1.0 / east_scale, 1.0 / north_scale, 1.0], dtype=torch.float64
    )
    base = torch.tensor([longitude, latitude, 0.0], dtype=torch.float64)
    gauge = _flat_gauge(
        rpcs, longitude, latitude, float(position[:, 2].mean()), to_degree
    )

    def residuals(*, with_jacobian: bool = True) -> tuple[Tensor, Tensor | None]:
        geodetic = base + position[point_index] * to_degree
        predicted = torch.empty_like(observed)
        jacobian = (
            torch.empty(observed.shape[0], 2, 3, dtype=torch.float64)
            if with_jacobian
            else None
        )
        for index, rpc in enumerate(rpcs):
            selected = view_index == index
            if not bool(selected.any()):
                continue
            if with_jacobian:
                pixels, geographic = rpc_project(rpc, geodetic[selected], jacobian=True)
                predicted[selected] = pixels
                jacobian[selected] = geographic * to_degree
            else:
                predicted[selected] = rpc_project(rpc, geodetic[selected])
        return predicted + offset[view_index] - observed, jacobian

    for _ in range(40):
        residual, jacobian = residuals()
        weight = (1.0 / residual.norm(dim=-1).clamp_min(1.0))[:, None, None]
        normal = torch.zeros(position.shape[0], 3, 3, dtype=torch.float64)
        rhs = torch.zeros(position.shape[0], 3, dtype=torch.float64)
        weighted = weight * jacobian.transpose(1, 2)
        normal.index_add_(0, point_index, weighted @ jacobian)
        rhs.index_add_(0, point_index, (weighted @ residual[..., None])[..., 0])
        position = position - torch.linalg.solve(
            normal + 1e-2 * torch.eye(3, dtype=torch.float64), rhs
        )
        residual, _jacobian = residuals(with_jacobian=False)
        point_weight = 1.0 / residual.norm(dim=-1).clamp_min(1.0)
        for index in range(len(rpcs)):
            selected = view_index == index
            if not bool(selected.any()):
                continue
            offset[index] = (
                offset[index]
                - (point_weight[selected, None] * residual[selected]).sum(0)
                / point_weight[selected].sum()
            )
        correction = torch.linalg.lstsq(gauge, -offset.reshape(-1, 1)).solution[:, 0]
        offset = offset + (gauge @ correction).reshape(len(rpcs), 2)
        position = position - correction
    residual, _jacobian = residuals(with_jacobian=False)
    error = torch.zeros(position.shape[0], dtype=torch.float64).scatter_reduce(
        0, point_index, residual.norm(dim=-1), reduce="amax", include_self=False
    )
    geodetic = (base + position * to_degree).numpy()
    return offset.numpy(), geodetic, error.numpy()


def _flat_gauge(
    rpcs: list[RPCModel],
    longitude: float,
    latitude: float,
    height: float,
    to_degree: Tensor,
) -> Tensor:
    rows = []
    point = torch.tensor([[longitude, latitude, height]], dtype=torch.float64)
    for rpc in rpcs:
        _pixels, geographic = rpc_project(rpc, point, jacobian=True)
        rows.append(geographic[0] * to_degree)
    return torch.cat(rows, dim=0)


def _match_flat(
    images: list[np.ndarray],
    rpcs: list[RPCModel],
    origin: Tensor,
    east_m: float,
    north_m: float,
    height: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from scipy.ndimage import map_coordinates

    cv2 = _sift_module()
    longitude, latitude, _altitude = (float(item) for item in origin.detach().cpu())
    east_scale, north_scale = metres_per_degree(latitude)
    axis = np.arange(-east_m + ORTHO_RESOLUTION_M / 2.0, east_m, ORTHO_RESOLUTION_M)
    east_grid, north_grid = np.meshgrid(axis, axis[::-1])
    plane = torch.tensor(
        np.stack(
            (
                longitude + east_grid / east_scale,
                latitude + north_grid / north_scale,
                np.full(east_grid.shape, height),
            ),
            axis=-1,
        ).reshape(-1, 3),
        dtype=torch.float64,
    )
    sift = cv2.SIFT_create(nfeatures=8000)
    features = []
    for image, rpc in zip(images, rpcs):
        pixels = rpc_project(rpc, plane).numpy().reshape(*east_grid.shape, 2)
        ortho = map_coordinates(
            np.asarray(image, dtype=np.float64),
            [pixels[..., 1], pixels[..., 0]],
            order=1,
            cval=np.nan,
        )
        valid = np.isfinite(ortho)
        mask = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8))
        keypoints, descriptors = sift.detectAndCompute(_u8(ortho, valid), mask)
        points = (
            np.float32([key.pt for key in keypoints])
            if keypoints
            else np.zeros((0, 2), dtype=np.float32)
        )
        features.append((points, descriptors))

    def to_ground(
        model: RPCModel, samples: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        east = -east_m + ORTHO_RESOLUTION_M / 2.0 + samples[:, 0] * ORTHO_RESOLUTION_M
        north = east_m - ORTHO_RESOLUTION_M / 2.0 - samples[:, 1] * ORTHO_RESOLUTION_M
        geodetic = torch.tensor(
            np.stack(
                (
                    longitude + east / east_scale,
                    latitude + north / north_scale,
                    np.full_like(east, height),
                ),
                axis=-1,
            ),
            dtype=torch.float64,
        )
        return rpc_project(model, geodetic).numpy(), np.stack((east, north), axis=-1)

    view_index, pixels, start = [], [], []
    for left, right in combinations(range(len(rpcs)), 2):
        left_points, left_desc = features[left]
        right_points, right_desc = features[right]
        if (
            left_desc is None
            or right_desc is None
            or len(left_points) < 2
            or len(right_points) < 2
        ):
            continue
        pairs = cv2.BFMatcher().knnMatch(left_desc, right_desc, k=2)
        good = [
            first
            for first, second in (pair for pair in pairs if len(pair) == 2)
            if first.distance < 0.75 * second.distance
        ]
        if len(good) < 8:
            continue
        left_match = left_points[[item.queryIdx for item in good]]
        right_match = right_points[[item.trainIdx for item in good]]
        _model, inliers = cv2.estimateAffinePartial2D(
            left_match, right_match, ransacReprojThreshold=40, maxIters=5000
        )
        if inliers is None:
            continue
        inliers = inliers.ravel().astype(bool)
        centre = torch.tensor([[longitude, latitude, height]], dtype=torch.float64)
        _left_pixels, left_jac = rpc_project(rpcs[left], centre, jacobian=True)
        _right_pixels, right_jac = rpc_project(rpcs[right], centre, jacobian=True)
        if float(torch.linalg.norm(left_jac[0, :, 2] - right_jac[0, :, 2])) < 0.2:
            continue
        left_pixels, left_ground = to_ground(rpcs[left], left_match[inliers])
        right_pixels, right_ground = to_ground(rpcs[right], right_match[inliers])
        view_index.extend(
            (np.full(len(left_pixels), left), np.full(len(right_pixels), right))
        )
        pixels.extend((left_pixels, right_pixels))
        start.append(
            np.column_stack(
                (
                    (left_ground + right_ground) / 2.0,
                    np.full(len(left_ground), height),
                )
            )
        )
    if not start:
        raise RuntimeError("No view pair produced enough tie points")
    blocks = []
    cursor = 0
    for block in start:
        index = np.arange(cursor, cursor + len(block))
        blocks.extend((index, index))
        cursor += len(block)
    return (
        np.concatenate(view_index),
        np.concatenate(pixels),
        np.concatenate(blocks),
        np.concatenate(start),
    )


def _match(
    images: list[np.ndarray],
    rpcs: list[RPCModel],
    origin: Tensor,
    east_m: float,
    north_m: float,
    height: float,
    min_parallax: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cv2 = _sift_module()
    east_axis = np.arange(
        -east_m + ORTHO_RESOLUTION_M / 2.0, east_m, ORTHO_RESOLUTION_M
    )
    north_axis = np.arange(
        north_m - ORTHO_RESOLUTION_M / 2.0, -north_m, -ORTHO_RESOLUTION_M
    )
    if east_axis.size < 8 or north_axis.size < 8:
        raise ValueError("The scene box is smaller than the 0.5 m match grid")
    sift = cv2.SIFT_create(nfeatures=8000)
    features = []
    for image, rpc in zip(images, rpcs):
        ortho = _ortho(image, rpc, origin, east_axis, north_axis, height)
        valid = np.isfinite(ortho)
        mask = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8))
        keypoints, descriptors = sift.detectAndCompute(_u8(ortho, valid), mask)
        points = (
            np.float32([key.pt for key in keypoints])
            if keypoints
            else np.zeros((0, 2), dtype=np.float32)
        )
        features.append((points, descriptors))

    view_index, pixels, start = [], [], []
    for left, right in combinations(range(len(rpcs)), 2):
        baseline = _parallax(rpcs[left], rpcs[right], origin, height)
        if baseline < min_parallax:
            continue
        left_points, left_desc = features[left]
        right_points, right_desc = features[right]
        if left_desc is None or right_desc is None:
            continue
        pairs = cv2.BFMatcher().knnMatch(left_desc, right_desc, k=2)
        good = [
            first
            for first, second in (pair for pair in pairs if len(pair) == 2)
            if first.distance < 0.75 * second.distance
        ]
        if len(good) < 8:
            continue
        left_xy = left_points[[item.queryIdx for item in good]]
        right_xy = right_points[[item.trainIdx for item in good]]
        _model, inliers = cv2.estimateAffinePartial2D(
            left_xy, right_xy, ransacReprojThreshold=40, maxIters=5000
        )
        if inliers is None:
            continue
        inliers = inliers.ravel().astype(bool)
        left_geo, left_enh = _ortho_to_scene(
            left_xy[inliers], origin, east_axis, north_axis, height, rpcs[left]
        )
        right_geo, right_enh = _ortho_to_scene(
            right_xy[inliers], origin, east_axis, north_axis, height, rpcs[right]
        )
        view_index.extend(
            (np.full(len(left_geo), left), np.full(len(right_geo), right))
        )
        pixels.extend((left_geo, right_geo))
        start.append(
            np.c_[
                (left_enh[:, :2] + right_enh[:, :2]) / 2.0,
                np.full(len(left_enh), height),
            ]
        )
    if not start:
        raise RuntimeError(
            "Bundle adjustment found no view pair with enough stereo baseline and matches"
        )
    view = np.concatenate(view_index)
    missing = [index for index in range(len(rpcs)) if not np.any(view == index)]
    if missing:
        raise RuntimeError(f"Bundle adjustment left views {missing} without tie points")
    blocks = []
    cursor = 0
    for block in start:
        index = np.arange(cursor, cursor + len(block))
        blocks.extend((index, index))
        cursor += len(block)
    return view, np.concatenate(pixels), np.concatenate(blocks), np.concatenate(start)


def _sift_module():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "Tie-point bundle adjustment needs OpenCV SIFT. "
            'Install it with pip install "gsplat[satellite]".'
        ) from exc
    if not hasattr(cv2, "SIFT_create"):
        raise ImportError(
            "This OpenCV build has no SIFT, so the tie-point adjustment cannot run. "
            "Install opencv-python-headless."
        )
    return cv2


def _gray(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float64)
    if array.ndim == 3:
        return array.mean(axis=-1)
    return array


def _u8(ortho: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if not np.any(valid):
        return np.zeros(ortho.shape, dtype=np.uint8)
    low, high = np.percentile(ortho[valid], [1, 99])
    scaled = (np.nan_to_num(ortho) - low) / max(high - low, 1e-6) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _ortho(
    image: np.ndarray,
    rpc: RPCModel,
    origin: Tensor,
    east_axis: np.ndarray,
    north_axis: np.ndarray,
    height: float,
) -> np.ndarray:
    gray = _gray(image)
    east, north = np.meshgrid(east_axis, north_axis)
    flat_east = torch.tensor(east.reshape(-1), dtype=torch.float64)
    flat_north = torch.tensor(north.reshape(-1), dtype=torch.float64)
    pixels = _project_enh(
        rpc,
        origin,
        flat_east,
        flat_north,
        torch.full_like(flat_east, height),
    )
    texture = torch.tensor(gray, dtype=torch.float32)[None, None]
    grid = torch.stack(
        (
            pixels[:, 0] / max((gray.shape[1] - 1) / 2.0, 1e-6) - 1.0,
            pixels[:, 1] / max((gray.shape[0] - 1) / 2.0, 1e-6) - 1.0,
        ),
        dim=-1,
    ).float()
    sampled = F.grid_sample(
        texture, grid[None, None], align_corners=True, padding_mode="zeros"
    )[0, 0, 0]
    finite = (
        (pixels[:, 0] >= 0)
        & (pixels[:, 0] <= gray.shape[1] - 1)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] <= gray.shape[0] - 1)
    )
    values = sampled.double().numpy().reshape(north.shape)
    values[~finite.numpy().reshape(north.shape)] = np.nan
    return values


def _ortho_to_scene(
    ortho_pixels: np.ndarray,
    origin: Tensor,
    east_axis: np.ndarray,
    north_axis: np.ndarray,
    height: float,
    rpc: RPCModel,
) -> tuple[np.ndarray, np.ndarray]:
    east = east_axis[0] + ortho_pixels[:, 0] * ORTHO_RESOLUTION_M
    north = north_axis[0] - ortho_pixels[:, 1] * ORTHO_RESOLUTION_M
    enh = np.stack((east, north, np.full(len(east), height)), axis=-1)
    pixels = _project_enh(
        rpc,
        origin,
        torch.tensor(east, dtype=torch.float64),
        torch.tensor(north, dtype=torch.float64),
        torch.full((len(east),), height, dtype=torch.float64),
    )
    return pixels.numpy(), enh


def _parallax(left: RPCModel, right: RPCModel, origin: Tensor, height: float) -> float:
    base = _project_enh(
        left,
        origin,
        torch.zeros(1, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        torch.tensor([height], dtype=torch.float64),
        jacobian=True,
    )[1][0, :, 2]
    other = _project_enh(
        right,
        origin,
        torch.zeros(1, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        torch.tensor([height], dtype=torch.float64),
        jacobian=True,
    )[1][0, :, 2]
    return float(torch.linalg.norm(base - other))


def _residuals(
    rpcs: list[RPCModel],
    origin: Tensor,
    view: Tensor,
    point: Tensor,
    position: Tensor,
    offset: Tensor,
    observed: Tensor,
) -> tuple[Tensor, Tensor]:
    predicted = torch.empty_like(observed)
    jacobian = torch.empty(observed.shape[0], 2, 3, dtype=torch.float64)
    for index, rpc in enumerate(rpcs):
        selected = view == index
        if not bool(selected.any()):
            continue
        state = position[point[selected]]
        pixels, jac = _project_enh(
            rpc, origin, state[:, 0], state[:, 1], state[:, 2], jacobian=True
        )
        predicted[selected] = pixels
        jacobian[selected] = jac
    return predicted + offset[view] - observed, jacobian


def _gauge(rpcs: list[RPCModel], origin: Tensor, height: float) -> Tensor:
    rows = []
    for rpc in rpcs:
        _pixels, jac = _project_enh(
            rpc,
            origin,
            torch.zeros(1, dtype=torch.float64),
            torch.zeros(1, dtype=torch.float64),
            torch.tensor([height], dtype=torch.float64),
            jacobian=True,
        )
        rows.append(jac[0])
    return torch.cat(rows, dim=0)


def _project_enh(
    rpc: RPCModel,
    origin: Tensor,
    east: Tensor,
    north: Tensor,
    height: Tensor,
    *,
    jacobian: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Project east, north, and ellipsoidal height. Jacobian is pixels per metre."""

    horizontal = torch.stack((east, north, torch.zeros_like(east)), dim=-1)
    moved_east = torch.stack((east + 1.0, north, torch.zeros_like(east)), dim=-1)
    moved_north = torch.stack((east, north + 1.0, torch.zeros_like(east)), dim=-1)
    base = enu_to_geodetic(horizontal, origin)
    step_east = enu_to_geodetic(moved_east, origin)
    step_north = enu_to_geodetic(moved_north, origin)
    geodetic = torch.stack((base[:, 0], base[:, 1], height), dim=-1)
    if not jacobian:
        return rpc_project(rpc, geodetic)
    pixels, geographic = rpc_project(rpc, geodetic, jacobian=True)
    metric = geographic.new_empty(geographic.shape)
    metric[..., 0] = (
        geographic[..., 0] * (step_east[:, 0] - base[:, 0])[:, None]
        + geographic[..., 1] * (step_east[:, 1] - base[:, 1])[:, None]
    )
    metric[..., 1] = (
        geographic[..., 0] * (step_north[:, 0] - base[:, 0])[:, None]
        + geographic[..., 1] * (step_north[:, 1] - base[:, 1])[:, None]
    )
    metric[..., 2] = geographic[..., 2]
    return pixels, metric


def _geodetic(origin: Tensor, enh: Tensor) -> Tensor:
    horizontal = torch.stack(
        (enh[:, 0], enh[:, 1], torch.zeros_like(enh[:, 0])), dim=-1
    )
    base = enu_to_geodetic(horizontal, origin)
    return torch.stack((base[:, 0], base[:, 1], enh[:, 2]), dim=-1)


def _enh(origin: Tensor, geodetic: np.ndarray) -> np.ndarray:
    """East, north, and ellipsoidal height. East and north use the origin altitude."""

    points = torch.tensor(np.asarray(geodetic), dtype=torch.float64)
    surface = points.clone()
    surface[:, 2] = float(origin.detach().double().cpu()[2])
    planar = geodetic_to_enu(surface, origin.detach().double().cpu())
    return np.stack(
        (planar[:, 0].numpy(), planar[:, 1].numpy(), points[:, 2].numpy()), axis=-1
    )
