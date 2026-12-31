# SPDX-License-Identifier: Apache-2.0
"""Estimate the exploration cap from directional coverage of SfM points."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import chain
from typing import Sequence

import numpy as np

from .observations import CameraObservation

_VOXEL_FACTOR = 0.02
_CAP_COEFFICIENT = 62.03708272768537


@dataclass(frozen=True)
class ViewCoverage:
    """Training-view weights for scoring and the Gaussian budget for growth."""

    weights_by_filename: dict[str, float]
    exploration_cap: int


def _point_rows(view: CameraObservation, point_count: int) -> np.ndarray:
    """Return distinct rows in source order, including for non-COLMAP callers."""
    rows = np.asarray(view.point_rows)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
        raise ValueError(f"Expected integer point rows for {view.image_name!r}.")
    if np.any(rows[1:] <= rows[:-1]):
        rows = np.unique(rows)
    if rows.size and (rows[0] < 0 or rows[-1] >= point_count):
        raise ValueError(f"Point row out of bounds for {view.image_name!r}.")
    return rows.astype(np.intp, copy=False)


def _components(tracks: list[np.ndarray], point_count: int):
    """Group cameras by shared points and remap each group's rows to local indices."""
    parents = list(range(len(tracks)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    # Join cameras through each point's first observer to avoid a dense graph.
    first = np.full(point_count, -1, dtype=np.int32)
    new_rows = []
    for i, rows in enumerate(tracks):
        previous = first[rows]
        unseen = rows[previous < 0]
        first[unseen] = i
        new_rows.append(unseen)
        for other in np.unique(previous[previous >= 0]):
            parents[root(other)] = i

    groups = {}
    for i, rows in enumerate(tracks):
        if rows.size:
            groups.setdefault(root(i), []).append(i)

    # Keep both the camera and point order for the fallback frame.
    local = np.empty(point_count, dtype=np.intp)
    for indices in groups.values():
        rows = np.sort(np.concatenate([new_rows[i] for i in indices]))
        local[rows] = np.arange(len(rows))
        yield indices, rows, [local[tracks[i]] for i in indices]


def _ordered_axes(centers: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Gram-Schmidt on centered observations, with zero axes outside their span."""
    scale = max(np.linalg.norm(x, axis=1).max() for x in (centers, points))
    axes = np.zeros((3, 3))
    rank = 0
    for vector in chain(centers, points):
        residual = vector.copy()
        basis = axes[:, :rank]
        for _ in range(2):  # Reorthogonalize nearly dependent vectors.
            residual -= basis @ (basis.T @ residual)
        length = np.linalg.norm(residual)
        if length > 1e-12 * scale:
            axes[:, rank] = residual / length
            rank += 1
            if rank == 3:
                break
    return axes


def _camera_axes(
    centers: np.ndarray, points: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Orient the principal axes using odd moments of the centered cameras."""
    covariance = centers.T @ (weights[:, None] * centers)
    values, axes = np.linalg.eigh(covariance)
    trace = np.trace(covariance)
    if len(centers) < 3 or trace <= 0 or np.min(np.diff(values)) < 1e-9 * trace:
        return _ordered_axes(centers, points)

    axes = axes[:, ::-1].copy()
    for axis in axes.T:
        z = centers @ axis
        variance = weights @ (z * z)
        moment = weights @ (z**3)
        if abs(moment) <= 1e-12 * variance**1.5:
            moment = weights @ (z * np.abs(z))
            if abs(moment) <= 1e-12 * variance:
                return _ordered_axes(centers, points)
        if moment < 0:
            axis *= -1
    return axes


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Take the midpoint when exactly half the mass falls on either side."""
    order = np.argsort(values)
    mass = weights[order].astype(np.longdouble)
    cumulative = np.cumsum(mass / mass.sum())
    left = np.searchsorted(cumulative, 0.5 - 1e-15)
    right = np.searchsorted(cumulative, 0.5 + 1e-15, side="right")
    return float((values[order[left]] + values[order[right]]) / 2)


def _bin_weights(
    points: np.ndarray, centers: np.ndarray, tracks: list[np.ndarray], width: float
) -> list[float]:
    """Average inverse view counts over distinct (voxel, signed ray axis) bins."""
    cells, labels = np.unique(np.floor(points / width), axis=0, return_inverse=True)
    labels = labels.reshape(-1)
    visibility = np.zeros(6 * len(cells), dtype=np.int32)
    bins_by_view = []
    for center, rows in zip(centers, tracks):
        rays = points[rows] - center
        axis = np.argmax(np.abs(rays), axis=1)
        positive = rays[np.arange(len(rows)), axis] >= 0
        bins = np.unique(6 * labels[rows] + 2 * axis + positive)
        visibility[bins] += 1
        bins_by_view.append(bins)
    return [float(np.mean(1.0 / visibility[bins])) for bins in bins_by_view]


def _component_weights(
    points: np.ndarray, views: list[CameraObservation], tracks: list[np.ndarray]
) -> list[float]:
    """Fit a separate voxel grid to each connected set of cameras and points."""
    centers = np.asarray([view.center for view in views], dtype=np.float64)
    if centers.shape != (len(views), 3) or not np.isfinite(centers).all():
        raise ValueError("Expected a finite 3D center for each training camera.")
    if not np.isfinite(points).all():
        raise ValueError("Observed SfM points must be finite.")

    counts = np.zeros(len(points), dtype=np.int32)
    for rows in tracks:
        counts[rows] += 1

    # Discount cameras that mostly repeat other views when fitting the grid.
    shares = np.empty(len(views))
    depths = np.empty(len(views))
    for i, (view, rows) in enumerate(zip(views, tracks)):
        # Match the reference's sequential accumulation in source row order.
        shares[i] = np.cumsum(1.0 / counts[rows])[-1] / len(rows)
        focal = math.sqrt(view.fx * view.fy / (view.width * view.height))
        distances = np.linalg.norm(points[rows] - centers[i], axis=1)
        depths[i] = np.median(distances / focal)

    width = _VOXEL_FACTOR * _weighted_median(depths, shares)
    if not math.isfinite(width) or width <= 0:
        raise ValueError("Each training component needs a positive finite SfM scale.")
    weights = shares / shares.sum()
    origin = weights @ centers
    centers = centers - origin
    points = points - origin
    axes = _camera_axes(centers, points, weights)
    return _bin_weights(points @ axes, centers @ axes, tracks, width)


def compute_coverage(
    points: np.ndarray, views: Sequence[CameraObservation]
) -> ViewCoverage:
    """Compute training-view coverage on CPU from a shared (N, 3) SfM cloud.

    Each view indexes rows of ``points`` in the same frame as its camera center.
    Disconnected captures use independent grids. Views without tracks have zero
    weight, and unobserved points play no part in fitting the grids.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected SfM points with shape (N, 3).")
    names = [view.image_name for view in views]
    if len(set(names)) != len(names):
        raise ValueError("Training image names must be unique.")

    for view in views:
        if view.width <= 0 or view.height <= 0:
            raise ValueError(f"Invalid image dimensions for {view.image_name!r}.")
        if not all(math.isfinite(f) and f > 0 for f in (view.fx, view.fy)):
            raise ValueError(f"Invalid focal lengths for {view.image_name!r}.")

    tracks = [_point_rows(view, len(points)) for view in views]
    if not any(rows.size for rows in tracks):
        raise ValueError("Coverage needs at least one training-view SfM observation.")

    weights = np.zeros(len(views))
    for indices, rows, local_tracks in _components(tracks, len(points)):
        weights[indices] = _component_weights(
            np.asarray(points[rows], dtype=np.float64),
            [views[i] for i in indices],
            local_tracks,
        )
    coverage = math.fsum(
        weight * math.sqrt(view.width * view.height)
        for weight, view in zip(weights, views)
    )
    return ViewCoverage(
        weights_by_filename=dict(zip(names, map(float, weights))),
        exploration_cap=round(_CAP_COEFFICIENT * coverage),
    )
