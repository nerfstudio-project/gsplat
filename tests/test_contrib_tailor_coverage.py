# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

import numpy as np
import pytest

from gsplat.contrib.tailor import CameraObservation, compute_coverage


def _view(name, rows, center=(0, 0, 0), *, width=100, height=100, fx=100, fy=100):
    return CameraObservation(
        image_name=name,
        center=np.array(center, dtype=float),
        point_rows=np.array(rows, dtype=np.int32),
        width=width,
        height=height,
        fx=fx,
        fy=fy,
    )


def test_distinct_bins_and_empty_view():
    points = np.array([[0, 0, 1], [0, 0, 1.001], [0, 0, 3], [np.nan] * 3])
    views = [
        _view("wide", [2, 0, 1, 0], fx=101, fy=101),
        _view("empty", []),
        _view("close", [0]),
    ]
    result = compute_coverage(points, views)
    # The two near points occupy one shared bin. Only wide sees the far bin.
    assert result.weights_by_filename == {"wide": 0.75, "empty": 0.0, "close": 0.5}
    assert result.exploration_cap == 7755


def test_transitive_overlap_and_disconnected_capture():
    # Identical coordinates only share bins within a connected component.
    points = np.array([[1, 0, 0]] * 3)
    views = [
        _view("left", [0]),
        _view("separate", [2]),
        _view("right", [1]),
        _view("bridge", [0, 1]),
    ]
    result = compute_coverage(points, views)
    assert list(result.weights_by_filename) == [v.image_name for v in views]
    assert list(result.weights_by_filename.values()) == [1 / 3, 1, 1 / 3, 1 / 3]
    assert result.exploration_cap == 12407  # Round once across both components.


def test_six_directions_in_one_voxel():
    centers = np.vstack([np.eye(3), -np.eye(3)])
    views = [_view(str(i), [0], center) for i, center in enumerate(centers)]
    result = compute_coverage(np.zeros((1, 3)), views)
    assert result.weights_by_filename == {v.image_name: 1.0 for v in views}
    assert result.exploration_cap == 37222


def test_collinear_cameras_use_the_observed_span():
    # The camera line defines one axis, the point supplies the second.
    # In world coordinates all three rays would have the same dominant axis.
    centers = [(-0.28, 1.04, 0), (-0.2, 1.1, 0), (0.6, 1.7, 0)]
    views = [_view(str(i), [0], center) for i, center in enumerate(centers)]
    result = compute_coverage(np.zeros((1, 3)), views)
    assert result.weights_by_filename == {"0": 0.5, "1": 0.5, "2": 1.0}


def test_nearly_planar_cameras_with_distinct_principal_axes():
    # The small third variance still has a well-defined axis and sign.
    centers = [(1, 1, 0), (0, 3, 1e-9), (4, 4, 2e-9), (2, 1, 1e-9)]
    views = [_view(str(i), [0], center) for i, center in enumerate(centers)]
    result = compute_coverage(np.zeros((1, 3)), views)
    assert list(result.weights_by_filename.values()) == [1 / 3, 1, 1 / 3, 1 / 3]


def test_focal_normalization_and_uniform_resize():
    points = np.array([[1.01, 0, 0], [1.03, 0, 0], [1.07, 0, 0]])
    views = [
        _view("a", [0, 1], width=200, height=50, fx=204, fy=51),
        _view("b", [0, 2], width=100, height=25, fx=26, fy=6.5),
    ]
    # Equal point shares and normalized depths 1 and 4 give width 0.05.
    # Both points in a fall in [1, 1.05), while b sees two bins.
    result = compute_coverage(points, views)
    assert result.weights_by_filename == {"a": 0.5, "b": 0.75}
    assert result.exploration_cap == 5428
    resized = [
        replace(v, width=2 * v.width, height=2 * v.height, fx=2 * v.fx, fy=2 * v.fy)
        for v in views
    ]
    larger = compute_coverage(points, resized)
    assert larger.weights_by_filename == result.weights_by_filename
    assert larger.exploration_cap == 10856


def test_camera_overlap_sets_the_voxel_scale():
    points = np.array([[1, 0, 0], [1.03, 0, 0], [1.06, 0, 0]])
    views = [
        _view("a", [0, 1, 2], fx=200, fy=200),
        _view("b", [0], fx=10, fy=10),
        _view("c", [0], fx=10, fy=10),
    ]
    # a's point share (7/9) exceeds b and c's combined (2/3), so a sets
    # the scale. Its three points occupy separate bins.
    result = compute_coverage(points, views)
    assert result.weights_by_filename == pytest.approx(
        {"a": 7 / 9, "b": 1 / 3, "c": 1 / 3}
    )


def test_similarity_and_duplicate_views():
    points = np.random.default_rng(42).normal(size=(40, 3))
    centers = [(3, 1, 0), (0, 4, 1), (-2, 0, 4), (1, 3, 2)]
    views = [_view(str(i), range(len(points)), c) for i, c in enumerate(centers)]
    result = compute_coverage(points, views)
    rotation, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))

    def transform(x):
        return 2.5 * (x @ rotation) + [1, -3, 5]

    moved = [replace(v, center=transform(v.center)) for v in views]
    assert compute_coverage(transform(points), moved) == result

    copies = [replace(v, image_name=v.image_name + ".copy") for v in views]
    repeated = compute_coverage(points, views + copies)
    assert repeated.exploration_cap == result.exploration_cap
    for name, weight in result.weights_by_filename.items():
        assert repeated.weights_by_filename[name] == weight / 2
        assert repeated.weights_by_filename[name + ".copy"] == weight / 2


@pytest.mark.parametrize(
    "views, message",
    [
        ([], "observation"),
        ([_view("empty", [])], "observation"),
        ([_view("a", [0]), _view("a", [0])], "unique"),
        ([_view("a", [-1])], "out of bounds"),
        ([_view("a", [0], fx=0)], "focal"),
        ([_view("a", [0], width=0)], "dimensions"),
        ([_view("a", [0], center=(1, 0, 0))], "scale"),
    ],
)
def test_invalid_capture(views, message):
    with pytest.raises(ValueError, match=message):
        compute_coverage(np.array([[1, 0, 0]]), views)
