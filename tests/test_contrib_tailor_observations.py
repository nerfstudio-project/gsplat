# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from examples.datasets.tailor import training_observations


@pytest.fixture
def trainset(tmp_path):
    names = ["held.JPG", "left.JPG", "empty.JPG", "rig/right.JPG"]
    paths = [tmp_path / f"{i}.png" for i in range(len(names))]
    for path, size in zip(paths, [(24, 16), (13, 9), (12, 8), (20, 14)]):
        Image.new("RGB", size).save(path)

    poses = np.tile(np.eye(4), (len(names), 1, 1))
    poses[:, :3, 3] = [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]]
    parser = SimpleNamespace(
        image_names=names,
        image_paths=paths,
        camtoworlds=poses,
        camera_ids=[4, 8, 8, 17],
        Ks_dict={4: np.eye(3), 8: np.diag([9, 10, 1]), 17: np.diag([15, 16, 1])},
        imsize_dict={4: (24, 16), 8: (12, 8), 17: (14, 11)},
        roi_undist_dict={17: (2, 1, 14, 11)},
        point_indices={"held.JPG": [9], "left.JPG": [6], "rig/right.JPG": [2, 6, 6]},
    )
    return SimpleNamespace(
        parser=parser, indices=np.array([3, 2, 1]), split="train", patch_size=None
    )


def test_training_observations_follow_dataset_order(trainset):
    views = training_observations(trainset)
    assert [(v.image_name, v.width, v.height, v.fx, v.fy) for v in views] == [
        ("rig/right.JPG", 14, 11, 15, 16),  # Undistorted ROI.
        ("empty.JPG", 12, 8, 9, 10),
        ("left.JPG", 13, 9, 9, 10),  # Resized file differs from the nominal size.
    ]
    np.testing.assert_array_equal(
        [v.center for v in views], [[3, 4, 5], [2, 3, 4], [1, 2, 3]]
    )
    assert [v.point_rows.tolist() for v in views] == [[2, 6], [], [6]]
    assert all(np.issubdtype(v.point_rows.dtype, np.integer) for v in views)


def test_held_out_observations_do_not_affect_training_views(trainset):
    before = training_observations(trainset)
    trainset.parser.point_indices["held.JPG"] = [2, 6, 10]
    trainset.parser.camtoworlds[0, :3, 3] = 100
    after = training_observations(trainset)
    np.testing.assert_equal([vars(v) for v in before], [vars(v) for v in after])


@pytest.mark.parametrize("split, patch_size", [("val", None), ("train", 4)])
def test_requires_full_training_views(trainset, split, patch_size):
    trainset.split = split
    trainset.patch_size = patch_size
    with pytest.raises(ValueError, match="training split with patch_size=None"):
        training_observations(trainset)
