# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from gsplat.contrib.tailor import CameraObservation

if TYPE_CHECKING:
    from .colmap import Dataset


def training_observations(trainset: Dataset) -> list[CameraObservation]:
    """Read full-view calibration and tracks in the COLMAP training split's order."""
    if trainset.split != "train" or trainset.patch_size is not None:
        raise ValueError("Tailor requires the training split with patch_size=None.")

    parser = trainset.parser
    views = []
    for index in trainset.indices:
        image_name = parser.image_names[index]
        camera_id = parser.camera_ids[index]
        K = parser.Ks_dict[camera_id]
        roi = parser.roi_undist_dict.get(camera_id)
        if roi is None:
            # Resized files can differ from COLMAP's nominal dimensions.
            with Image.open(parser.image_paths[index]) as image:
                width, height = image.size
        else:
            _, _, width, height = roi

        rows = np.asarray(parser.point_indices.get(image_name, ()), dtype=np.int32)
        views.append(
            CameraObservation(
                image_name=image_name,
                center=parser.camtoworlds[index, :3, 3].copy(),
                point_rows=np.unique(rows),
                fx=float(K[0, 0]),
                fy=float(K[1, 1]),
                width=int(width),
                height=int(height),
            )
        )
    return views
