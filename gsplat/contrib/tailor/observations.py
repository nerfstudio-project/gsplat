# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraObservation:
    """One training view of a shared SfM point cloud.

    ``point_rows`` indexes the cloud's XYZ array and may be empty. The camera
    ``center`` is in the same world frame. Focal lengths are in pixels of the
    full training image, after any resizing and undistortion.
    """

    image_name: str
    center: np.ndarray
    point_rows: np.ndarray
    fx: float
    fy: float
    width: int
    height: int
