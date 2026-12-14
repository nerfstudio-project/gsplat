# SPDX-License-Identifier: Apache-2.0
"""Experimental scene-based Gaussian budgets."""

from .observations import CameraObservation
from .strategy import TailorStrategy
from .view_coverage import ViewCoverage, compute_coverage

__all__ = ["CameraObservation", "TailorStrategy", "ViewCoverage", "compute_coverage"]
