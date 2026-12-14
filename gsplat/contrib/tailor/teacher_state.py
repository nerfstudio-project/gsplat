# SPDX-License-Identifier: Apache-2.0
"""Store scored Gaussian rows independently of the trainer that produced them."""

from __future__ import annotations

import math
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import torch

_FORMAT = "gsplat.tailor.teacher"
_VERSION = 1


class TeacherFormatError(ValueError):
    """The supplied file is not a Tailor teacher."""


def _validate(state: dict) -> None:
    if not isinstance(state, dict) or state.get("format") != _FORMAT:
        raise TeacherFormatError("Expected a Tailor teacher")
    if state.get("version") != _VERSION:
        raise ValueError("Unsupported Tailor teacher version")

    for key in ("completed", "peak_count", "sh_degree"):
        if not isinstance(state.get(key), int) or state[key] < 0:
            raise ValueError(f"Invalid teacher {key}")
    splats = state.get("splats")
    if not isinstance(splats, dict):
        raise ValueError("Expected a dictionary of teacher splats")
    means = splats.get("means")
    if not torch.is_tensor(means) or means.ndim != 2 or means.shape[1] != 3:
        raise ValueError("Expected an [N, 3] tensor for means")
    n = len(means)
    if n == 0 or n > state["peak_count"]:
        raise ValueError("Invalid Gaussian count")
    scores = state.get("scores")
    if not torch.is_tensor(scores) or scores.shape != (n,):
        raise ValueError("Expected one score per teacher row")
    if scores.is_complex() or not (torch.isfinite(scores) & (scores >= 0)).all():
        raise ValueError("Invalid teacher scores")

    # The active degree at selection can be lower than the stored degree.
    sh = splats.get("shN")
    if not torch.is_tensor(sh) or sh.ndim != 3:
        raise ValueError("Expected an [N, K, 3] tensor for shN")
    degree = math.isqrt(sh.shape[1] + 1) - 1
    if state["sh_degree"] > degree:
        raise ValueError("Invalid active SH degree")
    shapes = {
        "quats": (n, 4),
        "scales": (n, 3),
        "opacities": (n,),
        "sh0": (n, 1, 3),
        "shN": (n, (degree + 1) ** 2 - 1, 3),
    }
    for name, shape in shapes.items():
        if not torch.is_tensor(splats.get(name)) or splats[name].shape != shape:
            raise ValueError(f"Invalid teacher parameter shape for {name}")


def _plain(value):
    # Convert NumPy scalars so the file is readable with weights_only=True.
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def save_teacher(path: Path, state: dict) -> None:
    """Atomically save a teacher before removing any rows.

    Supply the Gaussian state dict in ``splats``, one importance score per row
    in ``scores``, the active ``sh_degree``, the number of ``completed`` updates
    and the ``peak_count`` reached during growth. Additional trainer state must
    be compatible with ``torch.load(weights_only=True)``.
    """
    state = _plain({"format": _FORMAT, "version": _VERSION, **state})
    _validate(state)
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temporary as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def load_teacher(path: Path) -> dict:
    """Load and validate the scored rows on CPU, preserving trainer state."""
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        _validate(state)
    except (
        EOFError,
        pickle.UnpicklingError,
        RuntimeError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
    ) as exc:
        raise ValueError(f"Incomplete or unreadable Tailor teacher {path}") from exc
    return state
