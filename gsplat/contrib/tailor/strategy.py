# SPDX-License-Identifier: Apache-2.0
"""Budgeted Gaussian growth followed by selection and fixed-count refinement."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import remove

from .growth import decay_opacity, grow, growth_schedule, track_statistics

if TYPE_CHECKING:
    from gsplat.scene import Scene

logger = logging.getLogger(__name__)

_RGB_THRESHOLD = 1.0861312095724554e-5


def _validate_lambda_scale(lambda_scale: float) -> None:
    if not math.isfinite(lambda_scale) or lambda_scale <= 0:
        raise ValueError("lambda_scale must be finite and positive")


@torch.no_grad()
def selection_mask(scores: torch.Tensor, lambda_scale: float = 1.0) -> torch.Tensor:
    """Return the rows to keep in the teacher's original order."""
    _validate_lambda_scale(lambda_scale)
    if scores.ndim != 1 or scores.numel() == 0 or scores.is_complex():
        raise ValueError("Expected a nonempty vector of real teacher scores")
    scores = scores.double()
    if not (torch.isfinite(scores) & (scores >= 0)).all():
        raise ValueError("Teacher scores must be finite and nonnegative")

    keep = scores > _RGB_THRESHOLD * lambda_scale
    if not keep.any():
        count = max(1, len(scores) // 10)
        # Stable sorting breaks ties in favor of earlier teacher rows.
        order = torch.argsort(scores, descending=True, stable=True)
        keep[order[:count]] = True
        logger.warning(
            "No scores exceeded the threshold. Keeping the top %d of %d rows.",
            count,
            len(scores),
        )
    return keep


@dataclass(kw_only=True)
class TailorStrategy(DefaultStrategy):
    """Grow from per-pixel opacity gradients, then select and refine a fixed set.

    Set steps_per_epoch to the number of training batches. Growth uses Tailor's
    epoch schedule, independent of DefaultStrategy's refinement intervals.
    """

    initial_count: int
    exploration_cap: int
    max_steps: int
    steps_per_epoch: int = 1
    lambda_scale: float = 1.0
    # TailorGS splits parents larger than 0.1% of the scene scale.
    grow_scale3d: float = 0.001

    def __post_init__(self) -> None:
        _validate_lambda_scale(self.lambda_scale)
        if self.initial_count <= 0 or self.exploration_cap < 0:
            raise ValueError(
                "initial_count must be positive and exploration_cap nonnegative"
            )
        if self.max_steps <= 0 or self.steps_per_epoch <= 0:
            raise ValueError("max_steps and steps_per_epoch must be positive")

        # The teacher is scored at the end of update B (zero-based step B - 1).
        self.selection_step = 4 * self.max_steps // 5 - 1
        self.peak_count = self.initial_count
        self.teacher_count: int | None = None
        self.retained_count: int | None = None
        self.final_count: int | None = None
        self._events = growth_schedule(
            self.max_steps,
            self.steps_per_epoch,
            self.initial_count,
            self.exploration_cap,
        )
        if self.initial_count > self.exploration_cap:
            logger.warning(
                "Initial count %d exceeds exploration cap %d. Using %d for growth.",
                self.initial_count,
                self.exploration_cap,
                self.initial_count,
            )

    def initialize_state(self, scene_scale: float = 1.0) -> dict[str, Any]:
        return {"scene_scale": scene_scale, "stats": None}

    def step_pre_backward(self, params, optimizers, state, step, info) -> None:
        end = (step // self.steps_per_epoch + 1) * self.steps_per_epoch - 1
        event = self._events.get(end)
        if event is not None and event.target is not None:
            track_statistics(params, state, info)

    @torch.no_grad()
    def step_post_backward(
        self,
        params: dict[str, torch.nn.Parameter] | torch.nn.ParameterDict,
        optimizers: dict[str, torch.optim.Optimizer],
        state: dict[str, Any],
        step: int,
        info: dict[str, Any],
        packed: bool = False,
        scene: Scene | None = None,
        *,
        score_fn: Callable[[], torch.Tensor] | None = None,
    ) -> None:
        """Call after the optimizer and schedulers have stepped.

        At ``selection_step``, ``score_fn`` must return one score per current row.
        It runs once, before any rows are removed. For a one-update run the
        boundary is step -1, before the first update.
        """
        if self.teacher_count is not None:
            if step == self.max_steps - 1:
                self.final_count = len(params["means"])
            return
        if step >= self.selection_step:
            if step != self.selection_step or score_fn is None:
                raise ValueError(
                    f"Provide score_fn at selection step {self.selection_step}"
                )
            scores = score_fn()
            if scores.shape != (len(params["means"]),):
                raise ValueError("Expected one score per teacher row")
            keep = selection_mask(scores, self.lambda_scale).to(params["means"].device)
            if not keep.all():
                remove(params, optimizers, state, ~keep, scene=scene)
            self.teacher_count = len(keep)
            self.retained_count = len(params["means"])
            if params["means"].is_cuda:
                torch.cuda.empty_cache()
            return

        event = self._events.get(step)
        if event is None:
            return
        if event.target is not None:
            peak = grow(params, optimizers, state, scene, event, self.grow_scale3d)
            self.peak_count = max(self.peak_count, peak)
            if len(params["means"]) < event.target:
                logger.info(
                    "Step %d underfilled growth target (%d of %d rows).",
                    step,
                    len(params["means"]),
                    event.target,
                )
        if event.decay:
            decay_opacity(params, optimizers)
        if params["means"].is_cuda:
            torch.cuda.empty_cache()
