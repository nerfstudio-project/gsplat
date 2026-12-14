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
from gsplat.strategy.ops import duplicate, remove, split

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


def _select_parents(
    grad2d: torch.Tensor, count: torch.Tensor, headroom: int
) -> torch.Tensor:
    """Select observed parents with the largest finite, positive mean gradients."""
    mean = grad2d / count.clamp_min(1)
    rows = torch.where((count > 0) & torch.isfinite(mean) & (mean > 0))[0]
    if len(rows) <= headroom:
        return rows
    # torch.where yields row order, so tied scores favor earlier rows.
    order = torch.argsort(mean[rows], descending=True, stable=True)
    return rows[order[:headroom]]


@dataclass(kw_only=True)
class TailorStrategy(DefaultStrategy):
    """Rank observed parents by mean projected gradient up to each growth target.

    Pass the starting row count, the coverage-derived cap and the trainer's
    already scaled step counts. Ranking replaces the ``grow_grad2d`` threshold.
    The default strategy accumulates gradients, prunes and resets opacity until
    selection. Higher ``lambda_scale`` values raise the retention threshold.
    """

    initial_count: int
    exploration_cap: int
    max_steps: int
    lambda_scale: float = 1.0
    # TailorGS splits parents larger than 0.1% of the scene scale.
    grow_scale3d: float = 0.001

    def __post_init__(self) -> None:
        _validate_lambda_scale(self.lambda_scale)
        if self.initial_count <= 0 or self.exploration_cap < 0:
            raise ValueError(
                "initial_count must be positive and exploration_cap nonnegative"
            )
        if self.max_steps <= 0 or self.refine_every <= 0 or self.reset_every <= 0:
            raise ValueError("max_steps, refine_every and reset_every must be positive")

        # The teacher is scored at the end of update B (zero-based step B - 1).
        self.selection_step = 4 * self.max_steps // 5 - 1
        self.peak_count = self.initial_count
        self.teacher_count: int | None = None
        self.retained_count: int | None = None
        self.final_count: int | None = None
        stop = min(self.refine_stop_iter, self.selection_step)
        # Match DefaultStrategy's refinement predicate, including reset pauses.
        events = [
            step
            for step in range(0, stop, self.refine_every)
            if step > self.refine_start_iter
            and step % self.reset_every >= self.pause_refine_after_reset
        ]
        if self.initial_count > self.exploration_cap:
            logger.warning(
                "Initial count %d exceeds exploration cap %d. Using %d for growth.",
                self.initial_count,
                self.exploration_cap,
                self.initial_count,
            )
        budget = max(self.exploration_cap - self.initial_count, 0)
        if budget and not events:
            logger.warning("No eligible refinement events before selection.")
        self._targets = {
            step: self.initial_count + budget * event // len(events)
            for event, step in enumerate(events, start=1)
        }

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
            return
        super().step_post_backward(
            params, optimizers, state, step, info, packed=packed, scene=scene
        )
        target = self._targets.get(step)
        if target is not None and len(params["means"]) < target:
            logger.info(
                "Step %d underfilled growth target after pruning (%d of %d rows).",
                step,
                len(params["means"]),
                target,
            )

    @torch.no_grad()
    def _grow_gs(
        self,
        params: dict[str, torch.nn.Parameter] | torch.nn.ParameterDict,
        optimizers: dict[str, torch.optim.Optimizer],
        state: dict[str, Any],
        step: int,
        scene: Scene | None = None,
    ) -> tuple[int, int]:
        headroom = self._targets[step] - len(params["means"])
        if headroom <= 0:
            return 0, 0

        parents = _select_parents(state["grad2d"], state["count"], headroom)
        if len(parents) == 0:
            return 0, 0

        # Each parent adds exactly one row, even if both size tests apply.
        scales = params["scales"][parents].exp().amax(dim=-1)
        large = scales > self.grow_scale3d * state["scene_scale"]
        if step < self.refine_scale2d_stop_iter:
            large |= state["radii"][parents] > self.grow_scale2d
        n_split = int(large.sum().item())
        n_duplicate = len(parents) - n_split
        if n_duplicate:
            mask = torch.zeros_like(state["count"], dtype=torch.bool)
            mask[parents] = ~large
            duplicate(params, optimizers, state, mask, scene=scene)
        if n_split:
            # Duplicate appends rows. Only the original parents may be split.
            mask = torch.zeros_like(state["count"], dtype=torch.bool)
            mask[parents] = large
            split(
                params,
                optimizers,
                state,
                mask,
                revised_opacity=self.revised_opacity,
                scene=scene,
            )
        # DefaultStrategy prunes immediately after growth.
        self.peak_count = max(self.peak_count, len(params["means"]))
        return n_duplicate, n_split
