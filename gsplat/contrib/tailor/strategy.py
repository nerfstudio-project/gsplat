# SPDX-License-Identifier: Apache-2.0
"""Budgeted Gaussian growth with gsplat's default refinement operations."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import duplicate, split

if TYPE_CHECKING:
    from gsplat.scene import Scene

logger = logging.getLogger(__name__)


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
    The default strategy still accumulates gradients, prunes and resets opacity.
    """

    initial_count: int
    exploration_cap: int
    max_steps: int

    def __post_init__(self) -> None:
        if self.initial_count <= 0 or self.exploration_cap < 0:
            raise ValueError(
                "initial_count must be positive and exploration_cap nonnegative"
            )
        if self.max_steps <= 0 or self.refine_every <= 0 or self.reset_every <= 0:
            raise ValueError("max_steps, refine_every and reset_every must be positive")

        # The teacher is scored at the end of update B (zero-based step B - 1).
        self.selection_step = 4 * self.max_steps // 5 - 1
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

    def step_post_backward(
        self,
        params: dict[str, torch.nn.Parameter] | torch.nn.ParameterDict,
        optimizers: dict[str, torch.optim.Optimizer],
        state: dict[str, Any],
        step: int,
        info: dict[str, Any],
        packed: bool = False,
        scene: Scene | None = None,
    ) -> None:
        if step >= self.selection_step:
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
        return n_duplicate, n_split
