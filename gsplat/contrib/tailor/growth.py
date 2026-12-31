# SPDX-License-Identifier: Apache-2.0
"""Tailor's growth schedule and opacity-gradient sampling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from gsplat import spherical_harmonics
from gsplat.strategy.ops import duplicate, remove
from gsplat.utils import normalized_quat_to_rotmat


@dataclass(frozen=True)
class GrowthEvent:
    target: int | None
    prune: bool
    decay: bool


def growth_schedule(
    max_steps: int, steps_per_epoch: int, initial_count: int, exploration_cap: int
) -> dict[int, GrowthEvent]:
    """Map the last update of each eligible epoch to its growth operations."""
    epochs = max_steps // steps_per_epoch
    scale = epochs / 150
    first = max(1, round(3 * scale))
    interval = max(1, round(5 * scale))
    grow_every = min(5, interval)
    decay_every = max(1, round(10 * scale))
    prune_from = max(first + 1, round(13 * scale))
    prune_every = math.lcm(5, interval)
    # Keep the trainer's exact selection step even when it falls inside that epoch.
    stop = (4 * epochs // 5 // decay_every) * decay_every + 1
    budget = max(exploration_cap - initial_count, 0)
    events = {}
    for epoch in range(first, stop):
        step = (epoch + 1) * steps_per_epoch - 1
        if step >= 4 * max_steps // 5 - 1:
            break
        grow = epoch % grow_every == 0
        decay = epoch % decay_every == 0
        if grow or decay:
            target = initial_count + budget * (epoch - first) // (stop - first)
            prune = grow and epoch >= prune_from and epoch % prune_every == 0
            events[step] = GrowthEvent(target if grow else None, prune, decay)
    return events


@torch.no_grad()
def track_statistics(params, state: dict[str, Any], info: dict[str, Any]) -> None:
    """Accumulate per-pixel opacity derivatives during a growth epoch."""
    sh = spherical_harmonics(
        info["sh_degree"],
        params["means"],
        torch.linalg.inv_ex(info["camtoworlds"]).inverse,
        torch.cat([params["sh0"], params["shN"]], dim=1),
        masks=(info["radii"] > 0).all(-1),
    )
    # Keep only detached tensors in the hook. The image gradient passes
    # through unchanged to gsplat's ordinary backward.
    inputs = (
        info["means2d"].detach().contiguous(),
        info["conics"].detach().contiguous(),
        info["opacities"].detach().contiguous(),
        info["isect_offsets"].long().contiguous(),
        info["flatten_ids"].contiguous(),
        sh.add_(0.5).clamp_min_(0),
        info["rgb"].detach().contiguous(),
    )
    mask = info.get("masks")
    if mask is not None:
        mask = mask.contiguous()
    tile_size = info["tile_size"]

    @torch.no_grad()
    def collect(grad: Tensor) -> None:
        stats = torch.ops.gsplat.rasterize_opacity_stats(
            *inputs, grad.contiguous(), mask, tile_size
        )
        # The loss averages over views. Undo that factor in the first and
        # second moments so a short last batch has the same per-view weight.
        batch_size = grad.shape[0]
        if batch_size > 1:
            stats[:, 1].mul_(batch_size)
            stats[:, 2].mul_(batch_size**2)
        if state["stats"] is None:
            state["stats"] = stats
        else:
            state["stats"].add_(stats)

    info["rgb"].register_hook(collect)


def _sample_parents(stats: Tensor, opacities: Tensor, budget: int) -> Tensor:
    """Sample without replacement by opacity-weighted gradient variance."""
    if budget <= 0:
        return stats.new_empty((0,), dtype=torch.long)
    count, total, squared, _ = stats.unbind(-1)
    variance = squared / (count + 1) - (total / (count + 1)).square()
    weights = variance * count * opacities.flatten().sigmoid().square()
    rows = torch.where((weights > 0) & torch.isfinite(weights))[0]
    if len(rows) <= budget:
        return rows
    # Exponential sampling also works above torch.multinomial's 2**24 limit.
    weights = weights[rows]
    keys = weights / torch.empty_like(weights).exponential_()
    return rows[keys.topk(budget, sorted=False).indices]


@torch.no_grad()
def grow(
    params, optimizers, state, scene, event: GrowthEvent, split_scale: float
) -> int:
    """Append one child per sampled parent and return the pre-prune count."""
    assert event.target is not None
    stats = state["stats"]
    state["stats"] = None
    if stats is None:
        raise RuntimeError("Missing opacity statistics for Tailor growth")
    n = len(params["means"])
    keep = max(1, int(0.6 * n)) if event.prune else n
    parents = _sample_parents(stats, params["opacities"], event.target - keep)
    if len(parents) == 0:
        return n

    # Duplicate in row order so the parents and their Adam moments survive.
    mask = torch.zeros(n, device=parents.device, dtype=torch.bool)
    mask[parents] = True
    duplicate(params, optimizers, state, mask, scene=scene)
    scales = params["scales"][n:].exp()
    large = scales.amax(-1) > split_scale * state["scene_scale"]
    children = torch.where(large)[0] + n
    std = scales[large]
    rotation = normalized_quat_to_rotmat(F.normalize(params["quats"][children], dim=-1))
    offset = torch.bmm(rotation, (torch.randn_like(std) * std).unsqueeze(-1))
    params["means"][children] += offset.squeeze(-1)
    params["scales"][children] -= math.log(1.6)

    peak = n + len(parents)
    if keep < n:
        # Only the old rows have scores. All new children survive this prune.
        prune = torch.zeros(peak, device=parents.device, dtype=torch.bool)
        prune[:n] = True
        prune[stats[:, 3].topk(keep, sorted=False).indices] = False
        remove(params, optimizers, state, prune, scene=scene)
    return peak


@torch.no_grad()
def decay_opacity(params, optimizers) -> None:
    """Halve opacity and restart Adam without changing the learning rates."""
    opacity = params["opacities"]
    opacity.copy_(torch.logit((opacity.sigmoid() * 0.5).clamp_min_(1 / 128)))
    for optimizer in optimizers.values():
        optimizer.state.clear()
