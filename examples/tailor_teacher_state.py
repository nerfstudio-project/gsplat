# SPDX-License-Identifier: Apache-2.0
"""Capture and restore the simple trainer's state at Tailor selection."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.utils.data import RandomSampler

from gsplat.contrib.tailor.growth import growth_schedule
from gsplat.contrib.tailor.teacher_state import (
    TeacherFormatError,
    load_teacher,
    save_teacher,
)

if TYPE_CHECKING:
    from datasets.colmap import Dataset
    from simple_trainer import Config, Runner


class TrainingSampler(RandomSampler):
    """Keep PyTorch's shuffle order, including its normal RNG consumption."""

    def __init__(self, trainset: Dataset, saved: dict | None = None) -> None:
        super().__init__(trainset)
        self.saved = saved

    def __iter__(self) -> Iterator[int]:
        if self.saved is not None:
            # Finish this epoch, even if it is already exhausted. The next
            # shuffle must wait until after any pending evaluation.
            self.permutation = self.saved["permutation"]
            consumed = self.saved["consumed"]
            self.saved = None
            yield from self.permutation[consumed:]
            return
        self.permutation = list(super().__iter__())
        yield from self.permutation

    @staticmethod
    def consumed(completed: int, size: int, batch_size: int) -> int:
        # At the end of an epoch the saved permutation is exhausted, even
        # when the last batch is short. The next shuffle happens on resume.
        if not completed:
            return 0
        batches = (completed - 1) % math.ceil(size / batch_size) + 1
        return min(batches * batch_size, size)

    def state_dict(self, completed: int, batch_size: int = 1) -> dict:
        # With shuffle=True the default CPU generator seeds each new epoch.
        generator = self.generator or torch.default_generator
        return {
            "permutation": self.permutation,
            "consumed": self.consumed(completed, len(self), batch_size),
            "generator": generator.get_state(),
        }


def data_identity(trainset: Dataset) -> dict:
    """Identify the ordered split and its inputs independently of the root path."""
    parser = trainset.parser
    digest = hashlib.sha256()

    def add(array):
        array = np.ascontiguousarray(array)
        digest.update(f"{array.shape} {array.dtype}".encode())
        digest.update(array)

    add(parser.points)
    add(parser.points_rgb)
    names = []
    for i in trainset.indices:
        name = parser.image_names[i]
        names.append(name)
        camera = parser.camera_ids[i]
        add(parser.camtoworlds[i])
        add(parser.Ks_dict[camera])
        add(parser.params_dict[camera])
        add(parser.roi_undist_dict.get(camera, ()))
        add(parser.point_indices.get(name, ()))
        mask = parser.mask_dict[camera]
        if mask is not None:
            add(mask)
        image = hashlib.sha256()
        with open(parser.image_paths[i], "rb") as f:
            while chunk := f.read(1024 * 1024):
                image.update(chunk)
        digest.update(image.digest())
    return {"train_names": names, "sha256": digest.hexdigest()}


def training_config(cfg: Config) -> dict:
    """Save resolved settings independently of paths and output requests."""
    settings = asdict(cfg)
    for key in (
        "data_dir",
        "result_dir",
        "ckpt",
        "save_teacher",
        "resume",
        "teacher",
        "lambda_scale",
    ):
        settings.pop(key, None)
    return settings


def _rng_state(device: torch.device) -> dict:
    kind, keys, position, cached, value = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (kind, keys.tolist(), position, cached, value),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_training_state(
    teacher: dict,
    runner: Runner,
    schedulers: Sequence[torch.optim.lr_scheduler.LRScheduler],
) -> None:
    """Restore Adam and the random streams after loader and scheduler setup."""
    for name, optimizer in runner.optimizers.items():
        optimizer.load_state_dict(teacher["optimizers"][name])
    for scheduler, state in zip(schedulers, teacher["schedulers"], strict=True):
        scheduler.load_state_dict(state)

    rng = teacher["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"], runner.device)


class TeacherWriter:
    """Track the training inputs and shuffle order only for --save-teacher."""

    def __init__(self, trainset: Dataset) -> None:
        self.sampler = TrainingSampler(trainset)
        self.data = data_identity(trainset)

    def save(
        self,
        runner: Runner,
        schedulers: Sequence[torch.optim.lr_scheduler.LRScheduler],
        sh_degree: int,
        scores: torch.Tensor,
    ) -> None:
        """Save the intact rows and the state needed for final refinement."""
        strategy = runner.cfg.strategy
        completed = strategy.selection_step + 1
        state = {
            "completed": completed,
            "sh_degree": sh_degree,
            "config": training_config(runner.cfg),
            "data": self.data,
            "splats": runner.splats.state_dict(),
            "optimizers": {k: opt.state_dict() for k, opt in runner.optimizers.items()},
            "schedulers": [scheduler.state_dict() for scheduler in schedulers],
            "peak_count": strategy.peak_count,
            "scores": scores,
            "sampler": self.sampler.state_dict(completed, runner.cfg.batch_size),
            "rng": _rng_state(runner.splats["means"].device),
        }
        _validate_training_state(state)
        path = Path(runner.ckpt_dir) / "teacher.pt"
        save_teacher(path, state)
        print(f"[Tailor] Saved teacher to {path}")


def _validate_training_state(state: dict) -> None:
    """Check the schedule, Adam state and shuffle order used by this trainer."""
    cfg = state["config"]
    completed = state["completed"]
    if (
        cfg["max_steps"] <= 0
        or cfg["sh_degree_interval"] <= 0
        or cfg["strategy"]["max_steps"] != cfg["max_steps"]
        or completed != 4 * cfg["max_steps"] // 5
    ):
        raise ValueError("Inconsistent teacher update or training schedule")
    if state["schedulers"][0]["last_epoch"] != completed:
        raise ValueError("Scheduler disagrees with completed updates")
    degree = min(max(completed - 1, 0) // cfg["sh_degree_interval"], cfg["sh_degree"])
    if degree != state["sh_degree"]:
        raise ValueError("Inconsistent active SH degree")
    if state["splats"]["shN"].shape[1] != (cfg["sh_degree"] + 1) ** 2 - 1:
        raise ValueError("Inconsistent stored SH degree")

    size = len(state["data"]["train_names"])
    if not size or not state["data"]["sha256"]:
        raise ValueError("Missing training data identity")
    batch_size = cfg["batch_size"]
    if batch_size < 1:
        raise ValueError("Invalid training batch size")

    # Teachers saved before epoch-based growth never restarted Adam.
    strategy = cfg["strategy"]
    adam_steps = completed
    if "steps_per_epoch" in strategy:
        if strategy["steps_per_epoch"] != math.ceil(size / batch_size):
            raise ValueError("Inconsistent number of steps per training epoch")
        events = growth_schedule(
            cfg["max_steps"],
            strategy["steps_per_epoch"],
            strategy["initial_count"],
            strategy["exploration_cap"],
        )
        last_decay = max(
            (step for step, event in events.items() if event.decay), default=-1
        )
        adam_steps -= last_decay + 1

    for name, param in state["splats"].items():
        opt = state["optimizers"][name]
        group = opt["param_groups"][0]
        if group["name"] != name:
            raise ValueError(f"Invalid optimizer for {name}")
        if completed:
            moments = opt["state"][group["params"][0]]
            if moments["step"] != adam_steps or any(
                moments[k].shape != param.shape for k in ("exp_avg", "exp_avg_sq")
            ):
                raise ValueError(f"Misaligned Adam moments for {name}")

    sampler = state["sampler"]
    if sorted(sampler["permutation"]) != list(range(size)):
        raise ValueError("Invalid training permutation")
    cursor = TrainingSampler.consumed(completed, size, batch_size)
    if sampler["consumed"] != cursor or not torch.is_tensor(sampler["generator"]):
        raise ValueError("Invalid training sampler state")
    rng = state["rng"]
    if not {"python", "numpy", "torch", "cuda"} <= rng.keys():
        raise ValueError("Incomplete RNG state")
    if not torch.is_tensor(rng["torch"]) or (
        cfg.get("backend") == "cuda" and not torch.is_tensor(rng["cuda"])
    ):
        raise ValueError("Missing Torch or CUDA RNG state")
    # RandomSampler draws its epoch seeds from the default CPU generator.
    if not torch.equal(sampler["generator"], rng["torch"]):
        raise ValueError("Sampler and Torch RNG states disagree")


def read_teacher(
    path: Path, *, trainset: Dataset | None = None, cfg: Config | None = None
) -> dict:
    """Validate a teacher on CPU before applying anything to a live run."""
    try:
        state = load_teacher(path)
        _validate_training_state(state)
    except TeacherFormatError as exc:
        raise ValueError(f"{exc}. Use --ckpt for evaluation files.") from exc
    except (KeyError, IndexError, TypeError, AttributeError, RuntimeError) as exc:
        raise ValueError(f"Incomplete training state in {path}") from exc
    if trainset is not None and state["data"] != data_identity(trainset):
        raise ValueError("Training split or COLMAP data changed")
    if cfg is not None and state["config"] != training_config(cfg):
        raise ValueError("Training configuration changed")
    return state
