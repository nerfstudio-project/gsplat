# SPDX-License-Identifier: Apache-2.0
"""Connect COLMAP training views and the simple trainer to Tailor."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict
from typing import TYPE_CHECKING

import torch
from datasets.tailor import training_observations

from gsplat.contrib.tailor import TailorStrategy, compute_coverage
from gsplat.contrib.tailor.teacher import ScoringView, score_teacher
from gsplat.strategy import DefaultStrategy

if TYPE_CHECKING:
    from datasets.colmap import Dataset
    from simple_trainer import Config, Runner


def validate_tailor(cfg: Config, world_size: int) -> None:
    """Check the supported training and rendering settings before loading data."""
    if not isinstance(cfg.strategy, DefaultStrategy):
        raise ValueError("Use 'default --tailor'. Tailor cannot run with MCMC.")
    if cfg.tailor_cap is not None and cfg.tailor_cap <= 0:
        raise ValueError("--tailor-cap must be positive.")
    if cfg.ckpt is not None:
        raise ValueError("Omit --tailor when evaluating a checkpoint with --ckpt.")
    if world_size != 1 or cfg.backend != "cuda":
        raise ValueError(
            "Tailor requires one GPU. Use CUDA_VISIBLE_DEVICES=0 and --backend cuda."
        )
    if cfg.compression is not None and any(
        0 < step < cfg.max_steps for step in cfg.eval_steps
    ):
        raise ValueError(
            "PNG compression can change Gaussian rows during Tailor training. "
            "Use --compression png with --ckpt after training."
        )
    if cfg.data_type != "colmap" or cfg.init_type != "sfm":
        raise ValueError("Tailor requires --data-type colmap and --init-type sfm.")
    if cfg.sh_degree_interval <= 0:
        raise ValueError(
            "Increase --sh-degree-interval or --steps-scaler to keep the interval positive."
        )
    if cfg.batch_size < 1 or cfg.patch_size is not None:
        raise ValueError(
            "Use a positive --batch-size and omit --patch-size for full images."
        )
    if cfg.camera_model != "pinhole" or cfg.pose_opt or cfg.pose_noise:
        raise ValueError(
            "Use fixed pinhole cameras without --pose-opt or --pose-noise."
        )
    if cfg.packed or cfg.sparse_grad or cfg.visible_adam:
        raise ValueError(
            "Use dense Adam without --packed, --sparse-grad or --visible-adam."
        )
    if cfg.antialiased or cfg.with_ut or cfg.with_eval3d or cfg.depth_loss:
        raise ValueError(
            "Tailor uses classic RGB rendering. Omit --antialiased, --with-ut, "
            "--with-eval3d and --depth-loss."
        )
    if cfg.app_opt or cfg.post_processing or cfg.random_bkgd or cfg.sh_fp16:
        raise ValueError(
            "Tailor scores SH colors on black. Omit --app-opt, --post-processing, "
            "--random-bkgd and --sh-fp16."
        )


class Tailor:
    """Keep fixed cameras and coverage weights outside the per-row strategy state."""

    def __init__(self, cfg: Config, trainset: Dataset) -> None:
        self.teacher = getattr(cfg, "teacher", None)
        self.teacher_writer = None
        self.sampler = None
        if self.teacher is not None:
            from tailor_teacher_state import TrainingSampler, data_identity

            if self.teacher["data"] != data_identity(trainset):
                raise ValueError("Training split or COLMAP data changed")
            cfg.teacher = None  # Keep the loaded tensors out of cfg.yml.
            self.sampler = TrainingSampler(trainset, self.teacher["sampler"])
            self.strategy = cfg.strategy
            self.strategy.peak_count = self.teacher["peak_count"]
            return

        if getattr(cfg, "save_teacher", False):
            from tailor_teacher_state import TeacherWriter

            self.teacher_writer = TeacherWriter(trainset)
            self.sampler = self.teacher_writer.sampler

        parser = trainset.parser
        observations = training_observations(trainset)
        coverage = compute_coverage(parser.points, observations)
        self.weights = coverage.weights_by_filename
        self.views = {}
        for index, obs in zip(trainset.indices, observations):
            camera = parser.camera_ids[index]
            mask = parser.mask_dict[camera]
            self.views[obs.image_name] = ScoringView(
                viewmat=torch.linalg.inv(
                    torch.from_numpy(parser.camtoworlds[index]).float()
                ),
                K=torch.from_numpy(parser.Ks_dict[camera]).float(),
                width=obs.width,
                height=obs.height,
                mask=None if mask is None else torch.from_numpy(mask).bool(),
            )

        settings = asdict(cfg.strategy)
        if cfg.strategy.grow_scale3d == DefaultStrategy.grow_scale3d:
            # Let Tailor use its own split threshold.
            del settings["grow_scale3d"]
        cap = coverage.exploration_cap
        details = ""
        if cfg.tailor_cap is not None:
            details = f" (estimated {cap}, requested {cfg.tailor_cap})"
            cap = min(cap, cfg.tailor_cap)
        self.strategy = TailorStrategy(
            **settings,
            initial_count=len(parser.points),
            exploration_cap=cap,
            max_steps=cfg.max_steps,
            steps_per_epoch=math.ceil(len(trainset.indices) / cfg.batch_size),
            lambda_scale=getattr(cfg, "lambda_scale", 1.0),
        )
        print(f"[Tailor] Exploration cap {cap} Gaussians{details}")

    @torch.no_grad()
    def restore_splats(self, splats: torch.nn.ParameterDict) -> None:
        """Keep the optimizer parameter references while replacing the SfM rows."""
        for name, param in splats.items():
            param.set_(self.teacher["splats"][name].to(param.device))

    def start(self, runner: Runner, schedulers) -> int:
        """Return the first training step after the loader has seeded its workers."""
        if self.teacher is None:
            # For a one-update run the teacher is the initial model.
            if self.strategy.selection_step == -1:
                self.select(runner, 0, schedulers)
            return 0

        from tailor_teacher_state import restore_training_state

        teacher, self.teacher = self.teacher, None
        restore_training_state(teacher, runner, schedulers)
        self._select(runner, lambda: teacher["scores"])
        completed = teacher["completed"]
        # The teacher was written before this update's evaluation. Its loader
        # also draws from the CPU generator used by the next training epoch.
        if completed and completed in runner.cfg.eval_steps:
            runner.eval(completed - 1)
            runner.render_traj(completed - 1)
        return completed

    def select(self, runner: Runner, sh_degree: int, schedulers=()) -> None:
        """Score the live teacher at the SH degree used for this update."""
        splats = runner.splats

        def score() -> torch.Tensor:
            scores = score_teacher(
                self.views,
                self.weights,
                means=splats["means"],
                quats=splats["quats"],
                scales=splats["scales"].exp(),
                opacities=splats["opacities"].sigmoid(),
                sh_coeffs=torch.cat([splats["sh0"], splats["shN"]], dim=1),
                sh_degree=sh_degree,
                near_plane=runner.cfg.near_plane,
                far_plane=runner.cfg.far_plane,
            )
            if self.teacher_writer:
                self.teacher_writer.save(runner, schedulers, sh_degree, scores)
            return scores

        self._select(runner, score)

    def _select(self, runner: Runner, score: Callable[[], torch.Tensor]) -> None:
        strategy = self.strategy
        strategy.step_post_backward(
            params=runner.splats,
            optimizers=runner.optimizers,
            state=runner.strategy_state,
            step=strategy.selection_step,
            info={},
            scene=runner.scene,
            score_fn=score,
        )
        print(
            f"[Tailor] Update {strategy.selection_step + 1} "
            f"peak {strategy.peak_count}, teacher {strategy.teacher_count}, "
            f"retained {strategy.retained_count} Gaussians"
        )
