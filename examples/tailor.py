# SPDX-License-Identifier: Apache-2.0
"""Connect COLMAP training views and the simple trainer to Tailor."""

from __future__ import annotations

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
    if cfg.ckpt is not None:
        raise ValueError("Omit --tailor when evaluating a checkpoint with --ckpt.")
    if world_size != 1 or cfg.backend != "cuda":
        raise ValueError(
            "Tailor requires one GPU. Use CUDA_VISIBLE_DEVICES=0 and --backend cuda."
        )
    if cfg.data_type != "colmap" or cfg.init_type != "sfm":
        raise ValueError("Tailor requires --data-type colmap and --init-type sfm.")
    if cfg.sh_degree_interval <= 0:
        raise ValueError(
            "Increase --sh-degree-interval or --steps-scaler to keep the interval positive."
        )
    if cfg.strategy.key_for_gradient != "means2d":
        raise ValueError("Tailor requires --strategy.key-for-gradient means2d.")
    if cfg.batch_size != 1 or cfg.patch_size is not None:
        raise ValueError("Use --batch-size 1 and omit --patch-size for full images.")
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
        self.teacher_writer = None
        if getattr(cfg, "save_teacher", False):
            from tailor_teacher_state import TeacherWriter

            self.teacher_writer = TeacherWriter(trainset)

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

        # Config.adjust_steps has already scaled the default strategy's clocks.
        self.strategy = TailorStrategy(
            **asdict(cfg.strategy),
            initial_count=len(parser.points),
            exploration_cap=coverage.exploration_cap,
            max_steps=cfg.max_steps,
        )
        print(f"[Tailor] Exploration cap {coverage.exploration_cap} Gaussians")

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

        strategy = self.strategy
        strategy.step_post_backward(
            params=splats,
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
