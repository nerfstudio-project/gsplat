# SPDX-License-Identifier: Apache-2.0
"""Run Tailor or select a new model from a previously scored teacher."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import tyro
from tailor_teacher_state import read_teacher

from gsplat.contrib.tailor import TailorStrategy
from gsplat.distributed import cli
from gsplat.strategy import DefaultStrategy
from simple_trainer import Config, main


@dataclass
class TailoredConfig(Config):
    tailor: bool = field(default=True, init=False)
    # Inline compression replaces live splats without updating Adam's rows.
    compression: None = field(default=None, init=False)

    strategy: DefaultStrategy = field(
        default_factory=lambda: DefaultStrategy(verbose=True)
    )
    # Save the scored model before selection to ckpts/teacher.pt.
    save_teacher: bool = False
    # Reuse teacher.pt with its saved training settings and a new result directory.
    resume: Optional[str] = None
    # Multiply the selection threshold. Larger values retain fewer Gaussians.
    lambda_scale: float = 1.0
    # Passed once to Tailor during runner setup.
    teacher: Optional[dict] = field(default=None, init=False, repr=False)


def prepare_config(cfg: TailoredConfig) -> TailoredConfig:
    """Use the teacher's resolved schedule without scaling it a second time."""
    if cfg.resume is None:
        cfg.adjust_steps(cfg.steps_scaler)
        return cfg

    if cfg.ckpt is not None or cfg.save_teacher:
        raise ValueError("Use --resume without --ckpt or --save-teacher.")
    if cfg.tailor_cap is not None:
        raise ValueError(
            "--resume skips growth. Omit --tailor-cap and use --lambda-scale "
            "to adjust selection."
        )
    path = Path(cfg.resume)
    if (Path(cfg.result_dir) / "ckpts").resolve() == path.resolve().parent:
        raise ValueError("Choose a new --result-dir for the teacher branch.")

    teacher = read_teacher(path)
    settings = teacher["config"].copy()
    strategy = dict(settings.pop("strategy"), lambda_scale=cfg.lambda_scale)
    settings.update(
        strategy=TailorStrategy(**strategy),
        data_dir=cfg.data_dir,
        result_dir=cfg.result_dir,
        disable_viewer=cfg.disable_viewer or settings["disable_viewer"],
        disable_video=cfg.disable_video or settings["disable_video"],
        save_ply=cfg.save_ply or settings["save_ply"],
        resume=cfg.resume,
        lambda_scale=cfg.lambda_scale,
    )
    # These are fixed by TailoredConfig and excluded from its constructor.
    settings.pop("tailor")
    settings.pop("compression")
    branch = TailoredConfig(**settings)
    branch.teacher = teacher
    return branch


if __name__ == "__main__":
    cfg = prepare_config(tyro.cli(TailoredConfig))
    cli(main, cfg, verbose=True)
