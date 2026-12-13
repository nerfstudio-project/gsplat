# SPDX-License-Identifier: Apache-2.0
"""Run Tailor and optionally save the scored teacher for reuse."""

from __future__ import annotations

from dataclasses import dataclass, field

import tyro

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


if __name__ == "__main__":
    cfg = tyro.cli(TailoredConfig)
    cfg.adjust_steps(cfg.steps_scaler)
    cli(main, cfg, verbose=True)
