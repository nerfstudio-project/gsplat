# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gsplat.contrib.tailor import TailorStrategy
from gsplat.strategy import DefaultStrategy, MCMCStrategy


@pytest.fixture
def example(monkeypatch):
    # Import the helper as simple_trainer.py does, without the viewer or COLMAP.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import tailor

    return tailor


def test_incompatible_training_options_fail_before_data_loading(example):
    cfg = SimpleNamespace(
        strategy=MCMCStrategy(), ckpt=None, backend="cuda", tailor_cap=None
    )
    with pytest.raises(ValueError, match="default --tailor"):
        example.validate_tailor(cfg, world_size=1)
    cfg.strategy = DefaultStrategy()
    with pytest.raises(ValueError, match="one GPU"):
        example.validate_tailor(cfg, world_size=2)
    cfg.ckpt = ["model.pt"]
    with pytest.raises(ValueError, match="--ckpt"):
        example.validate_tailor(cfg, world_size=1)
    cfg.ckpt = None
    cfg.compression = "png"
    cfg.max_steps = 30_000
    cfg.eval_steps = [7_000, 30_000]
    with pytest.raises(ValueError, match="--compression png"):
        example.validate_tailor(cfg, world_size=1)


@pytest.mark.parametrize("cap", [0, -1])
def test_invalid_tailor_cap(example, cap):
    cfg = SimpleNamespace(strategy=DefaultStrategy(), tailor_cap=cap)
    with pytest.raises(ValueError, match="--tailor-cap"):
        example.validate_tailor(cfg, world_size=1)


@pytest.fixture
def trainset():
    mask = np.ones((6, 8), dtype=bool)
    mask[0] = False
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[2, 0, 3] = 2
    parser = SimpleNamespace(
        image_names=["held", "empty", "train"],
        camera_ids=[0, 1, 2],
        camtoworlds=poses,
        Ks_dict={1: np.eye(3), 2: np.diag([8, 9, 1])},
        roi_undist_dict={1: (0, 0, 4, 5), 2: (1, 1, 8, 6)},
        mask_dict={1: None, 2: mask},
        points=np.array([[0, 0, 1], [0, 1, 2]]),
        point_indices={"held": [1], "train": [0]},
    )
    return SimpleNamespace(
        parser=parser, indices=[2, 1], split="train", patch_size=None
    )


def test_tailor_split_threshold(example, trainset):
    cfg = SimpleNamespace(
        strategy=DefaultStrategy(), max_steps=30_000, tailor_cap=None, batch_size=1
    )
    assert example.Tailor(cfg, trainset).strategy.grow_scale3d == 0.001
    assert cfg.strategy.grow_scale3d == 0.01

    cfg.strategy.grow_scale3d = 0.003
    assert example.Tailor(cfg, trainset).strategy.grow_scale3d == 0.003


def test_tailor_cap_only_limits_growth(example, trainset):
    cfg = SimpleNamespace(
        strategy=DefaultStrategy(), max_steps=300, tailor_cap=None, batch_size=1
    )
    automatic = example.Tailor(cfg, trainset)
    estimate = automatic.strategy.exploration_cap

    cfg.tailor_cap = estimate + 1
    assert example.Tailor(cfg, trainset).strategy.exploration_cap == estimate

    cfg.tailor_cap = estimate // 2
    limited = example.Tailor(cfg, trainset)
    assert limited.strategy.exploration_cap == cfg.tailor_cap
    assert limited.weights == automatic.weights


@pytest.mark.parametrize("batch_size, steps_per_epoch", [(1, 2), (2, 1), (3, 1)])
def test_score_training_views_with_live_splats(
    example, trainset, monkeypatch, capsys, batch_size, steps_per_epoch
):
    parser = trainset.parser
    cfg = SimpleNamespace(
        strategy=DefaultStrategy(refine_start_iter=1, refine_every=3, reset_every=7),
        tailor_cap=None,
        batch_size=batch_size,
        max_steps=12,
        near_plane=0.1,
        far_plane=42.0,
    )
    tailor = example.Tailor(cfg, trainset)
    strategy = tailor.strategy
    assert isinstance(strategy, TailorStrategy)
    assert strategy.selection_step == 8
    assert strategy.steps_per_epoch == steps_per_epoch
    assert strategy.initial_count == 2
    assert "[Tailor] Exploration cap" in capsys.readouterr().out

    def score(views, weights, **kwargs):
        assert list(views) == ["train", "empty"]
        assert weights == {"train": 1.0, "empty": 0.0}
        view = views["train"]
        assert (view.width, view.height) == (8, 6)
        assert view.viewmat[0, 3] == -2
        assert view.K.diag().tolist() == [8, 9, 1]
        assert torch.equal(view.mask, torch.from_numpy(parser.mask_dict[2]))
        assert views["empty"].mask is None
        assert kwargs["sh_degree"] == 1
        assert kwargs["near_plane"] == 0.1 and kwargs["far_plane"] == 42.0
        assert kwargs["sh_coeffs"].shape == (2, 4, 3)
        assert (kwargs["scales"] == 1).all()
        assert (kwargs["opacities"] == 0.5).all()
        return torch.tensor([0.0, 1.0])

    monkeypatch.setattr(example, "score_teacher", score)
    runner = SimpleNamespace(
        cfg=cfg,
        splats={
            "means": torch.tensor(parser.points).float(),
            "quats": torch.ones(2, 4),
            "scales": torch.zeros(2, 3),
            "opacities": torch.zeros(2),
            "sh0": torch.zeros(2, 1, 3),
            "shN": torch.ones(2, 3, 3),
        },
        strategy_state=strategy.initialize_state(),
        optimizers={},
        scene=None,
    )
    tailor.select(runner, sh_degree=1)
    assert runner.splats["means"].tolist() == [[0, 1, 2]]
    assert "teacher 2, retained 1" in capsys.readouterr().out
