# SPDX-License-Identifier: Apache-2.0
import random
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from examples.tailor_teacher_state import TrainingSampler, read_teacher
from gsplat.contrib.tailor import TailorStrategy
from gsplat.contrib.tailor.teacher_state import load_teacher, save_teacher
from gsplat.strategy import DefaultStrategy


@pytest.fixture
def teacher():
    return {
        "completed": 3,
        "sh_degree": 1,
        "peak_count": 4,
        "scores": torch.tensor([0.0, 5e-5, 0.0, 2e-5], dtype=torch.float64),
        "splats": {
            "means": torch.arange(12).float().reshape(4, 3),
            "scales": torch.zeros(4, 3),
            "quats": torch.ones(4, 4),
            "opacities": torch.zeros(4),
            "sh0": torch.zeros(4, 1, 3),
            "shN": torch.zeros(4, 3, 3),
        },
    }


def test_teacher_without_example_training_state(tmp_path, teacher):
    path = tmp_path / "teacher.pt"
    teacher["sh_degree"] = 0  # The stored SH degree can exceed the active one.
    save_teacher(path, teacher)
    saved = load_teacher(path)
    assert saved.pop("format") == "gsplat.tailor.teacher"
    assert saved.pop("version") == 1
    torch.testing.assert_close(saved, teacher, rtol=0, atol=0)
    with pytest.raises(ValueError, match="Incomplete training state"):
        read_teacher(path)


def test_invalid_teacher_rows_are_not_saved(tmp_path, teacher):
    path = tmp_path / "teacher.pt"
    teacher["splats"]["quats"] = torch.zeros(3, 4)
    with pytest.raises(ValueError, match="quats"):
        save_teacher(path, teacher)
    assert not path.exists()


def test_prefetch_does_not_advance_consumed_cursor():
    data = list(range(5))
    sampler = TrainingSampler(data)
    workers = dict(
        num_workers=1,
        persistent_workers=True,
        prefetch_factor=len(data),
        multiprocessing_context="spawn",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        loader = DataLoader(data, sampler=sampler, **workers)
        batches = iter(loader)
        first = next(batches).item()
        saved = sampler.state_dict(1)
        assert saved["permutation"][0] == first
        assert saved["consumed"] == 1
        assert [item.item() for item in batches] == saved["permutation"][1:]
        assert sampler.state_dict(5)["consumed"] == 5
        epoch2 = [item.item() for item in loader]
        assert sampler.state_dict(6)["consumed"] == 1

        # Saving a teacher must preserve the ordinary shuffle stream.
        torch.random.default_generator.manual_seed(42)
        stock = DataLoader(data, shuffle=True, **workers)
        assert [item.item() for item in stock] == saved["permutation"]
        assert [item.item() for item in stock] == epoch2

        resumed = TrainingSampler(data, saved)
        torch.set_rng_state(saved["generator"])
        assert list(resumed) == saved["permutation"][1:]
        assert list(resumed) == epoch2


def test_resume_with_a_short_last_batch():
    data = list(range(5))
    sampler = TrainingSampler(data)
    batches = iter(DataLoader(data, sampler=sampler, batch_size=2))
    next(batches)
    saved = sampler.state_dict(1, batch_size=2)
    assert saved["consumed"] == 2
    resumed = DataLoader(data, sampler=TrainingSampler(data, saved), batch_size=2)
    assert [b.tolist() for b in resumed] == [b.tolist() for b in batches]
    assert sampler.state_dict(3, batch_size=2)["consumed"] == 5
    assert sampler.state_dict(4, batch_size=2)["consumed"] == 2


@dataclass
class _Config:
    strategy: DefaultStrategy
    batch_size: int = 1
    tailor_cap: int = 10
    max_steps: int = 4
    sh_degree: int = 1
    sh_degree_interval: int = 2
    near_plane: float = 0.01
    far_plane: float = 100.0
    save_teacher: bool = True


@pytest.fixture
def run(tmp_path, monkeypatch, teacher):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import tailor

    names = ["left", "right", "above"]
    paths = [tmp_path / name for name in names]
    for path in paths:
        path.write_bytes(path.name.encode())
    trainset = TensorDataset(torch.arange(3))
    trainset.indices = [2, 0, 1]
    trainset.split = "train"
    trainset.patch_size = None
    trainset.parser = SimpleNamespace(
        image_names=names,
        image_paths=paths,
        camera_ids=[0] * 3,
        camtoworlds=np.tile(np.eye(4), (3, 1, 1)),
        Ks_dict={0: np.eye(3)},
        params_dict={0: np.array([])},
        mask_dict={0: None},
        roi_undist_dict={0: (0, 0, 8, 6)},
        points=np.arange(12).reshape(4, 3),
        points_rgb=np.zeros((4, 3)),
        point_indices={name: [0, 1] for name in names},
    )
    cfg = _Config(DefaultStrategy())
    helper = tailor.Tailor(cfg, trainset)
    cfg.strategy = helper.strategy
    splats = torch.nn.ParameterDict(teacher["splats"])
    opts = {
        k: torch.optim.Adam([{"params": [p], "name": k}], lr=np.float64(0.01))
        for k, p in splats.items()
    }
    runner = SimpleNamespace(
        cfg=cfg,
        splats=splats,
        optimizers=opts,
        strategy_state=cfg.strategy.initialize_state(),
        ckpt_dir=tmp_path,
        scene=None,
        trainset=trainset,
    )
    monkeypatch.setattr(
        tailor, "score_teacher", lambda *args, **kwargs: teacher["scores"]
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.9)
    # The three training images take us exactly to selection at update 3.
    for _ in DataLoader(trainset, sampler=helper.teacher_writer.sampler):
        for name, opt in opts.items():
            p = splats[name]
            p.grad = torch.arange(p.numel()).view_as(p).float()
            opt.step()
            opt.zero_grad()
        scheduler.step()
    helper.select(runner, 1, [scheduler])
    return runner


def test_teacher_preserves_rows_before_selection(run):
    path = run.ckpt_dir / "teacher.pt"
    assert list(run.ckpt_dir.glob("*.pt")) == [path]
    teacher = read_teacher(path, trainset=run.trainset, cfg=run.cfg)
    assert teacher["config"]["strategy"]["exploration_cap"] == run.cfg.tailor_cap
    assert teacher["completed"] == teacher["schedulers"][0]["last_epoch"] == 3
    assert teacher["sh_degree"] == 1
    assert teacher["scores"].tolist() == [0, 5e-5, 0, 2e-5]
    assert teacher["sampler"]["consumed"] == 3
    for name, param in teacher["splats"].items():
        survivor = run.splats[name]
        assert torch.equal(survivor, param[[1, 3]])
        before = teacher["optimizers"][name]["state"][0]
        after = run.optimizers[name].state[survivor]
        assert before["step"] == after["step"] == 3
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(after[key], before[key][[1, 3]])
    assert teacher["rng"]["python"] == random.getstate()
    assert teacher["rng"]["numpy"][1] == np.random.get_state()[1].tolist()
    assert torch.equal(teacher["rng"]["torch"], torch.get_rng_state())


@pytest.mark.parametrize("scale, rows", [(1, [1, 3]), (4, [1])])
def test_resume_selects_saved_rows_and_adam_state(run, monkeypatch, scale, rows):
    import tailor

    def unexpected(*args, **kwargs):
        pytest.fail("A teacher branch should skip coverage and scoring")

    monkeypatch.setattr(tailor, "compute_coverage", unexpected)
    monkeypatch.setattr(tailor, "score_teacher", unexpected)
    teacher = read_teacher(run.ckpt_dir / "teacher.pt")
    settings = dict(teacher["config"]["strategy"], lambda_scale=scale)
    strategy = TailorStrategy(**settings)
    cfg = _Config(strategy, save_teacher=False)
    cfg.teacher = teacher
    cfg.eval_steps = [3]
    helper = tailor.Tailor(cfg, run.trainset)
    splats = torch.nn.ParameterDict(
        {k: torch.nn.Parameter(torch.zeros_like(p[:1])) for k, p in run.splats.items()}
    )
    opts = {k: torch.optim.Adam([p]) for k, p in splats.items()}
    helper.restore_splats(splats)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.1)
    events = []
    branch = SimpleNamespace(
        cfg=cfg,
        splats=splats,
        optimizers=opts,
        scene=None,
        strategy_state=strategy.initialize_state(),
        eval=lambda step: events.append(("eval", step)),
        render_traj=lambda step: events.append(("render", step)),
    )
    # The teacher was saved at the end of the first epoch. Creating a new
    # iterator consumes a worker seed that must not affect the next shuffle.
    loader = DataLoader(run.trainset, sampler=helper.sampler)
    assert list(loader) == []
    assert helper.start(branch, [scheduler]) == 3
    assert events == [("eval", 2), ("render", 2)]
    assert torch.equal(torch.get_rng_state(), teacher["rng"]["torch"])
    assert scheduler.state_dict() == teacher["schedulers"][0]
    assert strategy.teacher_count == 4 and strategy.retained_count == len(rows)
    for name, param in splats.items():
        assert torch.equal(param, teacher["splats"][name][rows])
        saved = teacher["optimizers"][name]
        assert opts[name].param_groups[0]["lr"] == saved["param_groups"][0]["lr"]
        moments = opts[name].state[param]
        assert moments["step"] == 3
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(moments[key], saved["state"][0][key][rows])
        param.grad = torch.ones_like(param)
        opts[name].step()
        assert moments["step"] == 4


def test_teacher_validates_adam_steps_since_decay(run):
    path = run.ckpt_dir / "teacher.pt"
    state = read_teacher(path)
    # Three views per epoch. The last decay at update 6 leaves three
    # optimizer steps at selection, while the scheduler has taken nine.
    state["config"]["max_steps"] = state["config"]["strategy"]["max_steps"] = 12
    state["completed"] = state["schedulers"][0]["last_epoch"] = 9
    save_teacher(path, state)
    read_teacher(path)
    for opt in state["optimizers"].values():
        opt["state"][0]["step"].fill_(9)
    save_teacher(path, state)
    with pytest.raises(ValueError, match="Adam moments"):
        read_teacher(path)
    # Older teachers used a continuous optimizer clock.
    del state["config"]["strategy"]["steps_per_epoch"]
    save_teacher(path, state)
    read_teacher(path)


def test_teacher_validates_batched_epoch_and_cursor(run):
    path = run.ckpt_dir / "teacher.pt"
    state = read_teacher(path)
    # Three updates over three images consume batches of two, one, then two.
    state["config"]["batch_size"] = 2
    save_teacher(path, state)
    with pytest.raises(ValueError, match="steps per training epoch"):
        read_teacher(path)
    state["config"]["strategy"]["steps_per_epoch"] = 2
    save_teacher(path, state)
    with pytest.raises(ValueError, match="sampler state"):
        read_teacher(path)
    state["sampler"]["consumed"] = 2
    save_teacher(path, state)
    read_teacher(path)


def test_wrong_inputs_and_incomplete_files(run):
    path = run.ckpt_dir / "teacher.pt"
    run.trainset.indices.reverse()
    with pytest.raises(ValueError, match="split"):
        read_teacher(path, trainset=run.trainset)
    run.trainset.indices.reverse()
    run.trainset.parser.image_paths[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="COLMAP data"):
        read_teacher(path, trainset=run.trainset)
    run.cfg.near_plane = 0.5
    with pytest.raises(ValueError, match="configuration"):
        read_teacher(path, cfg=run.cfg)
    damaged = run.ckpt_dir / "damaged.pt"
    state = read_teacher(path)
    moments = state["optimizers"]["means"]["state"][0]
    moments["exp_avg"] = moments["exp_avg"][:-1]
    torch.save(state, damaged)
    with pytest.raises(ValueError, match="Adam moments"):
        read_teacher(damaged)
    state = read_teacher(path)
    state["scores"] = state["scores"][:-1]
    torch.save(state, damaged)
    with pytest.raises(ValueError, match="teacher row"):
        read_teacher(damaged)
    state = read_teacher(path)
    state["version"] += 1
    torch.save(state, damaged)
    with pytest.raises(ValueError, match="version"):
        read_teacher(damaged)
    damaged.write_bytes(path.read_bytes()[:32])
    with pytest.raises(ValueError, match="Incomplete"):
        read_teacher(damaged)


def test_interrupted_write_preserves_previous_file(tmp_path, monkeypatch, teacher):
    path = tmp_path / "teacher.pt"
    path.write_bytes(b"previous")

    def interrupt(state, f):
        f.write(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", interrupt)
    with pytest.raises(KeyboardInterrupt):
        save_teacher(path, teacher)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]
