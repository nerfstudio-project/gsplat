# SPDX-License-Identifier: Apache-2.0
import logging
import math

import pytest
import torch

from gsplat import rasterization
from gsplat.contrib.tailor.growth import (
    _sample_parents,
    growth_schedule,
    track_statistics,
)
from gsplat.contrib.tailor.strategy import TailorStrategy
from gsplat.scene import GaussianScene


def _setup(strategy, device="cpu"):
    n = strategy.initial_count
    rows = torch.arange(n, device=device)
    splats = torch.nn.ParameterDict(
        {
            "means": rows.float()[:, None].repeat(1, 3),
            "scales": torch.full((n, 3), 0.0005, device=device).log(),
            "quats": torch.tensor([[1.0, 0, 0, 0]], device=device).repeat(n, 1),
            "opacities": torch.zeros(n, device=device),
        }
    )
    scene = GaussianScene.from_splats(splats, id="scene", signal={"parent": rows})
    params = scene.splats
    # Give every original row distinct Adam moments without moving any splats.
    optimizers = {}
    for name, param in params.items():
        optimizer = torch.optim.Adam([param], lr=0.0)
        (param.reshape(n, -1).sum(dim=1) * (rows + 1)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        optimizers[name] = optimizer
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()

    return scene, optimizers, state


def test_epoch_clocks_and_partial_last_epoch():
    events = growth_schedule(60_000, 866, 100, 650)
    growth = [s for s, e in events.items() if e.target is not None]
    assert growth == [(i + 1) * 866 - 1 for i in range(2, 55, 2)]
    assert events[growth[0]].target == 110
    assert events[growth[-1]].target == 630
    assert [s for s, e in events.items() if e.prune] == [
        (i + 1) * 866 - 1 for i in range(10, 51, 10)
    ]
    assert [s for s, e in events.items() if e.decay] == [
        (i + 1) * 866 - 1 for i in range(5, 51, 5)
    ]
    # Long runs cap the growth interval at five epochs.
    events = growth_schedule(3000, 10, 50, 500)
    assert events[109].target is not None
    assert events[159].target is not None
    assert events[309].prune and not events[309].decay
    assert not growth_schedule(3, 5, 1, 100)


def test_collect_only_on_growth_epochs(monkeypatch):
    strategy = TailorStrategy(
        initial_count=5, exploration_cap=10, max_steps=600, steps_per_epoch=4
    )
    seen = []
    monkeypatch.setattr(
        "gsplat.contrib.tailor.strategy.track_statistics",
        lambda params, state, info: seen.append(info["step"]),
    )
    for step in range(600):
        strategy.step_pre_backward({}, {}, {}, step, {"step": step})
    assert seen == [4 * i + j for i in range(5, 120, 5) for j in range(4)]


def test_sampling_uses_variance_and_opacity_without_replacement():
    stats = torch.tensor(
        [
            [2, 0, 2, 0],
            [2, 0, 2, 0],
            [2, 2, 2, 0],
            [0, 0, 0, 1],
            [1, 0, float("nan"), 0],
            [2, 0, 0, 2],
        ]
    )
    logits = torch.tensor([0.75, 0.25, 0.75, 0.5, 0.5, 0.5]).logit()
    assert _sample_parents(stats, logits, 6).tolist() == [0, 1, 2]
    assert len(_sample_parents(stats, logits, 2).unique()) == 2
    assert not len(_sample_parents(stats, logits, 0))
    # Equal counts yield a 9:1:3 weight ratio for the first three rows.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        draws = torch.cat([_sample_parents(stats, logits, 1) for _ in range(1000)])
    freq = draws.bincount() / len(draws)
    torch.testing.assert_close(freq, torch.tensor([9, 1, 3]) / 13, atol=0.05, rtol=0)


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_growth_keeps_parents_and_adam_history(device, caplog):
    strategy = TailorStrategy(initial_count=5, exploration_cap=185, max_steps=150)
    scene, opts, state = _setup(strategy, device)
    state["scene_scale"] = 2.0
    params = scene.splats
    with torch.no_grad():
        params["scales"][0, 0] = math.log(0.005)
        params["scales"][2, 0] = math.log(0.0015)
        params["opacities"][4] = -10
    before = {k: p.detach().clone() for k, p in params.items()}
    moments = {
        k: {key: opt.state[params[k]][key].clone() for key in ("exp_avg", "exp_avg_sq")}
        for k, opt in opts.items()
    }
    stats = torch.zeros(5, 4, device=device)
    stats[[0, 2], 0] = 1
    stats[[0, 2], 2] = 1
    state["stats"] = stats
    with caplog.at_level(logging.INFO):
        strategy.step_post_backward(params, opts, state, 5, {}, scene=scene)
    assert "7 of 8 rows" in caplog.text
    assert state["stats"] is None
    assert scene.signal["parent"].tolist() == [0, 1, 2, 3, 4, 0, 2]
    assert not torch.equal(params["means"][5], params["means"][0])
    torch.testing.assert_close(
        params["scales"][5].exp(), params["scales"][0].exp() / 1.6
    )
    for k, param in params.items():
        torch.testing.assert_close(param[:5], before[k])
        torch.testing.assert_close(param[6], before[k][2])
        assert opts[k].param_groups[0]["params"][0] is param
        for key, value in moments[k].items():
            actual = opts[k].state[param][key]
            torch.testing.assert_close(actual[:5], value)
            assert not actual[5:].any()
    scene.validate()


def test_prune_only_old_rows_then_decay_and_restart_adam():
    strategy = TailorStrategy(initial_count=5, exploration_cap=5, max_steps=150)
    scene, opts, state = _setup(strategy)
    params = scene.splats
    with torch.no_grad():
        params["opacities"][4] = -20
    # Grow from the two least sensitive parents, then remove their originals.
    state["stats"] = torch.tensor(
        [[2.0, 0, 2, 0], [2, 0, 0, 3], [2, 0, 2, 1], [2, 0, 0, 4], [2, 0, 0, 2]]
    )
    strategy.step_post_backward(params, opts, state, 20, {}, scene=scene)
    assert scene.signal["parent"].tolist() == [1, 3, 4, 0, 2]
    assert strategy.peak_count == 7
    torch.testing.assert_close(
        params["opacities"].sigmoid(), torch.tensor([0.25, 0.25, 1 / 128, 0.25, 0.25])
    )
    for name, opt in opts.items():
        assert not opt.state
        params[name].sum().backward()
        opt.step()
        assert opt.state[params[name]]["step"] == 1
    scene.validate()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tile_size", [4, 16])
def test_opacity_statistics_match_per_pixel_backward(tile_size):
    means = torch.tensor([[0.0, 0, 2], [0, 0, 2.5], [0, 0, 3]], device="cuda")
    view = torch.eye(4, device="cuda")[None]
    sh = means.new_tensor([[1.0, 0, 1], [0, 1, 0], [-1, 1, 1]])[:, None]
    opacity = means.new_tensor([0.999, 0.5, 0.65], requires_grad=True)
    rgb, _, info = rasterization(
        means=means,
        quats=means.new_tensor([[1, 0, 0, 0]]).repeat(3, 1),
        scales=torch.full_like(means, 0.5),
        opacities=opacity,
        colors=sh,
        viewmats=view,
        Ks=means.new_tensor([[[6, 0, 2.5], [0, 6, 1.5], [0, 0, 1]]]),
        width=5,
        height=3,
        sh_degree=0,
        packed=False,
        tile_size=tile_size,
    )
    mask = torch.ones_like(rgb[..., 0], dtype=torch.bool)
    mask[0, 0, 0] = False
    grad = torch.linspace(-1, 1, rgb.numel(), device="cuda").view_as(rgb)
    expected = torch.stack(
        [
            torch.autograd.grad(pixel, opacity, g, retain_graph=True)[0]
            for pixel, g in zip(rgb[mask], grad[mask])
        ]
    )
    # The saturated center pixel hits the first Gaussian with zero derivative.
    assert (expected[:, 0] == 0).sum() == 1
    strategy = TailorStrategy(initial_count=3, exploration_cap=10, max_steps=150)
    state = strategy.initialize_state()
    params = dict(means=means, sh0=sh, shN=sh[:, :0])
    info.update(rgb=rgb, camtoworlds=view, sh_degree=0, masks=mask)
    strategy.step_pre_backward(params, {}, state, 5, info)
    rgb.backward(grad * mask[..., None])
    count, total, squared, sensitivity = state["stats"].unbind(-1)
    assert count.tolist() == [14, 14, 14]
    torch.testing.assert_close(total, expected.sum(0), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(squared, expected.square().sum(0), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(opacity.grad, total, atol=1e-5, rtol=1e-4)
    assert torch.all(sensitivity > 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tile_size", [4, 16])
def test_batched_statistics_match_single_views(tile_size):
    means = torch.tensor([[0.0, 0, 2], [0.1, 0, 2.5]], device="cuda")
    sh = torch.linspace(-0.4, 0.6, 24, device="cuda").reshape(2, 4, 3)
    params = dict(means=means, sh0=sh[:, :1], shN=sh[:, 1:])
    cameras = torch.eye(4, device="cuda").repeat(3, 1, 1)
    cameras[1, 0, 3] = 0.3
    cameras[2, 1, 3] = -0.2
    masks = torch.ones(3, 5, 7, device="cuda", dtype=torch.bool)
    masks[1, :, :3] = False
    masks[2, 2:] = False
    K = means.new_tensor([[8, 0, 3.5], [0, 8, 2.5], [0, 0, 1]])

    def collect(batch_size):
        state = {"stats": None}
        for i in range(0, len(cameras), batch_size):
            views = cameras[i : i + batch_size]
            mask = masks[i : i + batch_size]
            opacity = means.new_tensor([0.5, 0.7], requires_grad=True)
            rgb, _, info = rasterization(
                means=means,
                quats=means.new_tensor([[1.0, 0, 0, 0]]).repeat(2, 1),
                scales=torch.full_like(means, 0.3),
                opacities=opacity,
                colors=sh,
                viewmats=torch.linalg.inv(views),
                Ks=K.repeat(len(views), 1, 1),
                width=7,
                height=5,
                sh_degree=1,
                packed=False,
                tile_size=tile_size,
            )
            loss = (rgb.square() * mask[..., None]).sum() / len(views)
            expected = torch.autograd.grad(loss, opacity, retain_graph=True)[0]
            info.update(rgb=rgb, camtoworlds=views, sh_degree=1, masks=mask)
            track_statistics(params, state, info)
            loss.backward()
            torch.testing.assert_close(opacity.grad, expected)
        return state["stats"]

    expected = collect(1)
    assert expected.shape == (2, 4)
    torch.testing.assert_close(collect(2), expected)
    torch.testing.assert_close(collect(3), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pruning_sensitivity_accumulates_even_at_zero_loss():
    # Two gray layers on black, both centered on the only pixel. Each layer
    # has RGB sum 1.5. Their derivatives are 1.5*(1-back) and 1.5*(1-front).
    means = torch.tensor([[0.0, 0, 2], [0, 0, 3]], device="cuda")
    view = torch.eye(4, device="cuda")[None]
    sh = means.new_zeros((2, 1, 3))
    opacity = means.new_tensor([0.5, 0.25], requires_grad=True)
    strategy = TailorStrategy(
        initial_count=2, exploration_cap=100, max_steps=300, steps_per_epoch=2
    )
    state = strategy.initialize_state()
    for step in (10, 11):
        rgb, _, info = rasterization(
            means=means,
            quats=means.new_tensor([[1, 0, 0, 0]]).repeat(2, 1),
            scales=torch.full_like(means, 0.5),
            opacities=opacity,
            colors=sh,
            viewmats=view,
            Ks=means.new_tensor([[[6, 0, 0.5], [0, 6, 0.5], [0, 0, 1]]]),
            width=1,
            height=1,
            sh_degree=0,
            packed=False,
        )
        info.update(rgb=rgb, camtoworlds=view, sh_degree=0)
        params = dict(means=means, sh0=sh, shN=sh[:, :0])
        strategy.step_pre_backward(params, {}, state, step, info)
        rgb.backward(torch.zeros_like(rgb))
    expected = means.new_tensor(
        [[1, 0, 0, (0.5 * 1.5 * 0.75) ** 2], [1, 0, 0, (0.25 * 1.5 * 0.5) ** 2]]
    )
    torch.testing.assert_close(state["stats"], 2 * expected)
