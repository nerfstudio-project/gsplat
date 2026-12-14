# SPDX-License-Identifier: Apache-2.0
import logging
import math

import pytest
import torch

from gsplat import rasterization
from gsplat.contrib.tailor.growth import track_statistics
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

    def step(index, gradients, radii=None):
        # A 2x2 image makes DefaultStrategy's projected gradient scale one.
        count = scene.num_gaussians()
        means2d = torch.zeros(1, count, 2, device=device, requires_grad=True)
        if radii is None:
            radii = [1] * count
        radii = torch.tensor(radii, device=device).view(1, count, 1)
        info = {
            "width": 2,
            "height": 2,
            "n_cameras": 1,
            "gaussian_ids": None,
            "means2d": means2d,
            "radii": radii.expand(-1, -1, 2),
        }
        strategy.step_pre_backward(params, optimizers, state, index, info)
        (means2d[0, :, 0] * torch.tensor(gradients, device=device)).sum().backward()
        strategy.step_post_backward(
            params,
            optimizers,
            state,
            index,
            info,
            scene=scene,
            score_fn=lambda: torch.ones(count, device=device),
        )
        scene.validate()

    return scene, optimizers, state, step


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_duplicate_split_and_prune_preserve_survivors_and_adam(device, caplog):
    strategy = TailorStrategy(
        initial_count=5,
        exploration_cap=7,
        max_steps=4,
        refine_start_iter=0,
        refine_every=1,
    )
    scene, optimizers, state, step = _setup(strategy, device)
    params = scene.splats
    with torch.no_grad():
        # Only one axis exceeds Tailor's threshold, below gsplat's default.
        params["scales"][1, 0] = math.log(0.005)
        params["opacities"][3] = -10
    moments = {
        name: {
            key: opt.state[params[name]][key].clone()
            for key in ("exp_avg", "exp_avg_sq")
        }
        for name, opt in optimizers.items()
    }

    # Row 1 wins. Rows 0 and 2 tie on mean despite row 2 having twice the sum.
    step(0, [3, 4, 3, 0, 1])
    with caplog.at_level(logging.INFO):
        step(1, [0, 4, 3, 0, 1], radii=[0, 1, 1, 1, 1])
    assert "6 of 7 rows" in caplog.text
    assert scene.signal["parent"].tolist() == [0, 2, 4, 0, 1, 1]
    assert params["means"][:4, 0].tolist() == [0, 2, 4, 0]
    assert set(state) == {"count", "grad2d", "scene_scale"}
    for key in ("count", "grad2d"):
        assert state[key].shape == (6,)
        assert not state[key].any()
    for name, opt in optimizers.items():
        param = params[name]
        assert opt.param_groups[0]["params"][0] is param
        assert opt.state[param]["step"] == 1
        for key, before in moments[name].items():
            after = opt.state[param][key]
            assert after.shape == param.shape
            torch.testing.assert_close(after[:3], before[[0, 2, 4]])
            assert not after[3:].any()


@pytest.mark.parametrize("gradient, children", [(1e-6, [0]), (0, [])])
def test_only_observed_finite_positive_gradients_grow(gradient, children, caplog):
    strategy = TailorStrategy(
        initial_count=5,
        exploration_cap=10,
        max_steps=4,
        refine_start_iter=0,
        refine_every=1,
    )
    scene, _, _, step = _setup(strategy)
    with caplog.at_level(logging.INFO):
        step(1, [gradient, 0, float("nan"), float("inf"), 9], radii=[1, 1, 1, 1, 0])
    assert scene.signal["parent"].tolist() == [0, 1, 2, 3, 4] + children
    assert "underfilled growth target" in caplog.text


def test_projected_size_only_splits_ranked_parents():
    strategy = TailorStrategy(
        initial_count=2,
        exploration_cap=3,
        max_steps=4,
        refine_start_iter=0,
        refine_every=1,
        refine_scale2d_stop_iter=2,
        revised_opacity=True,
    )
    scene, _, state, step = _setup(strategy)
    step(1, [1, 2])
    assert scene.signal["parent"].tolist() == [0, 1, 1]
    assert scene.splats["opacities"].sigmoid().tolist() == pytest.approx(
        [0.5, 1 - math.sqrt(0.5), 1 - math.sqrt(0.5)]
    )
    assert not state["radii"].any()


def test_targets_skip_reset_pauses_and_stop_before_selection():
    strategy = TailorStrategy(
        initial_count=3,
        exploration_cap=8,
        max_steps=12,
        refine_start_iter=0,
        refine_every=2,
        reset_every=4,
        pause_refine_after_reset=1,
    )
    scene, optimizers, _, step = _setup(strategy)
    # Eligible steps 2 and 6 get floor(5/2) and 5 additional rows.
    for index, expected in enumerate([3, 3, 5, 5, 5, 5, 8, 8, 8, 8, 8, 8]):
        step(index, [1] * scene.num_gaussians())
        assert scene.num_gaussians() == expected
        if index == 4:
            opacity = scene.splats["opacities"]
            assert opacity.sigmoid().tolist() == pytest.approx([0.01] * 5)
            assert not optimizers["opacities"].state[opacity]["exp_avg"].any()
        if index == 7:
            with torch.no_grad():
                scene.splats["opacities"].zero_()
    # Update 9 (step 8) creates the teacher and must skip the opacity reset.
    assert not scene.splats["opacities"].any()


@pytest.mark.parametrize("cap", [2, 3])
def test_no_headroom_still_prunes_then_refills_to_initial_count(cap, caplog):
    strategy = TailorStrategy(
        initial_count=3,
        exploration_cap=cap,
        max_steps=5,
        refine_start_iter=0,
        refine_every=1,
    )
    assert ("exceeds exploration cap" in caplog.text) == (cap < 3)
    scene, _, _, step = _setup(strategy)
    with torch.no_grad():
        scene.splats["opacities"][1] = -10
    step(1, [2, 0, 1])
    assert scene.signal["parent"].tolist() == [0, 2]
    step(2, [1, 2])
    assert scene.signal["parent"].tolist() == [0, 2, 2]


@pytest.mark.parametrize("max_steps, refine_stop", [(4, 20), (20, 2)])
def test_no_event_before_selection_or_refine_stop(max_steps, refine_stop, caplog):
    strategy = TailorStrategy(
        initial_count=2,
        exploration_cap=4,
        max_steps=max_steps,
        refine_start_iter=0,
        refine_stop_iter=refine_stop,
        refine_every=2,
    )
    assert "No eligible refinement events" in caplog.text
    scene, _, _, step = _setup(strategy)
    for index in range(max_steps):
        step(index, [1, 1])
    assert scene.num_gaussians() == 2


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
    state = {"stats": None}
    params = dict(means=means, sh0=sh, shN=sh[:, :0])
    info.update(rgb=rgb, camtoworlds=view, sh_degree=0, masks=mask)
    track_statistics(params, state, info)
    rgb.backward(grad * mask[..., None])
    count, total, squared, sensitivity = state["stats"].unbind(-1)
    assert count.tolist() == [14, 14, 14]
    torch.testing.assert_close(total, expected.sum(0), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(squared, expected.square().sum(0), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(opacity.grad, total, atol=1e-5, rtol=1e-4)
    assert torch.all(sensitivity > 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pruning_sensitivity_accumulates_even_at_zero_loss():
    # Two gray layers on black, both centered on the only pixel. Each layer
    # has RGB sum 1.5. Their derivatives are 1.5*(1-back) and 1.5*(1-front).
    means = torch.tensor([[0.0, 0, 2], [0, 0, 3]], device="cuda")
    view = torch.eye(4, device="cuda")[None]
    sh = means.new_zeros((2, 1, 3))
    opacity = means.new_tensor([0.5, 0.25], requires_grad=True)
    state = {"stats": None}
    for _ in range(2):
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
        track_statistics(params, state, info)
        rgb.backward(torch.zeros_like(rgb))
    expected = means.new_tensor(
        [[1, 0, 0, (0.5 * 1.5 * 0.75) ** 2], [1, 0, 0, (0.25 * 1.5 * 0.5) ** 2]]
    )
    torch.testing.assert_close(state["stats"], 2 * expected)
