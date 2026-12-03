# SPDX-FileCopyrightText: Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the functions in the CUDA extension.

Usage:
```bash
pytest <THIS_PY_FILE> -s
```
"""


import math

import pytest
from torch import nn
import torch

import gsplat
from gsplat.satellite_density import gradient_adapt
from gsplat.strategy.ops import flip_clone, prune_long_axis, spacing_split

device = torch.device("cuda:0")


def test_mcmc_strategy_positional_constructor():
    from gsplat.strategy import MCMCStrategy

    strategy = MCMCStrategy(123, 4.5, 6, 7, 8, 9, 0.1, True, 0.2, 30.0)

    assert strategy.cap_max == 123
    assert strategy.noise_lr == 4.5
    assert strategy.refine_start_iter == 6
    assert strategy.refine_stop_iter == 7
    assert strategy.noise_injection_stop_iter == 8
    assert strategy.refine_every == 9
    assert strategy.min_opacity == 0.1
    assert strategy.verbose is True
    assert strategy.noise_opacity_t == 0.2
    assert strategy.noise_opacity_k == 30.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.skipif(not gsplat.has_3dgs(), reason="3DGS support isn't built in")
def test_strategy():
    from gsplat.rendering import rasterization
    from gsplat.strategy import DefaultStrategy, MCMCStrategy

    torch.manual_seed(42)

    # Prepare Gaussians
    N = 100
    params = torch.nn.ParameterDict(
        {
            "means": torch.randn(N, 3),
            "scales": torch.rand(N, 3),
            "quats": torch.randn(N, 4),
            "opacities": torch.rand(N),
            "colors": torch.rand(N, 3),
        }
    ).to(device)
    optimizers = {k: torch.optim.Adam([v], lr=1e-3) for k, v in params.items()}

    # A dummy rendering call
    render_colors, render_alphas, info = rasterization(
        means=params["means"],
        quats=params["quats"],  # F.normalize is fused into the kernel
        scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]),
        colors=params["colors"],
        viewmats=torch.eye(4).unsqueeze(0).to(device),
        Ks=torch.eye(3).unsqueeze(0).to(device),
        width=10,
        height=10,
        packed=False,
    )

    # Test DefaultStrategy
    strategy = DefaultStrategy(verbose=True)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()
    strategy.step_pre_backward(params, optimizers, state, step=600, info=info)
    render_colors.mean().backward(retain_graph=True)
    strategy.step_post_backward(params, optimizers, state, step=600, info=info)

    # Test MCMCStrategy
    strategy = MCMCStrategy(verbose=True)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()
    render_colors.mean().backward(retain_graph=True)
    strategy.step_post_backward(params, optimizers, state, step=600, info=info, lr=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.skipif(not gsplat.has_3dgs(), reason="3DGS support isn't built in")
def test_strategy_requires_grad():
    from gsplat.rendering import rasterization
    from gsplat.strategy import DefaultStrategy, MCMCStrategy

    def assert_consistent_sizes(params):
        sizes = [v.shape[0] for v in params.values()]
        assert all([s == sizes[0] for s in sizes])

    torch.manual_seed(42)

    # Prepare Gaussians
    N = 100
    params = torch.nn.ParameterDict(
        {
            "means": torch.randn(N, 3),
            "scales": torch.rand(N, 3),
            "quats": torch.randn(N, 4),
            "opacities": torch.rand(N),
            "colors": torch.rand(N, 3),
            "non_trainable_features": torch.rand(N, 3),
        }
    ).to(device)
    params["non_trainable_features"].requires_grad = False
    requires_grad_map = {k: v.requires_grad for k, v in params.items()}
    optimizers = {
        k: torch.optim.Adam([v], lr=1e-3) for k, v in params.items() if v.requires_grad
    }

    # A dummy rendering call
    render_colors, render_alphas, info = rasterization(
        means=params["means"],
        quats=params["quats"],  # F.normalize is fused into the kernel
        scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]),
        colors=params["colors"],
        viewmats=torch.eye(4).unsqueeze(0).to(device),
        Ks=torch.eye(3).unsqueeze(0).to(device),
        width=10,
        height=10,
        packed=False,
    )

    # Test DefaultStrategy
    strategy = DefaultStrategy(verbose=True)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()
    strategy.step_pre_backward(params, optimizers, state, step=600, info=info)
    render_colors.mean().backward(retain_graph=True)
    strategy.step_post_backward(params, optimizers, state, step=600, info=info)
    for k, v in params.items():
        assert v.requires_grad == requires_grad_map[k]
    assert params["non_trainable_features"].grad is None
    assert_consistent_sizes(params)
    # Test MCMCStrategy
    strategy = MCMCStrategy(verbose=True)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()
    render_colors.mean().backward(retain_graph=True)
    strategy.step_post_backward(params, optimizers, state, step=600, info=info, lr=1e-3)
    assert params["non_trainable_features"].grad is None
    for k, v in params.items():
        assert v.requires_grad == requires_grad_map[k]
    assert_consistent_sizes(params)


# Satellite density operations


def _params(scales):
    n = scales.shape[0]
    params = {
        "means": torch.nn.Parameter(torch.zeros(n, 3)),
        "scales": torch.nn.Parameter(scales.log()),
        "quats": torch.nn.Parameter(
            torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n, 4).contiguous()
        ),
        "opacities": torch.nn.Parameter(torch.zeros(n)),
        "normal_direction": torch.nn.Parameter(
            torch.tensor([[0.0, 0.0, 1.0]]).expand(n, 3).contiguous()
        ),
        "normal_sign": torch.nn.Parameter(torch.full((n,), 2.0)),
    }
    optimizers = {
        name: torch.optim.Adam([value], lr=0.01) for name, value in params.items()
    }
    return params, optimizers


def test_flip_clone_negates_the_sign_and_separates_the_pair():
    params, optimizers = _params(torch.full((4, 3), 0.4))
    mask = torch.tensor([True, False, False, False])
    added = flip_clone(params, optimizers, {}, mask)
    assert added == 1
    assert params["means"].shape[0] == 5
    assert params["normal_sign"][-1].item() == pytest.approx(-2.0)
    assert params["means"][0, 2].item() > 0
    assert params["means"][-1, 2].item() < 0


def test_spacing_split_and_long_axis_prune():
    params, optimizers = _params(torch.tensor([[0.1, 0.1, 3.0], [0.1, 0.1, 0.1]]))
    added = spacing_split(params, optimizers, {}, footprint=4.0)
    assert added == 1
    assert params["means"].shape[0] == 3
    params, optimizers = _params(torch.tensor([[0.2, 0.2, 5.0], [0.2, 0.2, 0.2]]))
    removed = prune_long_axis(params, optimizers, {}, scene_scale=10.0, factor=0.1)
    assert removed == 1
    assert params["means"].shape[0] == 1
    assert torch.exp(params["scales"]).amax().item() == pytest.approx(0.2)


# Gradient-driven growth


def test_gradient_growth_respects_the_threshold_and_cap():
    means = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [8.0, 0.0, 0.0]]
    )
    scales = torch.zeros(4, 3)
    scales[3] = math.log(10.0)
    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(means, requires_grad=False),
            "scales": torch.nn.Parameter(scales, requires_grad=False),
            "quats": torch.nn.Parameter(
                torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(4, 1), requires_grad=False
            ),
            "opacities": torch.nn.Parameter(torch.full((4,), 2.0), requires_grad=False),
        }
    )
    quiet = params["means"].detach().clone()
    gradient_adapt(
        params,
        {},
        {},
        torch.tensor([0.00001, 0.00001, 0.00001, 0.00001]),
        torch.ones(4),
        footprint=4.0,
        cap=10,
    )
    assert params["means"].shape[0] == 4
    torch.testing.assert_close(params["means"], quiet)
    gradient_adapt(
        params,
        {},
        {},
        torch.tensor([0.00001, 0.001, 0.00001, 0.01]),
        torch.ones(4),
        footprint=4.0,
        cap=5,
    )
    assert params["means"].shape[0] == 5


# Viewport density and split ordering


def test_full_pixel_grid_matches_the_frame_viewport_score():
    from gsplat.satellite_density import ViewportDensity

    means = torch.zeros(1, 2, requires_grad=True)
    means.grad = torch.tensor([[2.0, 0.0]])
    radius = torch.ones(1)
    frame = ViewportDensity()
    frame.observe(means, radius, 4, 4)
    row, column = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="ij")
    pixels = torch.stack((column, row), dim=-1)
    grid = ViewportDensity()
    grid.observe(means, radius, 4, 4, pixels)
    torch.testing.assert_close(frame.total, grid.total)
    partial = ViewportDensity()
    partial.observe(means, radius, 4, 4, pixels[:1, :1])
    torch.testing.assert_close(partial.total, frame.total / 16.0)


def _split_params() -> nn.ParameterDict:
    return nn.ParameterDict(
        {
            "means": nn.Parameter(
                torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
            ),
            "scales": nn.Parameter(
                torch.tensor(
                    [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [math.log(4.0), 0.0, 0.0]]
                )
            ),
            "quats": nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(3, 1)),
            "opacities": nn.Parameter(torch.zeros(3)),
            "color_logits": nn.Parameter(
                torch.tensor([[0.2, 0.0, 0.0], [0.5, 0.5, 0.5], [0.9, 0.1, 0.0]])
            ),
        }
    )


@pytest.mark.parametrize(
    "layout,selection,parents",
    [
        pytest.param("point", None, [0, 0, 2, 2], id="point"),
        pytest.param("point", [2, 0], [2, 2, 0, 0], id="point-score-order"),
        pytest.param("batch", None, [0, 2, 0, 2], id="batch-default"),
    ],
)
def test_split_preserves_child_order_and_parameters(layout, selection, parents):
    from gsplat.strategy.ops import split

    torch.manual_seed(3)
    params = _split_params()
    before = {name: value.detach().clone() for name, value in params.items()}
    optimizers = {
        name: torch.optim.Adam([value], lr=1e-3) for name, value in params.items()
    }
    mask = torch.tensor([True, False, True])
    noise = torch.randn(2, 2, 3).reshape(4, 3)
    torch.manual_seed(3)
    kwargs = {}
    if layout == "point":
        kwargs["noise_layout"] = layout
    if selection is not None:
        kwargs["selection"] = torch.tensor(selection)
    split(params, optimizers, {}, mask, **kwargs)
    assert params["means"].shape[0] == 5
    for name, value in before.items():
        torch.testing.assert_close(params[name][0], value[1])
        expected = value[parents]
        if name == "means":
            expected = expected + noise * before["scales"][parents].exp()
        elif name == "scales":
            expected = (expected.exp() / 1.6).log()
        torch.testing.assert_close(params[name][1:], expected)
