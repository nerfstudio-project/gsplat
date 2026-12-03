# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared appearance heads and illumination, independent of providers."""

import copy
from datetime import datetime, timezone
from pathlib import Path
import sys

import pytest
from torch import nn
import torch

from gsplat.losses import (
    apply_in_shadow_color,
    sun_direction_enu,
    sun_direction_from_timestamp,
    sun_shadow_factor,
)


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from satellite_utils import RpcgsAppearance, init_color_logits
from utils import AppearanceOptModule


# Shared gain/bias appearance


def test_appearance_head_starts_at_unit_gain_and_zero_bias():
    torch.manual_seed(0)
    views, gaussians = 4, 10
    head = RpcgsAppearance(views)
    assert head.view_embedding.shape == (views, 8)
    assert head.mlp[0].in_features == 3 + 16
    assert head.mlp[-1].out_features == 6
    assert [layer.out_features for layer in head.mlp if isinstance(layer, nn.Linear)][
        :2
    ] == [32, 32]
    base = torch.rand(gaussians, 3)
    codes = torch.randn(gaussians, 8) * 0.01
    for view in (None, 0, views - 1):
        gain, bias = head.gain_bias(base, codes, view)
        torch.testing.assert_close(gain, torch.ones_like(base))
        torch.testing.assert_close(bias, torch.zeros_like(base))
        torch.testing.assert_close(head(base, codes, view), base)


def _assert_appearance_values_and_gradients(actual, expected, leaves, ref_leaves):
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-6, rtol=2e-5)
    weight = torch.randn_like(expected)
    grads = torch.autograd.grad(
        actual, leaves, weight.to(actual.device), allow_unused=True
    )
    ref_grads = torch.autograd.grad(expected, ref_leaves, weight, allow_unused=True)
    for grad, ref_grad in zip(grads, ref_grads):
        if ref_grad is None:
            assert grad is None
        elif grad is None:
            # A zero-width embedding is omitted by the folded evaluation.
            assert ref_grad.numel() == 0
        else:
            torch.testing.assert_close(grad.cpu(), ref_grad, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize(
    "cameras,embed_dim,degree,max_degree,train_view",
    [(1, 16, 0, 0, False), (3, 16, 1, 3, True), (2, 0, 0, 0, True)],
)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_folded_appearance_values_and_gradients(
    device, cameras, embed_dim, degree, max_degree, train_view
):
    from gsplat.cuda._torch_impl import _eval_sh_bases_fast

    torch.manual_seed(19)
    reference = AppearanceOptModule(3, 8, embed_dim, sh_degree=max_degree)
    module = copy.deepcopy(reference).to(device)
    ref_features = torch.randn(17, 8, requires_grad=True)
    features = ref_features.detach().to(device).requires_grad_()
    ids = torch.arange(cameras) if train_view else None
    embeds = reference.embeds(ids) if train_view else torch.zeros(cameras, embed_dim)
    ref_dirs = torch.randn(cameras, 17, 3, requires_grad=True)
    dirs = ref_dirs.detach().to(device).requires_grad_()
    bases = torch.zeros(17, cameras, (max_degree + 1) ** 2)
    bases[..., : (degree + 1) ** 2] = _eval_sh_bases_fast(
        (degree + 1) ** 2,
        torch.nn.functional.normalize(ref_dirs.transpose(0, 1), dim=-1),
    )
    expected = (
        reference.color_head(
            torch.cat(
                (
                    embeds.expand(17, -1, -1),
                    ref_features[:, None].expand(-1, cameras, -1),
                    bases,
                ),
                dim=-1,
            ).reshape(17 * cameras, -1)
        )
        .reshape(17, cameras, 3)
        .transpose(0, 1)
    )
    actual = module(
        features,
        ids.to(device) if train_view else None,
        dirs,
        sh_degree=degree,
    )
    _assert_appearance_values_and_gradients(
        actual,
        expected,
        (features, dirs, *module.parameters()),
        (ref_features, ref_dirs, *reference.parameters()),
    )


@pytest.mark.parametrize("view", [None, 2])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_folded_rpcgs_values_and_gradients(device, view):
    torch.manual_seed(23)
    reference = RpcgsAppearance(3)
    # The initialized zero final layer would hide earlier gradient errors.
    torch.nn.init.normal_(reference.mlp[-1].weight, std=0.1)
    module = copy.deepcopy(reference).to(device)
    ref_base = torch.randn(17, 3, requires_grad=True)
    ref_codes = torch.randn(17, 8, requires_grad=True)
    base = ref_base.detach().to(device).requires_grad_()
    codes = ref_codes.detach().to(device).requires_grad_()
    code = (
        reference.view_embedding.mean(0)
        if view is None
        else reference.view_embedding[view]
    )
    log_gain, bias = reference.mlp(
        torch.cat((ref_base, ref_codes, code.expand(17, -1)), dim=-1)
    ).chunk(2, dim=-1)
    expected = torch.cat((torch.exp(0.1 * log_gain.clamp(-10, 10)), 0.1 * bias), dim=-1)
    actual = torch.cat(module.gain_bias(base, codes, view), dim=-1)
    _assert_appearance_values_and_gradients(
        actual,
        expected,
        (base, codes, *module.parameters()),
        (ref_base, ref_codes, *reference.parameters()),
    )


def test_color_logits_clamp_and_replace_missing_samples():
    logits = init_color_logits(torch.tensor([[0.0, 1.0, float("nan")]]))
    torch.testing.assert_close(
        torch.sigmoid(logits), torch.tensor([[0.01, 0.99, 0.5]]), rtol=0, atol=1e-6
    )


# Illumination and appearance


def test_sun_terms():
    shadow = sun_shadow_factor(torch.tensor(10.0), torch.tensor(12.0), 0.4)
    assert shadow.item() == pytest.approx(torch.exp(torch.tensor(-0.8)).item())
    color = apply_in_shadow_color(
        torch.ones(2, 3), shadow.expand(2), torch.full((3,), 0.05)
    )
    assert color.shape == (2, 3)
    direction = sun_direction_enu(0.0, 90.0)
    torch.testing.assert_close(
        direction, torch.tensor([0.0, 0.0, 1.0]), atol=1e-5, rtol=1e-5
    )
    noon = datetime(2026, 6, 21, 12, 0, tzinfo=timezone.utc).timestamp()
    midnight = datetime(2026, 6, 21, 0, 0, tzinfo=timezone.utc).timestamp()
    assert (
        sun_direction_from_timestamp(0.0, 0.0, noon)[2]
        > sun_direction_from_timestamp(0.0, 0.0, midnight)[2]
    )
