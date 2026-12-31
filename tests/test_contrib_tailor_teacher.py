# SPDX-License-Identifier: Apache-2.0
import math
import random
from dataclasses import replace

import numpy as np
import pytest
import torch

from gsplat import rasterization
from gsplat.contrib.tailor import teacher
from gsplat.contrib.tailor.scoring import score_view
from gsplat.contrib.tailor.teacher import ScoringView, score_teacher

cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires CUDA rasterization"
)


def _view(width, height, shift=0.0):
    viewmat = torch.eye(4)
    viewmat[0, 3] = shift
    K = torch.tensor([[24, 0, width / 2], [0, 24, height / 2], [0, 0, 1]])
    return ScoringView(
        viewmat, K, width, height, background=torch.tensor([0.1, 0.5, 0.3])
    )


def _teacher(n=60):
    generator = torch.Generator().manual_seed(42)
    means = torch.rand(n, 3, generator=generator) * 4 - 2
    means[:, 2] += 3
    means[-1, 2] = -1  # Invisible in every view.
    return dict(
        means=means.cuda(),
        quats=torch.tensor([[1.0, 0, 0, 0]], device="cuda").repeat(n, 1),
        scales=torch.full((n, 3), 0.16, device="cuda"),
        opacities=torch.full((n,), 0.55, device="cuda"),
        sh_coeffs=torch.randn(n, 4, 3, generator=generator).cuda(),
        sh_degree=1,
    )


def _dense(view, params):
    viewmat = view.viewmat.cuda()
    background = view.background.cuda()
    _, _, info = rasterization(
        means=params["means"],
        quats=params["quats"],
        scales=params["scales"],
        opacities=params["opacities"],
        colors=params["sh_coeffs"],
        sh_degree=params["sh_degree"],
        viewmats=viewmat[None],
        Ks=view.K.cuda()[None],
        width=view.width,
        height=view.height,
        backgrounds=background[None],
        packed=False,
    )
    return score_view(
        info,
        means=params["means"],
        viewmat=viewmat,
        sh_coeffs=params["sh_coeffs"],
        sh_degree=params["sh_degree"],
        background=background,
    )


def test_tile_ranges_skip_gaps_and_limit_padded_hits():
    depths = [0, 3, 1, 0, 0, 2, 7, 4, 0]
    assert list(teacher._tile_ranges(depths, 16, 2)) == [(1, 3), (5, 7), (7, 8)]
    crowded = [1024] * 64
    ranges = list(teacher._tile_ranges(crowded, 16, 64))
    assert len(ranges) > 1
    assert [i for a, b in ranges for i in range(a, b)] == list(range(64))
    for a, b in ranges:
        assert (b - a) * 16**2 * max(crowded[a:b]) <= teacher._MAX_PADDED_HITS


@cuda
def test_tiled_scores_and_keep_mask_match_dense():
    params = _teacher()
    views = {"b": _view(51, 35), "a": _view(38, 19, 0.3)}
    weights = {"a": 0.04, "b": 0.31}
    expected = sum(
        _dense(v, params) * (weights[name] / math.sqrt(v.width * v.height))
        for name, v in views.items()
    )
    threshold = 1.0861312095724554e-5
    assert expected.max() > threshold and expected[-1] == 0
    for limit in (1, 3, 64):
        scores = score_teacher(views, weights, **params, max_tiles=limit)
        torch.testing.assert_close(scores, expected, rtol=1e-6, atol=1e-12)
        assert torch.equal(scores > threshold, expected > threshold)


@cuda
def test_mask_and_partial_border_tiles():
    params = _teacher()
    view = _view(51, 35)
    mask = torch.zeros(view.height, view.width, dtype=torch.bool)
    mask[::2, :9] = True
    mask[:, -3:] = True

    def score(valid):
        return score_teacher({"v": replace(view, mask=valid)}, {"v": 1.0}, **params)

    left_and_right = score(mask)
    rest = score(~mask)
    assert left_and_right.sum() > 0 and rest.sum() > 0
    expected = _dense(view, params) / math.sqrt(view.width * view.height)
    torch.testing.assert_close(left_and_right + rest, expected, rtol=1e-6, atol=1e-12)
    assert not score(torch.zeros_like(mask)).any()
    params["opacities"].zero_()
    assert not score(None).any()


@cuda
def test_one_valid_corner_pixel_uses_full_image_area():
    params = _teacher(1)
    # Project the gray Gaussian to the center of the bottom-right pixel.
    params["means"][0] = params["means"].new_tensor([2, 1, 3])
    params["sh_coeffs"].zero_()
    mask = torch.zeros(17, 33, dtype=torch.bool)
    mask[-1, -1] = True
    view = replace(_view(33, 17), mask=mask, background=None)
    score = score_teacher({"v": view}, {"v": 0.7}, **params)
    expected = 0.7 * 3 * (0.55 * 0.5) ** 2 / math.sqrt(33 * 17)
    assert score.item() == pytest.approx(expected)


@cuda
def test_crowded_pixel_keeps_every_contributor():
    params = _teacher(1024)
    params["means"][:, :2] = 0
    params["means"][:, 2] = torch.linspace(1, 3, 1024, device="cuda")
    params["opacities"].fill_(0.005)
    view = _view(3, 3)
    scores = score_teacher({"v": view}, {"v": 1.0}, **params)
    assert (scores > 0).all()
    torch.testing.assert_close(scores, _dense(view, params) / 3, rtol=1e-6, atol=1e-14)


@cuda
def test_teacher_pass_preserves_training_state(monkeypatch):
    params = _teacher()
    tensors = [p.requires_grad_() for p in params.values() if torch.is_tensor(p)]
    adam = torch.optim.Adam(tensors, lr=0.0)
    sum(p.sum() for p in tensors).backward()
    adam.step()
    tracked = (
        tensors
        + [p.grad for p in tensors]
        + [v for state in adam.state.values() for v in state.values()]
    )
    before = [v.detach().clone() for v in tracked]

    widths = []

    def render(**kwargs):
        assert not torch.is_grad_enabled()
        widths.append(kwargs["width"])
        return rasterization(**kwargs)

    monkeypatch.setattr(teacher, "rasterization", render)
    loader = torch.utils.data.DataLoader(range(10), shuffle=True)
    rng = torch.get_rng_state()
    expected = next(iter(loader))
    torch.set_rng_state(rng)
    cuda_rng = torch.cuda.get_rng_state()
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    scores = score_teacher(
        {"b": _view(17, 9), "a": _view(21, 17)}, {"a": 0.4, "b": 0.6}, **params
    )
    assert widths == [21, 17]
    assert scores.dtype == torch.float64 and not scores.requires_grad
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)
    assert random.getstate() == python_rng
    np.testing.assert_equal(np.random.get_state(), numpy_rng)
    assert torch.equal(next(iter(loader)), expected)
    for original, current in zip(before, tracked):
        assert torch.equal(original, current)
