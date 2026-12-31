# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gsplat import rasterization
from gsplat.contrib.tailor.scoring import _score_contributors, score_view


def _composite(pixels, colors, background, omit=None):
    """Render tiny front-to-back (row, alpha) lists in float64 on CPU."""
    image = torch.zeros(len(pixels), 3, dtype=torch.float64)
    depth = max(map(len, pixels))
    ids = torch.full((len(pixels), depth), -1, dtype=torch.int32)
    weights = torch.zeros_like(ids, dtype=torch.float64)
    alpha = torch.zeros(len(pixels), dtype=torch.float64)
    for p, layers in enumerate(pixels):
        transmittance = 1.0
        count = 0
        for row, opacity in layers:
            if row == omit or opacity < 1 / 255:
                continue
            opacity = min(0.99, opacity)
            next_t = transmittance * (1 - opacity)
            if next_t <= 1e-4:
                break
            weight = transmittance * opacity
            image[p] += weight * colors[row]
            ids[p, count] = row
            weights[p, count] = weight
            count += 1
            transmittance = next_t
        image[p] += transmittance * background
        alpha[p] = 1 - transmittance
    return image, ids, weights, alpha


def _cpu_scores(pixels, colors, background):
    colors = torch.tensor(colors, dtype=torch.float64)
    background = torch.tensor(background, dtype=torch.float64)
    image, ids, weights, alpha = _composite(pixels, colors, background)
    scores = _score_contributors(ids, weights, alpha, colors, background)
    removed = []
    for row in range(len(colors)):
        without, *_ = _composite(pixels, colors, background, omit=row)
        removed.append((image - without).square().sum())
    return scores, torch.stack(removed)


def test_scores_match_independent_removal():
    pixels = [
        [(3, 0.8), (0, 0.4), (2, 0.7)],
        [(0, 0.3), (3, 0.5)],
        [(1, 0.001), (2, 1.0)],
        [],
    ]
    colors = [[0, 1, 0], [1, 1, 1], [0.2, 0.3, 0.9], [1, 0, 0]]
    scores, removed = _cpu_scores(pixels, colors, [0.1, 0.4, 0.2])
    torch.testing.assert_close(scores, removed, rtol=1e-12, atol=1e-14)
    assert scores[1] == 0  # Below the renderer's alpha threshold.


def test_rgb_channels_cannot_cancel_and_matching_background_has_no_cost():
    pixels = [[(2, 0.5)], [(1, 0.8), (0, 0.7)]]
    colors = [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [1, 0, 0.5]]
    scores, removed = _cpu_scores(pixels, colors, [0.5, 0.5, 0.5])
    torch.testing.assert_close(scores, removed, rtol=1e-12, atol=1e-14)
    assert scores.tolist() == pytest.approx([0, 0, 0.25**2 + (-0.25) ** 2])


def test_empty_view_scores_all_teacher_rows_zero():
    scores, _ = _cpu_scores([[], []], [[1, 0, 0], [0, 1, 0]], [0, 0, 0])
    assert scores.tolist() == [0, 0]


@pytest.mark.parametrize("shape", [(2, 2), (2, 2, 2)])
def test_reject_packed_or_multiple_views(shape):
    with pytest.raises(ValueError, match="one view rendered with packed=False"):
        score_view(
            {"means2d": torch.zeros(shape)},
            means=torch.zeros(2, 3),
            viewmat=torch.eye(4),
            sh_coeffs=torch.zeros(2, 1, 3),
            sh_degree=0,
        )


def test_removal_can_expose_a_terminated_tail():
    # Two gray layers leave T = 0.0016. The third would drop it below 1e-4.
    gray = [0.5, 0.5, 0.5]
    scores, removed = _cpu_scores(
        [[(0, 0.96), (1, 0.96), (2, 0.96)]], [gray, gray, [1, 0, 0]], gray
    )
    assert scores.tolist() == [0, 0, 0]
    assert removed.tolist() == pytest.approx([0.75 * 0.0384**2] * 2 + [0])


@torch.no_grad()
def _cuda_scores(means, opacities, sh, width, height, background):
    """Compare dense teacher scores with a fresh render per removed row."""
    means = torch.tensor(means, device="cuda")
    opacities = torch.tensor(opacities, device="cuda")
    sh = sh.cuda()
    background = torch.tensor(background, device="cuda")
    viewmat = torch.eye(4, device="cuda")
    viewmat[0, 3] = -0.5
    K = torch.tensor([[9, 0, width / 2], [0, 9, height / 2], [0, 0, 1]], device="cuda")
    quats = means.new_tensor([1, 0, 0, 0]).repeat(len(means), 1)
    scales = torch.full_like(means, 0.18)

    def render(keep):
        return rasterization(
            means=means[keep],
            quats=quats[keep],
            scales=scales[keep],
            opacities=opacities[keep],
            colors=sh[keep],
            viewmats=viewmat[None],
            Ks=K[None],
            width=width,
            height=height,
            sh_degree=1,
            packed=False,
            backgrounds=background[None],
        )

    rows = torch.arange(len(means), device="cuda")
    image, alpha, info = render(rows)
    scores = score_view(
        info,
        means=means,
        viewmat=viewmat,
        sh_coeffs=sh,
        sh_degree=1,
        background=background,
    )
    removed = []
    for row in range(len(means)):
        without, _, _ = render(rows != row)
        removed.append((image.double() - without.double()).square().sum())
    return scores, torch.stack(removed), alpha


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA rasterization")
def test_cuda_scores_match_removing_each_gaussian():
    # Rows are not in depth order. Row 1 is behind the camera, row 3 is
    # centered on the leftmost pixel, and rows 0, 2 and 4 overlap.
    means = [[0.5, 0, 3], [0.5, 0, -1], [0.5, 0, 1.5], [-0.5, 0, 2.25], [0.5, 0, 2]]
    sh = torch.zeros(5, 4, 3)
    sh[:, 0] = torch.tensor(
        [[0.5, -1, 0], [0, 0, 0], [-2.5, 0.8, 0.5], [1, 0, -0.3], [0.3, 0.3, 0.2]]
    )
    sh[2, 2] = torch.tensor([0.1, -0.3, 0.5])
    sh[3, 3] = torch.tensor([0.0, 1.0, -1.0])
    scores, removed, alpha = _cuda_scores(
        means, [0.6, 0.9, 0.8, 0.7, 0.4], sh, 9, 7, [0.1, 0.4, 0.2]
    )
    assert alpha[0, 3, 0, 0] > 0.6
    assert scores[1] == 0
    assert (removed > 0).tolist() == [True, False, True, True, True]
    torch.testing.assert_close(scores, removed, rtol=1e-5, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA rasterization")
def test_cuda_early_termination_excludes_unseen_tail():
    sh = torch.zeros(3, 4, 3)
    sh[2, 0, 0] = 1.0
    scores, removed, _ = _cuda_scores(
        [[0.5, 0, 1], [0.5, 0, 2], [0.5, 0, 3]],
        [0.96] * 3,
        sh,
        1,
        1,
        [0.5] * 3,
    )
    assert scores.tolist() == [0, 0, 0]
    assert (removed[:2] > 1e-5).all()
    assert removed[2] == 0
