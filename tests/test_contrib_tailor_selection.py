# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gsplat.contrib.tailor.strategy import TailorStrategy, selection_mask
from gsplat.exporter import export_splats
from gsplat.scene import GaussianScene


@pytest.mark.parametrize("scale", [1.0, 4.0])
def test_strict_threshold_keeps_even_one_survivor(scale):
    threshold = 1.0861312095724554e-5 * scale
    scores = torch.full((30,), threshold, dtype=torch.float64)
    scores[17] = threshold * 1.01
    assert torch.where(selection_mask(scores, scale))[0].tolist() == [17]


def test_empty_selection_favors_earlier_rows_on_ties(caplog):
    scores = torch.zeros(29)
    scores[[2, 6, 8]] = 1e-7
    scores[15] = 2e-7
    assert torch.where(selection_mask(scores))[0].tolist() == [2, 15]
    assert "Keeping the top 2 of 29" in caplog.text
    assert selection_mask(torch.zeros(3)).tolist() == [True, False, False]


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf")])
def test_invalid_multiplier(scale):
    with pytest.raises(ValueError, match="lambda_scale"):
        TailorStrategy(
            initial_count=2, exploration_cap=2, max_steps=5, lambda_scale=scale
        )
    with pytest.raises(ValueError, match="lambda_scale"):
        selection_mask(torch.ones(2), scale)


@pytest.mark.parametrize(
    "scores", [[], [[1]], [1j], [-1, 0], [float("nan")], [float("inf")]]
)
def test_invalid_scores(scores):
    with pytest.raises(ValueError, match="scores"):
        selection_mask(torch.tensor(scores))


@pytest.mark.parametrize("steps, boundary", [(1, -1), (2, 0)])
def test_selection_requires_one_score_per_row_and_preserves_all_kept(steps, boundary):
    strategy = TailorStrategy(initial_count=2, exploration_cap=2, max_steps=steps)
    means = torch.nn.Parameter(torch.zeros(2, 3))
    params = {"means": means}
    state = strategy.initialize_state()

    def select(score_fn=None):
        strategy.step_post_backward(params, {}, state, boundary, {}, score_fn=score_fn)

    with pytest.raises(ValueError, match="score_fn"):
        select()
    with pytest.raises(ValueError, match="one score per teacher row"):
        select(lambda: torch.ones(3))
    assert strategy.teacher_count is None
    select(lambda: torch.ones(2))
    select(lambda: pytest.fail("Scored the same teacher twice"))
    assert params["means"] is means
    assert strategy.teacher_count == strategy.retained_count == 2


def _training_rows(scene, opts, state):
    """Collect row-aligned tensors for comparison across selection."""
    rows = {
        "parent": scene.signal["parent"],
        "grad2d": state["grad2d"],
        "count": state["count"],
    }
    for name, param in scene.splats.items():
        opt = opts[name]
        assert opt.param_groups[0]["params"][0] is param
        rows[name] = param
        for key in ("exp_avg", "exp_avg_sq"):
            rows[f"{name}.{key}"] = opt.state[param][key]
    return rows


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_select_after_update_then_refine_and_export(device):
    strategy = TailorStrategy(
        initial_count=5,
        exploration_cap=12,
        max_steps=8,
        refine_start_iter=0,
        refine_every=3,
        reset_every=5,
        lambda_scale=4,
    )
    rows = torch.arange(5, device=device)
    splats = torch.nn.ParameterDict(
        {
            "means": rows.float()[:, None].repeat(1, 3),
            "scales": torch.full((5, 3), 0.001, device=device).log(),
            "quats": torch.tensor([[1.0, 0, 0, 0]], device=device).repeat(5, 1),
            "opacities": torch.tensor([0.0, 0, 0, -10, 0], device=device),
            "sh0": torch.zeros(5, 1, 3, device=device),
            "shN": torch.zeros(5, 3, 3, device=device),
        }
    )
    scene = GaussianScene.from_splats(splats, id="scene", signal={"parent": rows})
    params = scene.splats
    opts = {k: torch.optim.Adam([p], lr=0.001) for k, p in params.items()}
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.9)
    state = strategy.initialize_state()
    kept = [1, 3, 6]
    expected = {}

    def score():
        assert not torch.is_grad_enabled()
        assert not expected, "Scored the teacher more than once"
        assert scheduler.last_epoch == 6
        assert scene.signal["parent"].tolist() == [0, 1, 2, 4, 0, 1, 2, 4]
        for key, tensor in _training_rows(scene, opts, state).items():
            expected[key] = tensor[kept]
        scores = torch.full((8,), 2e-5, device=device)
        scores[kept] = 1e-4
        return scores

    counts = []

    def update(step):
        n = scene.num_gaussians()
        counts.append(n)
        means2d = torch.zeros(1, n, 2, device=device, requires_grad=True)
        info = dict(
            means2d=means2d,
            radii=torch.ones(1, n, 2, device=device),
            width=2,
            height=2,
            n_cameras=1,
            gaussian_ids=None,
        )
        strategy.step_pre_backward(params, opts, state, step, info)
        weights = torch.arange(1, n + 1, device=device)
        # Step 3 duplicates four parents and prunes the low-opacity original.
        visible = scene.signal["parent"] != 3
        loss = (means2d[0, :, 0] * weights * visible).sum()
        loss += sum((p.reshape(n, -1).sum(1) * weights).sum() for p in params.values())
        loss.backward()
        for opt in opts.values():
            opt.step()
            opt.zero_grad()
        scheduler.step()

        strategy.step_post_backward(
            params, opts, state, step, info, scene=scene, score_fn=score
        )
        scene.validate()
        for k, opt in opts.items():
            assert opt.state[params[k]]["step"] == step + 1

    for step in range(6):
        update(step)
    torch.testing.assert_close(_training_rows(scene, opts, state), expected)
    assert scene.signal["parent"].tolist() == [1, 4, 2]

    survivors = params["means"]
    for step in range(6, 8):
        update(step)
    assert counts == [5, 5, 5, 5, 8, 8, 3, 3]
    assert params["means"] is survivors
    assert not torch.equal(survivors, expected["means"])
    assert strategy.exploration_cap == 12
    assert strategy.peak_count == 9
    assert strategy.teacher_count == 8
    assert strategy.retained_count == strategy.final_count == 3
    assert b"element vertex 3\n" in export_splats(**params, format="ply")
