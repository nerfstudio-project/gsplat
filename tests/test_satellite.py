# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic satellite training, configuration, and application integration."""

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gsplat.rpc import RPCModel, geodetic_to_enu, rpc_localize, rpc_with_pixel_offset
from gsplat.satellite_rendering import normal_stencil_alpha_mask


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from datasets.satellite import (
    SatelliteParser,
    margin_ground_half_extents,
    square_midbank_windows,
)
from satellite_trainer import (
    ADAM_EPS,
    Config,
    SEEDS_PER_10M2,
    SPLATS_PER_10M2,
    SatelliteTrainer,
    clamp_axis_length,
    count_for_scene,
    las_anchor_penalty,
    las_crop_count,
    last_visible_gaussians,
    opacity_reset_due,
    photometric_loss,
    position_learning_rate,
    prepare_fused_targets,
    resolve_scene_counts,
    rpcgs_density_due,
    satellite_mcmc,
    satellite_schedule,
    scene_box_mask,
    scene_parser,
    seed_extent,
    snap_to_median_depth,
    surface_prune_due,
    surface_prune_mask,
    surface_snap_due,
    view_order,
)
import satellite_trainer
from simple_viewer import frame_for_means

ORIGIN = torch.tensor([10.0, 20.0, 100.0], dtype=torch.float64)


# Training and outputs


def test_schedule_and_position_lr_match_the_recipe(
    satellite_config,
):
    schedule = satellite_schedule(5000)
    assert schedule["normal_start"] == 1167
    assert schedule["densify_interval"] == max(1, round(100 * 5000 / 30000))
    assert schedule["shadow_start"] == round(1000 * 5000 / 30000)
    assert schedule["surface_protect"] == max(1, round(400 * 5000 / 30000))
    assert schedule["dn"] == pytest.approx(0.01)
    split = satellite_schedule(5000, normal=0.2, dn=0.01)
    assert split["normal"] == pytest.approx(0.2)
    assert split["dn"] == pytest.approx(0.01)
    assert schedule["cap"] == 200000
    assert schedule["distortion"] == pytest.approx(0.1)
    assert schedule["normal"] == pytest.approx(0.01)
    start = 0.00016 * (640.0**2 + 640.0**2) ** 0.5
    assert position_learning_rate(0, 5000, start) == pytest.approx(0.1448, rel=1e-3)
    assert position_learning_rate(5000, 5000, start) == pytest.approx(0.01 * start)
    assert schedule["densify_start"] == 83
    assert schedule["densify_end"] == 2500
    assert schedule["opacity_reset"] == 500
    assert schedule["gradient_threshold"] == pytest.approx(0.0002)
    assert schedule["flip_fraction"] == pytest.approx(0.05)
    assert rpcgs_density_due(100, 83, 2500, 100)
    assert rpcgs_density_due(2400, 83, 2500, 100)
    assert not rpcgs_density_due(83, 83, 2500, 100)
    assert not rpcgs_density_due(2500, 83, 2500, 100)
    assert surface_snap_due(1200, 1167, 2500, 100)
    assert not surface_snap_due(1167, 1167, 2500, 100)
    assert not surface_snap_due(2500, 1167, 2500, 100)
    assert surface_prune_due(1267, 1167, 2500, 100)
    assert surface_prune_due(2467, 1167, 2500, 100)
    assert not surface_prune_due(1167, 1167, 2500, 100)
    assert not surface_prune_due(2500, 1167, 2500, 100)
    cfg = satellite_config(Path("."))
    assert not cfg.mcmc and not cfg.surface_snap and not cfg.surface_prune
    mcmc = satellite_mcmc(schedule)
    assert mcmc.noise_lr == 0.0
    assert mcmc.refine_start_iter == 83
    assert mcmc.refine_stop_iter == 2500
    assert mcmc.refine_every == schedule["densify_interval"]
    assert mcmc.cap_max == 200000
    assert mcmc.min_opacity == pytest.approx(0.005)
    free = torch.tensor([[0.0, 3.0]])
    clamp_axis_length(free, 0.0)
    assert float(free[0, 1]) == pytest.approx(3.0)
    clamp_axis_length(free, 10.0)
    assert float(free.exp().max()) == pytest.approx(10.0)
    assert opacity_reset_due(500, 2500, 500, 5000)
    assert opacity_reset_due(2000, 2500, 500, 5000)
    assert not opacity_reset_due(2500, 2500, 500, 5000)
    assert not opacity_reset_due(3000, 2500, 500, 5000)


def test_median_depth_snap_follows_the_ray_and_caps_the_move():
    means = torch.zeros(2, 3)
    means2d = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    depth = torch.zeros(4, 4)
    depth[1, 1] = 10.0
    depth[2, 2] = 80.0
    alpha = torch.ones(4, 4)
    rays = torch.zeros(4, 4, 6)
    rays[..., 5] = 1.0
    moved = snap_to_median_depth(means, means2d, depth, alpha, rays)
    assert moved == 2
    assert float(means[0, 2]) == pytest.approx(10.0)
    assert float(means[1, 2]) == pytest.approx(50.0)


def test_surface_prune_keeps_a_recent_hit_and_the_floor():
    small = surface_prune_mask(
        torch.zeros(4),
        torch.full((4,), -1),
        step=1600,
        unseen_after=1567,
        min_keep=20_000,
    )
    assert not bool(small.any())
    early = surface_prune_mask(
        torch.tensor([-7.0, 0.0, 0.0]),
        torch.tensor([-1, 10, 1260]),
        step=1267,
        unseen_after=1567,
        min_keep=1,
    )
    assert early.tolist() == [True, False, False]
    late = surface_prune_mask(
        torch.zeros(4),
        torch.tensor([-1, -1, -1, 1590]),
        step=1600,
        unseen_after=1567,
        min_keep=2,
    )
    assert int(late.sum()) == 2
    assert not bool(late[3])
    last = torch.zeros(16, 16, dtype=torch.int32)
    alpha = torch.zeros(16, 16)
    last[0, 0] = 2
    alpha[0, 0] = 1.0
    ids = torch.tensor([4, 7, 9], dtype=torch.int32)
    offsets = torch.zeros(2, dtype=torch.int32)
    visible = last_visible_gaussians(last, alpha, ids, offsets)
    assert visible.tolist() == [7]
    means = torch.tensor([[0.0, 0.0, 0.0], [6.0, 8.0, 0.0]])
    assert seed_extent(means) == pytest.approx(5.0)
    order = view_order(4, 4, 3)
    assert sorted(order) == [0, 1, 2, 3]
    assert view_order(4, 4, 3) == order


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_trainer_reuses_rays_on_selected_device(
    make_satellite_scene, satellite_config, tmp_path
):
    gpu_device = torch.device("cuda:0")
    trainer = SatelliteTrainer(
        satellite_config(make_satellite_scene(tmp_path), backend=gpu_device.type)
    )
    assert all(ray.device == gpu_device for ray in trainer.parser.rays)
    first = trainer._batch(0)["rays"]
    second = trainer._batch(0)["rays"]
    assert first.device == gpu_device
    assert first.data_ptr() == trainer.parser.rays[0].data_ptr()
    assert second.data_ptr() == first.data_ptr()
    torch.testing.assert_close(first[0], trainer.parser.rays[0])


@pytest.mark.parametrize(
    "overrides", [{}, {"wrapping": False}, {"rpc_expected_depth": True}]
)
def test_trainer_requires_cuda_before_loading_scene(
    satellite_config, tmp_path, monkeypatch, overrides
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="SatelliteTrainer requires CUDA"):
        SatelliteTrainer(satellite_config(tmp_path, **overrides))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA training")
def test_optional_modules_stay_off_until_requested(
    make_satellite_scene, satellite_config, tmp_path
):
    scene = make_satellite_scene(tmp_path)
    default = SatelliteTrainer(satellite_config(scene))
    assert "normal_direction" in default.splats
    assert "embeddings" not in default.splats
    assert default.parser.color_mode == "rpcgs"
    assert default.appearance is None and default.in_shadow is None
    assert default.height_grid is None
    assert default.cfg.random_bkgd is False
    assert default.parser.crop_mode == "overlap"
    plain = SatelliteTrainer(satellite_config(scene, wrapping=False))
    assert plain.cfg.strict_normal_stencil_alpha is True
    assert "normal_direction" not in plain.splats
    assert plain.appearance is None and plain.in_shadow is None
    wrapped = SatelliteTrainer(satellite_config(scene, wrapping=True))
    assert "normal_direction" in wrapped.splats
    appearance = SatelliteTrainer(satellite_config(scene, app_opt=True))
    assert appearance.appearance is not None and appearance.in_shadow is None
    shaded = SatelliteTrainer(satellite_config(scene, shadows=True))
    assert shaded.in_shadow is not None
    assert torch.allclose(shaded.in_shadow, torch.full_like(shaded.in_shadow, 0.05))


def test_satellite_configuration_defaults():
    recipe = Config(
        data_dir=".",
        origin_lon=0.0,
        origin_lat=0.0,
        origin_alt=0.0,
        east_m=1.0,
        north_m=1.0,
    )
    assert recipe.crop_mode == "square"
    assert recipe.crop_margin_px == 24
    assert recipe.match_luminance is True
    assert recipe.random_bkgd is False
    assert recipe.strict_normal_stencil_alpha is True
    assert recipe.app_opt is True
    assert recipe.rpcgs_appearance is True
    assert recipe.mcmc is False
    assert recipe.steps == 10000
    assert recipe.max_scale == 5.0
    assert recipe.max_gaussians == 0
    assert recipe.seed_count == 0
    assert recipe.splats_per_10m2 == pytest.approx(SPLATS_PER_10M2)
    assert recipe.seeds_per_10m2 == pytest.approx(SEEDS_PER_10M2)
    wide = Config(
        data_dir=".",
        origin_lon=0.0,
        origin_lat=0.0,
        origin_alt=0.0,
        east_m=640.0,
        north_m=640.0,
    )
    resolve_scene_counts(wide)
    assert wide.max_gaussians == 212992
    assert wide.seed_count == 16384
    castle = Config(
        data_dir=".",
        origin_lon=0.0,
        origin_lat=0.0,
        origin_alt=0.0,
        east_m=320.0,
        north_m=320.0,
        max_gaussians=200000,
        seed_count=16000,
    )
    resolve_scene_counts(castle)
    assert castle.max_gaussians == 200000
    assert castle.seed_count == 16000
    assert count_for_scene(320.0, 320.0, SPLATS_PER_10M2) == 53248
    assert count_for_scene(320.0, 320.0, SEEDS_PER_10M2) == 4096
    lidar = Config(
        data_dir=".",
        origin_lon=0.0,
        origin_lat=0.0,
        origin_alt=0.0,
        east_m=320.0,
        north_m=320.0,
        init_las="lidar",
    )
    resolve_scene_counts(lidar)
    assert lidar.seed_count == 4096
    lidar.seeds_per_10m2 = 6.2
    lidar.seed_count = 0
    resolve_scene_counts(lidar)
    assert lidar.seed_count == 253952
    assert recipe.save_every == 0
    assert recipe.init_las is None
    assert recipe.seed_count == 0
    assert recipe.las_anchor_m == 0.0
    assert recipe.las_anchor_weight == 1.0
    assert recipe.report_psnr is False
    assert recipe.normal_lambda == pytest.approx(0.01)
    assert recipe.dn_lambda == pytest.approx(0.01)
    assert recipe.distortion_lambda == pytest.approx(0.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA rasterization")
def test_one_wrapping_step_checkpoints_every_training_view(
    make_satellite_scene, satellite_config, tmp_path
):
    scene = make_satellite_scene(tmp_path)
    trainer = SatelliteTrainer(
        satellite_config(
            scene,
            wrapping=True,
            result_dir=str(tmp_path / "run"),
        )
    )
    assert trainer.optimizers["means"].param_groups[0]["eps"] == ADAM_EPS
    initial_means = trainer.splats["means"].detach().clone()
    payload = trainer.train()
    torch.testing.assert_close(trainer.splats["means"], initial_means)
    assert payload["names"] == ["view_a.ppm", "view_b.ppm"]
    assert "normal_direction" in payload["splats"]
    assert "appearance" not in payload and "in_shadow" not in payload
    loaded = torch.load(tmp_path / "run" / "checkpoint.pt", weights_only=False)
    assert loaded["names"] == payload["names"]
    torch.testing.assert_close(loaded["splats"]["means"], payload["splats"]["means"])
    # The last step is an opacity-reset step. The saved values stay at the
    # trained opacity instead of the 0.01 reset.
    saved_opacity = torch.sigmoid(loaded["splats"]["opacities"])
    assert float(saved_opacity.median()) > 0.02
    assert not (tmp_path / "run" / "psnr.json").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA rasterization")
def test_resume_trains_only_rows_outside_the_held_mask(
    make_satellite_scene, satellite_config, tmp_path
):
    scene = make_satellite_scene(tmp_path)
    first = SatelliteTrainer(
        satellite_config(
            scene,
            wrapping=True,
            result_dir=str(tmp_path / "first"),
        )
    )
    payload = first.train()
    count = payload["splats"]["means"].shape[0]
    seeded = dict(payload)
    seeded["splats"] = {
        name: torch.cat((value, value[:2].clone()))
        for name, value in payload["splats"].items()
    }
    seeded["splats"]["means"][count:] += 1.0
    seeded["held"] = torch.cat(
        (torch.ones(count, dtype=torch.bool), torch.zeros(2, dtype=torch.bool))
    )
    seed_path = tmp_path / "seed.pt"
    torch.save(seeded, seed_path)

    resumed = SatelliteTrainer(
        satellite_config(
            scene,
            wrapping=True,
            steps=3,
            resume=str(seed_path),
            render_scale=2,
            las_anchor_m=1.0,
            result_dir=str(tmp_path / "resumed"),
        )
    )
    height, width = first.parser.images[0].shape[:2]
    assert resumed.parser.images[0].shape[:2] == (2 * height, 2 * width)
    assert resumed.parser.rays[0].shape[:2] == (2 * height, 2 * width)
    assert resumed.las_anchor.shape[0] == count
    start = resumed.splats["means"].detach().clone()
    resumed.train()
    after = resumed.splats["means"].detach()
    assert after.shape[0] == count + 2
    torch.testing.assert_close(after[:count], start[:count])
    assert not torch.equal(after[count:], start[count:])
    with pytest.raises(ValueError, match="--resume replaces the seeds"):
        SatelliteTrainer(
            satellite_config(scene, resume=str(seed_path), init_dsm="ground.tif")
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA rasterization")
def test_report_psnr_writes_psnr_json_only_when_asked(
    make_satellite_scene, satellite_config, tmp_path
):
    scene = make_satellite_scene(tmp_path)
    trainer = SatelliteTrainer(
        satellite_config(
            scene,
            wrapping=True,
            report_psnr=True,
            result_dir=str(tmp_path / "psnr"),
        )
    )
    trainer.train()
    written = json.loads((tmp_path / "psnr" / "psnr.json").read_text())
    assert set(written["per_view_psnr_db"]) == {"view_a.ppm", "view_b.ppm"}
    assert set(written["per_view_scene_psnr_db"]) == {"view_a.ppm", "view_b.ppm"}
    assert written["train_psnr_db"] == pytest.approx(
        sum(written["per_view_psnr_db"].values()) / 2
    )
    scene_values = list(written["per_view_scene_psnr_db"].values())
    if all(math.isfinite(value) for value in scene_values):
        assert written["scene_psnr_db"] == pytest.approx(sum(scene_values) / 2)
    else:
        assert math.isnan(written["scene_psnr_db"])


def _write_scene_raster(path: Path) -> None:
    import rasterio
    from rasterio.transform import from_origin

    values = np.full((61, 61), 100.0, dtype=np.float32)
    values[0, 0] = -9999.0
    transform = from_origin(10.0 - 0.000305, 20.0 + 0.000305, 0.00001, 0.00001)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=61,
        width=61,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(values, 1)


def test_random_background_shows_through_uncovered_pixels() -> None:
    from satellite_trainer import composite_random_background

    image = torch.zeros(2, 2, 3)
    alpha = torch.tensor([[0.0, 1.0], [0.5, 0.25]])
    background = torch.tensor([0.2, 0.4, 0.6])
    painted = composite_random_background(image, alpha, background)
    torch.testing.assert_close(painted[0, 0], background)
    torch.testing.assert_close(painted[0, 1], torch.zeros(3))
    torch.testing.assert_close(painted[1, 0], background * 0.5)
    torch.testing.assert_close(painted[1, 1], background * 0.75)


def _crop_ground_half_extents(
    rpcs: list[RPCModel],
    sizes: list[tuple[int, int]],
    origin: torch.Tensor,
    height_range: tuple[float, float],
) -> tuple[float, float]:
    """Largest east and north, in metres, of the ground under the crops.

    Each crop is a 9 by 9 grid localized at both ends of ``height_range``.
    ``sizes`` are ``(width, height)`` in the same pixel frame as ``rpcs``,
    which for a loaded parser is the training crop.
    """

    low, high = float(height_range[0]), float(height_range[1])
    east_max = 0.0
    north_max = 0.0
    origin = origin.detach().double().cpu()
    for rpc, (width, height) in zip(rpcs, sizes):
        columns = torch.linspace(0, max(width - 1, 0), 9)
        rows = torch.linspace(0, max(height - 1, 0), 9)
        column, row = torch.meshgrid(columns, rows, indexing="xy")
        pixels = torch.stack((column.reshape(-1), row.reshape(-1)), dim=-1)
        for level in (low, high):
            enu = geodetic_to_enu(rpc_localize(rpc, pixels, level), origin)
            east_max = max(east_max, float(enu[:, 0].abs().max()))
            north_max = max(north_max, float(enu[:, 1].abs().max()))
    return east_max, north_max


def test_crop_lidar_covers_the_scene_box_and_the_ply_keeps_that_box(
    make_rpc,
) -> None:
    rpc = make_rpc(0.0)
    origin = torch.tensor([10.0, 20.0, 100.0])
    east_m, north_m = 16.0, 16.0
    bank = (80.0, 120.0)
    window = square_midbank_windows(
        [rpc], [(4096, 4096)], origin, east_m, north_m, bank, 0
    )[0]
    x0, y0, x1, y1 = window
    shifted = rpc_with_pixel_offset(rpc, -x0, -y0)
    crop_east, crop_north = _crop_ground_half_extents(
        [shifted], [(x1 - x0, y1 - y0)], origin, bank
    )
    box_east, box_north = margin_ground_half_extents(
        [shifted], origin, east_m, north_m, bank, 0
    )
    centred = make_rpc(0.0, samp_off=200.0, line_off=200.0)
    rim_east, rim_north = margin_ground_half_extents(
        [centred], origin, east_m, north_m, bank, 24
    )
    wide = square_midbank_windows(
        [centred], [(4096, 4096)], origin, east_m, north_m, bank, 24
    )[0]
    wx0, wy0, wx1, wy1 = wide
    wide_rpc = rpc_with_pixel_offset(centred, -wx0, -wy0)
    wide_east, wide_north = _crop_ground_half_extents(
        [wide_rpc], [(wx1 - wx0, wy1 - wy0)], origin, bank
    )
    assert box_east == pytest.approx(east_m, abs=0.05)
    assert box_north == pytest.approx(north_m, abs=0.05)
    assert rim_east > east_m
    assert rim_north > north_m
    assert rim_east < wide_east
    assert rim_north < wide_north
    assert crop_east >= east_m
    assert crop_north >= north_m
    assert las_crop_count(east_m, north_m, rim_east, rim_north, 0) == 0
    assert las_crop_count(320.0, 320.0, 640.0, 640.0, 250_000) == 1_000_000
    means = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [320.0, 0.0, 1.0],
            [320.1, 0.0, 1.0],
            [0.0, -320.0, 2.0],
            [10.0, 321.0, 2.0],
        ]
    )
    assert scene_box_mask(means, 320.0, 320.0).tolist() == [
        True,
        True,
        False,
        True,
        False,
    ]


def test_las_anchor_is_a_dead_zone_and_needs_lidar() -> None:
    anchor = torch.zeros(1, 3)
    inside = torch.tensor([[0.4, 0.0, 0.0]])
    outside = torch.tensor([[1.5, 0.0, 0.0]])
    assert float(las_anchor_penalty(inside, anchor, 1.0)) == 0.0
    assert float(las_anchor_penalty(outside, anchor, 1.0)) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="--las-anchor-m needs --init-las"):
        SatelliteTrainer(
            Config(
                data_dir=".",
                origin_lon=0.0,
                origin_lat=0.0,
                origin_alt=0.0,
                east_m=1.0,
                north_m=1.0,
                las_anchor_m=1.0,
            )
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA training")
def test_height_loss_needs_a_raster_and_pulls_the_means(
    make_satellite_scene, satellite_config, tmp_path: Path
) -> None:
    scene = make_satellite_scene(tmp_path)
    with pytest.raises(ValueError, match="height-loss"):
        SatelliteTrainer(satellite_config(scene, height_loss=0.05))
    with pytest.raises(ValueError, match="height-loss"):
        SatelliteTrainer(satellite_config(scene, height_loss=-0.1))

    raster = tmp_path / "lidar.tif"
    _write_scene_raster(raster)
    trainer = SatelliteTrainer(
        satellite_config(
            scene,
            wrapping=False,
            height_loss=0.05,
            height_raster=str(raster),
            result_dir=str(tmp_path / "height"),
        )
    )
    trainer.splats["means"].data.zero_()
    trainer.splats["means"].data[:, 2] = 30.0
    trainer.splats["means"].grad = None
    loss = trainer._height_loss()
    assert torch.isfinite(loss)
    assert float(loss.detach()) > 0.0
    loss.backward()
    gradient = trainer.splats["means"].grad
    assert gradient is not None
    assert float(gradient.abs().sum()) > 0.0

    scene_path = tmp_path / "height" / "scene.json"
    scene_path.parent.mkdir(parents=True, exist_ok=True)
    trainer._write_scene(scene_path)
    recorded = json.loads(scene_path.read_text())
    assert recorded["height_loss"] == 0.05
    assert recorded["height_raster"] == str(raster)

    idle = SatelliteTrainer(
        satellite_config(
            scene,
            wrapping=False,
            height_loss=0.0,
            height_raster=str(raster),
        )
    )
    assert idle.height_grid is None

    seeded = SatelliteTrainer(
        satellite_config(
            scene,
            wrapping=False,
            height_loss=0.05,
            init_dsm=str(raster),
            result_dir=str(tmp_path / "from-init"),
        )
    )
    assert seeded.height_grid is not None
    assert seeded.height_raster_path == str(raster)


def test_viewer_frames_only_a_cloud_past_the_default_far_plane():
    small = torch.tensor(
        [[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, -10.0, 0.0]]
    )
    assert frame_for_means(small) is None
    large = small * 200
    center, eye, near, far = frame_for_means(large)
    torch.testing.assert_close(
        torch.from_numpy(center), torch.zeros(3), atol=1e-5, rtol=0
    )
    assert eye[1] < center[1]
    assert eye[2] > center[2]
    assert near < 100.0
    assert far > 100.0


# Parser integration


def test_trainer_passes_explicit_band_order_to_injected_parser(
    make_source_scene, satellite_config, tmp_path
):
    make_source_scene(tmp_path)
    (tmp_path / "views.txt").write_text("view.npy\n")
    cfg = satellite_config(
        tmp_path, band_order="bgr", no_bundle_adjust=True, crop_mode="overlap"
    )
    seen = []

    def factory(*args, **kwargs):
        seen.append(kwargs["band_order"])
        return SatelliteParser(*args, **kwargs)

    parser = scene_parser(cfg, None, torch.device("cpu"), parser_factory=factory)
    assert parser.band_order == "bgr"
    assert seen == ["bgr"]


# CLI contracts


def test_satellite_and_score_help_explain_each_flag() -> None:
    import tyro

    import satellite_trainer
    from score_satellite_dsm import build_parser

    trainer = tyro.extras.get_parser(satellite_trainer.Config)
    for flag in (
        "--data-dir",
        "--origin-lon",
        "--origin-lat",
        "--resume",
        "--band-order",
        "--pan-mix",
    ):
        assert flag in trainer.format_help()
    score = build_parser()
    figure = next(action for action in score._actions if action.dest == "save_figure")
    assert figure.default in (False, None)
    text = score.format_help()
    for flag in (
        "--ckpt",
        "--scene",
        "--lidar",
        "--output-dir",
        "--surfaces",
        "--save-figure",
        "--threshold",
    ):
        assert flag in text


def test_dsm_init_flags_are_exclusive() -> None:
    from satellite_trainer import Config, SatelliteTrainer

    cfg = Config(
        data_dir="missing",
        origin_lon=0.0,
        origin_lat=0.0,
        origin_alt=0.0,
        east_m=10.0,
        north_m=10.0,
        height_min=-5.0,
        height_max=20.0,
        init_dsm="heights.tif",
        init_cop30=True,
    )
    with pytest.raises(ValueError, match="cannot be combined"):
        SatelliteTrainer(cfg)
    cfg.init_cop30 = False
    cfg.init_dsm = None
    cfg.init_dsm_all = True
    with pytest.raises(ValueError, match="init-dsm-all"):
        SatelliteTrainer(cfg)


# Expected-depth training integration


def _flat_batch(size=8):
    row, col = torch.meshgrid(
        torch.arange(size, dtype=torch.float32),
        torch.arange(size, dtype=torch.float32),
        indexing="ij",
    )
    origins = torch.stack((col, -row, torch.full_like(col, 20.0)), dim=-1)
    directions = torch.tensor([0.0, 0.0, -1.0]).expand(size, size, 3)
    rays = torch.cat((origins, directions), dim=-1)
    return {"image": torch.zeros(1, size, size, 3), "rays": rays[None]}


def _fake_trainer(**flags):
    cfg = SimpleNamespace(
        wrapping=True,
        rpc_expected_depth=False,
        strict_normal_stencil_alpha=False,
    )
    for key, value in flags.items():
        setattr(cfg, key, value)
    return SimpleNamespace(
        cfg=cfg,
        device=torch.device("cpu"),
        las_anchor=None,
        schedule={"distortion": 1e-4, "normal_start": 0, "normal": 0.05},
    )


@pytest.mark.parametrize("strict", [False, True])
def test_normal_losses_receive_the_stencil_mask(monkeypatch, strict):
    size = 16
    batch = _flat_batch(size)
    alpha = torch.ones(size, size)
    alpha[4, 2] = 0.3
    alpha[2, 5] = 0.49
    render_colors = torch.zeros(1, size, size, 3)
    info = {
        "depth": torch.full((1, size, size, 1), 20.0),
        "depth_variance": torch.zeros(1, size, size, 1),
        "normal": torch.tensor([0.0, 0.0, 1.0]).expand(1, size, size, 3),
        "axis_normal": torch.tensor([0.0, 0.0, 1.0]).expand(1, size, size, 3),
    }
    seen = {}

    def record(name, original):
        def wrapper(normals, target, pixel_alpha, *args, **kwargs):
            seen[name] = (pixel_alpha >= 0.5) & (target.norm(dim=-1) > 0)
            return original(normals, target, pixel_alpha, *args, **kwargs)

        return wrapper

    for name in ("oriented_normal_loss", "shortest_axis_normal_loss"):
        monkeypatch.setattr(
            satellite_trainer, name, record(name, getattr(satellite_trainer, name))
        )
    trainer = _fake_trainer(strict_normal_stencil_alpha=strict)
    loss = SatelliteTrainer._losses(
        trainer, render_colors, alpha[None, ..., None], info, batch, step=1
    )
    assert torch.isfinite(loss)
    interior = torch.zeros(size, size, dtype=torch.bool)
    interior[1:-1, 1:-1] = True
    if strict:
        expected = normal_stencil_alpha_mask(alpha)
        assert not bool(expected[4, 3]) and not bool(expected[3, 2])
    else:
        expected = interior & (alpha >= 0.5)
        assert bool(expected[4, 3])
    assert torch.equal(seen["oriented_normal_loss"], expected[None])
    assert torch.equal(seen["shortest_axis_normal_loss"], expected[None])
    assert info["pixel_error"].shape == (1, size, size, 1)


@pytest.mark.parametrize("expected_depth", [False, True])
def test_render_routes_rpc_views_by_flag(monkeypatch, expected_depth):
    calls = []
    for name in ("wrapping_rasterization", "rpc_expected_depth_rasterization"):
        monkeypatch.setattr(
            satellite_trainer,
            name,
            lambda *args, _name=name, **kwargs: calls.append((_name, kwargs))
            or (torch.zeros(1, 4, 4, 3), torch.zeros(1, 4, 4, 1), {}),
        )
    count = 4
    trainer = _fake_trainer(rpc_expected_depth=expected_depth)
    trainer.splats = {
        "means": torch.zeros(count, 3),
        "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(count, 4),
        "scales": torch.zeros(count, 3),
        "opacities": torch.zeros(count),
        "normal_direction": torch.zeros(count, 3),
        "normal_sign": torch.zeros(count),
    }
    trainer.parser = SimpleNamespace(
        origin=ORIGIN, height_range=(80.0, 120.0), bank_culling=True
    )
    rpc_batch = {**_flat_batch(4), "rpc": object()}
    rgb, alpha, _ = SatelliteTrainer._render(trainer, rpc_batch, torch.zeros(count, 3))
    assert rgb.shape == (1, 4, 4, 3)
    assert alpha.shape == (1, 4, 4, 1)
    assert rpc_batch["rays"].shape == (1, 4, 4, 6)
    sun_batch = {
        "image": torch.zeros(1, 4, 4, 3),
        "rays": None,
        "rpc": None,
        "viewmat": torch.eye(4),
        "K": torch.eye(3),
    }
    SatelliteTrainer._render(trainer, sun_batch, torch.zeros(count, 3))
    expected = (
        "rpc_expected_depth_rasterization"
        if expected_depth
        else "wrapping_rasterization"
    )
    assert [name for name, _ in calls] == [expected, "wrapping_rasterization"]
    rpc_kwargs = calls[0][1]
    assert rpc_kwargs["rpc"] is rpc_batch["rpc"]
    assert rpc_kwargs["height_range"] == (80.0, 120.0)
    assert "normal_direction" in rpc_kwargs and "normal_sign" in rpc_kwargs
    assert calls[1][1]["camera_model"] == "pinhole"


def test_expected_depth_flags_have_valid_defaults_and_require_rpc_wrapping(
    satellite_config, tmp_path
):
    assert Config.__dataclass_fields__["rpc_expected_depth"].default is False
    assert Config.__dataclass_fields__["strict_normal_stencil_alpha"].default is True
    with pytest.raises(ValueError, match="needs --wrapping"):
        SatelliteTrainer(
            satellite_config(tmp_path, wrapping=False, rpc_expected_depth=True)
        )
    with pytest.raises(ValueError, match="--no-rpc"):
        SatelliteTrainer(
            satellite_config(
                tmp_path, wrapping=True, no_rpc=True, rpc_expected_depth=True
            )
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA training")
@pytest.mark.parametrize(
    "opacity,grow",
    [pytest.param(0.1, False, id="masked"), pytest.param(0.9, True, id="flip-growth")],
)
def test_expected_depth_training_with_the_strict_stencil(
    make_satellite_scene, satellite_config, tmp_path, opacity, grow, monkeypatch
):
    # Keep the hit-distance channel last while using a channel count compiled
    # by pytest.ini. The production renderer defaults to 16 channels.
    monkeypatch.setattr("gsplat.satellite_rendering._FEATURE_CHANNELS", 21)
    monkeypatch.setattr("gsplat.satellite_rendering._HIT_CHANNEL", 20)
    trainer = SatelliteTrainer(
        satellite_config(
            make_satellite_scene(tmp_path),
            steps=5000,
            opacity=opacity,
            wrapping=True,
            rpc_expected_depth=True,
            mcmc=False,
            strict_normal_stencil_alpha=True,
            result_dir=str(tmp_path / "run"),
        )
    )
    schedule = trainer.schedule
    interval = int(schedule["densify_interval"])
    step = (int(schedule["normal_start"]) // interval + 1) * interval
    assert int(schedule["densify_start"]) < step < int(schedule["densify_end"])
    batch = trainer._batch(0)
    colors = trainer._colors(batch["index"], batch["camtoworld"], step)
    render_colors, render_alphas, info = trainer._render(batch, colors)
    assert torch.isfinite(info["depth"]).all()
    info["means2d"].retain_grad()
    loss = trainer._losses(render_colors, render_alphas, info, batch, step)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(trainer.splats["means"].grad).all()
    assert "conics" not in info
    if not grow:
        assert torch.isnan(info["pixel_error"]).all()
        return
    assert torch.isfinite(info["pixel_error"]).any()

    trainer._rpcgs_grow(info, batch, step - 1)
    covered = trainer.flip_wsum > 1e-6
    assert covered.any()
    assert torch.isfinite(trainer.flip_err).all()
    assert torch.isfinite(trainer.flip_wsum).all()
    before = trainer.splats["means"].shape[0]
    # Isolate flip cloning from viewport cloning and pruning for this step.
    schedule["gradient_threshold"] = float("inf")
    schedule["prune_opacity"] = 0.0
    trainer.extent = 1e6
    trainer._rpcgs_grow(info, batch, step)
    assert trainer.splats["means"].shape[0] > before
    assert torch.count_nonzero(trainer.flip_wsum) == 0
    assert torch.count_nonzero(trainer.flip_err) == 0


# Training image layout


def test_loss_cache_preserves_interleaved_images():
    images = [torch.rand(5, 7, 3), torch.rand(6, 8, 3)]
    pointers = [image.data_ptr() for image in images]
    targets = prepare_fused_targets(images, torch.device("cpu"))
    for image, pointer, target in zip(images, pointers, targets):
        assert image.data_ptr() == pointer
        assert image.is_contiguous()
        assert target.is_contiguous()
        assert target.shape == (1, 3, *image.shape[:2])
        torch.testing.assert_close(target, image[None].permute(0, 3, 1, 2))


@pytest.mark.parametrize("masked", [False, True])
def test_photometric_nhwc_batch_matches_individual_views(masked):
    pred = torch.rand(2, 12, 14, 3, requires_grad=True)
    target = torch.rand_like(pred)
    mask = torch.zeros(2, 12, 14, 1, dtype=torch.bool)
    mask[:, 2:9, 3:11] = True
    loss = photometric_loss(pred, target, mask=mask if masked else None)
    expected = torch.stack(
        [
            photometric_loss(
                pred[b : b + 1],
                target[b : b + 1],
                mask=mask[b : b + 1] if masked else None,
            )
            for b in range(2)
        ]
    ).mean()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, pred, retain_graph=True)[0],
        torch.autograd.grad(expected, pred)[0],
    )


@pytest.mark.parametrize("rpc", [False, True])
def test_shadows_keep_nhwc_and_adapt_grid_sample(rpc):
    height, width = 5, 7
    rows, cols = torch.meshgrid(
        torch.arange(height), torch.arange(width), indexing="ij"
    )
    rays = torch.stack(
        (cols, rows, cols * 0, cols * 0, cols * 0, cols * 0 + 1), -1
    ).float()[None]
    rgb = torch.full((1, height, width, 3), 0.4, requires_grad=True)
    info = {"depth": torch.ones(1, height, width, 1, requires_grad=True)}
    batch = {
        "rays": rays if rpc else None,
        "sun_direction": torch.tensor([0.0, 0.0, 1.0]),
        "camtoworld": torch.eye(4),
        "K": torch.eye(3),
        "index": 0,
    }
    trainer = SimpleNamespace(
        device=torch.device("cpu"),
        in_shadow=torch.tensor([[0.5, 0.6, 0.7]]),
        cfg=SimpleNamespace(shadow_falloff=0.4),
        schedule={"shadow_start": 0},
        splats={"means": torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])},
        _render=lambda *args: (torch.ones_like(rgb) * 2, None, {}),
    )
    shaded = SatelliteTrainer._shade(trainer, rgb, batch, info, 0)
    assert shaded.shape == rgb.shape
    shaded.sum().backward()
    assert torch.isfinite(rgb.grad).all()
    assert torch.isfinite(info["depth"].grad).all()
