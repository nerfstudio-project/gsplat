# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider-independent imagery, bundle adjustment, initialization, and LAS inputs."""

import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest
import torch

from gsplat.init_utils import plane_sweep_seeds, seed_gaussian_attributes
from gsplat.las_points import las_seed_points
from gsplat.rpc import geodetic_to_enu, load_rpc, rpc_project


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from datasets.bundle_adjust import (
    bundle_adjust_rgb_luminance,
    height_bank_from_ground,
    solve_tie_points,
)
from datasets.satellite import (
    SatelliteParser,
    mix_pan_bands,
    rec709_luminance,
    scale_rgb_views,
    scale_satellite_training_crop,
    square_midbank_windows,
    stretch_percentiles,
    stretch_rpcgs_rgb,
    to_rgb,
)

WGS84 = (
    'GEOGCS["WGS 84",'
    'DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
    'PRIMEM["Greenwich",0],'
    'UNIT["degree",0.0174532925199433],'
    'AXIS["Lon",EAST],AXIS["Lat",NORTH]]'
)

GEOID18 = (
    'COMPD_CS["sample + NAVD88 height - Geoid18 (Meters)",'
    + WGS84
    + ","
    + 'VERT_CS["NAVD88 height - Geoid18 (Meters)",'
    'VERT_DATUM["North American Vertical Datum 1988",2005],'
    'UNIT["metre",1],AXIS["Up",UP]]]'
)


# Loading, initialization, and bundle adjustment


def test_pan_mix_and_stretch():
    image = torch.tensor([[[2.0, 0.0], [4.0, 6.0]]]).numpy()
    mixed = mix_pan_bands(image, (0.72, 0.28))
    assert mixed[0, 0] == pytest.approx(2.0)
    assert mixed[0, 1] == pytest.approx(0.72 * 4.0 + 0.28 * 6.0)
    stretched = stretch_percentiles(
        torch.linspace(0, 100, 50).numpy(), (2, 98), (0.15, 0.85)
    )
    assert stretched.min() >= 0.0 and stretched.max() <= 1.0


def test_training_crop_scale_reorders_bgr_and_preserves_highlights():
    base = np.concatenate(([-100.0], np.arange(99.0), [1e30])).astype(np.float32)
    stored_bgr = np.stack((base, np.roll(base, 13), base[::-1]), axis=-1)[None, ...]
    scaled = scale_satellite_training_crop(stored_bgr, band_order="bgr")

    for output_channel, source_channel in enumerate((2, 1, 0)):
        band = stored_bgr[0, :, source_channel]
        p2, p98 = np.percentile(band, (2.0, 98.0))
        t = (band - p2) / (p98 - p2)
        expected = np.where(
            t <= 1.0,
            0.15 + 0.57 * t,
            0.72 + 0.26 * np.arcsinh(t - 1.0) / (np.arcsinh(t - 1.0) + 1.0),
        )
        expected = np.maximum(expected, 0.0)
        np.testing.assert_allclose(scaled[0, :, output_channel], expected, rtol=1e-6)
        assert scaled[0, np.where(band == p2)[0][0], output_channel] == pytest.approx(
            0.15
        )
        assert scaled[0, np.where(band == p98)[0][0], output_channel] == pytest.approx(
            0.72
        )
        assert scaled[0, np.argmin(band), output_channel] == 0.0
        bright = scaled[0, np.argmax(band), output_channel]
        assert 0.975 < bright < 0.98


def test_percentile_rgb_stretch_ignores_zeros_and_clips():
    red = np.concatenate((np.zeros(1), np.full(40, 10.0), np.array([1000.0]))).astype(
        np.float32
    )
    green = red + 5.0
    green[:1] = 0.0
    blue = red + 15.0
    blue[:1] = 0.0
    stored = np.stack((blue, green, red), axis=-1)[None, ...]
    named = to_rgb(stored, ["blue", "green", "red"])
    np.testing.assert_allclose(named[0, :, 0], red)
    rgb = to_rgb(stored)
    scaled = stretch_rpcgs_rgb(rgb)
    for channel in range(3):
        band = rgb[0, :, channel]
        sample = band[band > 0]
        low, high = np.percentile(sample, (2.0, 98.0))
        expected = np.clip(0.15 + 0.7 * (band - low) / (high - low), 0.0, 1.0)
        np.testing.assert_allclose(scaled[0, :, channel], expected, rtol=1e-5)
        assert float(scaled[0, :, channel].min()) >= 0.0
        assert float(scaled[0, :, channel].max()) <= 1.0
    assert float(scaled[0, int(np.argmax(rgb[0, :, 0])), 0]) == pytest.approx(1.0)
    luma = rec709_luminance(
        np.array(
            [[[10.0, 0.0, 30.0], [10.0, 20.0, 0.0], [10.0, 20.0, 30.0]]],
            dtype=np.float64,
        )
    )
    assert float(luma[0, 0]) == 0.0
    assert float(luma[0, 1]) == 0.0
    assert float(luma[0, 2]) == pytest.approx(0.299 * 10 + 0.587 * 20 + 0.114 * 30)
    with pytest.raises(ValueError):
        bundle_adjust_rgb_luminance(
            [np.zeros((2, 2), dtype=np.float32)],
            [],
            torch.zeros(3),
            1.0,
            1.0,
        )


def test_color_scales_share_reflectance_floors_and_ranges():
    first = np.stack(
        (
            np.linspace(0.0, 0.2, 101),
            np.linspace(0.1, 0.2, 101),
            np.linspace(0.1, 0.15, 101),
        ),
        axis=-1,
    )[None].astype(np.float32)
    second = (first * 2.0).astype(np.float32)
    views = [first, second]
    floor = []
    top = []
    for channel in range(3):
        pooled = np.concatenate(
            [view[..., channel][view[..., channel] > 0] for view in views]
        )
        floor.append(np.percentile(pooled, 1.0))
        top.append(np.percentile(pooled, 99.0))
    floor, window = np.asarray(floor), np.asarray(top) - np.asarray(floor)

    band = scale_rgb_views(views, "band-window")
    shared = scale_rgb_views(views, "shared-range")
    for scaled, divisor in ((band, window), (shared, np.full(3, window.max()))):
        for view, out in zip(views, scaled):
            expected = np.clip((view - floor) / divisor, 0.0, 1.0)
            np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)
    assert float(band[1][..., 2].max()) == pytest.approx(1.0)
    assert float(shared[1][..., 2].max()) < 1.0
    np.testing.assert_allclose(scale_rgb_views(views, "toar")[1], np.clip(second, 0, 1))
    np.testing.assert_array_equal(scale_rgb_views(views, "none")[0], first)
    np.testing.assert_array_equal(
        scale_rgb_views(views, "percentile")[0], stretch_rpcgs_rgb(first)
    )
    with pytest.raises(ValueError, match="color_scale"):
        scale_rgb_views(views, "asinh")


def test_square_crop_size_comes_from_the_box_and_margin(
    make_rpc,
):
    origin = torch.tensor([10.0, 20.0, 100.0])
    rpc = make_rpc()
    narrow = square_midbank_windows(
        [rpc], [(256, 256)], origin, 4.0, 4.0, (90.0, 110.0), 2
    )
    wide = square_midbank_windows(
        [rpc], [(256, 256)], origin, 4.0, 4.0, (90.0, 110.0), 8
    )
    wider_box = square_midbank_windows(
        [rpc], [(256, 256)], origin, 12.0, 12.0, (90.0, 110.0), 2
    )
    for window in (narrow[0], wide[0], wider_box[0]):
        width = window[2] - window[0]
        assert width == window[3] - window[1]
        assert width % 2 == 0
    assert wide[0][2] - wide[0][0] == (narrow[0][2] - narrow[0][0]) + 12
    assert wider_box[0][2] - wider_box[0][0] > narrow[0][2] - narrow[0][0]
    centre = rpc_project(rpc, torch.tensor([[10.0, 20.0, 100.0]], dtype=torch.float64))[
        0
    ]
    column = (narrow[0][0] + narrow[0][2] - 1) / 2.0
    row = (narrow[0][1] + narrow[0][3] - 1) / 2.0
    assert column == pytest.approx(float(centre[0]), abs=1.0)
    assert row == pytest.approx(float(centre[1]), abs=1.0)


def test_parser_defaults_keep_the_asinh_overlap_path():
    import inspect

    signature = inspect.signature(SatelliteParser.__init__)
    assert signature.parameters["color_mode"].default == "asinh"
    assert signature.parameters["crop_mode"].default == "overlap"
    assert signature.parameters["match_luminance"].default is False
    assert signature.parameters["crop_margin_px"].default is None


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_dataset_trains_every_listed_image_and_rpc_is_the_default(
    make_satellite_scene, tmp_path, device
):
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("No CUDA device")
    scene = make_satellite_scene(tmp_path)
    parser = SatelliteParser(
        scene,
        (10.0, 20.0, 100.0),
        16.0,
        16.0,
        80.0,
        120.0,
        image_names=["view_a.ppm", "view_b.ppm"],
        ray_device=device,
    )
    assert parser.names == ["view_a.ppm", "view_b.ppm"]
    assert all(view["rays"] is not None and view["rpc"] is not None for view in parser)
    assert all(view["rays"].device == device for view in parser)
    comparison = SatelliteParser(
        scene,
        (10.0, 20.0, 100.0),
        16.0,
        16.0,
        80.0,
        120.0,
        image_names=["view_a.ppm", "view_b.ppm"],
        use_rpc=False,
    )
    assert all(view["rays"] is None and view["rpc"] is None for view in comparison)
    assert torch.isfinite(comparison[0]["K"]).all()
    assert torch.isfinite(comparison[0]["camtoworld"]).all()


def test_plane_sweep_is_deterministic_and_finds_the_surface(
    make_rpc,
    satellite_pattern,
):
    origin = torch.tensor([10.0, 20.0, 100.0])
    rpcs = [make_rpc(0.0), make_rpc(1.0)]
    images = [satellite_pattern(rpc) for rpc in rpcs]
    kwargs = dict(
        count=16,
        resolution_m=8.0,
        height_step_m=20.0,
        window=3,
        min_score=0.2,
        smooth_cells=1,
        vertical_jitter_m=0.0,
        seed=42,
    )
    first = plane_sweep_seeds(images, rpcs, origin, 16.0, 16.0, (80.0, 120.0), **kwargs)
    second = plane_sweep_seeds(
        images, rpcs, origin, 16.0, 16.0, (80.0, 120.0), **kwargs
    )
    torch.testing.assert_close(first, second)
    numpy_seeds = plane_sweep_seeds(
        images,
        rpcs,
        origin,
        16.0,
        16.0,
        (80.0, 120.0),
        frame="flat",
        sampler="numpy",
        **kwargs,
    )
    numpy_again = plane_sweep_seeds(
        images,
        rpcs,
        origin,
        16.0,
        16.0,
        (80.0, 120.0),
        frame="flat",
        sampler="numpy",
        **kwargs,
    )
    torch.testing.assert_close(numpy_seeds, numpy_again)
    assert numpy_seeds.shape[1] == 3
    assert first.shape[0] >= 4
    assert first[:, 2].abs().mean().item() < 5.0
    scales, quats, opacities = seed_gaussian_attributes(first, opacity=0.1)
    assert torch.allclose(quats[:, 0], torch.ones(first.shape[0]))
    assert torch.allclose(opacities, torch.full((first.shape[0],), 0.1))
    assert scales.shape == (first.shape[0], 3)


def test_omitted_height_bank_uses_the_tie_median(make_satellite_scene, tmp_path):
    scene = make_satellite_scene(tmp_path)
    derived = SatelliteParser(
        scene,
        (10.0, 20.0, 100.0),
        16.0,
        16.0,
        None,
        None,
        image_names=["view_a.ppm", "view_b.ppm"],
    )
    assert derived.height_bank_source == "ties"
    assert derived.height_range == pytest.approx(height_bank_from_ground(100.0))
    explicit = SatelliteParser(
        scene,
        (10.0, 20.0, 100.0),
        16.0,
        16.0,
        80.0,
        120.0,
        image_names=["view_a.ppm", "view_b.ppm"],
    )
    assert explicit.height_bank_source == "cli"
    assert explicit.height_range == (80.0, 120.0)
    with pytest.raises(ValueError, match="both"):
        SatelliteParser(
            scene,
            (10.0, 20.0, 100.0),
            16.0,
            16.0,
            80.0,
            None,
            image_names=["view_a.ppm", "view_b.ppm"],
        )


def test_rpc_dir_and_external_ties_keep_another_methods_adjustment(
    make_rpc, make_satellite_scene, write_rpc, tmp_path
):
    scene = tmp_path / "images"
    scene.mkdir()
    make_satellite_scene(scene)
    rpc_dir = tmp_path / "rpcs"
    rpc_dir.mkdir()
    adjusted = make_rpc(0.0)
    other = make_rpc(1.0)
    write_rpc(rpc_dir / "view_a.rpc_adj", adjusted)
    write_rpc(rpc_dir / "view_b.rpc", other)
    marked = json.loads((rpc_dir / "view_a.rpc_adj").read_text())
    marked["lineScale"] = 321.0
    (rpc_dir / "view_a.rpc_adj").write_text(json.dumps(marked))
    (scene / "ties.json").unlink()
    ties = tmp_path / "external_ties.json"
    payload = []
    location = torch.tensor([[10.0, 20.0, 100.0]], dtype=torch.float64)
    for view, rpc in enumerate((adjusted, other)):
        pixel = rpc_project(rpc, location)[0]
        payload.append(
            {
                "view": view,
                "lon": 10.0,
                "lat": 20.0,
                "alt": 100.0,
                "column": float(pixel[0]),
                "row": float(pixel[1]),
            }
        )
    ties.write_text(json.dumps(payload))
    parser = SatelliteParser(
        scene,
        (10.0, 20.0, 100.0),
        16.0,
        16.0,
        None,
        None,
        image_names=["view_a.ppm", "view_b.ppm"],
        rpc_dir=rpc_dir,
        ties_path=ties,
        bundle_adjust=False,
    )
    stored = load_rpc(rpc_dir / "view_a.rpc_adj")
    column, row, _x1, _y1 = parser.crops[0]
    assert parser.height_bank_source == "ties"
    assert parser.height_range == pytest.approx(height_bank_from_ground(100.0))
    assert float(parser.rpcs[0].line_scale) == pytest.approx(321.0)
    assert float(parser.rpcs[0].samp_off) == pytest.approx(
        float(stored.samp_off) - column
    )
    assert float(parser.rpcs[0].line_off) == pytest.approx(float(stored.line_off) - row)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="view_a"):
        SatelliteParser(
            scene,
            (10.0, 20.0, 100.0),
            16.0,
            16.0,
            80.0,
            120.0,
            image_names=["view_a.ppm", "view_b.ppm"],
            rpc_dir=empty,
            bundle_adjust=False,
        )


def test_tie_solver_keeps_a_measured_point(
    make_rpc,
):
    rpc = make_rpc(0.0)
    other = make_rpc(0.4, samp_off=18.0, line_off=14.0)
    origin = torch.tensor([10.0, 20.0, 100.0], dtype=torch.float64)
    east = torch.tensor([0.0, 3.0], dtype=torch.float64)
    north = torch.tensor([0.0, -2.0], dtype=torch.float64)
    height = torch.tensor([100.0, 110.0], dtype=torch.float64)
    from datasets.bundle_adjust import _project_enh

    observations = []
    views = []
    owners = []
    for index, rpc_model in enumerate((rpc, other)):
        pixels = _project_enh(rpc_model, origin, east, north, height)
        observations.append(pixels)
        views.append(torch.full((2,), index))
        owners.append(torch.arange(2))
    offset, geodetic, error = solve_tie_points(
        [rpc, other],
        origin,
        torch.cat(views).numpy(),
        torch.cat(observations).numpy(),
        torch.cat(owners).numpy(),
        torch.stack((east, north, height), dim=-1).numpy(),
        iterations=8,
    )
    assert np.max(np.abs(offset)) < 1e-3
    assert np.max(error) < 1e-2
    recovered = geodetic_to_enu(torch.tensor(geodetic), origin)
    assert recovered[:, 0].numpy() == pytest.approx(east.numpy(), abs=0.05)
    assert recovered[:, 1].numpy() == pytest.approx(north.numpy(), abs=0.05)


def test_flat_tie_solver_recovers_perturbed_points(
    make_rpc,
):
    from datasets.bundle_adjust import _solve_flat, metres_per_degree

    rpcs = [make_rpc(0.0), make_rpc(0.4, samp_off=18.0, line_off=14.0)]
    origin = torch.tensor([10.0, 20.0, 100.0], dtype=torch.float64)
    east_scale, north_scale = metres_per_degree(float(origin[1]))
    scale = torch.tensor([1 / east_scale, 1 / north_scale, 1.0])
    base = torch.tensor([10.0, 20.0, 0.0])
    truth = torch.tensor(
        [[-3.0, -2.0, 97.0], [4.0, 3.0, 103.0], [1.0, 1.0, 100.0]],
        dtype=torch.float64,
    )
    geodetic = base + truth * scale
    observations = torch.cat([rpc_project(rpc, geodetic) for rpc in rpcs])
    start = truth + torch.tensor([[0.3, -0.2, 2.0], [-0.3, 0.2, -2.0], [0, 0, 0]])
    offsets, recovered, error = _solve_flat(
        rpcs,
        origin,
        np.repeat(np.arange(2), 3),
        observations.numpy(),
        np.tile(np.arange(3), 2),
        start.numpy(),
    )
    assert np.max(error) < 1e-3
    np.testing.assert_allclose(offsets, 0.0, atol=1e-3)
    recovered = (torch.from_numpy(recovered) - base) / scale
    torch.testing.assert_close(recovered, truth, atol=0.01, rtol=1e-5)


# LAS inputs


def _write_las(
    path: Path,
    points: np.ndarray,
    classes: np.ndarray,
    *,
    wkt: str = WGS84,
    withheld: np.ndarray | None = None,
) -> None:
    """LAS 1.4 point format 6. ``points`` are longitude, latitude, height."""

    points = np.asarray(points, dtype=np.float64)
    classes = np.asarray(classes, dtype=np.uint8)
    withheld = (
        np.zeros(len(points), dtype=bool)
        if withheld is None
        else np.asarray(withheld, dtype=bool)
    )
    scale = np.array([1e-7, 1e-7, 0.001])
    stored = np.rint(points / scale).astype("<i4")
    records = np.zeros((len(points), 30), dtype=np.uint8)
    records[:, 0:12] = stored.view(np.uint8).reshape(len(points), 12)
    records[:, 16] = classes
    records[withheld, 15] = 0x04
    wkt_bytes = wkt.encode("ascii") + b"\x00"
    header = bytearray(375)
    header[0:4] = b"LASF"
    header[24] = 1
    header[25] = 4
    struct.pack_into("<H", header, 94, 375)
    point_offset = 375 + 54 + len(wkt_bytes)
    struct.pack_into("<I", header, 96, point_offset)
    struct.pack_into("<I", header, 100, 1)
    header[104] = 6
    struct.pack_into("<H", header, 105, 30)
    struct.pack_into("<Q", header, 247, len(points))
    struct.pack_into("<3d", header, 131, *scale.tolist())
    maximum = points.max(axis=0)
    minimum = points.min(axis=0)
    struct.pack_into(
        "<6d",
        header,
        179,
        maximum[0],
        minimum[0],
        maximum[1],
        minimum[1],
        maximum[2],
        minimum[2],
    )
    vlr = struct.pack("<H16sHH32s", 0, b"LASF_Projection", 2112, len(wkt_bytes), b"")
    path.write_bytes(bytes(header) + vlr + wkt_bytes + records.tobytes())


def test_box_keeps_real_returns_and_drops_noise_and_withheld(tmp_path: Path):
    _write_las(
        tmp_path / "tile.las",
        np.array(
            [
                [0.0, 0.0, 10.0],
                [1.0, 0.0, 10.0],
                [0.0, 0.0, 4.0],
                [0.001, 0.0, 12.0],
            ]
        ),
        np.array([2, 2, 7, 2], dtype=np.uint8),
        withheld=np.array([False, False, False, False]),
    )
    _write_las(
        tmp_path / "held.las",
        np.array([[0.0, 0.0, 3.0]]),
        np.array([2], dtype=np.uint8),
        withheld=np.array([True]),
    )
    points = las_seed_points(tmp_path, torch.tensor([0.0, 0.0, 0.0]), 20_000, 20_000)
    assert points.shape == (2, 3)
    height = points[:, 2]
    assert torch.any(torch.isclose(height, torch.tensor(10.0), atol=0.01))
    assert torch.any(torch.isclose(height, torch.tensor(12.0), atol=0.01))


def test_uniform_subset_repeats_for_the_same_seed(tmp_path: Path):
    longitude = np.linspace(-0.01, 0.01, 20)
    points = np.stack((longitude, np.zeros(20), np.full(20, 8.0)), axis=1)
    _write_las(tmp_path / "many.las", points, np.full(20, 2, dtype=np.uint8))
    origin = torch.tensor([0.0, 0.0, 0.0])
    first = las_seed_points(tmp_path, origin, 20_000, 20_000, count=5, seed=3)
    second = las_seed_points(tmp_path, origin, 20_000, 20_000, count=5, seed=3)
    assert first.shape == (5, 3)
    assert torch.equal(first, second)


def test_count_above_the_tile_returns_every_point(tmp_path: Path):
    _write_las(
        tmp_path / "two.las",
        np.array([[0.0, 0.0, 1.0], [0.001, 0.0, 2.0]]),
        np.array([2, 2], dtype=np.uint8),
    )
    points = las_seed_points(
        tmp_path, torch.tensor([0.0, 0.0, 0.0]), 20_000, 20_000, count=10, seed=1
    )
    assert points.shape == (2, 3)


def test_geoid18_without_the_grid_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _write_las(
        tmp_path / "ortho.las",
        np.array([[0.0, 0.0, 5.0]]),
        np.array([2], dtype=np.uint8),
        wkt=GEOID18,
    )
    monkeypatch.setattr("gsplat.las_points._find_grid", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="us_noaa_g2018u0.tif"):
        las_seed_points(tmp_path, torch.tensor([0.0, 0.0, 0.0]), 20_000, 20_000)


# Explicit image conventions


def test_unlabelled_rgb_is_preserved_and_bgr_is_explicit():
    image = np.array([[[1.0, 2.0, 3.0]]])
    np.testing.assert_array_equal(to_rgb(image), image)
    np.testing.assert_array_equal(to_rgb(image, band_order="bgr"), image[..., ::-1])
    with pytest.raises(ValueError, match="band_order"):
        to_rgb(image, band_order="unknown")


@pytest.mark.parametrize("band_order", ["rgb", "bgr"])
def test_named_bands_override_fallback_in_both_colour_paths(band_order):
    values = np.arange(100, dtype=np.float32).reshape(10, 10)
    rgb = np.stack((values, values.T, values[::-1]), axis=-1)
    stored = np.concatenate((np.zeros((10, 10, 1)), rgb[..., [2, 0, 1]]), axis=-1)
    labels = ["nir", "blue", "red", "green"]
    np.testing.assert_array_equal(to_rgb(stored, labels, band_order=band_order), rgb)
    np.testing.assert_allclose(
        scale_satellite_training_crop(stored, labels=labels, band_order=band_order),
        scale_satellite_training_crop(rgb),
    )


def test_generic_parser_uses_explicit_coefficients_and_stored_band_order(
    make_source_scene, parse_satellite_source, tmp_path
):
    image = make_source_scene(tmp_path)
    np.testing.assert_array_equal(
        parse_satellite_source(tmp_path, color_scale="none").images[0], image
    )
    with pytest.raises(ValueError, match="data-source adapter"):
        parse_satellite_source(tmp_path, color_scale="toar")
    seen = []

    def coefficients(path):
        seen.append(path)
        return np.array([0.001, 0.002, 0.003])

    parser = parse_satellite_source(
        tmp_path, color_scale="toar", band_order="bgr", reflectance_loader=coefficients
    )
    assert seen == [tmp_path / "view.npy"]
    np.testing.assert_allclose(
        parser.images[0], (image * coefficients(seen[0]))[..., ::-1]
    )


def test_two_band_input_requires_explicit_pan_weights(
    make_source_scene, parse_satellite_source, tmp_path
):
    image = make_source_scene(tmp_path)[..., :2]
    np.save(tmp_path / "view.npy", image)
    with pytest.raises(ValueError, match="explicit pan_mix"):
        parse_satellite_source(tmp_path, color_scale="none")
    parser = parse_satellite_source(tmp_path, color_scale="none", pan_mix=(0.25, 0.75))
    mixed = image[..., 0] * 0.25 + image[..., 1] * 0.75
    low, high = np.percentile(mixed, (2, 98))
    expected = np.clip(0.15 + 0.7 * (mixed - low) / (high - low), 0, 1)
    np.testing.assert_allclose(parser.images[0][..., 0], expected, rtol=1e-5)
    np.testing.assert_array_equal(parser.images[0][..., 0], parser.images[0][..., 2])
