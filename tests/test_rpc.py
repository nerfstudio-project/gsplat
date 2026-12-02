# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RPC geometry, fused projection, and expected-depth rendering contracts."""

from dataclasses import replace
import json

import pytest
import torch

from gsplat.rpc import (
    approximate_pinhole,
    ecef_to_geodetic,
    enu_to_geodetic,
    geodetic_to_ecef,
    geodetic_to_enu,
    load_rpc,
    ray_points,
    rays_from_height_bank,
    rpc_from_mapping,
    rpc_localize,
    rpc_project,
    rpc_project_enu,
    solve_rpc_offsets,
)


# Camera geometry


def _identity_rpc() -> object:
    zero = [0.0] * 20
    samp_num = zero.copy()
    samp_num[1] = 1.0
    line_num = zero.copy()
    line_num[2] = 1.0
    den = zero.copy()
    den[0] = 1.0
    return rpc_from_mapping(
        {
            "sampNum": samp_num,
            "sampDen": den,
            "lineNum": line_num,
            "lineDen": den,
            "lonOff": 10.0,
            "latOff": 20.0,
            "hOff": 100.0,
            "lonScale": 0.01,
            "latScale": 0.01,
            "hScale": 50.0,
            "sampOff": 100.0,
            "lineOff": 200.0,
            "sampScale": 500.0,
            "lineScale": 400.0,
        }
    )


def test_geodetic_enu_roundtrip():
    origin = torch.tensor([10.0, 45.0, 120.0], dtype=torch.float64)
    enu = torch.tensor([[12.0, -7.0, 3.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    back = geodetic_to_enu(enu_to_geodetic(enu, origin), origin)
    torch.testing.assert_close(back, enu, atol=1e-4, rtol=1e-6)
    geodetic = enu_to_geodetic(enu, origin)
    ecef = geodetic_to_ecef(geodetic)
    torch.testing.assert_close(ecef_to_geodetic(ecef), geodetic, atol=1e-5, rtol=1e-6)


def test_identity_rpc_projects_and_localizes():
    rpc = _identity_rpc()
    geodetic = torch.tensor([[10.002, 20.001, 110.0]], dtype=torch.float64)
    pixels = rpc_project(rpc, geodetic)
    expected_col = (10.002 - 10.0) / 0.01 * 500.0 + 100.0
    expected_row = (20.001 - 20.0) / 0.01 * 400.0 + 200.0
    torch.testing.assert_close(
        pixels, torch.tensor([[expected_col, expected_row]], dtype=torch.float64)
    )
    recovered = rpc_localize(rpc, pixels, 110.0)
    torch.testing.assert_close(recovered, geodetic, atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_rpc_localize_rejects_singular_jacobian(device):
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("No CUDA device")
    rpc = _identity_rpc()
    rpc = replace(rpc, line_num=rpc.samp_num)
    pixels = torch.tensor([[100.0, 201.0], [101.0, 200.0]], device=device)
    with pytest.raises(RuntimeError, match="RPC localization failed"):
        rpc_localize(rpc, pixels, 110.0)


def test_enu_jacobian_matches_finite_differences():
    rpc = _identity_rpc()
    origin = torch.tensor([10.0, 20.0, 100.0], dtype=torch.float64)
    point = torch.tensor([[4.0, -3.0, 2.0]], dtype=torch.float64)
    _, analytic = rpc_project_enu(rpc, point, origin, jacobian=True)
    step = 1e-2
    numerical = []
    for axis in range(3):
        delta = torch.zeros_like(point)
        delta[..., axis] = step
        plus = rpc_project_enu(rpc, point + delta, origin)
        minus = rpc_project_enu(rpc, point - delta, origin)
        numerical.append((plus - minus) / (2 * step))
    torch.testing.assert_close(
        analytic, torch.stack(numerical, dim=-1), atol=1e-3, rtol=1e-3
    )


def test_ray_reprojects_to_its_pixel():
    rpc = _identity_rpc()
    origin = torch.tensor([10.0, 20.0, 100.0], dtype=torch.float64)
    rays = rays_from_height_bank(rpc, origin, 4, 5, 80.0, 160.0)
    pixel = torch.tensor([[2.0, 1.0]])
    high = geodetic_to_enu(rpc_localize(rpc, pixel, 160.0), origin)[0]
    torch.testing.assert_close(rays[1, 2, :3].double(), high, atol=1e-3, rtol=1e-4)
    hit = ray_points(rays[1, 2].double(), torch.zeros((), dtype=torch.float64))
    # The ray origin is the high-bank localization.
    torch.testing.assert_close(hit, high, atol=1e-3, rtol=1e-4)
    low = geodetic_to_enu(rpc_localize(rpc, pixel, 80.0), origin)[0]
    direction = rays[1, 2, 3:].double()
    torch.testing.assert_close(
        direction,
        torch.nn.functional.normalize(low - high, dim=0),
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_chunked_rays_match_full_grid_localization(device):
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("No CUDA device")
    rpc = _identity_rpc()
    samp_num, line_num = rpc.samp_num.clone(), rpc.line_num.clone()
    samp_num[3], samp_num[4] = 0.05, 0.12
    line_num[3], line_num[6] = -0.03, 0.08
    rpc = replace(rpc, samp_num=samp_num, line_num=line_num)
    origin = torch.tensor([10.0, 20.0, 100.0], dtype=torch.float64)
    row, col = torch.meshgrid(torch.arange(13), torch.arange(17), indexing="ij")
    pixels = torch.stack((col, row), dim=-1).double()
    high = geodetic_to_enu(rpc_localize(rpc, pixels, 160.0), origin)
    low = geodetic_to_enu(rpc_localize(rpc, pixels, 80.0), origin)
    expected = torch.cat(
        (high, torch.nn.functional.normalize(low - high, dim=-1)), dim=-1
    ).float()
    # Cross row boundaries and leave an incomplete final chunk.
    rays = rays_from_height_bank(
        rpc, origin, 13, 17, 80.0, 160.0, device=device, chunk_size=31
    )
    assert rays.device == device
    assert rays.dtype == torch.float32
    torch.testing.assert_close(rays.cpu(), expected, atol=1e-5, rtol=1e-6)


def test_ray_chunk_size_must_be_positive():
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        rays_from_height_bank(
            _identity_rpc(), torch.zeros(3), 4, 5, 80.0, 160.0, chunk_size=0
        )


def test_offset_solve_removes_a_constant_shift():
    rpc = _identity_rpc()
    geodetic = torch.tensor([[10.001, 20.001, 100.0], [10.002, 19.999, 105.0]])
    pixels = rpc_project(rpc, geodetic) + torch.tensor([3.0, -2.0])
    shift = solve_rpc_offsets(rpc, geodetic, pixels)
    torch.testing.assert_close(
        shift, torch.tensor([3.0, -2.0], dtype=torch.float64), atol=1e-6, rtol=1e-6
    )


def test_load_rpc_json(tmp_path):
    path = tmp_path / "view.json"
    payload = {
        "col_num": [0.0] * 20,
        "col_den": [1.0] + [0.0] * 19,
        "row_num": [0.0] * 20,
        "row_den": [1.0] + [0.0] * 19,
        "lon_off": 1.0,
        "lat_off": 2.0,
        "height_off": 3.0,
        "lon_scale": 1.0,
        "lat_scale": 1.0,
        "height_scale": 1.0,
        "col_off": 4.0,
        "row_off": 5.0,
        "col_scale": 6.0,
        "row_scale": 7.0,
    }
    path.write_text(json.dumps(payload))
    loaded = load_rpc(path)
    assert float(loaded.samp_off) == 4.0
    assert float(loaded.line_scale) == 7.0


def test_approximate_pinhole_is_finite():
    rpc = _identity_rpc()
    origin = torch.tensor([10.0, 20.0, 100.0])
    intrinsics, pose = approximate_pinhole(rpc, origin, 32, 24)
    assert torch.isfinite(intrinsics).all()
    assert torch.isfinite(pose).all()
    assert intrinsics[0, 0] > 0 and intrinsics[1, 1] > 0


def test_rpc_rejects_non_positive_scale():
    mapping = {
        "sampNum": [0.0] * 20,
        "sampDen": [1.0] + [0.0] * 19,
        "lineNum": [0.0] * 20,
        "lineDen": [1.0] + [0.0] * 19,
        "lonOff": 0.0,
        "latOff": 0.0,
        "hOff": 0.0,
        "lonScale": 0.0,
        "latScale": 1.0,
        "hScale": 1.0,
        "sampOff": 0.0,
        "lineOff": 0.0,
        "sampScale": 1.0,
        "lineScale": 1.0,
    }
    with pytest.raises(ValueError, match="scales"):
        rpc_from_mapping(mapping)
