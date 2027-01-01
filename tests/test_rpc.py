# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RPC geometry, fused projection, and expected-depth rendering contracts."""

from dataclasses import fields, replace
import importlib.util
import json

import pytest
import torch

from gsplat.cuda._rpc_projection import rpc_projection
from gsplat.cuda._rpc_render_parameters import rpc_render_parameters
from gsplat.losses import oriented_normal_loss
from gsplat.rpc import (
    approximate_pinhole,
    ecef_to_geodetic,
    enu_to_geodetic,
    geodetic_to_ecef,
    geodetic_to_enu,
    load_rpc,
    ray_points,
    ray_surface_normals,
    rays_from_height_bank,
    rpc_from_mapping,
    rpc_localize,
    rpc_project,
    rpc_project_enu,
    rpc_with_pixel_scale,
    solve_rpc_offsets,
)
from gsplat.satellite_rendering import (
    accumulate_pixel_error_to_gaussians_eval3d,
    rpc_expected_depth_rasterization,
)

ORIGIN = torch.tensor([10.0, 20.0, 100.0], dtype=torch.float64)

SIZE = 12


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


# Fused projection and render parameters


def camera(*, device="cpu", requires_grad=False):
    rpc = _identity_rpc()
    generator = torch.Generator().manual_seed(791)
    # Every coefficient contributes, including cross terms and denominators.
    rpc = replace(
        rpc,
        **{
            name: getattr(rpc, name)
            + torch.randn(20, generator=generator, dtype=torch.float64) * 0.025
            for name in ("samp_num", "samp_den", "line_num", "line_den")
        },
    )

    return replace(
        rpc,
        **{
            field.name: getattr(rpc, field.name)
            .to(device)
            .clone()
            .requires_grad_(requires_grad)
            for field in fields(rpc)
        },
    )


def reference(means, covariance, rpc, origin, blur=0.3):
    pixels, jacobian = rpc_project_enu(rpc, means, origin, jacobian=True)
    projected = jacobian @ covariance.double() @ jacobian.transpose(-1, -2)
    projected = projected + blur * torch.eye(
        2, device=means.device, dtype=torch.float64
    )
    return pixels, projected, enu_to_geodetic(means, origin)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize(
    "count,train_camera,outputs",
    [
        # Empty and single-point partitions, plus an uneven row count.
        *[
            (count, train_camera, (0, 1, 2))
            for count in (0, 1, 257)
            for train_camera in (False, True)
        ],
        # Missing upstream gradients exercise distinct backward kernel paths.
        *[
            (257, train_camera, (output,))
            for train_camera in (False, True)
            for output in range(3)
        ],
    ],
)
def test_fused_rpc_values_and_gradients(count, train_camera, outputs):
    gpu_device = torch.device("cuda:0")
    generator = torch.Generator().manual_seed(19)
    means_cpu = torch.randn(count, 6, generator=generator)[:, ::2] * 100
    means_cpu[:, 2] *= 0.1
    # Nonsymmetric, strided covariances exercise the full VJP and input copies.
    cov_cpu = torch.randn(count, 3, 6, generator=generator)[:, :, ::2]
    ref_means = means_cpu.detach().requires_grad_()
    ref_cov = cov_cpu.detach().requires_grad_()
    ref_rpc = camera(requires_grad=train_camera)
    ref_origin = torch.tensor(
        [10.0, 20.0, 100.0], dtype=torch.float64, requires_grad=train_camera
    )
    means = means_cpu.to(gpu_device).detach().requires_grad_()
    covariance = cov_cpu.to(gpu_device).detach().requires_grad_()
    # CPU camera leaves also verify gradients through camera uploads.
    rpc = camera(requires_grad=train_camera)
    origin = ref_origin.detach().to(gpu_device).requires_grad_(train_camera)
    expected = reference(ref_means, ref_cov, ref_rpc, ref_origin)
    actual = rpc_projection(means, covariance, rpc, origin, 0.3)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a.cpu(), e, atol=2e-8, rtol=2e-9)

    names = ["means", "covariance"]
    ref_leaves, leaves = [ref_means, ref_cov], [means, covariance]
    if train_camera:
        names += [field.name for field in fields(rpc)] + ["origin"]
        ref_leaves += [getattr(ref_rpc, field.name) for field in fields(rpc)] + [
            ref_origin
        ]
        leaves += [getattr(rpc, field.name) for field in fields(rpc)] + [origin]
    weights = [
        torch.randn(expected[i].shape, generator=generator, dtype=torch.float64)
        for i in outputs
    ]
    ref_grads = torch.autograd.grad(
        [expected[i] for i in outputs], ref_leaves, weights, allow_unused=True
    )
    grads = torch.autograd.grad(
        [actual[i] for i in outputs],
        leaves,
        [w.to(gpu_device) for w in weights],
        allow_unused=True,
    )
    for name, a, e, leaf in zip(names, grads, ref_grads, ref_leaves):
        if e is None:
            e = torch.zeros_like(leaf)
        atol = 2e-7 if name in ("means", "covariance") else 2e-6
        torch.testing.assert_close(
            a.cpu(), e, atol=atol, rtol=2e-7, msg=lambda msg: f"{name}: {msg}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("error", ["pole", "denominator"])
def test_fused_rpc_domain_errors(error):
    gpu_device = torch.device("cuda:0")
    rpc = camera()
    origin = torch.tensor([10.0, 20.0, 100.0], dtype=torch.float64)
    if error == "pole":
        origin = torch.tensor([0.0, 90.0, 0.0], dtype=torch.float64)
        message = "Longitude is singular"
    else:
        rpc = replace(rpc, samp_den=torch.zeros(20, dtype=torch.float64))
        message = "RPC denominator is too close"
    with pytest.raises(ValueError, match=message):
        rpc_projection(
            torch.zeros(1, 3, device=gpu_device),
            torch.eye(3, device=gpu_device)[None],
            rpc,
            origin,
            0.3,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_fused_rpc_camera_finite_differences():
    gpu_device = torch.device("cuda:0")
    rpc = camera(device=gpu_device, requires_grad=True)
    means = torch.tensor([[15.0, -27.0, 4.0], [-40.0, 8.0, -3.0]], device=gpu_device)
    covariance = torch.tensor(
        [[[3.0, 0.2, 0.1], [0.2, 2.0, 0.3], [0.1, 0.3, 1.0]]],
        device=gpu_device,
        dtype=torch.float32,
    ).repeat(2, 1, 1)
    origin = torch.tensor([10.0, 20.0, 100.0], device=gpu_device, dtype=torch.float64)
    names = [field.name for field in fields(rpc)]

    def evaluate(*values):
        return rpc_projection(
            means, covariance, replace(rpc, **dict(zip(names, values))), origin, 0.3
        )[:2]

    assert torch.autograd.gradcheck(
        evaluate,
        tuple(getattr(rpc, name) for name in names),
        eps=1e-6,
        atol=2e-5,
        rtol=2e-4,
        fast_mode=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_fused_rpc_origin_and_position_finite_differences():
    gpu_device = torch.device("cuda:0")
    rpc = camera()
    means = torch.tensor(
        [[15.0, -27.0, 4.0], [-40.0, 8.0, -3.0]],
        device=gpu_device,
        dtype=torch.float32,
        requires_grad=True,
    )
    covariance = torch.eye(3, device=gpu_device)[None].repeat(2, 1, 1)
    origin = torch.tensor(
        [10.0, 20.0, 100.0], device=gpu_device, dtype=torch.float64, requires_grad=True
    )

    def evaluate(points, center):
        pixels, projected, _ = rpc_projection(points, covariance, rpc, center, 0.3)
        return pixels.square().sum() * 0.01 + projected.sum()

    gradients = torch.autograd.grad(evaluate(means, origin), (means, origin))
    for leaf, analytical in zip((means, origin), gradients):
        for index in range(leaf.numel()):
            # Degree perturbations must stay local; metre perturbations must
            # exceed ECEF roundoff and be exact for these float32 positions.
            step = 1e-6 if leaf is origin and index < 2 else 1 / 64
            delta = torch.zeros_like(leaf)
            delta.reshape(-1)[index] = step
            with torch.no_grad():
                if leaf is origin:
                    numerical = (
                        evaluate(means, origin + delta)
                        - evaluate(means, origin - delta)
                    ) / (2 * step)
                else:
                    numerical = (
                        evaluate(means + delta, origin)
                        - evaluate(means - delta, origin)
                    ) / (2 * step)
            torch.testing.assert_close(
                analytical.reshape(-1)[index].double(), numerical, atol=2e-5, rtol=2e-4
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_fused_rpc_renderer_integration():
    gpu_device = torch.device("cuda:0")
    from gsplat.rendering import (
        _linear_scales_to_covar,
        _sample_ray_texture,
        project_rpc_gaussians,
    )

    generator = torch.Generator().manual_seed(72)
    means_cpu = torch.randn(17, 3, generator=generator) * 10
    quats_cpu = torch.randn(17, 4, generator=generator)
    scales_cpu = torch.rand(17, 3, generator=generator) + 0.1
    row, col = torch.meshgrid(torch.arange(35), torch.arange(37), indexing="ij")
    rays_cpu = torch.stack(
        (col * 0.2, row * 0.3, col * 0 + 100, col * 0.001, row * 0.002, col * 0 - 1), -1
    ).float()
    rpc = replace(camera(), samp_off=torch.tensor(18.0), line_off=torch.tensor(17.0))
    origin = torch.tensor([10.0, 20.0, 100.0], dtype=torch.float64)
    ref_leaves = [
        value.clone().requires_grad_() for value in (means_cpu, quats_cpu, scales_cpu)
    ]
    leaves = [
        value.to(gpu_device).detach().requires_grad_()
        for value in (means_cpu, quats_cpu, scales_cpu)
    ]
    # Keep an independent CPU math reference without a CPU rendering path.
    cov3d = _linear_scales_to_covar(ref_leaves[1], ref_leaves[2]).double()
    pixels, cov2d, geodetic = reference(ref_leaves[0], cov3d, rpc, origin)
    samples = _sample_ray_texture(rays_cpu, pixels)
    ray_origins, directions = samples[..., :3], samples[..., 3:]
    depths = ((ref_leaves[0].double() - ray_origins) * directions).sum(-1)
    valid = (depths >= 0) & (geodetic[:, 2] >= 90.0) & (geodetic[:, 2] <= 110.0)
    expected = (
        pixels.float(),
        cov2d.float(),
        depths.float(),
        valid.float(),
        directions.detach(),
    )
    actual = project_rpc_gaussians(
        *leaves,
        rpc,
        origin.to(gpu_device),
        rays_cpu.to(gpu_device),
        height_range=(90.0, 110.0),
    )
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a.cpu(), e, atol=3e-5, rtol=2e-5)
    weights = [torch.randn(e.shape, generator=generator) for e in expected[:3]]
    ref_grads = torch.autograd.grad(expected[:3], ref_leaves, weights)
    grads = torch.autograd.grad(actual[:3], leaves, [w.to(gpu_device) for w in weights])
    for a, e in zip(grads, ref_grads):
        torch.testing.assert_close(a.cpu(), e, atol=3e-5, rtol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("count,output", [(0, 2), (1, 0), (257, 1), (257, 2)])
def test_rpc_render_parameters_partial_gradients(count, output):
    gpu_device = torch.device("cuda:0")
    generator = torch.Generator().manual_seed(219)
    raw = [
        torch.randn(count, 6, generator=generator),
        torch.randn(count, 4, dtype=torch.float64, generator=generator),
        torch.randn(count, 2, 4, dtype=torch.float64, generator=generator),
        torch.randn(count, 12, dtype=torch.float64, generator=generator),
        torch.randn(count, 6, dtype=torch.float64, generator=generator),
    ]
    # Slice after uploading to exercise strided CUDA inputs.
    ref_leaves = [value[..., ::2].requires_grad_() for value in raw]
    leaves = [value.to(gpu_device)[..., ::2].requires_grad_() for value in raw]
    expected = rpc_render_parameters(*ref_leaves)
    actual = rpc_render_parameters(*leaves)
    assert not actual[3].requires_grad
    torch.testing.assert_close(actual, expected, check_device=False)
    # Each sum supplies a zero-stride gradient to just one output.
    ref_grads = torch.autograd.grad(
        expected[output].sum(), ref_leaves, allow_unused=True
    )
    grads = torch.autograd.grad(actual[output].sum(), leaves, allow_unused=True)
    torch.testing.assert_close(grads, ref_grads, check_device=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_rpc_render_parameters_validity_before_float32_cast():
    # Tiny negative depths round to -0 in float32 but must remain invalid.
    gpu_device = torch.device("cuda:0")
    means = torch.zeros(6, 3, device=gpu_device)
    samples = torch.zeros(6, 6, dtype=torch.float64)
    samples[:, 3] = 1
    samples[:, 0] = torch.tensor([1e-100, -1e-100, 0, 0, 0, 0], dtype=torch.float64)
    geodetic = torch.zeros(6, 3, dtype=torch.float64)
    geodetic[:, 2] = torch.tensor([0, 0, -1, 1, -1.0001, 1.0001], dtype=torch.float64)
    result = rpc_render_parameters(
        means,
        torch.zeros(6, 2, device=gpu_device, dtype=torch.float64),
        torch.zeros(6, 2, 2, device=gpu_device, dtype=torch.float64),
        samples.to(gpu_device),
        geodetic.to(gpu_device),
        (-1.0, 1.0),
    )
    torch.testing.assert_close(
        result[3].cpu(), torch.tensor([0, 1, 1, 1, 0, 0], dtype=torch.float32)
    )


# Expected-depth rendering


def _layer(rpc, height_m=0.0, spacing=2.0, extent=18.0, *, device="cpu"):
    """A flat, opaque layer of thin Gaussians at ENU height ``height_m``."""

    axis = torch.arange(-extent, extent + 1e-6, spacing)
    east, north = torch.meshgrid(axis, axis, indexing="ij")
    count = east.numel()
    means = torch.stack(
        (east.reshape(-1), north.reshape(-1), torch.full((count,), height_m)), dim=-1
    )
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(count, 4).clone()
    scales = torch.tensor([[1.6, 1.6, 0.05]]).expand(count, 3).clone()
    opacities = torch.full((count,), 0.9)
    colors = torch.full((count, 3), 0.5)
    rays = rays_from_height_bank(rpc, ORIGIN, SIZE, SIZE, 80.0, 120.0)
    return tuple(
        tensor.to(device) for tensor in (means, quats, scales, opacities, colors, rays)
    )


def _render(means, quats, scales, opacities, colors, rays, rpc, **kwargs):
    return rpc_expected_depth_rasterization(
        means,
        quats,
        scales,
        opacities,
        colors,
        SIZE,
        SIZE,
        rpc=rpc,
        origin=ORIGIN,
        rays=rays,
        **kwargs,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("height_term", [0.0, 0.01])
def test_expected_depth_is_the_hit_distance_to_the_layer(make_rpc, height_term):
    gpu_device = torch.device("cuda:0")
    rpc = make_rpc(height_term, samp_off=SIZE / 2, line_off=SIZE / 2)
    means, quats, scales, opacities, colors, rays = _layer(rpc, device=gpu_device)
    render_colors, render_alphas, info = _render(
        means, quats, scales, opacities, colors, rays, rpc, backend="reference"
    )
    assert render_colors.shape == (1, SIZE, SIZE, 3)
    assert render_alphas.shape == (1, SIZE, SIZE, 1)
    assert "image" not in info and "alpha" not in info
    assert set(info) >= {
        "depth",
        "depth_variance",
        "normal",
        "axis_normal",
        "means2d",
    }
    covered = render_alphas[..., 0] > 0.5
    assert bool(covered.all())
    # Ray origins sit at the top of the bank, 20 m above the layer.
    plane = -rays[..., 2] / rays[..., 5]
    torch.testing.assert_close(
        info["depth"], plane[None, ..., None], atol=0.1, rtol=0.0
    )
    torch.testing.assert_close(info["mean_depth"], info["depth"])
    assert info["depth_variance"].shape == render_alphas.shape
    assert info["normal"].shape == info["axis_normal"].shape == render_colors.shape
    torch.testing.assert_close(
        render_colors,
        torch.full_like(render_colors, 0.5) * render_alphas[..., 0][..., None],
    )
    axis = torch.nn.functional.normalize(info["axis_normal"], dim=-1)
    assert float(axis[..., 2].min()) > 0.99


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_expected_depth_is_differentiable(
    make_rpc,
):
    gpu_device = torch.device("cuda:0")
    rpc = make_rpc(0.01, samp_off=SIZE / 2, line_off=SIZE / 2)
    means, quats, scales, opacities, colors, rays = _layer(rpc, device=gpu_device)
    means = (means + 0.3 * torch.randn_like(means)).requires_grad_(True)
    log_scales = scales.log().requires_grad_(True)
    quats = quats.requires_grad_(True)
    logits = torch.logit(opacities).requires_grad_(True)
    colors = colors.requires_grad_(True)
    direction = means.new_tensor([[0.1, 0.0, 1.0]]).expand(means.shape[0], 3).clone()
    direction.requires_grad_(True)
    sign = means.new_full((means.shape[0],), 2.0, requires_grad=True)
    render_colors, render_alphas, info = _render(
        means,
        quats,
        log_scales.exp(),
        torch.sigmoid(logits),
        colors,
        rays,
        rpc,
        backend="reference",
        normal_direction=direction,
        normal_sign=sign,
    )
    assert torch.isfinite(info["depth"]).all()
    target, _ = ray_surface_normals(
        rays[None, ..., :3] + info["depth"] * rays[None, ..., 3:], rays[None]
    )
    normal_loss, _ = oriented_normal_loss(info["normal"], target, render_alphas[..., 0])
    loss = (
        info["depth"].mean()
        + render_colors.mean()
        + info["depth_variance"].mean()
        + normal_loss
    )
    loss.backward()
    for tensor in (means, log_scales, quats, logits, colors, direction, sign):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
    assert float(means.grad.abs().sum()) > 0
    assert float(log_scales.grad.abs().sum()) > 0
    assert float(logits.grad.abs().sum()) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_expected_depth_follows_a_vertical_shift_exactly(
    make_rpc,
):
    gpu_device = torch.device("cuda:0")
    rpc = make_rpc(0.0, samp_off=SIZE / 2, line_off=SIZE / 2)
    means, quats, scales, opacities, colors, rays = _layer(rpc, device=gpu_device)
    means.requires_grad_(True)
    render_colors, render_alphas, info = _render(
        means, quats, scales, opacities, colors, rays, rpc, backend="reference"
    )
    info["depth"].sum().backward()
    # Vertical rays: lifting every Gaussian by dz shortens each hit by dz.
    assert float(means.grad[:, 2].sum()) == pytest.approx(-(SIZE * SIZE), rel=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_expected_depth_culls_gaussians_outside_the_bank(
    make_rpc,
):
    gpu_device = torch.device("cuda:0")
    rpc = make_rpc(0.0, samp_off=SIZE / 2, line_off=SIZE / 2)
    means, quats, scales, opacities, colors, rays = _layer(
        rpc, height_m=40.0, device=gpu_device
    )
    render_colors, render_alphas, info = _render(
        means,
        quats,
        scales,
        opacities,
        colors,
        rays,
        rpc,
        backend="reference",
        height_range=(80.0, 120.0),
    )
    assert float(render_alphas[..., 0].max()) == 0.0
    assert torch.isfinite(info["depth"]).all()


def _compiled_gsplat_available() -> bool:
    return importlib.util.find_spec("gsplat.csrc") is not None


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _compiled_gsplat_available(),
    reason="needs CUDA and a compiled gsplat.csrc with the eval3d kernel",
)
def test_eval3d_kernel_matches_the_reference(
    make_rpc,
):
    rpc = make_rpc(0.01, samp_off=SIZE / 2, line_off=SIZE / 2)
    tensors = [t.cuda() for t in _layer(rpc)]
    tensors[0] = tensors[0] + 0.2 * torch.randn_like(tensors[0])
    cuda_colors, cuda_alphas, cuda_info = _render(*tensors, rpc, backend="cuda")
    ref_colors, ref_alphas, ref_info = _render(*tensors, rpc, backend="reference")
    assert cuda_info["rays"].shape == (1, SIZE, SIZE, 6)
    torch.testing.assert_close(cuda_colors, ref_colors, atol=2e-3, rtol=1e-3)
    torch.testing.assert_close(cuda_alphas, ref_alphas, atol=2e-3, rtol=1e-3)
    for key in ("depth", "normal", "axis_normal"):
        torch.testing.assert_close(cuda_info[key], ref_info[key], atol=2e-3, rtol=1e-3)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _compiled_gsplat_available(),
    reason="needs CUDA and a compiled gsplat.csrc with the eval3d kernel",
)
@pytest.mark.parametrize(
    "scene,error_kind",
    [
        ("overlap", "finite"),
        ("overlap", "nan_mask"),
        ("overlap", "all_nan"),
        ("culled", "finite"),
        ("empty", "finite"),
    ],
)
def test_eval3d_error_accumulation_matches_reference(make_rpc, scene, error_kind):
    rpc = make_rpc(0.01, samp_off=SIZE / 2, line_off=SIZE / 2)
    tensors = list(
        _layer(rpc, height_m=40.0 if scene == "culled" else 0.0, device="cuda")
    )
    if scene == "empty":
        tensors[:5] = [tensor[:0] for tensor in tensors[:5]]
    colors = tensors[4].requires_grad_(True)
    ref_colors, ref_alphas, _ = _render(
        *tensors, rpc, backend="reference", height_range=(80.0, 120.0)
    )
    # A spatially varying, non-contiguous error map catches per-pixel weights
    # and indexing; constant errors alone would only check total coverage.
    pixel_error = (
        torch.linspace(-0.5, 2.0, SIZE * SIZE, device=colors.device).view(SIZE, SIZE).T
    )
    if error_kind == "nan_mask":
        pixel_error[::2, ::3] = torch.nan
    elif error_kind == "all_nan":
        pixel_error[:] = torch.nan
    scored = ~torch.isnan(pixel_error)
    error = torch.where(scored, pixel_error, 0.0)
    if scene == "overlap":
        expected = torch.autograd.grad(
            ref_colors,
            colors,
            grad_outputs=torch.stack((error, scored, torch.zeros_like(error)), -1)[
                None
            ],
        )[0]
    else:
        expected = torch.zeros_like(colors)

    # Ray textures are fixed; the sampler differentiates pixel coordinates only.
    cuda_inputs = [
        tensor.detach().cuda().requires_grad_(index < 5)
        for index, tensor in enumerate(tensors)
    ]
    cuda_colors, _, info = _render(
        *cuda_inputs, rpc, backend="cuda", height_range=(80.0, 120.0)
    )
    # The accumulator must work after the training backward and must not
    # populate or overwrite any model/ray gradients.
    (cuda_colors.sum() + sum(tensor.sum() for tensor in cuda_inputs)).backward()
    saved_grads = [
        None if tensor.grad is None else tensor.grad.clone() for tensor in cuda_inputs
    ]
    with torch.no_grad():
        err, weight = accumulate_pixel_error_to_gaussians_eval3d(
            means=info["means"],
            quats=info["quats"],
            scales=info["scales"],
            opacities=info["opacities"],
            rays=info["rays"][0],
            pixel_error=pixel_error.cuda(),
            isect_offsets=info["isect_offsets"],
            flatten_ids=info["flatten_ids"],
            tile_size=info["tile_size"],
        )
    torch.testing.assert_close(err.cpu(), expected[:, 0].cpu(), atol=2e-3, rtol=1e-3)
    torch.testing.assert_close(weight.cpu(), expected[:, 1].cpu(), atol=2e-3, rtol=1e-3)
    torch.testing.assert_close(
        weight.sum().cpu(),
        ref_alphas[0, ..., 0][scored].sum().cpu(),
        atol=2e-3,
        rtol=1e-3,
    )
    assert not err.requires_grad and not weight.requires_grad
    for tensor, grad in zip(cuda_inputs, saved_grads):
        torch.testing.assert_close(tensor.grad, grad, atol=0, rtol=0)


# Pixel scaling


def test_pixel_scale_keeps_each_crop_pixel_on_its_ground_point(
    make_rpc,
):
    rpc = make_rpc(0.5)
    fine = rpc_with_pixel_scale(rpc, 2)
    ground = torch.tensor(
        [[10.0, 20.0, 100.0], [10.002, 19.997, 110.0]], dtype=torch.float64
    )
    coarse = rpc_project(rpc, ground)
    torch.testing.assert_close(rpc_project(fine, ground), (coarse + 0.5) * 2.0 - 0.5)
