# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Median-depth rendering, surface normals, layout, and pixel-error contracts."""

import pytest
import torch

from gsplat.cuda._torch_impl import (
    _accumulate_pixel_error_to_gaussians as accumulate_pixel_error_reference,
    _isect_tiles,
    _median_depth_tile_inputs,
    _rasterize_to_pixels_3dgs_median_depth as rasterize_to_pixels_3dgs_median_depth_reference,
)
from gsplat.cuda._wrapper import (
    accumulate_pixel_error_to_gaussians,
    rasterize_to_pixels_3dgs_median_depth,
)
from gsplat.cuda._wrapping_images import surface_normals
from gsplat.losses import (
    depth_distortion_loss,
    oriented_normal_loss,
    shortest_axis_normal_loss,
)
from gsplat.rendering import (
    project_pinhole_gaussians,
    wrapping_rasterization,
    wrapping_surface_normals,
)
from gsplat.rpc import ray_points, ray_surface_normals
from gsplat.satellite_rendering import (
    mask_normals_to_alpha_stencil,
    normal_stencil_alpha_mask,
)


# Median-depth rendering and pixel error


def _splat(n, means, depths, opacity, colors=1.0):
    cov = torch.eye(2).expand(n, 2, 2).contiguous() * 4
    up = torch.tensor([[0.0, 0.0, 1.0]]).expand(n, 3).contiguous()
    return rasterize_to_pixels_3dgs_median_depth_reference(
        means,
        cov,
        depths,
        torch.full((n, 1), colors),
        up,
        up,
        opacity,
        32,
        32,
    )


def test_alpha_is_capped_and_faint_gaussians_drop_out():
    means = torch.tensor([[8.0, 8.0]])
    _, alpha, info = _splat(1, means, torch.tensor([2.0]), torch.tensor([1.0]))
    assert alpha[8, 8, 0].item() == pytest.approx(0.99, abs=1e-5)
    assert info["contributors"][8, 8].item() == 1
    _, alpha, info = _splat(1, means, torch.tensor([2.0]), torch.tensor([0.001]))
    assert alpha[8, 8, 0].item() == 0.0
    assert info["contributors"][8, 8].item() == 0


def test_transmittance_stops_before_one_ten_thousandth():
    means = torch.tensor([[8.0, 8.0]]).expand(5, 2).contiguous()
    depths = torch.arange(5, dtype=torch.float32)
    _, alpha, info = _splat(5, means, depths, torch.ones(5))
    # Opacity 1 is capped at 0.99, so the next fragment already falls below 1e-4.
    assert info["contributors"][8, 8].item() == 1
    assert alpha[8, 8, 0].item() == pytest.approx(0.99, abs=1e-5)
    _, _, info = _splat(3, means[:3], depths[:3], torch.full((3,), 0.5))
    assert info["contributors"][8, 8].item() == 3


def test_median_depth_gradient_reaches_only_the_selected_gaussian():
    means = torch.tensor([[8.0, 8.0], [8.0, 8.0]])
    depths = torch.tensor([1.0, 4.0], requires_grad=True)
    _, _, info = _splat(2, means, depths, torch.tensor([0.8, 0.8]))
    assert info["depth"][8, 8].item() == pytest.approx(1.0)
    assert info["median_ids"][8, 8].item() == 0
    info["depth"][8, 8].backward()
    assert depths.grad[0].item() == pytest.approx(1.0)
    assert depths.grad[1].item() == pytest.approx(0.0)


def test_depth_moments_match_a_single_gaussian():
    _, _, info = _splat(
        1, torch.tensor([[8.0, 8.0]]), torch.tensor([5.0]), torch.tensor([0.5])
    )
    assert info["mean_depth"][8, 8].item() == pytest.approx(5.0, abs=1e-4)
    assert info["depth_variance"][8, 8].item() == pytest.approx(0.0, abs=1e-4)
    assert info["normal"][8, 8, 2].item() > 0


def test_pinhole_and_ray_normals_are_finite(monkeypatch):
    monkeypatch.setattr(
        "gsplat.cuda._wrapper.rasterize_to_pixels_3dgs_median_depth",
        rasterize_to_pixels_3dgs_median_depth_reference,
    )
    means = torch.tensor([[0.0, 0.0, 4.0], [0.2, -0.1, 4.2], [0.1, 0.2, 3.8]])
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(3, 4).contiguous()
    scales = torch.full((3, 3), 0.2)
    view = torch.eye(4)
    intrinsics = torch.tensor([[40.0, 0.0, 8.0], [0.0, 40.0, 8.0], [0.0, 0.0, 1.0]])
    means2d, cov2d, depth, _forward = project_pinhole_gaussians(
        means, quats, scales, view, intrinsics
    )
    assert torch.isfinite(means2d).all() and torch.isfinite(cov2d).all()
    _, alphas, info = wrapping_rasterization(
        means,
        quats,
        scales,
        torch.full((3,), 0.8),
        torch.full((3, 3), 0.4),
        16,
        16,
        viewmats=view,
        Ks=intrinsics,
        normal_direction=torch.tensor([[0.0, 0.0, 1.0]]).expand(3, 3).contiguous(),
        normal_sign=torch.full((3,), 2.0),
    )
    normals, valid = wrapping_surface_normals(
        info["depth"][..., 0].detach(),
        camtoworlds=torch.eye(4)[None],
        Ks=intrinsics[None],
    )
    loss, error = oriented_normal_loss(info["normal"], normals, alphas[..., 0])
    axis = shortest_axis_normal_loss(info["axis_normal"], normals, alphas[..., 0])
    distort = depth_distortion_loss(info["depth_variance"][..., 0], alphas[..., 0])
    assert torch.isfinite(torch.stack([loss, axis, distort])).all()
    assert error.shape == alphas.shape[:-1]
    assert valid.dtype == torch.bool


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA intersections")
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("scene", ["boundaries", "empty", "culled"])
def test_median_depth_intersections_preserve_tile_layout(channels, scene):
    # Ellipse bounds use actual centers. Equal-depth splats must stay stable,
    # and the final row/column are partial tiles.
    means = torch.tensor(
        [
            [13.75, 8.25],
            [14.0, 8.25],
            [14.0, 8.25],
            [29.75, 24.25],
            [34.5, 32.25],
            [8.0, 8.0],
            [-20.0, 8.0],
            [33.0, 33.0],
        ]
    )
    depths = torch.tensor([3.0, 1.0, 1.0, 2.0, 0.5, -5.0, 4.0, 1.5])
    opacity = torch.tensor([0.8, 0.4, 0.6, 0.9, 0.7, 0.0, 0.8, 1.0 / 255.0])
    if scene == "empty":
        means, depths, opacity = means[:0], depths[:0], opacity[:0]
    elif scene == "culled":
        opacity.zero_()
    n = means.shape[0]
    kwargs = dict(
        means2d=means,
        covars2d=torch.eye(2).repeat(n, 1, 1) * 0.25,
        depths=depths,
        colors=torch.arange(n * channels).reshape(n, channels).float() / 24,
        normals=torch.tensor([[0.0, 0.0, 1.0]]).repeat(n, 1),
        axis_normals=torch.tensor([[0.0, 1.0, 0.0]]).repeat(n, 1),
        opacities=opacity,
        image_width=35,
        image_height=33,
    )
    (
        reference_colors,
        reference_alphas,
        reference_info,
    ) = rasterize_to_pixels_3dgs_median_depth_reference(**kwargs)
    (
        compiled_colors,
        compiled_alphas,
        compiled_info,
    ) = rasterize_to_pixels_3dgs_median_depth(
        **{
            key: value.cuda() if torch.is_tensor(value) else value
            for key, value in kwargs.items()
        }
    )
    # Equal-depth Gaussians retain input order, and the last offset is the
    # intersection count even when the final tile is populated or empty.
    expected_ids = torch.tensor(
        [1, 2, 0, 3, 4, 4, 7] if scene == "boundaries" else [],
        dtype=torch.int32,
    )
    expected_offsets = torch.tensor(
        [0, 3, 3, 3, 3, 4, 5, 5, 5, 7] if scene == "boundaries" else [0] * 10,
        dtype=torch.int32,
    )
    torch.testing.assert_close(compiled_info["flatten_ids"].cpu(), expected_ids)
    torch.testing.assert_close(compiled_info["isect_offsets"].cpu(), expected_offsets)
    for info in (reference_info, compiled_info):
        torch.testing.assert_close(info["radii"].cpu(), torch.full((n,), 3.0))
    torch.testing.assert_close(
        compiled_colors.cpu(), reference_colors, atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        compiled_alphas.cpu(), reference_alphas, atol=1e-4, rtol=1e-4
    )
    assert compiled_colors.shape == (33, 35, channels)
    assert compiled_alphas.shape == (33, 35, 1)
    assert set(compiled_info) == set(reference_info)
    assert not {"image", "alpha", "_raster", "_tiles", "_size"} & set(compiled_info)
    for key in (
        "depth",
        "mean_depth",
        "depth_variance",
        "normal",
        "axis_normal",
        "median_ids",
        "contributors",
    ):
        torch.testing.assert_close(
            compiled_info[key].cpu(),
            reference_info[key],
            atol=1e-4,
            rtol=1e-4,
            equal_nan=True,
        )


def _median_depth_scene(scene, channels):
    means = torch.tensor(
        [[7.25, 8.5], [9.0, 8.25], [15.75, 15.25], [31.5, 16.75], [20.1, 29.2]]
    )
    covars = torch.tensor(
        [
            [[4.0, 0.35], [0.35, 2.0]],
            [[3.0, -0.4], [-0.4, 5.0]],
            [[6.0, 1.0], [1.0, 3.0]],
            [[2.0, 0.2], [0.2, 4.0]],
            [[4.0, -0.5], [-0.5, 2.0]],
        ]
    )
    depths = torch.tensor([2.0, 1.0, 3.0, 1.5, 4.0])
    opacities = torch.tensor([0.7, 0.55, 0.8, 0.35, 0.65])
    if scene == "thresholds":
        means[:] = torch.tensor([8.0, 8.0])
        covars[:] = torch.eye(2) * 3
        depths = torch.arange(1, 6).float()
        opacities = torch.tensor([1.0, 1.0, 0.5 / 255, 1.0 / 255, 0.5])
    elif scene == "culled":
        opacities.fill_(0.5 / 255)
    elif scene == "empty":
        means, covars, depths, opacities = (
            means[:0],
            covars[:0],
            depths[:0],
            opacities[:0],
        )
    elif scene == "elongated":
        # Both sweep orientations, off-image centers, fractional centers near
        # tile edges, and a subpixel footprint at the image boundary.
        means[:] = torch.tensor(
            [[15.9, 16.1], [-3.25, 12.5], [34.5, 31.9], [16.0, -4.0], [0.0, 0.0]]
        )
        covars[:] = torch.tensor(
            [
                [[100.0, 95.0], [95.0, 100.0]],
                [[80.0, -70.0], [-70.0, 65.0]],
                [[25.0, 0.0], [0.0, 0.5]],
                [[0.5, 0.0], [0.0, 25.0]],
                [[0.01, 0.0], [0.0, 0.01]],
            ]
        )
        opacities = torch.tensor([0.15, 0.2, 0.8, 0.8, 1.0])
    n = means.shape[0]
    return dict(
        means2d=means,
        covars2d=covars,
        depths=depths,
        colors=torch.linspace(0.1, 0.9, n * channels).reshape(n, channels),
        normals=torch.linspace(-0.8, 0.7, n * 3).reshape(n, 3),
        axis_normals=torch.linspace(0.9, -0.6, n * 3).reshape(n, 3),
        opacities=opacities,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize(
    "scene,selected",
    [
        (scene, None)
        for scene in ("overlap", "thresholds", "empty", "culled", "elongated")
    ]
    + [("overlap", output) for output in range(7)]
    + [("overlap", "normal_chain")],
)
def test_median_depth_forward_and_backward_match_reference(channels, scene, selected):
    gpu_device = torch.device("cuda:0")
    inputs = _median_depth_scene(scene, channels)
    renders = []
    gradients = []
    for device, rasterize in (
        ("cpu", rasterize_to_pixels_3dgs_median_depth_reference),
        (gpu_device, rasterize_to_pixels_3dgs_median_depth),
    ):
        differentiable = {
            name: value.to(device).detach().requires_grad_()
            for name, value in inputs.items()
        }
        render_colors, render_alphas, info = rasterize(
            **differentiable, image_width=35, image_height=33
        )
        if scene == "elongated" and device != "cpu":
            box_means, box_radii, _ = _median_depth_tile_inputs(
                inputs["means2d"], inputs["covars2d"], inputs["opacities"]
            )
            _, box_ids = _isect_tiles(
                box_means[None], box_radii[None], inputs["depths"][None], 16, 3, 3
            )
            assert info["flatten_ids"].numel() < box_ids.numel()
        generator = torch.Generator().manual_seed(27)
        outputs = {
            "colors": render_colors,
            "alphas": render_alphas,
            **{
                name: info[name]
                for name in (
                    "depth",
                    "mean_depth",
                    "depth_variance",
                    "normal",
                    "axis_normal",
                )
            },
        }
        renders.append(
            {
                name: output.detach().cpu()
                for name, output in {
                    **outputs,
                    "contributors": info["contributors"],
                }.items()
            }
        )
        values = list(outputs.values())
        if selected is None:
            # Pass NCHW-backed vector maps and strided scalar maps directly.
            upstream = [
                (
                    torch.randn(value.shape[-1], *value.shape[:-1], generator=generator)
                    .to(device)
                    .movedim(0, -1)
                    if value.ndim == 3
                    else torch.randn(*value.shape, 2, generator=generator).to(device)[
                        ..., 0
                    ]
                )
                for value in values
            ]
        elif selected == "normal_chain":
            row, col = torch.meshgrid(
                torch.arange(33, device=device),
                torch.arange(35, device=device),
                indexing="ij",
            )
            rays = torch.stack(
                (col, row, row * 0, row * 0, row * 0, row * 0 + 1), -1
            ).float()
            target, valid = wrapping_surface_normals(info["depth"], rays=rays)
            assert valid.any()
            loss = render_colors.square().mean() + info["depth_variance"].mean()
            loss = (
                loss
                + (info["normal"] * target).mean()
                + (info["axis_normal"] * target).mean()
            )
            values = [loss]
            upstream = [torch.ones_like(loss)]
        else:
            values = [values[selected]]
            # Unused outputs supply None; the selected output has zero strides.
            upstream = [torch.ones((), device=device).expand_as(values[0])]
        grads = torch.autograd.grad(values, tuple(differentiable.values()), upstream)
        gradients.append([grad.cpu() for grad in grads])
    for name, expected in renders[0].items():
        torch.testing.assert_close(
            renders[1][name], expected, atol=1e-4, rtol=1e-4, equal_nan=True, msg=name
        )
    for name, expected, actual in zip(inputs, *gradients):
        assert torch.isfinite(expected).all() and torch.isfinite(actual).all(), name
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4, msg=name)
        if scene in ("empty", "culled"):
            assert torch.count_nonzero(actual) == 0, name
        elif scene == "overlap" and selected is None:
            assert torch.count_nonzero(expected) > 0, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA autograd")
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("front_opacity,selected", [(0.8, 0), (0.4, 1)])
def test_median_depth_torch_op_autograd_selects_only_the_median(
    channels, front_opacity, selected
):
    means2d = torch.zeros(2, 2, device="cuda", requires_grad=True)
    conics = (
        torch.tensor([[1.0, 0.0, 1.0]], device="cuda").repeat(2, 1).requires_grad_()
    )
    features = torch.zeros(2, channels + 8, device="cuda")
    features[:, channels] = torch.tensor([1.0, 4.0], device="cuda")
    features.requires_grad_()
    opacities = torch.tensor([front_opacity, 0.8], device="cuda", requires_grad=True)
    inputs = (means2d, conics, features, opacities)
    outputs = torch.ops.gsplat.rasterize_to_pixels_3dgs_median_depth(
        *inputs,
        torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        torch.tensor([0, 2], device="cuda", dtype=torch.int32),
        1,
        1,
    )
    assert outputs[-2].item() == selected
    for auxiliary in outputs[7:]:
        assert not auxiliary.requires_grad
    gradients = torch.autograd.grad(outputs[2][0, 0], inputs)
    expected_features = torch.zeros_like(features)
    expected_features[selected, channels] = 1
    for gradient, expected in zip(
        gradients,
        (
            torch.zeros_like(means2d),
            torch.zeros_like(conics),
            expected_features,
            torch.zeros_like(opacities),
        ),
    ):
        torch.testing.assert_close(gradient, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize(
    "scene,errors",
    [
        ("overlap", "finite"),
        ("overlap", "nan_mask"),
        ("overlap", "all_nan"),
        ("overlap", "zero"),
        ("thresholds", "finite"),
        ("thresholds", "nan_mask"),
        ("thresholds", "all_nan"),
        ("thresholds", "zero"),
        ("empty", "finite"),
        ("culled", "finite"),
    ],
)
def test_pixel_error_accumulation_matches_reference(scene, errors):
    gpu_device = torch.device("cuda:0")
    inputs = _median_depth_scene(scene, 3)
    _, _, info = rasterize_to_pixels_3dgs_median_depth_reference(
        **inputs, image_width=35, image_height=33
    )
    means2d, conics, opacities = info["means2d"], info["conics"], info["opacities"]
    flatten_ids, isect_offsets = info["flatten_ids"], info["isect_offsets"]
    # Exercise noncontiguous error images with both positive and negative values.
    error = torch.randn(35, 33, generator=torch.Generator().manual_seed(43)).T
    if errors == "nan_mask":
        error[::3, 1::4] = float("nan")
    elif errors == "all_nan":
        error.fill_(float("nan"))
    elif errors == "zero":
        error.zero_()
    outputs = []
    for device, accumulate in (
        ("cpu", accumulate_pixel_error_reference),
        (gpu_device, accumulate_pixel_error_to_gaussians),
    ):
        differentiable = [
            value.to(device).detach().requires_grad_()
            for value in (means2d, conics, opacities, error)
        ]
        result = accumulate(
            *differentiable,
            image_width=35,
            image_height=33,
            isect_offsets=isect_offsets.to(device),
            flatten_ids=flatten_ids.to(device),
        )
        assert all(not value.requires_grad for value in result)
        outputs.append(tuple(value.cpu() for value in result))
    for expected, actual in zip(*outputs):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    error_sum, weight_sum = outputs[1]
    assert (weight_sum >= 0).all()
    if scene in ("empty", "culled") or errors == "all_nan":
        assert torch.count_nonzero(error_sum) == torch.count_nonzero(weight_sum) == 0
    else:
        assert weight_sum.sum() > 0
        if errors == "zero":
            assert torch.count_nonzero(error_sum) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize(
    "pixel_error", [2.0, float("nan"), float("inf"), -float("inf")]
)
@pytest.mark.parametrize(
    "opacities,weights",
    [
        ([0.25, 0.5], [0.25, 0.375]),
        ([1.0, 1.0, 0.5], [0.99, 0.0, 0.0]),
        ([0.5 / 255, 1.0 / 255, 0.5], [0.0, 1.0 / 255, (1.0 - 1.0 / 255) * 0.5]),
    ],
)
def test_pixel_error_accumulation_matches_analytic_weights(
    pixel_error, opacities, weights
):
    gpu_device = torch.device("cuda:0")
    n = len(opacities)
    expected_weights = torch.tensor(weights)
    if torch.isnan(torch.tensor(pixel_error)):
        expected_weights.zero_()
        expected_error = torch.zeros(n)
    else:
        expected_error = torch.where(
            expected_weights > 0, expected_weights * pixel_error, 0
        )
    for device, accumulate in (
        ("cpu", accumulate_pixel_error_reference),
        (gpu_device, accumulate_pixel_error_to_gaussians),
    ):
        error_sum, weight_sum = accumulate(
            torch.zeros(n, 2, device=device),
            torch.tensor([[1.0, 0.0, 1.0]], device=device).repeat(n, 1),
            torch.tensor(opacities, device=device),
            torch.tensor([[pixel_error]], device=device),
            1,
            1,
            torch.tensor([0, n], dtype=torch.int32, device=device),
            torch.arange(n, dtype=torch.int32, device=device),
        )
        torch.testing.assert_close(
            error_sum.cpu(), expected_error, atol=1e-7, rtol=1e-6
        )
        torch.testing.assert_close(
            weight_sum.cpu(), expected_weights, atol=1e-7, rtol=1e-6
        )


# Surface normals


@pytest.fixture(params=["cpu", "cuda:0"])
def image_device(request):
    device = torch.device(request.param)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("No CUDA device")
    if device.type != "cpu":
        # Import only an existing extension; this suite never starts a build.
        pytest.importorskip("gsplat.csrc")
        if not hasattr(torch.ops.gsplat, "surface_normals"):
            pytest.skip("rebuild gsplat with wrapping image operators")
    return device


def ray_image(batch, height, width, scale=1.0):
    row, col = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    rays = torch.stack((col, row, row * 0, row * 0, row * 0, row * 0 + 1), -1).float()
    rays[..., :3] *= scale
    rays[..., 3:] *= scale
    return rays[None].expand(batch, -1, -1, -1).clone()


@pytest.mark.parametrize("batch,height,width", [(1, 5, 7), (2, 35, 37)])
@pytest.mark.parametrize("scale", [0.0, 1e-7, 1.0])
def test_surface_normals_values_and_depth_gradients(
    image_device, batch, height, width, scale
):
    generator = torch.Generator().manual_seed(92)
    rays = ray_image(batch, height, width, scale)
    # Noncontiguous depth and ray inputs, and NCHW-backed upstream gradients.
    storage = torch.rand(batch, height, width, 2, generator=generator)
    reference_depth = storage[..., 0].detach().requires_grad_()
    expected, expected_valid = ray_surface_normals(
        ray_points(rays, reference_depth), rays
    )
    weights = torch.randn(batch, 3, height, width, generator=generator).permute(
        0, 2, 3, 1
    )
    (expected_grad,) = torch.autograd.grad(expected, reference_depth, weights)
    depth = storage.to(image_device)[..., 0].detach().requires_grad_()
    ray_storage = torch.zeros(batch, height, width, 8, device=image_device)
    ray_storage[..., :6] = rays.to(image_device)
    actual, valid = surface_normals(depth, ray_storage[..., :6])
    (actual_grad,) = torch.autograd.grad(actual, depth, weights.to(image_device))
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(valid.cpu(), expected_valid)
    torch.testing.assert_close(actual_grad.cpu(), expected_grad, atol=2e-4, rtol=2e-4)


def test_surface_normals_invalid_depths(image_device):
    rays = ray_image(1, 5, 7)
    depth = torch.ones(1, 5, 7)
    depth[:, 2, 3] = float("nan")
    expected, expected_valid = ray_surface_normals(ray_points(rays, depth), rays)
    value = depth.to(image_device).requires_grad_()
    actual, valid = surface_normals(value, rays.to(image_device))
    torch.testing.assert_close(actual.cpu(), expected, equal_nan=True)
    torch.testing.assert_close(valid.cpu(), expected_valid)
    if image_device.type != "cpu":
        (gradient,) = torch.autograd.grad(actual.sum(), value)
        assert torch.isfinite(gradient).all()


# Normal stencil


def test_stencil_needs_all_five_pixels():
    alpha = torch.ones(5, 5)
    mask = normal_stencil_alpha_mask(alpha)
    expected = torch.zeros(5, 5, dtype=torch.bool)
    expected[1:-1, 1:-1] = True
    assert torch.equal(mask, expected)
    centre = (2, 2)
    for name, (row, col) in {
        "centre": (2, 2),
        "up": (1, 2),
        "down": (3, 2),
        "left": (2, 1),
        "right": (2, 3),
    }.items():
        dropped = alpha.clone()
        dropped[row, col] = 0.49
        assert not bool(normal_stencil_alpha_mask(dropped)[centre]), name
    diagonal = alpha.clone()
    diagonal[1, 1] = 0.0
    assert bool(normal_stencil_alpha_mask(diagonal)[centre])
    exact = alpha.clone()
    exact[1:4, 1:4] = 0.5
    assert bool(normal_stencil_alpha_mask(exact)[centre])
    assert not normal_stencil_alpha_mask(torch.ones(2, 9)).any()


def test_masked_targets_score_exactly_the_stencil():
    torch.manual_seed(0)
    alpha = torch.rand(6, 7)
    normals = torch.nn.functional.normalize(torch.randn(6, 7, 3), dim=-1)
    normals[3, 3] = 0.0
    masked, mask = mask_normals_to_alpha_stencil(normals, alpha)
    expected = normal_stencil_alpha_mask(alpha) & (normals.norm(dim=-1) > 0)
    assert torch.equal(mask, expected)
    assert torch.equal(masked[~mask], torch.zeros_like(masked[~mask]))
    assert torch.equal(masked[mask], normals[mask])
    _, error = oriented_normal_loss(torch.randn(6, 7, 3), masked, alpha)
    assert torch.equal(~torch.isnan(error), mask)


# Render storage layout


@pytest.mark.parametrize("channels", [1, 3])
def test_wrapping_render_preserves_pitched_storage_and_gradients(monkeypatch, channels):
    packed = torch.randn(5, 7, channels + 10, requires_grad=True)
    scalar_maps = (
        "depth",
        "mean_depth",
        "depth_variance",
        "median_ids",
        "last_ids",
        "contributors",
    )
    info = {name: packed[..., channels + 9] for name in scalar_maps}
    info.update(
        normal=packed[..., channels + 1 : channels + 4],
        axis_normal=packed[..., channels + 4 : channels + 7],
    )
    means2d = torch.zeros(1, 2)
    info["means2d"] = means2d
    monkeypatch.setattr(
        "gsplat.cuda._wrapper.rasterize_to_pixels_3dgs_median_depth",
        lambda *args: (
            packed[..., :channels],
            packed[..., channels + 8 : channels + 9],
            info,
        ),
    )
    rgb, alpha, info = wrapping_rasterization(
        torch.tensor([[0.0, 0.0, 2.0]]),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        torch.ones(1, 3),
        torch.ones(1),
        torch.ones(1, channels),
        7,
        5,
        viewmats=torch.eye(4),
        Ks=torch.eye(3),
    )
    assert rgb.shape == (1, 5, 7, channels)
    assert alpha.shape == (1, 5, 7, 1)
    for name in scalar_maps:
        assert info[name].shape == alpha.shape
    assert info["normal"].shape == info["axis_normal"].shape == (1, 5, 7, 3)
    assert info["means2d"] is means2d
    for field in (rgb, alpha, info["depth"], info["normal"]):
        assert field.ndim == 4 and field.shape[:3] == (1, 5, 7)
        assert field.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
        assert field.stride(2) == channels + 10
    # The loss adapter must retain a full-image batch stride for optimized copies.
    nchw = rgb.permute(0, 3, 1, 2)
    assert nchw.stride(0) >= 5 * nchw.stride(2)
    (rgb.sum() + info["depth"].sum()).backward()
    torch.testing.assert_close(
        packed.grad[..., :channels], torch.ones_like(packed[..., :channels])
    )
    torch.testing.assert_close(
        packed.grad[..., channels + 9], torch.ones_like(packed[..., channels + 9])
    )
