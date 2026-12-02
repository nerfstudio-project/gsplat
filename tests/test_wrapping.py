# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Median-depth rendering, surface normals, layout, and pixel-error contracts."""

import pytest
import torch

from gsplat.cuda._wrapping_images import surface_normals
from gsplat.rpc import ray_points, ray_surface_normals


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
