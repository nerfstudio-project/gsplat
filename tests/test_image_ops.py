# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image staging and ray sampling, with independent operator availability checks."""

import math

import pytest
import torch
import torch.nn.functional as F

from gsplat import sample_rays, stage_image_for_rendering


# Image staging


@pytest.fixture
def staging_device():
    pytest.importorskip("gsplat.csrc")
    if not hasattr(torch.ops.gsplat, "stage_image_for_rendering"):
        pytest.skip("compiled image staging is required")
    return torch.device("cuda:0")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize(
    "source_device,shape,dtype,pinned,channels_last",
    [
        (False, shape, dtype, pinned, False)
        for shape in [(1, 1, 17, 19), (2, 3, 35, 37)]
        for dtype in [torch.float32, torch.uint8]
        for pinned in [False, True]
    ]
    + [
        (True, shape, torch.float32, False, channels_last)
        for shape in [(1, 6, 17, 19), (2, 6, 35, 37)]
        for channels_last in [False, True]
    ],
)
def test_stage_image_for_rendering_preserves_image(
    staging_device, source_device, shape, dtype, pinned, channels_last
):
    if source_device:
        image = torch.arange(math.prod(shape), dtype=dtype).reshape(shape)
        if channels_last:
            image = image.permute(0, 2, 3, 1).contiguous()
        source = image.to(staging_device) + 0.5
        expected = image + 0.5
    else:
        generator = torch.Generator().manual_seed(17)
        if dtype == torch.uint8:
            image = torch.randint(0, 256, shape, dtype=dtype, generator=generator)
        else:
            image = torch.rand(shape, dtype=dtype, generator=generator)
        source = image.pin_memory() if pinned else image
        expected = image
    actual = stage_image_for_rendering(
        source, staging_device, channels_last=channels_last
    )
    assert actual.device == staging_device
    assert actual.shape == source.shape
    assert actual.is_contiguous()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


# Ray sampling


def _sample_rays_reference(rays, pixels):
    height, width = rays.shape[1:3]
    scale = pixels.new_tensor([2.0 / (width - 1), 2.0 / (height - 1)])
    grid = (pixels * scale - 1).float()[:, None]
    values = (
        F.grid_sample(
            rays.permute(0, 3, 1, 2), grid, align_corners=True, padding_mode="border"
        )[:, :, 0]
        .transpose(1, 2)
        .double()
    )
    return torch.cat((values[..., :3], F.normalize(values[..., 3:], dim=-1)), -1)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batch,count", [(1, 0), (1, 1), (2, 37)])
def test_sample_rays_matches_grid_sample_and_coordinate_gradients(
    device, dtype, batch, count
):
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("No CUDA device")
    generator = torch.Generator().manual_seed(45)
    # A pitched six-channel slice, as well as noncontiguous coordinate inputs.
    storage = torch.randn(batch, 9, 11, 13, generator=generator)
    storage[..., 7] += 3.0
    coords = torch.rand(batch, count, 4, generator=generator, dtype=dtype) * 12 - 2
    if count > 1:
        coords[:, :4, ::2] = coords.new_tensor([[0, 0], [10, 8], [-2, 4], [4, 12]])
    ref_pixels = coords[..., ::2].detach().requires_grad_()
    expected = _sample_rays_reference(storage[..., 2:8], ref_pixels)
    weights = torch.randn(batch, count, 6, generator=generator, dtype=torch.float64)
    expected_grad = torch.autograd.grad((expected * weights).sum(), ref_pixels)[0]

    rays = storage.to(device)[..., 2:8]
    pixels = coords.to(device)[..., ::2].detach().requires_grad_()
    actual = sample_rays(rays, pixels)
    grad = torch.autograd.grad((actual * weights.to(device)).sum(), pixels)[0]
    actual_cpu, grad_cpu = actual.detach().cpu(), grad.cpu()
    assert actual.shape == (batch, count, 6)
    assert actual.dtype == torch.float64
    assert actual.is_contiguous()
    torch.testing.assert_close(actual_cpu, expected.detach(), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(grad_cpu, expected_grad, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("direction_scale", [0.0, 1e-14, 1.0])
def test_sample_rays_border_gradients_and_small_directions(device, direction_scale):
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("No CUDA device")
    rows, cols = torch.meshgrid(torch.arange(5), torch.arange(7), indexing="ij")
    rays = torch.stack(
        (cols, rows, cols + rows, cols * 0, rows * 0, cols * 0), -1
    ).float()[None]
    rays[..., 3] = cols * direction_scale
    rays[..., 4] = direction_scale
    coords = torch.tensor(
        [[[2.3, 1.7], [-1, 2], [3, 8], [0, 0], [6, 4]]], dtype=torch.float64
    )
    ref_pixels = coords.clone().requires_grad_()
    expected = _sample_rays_reference(rays, ref_pixels)
    expected_grad = torch.autograd.grad(expected.sum(), ref_pixels)[0]
    pixels = coords.to(device).requires_grad_()
    actual = sample_rays(rays.to(device), pixels)
    grad = torch.autograd.grad(actual.sum(), pixels)[0]
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(grad.cpu(), expected_grad, rtol=2e-5, atol=2e-6)


def test_sample_rays_rejects_trainable_textures():
    rays = torch.zeros(1, 3, 4, 6, requires_grad=True)
    with pytest.raises(ValueError, match="fixed ray textures"):
        sample_rays(rays, torch.zeros(1, 2, 2))


def test_sample_rays_rejects_planar_storage_disguised_as_nhwc():
    rays = torch.zeros(1, 6, 3, 4).permute(0, 2, 3, 1)
    with pytest.raises(ValueError, match="interleaved NHWC"):
        sample_rays(rays, torch.zeros(1, 2, 2))


# NHWC staging


def ray_image(batch, height, width, scale=1.0):
    row, col = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    rays = torch.stack((col, row, row * 0, row * 0, row * 0, row * 0 + 1), -1).float()
    rays[..., :3] *= scale
    rays[..., 3:] *= scale
    return rays[None].expand(batch, -1, -1, -1).clone()


def test_nhwc_upload_preserves_layout_and_rows(monkeypatch):
    from gsplat.cuda import _wrapper

    image = torch.arange(2 * 35 * 37 * 6, dtype=torch.float32).reshape(2, 35, 37, 6)

    def upload(source, device):
        assert source.shape == (2, 1, 35, 37 * 6)
        assert source.data_ptr() == image.data_ptr()
        return source.clone()

    monkeypatch.setattr(_wrapper, "_make_lazy_cuda_func", lambda name: upload)
    actual = stage_image_for_rendering(image, "cuda", channels_last=True)
    torch.testing.assert_close(actual, image)
    assert actual.is_contiguous()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_nhwc_ray_upload():
    gpu_device = torch.device("cuda:0")
    pytest.importorskip("gsplat.csrc")
    image = ray_image(2, 35, 37).pin_memory()
    actual = stage_image_for_rendering(image, gpu_device, channels_last=True)
    torch.testing.assert_close(actual.cpu(), image)
    assert actual.is_contiguous()
