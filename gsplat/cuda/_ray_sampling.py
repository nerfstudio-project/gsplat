# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gaussian-partitioned sampling of immutable NHWC satellite ray textures."""

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.autograd.function import once_differentiable


class RegisterSampleRays:
    base = "sample_rays"

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.set_materialize_grads(False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_samples):
        if grad_samples is None or not ctx.needs_input_grad[1]:
            return None, None
        return None, torch.ops.gsplat.sample_rays_bwd(
            *ctx.saved_tensors, grad_samples.contiguous()
        )


def sample_rays(rays: Tensor, pixels: Tensor) -> Tensor:
    """Sample fixed ``[B,H,W,6]`` float32 rays at ``[B,N,2]`` pixel coordinates.

    Returns float64 ``[B,N,6]`` origins and unit directions. Bilinear sampling
    matches the satellite renderer's float32, border-padded, align-corners
    grid sample, followed by float64 direction normalization (eps=1e-12).
    Pixels may be float32 or float64; first-order gradients are provided for
    pixels only. Ray textures are immutable and must not require gradients.

    CUDA and PrivateUse1 fuse grid construction, six-channel sampling, and
    normalization. Both passes partition complete queries, keeping all six
    channels on the same GPU. Pitched NHWC textures need no image copy.
    CPU uses the general NCHW grid-sample interface as a reference.
    """
    if rays.ndim != 4 or rays.shape[-1] != 6 or min(rays.shape[1:3]) < 2:
        raise ValueError("rays must have shape [B,H,W,6], with H and W >= 2")
    if pixels.ndim != 3 or pixels.shape[0] != rays.shape[0] or pixels.shape[-1] != 2:
        raise ValueError("pixels must have shape [B,N,2] matching the ray batch")
    if rays.dtype != torch.float32 or pixels.dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise ValueError("rays must be float32 and pixels float32 or float64")
    if rays.device != pixels.device:
        raise ValueError("rays and pixels must be on the same device")
    if rays.requires_grad:
        raise ValueError("sample_rays requires fixed ray textures")
    if rays.stride(-1) != 1:
        raise ValueError("rays must have interleaved NHWC channels")
    if rays.device.type == "cpu":
        height, width = rays.shape[1:3]
        scale = pixels.new_tensor([2.0 / (width - 1), 2.0 / (height - 1)])
        grid = (pixels * scale - 1).float().unsqueeze(1)
        samples = (
            F.grid_sample(
                rays.permute(0, 3, 1, 2),
                grid,
                align_corners=True,
                padding_mode="border",
            )
            .squeeze(2)
            .transpose(1, 2)
            .double()
        )
        return torch.cat(
            (samples[..., :3], F.normalize(samples[..., 3:], dim=-1)), dim=-1
        )
    from ._wrapper import _make_lazy_cuda_func

    return _make_lazy_cuda_func("sample_rays")(rays, pixels.contiguous())
