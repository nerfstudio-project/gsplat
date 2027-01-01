# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert RPC outputs and compute ray depths without scene-sized temporaries."""

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable


class RegisterRPCRenderParameters:
    base = "rpc_render_parameters"

    @staticmethod
    def setup_context(ctx, inputs, output):
        means, _pixels, _covariance, samples, *_ = inputs
        ctx.save_for_backward(means, samples)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(output[3])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_pixels, grad_covariance, grad_depths, _grad_valid):
        means, samples = ctx.saved_tensors
        if not ctx.needs_input_grad[1]:
            grad_pixels = None
        if not ctx.needs_input_grad[2]:
            grad_covariance = None
        grads = torch.ops.gsplat.rpc_render_parameters_bwd(
            means,
            samples,
            grad_pixels,
            grad_covariance,
            grad_depths,
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[3],
        )
        return (*grads, None, None, None)


def rpc_render_parameters(
    means: Tensor,
    pixels: Tensor,
    covariance: Tensor,
    samples: Tensor,
    geodetic: Tensor,
    height_range: tuple[float, float] | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return pixels, covariance, depth and validity in the means' dtype.

    Depth and height comparisons retain float64 precision. The validity mask
    is discrete; only depth, pixels and covariance contribute gradients.
    Samples retain their six interleaved channels through backward so slice
    gradients do not allocate full-scene buffers for origins and directions.
    """
    if means.device.type in ("cuda", "dgx", "privateuseone") and means.dtype in (
        torch.float32,
        torch.float64,
    ):
        from ._wrapper import _make_lazy_cuda_func

        height_min, height_max = (None, None) if height_range is None else height_range
        return _make_lazy_cuda_func("rpc_render_parameters")(
            means,
            pixels,
            covariance,
            samples,
            geodetic,
            height_min,
            height_max,
        )

    depths = ((means.double() - samples[..., :3]) * samples[..., 3:]).sum(dim=-1)
    valid = depths >= 0
    if height_range is not None:
        height = geodetic[..., 2]
        valid = valid & (height >= height_range[0]) & (height <= height_range[1])
    return tuple(
        value.to(dtype=means.dtype) for value in (pixels, covariance, depths, valid)
    )
