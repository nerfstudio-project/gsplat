# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused differentiable RPC projection and covariance propagation."""

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable


class RegisterRPCProjection:
    base = "rpc_projection"

    @staticmethod
    def setup_context(ctx, inputs, output):
        means, covariance, camera, origin, _blur = inputs
        ctx.save_for_backward(means, covariance, camera, origin, output[2])
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(output[3])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_pixels, grad_covariance, grad_geodetic, _grad_status):
        if not any(ctx.needs_input_grad[:4]):
            return None, None, None, None, None
        gradients = torch.ops.gsplat.rpc_projection_bwd(
            *ctx.saved_tensors,
            *(
                None if grad is None else grad.contiguous()
                for grad in (grad_pixels, grad_covariance, grad_geodetic)
            ),
            ctx.needs_input_grad[2],
            ctx.needs_input_grad[3],
        )
        return (*gradients, None)


def rpc_projection(
    means: Tensor, covariance: Tensor, rpc, origin: Tensor, blur_variance: float
):
    """Return float64 pixels, 2D covariance, and geodetic coordinates on CUDA/DGX.

    One forward and one backward kernel per GPU own complete Gaussian rows.
    Means and covariance must be float32, and their gradients are float32.
    Projection arithmetic, camera/origin data, and outputs are float64.
    The backward includes RPC second derivatives for position gradients through
    the projected covariance, and matches the reference geodetic custom VJP.
    Camera and origin gradients are reduced across Gaussian rows and GPUs only
    when requested; fixed-camera training skips that work.
    """
    from ._wrapper import _make_lazy_cuda_func

    # Pack on the camera's source device, then transfer one small buffer. No
    # persistent cache: adjusted cameras are read afresh on every invocation.
    names = (
        "lon_off",
        "lat_off",
        "alt_off",
        "lon_scale",
        "lat_scale",
        "alt_scale",
        "samp_num",
        "samp_den",
        "line_num",
        "line_den",
        "samp_scale",
        "line_scale",
        "samp_off",
        "line_off",
    )
    camera = torch.cat([getattr(rpc, name).reshape(-1) for name in names]).to(
        device=means.device, dtype=torch.float64
    )
    pixels, projected, geodetic, status = _make_lazy_cuda_func("rpc_projection")(
        means.contiguous(),
        covariance.contiguous(),
        camera,
        origin.to(device=means.device, dtype=torch.float64).contiguous(),
        blur_variance,
    )
    # Preserve the reference's domain errors. One device reduction replaces the
    # separate pole/denominator checks (and the second height-bank conversion).
    if (status != 0).any():
        if (status == 1).any():
            raise ValueError("Longitude is singular at the poles")
        raise ValueError("RPC denominator is too close to zero")
    return pixels, projected, geodetic
