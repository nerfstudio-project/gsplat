# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused wrapping rasterizer autograd and depth-derived surface normals."""

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable




class RegisterSurfaceNormals:
    base = "surface_normals"

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.mark_non_differentiable(output[1])
        ctx.set_materialize_grads(False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_normals, _grad_valid):
        if grad_normals is None or not ctx.needs_input_grad[0]:
            return None, None
        return (
            torch.ops.gsplat.surface_normals_bwd(*ctx.saved_tensors, grad_normals),
            None,
        )


def surface_normals(depth: Tensor, rays: Tensor) -> tuple[Tensor, Tensor]:
    """Depth-derived NHWC normals, with fixed rays and differentiable depth.

    CUDA/DGX float32 images use tiled finite differences and a two-pass
    gather backward. Each GPU writes only its own pixels; neighboring rows
    are read after joining producer streams. Other inputs use the PyTorch
    implementation, including trainable rays and float64 reference inputs.
    """
    if (
        depth.device.type in ("cuda", "dgx", "privateuseone")
        and depth.dtype == rays.dtype == torch.float32
        and not rays.requires_grad
    ):
        from ._wrapper import _make_lazy_cuda_func

        height, width = depth.shape[-2:]
        normals, valid = _make_lazy_cuda_func("surface_normals")(
            depth.reshape(-1, height, width), rays.reshape(-1, height, width, 6)
        )
        return normals.reshape(*depth.shape, 3), valid.reshape(depth.shape)
    from gsplat.rpc import ray_points, ray_surface_normals

    return ray_surface_normals(ray_points(rays, depth), rays)
