# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gaussian-partitioned shortest-axis normals and quaternion gradients."""

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.autograd.function import once_differentiable


class RegisterShortestAxisNormals:
    base = "shortest_axis_normals"

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.set_materialize_grads(False)
        # Axis selection is discrete: scales alone do not make this operation
        # differentiable, just as with the reference argmin/gather expression.
        if not inputs[0].requires_grad:
            ctx.mark_non_differentiable(output)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_normals):
        if grad_normals is None or not ctx.needs_input_grad[0]:
            return None, None
        return (
            torch.ops.gsplat.shortest_axis_normals_bwd(
                *ctx.saved_tensors, grad_normals
            ),
            None,
        )


def shortest_axis_normals(quats: Tensor, scales: Tensor) -> Tensor:
    """Unit RaDe-GS normal along each Gaussian's shortest axis.

    ``quats`` are ``[N,4]`` wxyz quaternions and ``scales`` are ``[N,3]``
    linear axis lengths. The sign is chosen later, when a view direction
    is known. Axis selection has no scale gradient.

    CUDA/DGX float32 and float64 inputs use one thread per Gaussian, with
    matching row partitions in forward and first-order backward. Strided
    inputs and upstream gradients are consumed directly without a scatter
    backward. Other inputs retain the PyTorch path.
    """
    if (
        quats.device.type in ("cuda", "dgx", "privateuseone")
        and quats.dtype in (torch.float32, torch.float64)
        and scales.dtype == quats.dtype
    ):
        from ._wrapper import _make_lazy_cuda_func

        return _make_lazy_cuda_func("shortest_axis_normals")(quats, scales)

    from gsplat.utils import normalized_quat_to_rotmat

    rotation = normalized_quat_to_rotmat(F.normalize(quats, dim=-1))
    smallest = scales.argmin(dim=-1)
    axes = rotation.gather(2, smallest[:, None, None].expand(-1, 3, 1)).squeeze(-1)
    return F.normalize(axes, dim=-1)
