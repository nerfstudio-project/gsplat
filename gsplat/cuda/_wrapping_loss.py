# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Autograd and public API for the fused Gaussian Wrapping image-space loss."""

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable


def stage_image_for_rendering(
    image: Tensor, device: torch.device | str, *, channels_last: bool = False
) -> Tensor:
    """Stage an image batch with the row ownership used by rendering and image losses.

    ``image`` must be nonempty, contiguous storage without gradients, either on
    the CPU or the destination GPU backend:
    ``[B,C,H,W]`` by default, or ``[B,H,W,C]`` with ``channels_last=True``.
    Shape and dtype are preserved; this does not normalize pixels or convert
    between image layouts. ``device`` must be CUDA or PrivateUse1
    (``"dgx"`` after importing ``torch_dgx``).

    CUDA uses a regular blocking upload, or reuses an image already on that
    CUDA device. DGX balances full-width rows of 16x16 tiles across GPUs and
    copies on each GPU's current CUDA stream. It joins the streams so fused loss
    can read neighboring halo rows. A DGX source is repartitioned directly on
    the GPUs without staging on the CPU. For CPU-to-DGX copies, use pinned CPU
    storage and keep ``image`` alive and unchanged until the copies finish.
    Synchronize the current CUDA stream before reusing the source buffer.

    Requires a build with ``GSPLAT_BUILD_LOSSES`` enabled. For uint8 RGB
    targets, pass ``normalize_target=True`` to :func:`fused_wrapping_loss`.
    """
    from ._wrapper import _make_lazy_cuda_func

    shape = image.shape
    if channels_last:
        if image.ndim != 4:
            raise ValueError("channels_last images must be [B,H,W,C]")
        # The existing upload copies complete rows. Treat each interleaved row
        # as a single plane of W*C elements without transposing its storage.
        image = image.view(shape[0], 1, shape[1], shape[2] * shape[3])
    uploaded = _make_lazy_cuda_func("stage_image_for_rendering")(
        image, torch.device(device)
    )
    return uploaded.view(shape) if channels_last else uploaded


class RegisterFusedWrappingLoss:
    base = "fused_wrapping_loss"

    @staticmethod
    def setup_context(ctx, inputs, output):
        if inputs[1].requires_grad:
            raise ValueError(
                "fused_wrapping_loss does not support RGB target gradients"
            )
        _loss, pixel_error, dmu, dsigma, dcross, stats = output
        ctx.save_for_backward(*inputs[:6], stats, dmu, dsigma, dcross, inputs[14])
        ctx.parameters = inputs[6:13]
        ctx.axis_weight = inputs[15]
        # Error maps serve density control; only the aggregate loss is differentiable.
        ctx.mark_non_differentiable(pixel_error, dmu, dsigma, dcross, stats)
        ctx.set_materialize_grads(False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss, *_unused):
        if grad_loss is None:
            return (None,) * 16
        (
            rgb_grad,
            variance_grad,
            normal_grad,
            target_normal_grad,
            axis_normal_grad,
        ) = torch.ops.gsplat.fused_wrapping_loss_bwd(
            *ctx.saved_tensors[:10],
            grad_loss,
            *ctx.parameters,
            compute_grad_rgb=ctx.needs_input_grad[0],
            compute_grad_variance=ctx.needs_input_grad[2],
            compute_grad_normals=ctx.needs_input_grad[3],
            compute_grad_target_normals=ctx.needs_input_grad[4],
            axis_normals=ctx.saved_tensors[10],
            axis_weight=ctx.axis_weight,
            # PyTorch omits trailing schema-default arguments from
            # needs_input_grad, so axis_normals may be absent when it is None.
            compute_grad_axis_normals=(
                len(ctx.needs_input_grad) > 14 and ctx.needs_input_grad[14]
            ),
        )
        return (
            rgb_grad,
            None,
            variance_grad,
            normal_grad,
            target_normal_grad,
            None,
            *([None] * 8),
            axis_normal_grad,
            None,
        )


def fused_wrapping_loss(
    rgb: Tensor,
    target_rgb: Tensor,
    depth_variance: Tensor,
    normals: Tensor,
    target_normals: Tensor,
    alpha: Tensor,
    *,
    l1_weight: float = 0.8,
    ssim_weight: float = 0.2,
    distortion_weight: float = 1e-4,
    normal_weight: float = 0.05,
    min_alpha: float = 0.5,
    strict_normal_stencil_alpha: bool = True,
    normalize_target: bool = False,
    return_pixel_error: bool = False,
    axis_normals: Tensor | None = None,
    axis_weight: float = 0.0,
) -> Tensor | tuple[Tensor, Tensor]:
    """Fused photometric, depth-distortion, and normal-alignment losses for Gaussian Wrapping.

    Combines L1 + (1 - SSIM) + depth variance + oriented-normal alignment,
    optionally adding shortest-axis normal alignment (L_DN).

    ``rgb`` and ``target_rgb`` have shape ``[B,C,H,W]``, normal maps
    ``[B,3,H,W]``, and ``depth_variance`` and ``alpha`` ``[B,H,W]``.
    Inputs share one CUDA or PrivateUse1 device and use float32, except
    ``target_rgb`` may also be uint8. Noncontiguous inputs are copied.
    ``normalize_target`` divides RGB targets by 255 inside the kernel.
    Use :func:`stage_image_for_rendering` to upload CPU targets with matching DGX
    tile-row ownership.

    The five weights are independent. L1 and SSIM are averaged over all
    image elements; SSIM uses the 11x11 sigma-1.5 Gaussian window and zero
    (same) padding. Distortion is the mean variance where alpha >=
    ``min_alpha``. Normal loss is mean ``1 - normalize(normals) dot
    target_normals`` where alpha passes and target normals are nonzero.
    Target normals should already be unit vectors. Strict stencil masking
    additionally requires the four adjacent alpha values to pass and
    excludes borders. Empty geometry masks contribute zero. Batched means
    are over all valid pixels, not an average of per-image means.

    ``axis_normals``, when supplied, is another ``[B,3,H,W]`` rendered normal
    map. Its alignment loss uses the same target and mask as the oriented
    normal loss, weighted by ``axis_weight``. A positive axis weight requires
    this map. The default zero weight preserves the four-term loss.

    First-order gradients are provided for RGB predictions, variance,
    rendered normals, axis normals, and target normals, allocating only requested
    gradients. Target-normal gradients include both alignment terms.
    In particular, do not detach depth-derived target normals: their gradients
    propagate back to depth.
    Alpha only determines discrete masks, and RGB targets are fixed.
    Optional ``pixel_error`` is only the unweighted oriented-normal error ``[B,H,W]``
    (NaN on masked pixels), detached for density-control use.

    PrivateUse1 uses balanced full-width rows of 16x16 tiles, local reductions,
    and an NCCL reduction of sums and valid counts. Each GPU writes only
    its owned output pixels; SSIM reads the five-pixel halo. All CUDA
    streams and temporary device-local allocations are managed internally.
    This operator requires a build with ``GSPLAT_BUILD_LOSSES`` enabled.
    """
    if torch.is_grad_enabled() and target_rgb.requires_grad:
        raise ValueError("fused_wrapping_loss does not support RGB target gradients")
    from ._wrapper import _make_lazy_cuda_func

    loss, pixel_error, *_saved = _make_lazy_cuda_func("fused_wrapping_loss")(
        *(
            t.contiguous()
            for t in (rgb, target_rgb, depth_variance, normals, target_normals, alpha)
        ),
        l1_weight,
        ssim_weight,
        distortion_weight,
        normal_weight,
        min_alpha,
        strict_normal_stencil_alpha,
        normalize_target,
        return_pixel_error,
        axis_normals.contiguous() if axis_normals is not None else None,
        axis_weight,
    )
    return (loss, pixel_error) if return_pixel_error else loss
