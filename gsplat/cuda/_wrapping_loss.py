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
