# SPDX-FileCopyrightText: Copyright 2024-2026 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import struct
from typing import Optional, Tuple

import math
import torch
import torch.nn.functional as F
from torch import Tensor
from typing_extensions import Literal, assert_never

from ._math import (
    _safe_normalize,
    _rotmat_to_quat,
    _quat_inverse,
    _quat_rotate,
    _quat_to_rotmat,
    _quat_multiply,
    _quat_slerp,
    _quat_scale_to_preci_half,
    _quat_scale_to_matrix,
    _quat_scale_to_covar_preci,
)
from ._wrapper import CameraModel, RollingShutterType
from ._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    MIN_COMPENSATION,
    TRANSMITTANCE_THRESHOLD,
)
from ._median_depth import _inverse_cov2d, _median_depth_tile_inputs


def _bits_for_count(count: int) -> int:
    """Bits to index ``count`` items as 0..count-1 (0 when count <= 1).

    Mirrors ``gsplat::bits_for_count`` (MathUtils.h) so the (image, tile) id is
    packed/unpacked with the same field widths as the CUDA kernels. ``count -
    1`` matters for power-of-two counts: ``int.bit_length()`` over-counts them
    (8 -> 4 bits instead of 3).
    """
    return (count - 1).bit_length() if count > 1 else 0


def _persp_proj(
    means: Tensor,  # [..., C, N, 3]
    covars: Tensor,  # [..., C, N, 3, 3]
    Ks: Tensor,  # [..., C, 3, 3]
    width: int,
    height: int,
) -> Tuple[Tensor, Tensor]:
    """PyTorch implementation of perspective projection for 3D Gaussians.

    Args:
        means: Gaussian means in camera coordinate system. [..., C, N, 3].
        covars: Gaussian covariances in camera coordinate system. [..., C, N, 3, 3].
        Ks: Camera intrinsics. [..., C, 3, 3].
        width: Image width.
        height: Image height.

    Returns:
        A tuple:

        - **means2d**: Projected means. [..., C, N, 2].
        - **cov2d**: Projected covariances. [..., C, N, 2, 2].
    """
    batch_dims = means.shape[:-3]
    C, N = means.shape[-3:-1]
    assert means.shape == batch_dims + (C, N, 3), means.shape
    assert covars.shape == batch_dims + (C, N, 3, 3), covars.shape
    assert Ks.shape == batch_dims + (C, 3, 3), Ks.shape

    tx, ty, tz = torch.unbind(means, dim=-1)  # [..., C, N]
    tz2 = tz**2  # [..., C, N]

    fx = Ks[..., 0, 0, None]  # [..., C, 1]
    fy = Ks[..., 1, 1, None]  # [..., C, 1]
    cx = Ks[..., 0, 2, None]  # [..., C, 1]
    cy = Ks[..., 1, 2, None]  # [..., C, 1]
    tan_fovx = 0.5 * width / fx  # [..., C, 1]
    tan_fovy = 0.5 * height / fy  # [..., C, 1]

    lim_x_pos = (width - cx) / fx + 0.3 * tan_fovx
    lim_x_neg = cx / fx + 0.3 * tan_fovx
    lim_y_pos = (height - cy) / fy + 0.3 * tan_fovy
    lim_y_neg = cy / fy + 0.3 * tan_fovy
    tx = tz * torch.clamp(tx / tz, min=-lim_x_neg, max=lim_x_pos)
    ty = tz * torch.clamp(ty / tz, min=-lim_y_neg, max=lim_y_pos)

    O = torch.zeros(batch_dims + (C, N), device=means.device, dtype=means.dtype)
    J = torch.stack(
        [fx / tz, O, -fx * tx / tz2, O, fy / tz, -fy * ty / tz2], dim=-1
    ).reshape(batch_dims + (C, N, 2, 3))

    cov2d = torch.einsum("...ij,...jk,...kl->...il", J, covars, J.transpose(-1, -2))
    means2d = torch.einsum(
        "...ij,...nj->...ni", Ks[..., :2, :3], means
    )  # [..., C, N, 2]
    means2d = means2d / tz[..., None]  # [..., C, N, 2]
    return means2d, cov2d  # [..., C, N, 2], [..., C, N, 2, 2]


def _fisheye_proj(
    means: Tensor,  # [..., C, N, 3]
    covars: Tensor,  # [..., C, N, 3, 3]
    Ks: Tensor,  # [..., C, 3, 3]
    width: int,
    height: int,
) -> Tuple[Tensor, Tensor]:
    """PyTorch implementation of fisheye projection for 3D Gaussians.

    Args:
        means: Gaussian means in camera coordinate system. [..., C, N, 3].
        covars: Gaussian covariances in camera coordinate system. [..., C, N, 3, 3].
        Ks: Camera intrinsics. [..., C, 3, 3].
        width: Image width.
        height: Image height.

    Returns:
        A tuple:

        - **means2d**: Projected means. [..., C, N, 2].
        - **cov2d**: Projected covariances. [..., C, N, 2, 2].
    """
    batch_dims = means.shape[:-3]
    C, N = means.shape[-3:-1]
    assert means.shape == batch_dims + (C, N, 3), means.shape
    assert covars.shape == batch_dims + (C, N, 3, 3), covars.shape
    assert Ks.shape == batch_dims + (C, 3, 3), Ks.shape

    x, y, z = torch.unbind(means, dim=-1)  # [..., C, N]

    fx = Ks[..., 0, 0, None]  # [..., C, 1]
    fy = Ks[..., 1, 1, None]  # [..., C, 1]
    cx = Ks[..., 0, 2, None]  # [..., C, 1]
    cy = Ks[..., 1, 2, None]  # [..., C, 1]

    eps = 0.0000001
    xy_len = (x**2 + y**2) ** 0.5 + eps
    theta = torch.atan2(xy_len, z + eps)
    means2d = torch.stack(
        [
            x * fx * theta / xy_len + cx,
            y * fy * theta / xy_len + cy,
        ],
        dim=-1,
    )  # [..., C, N, 2]

    x2 = x * x + eps
    y2 = y * y
    xy = x * y
    x2y2 = x2 + y2
    x2y2z2_inv = 1.0 / (x2y2 + z * z)
    b = torch.atan2(xy_len, z) / xy_len / x2y2
    a = z * x2y2z2_inv / (x2y2)
    J = torch.stack(
        [
            fx * (x2 * a + y2 * b),
            fx * xy * (a - b),
            -fx * x * x2y2z2_inv,
            fy * xy * (a - b),
            fy * (y2 * a + x2 * b),
            -fy * y * x2y2z2_inv,
        ],
        dim=-1,
    ).reshape(batch_dims + (C, N, 2, 3))

    cov2d = torch.einsum("...ij,...jk,...kl->...il", J, covars, J.transpose(-1, -2))
    return means2d, cov2d  # [..., C, N, 2], [..., C, N, 2, 2]


def _ortho_proj(
    means: Tensor,  # [..., C, N, 3]
    covars: Tensor,  # [..., C, N, 3, 3]
    Ks: Tensor,  # [..., C, 3, 3]
    width: int,
    height: int,
) -> Tuple[Tensor, Tensor]:
    """PyTorch implementation of orthographic projection for 3D Gaussians.

    Args:
        means: Gaussian means in camera coordinate system. [..., C, N, 3].
        covars: Gaussian covariances in camera coordinate system. [..., C, N, 3, 3].
        Ks: Camera intrinsics. [..., C, 3, 3].
        width: Image width.
        height: Image height.

    Returns:
        A tuple:

        - **means2d**: Projected means. [..., C, N, 2].
        - **cov2d**: Projected covariances. [..., C, N, 2, 2].
    """
    batch_dims = means.shape[:-3]
    C, N = means.shape[-3:-1]
    assert means.shape == batch_dims + (C, N, 3), means.shape
    assert covars.shape == batch_dims + (C, N, 3, 3), covars.shape
    assert Ks.shape == batch_dims + (C, 3, 3), Ks.shape

    fx = Ks[..., 0, 0, None]  # [..., C, 1]
    fy = Ks[..., 1, 1, None]  # [..., C, 1]

    O = torch.zeros(batch_dims + (C, 1), device=means.device, dtype=means.dtype)
    J = (
        torch.stack([fx, O, O, O, fy, O], dim=-1)
        .reshape(batch_dims + (C, 1, 2, 3))
        .repeat([1] * len(batch_dims) + [1, N, 1, 1])
    )

    cov2d = torch.einsum("...ij,...jk,...kl->...il", J, covars, J.transpose(-1, -2))
    means2d = (
        means[..., :2] * Ks[..., None, [0, 1], [0, 1]] + Ks[..., None, [0, 1], [2, 2]]
    )  # [..., C, N, 2]
    return means2d, cov2d  # [..., C, N, 2], [..., C, N, 2, 2]


def _world_to_cam(
    means: Tensor,  # [..., N, 3]
    covars: Tensor,  # [..., N, 3, 3]
    viewmats: Tensor,  # [..., C, 4, 4]
) -> Tuple[Tensor, Tensor]:
    """PyTorch implementation of world to camera transformation on Gaussians.

    Args:
        means: Gaussian means in world coordinate system. [..., N, 3].
        covars: Gaussian covariances in world coordinate system. [..., N, 3, 3].
        viewmats: world to camera transformation matrices. [..., C, 4, 4].

    Returns:
        A tuple:

        - **means_c**: Gaussian means in camera coordinate system. [..., C, N, 3].
        - **covars_c**: Gaussian covariances in camera coordinate system. [..., C, N, 3, 3].
    """
    batch_dims = means.shape[:-2]
    N = means.shape[-2]
    C = viewmats.shape[-3]
    assert means.shape == batch_dims + (N, 3), means.shape
    assert covars.shape == batch_dims + (N, 3, 3), covars.shape
    assert viewmats.shape == batch_dims + (C, 4, 4), viewmats.shape

    R = viewmats[..., :3, :3]  # [..., C, 3, 3]
    t = viewmats[..., :3, 3]  # [..., C, 3]
    means_c = (
        torch.einsum("...cij,...nj->...cni", R, means) + t[..., None, :]
    )  # [..., C, N, 3]
    R_expanded = R[..., :, None, :, :]  # [..., C, 1, 3, 3]
    covars_c = (
        R_expanded @ covars[..., None, :, :, :] @ R_expanded.transpose(-1, -2)
    )  # [..., C, N, 3, 3]
    return means_c, covars_c


def _fully_fused_projection(
    means: Tensor,  # [..., N, 3]
    covars: Tensor,  # [..., N, 3, 3]
    viewmats: Tensor,  # [..., C, 4, 4]
    Ks: Tensor,  # [..., C, 3, 3]
    width: int,
    height: int,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    calc_compensations: bool = False,
    camera_model: CameraModel = "pinhole",
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
    """PyTorch implementation of `gsplat.cuda._wrapper.fully_fused_projection()`

    .. note::

        This is a minimal implementation of fully fused version, which has more
        arguments. Not all arguments are supported.
    """
    batch_dims = means.shape[:-2]
    N = means.shape[-2]
    C = viewmats.shape[-3]
    assert means.shape == batch_dims + (N, 3), means.shape
    assert covars.shape == batch_dims + (N, 3, 3), covars.shape
    assert viewmats.shape == batch_dims + (C, 4, 4), viewmats.shape
    assert Ks.shape == batch_dims + (C, 3, 3), Ks.shape

    assert (
        camera_model != "ftheta"
    ), "ftheta camera is only supported via UT, please set with_ut=True in the rasterization()"

    means_c, covars_c = _world_to_cam(means, covars, viewmats)

    if camera_model == "ortho":
        means2d, covars2d = _ortho_proj(means_c, covars_c, Ks, width, height)
    elif camera_model == "fisheye":
        means2d, covars2d = _fisheye_proj(means_c, covars_c, Ks, width, height)
    elif camera_model == "pinhole":
        means2d, covars2d = _persp_proj(means_c, covars_c, Ks, width, height)
    else:
        assert_never(camera_model)

    det_orig = (
        covars2d[..., 0, 0] * covars2d[..., 1, 1]
        - covars2d[..., 0, 1] * covars2d[..., 1, 0]
    )
    covars2d = covars2d + torch.eye(2, device=means.device, dtype=means.dtype) * eps2d

    det = (
        covars2d[..., 0, 0] * covars2d[..., 1, 1]
        - covars2d[..., 0, 1] * covars2d[..., 1, 0]
    )
    det = det.clamp(min=1e-10)

    if calc_compensations:
        compensations = torch.sqrt(
            torch.clamp(det_orig / det, min=MIN_COMPENSATION * MIN_COMPENSATION)
        )
    else:
        compensations = None

    conics = torch.stack(
        [
            covars2d[..., 1, 1] / det,
            -(covars2d[..., 0, 1] + covars2d[..., 1, 0]) / 2.0 / det,
            covars2d[..., 0, 0] / det,
        ],
        dim=-1,
    )  # [..., C, N, 3]

    depths = means_c[..., 2]  # [..., C, N]

    radius_x = torch.ceil(3.33 * torch.sqrt(covars2d[..., 0, 0]))
    radius_y = torch.ceil(3.33 * torch.sqrt(covars2d[..., 1, 1]))

    radius = torch.stack([radius_x, radius_y], dim=-1)  # [..., C, N, 2]

    valid = (depths > near_plane) & (depths < far_plane)
    radius[~valid] = 0.0

    inside = (
        (means2d[..., 0] + radius[..., 0] > 0)
        & (means2d[..., 0] - radius[..., 0] < width)
        & (means2d[..., 1] + radius[..., 1] > 0)
        & (means2d[..., 1] - radius[..., 1] < height)
    )
    radius[~inside] = 0.0

    radii = radius.int()
    return radii, means2d, depths, conics, compensations


@torch.no_grad()
def _isect_tiles(
    means2d: Tensor,  # [..., N, 2]
    radii: Tensor,  # [..., N, 2]
    depths: Tensor,  # [..., N]
    tile_size: int,
    tile_width: int,
    tile_height: int,
    sort: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Pytorch implementation of `gsplat.cuda._wrapper.isect_tiles()`.

    .. note::

        This is a minimal implementation of the fully fused version, which has more
        arguments. Not all arguments are supported.
    """
    image_dims = means2d.shape[:-2]
    N = means2d.shape[-2]
    assert means2d.shape == image_dims + (N, 2), means2d.shape
    assert radii.shape == image_dims + (N, 2), radii.shape
    assert depths.shape == image_dims + (N,), depths.shape

    device = means2d.device
    I = math.prod(image_dims)
    means2d = means2d.reshape(I, N, 2)
    radii = radii.reshape(I, N, 2)
    depths = depths.reshape(I, N)

    # compute tiles_per_gauss
    tile_means2d = means2d / tile_size
    tile_radii = radii / tile_size
    tile_mins = torch.floor(tile_means2d - tile_radii).int()
    tile_maxs = torch.ceil(tile_means2d + tile_radii).int()
    tile_mins[..., 0] = torch.clamp(tile_mins[..., 0], 0, tile_width)
    tile_mins[..., 1] = torch.clamp(tile_mins[..., 1], 0, tile_height)
    tile_maxs[..., 0] = torch.clamp(tile_maxs[..., 0], 0, tile_width)
    tile_maxs[..., 1] = torch.clamp(tile_maxs[..., 1], 0, tile_height)
    tiles_per_gauss = (tile_maxs - tile_mins).prod(dim=-1)  # [..., C, N]
    tiles_per_gauss *= (radii > 0.0).all(dim=-1)

    n_isects = tiles_per_gauss.sum().item()
    # store in two int32 tensors instead, otherwise it will trigger out of bounds error
    # isect_ids = torch.empty(n_isects, dtype=torch.int64, device=device)
    isect_ids_lo = torch.empty(n_isects, dtype=torch.int32, device=device)
    isect_ids_hi = torch.empty(n_isects, dtype=torch.int32, device=device)
    flatten_ids = torch.empty(n_isects, dtype=torch.int32, device=device)

    cum_tiles_per_gauss = torch.cumsum(tiles_per_gauss.flatten(), dim=0)
    image_n_bits = _bits_for_count(I)
    tile_n_bits = _bits_for_count(tile_width * tile_height)
    assert image_n_bits + tile_n_bits + 32 <= 64

    def binary(num):
        return "".join("{:0>8b}".format(c) for c in struct.pack("!f", num))

    def kernel(image_id, gauss_id):
        if radii[image_id, gauss_id, 0] <= 0.0 or radii[image_id, gauss_id, 1] <= 0.0:
            return
        index = image_id * N + gauss_id
        curr_idx = cum_tiles_per_gauss[index - 1] if index > 0 else 0

        # Reinterpret float bits as int32 (preserving bit pattern)
        depth_f32 = depths[image_id, gauss_id]
        depth_id = struct.unpack("i", struct.pack("f", depth_f32))[0]
        # Store in a 64-bit int, zero-extending to lower 32 bits
        depth_id = int(depth_id) & 0xFFFFFFFF  # Ensures upper 32 bits are zero

        tile_min = tile_mins[image_id, gauss_id]
        tile_max = tile_maxs[image_id, gauss_id]
        for y in range(tile_min[1], tile_max[1]):
            for x in range(tile_min[0], tile_max[0]):
                tile_id = y * tile_width + x
                # isect_ids[curr_idx] = (
                #     (image_id << (tile_n_bits + 32))
                #     | (tile_id << 32)
                #     | depth_id
                # )
                isect_ids_lo[curr_idx] = depth_id
                isect_ids_hi[curr_idx] = (image_id << tile_n_bits) | tile_id
                flatten_ids[curr_idx] = index  # flattened index
                curr_idx += 1

    for image_id in range(I):
        for gauss_id in range(N):
            kernel(image_id, gauss_id)

    isect_ids = (isect_ids_hi.to(torch.int64) << 32) | (
        isect_ids_lo.to(torch.int64) & 0xFFFFFFFF
    )

    if sort:
        # Match CUB's stable ordering for equal-depth intersections.
        isect_ids, sort_indices = torch.sort(isect_ids, stable=True)
        flatten_ids = flatten_ids[sort_indices]

    return isect_ids, flatten_ids


@torch.no_grad()
def _isect_offset_encode(
    isect_ids: Tensor, I: int, tile_width: int, tile_height: int
) -> Tensor:
    """Pytorch implementation of `gsplat.cuda._wrapper.isect_offset_encode()`.

    .. note::

        This is a minimal implementation of the fully fused version, which has more
        arguments. Not all arguments are supported.
    """
    tile_n_bits = _bits_for_count(tile_width * tile_height)
    tile_counts = torch.zeros(
        (I, tile_height, tile_width), dtype=torch.int64, device=isect_ids.device
    )

    isect_ids_uq, counts = torch.unique_consecutive(isect_ids >> 32, return_counts=True)

    image_ids_uq = isect_ids_uq >> tile_n_bits
    tile_ids_uq = isect_ids_uq & ((1 << tile_n_bits) - 1)
    tile_ids_x_uq = tile_ids_uq % tile_width
    tile_ids_y_uq = tile_ids_uq // tile_width

    tile_counts[image_ids_uq, tile_ids_y_uq, tile_ids_x_uq] = counts

    cum_tile_counts = torch.cumsum(tile_counts.flatten(), dim=0).reshape_as(tile_counts)
    offsets = cum_tile_counts - tile_counts
    return offsets


@torch.no_grad()
def _isect_tiles_sparse(
    means2d: Tensor,  # [I, N, 2] or [nnz, 2] (packed)
    radii: Tensor,  # [I, N, 2] or [nnz, 2]
    depths: Tensor,  # [I, N] or [nnz]
    tile_mask: Tensor,  # [I, tile_height, tile_width] bool
    active_tiles: Tensor,  # [num_active_tiles] int32, ascending dense tile ids
    n_images: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    image_ids: Optional[Tensor] = None,  # [nnz] int32, required in packed mode
) -> Tuple[Tensor, Tensor]:
    """Pytorch reference for ``gsplat.cuda._wrapper.isect_tiles_sparse()``.

    Restricts the tile-intersection enumeration to the tiles flagged active in
    ``tile_mask`` and returns the *compacted* per-active-tile offset table:

      * ``tile_offsets`` — int64 ``[num_active_tiles + 1]``. ``tile_offsets[i]``
        is the exclusive prefix-sum start of the flatten-id range for
        ``active_tiles[i]`` (active tiles in ascending dense-id order); the
        trailing sentinel ``tile_offsets[-1] == n_isects``.
      * ``flatten_ids`` — int32 ``[n_isects]``, the global flatten indices in
        ``[I * N]`` (dense) or ``[nnz]`` (packed), sorted by
        ``(image_id, tile_id, depth)`` near-to-far.

    The dense tile id used by ``active_tiles`` is ``image_id * (tile_height *
    tile_width) + (y * tile_width + x)``. A Gaussian's tile AABB
    is ``[mean - radius, mean + radius]`` in pixel space; tiles outside the mask
    are skipped. Gaussians with a non-positive radius on either axis contribute
    nothing. This is an obviously-correct (looped) reference, not optimized.
    """
    device = means2d.device
    n_tiles = tile_width * tile_height
    packed = means2d.dim() == 2

    if packed:
        nnz = means2d.shape[0]
        assert image_ids is not None, "image_ids is required in packed mode"
        image_of = image_ids.reshape(nnz).to(torch.int64)
        flat_of = torch.arange(nnz, device=device, dtype=torch.int64)
        means = means2d
        rad = radii
        dep = depths.reshape(nnz)
    else:
        I, N = means2d.shape[0], means2d.shape[1]
        nnz = I * N
        means = means2d.reshape(nnz, 2)
        rad = radii.reshape(nnz, 2)
        dep = depths.reshape(nnz)
        image_of = torch.arange(I, device=device).repeat_interleave(N).to(torch.int64)
        flat_of = torch.arange(nnz, device=device, dtype=torch.int64)

    tile_mask = tile_mask.reshape(n_images, tile_height, tile_width)

    # Per-Gaussian tile AABB (inclusive lower, exclusive upper), clamped to grid.
    tmean = means / tile_size
    trad = rad / tile_size
    tmin = torch.floor(tmean - trad).to(torch.int64)
    tmax = torch.ceil(tmean + trad).to(torch.int64)
    tmin_x = tmin[:, 0].clamp(0, tile_width)
    tmin_y = tmin[:, 1].clamp(0, tile_height)
    tmax_x = tmax[:, 0].clamp(0, tile_width)
    tmax_y = tmax[:, 1].clamp(0, tile_height)
    valid = (rad[:, 0] > 0) & (rad[:, 1] > 0)

    # Narrow depth to float32 bit pattern (matches the kernel's 32-bit sort key);
    # for positive depths the bit pattern is order-preserving.
    dep32 = dep.to(torch.float32)

    # Pull loop scalars to CPU once to avoid per-element device syncs.
    image_l = image_of.tolist()
    flat_l = flat_of.tolist()
    valid_l = valid.tolist()
    tmin_x_l, tmin_y_l = tmin_x.tolist(), tmin_y.tolist()
    tmax_x_l, tmax_y_l = tmax_x.tolist(), tmax_y.tolist()
    mask_cpu = tile_mask.cpu()
    dep32_cpu = dep32.cpu()

    g_keys: list[int] = []  # global tile key: image_id * n_tiles + tile_id
    d_keys: list[int] = []  # float32 depth bits (uint32)
    f_ids: list[int] = []  # flatten index
    for m in range(nnz):
        if not valid_l[m]:
            continue
        image_id = image_l[m]
        depth_bits = struct.unpack("I", struct.pack("f", float(dep32_cpu[m])))[0]
        for y in range(tmin_y_l[m], tmax_y_l[m]):
            for x in range(tmin_x_l[m], tmax_x_l[m]):
                if not bool(mask_cpu[image_id, y, x]):
                    continue
                tile_id = y * tile_width + x
                g_keys.append(image_id * n_tiles + tile_id)
                d_keys.append(depth_bits)
                f_ids.append(flat_l[m])

    n_isects = len(f_ids)
    if n_isects == 0:
        tile_offsets = torch.zeros(
            active_tiles.numel() + 1, dtype=torch.int64, device=device
        )
        flatten_ids = torch.empty(0, dtype=torch.int32, device=device)
        return tile_offsets, flatten_ids

    g_t = torch.tensor(g_keys, dtype=torch.int64, device=device)
    d_t = torch.tensor(d_keys, dtype=torch.int64, device=device)
    fid_t = torch.tensor(f_ids, dtype=torch.int32, device=device)

    # Lexicographic sort by (global tile key, depth bits).
    sort_key = (g_t << 32) | d_t
    order = torch.argsort(sort_key)
    g_sorted = g_t[order]
    flatten_ids = fid_t[order].contiguous()

    # Compacted offsets: first position of each active tile's range in g_sorted.
    active = active_tiles.to(torch.int64)
    starts = torch.searchsorted(g_sorted, active, right=False)
    tile_offsets = torch.cat(
        [starts, torch.tensor([n_isects], dtype=torch.int64, device=device)]
    )
    return tile_offsets, flatten_ids


def _num_words_per_tile_bitmask(tile_size: int) -> int:
    """Number of int64 words needed to bit-pack a ``tile_size x tile_size`` tile."""
    return (tile_size * tile_size + 63) // 64


def _build_sparse_tile_layout(
    pixels: Tensor,  # [P, 2] int, (row, col) == (y, x)
    image_ids: Tensor,  # [P] int, image/camera index of each pixel
    n_images: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Pytorch reference for ``gsplat.cuda._wrapper.build_sparse_tile_layout()``.

    Builds the per-active-tile layout that sparse rasterization consumes. Pixels
    are given in packed form (``pixels`` + ``image_ids``) rather than as a single
    ragged batch.

    Coordinate convention: ``pixels[p] = (row, col)`` with ``row`` in
    ``[0, height)`` and ``col`` in ``[0, width)``. A pixel's dense tile id is
    ``image_id * (tile_height * tile_width) + (row // tile_size) * tile_width +
    (col // tile_size)`` and its raster-order position within a tile is
    ``(row % tile_size) * tile_size + (col % tile_size)``.

    Returns (see ``build_sparse_tile_layout`` for full semantics):
      * ``active_tiles`` -- int32 ``[AT]``, ascending dense ids of tiles holding
        >= 1 active pixel.
      * ``active_tile_mask`` -- bool ``[n_images, tile_height, tile_width]``.
      * ``tile_pixel_mask`` -- uint64 ``[AT, words_per_tile]`` raster-order bitmask
        of active pixels per active tile (``words_per_tile =
        ceil(tile_size^2 / 64)``).
      * ``tile_pixel_cumsum`` -- int64 ``[AT]``, *inclusive* prefix sum of the
        active-pixel count per active tile (consumers read ``cumsum[t-1]`` as the
        start of active tile ``t``).
      * ``pixel_map`` -- int64 ``[P]``, the argsort taking pixels to
        (tile_id, in-tile) sorted order (the write order within tiles).

    PRECONDITION: ``pixels`` contains no duplicate (image, row, col); callers
    deduplicate first. This is an obvious-correct (looped) reference.
    """
    device = pixels.device
    n_tiles = tile_width * tile_height
    words = _num_words_per_tile_bitmask(tile_size)
    P = pixels.shape[0]

    if P == 0 or n_images == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=device),
            torch.zeros(
                n_images, tile_height, tile_width, dtype=torch.bool, device=device
            ),
            torch.empty(0, words, dtype=torch.uint64, device=device),
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
        )

    rows = pixels[:, 0].to(torch.int64)
    cols = pixels[:, 1].to(torch.int64)
    img = image_ids.reshape(P).to(torch.int64)

    tile_row = rows // tile_size
    tile_col = cols // tile_size
    tile_id = img * n_tiles + tile_row * tile_width + tile_col
    pix_in_tile = (rows % tile_size) * tile_size + (cols % tile_size)

    # Per-tile activity mask over the dense [n_images, TH, TW] grid.
    active_tile_mask = torch.zeros(n_images * n_tiles, dtype=torch.bool, device=device)
    active_tile_mask[tile_id] = True
    active_tile_mask = active_tile_mask.view(n_images, tile_height, tile_width)

    # Sort pixels by (tile_id, in-tile position); pixel_map is the argsort.
    key = (tile_id << 32) | pix_in_tile
    pixel_map = torch.argsort(key, stable=True)
    tile_id_sorted = tile_id[pixel_map]
    pix_in_tile_sorted = pix_in_tile[pixel_map]

    # Run-length encode the sorted tile ids -> active tiles + per-tile counts.
    active_tiles, counts = torch.unique_consecutive(tile_id_sorted, return_counts=True)
    active_tiles = active_tiles.to(torch.int32)
    tile_pixel_cumsum = counts.cumsum(0)  # inclusive

    # Per-active-tile raster-order bitmask.
    AT = active_tiles.shape[0]
    starts_l = (tile_pixel_cumsum - counts).tolist()
    counts_l = counts.tolist()
    pit_cpu = pix_in_tile_sorted.cpu().tolist()
    mask_words = [[0] * words for _ in range(AT)]
    for t in range(AT):
        s = starts_l[t]
        for k in range(s, s + counts_l[t]):
            bit = pit_cpu[k]
            mask_words[t][bit // 64] |= 1 << (bit % 64)
    tile_pixel_mask = torch.tensor(
        mask_words, dtype=torch.uint64, device=device
    ).reshape(AT, words)

    return (
        active_tiles,
        active_tile_mask,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
    )


def accumulate(
    means2d: Tensor,  # [..., N, 2]
    conics: Tensor,  # [..., N, 3]
    opacities: Tensor,  # [..., N]
    colors: Tensor,  # [..., N, channels]
    gaussian_ids: Tensor,  # [M]
    pixel_ids: Tensor,  # [M]
    image_ids: Tensor,  # [M]
    image_width: int,
    image_height: int,
) -> Tuple[Tensor, Tensor]:
    """Alpha compositing of 2D Gaussians in Pure Pytorch.

    This function performs alpha compositing for Gaussians based on the pair of indices
    {gaussian_ids, pixel_ids, image_ids}, which annotates the intersection between all
    pixels and Gaussians. These intersections can be accquired from
    `gsplat.rasterize_to_indices_in_range`.

    .. note::

        This function exposes the alpha compositing process into pure Pytorch.
        So it relies on Pytorch's autograd for the backpropagation. It is much slower
        than our fully fused rasterization implementation and comsumes much more GPU memory.
        But it could serve as a playground for new ideas or debugging, as no backward
        implementation is needed.

    .. warning::

        This function requires the `nerfacc` package to be installed. Please install it
        using the following command `pip install nerfacc`.

    Args:
        means2d: Gaussian means in 2D. [..., N, 2]
        conics: Inverse of the 2D Gaussian covariance, Only upper triangle values. [..., N, 3]
        opacities: Per-view Gaussian opacities (for example, when antialiasing is
            enabled, Gaussian in each view would efficiently have different opacity). [..., N]
        colors: Per-view Gaussian colors. Supports N-D features. [..., N, channels]
        gaussian_ids: Collection of Gaussian indices to be rasterized. A flattened list of shape [M].
        pixel_ids: Collection of pixel indices (row-major) to be rasterized. A flattened list of shape [M].
        image_ids: Collection of image indices to be rasterized. A flattened list of shape [M].
        image_width: Image width.
        image_height: Image height.

    Returns:
        A tuple:

        - **renders**: Accumulated colors. [..., image_height, image_width, channels]
        - **alphas**: Accumulated opacities. [..., image_height, image_width, 1]
    """

    try:
        from nerfacc import accumulate_along_rays, render_weight_from_alpha
    except ImportError:
        raise ImportError("Please install nerfacc package: pip install nerfacc")

    image_dims = means2d.shape[:-2]
    I = math.prod(image_dims)
    N = means2d.shape[-2]
    channels = colors.shape[-1]
    assert means2d.shape == image_dims + (N, 2), means2d.shape
    assert conics.shape == image_dims + (N, 3), conics.shape
    assert opacities.shape == image_dims + (N,), opacities.shape
    assert colors.shape == image_dims + (N, channels), colors.shape

    means2d = means2d.reshape(I, N, 2)
    conics = conics.reshape(I, N, 3)
    opacities = opacities.reshape(I, N)
    colors = colors.reshape(I, N, channels)

    pixel_ids_x = pixel_ids % image_width
    pixel_ids_y = pixel_ids // image_width
    pixel_coords = torch.stack([pixel_ids_x, pixel_ids_y], dim=-1) + 0.5  # [M, 2]
    deltas = pixel_coords - means2d[image_ids, gaussian_ids]  # [M, 2]
    c = conics[image_ids, gaussian_ids]  # [M, 3]
    sigmas = (
        0.5 * (c[:, 0] * deltas[:, 0] ** 2 + c[:, 2] * deltas[:, 1] ** 2)
        + c[:, 1] * deltas[:, 0] * deltas[:, 1]
    )  # [M]
    alphas = torch.clamp_max(
        opacities[image_ids, gaussian_ids] * torch.exp(-sigmas), MAX_ALPHA
    )

    indices = image_ids * image_height * image_width + pixel_ids
    total_pixels = I * image_height * image_width

    weights, trans = render_weight_from_alpha(
        alphas, ray_indices=indices, n_rays=total_pixels
    )
    renders = accumulate_along_rays(
        weights,
        colors[image_ids, gaussian_ids],
        ray_indices=indices,
        n_rays=total_pixels,
    ).reshape(image_dims + (image_height, image_width, channels))
    alphas = accumulate_along_rays(
        weights, None, ray_indices=indices, n_rays=total_pixels
    ).reshape(image_dims + (image_height, image_width, 1))

    return renders, alphas


def _rasterize_to_pixels(
    means2d: Tensor,  # [..., N, 2]
    conics: Tensor,  # [..., N, 3]
    colors: Tensor,  # [..., N, channels]
    opacities: Tensor,  # [..., N]
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Tensor,  # [..., tile_height, tile_width]
    flatten_ids: Tensor,  # [n_isects]
    backgrounds: Optional[Tensor] = None,  # [..., channels]
    batch_per_iter: int = 100,
) -> Tuple[Tensor, Tensor]:
    """Pytorch implementation of `gsplat.cuda._wrapper.rasterize_to_pixels()`.

    This function rasterizes 2D Gaussians to pixels in a Pytorch-friendly way. It
    iteratively accumulates the renderings within each batch of Gaussians. The
    interations are controlled by `batch_per_iter`.

    .. note::
        This is a minimal implementation of the fully fused version, which has more
        arguments. Not all arguments are supported.

    .. note::

        This function relies on Pytorch's autograd for the backpropagation. It is much slower
        than our fully fused rasterization implementation and comsumes much more GPU memory.
        But it could serve as a playground for new ideas or debugging, as no backward
        implementation is needed.

    .. warning::

        This function requires the `nerfacc` package to be installed. Please install it
        using the following command `pip install nerfacc`.
    """
    from ._wrapper import rasterize_to_indices_in_range

    image_dims = means2d.shape[:-2]
    channels = colors.shape[-1]
    N = means2d.shape[-2]
    tile_height = isect_offsets.shape[-2]
    tile_width = isect_offsets.shape[-1]

    assert means2d.shape == image_dims + (N, 2), means2d.shape
    assert conics.shape == image_dims + (N, 3), conics.shape
    assert colors.shape == image_dims + (N, channels), colors.shape
    assert opacities.shape == image_dims + (N,), opacities.shape
    assert isect_offsets.shape == image_dims + (
        tile_height,
        tile_width,
    ), isect_offsets.shape
    n_isects = len(flatten_ids)
    device = means2d.device

    render_colors = torch.zeros(
        image_dims + (image_height, image_width, channels), device=device
    )
    render_alphas = torch.zeros(
        image_dims + (image_height, image_width, 1), device=device
    )

    # Split Gaussians into batches and iteratively accumulate the renderings
    block_size = tile_size * tile_size
    isect_offsets_fl = torch.cat(
        [isect_offsets.flatten(), torch.tensor([n_isects], device=device)]
    )
    max_range = (isect_offsets_fl[1:] - isect_offsets_fl[:-1]).max().item()
    num_batches = (max_range + block_size - 1) // block_size
    for step in range(0, num_batches, batch_per_iter):
        transmittances = 1.0 - render_alphas[..., 0]

        # Find the M intersections between pixels and gaussians.
        # Each intersection corresponds to a tuple (gs_id, pixel_id, image_id)
        gs_ids, pixel_ids, image_ids = rasterize_to_indices_in_range(
            step,
            step + batch_per_iter,
            transmittances,
            means2d,
            conics,
            opacities,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
        )  # [M], [M], [M]
        if len(gs_ids) == 0:
            break

        # Accumulate the renderings within this batch of Gaussians.
        renders_step, accs_step = accumulate(
            means2d,
            conics,
            opacities,
            colors,
            gs_ids,
            pixel_ids,
            image_ids,
            image_width,
            image_height,
        )
        render_colors = render_colors + renders_step * transmittances[..., None]
        render_alphas = render_alphas + accs_step * transmittances[..., None]

    render_alphas = render_alphas
    if backgrounds is not None:
        render_colors = render_colors + backgrounds[..., None, None, :] * (
            1.0 - render_alphas
        )

    return render_colors, render_alphas


def _rasterize_to_pixels_sparse(
    means2d: Tensor,  # [I, N, 2]
    conics: Tensor,  # [I, N, 3]
    colors: Tensor,  # [I, N, channels]
    opacities: Tensor,  # [I, N]
    pixels: Tensor,  # [P, 2] (row, col)
    image_ids: Tensor,  # [P]
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Tensor,  # [I, tile_height, tile_width]
    flatten_ids: Tensor,  # [n_isects]
    backgrounds: Optional[Tensor] = None,  # [I, channels]
) -> Tuple[Tensor, Tensor]:
    """Pytorch reference for `gsplat.cuda._wrapper.rasterize_to_pixels_sparse()`.

    The sparse rasterizer is defined to produce, at each requested pixel, exactly
    the dense rendering result. So this reference renders the full dense images
    with :func:`_rasterize_to_pixels` and gathers the requested pixels, packed in
    original-pixel order (``[P, ...]``). Masks are not modeled here.
    """
    render_colors, render_alphas = _rasterize_to_pixels(
        means2d,
        conics,
        colors,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds,
    )
    img = image_ids.long()
    rows = pixels[:, 0].long()
    cols = pixels[:, 1].long()
    out_colors = render_colors[img, rows, cols]  # [P, channels]
    out_alphas = render_alphas[img, rows, cols]  # [P, 1]
    return out_colors, out_alphas


def _eval_sh_bases_fast(basis_dim: int, dirs: Tensor):
    """
    Evaluate spherical harmonics bases at unit direction for high orders
    using approach described by
    Efficient Spherical Harmonic Evaluation, Peter-Pike Sloan, JCGT 2013
    https://jcgt.org/published/0002/02/06/


    :param basis_dim: int SH basis dim. Currently, only 1-25 square numbers supported
    :param dirs: torch.Tensor (..., 3) unit directions

    :return: torch.Tensor (..., basis_dim)

    See reference C++ code in https://jcgt.org/published/0002/02/06/code.zip
    """
    result = torch.empty(
        (*dirs.shape[:-1], basis_dim), dtype=dirs.dtype, device=dirs.device
    )

    result[..., 0] = 0.2820947917738781

    if basis_dim <= 1:
        return result

    x, y, z = dirs.unbind(-1)

    fTmpA = -0.48860251190292
    result[..., 2] = -fTmpA * z
    result[..., 3] = fTmpA * x
    result[..., 1] = fTmpA * y

    if basis_dim <= 4:
        return result

    z2 = z * z
    fTmpB = -1.092548430592079 * z
    fTmpA = 0.5462742152960395
    fC1 = x * x - y * y
    fS1 = 2 * x * y
    result[..., 6] = 0.9461746957575601 * z2 - 0.3153915652525201
    result[..., 7] = fTmpB * x
    result[..., 5] = fTmpB * y
    result[..., 8] = fTmpA * fC1
    result[..., 4] = fTmpA * fS1

    if basis_dim <= 9:
        return result

    fTmpC = -2.285228997322329 * z2 + 0.4570457994644658
    fTmpB = 1.445305721320277 * z
    fTmpA = -0.5900435899266435
    fC2 = x * fC1 - y * fS1
    fS2 = x * fS1 + y * fC1
    result[..., 12] = z * (1.865881662950577 * z2 - 1.119528997770346)
    result[..., 13] = fTmpC * x
    result[..., 11] = fTmpC * y
    result[..., 14] = fTmpB * fC1
    result[..., 10] = fTmpB * fS1
    result[..., 15] = fTmpA * fC2
    result[..., 9] = fTmpA * fS2

    if basis_dim <= 16:
        return result

    fTmpD = z * (-4.683325804901025 * z2 + 2.007139630671868)
    fTmpC = 3.31161143515146 * z2 - 0.47308734787878
    fTmpB = -1.770130769779931 * z
    fTmpA = 0.6258357354491763
    fC3 = x * fC2 - y * fS2
    fS3 = x * fS2 + y * fC2
    result[..., 20] = 1.984313483298443 * z2 * (
        1.865881662950577 * z2 - 1.119528997770346
    ) + -1.006230589874905 * (0.9461746957575601 * z2 - 0.3153915652525201)
    result[..., 21] = fTmpD * x
    result[..., 19] = fTmpD * y
    result[..., 22] = fTmpC * fC1
    result[..., 18] = fTmpC * fS1
    result[..., 23] = fTmpB * fC2
    result[..., 17] = fTmpB * fS2
    result[..., 24] = fTmpA * fC3
    result[..., 16] = fTmpA * fS3
    return result


def _spherical_harmonics(
    degrees_to_use: int,
    dirs: torch.Tensor,  # [..., N, 3]
    coeffs: torch.Tensor,  # [N, K, D]
):
    """Pytorch implementation of `gsplat.cuda._wrapper.spherical_harmonics()`."""
    assert dirs.dim() >= 2 and dirs.shape[-1] == 3, dirs.shape
    assert coeffs.dim() == 3 and coeffs.shape[-1] >= 1, coeffs.shape
    assert coeffs.shape[0] == dirs.shape[-2], (coeffs.shape, dirs.shape)
    assert (degrees_to_use + 1) ** 2 <= coeffs.shape[-2], coeffs.shape
    K = coeffs.shape[1]
    dirs = F.normalize(dirs, p=2, dim=-1)
    num_bases = (degrees_to_use + 1) ** 2
    bases = coeffs.new_zeros(dirs.shape[:-1] + (K,))
    bases[..., :num_bases] = _eval_sh_bases_fast(num_bases, dirs)
    return (bases[..., None] * coeffs).sum(dim=-2)


def _rasterize_to_pixels_3dgs_median_depth_fwd_reference(
    means: Tensor,
    conic: Tensor,
    features: Tensor,
    opacity: Tensor,
    ids: Tensor,
    offsets: Tensor,
    width: int,
    height: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    channels = features.shape[1] - 8
    feature_count = channels + 8
    pixels = height * width
    out = means.new_zeros(pixels, feature_count + 2)
    out[:, -1] = float("nan")
    remaining = means.new_ones(pixels)
    last = torch.zeros(pixels, dtype=torch.int32, device=means.device)
    median_id = torch.full((pixels,), -1, dtype=torch.int32, device=means.device)
    contributors = torch.zeros(pixels, dtype=torch.int32, device=means.device)
    tiles_x = (width + 15) // 16
    ys, xs = torch.meshgrid(
        torch.arange(height, device=means.device),
        torch.arange(width, device=means.device),
        indexing="ij",
    )
    pix_x = xs.reshape(-1).to(means.dtype)
    pix_y = ys.reshape(-1).to(means.dtype)
    tile_of_pixel = (ys // 16) * tiles_x + (xs // 16)
    flat_tile = tile_of_pixel.reshape(-1)
    ids_cpu = ids.detach().to(dtype=torch.int64).cpu().tolist()
    offsets_cpu = offsets.detach().to(dtype=torch.int64).cpu().tolist()
    for tile in range(tiles_x * ((height + 15) // 16)):
        begin = offsets_cpu[tile]
        stop = offsets_cpu[tile + 1]
        sel = torch.where(flat_tile == tile)[0]
        if sel.numel() == 0:
            continue
        if begin == stop:
            last[sel] = begin
            continue
        x = pix_x[sel]
        y = pix_y[sel]
        transmittance = means.new_ones(sel.shape[0])
        accumulated = means.new_zeros(sel.shape[0], feature_count)
        alive = torch.ones(sel.shape[0], dtype=torch.bool, device=means.device)
        med = torch.full((sel.shape[0],), -1, dtype=torch.int64, device=means.device)
        median = means.new_full((sel.shape[0],), float("nan"))
        end = torch.full((sel.shape[0],), begin, dtype=torch.int64, device=means.device)
        count = torch.zeros(sel.shape[0], dtype=torch.int32, device=means.device)
        for local, gaussian in enumerate(ids_cpu[begin:stop]):
            index = begin + local
            dx = x - means[gaussian, 0]
            dy = y - means[gaussian, 1]
            aa, bb, cc = conic[gaussian, 0], conic[gaussian, 1], conic[gaussian, 2]
            power = -0.5 * (aa * dx * dx + 2 * bb * dx * dy + cc * dy * dy)
            raw = opacity[gaussian] * torch.exp(power)
            alpha = raw.clamp(max=MAX_ALPHA)
            valid = alive & (power <= 0) & (alpha >= ALPHA_THRESHOLD)
            next_t = transmittance * (1 - alpha)
            take = valid & (next_t >= TRANSMITTANCE_THRESHOLD)
            weight = transmittance * alpha
            accumulated = (
                accumulated
                + take.to(means.dtype)[:, None] * weight[:, None] * features[gaussian]
            )
            cross = take & (med < 0) & (transmittance > 0.5) & (next_t <= 0.5)
            median = torch.where(cross, features[gaussian, channels], median)
            med = torch.where(cross, torch.full_like(med, gaussian), med)
            end = torch.where(take, torch.full_like(end, index + 1), end)
            count = count + take.to(count.dtype)
            transmittance = torch.where(take, next_t, transmittance)
            alive = alive & ~(valid & ~take)
        out[sel, :feature_count] = accumulated
        out[sel, feature_count] = 1 - transmittance
        out[sel, feature_count + 1] = median
        remaining[sel] = transmittance
        last[sel] = end.to(torch.int32)
        median_id[sel] = med.to(torch.int32)
        contributors[sel] = count
    return out, remaining, last, median_id, contributors


def _rasterize_to_pixels_3dgs_median_depth_bwd_reference(
    means: Tensor,
    conic: Tensor,
    features: Tensor,
    opacity: Tensor,
    ids: Tensor,
    offsets: Tensor,
    remaining: Tensor,
    last: Tensor,
    median_id: Tensor,
    grad_out: Tensor,
    width: int,
    height: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    channels = features.shape[1] - 8
    feature_count = channels + 8
    grad_means = torch.zeros_like(means)
    grad_conic = torch.zeros_like(conic)
    grad_features = torch.zeros_like(features)
    grad_opacity = torch.zeros_like(opacity)
    grad_out = torch.nan_to_num(grad_out)
    tiles_x = (width + 15) // 16
    ys, xs = torch.meshgrid(
        torch.arange(height, device=means.device),
        torch.arange(width, device=means.device),
        indexing="ij",
    )
    pix_x = xs.reshape(-1).to(means.dtype)
    pix_y = ys.reshape(-1).to(means.dtype)
    tile_of_pixel = ((ys // 16) * tiles_x + (xs // 16)).reshape(-1)
    ids_cpu = ids.detach().to(dtype=torch.int64).cpu().tolist()
    offsets_cpu = offsets.detach().to(dtype=torch.int64).cpu().tolist()
    med = median_id.to(dtype=torch.int64)
    valid_med = med >= 0
    if bool(valid_med.any()):
        extra = grad_features.new_zeros(int(valid_med.sum()), feature_count)
        extra[:, channels] = grad_out[valid_med, feature_count + 1]
        grad_features.index_add_(0, med[valid_med], extra)
    for tile in range(tiles_x * ((height + 15) // 16)):
        begin = offsets_cpu[tile]
        stop = offsets_cpu[tile + 1]
        sel = torch.where(tile_of_pixel == tile)[0]
        if sel.numel() == 0 or begin == stop:
            continue
        x = pix_x[sel]
        y = pix_y[sel]
        pixel_last = last[sel].to(dtype=torch.int64)
        transmittance = remaining[sel].clone()
        suffix = means.new_zeros(sel.shape[0], feature_count)
        suffix_alpha = means.new_zeros(sel.shape[0])
        color_grad = grad_out[sel, :feature_count]
        alpha_grad = grad_out[sel, feature_count]
        for index in range(stop - 1, begin - 1, -1):
            gaussian = ids_cpu[index]
            active = pixel_last > index
            if not bool(active.any()):
                continue
            dx = x - means[gaussian, 0]
            dy = y - means[gaussian, 1]
            aa, bb, cc = conic[gaussian, 0], conic[gaussian, 1], conic[gaussian, 2]
            power = -0.5 * (aa * dx * dx + 2 * bb * dx * dy + cc * dy * dy)
            raw = opacity[gaussian] * torch.exp(power)
            alpha = raw.clamp(max=MAX_ALPHA)
            take = active & (power <= 0) & (alpha >= ALPHA_THRESHOLD)
            if not bool(take.any()):
                continue
            safe = torch.where(take, 1 - alpha, torch.ones_like(alpha))
            updated = torch.where(take, transmittance / safe, transmittance)
            inner = (color_grad * (features[gaussian] - suffix)).sum(dim=-1)
            da = updated * (inner + alpha_grad * (1 - suffix_alpha))
            feature_update = torch.where(
                take[:, None], updated[:, None] * alpha[:, None] * color_grad, 0
            )
            grad_features[gaussian] = grad_features[gaussian] + feature_update.sum(
                dim=0
            )
            below_cap = take & (raw < MAX_ALPHA)
            if bool(below_cap.any()):
                velocity = torch.where(below_cap, da * raw, torch.zeros_like(da))
                grad_opacity[gaussian] = (
                    grad_opacity[gaussian]
                    + torch.where(
                        below_cap, da * torch.exp(power), torch.zeros_like(da)
                    ).sum()
                )
                grad_means[gaussian, 0] = (
                    grad_means[gaussian, 0] + (velocity * (aa * dx + bb * dy)).sum()
                )
                grad_means[gaussian, 1] = (
                    grad_means[gaussian, 1] + (velocity * (bb * dx + cc * dy)).sum()
                )
                grad_conic[gaussian, 0] = (
                    grad_conic[gaussian, 0] + (-0.5 * velocity * dx * dx).sum()
                )
                grad_conic[gaussian, 1] = (
                    grad_conic[gaussian, 1] + (-velocity * dx * dy).sum()
                )
                grad_conic[gaussian, 2] = (
                    grad_conic[gaussian, 2] + (-0.5 * velocity * dy * dy).sum()
                )
            feature = features[gaussian]
            suffix = torch.where(
                take[:, None],
                alpha[:, None] * feature + (1 - alpha)[:, None] * suffix,
                suffix,
            )
            suffix_alpha = torch.where(
                take, alpha + (1 - alpha) * suffix_alpha, suffix_alpha
            )
            transmittance = updated
    return grad_means, grad_conic, grad_features, grad_opacity


class _RasterizeToPixels3DGSMedianDepthReference(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means, conic, features, opacity, ids, offsets, width, height):
        (
            out,
            remaining,
            last,
            median_id,
            contributors,
        ) = _rasterize_to_pixels_3dgs_median_depth_fwd_reference(
            means, conic, features, opacity, ids, offsets, int(width), int(height)
        )
        ctx.save_for_backward(
            means, conic, features, opacity, ids, offsets, remaining, last, median_id
        )
        ctx.size = (int(width), int(height))
        ctx.mark_non_differentiable(median_id, last, contributors)
        return out, median_id, last, contributors

    @staticmethod
    def backward(ctx, grad_out, _median, _last, _contributors):
        (
            means,
            conic,
            features,
            opacity,
            ids,
            offsets,
            remaining,
            last,
            median_id,
        ) = ctx.saved_tensors
        width, height = ctx.size
        grad_out = torch.nan_to_num(grad_out.contiguous())
        grads = _rasterize_to_pixels_3dgs_median_depth_bwd_reference(
            means,
            conic,
            features,
            opacity,
            ids,
            offsets,
            remaining,
            last,
            median_id,
            grad_out,
            width,
            height,
        )
        return (*grads, None, None, None, None)


def _rasterize_to_pixels_3dgs_median_depth(
    means2d: Tensor,
    covars2d: Tensor,
    depths: Tensor,
    colors: Tensor,
    normals: Tensor,
    axis_normals: Tensor,
    opacities: Tensor,
    image_width: int,
    image_height: int,
) -> tuple[Tensor, Tensor, dict[str, Tensor | int]]:
    """Torch reference for median-depth rasterization.

    ``colors`` has 1 or 3 channels. ``normals`` and ``axis_normals`` are
    ``[N, 3]``. Depth is the ray or camera depth used to sort and to form the
    transmittance-0.5 median. The returned median depth sends its gradient
    only to the selected Gaussian.
    Depths must be non-negative unless culled by the opacity threshold.

    Deliberately bin every non-culled Gaussian to
    every tile. This slow oracle checks ellipse culling independently of the
    CUDA intersection algorithm; the compositor applies the alpha cutoff.
    """

    if colors.shape[-1] not in (1, 3):
        raise ValueError(
            f"Median-depth colors must have 1 or 3 channels, got {colors.shape[-1]}"
        )
    tile_means, tile_radii, radius = _median_depth_tile_inputs(
        means2d, covars2d, opacities
    )
    tile_means = torch.zeros_like(tile_means)
    extent = tile_radii.new_tensor([image_width, image_height])
    tile_radii = torch.where((tile_radii > 0).all(-1, keepdim=True), extent, 0)
    tile_width, tile_height = (image_width + 15) // 16, (image_height + 15) // 16
    isect_ids, flatten_ids = _isect_tiles(
        tile_means[None],
        tile_radii[None],
        depths.detach().float()[None],
        16,
        tile_width,
        tile_height,
    )
    isect_offsets = (
        _isect_offset_encode(isect_ids, 1, tile_width, tile_height)
        .flatten()
        .to(torch.int32)
    )
    # Median-depth kernels consume int32 isect_offsets with a final end sentinel.
    isect_offsets = torch.cat(
        (isect_offsets, isect_offsets.new_full((1,), flatten_ids.numel()))
    )
    features = torch.cat(
        (colors, depths[:, None], normals, axis_normals, depths[:, None].square()),
        dim=-1,
    )
    conics = _inverse_cov2d(covars2d)
    packed = [
        tensor.float().contiguous() for tensor in (means2d, conics, features, opacities)
    ]
    (
        out,
        median_id,
        last,
        contributors,
    ) = _RasterizeToPixels3DGSMedianDepthReference.apply(
        *packed, flatten_ids, isect_offsets, image_width, image_height
    )
    channels = colors.shape[-1]
    alpha = out[:, channels + 8].view(image_height, image_width)
    blended_depth = out[:, channels].view(image_height, image_width)
    second = out[:, channels + 7].view(image_height, image_width)
    safe = alpha.clamp(min=1e-8)
    mean_depth = torch.where(
        alpha > 1e-8, blended_depth / safe, torch.full_like(alpha, float("nan"))
    )
    variance = (second / safe - (blended_depth / safe).square()).clamp(min=0)
    variance = torch.where(alpha > 1e-8, variance, torch.zeros_like(variance))
    render_colors = out[:, :channels].view(image_height, image_width, channels)
    render_alphas = alpha[..., None]
    info = {
        "depth": out[:, channels + 9].view(image_height, image_width),
        "mean_depth": mean_depth,
        "depth_variance": variance,
        "normal": out[:, channels + 1 : channels + 4].view(
            image_height, image_width, 3
        ),
        "axis_normal": out[:, channels + 4 : channels + 7].view(
            image_height, image_width, 3
        ),
        "radii": radius,
        "median_ids": median_id.view(image_height, image_width),
        "last_ids": last.view(image_height, image_width),
        "contributors": contributors.view(image_height, image_width),
        "means2d": means2d,
        "conics": packed[1],
        "opacities": packed[3],
        "flatten_ids": flatten_ids,
        "isect_offsets": isect_offsets,
        "image_width": image_width,
        "image_height": image_height,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "tile_size": 16,
    }
    return render_colors, render_alphas, info


@torch.no_grad()
def _accumulate_pixel_error_to_gaussians(
    means2d: Tensor,
    conics: Tensor,
    opacities: Tensor,
    pixel_error: Tensor,
    image_width: int,
    image_height: int,
    isect_offsets: Tensor,
    flatten_ids: Tensor,
) -> tuple[Tensor, Tensor]:
    """Torch reference for the forward-only pixel-error accumulation op."""
    means2d = means2d.float().contiguous()
    conics = conics.float().contiguous()
    opacities = opacities.float().contiguous()
    flat = pixel_error.reshape(-1).float().contiguous()
    err = means2d.new_zeros(means2d.shape[0])
    weight = means2d.new_zeros(means2d.shape[0])
    ids_cpu = flatten_ids.detach().to(dtype=torch.int64).cpu().tolist()
    offsets_cpu = isect_offsets.detach().to(dtype=torch.int64).cpu().tolist()
    tiles_x = (image_width + 15) // 16
    ys, xs = torch.meshgrid(
        torch.arange(image_height, device=means2d.device),
        torch.arange(image_width, device=means2d.device),
        indexing="ij",
    )
    tile_of_pixel = ((ys // 16) * tiles_x + (xs // 16)).reshape(-1)
    pix_x = xs.reshape(-1).to(means2d.dtype)
    pix_y = ys.reshape(-1).to(means2d.dtype)
    for tile, (begin, stop) in enumerate(zip(offsets_cpu, offsets_cpu[1:])):
        sel = torch.where(tile_of_pixel == tile)[0]
        if sel.numel() == 0 or begin == stop:
            continue
        error = flat[sel]
        # CUDA skips NaNs; infinite errors still carry blending weight.
        scored = ~torch.isnan(error)
        transmittance = means2d.new_ones(sel.shape[0])
        alive = scored.clone()
        x = pix_x[sel]
        y = pix_y[sel]
        for gaussian in ids_cpu[begin:stop]:
            dx = x - means2d[gaussian, 0]
            dy = y - means2d[gaussian, 1]
            aa, bb, cc = conics[gaussian, 0], conics[gaussian, 1], conics[gaussian, 2]
            power = -0.5 * (aa * dx * dx + 2 * bb * dx * dy + cc * dy * dy)
            alpha = (opacities[gaussian] * torch.exp(power)).clamp(max=MAX_ALPHA)
            valid = alive & (power <= 0) & (alpha >= ALPHA_THRESHOLD)
            next_t = transmittance * (1 - alpha)
            take = valid & (next_t >= TRANSMITTANCE_THRESHOLD)
            w = transmittance * alpha
            err[gaussian] = (
                err[gaussian] + torch.where(take, w * error, torch.zeros_like(w)).sum()
            )
            weight[gaussian] = (
                weight[gaussian] + torch.where(take, w, torch.zeros_like(w)).sum()
            )
            transmittance = torch.where(take, next_t, transmittance)
            alive = alive & ~(valid & ~take)
    return err, weight
