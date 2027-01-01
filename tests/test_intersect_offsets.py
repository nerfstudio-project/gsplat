# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Intersection/offset parity across empty and uneven tile-row partitions."""

import pytest
import torch

from gsplat.cuda import _wrapper
from gsplat.cuda._torch_impl import _isect_offset_encode, _isect_tiles


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")


@pytest.fixture
def intersection_device():
    # The user builds native code manually; never trigger JIT compilation here.
    pytest.importorskip("gsplat.csrc")
    if not hasattr(torch.ops.gsplat, "intersect_offset"):
        pytest.skip("requires the prebuilt intersection operators")
    return torch.device("cuda:0")


@pytest.mark.parametrize("case", ["empty", "culled", "skewed", "spread", "tiny"])
@pytest.mark.parametrize("images", [1, 2])
@pytest.mark.parametrize("packed", [False, True])
def test_intersections_and_offsets_match_reference(
    intersection_device, case, images, packed
):
    generator = torch.Generator().manual_seed(23)
    tile_width, tile_height = (1, 1) if case == "tiny" else (3, 5)
    count = 0 if case == "empty" else 257
    means = torch.rand(images, count, 2, generator=generator)
    means *= torch.tensor([tile_width * 16, tile_height * 16])
    radii = torch.randint(1, 18, means.shape, generator=generator, dtype=torch.int32)
    depths = torch.arange(1, count + 1, dtype=torch.float32).expand(images, -1)
    if case == "culled":
        radii.zero_()
    elif case == "skewed":
        # Most tile owners receive no intersections, but still need valid offsets.
        means.fill_(8)
        radii.fill_(1)
        if images > 1:
            radii[1].zero_()
    elif case == "spread":
        # Include a large Gaussian that crosses every tile-owner boundary.
        means[:, 0] = torch.tensor([tile_width * 8, tile_height * 8])
        radii[:, 0] = max(tile_width, tile_height) * 16

    expected_ids, expected_flatten = _isect_tiles(
        means, radii, depths, 16, tile_width, tile_height
    )
    expected_offsets = _isect_offset_encode(
        expected_ids, images, tile_width, tile_height
    )
    kwargs = {}
    if packed:
        kwargs = {
            "packed": True,
            "n_images": images,
            "image_ids": torch.arange(images)
            .repeat_interleave(count)
            .to(intersection_device),
            "gaussian_ids": torch.arange(count).repeat(images).to(intersection_device),
        }
        means, radii, depths = (
            means.reshape(-1, 2),
            radii.reshape(-1, 2),
            depths.reshape(-1),
        )
    actual_ids, actual_flatten = _wrapper.isect_tiles(
        means.to(intersection_device),
        radii.to(intersection_device),
        depths.to(intersection_device),
        16,
        tile_width,
        tile_height,
        **kwargs,
    )
    actual_offsets = _wrapper.isect_offset_encode(
        actual_ids, images, tile_width, tile_height
    )
    assert actual_offsets.dtype == torch.int64
    for result, expected in zip(
        (actual_ids, actual_flatten, actual_offsets),
        (expected_ids, expected_flatten, expected_offsets),
        strict=True,
    ):
        torch.testing.assert_close(result.cpu(), expected)
