# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image staging and ray sampling, with independent operator availability checks."""

import math

import pytest
import torch

from gsplat import stage_image_for_rendering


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
