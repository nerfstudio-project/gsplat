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

"""Tests for fused CUDA gaussian regularization losses.

Compares the CUDA kernel against the pure-PyTorch implementations for
forward values and backward gradients.
"""


import itertools

import pytest
import torch
import torch.nn.functional as F

from gsplat import fused_wrapping_loss, has_losses, stage_image_for_rendering
from gsplat._helper import (
    assert_grad_reference_close,
    expect_grad_reference_close,
    expect_group,
)
from gsplat.cuda._wrapper import _make_lazy_cuda_func
from gsplat.losses import (
    create_ssim_window,
    gaussian_density_reg,
    gaussian_scale_reg,
    gaussian_z_scale_reg,
    out_of_bound_loss,
    torch_ssim_loss,
)
from gsplat.losses_fused import FusedGaussianLosses

CUDA_AVAILABLE = torch.cuda.is_available() and has_losses()

N = 1024

_GRAD_INDICES = (0, 2, 3, 4)

_PARAMETERS = (0.8, 0.2, 1e-4, 0.05, 0.5)


def _make_inputs(device, n=N, requires_grad=False):
    """Create random gaussian reg inputs on *device*."""
    torch.manual_seed(42)
    scales = torch.rand(n, 3, device=device, dtype=torch.float32) * 2.0
    densities = torch.rand(n, device=device, dtype=torch.float32)
    z_scales = torch.rand(n, device=device, dtype=torch.float32) * 1.5
    positions = (torch.rand(n, 3, device=device, dtype=torch.float32) - 0.5) * 6.0
    cuboid_dims = torch.rand(n, 3, device=device, dtype=torch.float32) * 4.0 + 0.5
    if requires_grad:
        scales.requires_grad_(True)
        densities.requires_grad_(True)
        z_scales.requires_grad_(True)
        positions.requires_grad_(True)
    return scales, densities, z_scales, positions, cuboid_dims


class TestFusedGaussianLossesFallback:
    """Verify the FusedGaussianLosses module works in fallback (CPU) mode."""

    def test_forward_matches_pytorch(self):
        device = torch.device("cpu")
        scales, densities, z_scales, positions, cuboid_dims = _make_inputs(device)
        threshold = 0.5

        module = FusedGaussianLosses(z_scale_threshold=threshold)
        ls, ld, lz, lo = module(scales, densities, z_scales, positions, cuboid_dims)

        assert torch.allclose(ls, gaussian_scale_reg(scales))
        assert torch.allclose(ld, gaussian_density_reg(densities))
        assert torch.allclose(lz, gaussian_z_scale_reg(z_scales, threshold))
        assert torch.allclose(lo, out_of_bound_loss(positions, cuboid_dims))

    def test_with_visibility(self):
        device = torch.device("cpu")
        scales, densities, z_scales, positions, cuboid_dims = _make_inputs(device)
        visibility = torch.randint(0, 2, (N,), dtype=torch.float32, device=device)
        threshold = 0.5

        module = FusedGaussianLosses(z_scale_threshold=threshold)
        ls, ld, lz, lo = module(
            scales,
            densities,
            z_scales,
            positions,
            cuboid_dims,
            visibility=visibility,
        )

        assert torch.allclose(ls, gaussian_scale_reg(scales, visibility=visibility))
        assert torch.allclose(
            ld, gaussian_density_reg(densities, visibility=visibility)
        )
        # Verify visibility does not affect z_scale and oob losses (the pure-PyTorch
        # helpers don't accept a visibility arg; module should pass through unchanged).
        assert torch.allclose(lz, gaussian_z_scale_reg(z_scales, threshold))
        assert torch.allclose(lo, out_of_bound_loss(positions, cuboid_dims))

    def test_shapes(self):
        device = torch.device("cpu")
        scales, densities, z_scales, positions, cuboid_dims = _make_inputs(device, n=64)
        module = FusedGaussianLosses(z_scale_threshold=0.5)
        ls, ld, lz, lo = module(scales, densities, z_scales, positions, cuboid_dims)

        assert ls.shape == (64, 3)
        assert ld.shape == (64,)
        assert lz.shape == (64,)
        assert lo.shape == (64, 3)

    def test_backward_runs(self):
        device = torch.device("cpu")
        scales, densities, z_scales, positions, cuboid_dims = _make_inputs(
            device, requires_grad=True
        )
        module = FusedGaussianLosses(z_scale_threshold=0.5)
        ls, ld, lz, lo = module(scales, densities, z_scales, positions, cuboid_dims)
        total = ls.sum() + ld.sum() + lz.sum() + lo.sum()
        total.backward()

        assert scales.grad is not None
        assert densities.grad is not None
        assert z_scales.grad is not None
        assert positions.grad is not None


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA or fused losses not available")
class TestFusedGaussianLossesCUDA:
    """Compare the CUDA fused kernel against the pure-PyTorch reference."""

    def test_forward_matches_pytorch(self):
        device = torch.device("cuda")
        scales, densities, z_scales, positions, cuboid_dims = _make_inputs(device)
        threshold = 0.5

        module = FusedGaussianLosses(z_scale_threshold=threshold)
        ls, ld, lz, lo = module(scales, densities, z_scales, positions, cuboid_dims)

        ref_ls = gaussian_scale_reg(scales)
        ref_ld = gaussian_density_reg(densities)
        ref_lz = gaussian_z_scale_reg(z_scales, threshold)
        ref_lo = out_of_bound_loss(positions, cuboid_dims)

        # Pure element-wise fp32 ops, no transcendentals, no fast-math — expect
        # bit-exact parity with the pure-PyTorch reference. If this ever fails, a
        # precision path regressed and we want to see it.
        assert torch.equal(
            ls, ref_ls
        ), f"scale_reg max diff: {(ls - ref_ls).abs().max()}"
        assert torch.equal(
            ld, ref_ld
        ), f"density_reg max diff: {(ld - ref_ld).abs().max()}"
        assert torch.equal(
            lz, ref_lz
        ), f"z_scale_reg max diff: {(lz - ref_lz).abs().max()}"
        assert torch.equal(lo, ref_lo), f"oob max diff: {(lo - ref_lo).abs().max()}"

    def test_forward_with_visibility(self):
        device = torch.device("cuda")
        scales, densities, z_scales, positions, cuboid_dims = _make_inputs(device)
        visibility = torch.randint(0, 2, (N,), dtype=torch.float32, device=device)
        threshold = 0.3

        module = FusedGaussianLosses(z_scale_threshold=threshold)
        ls, ld, lz, lo = module(
            scales,
            densities,
            z_scales,
            positions,
            cuboid_dims,
            visibility=visibility,
        )

        ref_ls = gaussian_scale_reg(scales, visibility=visibility)
        ref_ld = gaussian_density_reg(densities, visibility=visibility)

        assert torch.equal(ls, ref_ls)
        assert torch.equal(ld, ref_ld)
        # Verify visibility does not affect z_scale and oob losses (the pure-PyTorch
        # helpers don't accept a visibility arg; module should pass through unchanged).
        assert torch.equal(lz, gaussian_z_scale_reg(z_scales, threshold))
        assert torch.equal(lo, out_of_bound_loss(positions, cuboid_dims))

    def test_backward_matches_pytorch(self):
        device = torch.device("cuda")
        threshold = 0.5

        # --- pure-PyTorch (Python) gradients ---
        s1, d1, z1, p1, c1 = _make_inputs(device, requires_grad=True)
        ref_ls = gaussian_scale_reg(s1)
        ref_ld = gaussian_density_reg(d1)
        ref_lz = gaussian_z_scale_reg(z1, threshold)
        ref_lo = out_of_bound_loss(p1, c1)
        (ref_ls.sum() + ref_ld.sum() + ref_lz.sum() + ref_lo.sum()).backward()

        # --- CUDA gradients ---
        s2, d2, z2, p2, c2 = _make_inputs(device, requires_grad=True)
        module = FusedGaussianLosses(z_scale_threshold=threshold)
        ls, ld, lz, lo = module(s2, d2, z2, p2, c2)
        (ls.sum() + ld.sum() + lz.sum() + lo.sum()).backward()

        # Backward is pure element-wise fp32 (relu/sign masks times upstream
        # times visibility). Keep bit-exact parity vs the pure-PyTorch
        # path, but use the shared helper so failures report vector
        # diagnostics too.
        for name, actual, expected in (
            ("scales", s2.grad, s1.grad),
            ("densities", d2.grad, d1.grad),
            ("z_scales", z2.grad, z1.grad),
            ("positions", p2.grad, p1.grad),
        ):
            assert_grad_reference_close(
                actual,
                expected,
                rtol=0.0,
                atol=0.0,
                max_rel_l2=0.0,
                max_rel_l1=0.0,
                min_cosine=1.0 - 1e-15,
                max_signed_bias=0.0,
                msg=f"{name} grad",
            )

    def test_zero_threshold_z_scale(self):
        device = torch.device("cuda")
        scales, densities, z_scales, positions, cuboid_dims = _make_inputs(device)
        module = FusedGaussianLosses(z_scale_threshold=0.0)
        _, _, lz, _ = module(scales, densities, z_scales, positions, cuboid_dims)

        # With threshold=0, z_scale_reg = relu(z_scales - 0) = z_scales (all >= 0)
        assert torch.equal(lz, z_scales)

    def test_shapes(self):
        device = torch.device("cuda")
        n = 256
        scales, densities, z_scales, positions, cuboid_dims = _make_inputs(device, n=n)
        module = FusedGaussianLosses(z_scale_threshold=0.5)
        ls, ld, lz, lo = module(scales, densities, z_scales, positions, cuboid_dims)

        assert ls.shape == (n, 3)
        assert ld.shape == (n,)
        assert lz.shape == (n,)
        assert lo.shape == (n, 3)

    def test_empty_input(self):
        device = torch.device("cuda")
        scales = torch.empty(0, 3, device=device)
        densities = torch.empty(0, device=device)
        z_scales = torch.empty(0, device=device)
        positions = torch.empty(0, 3, device=device)
        cuboid_dims = torch.empty(0, 3, device=device)

        module = FusedGaussianLosses(z_scale_threshold=0.5)
        ls, ld, lz, lo = module(scales, densities, z_scales, positions, cuboid_dims)

        assert ls.shape == (0, 3)
        assert ld.shape == (0,)
        assert lz.shape == (0,)
        assert lo.shape == (0, 3)

    def test_production_scale(self):
        """Non-multiple-of-256 N exercises the `idx >= N` grid-boundary guard
        in both kernels and catches register-spill regressions at realistic N.
        """
        device = torch.device("cuda")
        n = 1_000_001  # production scale, also not a multiple of the block size
        scales, densities, z_scales, positions, cuboid_dims = _make_inputs(
            device, n=n, requires_grad=True
        )
        threshold = 0.5

        module = FusedGaussianLosses(z_scale_threshold=threshold)
        ls, ld, lz, lo = module(scales, densities, z_scales, positions, cuboid_dims)
        (ls.sum() + ld.sum() + lz.sum() + lo.sum()).backward()

        assert ls.shape == (n, 3)
        assert ld.shape == (n,)
        assert lz.shape == (n,)
        assert lo.shape == (n, 3)
        assert scales.grad is not None
        assert densities.grad is not None
        assert z_scales.grad is not None
        assert positions.grad is not None

    def test_visibility_none_matches_ones(self):
        """`visibility=None` must be bit-identical to an all-ones tensor —
        both in the forward values and in every backward gradient."""
        device = torch.device("cuda")
        threshold = 0.5

        s1, d1, z1, p1, c1 = _make_inputs(device, requires_grad=True)
        module = FusedGaussianLosses(z_scale_threshold=threshold)
        ls_none, ld_none, lz_none, lo_none = module(s1, d1, z1, p1, c1)
        (ls_none.sum() + ld_none.sum() + lz_none.sum() + lo_none.sum()).backward()

        s2, d2, z2, p2, c2 = _make_inputs(device, requires_grad=True)
        ones = torch.ones(s2.shape[0], device=device, dtype=torch.float32)
        ls_ones, ld_ones, lz_ones, lo_ones = module(s2, d2, z2, p2, c2, visibility=ones)
        (ls_ones.sum() + ld_ones.sum() + lz_ones.sum() + lo_ones.sum()).backward()

        assert torch.equal(ls_none, ls_ones)
        assert torch.equal(ld_none, ld_ones)
        assert torch.equal(lz_none, lz_ones)
        assert torch.equal(lo_none, lo_ones)
        with expect_group("visibility=None vs all-ones gradients"):
            for name, actual, expected in (
                ("scales", s1.grad, s2.grad),
                ("densities", d1.grad, d2.grad),
                ("z_scales", z1.grad, z2.grad),
                ("positions", p1.grad, p2.grad),
            ):
                expect_grad_reference_close(
                    actual,
                    expected,
                    rtol=0.0,
                    atol=0.0,
                    max_rel_l2=0.0,
                    max_rel_l1=0.0,
                    min_cosine=1.0 - 1e-15,
                    max_signed_bias=0.0,
                    msg=f"{name} visibility gradient",
                )

    def test_visibility_shape_N1(self):
        """The pure-PyTorch path accepts visibility as `[N]` or `[N, 1]`; the
        wrapper reshapes before dispatch so the CUDA path matches."""
        device = torch.device("cuda")
        scales, densities, z_scales, positions, cuboid_dims = _make_inputs(device)
        visibility_flat = torch.randint(0, 2, (N,), dtype=torch.float32, device=device)
        visibility_col = visibility_flat.unsqueeze(1)  # [N, 1]

        module = FusedGaussianLosses(z_scale_threshold=0.5)
        ls_flat, ld_flat, _, _ = module(
            scales,
            densities,
            z_scales,
            positions,
            cuboid_dims,
            visibility=visibility_flat,
        )
        ls_col, ld_col, _, _ = module(
            scales,
            densities,
            z_scales,
            positions,
            cuboid_dims,
            visibility=visibility_col,
        )

        assert torch.equal(ls_flat, ls_col)
        assert torch.equal(ld_flat, ld_col)


# Fused wrapping losses


@pytest.fixture
def loss_device():
    pytest.importorskip("gsplat.csrc")
    if not has_losses():
        pytest.skip("compiled fused losses are required")
    return torch.device("cuda:0")


@pytest.fixture
def wrapping_inputs(loss_device, request):
    generator = torch.Generator().manual_seed(17)
    shape = getattr(request, "param", (1, 3, 35, 37))  # Exercise partial tiles.
    batch, _, height, width = shape
    cpu = [
        torch.rand(shape, generator=generator),
        torch.rand(shape, generator=generator),
        torch.rand(batch, height, width, generator=generator),
        torch.randn(shape, generator=generator),
        F.normalize(torch.randn(shape, generator=generator), dim=1),
        torch.rand(batch, height, width, generator=generator),
    ]
    cpu[4][:, :, 8:11, 8:11] = 0  # Invalid target normals must have zero gradients.
    uploaded = [
        stage_image_for_rendering(
            tensor.unsqueeze(1) if tensor.ndim == 3 else tensor, loss_device
        ).view(tensor.shape)
        for tensor in cpu
    ]
    return cpu, uploaded


def _normal_mask(inputs, strict):
    mask = inputs[5] >= 0.5
    normal_mask = mask & (inputs[4].square().sum(dim=1) > 0)
    if strict:
        stencil = torch.zeros_like(mask)
        stencil[:, 1:-1, 1:-1] = (
            mask[:, :-2, 1:-1]
            & mask[:, 2:, 1:-1]
            & mask[:, 1:-1, :-2]
            & mask[:, 1:-1, 2:]
        )
        normal_mask = normal_mask & stencil
    return normal_mask


def _reference(inputs, strict, axis_normals=None, normal_weight=0.05, axis_weight=0.0):
    rgb, target_rgb, variance, normals, target_normals, alpha = inputs
    window = create_ssim_window(11, rgb.shape[1])
    loss = 0.8 * F.l1_loss(rgb, target_rgb)
    loss = loss + 0.2 * (1 - torch_ssim_loss(rgb, target_rgb, window).mean())
    mask = alpha >= 0.5
    loss = loss + 1e-4 * (variance * mask).sum() / mask.sum().clamp_min(1)
    normal_mask = _normal_mask(inputs, strict)
    error = 1 - (F.normalize(normals, dim=1, eps=1e-8) * target_normals).sum(dim=1)
    loss = loss + normal_weight * (
        error * normal_mask
    ).sum() / normal_mask.sum().clamp_min(1)
    if axis_normals is not None:
        axis_error = 1 - (
            F.normalize(axis_normals, dim=1, eps=1e-8) * target_normals
        ).sum(dim=1)
        loss = loss + axis_weight * (
            axis_error * normal_mask
        ).sum() / normal_mask.sum().clamp_min(1)
    return loss


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "with_axis,needs_grad",
    [(False, mask) for mask in itertools.product([False, True], repeat=4)]
    + [(True, mask) for mask in itertools.product([False, True], repeat=5)],
)
def test_requested_gradients_match_reference(
    wrapping_inputs, strict, with_axis, needs_grad
):
    cpu, inputs = wrapping_inputs
    reference_inputs = [
        tensor.detach().requires_grad_(i in _GRAD_INDICES)
        for i, tensor in enumerate(cpu)
    ]
    reference_axis = None
    axis = None
    axis_weight = 0.07 if with_axis else 0.0
    if with_axis:
        reference_axis = torch.randn(
            cpu[3].shape, generator=torch.Generator().manual_seed(31)
        ).requires_grad_()
        axis = stage_image_for_rendering(reference_axis.detach(), inputs[0].device)
        axis.requires_grad_(needs_grad[4])
    expected_loss = _reference(
        reference_inputs, strict, reference_axis, axis_weight=axis_weight
    )
    ref_leaves = [reference_inputs[i] for i in _GRAD_INDICES]
    if with_axis:
        ref_leaves.append(reference_axis)
    expected_grads = torch.autograd.grad(expected_loss * -1.7, ref_leaves)
    for index, needed in zip(_GRAD_INDICES, needs_grad[:4]):
        inputs[index].requires_grad_(needed)

    # Native outputs expose unnecessary gradient allocation that autograd hides.
    forward_extra = (axis, axis_weight) if with_axis else ()
    backward_extra = (axis, axis_weight, needs_grad[4]) if with_axis else ()
    with torch.no_grad():
        loss, error, dmu, dsigma, dcross, stats = _make_lazy_cuda_func(
            "fused_wrapping_loss"
        )(*inputs, *_PARAMETERS, strict, False, with_axis, *forward_extra)
        gradients = torch.ops.gsplat.fused_wrapping_loss_bwd(
            *inputs,
            stats,
            dmu,
            dsigma,
            dcross,
            torch.full_like(loss, -1.7),
            *_PARAMETERS,
            strict,
            False,
            *needs_grad[:4],
            *backward_extra,
        )
    torch.testing.assert_close(loss.cpu(), expected_loss.detach(), rtol=2e-4, atol=1e-6)
    for actual, expected, needed in zip(gradients, expected_grads, needs_grad):
        if needed:
            torch.testing.assert_close(actual.cpu(), expected, rtol=2e-4, atol=1e-7)
        else:
            assert actual is None
    if not with_axis:
        assert gradients[4] is None
    else:
        # Adding the axis term must not change the unweighted normal-error map.
        expected_error = 1 - (F.normalize(cpu[3], dim=1, eps=1e-8) * cpu[4]).sum(dim=1)
        expected_error = torch.where(
            _normal_mask(cpu, strict), expected_error, float("nan")
        )
        torch.testing.assert_close(
            error.cpu(), expected_error, rtol=2e-4, atol=1e-6, equal_nan=True
        )

    if any(needs_grad):
        kwargs = dict(strict_normal_stencil_alpha=strict)
        if with_axis:
            kwargs.update(
                axis_normals=axis, axis_weight=axis_weight, return_pixel_error=True
            )
        result = fused_wrapping_loss(*inputs, **kwargs)
        if with_axis:
            loss, error = result
            assert not error.requires_grad
        else:
            loss = result
        (loss * -1.7).backward()
        leaves = [inputs[i] for i in _GRAD_INDICES] + ([axis] if with_axis else [])
        for tensor, expected, needed in zip(leaves, expected_grads, needs_grad):
            if needed:
                torch.testing.assert_close(
                    tensor.grad.cpu(), expected, rtol=2e-4, atol=1e-7
                )
            else:
                assert tensor.grad is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_target_normal_gradient_reaches_its_source(wrapping_inputs):
    cpu, inputs = wrapping_inputs
    source = inputs[4].detach().requires_grad_()
    inputs[4] = source * 0.75
    loss = fused_wrapping_loss(*inputs, strict_normal_stencil_alpha=False)
    loss.backward()

    reference_source = cpu[4].detach().requires_grad_()
    reference_inputs = list(cpu)
    reference_inputs[4] = reference_source * 0.75
    _reference(reference_inputs, strict=False).backward()
    torch.testing.assert_close(
        source.grad.cpu(), reference_source.grad, rtol=2e-4, atol=1e-7
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize(
    "wrapping_inputs", [(1, 3, 15, 19), (1, 3, 324, 324)], indirect=True
)
def test_noncontiguous_inputs_with_idle_image_shards(wrapping_inputs):
    # One tile row leaves idle GPUs with any multi-GPU configuration. The
    # reported 324x324 case now has balanced, uneven row counts on eight GPUs.
    cpu, inputs = wrapping_inputs
    for index in (0, 3, 4):
        inputs[index] = (
            inputs[index].permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
        )
        assert not inputs[index].is_contiguous()
    for index in _GRAD_INDICES:
        inputs[index].requires_grad_()
        cpu[index].requires_grad_()

    loss, error = fused_wrapping_loss(*inputs, return_pixel_error=True)
    (loss * -1.7).backward()
    expected_loss = _reference(cpu, strict=True)
    (expected_loss * -1.7).backward()

    torch.testing.assert_close(loss.cpu(), expected_loss.detach(), rtol=2e-4, atol=1e-6)
    for index in _GRAD_INDICES:
        torch.testing.assert_close(
            inputs[index].grad.cpu(), cpu[index].grad, rtol=2e-4, atol=1e-7
        )
    expected_error = 1 - (F.normalize(cpu[3], dim=1, eps=1e-8) * cpu[4]).sum(dim=1)
    expected_error = torch.where(
        _normal_mask(cpu, strict=True), expected_error, float("nan")
    )
    assert not error.requires_grad
    torch.testing.assert_close(
        error.cpu(), expected_error.detach(), rtol=2e-4, atol=1e-6, equal_nan=True
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize(
    "normal_weight,axis_weight", [(0.0, 0.07), (0.05, 0.0), (0.05, 0.07)]
)
@pytest.mark.parametrize("empty_mask", [False, True])
def test_axis_loss_shared_target_and_degenerate_normals(
    loss_device, normal_weight, axis_weight, empty_mask
):
    generator = torch.Generator().manual_seed(91)
    shape = (2, 3, 19, 21)  # Batched reductions across tile-row boundaries.
    cpu = [
        torch.rand(shape, generator=generator),
        torch.rand(shape, generator=generator),
        torch.rand(2, 19, 21, generator=generator),
        torch.randn(shape, generator=generator),
        F.normalize(torch.randn(shape, generator=generator), dim=1),
        torch.zeros(2, 19, 21) if empty_mask else torch.ones(2, 19, 21),
    ]
    axis_cpu = torch.randn(shape, generator=generator)
    axis_cpu[:, :, 4, 4] = 0
    axis_cpu[:, :, 5, 5] = 1e-10  # Match the normalize epsilon's clamped branch.
    cpu[4][:, :, 6, 6] = 0
    cpu[5][1, 10:, :] = 0  # Unequal valid counts per image/GPU.

    def upload(tensor):
        return stage_image_for_rendering(
            tensor.unsqueeze(1) if tensor.ndim == 3 else tensor, loss_device
        ).view(tensor.shape)

    inputs = [upload(tensor) for tensor in cpu]
    axis = upload(axis_cpu).requires_grad_()
    source = inputs[4].detach().requires_grad_()
    inputs[4] = source * 0.75
    loss = fused_wrapping_loss(
        *inputs,
        axis_normals=axis,
        axis_weight=axis_weight,
        normal_weight=normal_weight,
        strict_normal_stencil_alpha=False,
    )
    (loss * 0.3).backward()
    reference_source = cpu[4].detach().requires_grad_()
    cpu[4] = reference_source * 0.75
    reference_axis = axis_cpu.requires_grad_()
    expected = _reference(cpu, False, reference_axis, normal_weight, axis_weight)
    (expected * 0.3).backward()
    torch.testing.assert_close(loss.cpu(), expected.detach(), rtol=2e-4, atol=1e-6)
    torch.testing.assert_close(
        axis.grad.cpu(), reference_axis.grad, rtol=2e-4, atol=1e-7
    )
    torch.testing.assert_close(
        source.grad.cpu(), reference_source.grad, rtol=2e-4, atol=1e-7
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_axis_loss_requires_matching_map(wrapping_inputs):
    _, inputs = wrapping_inputs
    with pytest.raises(RuntimeError, match="axis_normals is required"):
        fused_wrapping_loss(*inputs, axis_weight=0.05)
    with pytest.raises(RuntimeError, match="axis_normals must be"):
        fused_wrapping_loss(*inputs, axis_normals=inputs[3][:, :2], axis_weight=0.05)
    with pytest.raises(RuntimeError, match="weights must be"):
        fused_wrapping_loss(*inputs, axis_normals=inputs[3], axis_weight=-0.05)
