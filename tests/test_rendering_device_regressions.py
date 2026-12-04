"""Hardware-free regressions for device routing and XPU projection autograd."""

import pytest
import torch


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("culled_z", [0.0, -1.0, 0.005, 0.01, 1e-30, 100.0])
def test_xpu_culled_projection_has_zero_finite_gradients(monkeypatch, packed, culled_z):
    from gsplat.cuda._math import _quat_scale_to_covar_preci
    from gsplat.cuda._torch_impl import _fully_fused_projection
    from gsplat.xpu import rendering

    # Exercise the real XPU orchestration on CPU; only native compositing is
    # replaced with a loss over the visible inputs selected by its tile IDs.
    def visible_outputs(means2d, conics, opacities, colors, backgrounds,
                        offsets, ids, width, height):
        visible = ids.unique()
        return means2d.reshape(-1, 2)[visible], conics.reshape(-1, 3)[visible]

    monkeypatch.setattr(rendering._Rasterize, "apply", visible_outputs)
    means = torch.tensor([[0., 0., 3.], [0., 0., culled_z]], requires_grad=True)
    quats = torch.tensor([[1., 0., 0., 0.]] * 2, requires_grad=True)
    scales = torch.full((2, 3), .2, requires_grad=True)
    view = torch.eye(4)[None]
    K = torch.tensor([[[20., 0., 4.5], [0., 20., 4.5], [0., 0., 1.]]])
    options = dict(means=means, quats=quats, scales=scales,
                   opacities=torch.full((2,), .5), colors=torch.ones(2, 3),
                   viewmats=view, Ks=K, width=9, height=9, backgrounds=None,
                   sh_degree=None, eps2d=.3, near_plane=.01, far_plane=10.,
                   radius_clip=0., packed=packed)
    projected, conics, meta = rendering._render(options)
    assert torch.isfinite(projected).all()
    assert torch.isfinite(conics).all()
    if packed:
        assert meta['gaussian_ids'].tolist() == [0]
    else:
        assert meta['radii'][0, 1].tolist() == [0, 0]
    (projected.sum() + conics.sum()).backward()

    # The valid Gaussian must retain both its projection and its derivatives.
    reference = [t[:1].detach().clone().requires_grad_() for t in (means, quats, scales)]
    covars, _ = _quat_scale_to_covar_preci(reference[1], reference[2], compute_preci=False)
    _, ref_means2d, _, ref_conics, _ = _fully_fused_projection(
        reference[0], covars, view, K, 9, 9, far_plane=10.)
    torch.testing.assert_close(projected, ref_means2d.reshape(-1, 2))
    torch.testing.assert_close(conics, ref_conics.reshape(-1, 3))
    (ref_means2d.sum() + ref_conics.sum()).backward()
    for actual, expected in zip((means, quats, scales), reference):
        assert torch.isfinite(actual.grad).all()
        torch.testing.assert_close(actual.grad[1], torch.zeros_like(actual.grad[1]), rtol=0, atol=0)
        torch.testing.assert_close(actual.grad[:1], expected.grad)


def test_cuda_covars_ignore_cpu_quat_scale_placeholders(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch._subclasses import fake_tensor
    from gsplat import rendering

    # This test never executes CUDA; avoid FakeTensor's eager device-context
    # initialization, which fails on XPU-only and CPU-only PyTorch builds.
    monkeypatch.setattr(fake_tensor, 'init_gpu_context', lambda device: None)

    class ReachedNative(Exception):
        pass

    def native(means, covars, quats, scales, *args):
        assert means.device.type == covars.device.type == 'cuda'
        assert covars.shape == (1, 6)
        assert quats is None
        assert scales is None
        raise ReachedNative

    def lazy_func(name):
        assert name == 'rasterization_3dgs'
        return native

    # Only the native boundary and lazy CUDA parameter constructors are mocked.
    monkeypatch.setattr(rendering, '_make_lazy_cuda_func', lazy_func)
    monkeypatch.setattr(rendering, '_make_lazy_cuda_obj', lambda name: object())
    monkeypatch.setattr(rendering, '_renderer_config_type', lambda config: object())
    monkeypatch.setattr(rendering, 'FThetaCameraDistortionParameters', object)
    monkeypatch.setattr(rendering, 'UnscentedTransformParameters', object)
    with FakeTensorMode():
        args = [torch.empty(shape, device='cuda') for shape in
                [(1, 3), (1, 4), (1, 3), (1,), (1, 3), (1, 4, 4), (1, 3, 3)]]
        args[1] = torch.empty((1, 4), device='cpu')
        args[2] = torch.empty((1, 3), device='cpu')
        covars = torch.empty((1, 3, 3), device='cuda')
        with pytest.raises(ReachedNative):
            rendering.rasterization(*args, 9, 9, covars=covars)

        # Effective mixed-device inputs must still be rejected.
        with pytest.raises(ValueError, match='same device'):
            rendering.rasterization(*args, 9, 9)
        with pytest.raises(ValueError, match='same device'):
            rendering.rasterization(*args, 9, 9, covars=torch.empty((1, 3, 3)))
