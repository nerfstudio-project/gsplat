"""Native B60 gates; CPU hosts skip, the hardware runner asserts B60 first."""
import pytest
import torch
from gsplat import rasterization, DefaultStrategy
from gsplat.xpu.rendering import tile_intersections, _Rasterize

pytestmark = pytest.mark.skipif(not torch.xpu.is_available(), reason='requires Intel XPU')


def scene(device='xpu', count=3, sh=False):
    torch.manual_seed(123)
    means = torch.randn(count, 3) * .12
    means[:, 2] += 3
    quats = torch.randn(count, 4)
    scales = torch.rand(count, 3) * .1 + .12
    opa = torch.rand(count) * .3 + .25
    rgb = torch.rand(count, 16, 3) * .15 if sh else torch.rand(count, 3)
    inputs = [t.to(device).requires_grad_() for t in (means, quats, scales, opa, rgb)]
    view = torch.eye(4).repeat(2, 1, 1)
    view[1, 0, 3] = .15
    K = torch.tensor([[[25., 0., 8.5], [0., 26., 7.5], [0., 0., 1.]]]).expand(2, 3, 3).clone()
    return (*inputs, view.to(device), K.to(device))


def reference(m, c, o, rgb, bg, offsets, ids, w, h):
    """Slow independent per-pixel CPU autograd oracle (tests only)."""
    C = bg.shape[0]
    m, c, o, rgb = m.reshape(-1, 2), c.reshape(-1, 3), o.flatten(), rgb.reshape(-1, 3)
    outputs, alphas = [], []
    tw, th = (w + 15) // 16, (h + 15) // 16
    for cam in range(C):
        for y in range(h):
            for x in range(w):
                tile = cam * tw * th + (y // 16) * tw + x // 16
                T = m.new_ones(())
                color = bg[cam] * 0
                for idx in ids[offsets[tile]:offsets[tile + 1]].tolist():
                    dx, dy = x + .5 - m[idx, 0], y + .5 - m[idx, 1]
                    sigma = .5 * (c[idx, 0] * dx**2 + c[idx, 2] * dy**2) + c[idx, 1] * dx * dy
                    a = (o[idx] * torch.exp(-sigma)).clamp(max=.99)
                    if sigma < 0 or a < 1 / 255:
                        continue
                    if T * (1 - a) <= 1e-4:
                        break
                    color = color + T * a * rgb[idx]
                    T = T * (1 - a)
                outputs.append(color + T * bg[cam])
                alphas.append(1 - T)
    return torch.stack(outputs).reshape(C, h, w, 3), torch.stack(alphas).reshape(C, h, w, 1)


@pytest.mark.parametrize('count,opacity', [(3, .4), (270, .005), (270, .95), (0, .4)])
def test_native_projected_forward_backward_against_cpu_oracle(count, opacity):
    torch.manual_seed(7)
    cpu = [torch.tensor([[2.2, 1.8]]).expand(count, 2).clone(),
           torch.tensor([[.13, .017, .11]]).expand(count, 3).clone(),
           torch.full((count,), opacity), torch.rand(count, 3), torch.rand(1, 3)]
    cpu = [t.requires_grad_() for t in cpu]
    xpu = [t.detach().to('xpu').requires_grad_() for t in cpu]
    offsets = torch.tensor([0, count], dtype=torch.long)
    ids = torch.arange(count)
    image, alpha = _Rasterize.apply(*xpu, offsets.to('xpu'), ids.to('xpu'), 5, 4)
    expected, ea = reference(*cpu, offsets, ids, 5, 4)
    torch.testing.assert_close(image.cpu(), expected, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(alpha.cpu(), ea, atol=2e-5, rtol=2e-4)
    weight = torch.linspace(.1, 1.2, image.numel()).reshape(image.shape)
    ((image * weight.to('xpu')).sum() + .37 * alpha.sum()).backward()
    ((expected * weight).sum() + .37 * ea.sum()).backward()
    for gpu, host in zip(xpu, cpu):
        expected_grad = host.grad if host.grad is not None else torch.zeros_like(host)
        torch.testing.assert_close(gpu.grad.cpu(), expected_grad, atol=8e-5, rtol=4e-3)


@pytest.mark.parametrize('packed', [False, True])
@pytest.mark.parametrize('sh_degree', [None, 0, 3])
def test_full_parameter_gradients_and_packed_equivalence(packed, sh_degree):
    from gsplat.cuda._math import _quat_scale_to_covar_preci
    from gsplat.cuda._torch_impl import _fully_fused_projection, _spherical_harmonics
    args = scene(sh=sh_degree is not None)
    bg = torch.tensor([[.15, .2, .25], [.3, .2, .1]], device='xpu', requires_grad=True)
    image, alpha, meta = rasterization(*args, 17, 15, packed=packed, sh_degree=sh_degree, backgrounds=bg)
    meta['means2d'].retain_grad()
    (image.square().sum() + .37 * alpha.sum()).backward()
    cpu = [t.detach().cpu().requires_grad_(i < 5) for i, t in enumerate(args)]
    means, quats, scales, opa, rgb, view, K = cpu
    covariance, _ = _quat_scale_to_covar_preci(quats, scales, compute_preci=False, triu=False)
    radii, m, depths, c, _ = _fully_fused_projection(means, covariance, view, K, 17, 15)
    offsets, ids = tile_intersections(m.detach(), radii, depths.detach(), 17, 15, 16)
    if sh_degree is not None:
        camera_pos = -(view[:, :3, :3].transpose(-1, -2) @ view[:, :3, 3:4]).squeeze(-1)
        rgb = (_spherical_harmonics(sh_degree, means[None] - camera_pos[:, None], rgb) + .5).clamp_min(0)
    else:
        rgb = rgb.expand(2, -1, -1)
    b = bg.detach().cpu().requires_grad_()
    expected, ea = reference(m, c, opa.expand(2, -1), rgb, b, offsets, ids, 17, 15)
    (expected.square().sum() + .37 * ea.sum()).backward()
    torch.testing.assert_close(image.cpu(), expected, atol=2e-5, rtol=2e-4)
    for gpu, host in zip(args[:5], cpu[:5]):
        assert torch.isfinite(gpu.grad).all()
        torch.testing.assert_close(gpu.grad.cpu(), host.grad, atol=2e-3, rtol=5e-3)
    torch.testing.assert_close(bg.grad.cpu(), b.grad, atol=2e-3, rtol=5e-3)
    assert meta['means2d'].grad is not None


@pytest.mark.parametrize('packed', [False, True])
def test_default_strategy_grow_prune_optimizer_state(packed):
    means, quats, scales, opa, rgb, view, K = scene(count=4)
    params = torch.nn.ParameterDict(dict(means=torch.nn.Parameter(means.detach()),
        quats=torch.nn.Parameter(quats.detach()), scales=torch.nn.Parameter(scales.detach().log()),
        opacities=torch.nn.Parameter(torch.logit(opa.detach())), colors=torch.nn.Parameter(rgb.detach())))
    params['opacities'].data[3] = -20
    optimizers = {k: torch.optim.Adam([p], lr=1e-3) for k, p in params.items()}
    strategy = DefaultStrategy(refine_start_iter=0, refine_every=1, grow_grad2d=0,
                               grow_scale3d=1, verbose=True)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()
    for step in (1, 2):
        image, alpha, meta = rasterization(params['means'], params['quats'], params['scales'].exp(),
            params['opacities'].sigmoid(), params['colors'], view, K, 17, 15, packed=packed)
        strategy.step_pre_backward(params, optimizers, state, step, meta)
        image.square().mean().backward()
        for optimizer in optimizers.values():
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, optimizers, state, step, meta, packed=packed)
    assert len(params['means']) > 4
    assert params['opacities'].sigmoid().min() > strategy.prune_opa
    for key, optimizer in optimizers.items():
        p = params[key]
        assert optimizer.param_groups[0]['params'][0] is p
        assert optimizer.state[p]['exp_avg'].shape == p.shape
        assert torch.isfinite(p).all()
