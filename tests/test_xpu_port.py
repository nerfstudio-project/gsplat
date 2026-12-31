"""B60 integration gates; run explicitly, not substituted by CPU tests."""
import sys
import pytest
import torch
from gsplat import rasterization

pytestmark = pytest.mark.skipif(not torch.xpu.is_available(), reason='requires Intel XPU')


def scene():
    d = 'xpu'
    means = torch.tensor([[0., 0., 3.]], device=d, requires_grad=True)
    quats = torch.tensor([[1., 0., 0., 0.]], device=d, requires_grad=True)
    scales = torch.tensor([[.2, .25, .3]], device=d, requires_grad=True)
    opa = torch.tensor([.5], device=d, requires_grad=True)
    rgb = torch.tensor([[.8, .3, .1]], device=d, requires_grad=True)
    view = torch.eye(4, device=d)[None]
    K = torch.tensor([[[20., 0., 4.5], [0., 20., 4.5], [0., 0., 1.]]], device=d)
    return means, quats, scales, opa, rgb, view, K


def test_public_xpu_single_gaussian_forward():
    args = scene()
    image, alpha, meta = rasterization(*args, 9, 9)
    torch.testing.assert_close(alpha[0, 4, 4, 0], args[3][0])
    torch.testing.assert_close(image[0, 4, 4], args[4][0] * args[3][0])
    assert image.device.type == 'xpu'
    assert 'gsplat.xpu._backend' in sys.modules
    assert 'gsplat.cuda._backend' not in sys.modules
