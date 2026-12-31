"""End-to-end XPU culling and current-stream regression coverage."""
import pytest
import torch
from gsplat import rasterization

pytestmark = pytest.mark.skipif(not torch.xpu.is_available(), reason="requires Intel XPU")


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("side_stream", [False, True])
def test_culled_gradients_and_current_stream(packed, side_stream):
    def run():
        means = torch.tensor([[0., 0., 3.], [0., 0., 0.], [0., 0., 1e-30]],
                             device="xpu", requires_grad=True)
        quats = torch.tensor([[1., 0., 0., 0.]] * 3, device="xpu", requires_grad=True)
        scales = torch.full((3, 3), .2, device="xpu", requires_grad=True)
        opacities = torch.full((3,), .5, device="xpu", requires_grad=True)
        colors = torch.full((3, 3), .7, device="xpu", requires_grad=True)
        view = torch.eye(4, device="xpu")[None]
        K = torch.tensor([[[20., 0., 4.5], [0., 20., 4.5], [0., 0., 1.]]], device="xpu")
        image, alpha, _ = rasterization(means, quats, scales, opacities, colors,
                                        view, K, 9, 9, packed=packed)
        (image.square().sum() + .37 * alpha.sum()).backward()
        gradients = [x.grad.detach().clone() for x in (means, quats, scales, opacities, colors)]
        return image.detach(), alpha.detach(), gradients

    # Compile/warm up on the default stream, then compare a fresh execution.
    expected_image, expected_alpha, expected_grads = run()
    stream = torch.xpu.Stream() if side_stream else torch.xpu.current_stream()
    stream.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(stream):
        image, alpha, grads = run()
    torch.xpu.current_stream().wait_stream(stream)
    torch.testing.assert_close(image, expected_image)
    torch.testing.assert_close(alpha, expected_alpha)
    assert torch.isfinite(image).all() and torch.isfinite(alpha).all()
    for actual, expected in zip(grads, expected_grads):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual[1:], torch.zeros_like(actual[1:]), rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
