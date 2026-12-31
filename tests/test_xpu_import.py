"""Hardware-free import/routing gates."""
import os
import subprocess
import sys


def test_import_does_not_load_any_native_backend():
    proc = subprocess.run([sys.executable, '-c',
        "import sys, gsplat; assert 'gsplat.cuda._backend' not in sys.modules; assert 'gsplat.xpu._backend' not in sys.modules"],
        capture_output=True, text=True, env=os.environ.copy())
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_xpu_rejects_fisheye_before_native_loading():
    import pytest
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from gsplat import rasterization
    with FakeTensorMode():
        args = [torch.empty(s, device='xpu') for s in
                [(1, 3), (1, 4), (1, 3), (1,), (1, 3), (1, 4, 4), (1, 3, 3)]]
        with pytest.raises(NotImplementedError, match='camera_model'):
            rasterization(*args, 8, 8, camera_model='fisheye')


def test_mixed_devices_rejected_without_native_loading():
    import pytest
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from gsplat import rasterization
    with FakeTensorMode():
        args = [torch.empty(s, device='xpu') for s in
                [(1, 3), (1, 4), (1, 3), (1,), (1, 3), (1, 4, 4), (1, 3, 3)]]
        args[4] = torch.empty((1, 3), device='cpu')
        with pytest.raises(ValueError, match='same device'):
            rasterization(*args, 8, 8)
        args[0] = torch.empty((1, 3), device='cpu')
        with pytest.raises(ValueError, match='same device'):
            rasterization(*args, 8, 8)


def test_xpu_compiler_abi_mismatch_rejected_before_build(monkeypatch):
    import types
    import subprocess
    import pytest
    import torch
    import torch.utils.cpp_extension
    from gsplat.xpu import _backend
    monkeypatch.setattr(torch.xpu, 'is_available', lambda: True)
    monkeypatch.setattr(torch.version, 'xpu', 20250302)
    # Rejected compilers must not initialize PyTorch's cached toolchain paths.
    monkeypatch.setitem(sys.modules, 'torch.utils.cpp_extension', None)
    monkeypatch.setattr(_backend.shutil, 'which', lambda name: '/fake/icpx')
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw:
                        types.SimpleNamespace(stdout='Intel(R) oneAPI DPC++/C++ Compiler 2026.1.1', returncode=0))
    def unexpected_build(**kwargs):
        pytest.fail('compiler mismatch must be rejected before extension loading')
    monkeypatch.setattr(torch.utils.cpp_extension, 'load', unexpected_build)
    _backend.get_backend.cache_clear()
    with pytest.raises(RuntimeError, match=r'2025\.3'):
        _backend.get_backend()


def test_lazy_cuda_classes_preserve_class_access_and_instance_checks(monkeypatch):
    import gsplat.cuda._wrapper as wrapper
    class Native:
        marker = 42
        def __init__(self, value):
            self.value = value
    calls = []
    monkeypatch.setattr(wrapper, '_make_lazy_cuda_cls',
                        lambda name: calls.append(name) or Native)
    Lazy = wrapper.UnscentedTransformParameters
    assert calls == []
    assert Lazy.marker == 42
    instance = Lazy(7)
    assert instance.value == 7 and isinstance(instance, Native)
    assert isinstance(instance, Lazy) and issubclass(Native, Lazy)


def test_xpu_rejects_2dgs_and_mcmc_before_native_loading():
    import pytest
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from gsplat import rasterization_2dgs, MCMCStrategy
    with FakeTensorMode():
        args = [torch.empty(s, device='xpu') for s in
                [(1, 3), (1, 4), (1, 3), (1,), (1, 3), (1, 4, 4), (1, 3, 3)]]
        with pytest.raises(NotImplementedError, match='2DGS'):
            rasterization_2dgs(*args, 8, 8)
        params = dict(zip(('means', 'quats', 'scales', 'opacities'), args[:4]))
        with pytest.raises(NotImplementedError, match='MCMC'):
            MCMCStrategy().step_post_backward(params, {}, {}, 1, {}, lr=.001)


def test_tile_intersections_are_sorted_on_tensor_device():
    import torch
    import gsplat.xpu.rendering as r
    assert hasattr(r, 'tile_intersections'), 'missing GPU tile scheduling'
    means = torch.tensor([[[8., 8.], [8., 8.]]])
    radii = torch.tensor([[[2, 2], [2, 2]]])
    depths = torch.tensor([[3., 2.]])
    offsets, ids = r.tile_intersections(means, radii, depths, 16, 16, 8)
    assert offsets.tolist() == [0, 2, 4, 6, 8]
    assert ids.tolist() == [1, 0, 1, 0, 1, 0, 1, 0]


def test_xpu_rejects_unsupported_options_before_native_loading():
    import pytest
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from gsplat import rasterization
    bad = {'with_ut': True, 'with_eval3d': True, 'absgrad': True,
           'sparse_grad': True, 'distributed': True, 'segmented': True,
           'render_mode': 'RGB+D', 'rasterize_mode': 'antialiased',
           'return_normals': True, 'global_z_order': False,
           'tile_size': 8, 'extra_signals_sh_degree': 3}
    with FakeTensorMode():
        args = [torch.empty(s, device='xpu') for s in
                [(1, 3), (1, 4), (1, 3), (1,), (1, 3), (1, 4, 4), (1, 3, 3)]]
        for name, value in bad.items():
            with pytest.raises(NotImplementedError, match=name):
                rasterization(*args, 8, 8, **{name: value})
