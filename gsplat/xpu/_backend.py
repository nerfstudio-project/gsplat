"""Optional SYCL extension. Imported only by XPU rasterization.

CUDA-only import/install never probes a SYCL compiler or loads this module.
"""
from functools import lru_cache
from pathlib import Path
import os
import shutil
import re
import subprocess


@lru_cache(maxsize=1)
def get_backend():
    import torch

    if not torch.xpu.is_available():
        raise RuntimeError("gsplat XPU requires an available Intel GPU and an XPU PyTorch wheel")
    if shutil.which("icpx") is None:
        raise RuntimeError("gsplat XPU requires Intel oneAPI icpx on PATH; source oneAPI setvars.sh before rendering")
    # Different SYCL runtime ABIs cannot exchange PyTorch's native queue.
    # In particular, oneAPI 2026 links libsycl.so.9 while 2025 wheels use .8.
    compiler = subprocess.run(["icpx", "--version"], check=True,
                              capture_output=True, text=True).stdout
    match = re.search(r"(\d{4})\.(\d+)\.\d+", compiler)
    xpu_version = str(torch.version.xpu)
    expected = (int(xpu_version[:4]), int(xpu_version[4:6]))
    if match is None or tuple(map(int, match.groups())) != expected:
        raise RuntimeError(
            f"gsplat XPU requires oneAPI {expected[0]}.{expected[1]} matching "
            "torch.version.xpu; select that compiler with PATH and SYCL_HOME "
            "and use a fresh TORCH_EXTENSIONS_DIR")
    # Import only after real compiler validation: cpp_extension caches paths.
    from torch.utils.cpp_extension import load
    return load(
        name="gsplat_xpu_tiled",
        sources=[str(Path(__file__).parent / "csrc" / "rasterize.sycl")],
        extra_cflags=["-O3"],
        extra_sycl_cflags=["-O3", "-std=c++17"],
        with_sycl=True,
        verbose=os.environ.get("GSPLAT_XPU_VERBOSE", "0") == "1",
    )
