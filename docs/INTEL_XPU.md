# Intel XPU standard 3DGS

`gsplat.rasterization` selects the backend from `means.device`. Put every input
(including cameras, intrinsics and optional backgrounds) on the same XPU device.
CUDA kernels are unchanged; importing gsplat does not load either native backend.

## Installation

Use an XPU-enabled PyTorch build and a compatible Intel oneAPI DPC++ compiler.
The compiler **year/minor must match `torch.version.xpu`**. For example,
`20250302` requires the 2025.3 compiler family, not the latest 2026 package.
The latter uses a different SYCL runtime ABI and cannot consume PyTorch's queue.

For a 2025.3 wheel, after installing Intel's official compiler package:

```sh
export SYCL_HOME=/opt/intel/oneapi/compiler/2025.3
export PATH="$SYCL_HOME/bin:$PATH"
# Prefer the PyTorch environment's runtime to unrelated oneAPI installations.
TORCH_RUNTIME_LIB=$(python -c 'import sys; print(sys.prefix + "/lib")')
export LD_LIBRARY_PATH="$TORCH_RUNTIME_LIB:$SYCL_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_EXTENSIONS_DIR="$HOME/.cache/gsplat-xpu-2025.3"
BUILD_NO_CUDA=1 pip install --no-build-isolation .
```

Set `GSPLAT_XPU_VERBOSE=1` for JIT build diagnostics. The SYCL source ships in
wheels and source distributions. It is compiled lazily on the first XPU render;
a CUDA-only installation needs no SYCL compiler. Use a fresh extension cache
after changing compiler/runtime families.

## Supported scope

- Unbatched float32 Gaussian positions, quaternion rotations, scales and opacity.
- Batched pinhole perspective cameras, RGB or SH coefficients (degrees 0–3).
- Classic RGB rendering, optional backgrounds, alpha, packed or dense metadata.
- Gradients for positions, quaternion rotations, scales, opacity, RGB/SH and
  backgrounds, with ordinary PyTorch optimizers and stock `DefaultStrategy`.
- Native 16×16 tiled SYCL forward and backward, with shared-memory attribute
  batches and atomic gradient accumulation. Projection and SH use PyTorch XPU
  tensor operations. Sparse tile scheduling also uses device tensor operations;
  dynamically sized `nonzero`/`repeat_interleave` allocations may synchronize
  the host. There is no Python pixel/Gaussian compositing loop or N×H×W tape.

Unsupported options raise an error instead of silently falling back to CUDA:
2DGS, MCMC, 3DGUT/unscented transforms, advanced/distorted/rolling-shutter
cameras, distributed rendering, sparse gradients, absgrad, antialiasing, depth
outputs, normals, extra signals, arbitrary feature channels and non-16 tile sizes.

## Verification

Run `python -m pytest -o addopts='' tests/test_xpu_import.py` on any host.
Hardware tests (`tests/test_xpu_port.py`, `tests/test_xpu_native.py`) skip without
an XPU; skipping is not hardware verification. They compare native forward and
backward to a CPU tensor oracle, including multi-batch tiles and early
termination, and exercise packed/dense full-parameter gradients and strategy
population/optimizer-state updates.

`scripts/xpu_gate.sh` is the devctl B60 runner. It chooses the compatible official
compiler family and keeps caches/results in `/workspace/remote`. The fresh
training runner `scripts/xpu_train_wolfy.py` requires the 72-view opaque Wolfy
training dataset, uses only its point-cloud `init.ply` (not a trained Gaussian
PLY), and records metrics, renders and a fresh parameter checkpoint. Its PSNR
is measured on training views; it is not a held-out score. CUDA numerical/performance
parity requires separate NVIDIA hardware and must not be inferred from XPU tests.
