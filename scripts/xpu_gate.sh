#!/bin/bash
set -eo pipefail
mkdir -p /workspace/remote/port-evidence /workspace/remote/apt-cache/partial
exec > >(tee /workspace/remote/port-evidence/${GATE:-native}.log) 2>&1
# Match the PyTorch SYCL ABI, not Intel's latest compiler meta-package.
# The 2026 compiler uses libsycl.so.9; this 2025 wheel owns libsycl.so.8.
ONEAPI_VERSION=$(python -c 'import torch; v=str(torch.version.xpu); print(f"{v[:4]}.{int(v[4:6])}")')
export SYCL_HOME=/opt/intel/oneapi/compiler/${ONEAPI_VERSION}
if [ ! -x "$SYCL_HOME/bin/icpx" ]; then
  apt-get update
  apt-get install -y --no-install-recommends wget gpg ca-certificates
  wget -qO- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB | gpg --dearmor --yes -o /usr/share/keyrings/oneapi-archive-keyring.gpg
  printf '%s\n' 'deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main' > /etc/apt/sources.list.d/oneAPI.list
  apt-get update
  apt-get -o Dir::Cache::archives=/workspace/remote/apt-cache install -y --no-install-recommends "intel-oneapi-compiler-dpcpp-cpp-${ONEAPI_VERSION}"
fi
export PATH="$SYCL_HOME/bin:$PATH"
TORCH_RUNTIME_LIB=$(python -c 'import sys; print(sys.prefix + "/lib")')
export LD_LIBRARY_PATH="$TORCH_RUNTIME_LIB:$SYCL_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
set -u
command -v icpx
icpx --version
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/workspace/remote/port-build-${ONEAPI_VERSION}}
export MAX_JOBS=4
export GSPLAT_XPU_VERBOSE=1
export PYTHONUNBUFFERED=1
cd /workspace/local/port
pip install pytest rich ninja numpy pillow typing_extensions jaxtyping plyfile build
BUILD_NO_CUDA=1 pip install --no-build-isolation --no-deps -e .
if [ "${COMPILE_ONLY:-0}" = 1 ]; then
  # Compile-only proves build/link, never hardware execution.
  python -c 'import torch; from torch.utils.cpp_extension import load; print("COMPILER_ONLY",torch.__version__); load(name="gsplat_xpu_tiled",sources=["gsplat/xpu/csrc/rasterize.sycl"],extra_cflags=["-O3"],extra_sycl_cflags=["-O3","-std=c++17"],with_sycl=True,verbose=True); print("NATIVE_COMPILE_SUCCESS")'
  exit
fi
python -c 'import torch; assert torch.xpu.is_available(); name=torch.xpu.get_device_name(); print("DEVICE_PROOF",torch.__version__,name); assert "B60" in name'
python -m pytest -o addopts='' tests/test_xpu_import.py tests/test_xpu_port.py tests/test_xpu_native.py -v -s --junitxml=/workspace/remote/port-evidence/native-tests.xml
python scripts/xpu_train_wolfy.py --dataset /workspace/local/wolfy_dataset --output /workspace/remote/port-evidence/fresh-wolfy --steps 1800 --size 128
printf '%s\n' 'NATIVE_XPU_GATE_SUCCESS'
