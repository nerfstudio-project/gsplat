#!/usr/bin/env bash
set -euo pipefail

# This runner has no GPU. Inspect the PTX from the actual backward kernel.
# The separate GPU workflow checks the numerical results.
torch="$RUNNER_TEMP/torch/include"
: "${NVCC_PREPEND_FLAGS:?Run setup-cccl before this check}"

# Scalar features use warpSum. RGB, 24 channels (one stripe) and 32 (two) use CUB.
for channels in 1 3 24 32; do
    ptx="$RUNNER_TEMP/3dgs-$channels.ptx"
    "$RUNNER_TEMP/cuda/bin/nvcc" -std=c++20 -arch=sm_89 --expt-relaxed-constexpr \
        -I"$torch" -I"$torch/torch/csrc/api/include" \
        -Igsplat/cuda/include -Igsplat/cuda/csrc/third_party/glm \
        -DGSPLAT_NUM_CHANNELS="$channels" \
        -lineinfo -ptx gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchBwd.cu -o "$ptx"

    # A .file record alone does not prove the reduction was instantiated.
    awk -v channels="$channels" '
        $2 == ".entry" && /rasterize_to_pixels_3dgs_bwd_kernel/ { kernel = 1 }
        $1 == ".loc" { used[$2] = 1 }
        $1 == ".file" && /\/warp_reduce_batched[.]cuh"/ { cub = $2 }
        END {
            batched = (cub in used)
            if (!kernel) {
                print "Missing 3DGS backward kernel for", channels, "channels"
                exit 1
            }
            print "channels =", channels, "WarpReduceBatched =", batched
            if (batched != (channels > 1)) exit 1
        }
    ' "$ptx"
done
