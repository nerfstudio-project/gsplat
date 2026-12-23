#!/usr/bin/env bash
set -euo pipefail

# This runner has no GPU. Inspect the PTX from the actual backward kernel.
# The separate GPU workflow checks the numerical results.
torch="$RUNNER_TEMP/torch/include"
: "${NVCC_PREPEND_FLAGS:?Run setup-cccl before this check}"

# Both logical warp sizes use CUB through 32 channels. At 128 channels
# only the 16-lane path uses CUB. Both fall back to warpSum at 64.
for channels in 1 3 9 23 24 32 64 128; do
    ptx="$RUNNER_TEMP/3dgs-$channels.ptx"
    "$RUNNER_TEMP/cuda/bin/nvcc" -std=c++20 -arch=sm_89 --expt-relaxed-constexpr \
        -I"$torch" -I"$torch/torch/csrc/api/include" \
        -Igsplat/cuda/include -Igsplat/cuda/csrc/third_party/glm \
        -DGSPLAT_NUM_CHANNELS="$channels" \
        -lineinfo -ptx gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchBwd.cu -o "$ptx"

    # A .file record alone does not prove the reduction was instantiated.
    awk -v channels="$channels" '
        $2 == ".entry" && /rasterize_to_pixels_3dgs_bwd_kernel/ {
            lanes = /EfLj16EE/ ? 16 : (/EfLj32EE/ ? 32 : 0)
            found[lanes] = 1
        }
        $1 == "}" { lanes = 0 }
        $1 == ".loc" && lanes { used[lanes, $2] = 1 }
        $1 == ".file" && /\/warp_reduce_batched[.]cuh"/ { cub = $2 }
        END {
            for (lanes = 16; lanes <= 32; lanes *= 2) {
                batched = ((lanes, cub) in used)
                if (!(lanes in found)) {
                    print "Missing 3DGS backward kernel for", channels, "channels and", lanes, "lanes"
                    exit 1
                }
                print "channels =", channels, "lanes =", lanes, "WarpReduceBatched =", batched
                if (batched != (channels <= 32 || (channels == 128 && lanes == 16))) exit 1
            }
        }
    ' "$ptx"
done
