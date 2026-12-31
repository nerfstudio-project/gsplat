/*
 * SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "Config.h"

#if GSPLAT_BUILD_3DGS

#    include <ATen/Dispatch.h>
#    include <ATen/core/Tensor.h>
#    include <ATen/cuda/Atomic.cuh>
#    include <c10/cuda/CUDAStream.h>
#    include <cooperative_groups.h>
#    if !defined(USE_ROCM)
#        include <cub/version.cuh>
#        if CUB_VERSION >= 300400
#            include <cub/warp/warp_reduce_batched.cuh>
#        endif
#    endif

#    include "Common.h"
#    include "Rasterization.h"
#    include "RasterizeToPixels3DGSDevice.cuh"
#    include "Utils.cuh"
#    include "Dispatch.h"

namespace gsplat
{
using SupportedChannels = dispatch::IntParam<GSPLAT_NUM_CHANNELS>;

namespace cg = cooperative_groups;

namespace
{
    // Reference the per-thread gradients so warpSum can reduce them in place.
    template<uint32_t CDIM>
    struct LocalGradients
    {
        float (&rgb)[CDIM];
        vec3 &conic;
        vec2 &xy;
        vec2 &xy_abs;
        float &opacity;
    };

    // The default reduces each component and writes the sums from lane 0.
    template<uint32_t CDIM, uint32_t WarpSize>
    struct GradientReducer
    {
        static constexpr bool kCacheBackground = WarpSize == 16 && CDIM == 128;

        template<typename WarpT, typename T>
        static __device__ __forceinline__ void accumulate(
            WarpT &warp,
            const int32_t *id_batch,
            uint32_t t,
            const LocalGradients<CDIM> &local,
            vec3 *conics,
            vec2 *means,
            vec2 *abs_means,
            T *colors,
            T *opacities
        )
        {
            warpSum<CDIM>(local.rgb, warp);
            warpSum(local.conic, warp);
            warpSum(local.xy, warp);
            if(abs_means != nullptr)
            {
                warpSum(local.xy_abs, warp);
            }
            warpSum(local.opacity, warp);
            if(warp.thread_rank() == 0)
            {
                const int32_t g = id_batch[t]; // Flattened index in [I * N] or [nnz].

                float *v_rgb_ptr = colors + CDIM * g;
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    atomicAdd_system(v_rgb_ptr + k, local.rgb[k]);
                }

                float *v_conic_ptr = reinterpret_cast<float *>(conics) + 3 * g;
                atomicAdd_system(v_conic_ptr, local.conic.x);
                atomicAdd_system(v_conic_ptr + 1, local.conic.y);
                atomicAdd_system(v_conic_ptr + 2, local.conic.z);

                float *v_xy_ptr = reinterpret_cast<float *>(means) + 2 * g;
                atomicAdd_system(v_xy_ptr, local.xy.x);
                atomicAdd_system(v_xy_ptr + 1, local.xy.y);

                if(abs_means != nullptr)
                {
                    float *v_xy_abs_ptr = reinterpret_cast<float *>(abs_means) + 2 * g;
                    atomicAdd_system(v_xy_abs_ptr, local.xy_abs.x);
                    atomicAdd_system(v_xy_abs_ptr + 1, local.xy_abs.y);
                }

                atomicAdd_system(opacities + g, local.opacity);
            }
        }
    };

#    if !defined(USE_ROCM) && CUB_VERSION >= 300400
#        if defined(__CUDA_ARCH__)
    constexpr uint32_t kBwdArch = __CUDA_ARCH__;
#        else
    constexpr uint32_t kBwdArch = 0;
#        endif

    // SM86 benefits from separate color writes even for one exactly full stripe.
    GSPLAT_HOST_DEVICE constexpr bool separate_color_writes(uint32_t arch, uint32_t count, uint32_t warp_size)
    {
        return count > warp_size || (arch == 860 && count == warp_size);
    }

    static_assert(separate_color_writes(860, 32, 32) && !separate_color_writes(900, 32, 32));
    static_assert(!separate_color_writes(860, 15, 16) && separate_color_writes(900, 17, 16));

    // Match the logical warp to the tile. The eight non-color terms
    // participate even for scalar features.
    template<uint32_t CDIM, uint32_t WarpSize>
        requires(CDIM <= 32 || (WarpSize == 16 && CDIM == 128))
    struct GradientReducer<CDIM, WarpSize>
    {
        // Caching the background dot for 128 batched channels grows the
        // stack frame on SM86. Keep the inline dot there.
        static constexpr bool kCacheBackground = CDIM <= 32 || kBwdArch != 860;

        template<typename WarpT, typename T>
        static __device__ __forceinline__ void accumulate(
            WarpT &warp,
            const int32_t *id_batch,
            uint32_t t,
            const LocalGradients<CDIM> &local,
            vec3 *conics,
            vec2 *means,
            vec2 *abs_means,
            T *colors,
            T *opacities
        )
        {
            // The absolute-gradient slots are always present. Derive them from
            // the signed pixel gradients here so packing needs no conditional
            // inputs. Only the writeback depends on whether absgrad is enabled.
            constexpr int kConic   = 0;
            constexpr int kOpacity = kConic + 3;
            constexpr int kMean    = kOpacity + 1;
            constexpr int kAbsMean = kMean + 2;
            constexpr int kColor   = kAbsMean + 2;
            constexpr int kCount   = kColor + CDIM;
            constexpr int kStripes = (kCount + WarpSize - 1) / WarpSize;
            float gradients[kCount];
            gradients[kConic]       = local.conic.x;
            gradients[kConic + 1]   = local.conic.y;
            gradients[kConic + 2]   = local.conic.z;
            gradients[kOpacity]     = local.opacity;
            gradients[kMean]        = local.xy.x;
            gradients[kMean + 1]    = local.xy.y;
            gradients[kAbsMean]     = abs(local.xy.x);
            gradients[kAbsMean + 1] = abs(local.xy.y);
#        pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                gradients[kColor + k] = local.rgb[k];
            }

            using Reduce = cub::WarpReduceBatched<float, kCount, WarpSize>;
            typename Reduce::TempStorage storage;
            static_assert(sizeof(storage) <= sizeof(cub::NullType), "expected register-only warp reduction");
            float sums[kStripes];
            Reduce(storage).SumToStriped(gradients, sums);

            // For a full stripe on SM86, separating the color writes lets
            // nvcc use uniform address arithmetic in the tile loop. Hopper
            // and Blackwell favor a combined single-stripe writeback.
            constexpr bool kSeparateColors = separate_color_writes(kBwdArch, kCount, WarpSize);
            // Preserve system scope for the multi-GPU launcher.
            const int32_t g                = id_batch[t];
            const int lane                 = warp.thread_rank();
            float *rgb                     = colors + CDIM * g;
            // A single color store per lane covers at most WarpSize channels,
            // even if all terms fit in two stripes.
            if constexpr(CDIM > WarpSize)
            {
                // Skip the non-color prefix and the padding of the final stripe.
                // Unsigned subtraction puts the prefix outside the valid range.
#        pragma unroll
                for(uint32_t stripe = 0; stripe < kStripes; ++stripe)
                {
                    const uint32_t color = stripe * WarpSize + lane - kColor;
                    if(color < CDIM)
                    {
                        atomicAdd_system(rgb + color, sums[stripe]);
                    }
                }
            }
            else if constexpr(kSeparateColors)
            {
                // For one stripe, lanes below kColor fail the unsigned bounds
                // check. For two stripes, those lanes wrap to the last colors.
                const uint32_t offset = lane - kColor;
                const uint32_t color  = kStripes == 1 ? offset : offset % WarpSize;
                if(color < CDIM)
                {
                    atomicAdd_system(rgb + color, lane < kColor ? sums[kStripes - 1] : sums[0]);
                }
            }
            if(lane < kOpacity)
            {
                atomicAdd_system(reinterpret_cast<float *>(conics + g) + lane, sums[0]);
            }
            else if(lane == kOpacity || (CDIM == 1 && lane == kColor))
            {
                // A scalar color shares the opacity stride, so the two
                // lanes can use a single atomic instruction.
                auto *values = CDIM == 1 && lane == kColor ? colors : opacities;
                atomicAdd_system(values + g, sums[0]);
            }
            else if(lane < kAbsMean)
            {
                atomicAdd_system(reinterpret_cast<float *>(means + g) + (lane - kMean), sums[0]);
            }
            else if(lane < kColor)
            {
                if(abs_means != nullptr)
                {
                    atomicAdd_system(reinterpret_cast<float *>(abs_means + g) + (lane - kAbsMean), sums[0]);
                }
            }
            else if constexpr(!kSeparateColors && CDIM > 1)
            {
                if(lane < kCount)
                {
                    atomicAdd_system(rgb + (lane - kColor), sums[0]);
                }
            }
        }
    };

#    endif
} // namespace

template<uint32_t CDIM, typename scalar_t, uint32_t WarpSize>
__global__ void rasterize_to_pixels_3dgs_bwd_kernel(
    const uint32_t I,
    const uint32_t N,
    const int64_t n_isects,
    const bool packed,
    // fwd inputs
    const vec2 *__restrict__ means2d,         // [..., N, 2] or [nnz, 2]
    const vec3 *__restrict__ conics,          // [..., N, 3] or [nnz, 3]
    const scalar_t *__restrict__ colors,      // [..., N, CDIM] or [nnz, CDIM]
    const scalar_t *__restrict__ opacities,   // [..., N] or [nnz]
    const scalar_t *__restrict__ backgrounds, // [..., CDIM] or [nnz, CDIM]
    const bool *__restrict__ masks,           // [..., tile_height, tile_width]
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const uint32_t block_offset,
    const int64_t *__restrict__ tile_offsets, // [..., tile_height, tile_width]
    const int32_t *__restrict__ flatten_ids,  // [n_isects]
    // fwd outputs
    const scalar_t *__restrict__ render_alphas, // [..., image_height, image_width, 1]
    const int32_t *__restrict__ last_ids,       // [..., image_height, image_width]
    // grad outputs
    const scalar_t *__restrict__ v_render_colors, // [..., image_height,
                                                  // image_width, CDIM]
    const scalar_t *__restrict__ v_render_alphas, // [..., image_height, image_width, 1]
    // grad inputs
    vec2 *__restrict__ v_means2d_abs,  // [..., N, 2] or [nnz, 2]
    vec2 *__restrict__ v_means2d,      // [..., N, 2] or [nnz, 2]
    vec3 *__restrict__ v_conics,       // [..., N, 3] or [nnz, 3]
    scalar_t *__restrict__ v_colors,   // [..., N, CDIM] or [nnz, CDIM]
    scalar_t *__restrict__ v_opacities // [..., N] or [nnz]
)
{
    auto block              = cg::this_thread_block();
    auto linear_block_index = block.group_index().x + block_offset;
    dim3 block_index(
        linear_block_index / (tile_width * tile_height),
        (linear_block_index / tile_width) % tile_height,
        linear_block_index % tile_width
    );

    uint32_t image_id = block_index.x;
    uint32_t tile_id  = block_index.y * tile_width + block_index.z;
    uint32_t i        = block_index.y * tile_size + block.thread_index().y;
    uint32_t j        = block_index.z * tile_size + block.thread_index().x;

    tile_offsets    += image_id * tile_height * tile_width;
    render_alphas   += image_id * image_height * image_width;
    last_ids        += image_id * image_height * image_width;
    v_render_colors += image_id * image_height * image_width * CDIM;
    v_render_alphas += image_id * image_height * image_width;
    if(backgrounds != nullptr)
    {
        backgrounds += image_id * CDIM;
    }
    if(masks != nullptr)
    {
        masks += image_id * tile_height * tile_width;
    }

    // when the mask is provided, do nothing and return if
    // this tile is labeled as False
    if(masks != nullptr && !masks[tile_id])
    {
        return;
    }

    const float px       = (float)j + 0.5f;
    const float py       = (float)i + 0.5f;
    // clamp this value to the last pixel
    const int32_t pix_id = min(i * image_width + j, image_width * image_height - 1);

    // keep not rasterizing threads around for reading data
    bool inside = (i < image_height && j < image_width);

    // have all threads in tile process the same gaussians in batches
    // first collect gaussians between range.x and range.y in batches
    // which gaussians to look through in this tile
    const int64_t range_start = tile_offsets[tile_id];
    const int64_t range_end
        = (image_id == I - 1) && (tile_id == tile_width * tile_height - 1) ? n_isects : tile_offsets[tile_id + 1];
    const uint32_t block_size       = block.size();
    const int64_t num_intersections = range_end - range_start;
    const int64_t num_batches       = (num_intersections + block_size - 1) / block_size;

    extern __shared__ int s[];
    int32_t *id_batch      = (int32_t *)s;                                            // [block_size]
    vec3 *xy_opacity_batch = reinterpret_cast<vec3 *>(&id_batch[block_size]);         // [block_size]
    vec3 *conic_batch      = reinterpret_cast<vec3 *>(&xy_opacity_batch[block_size]); // [block_size]
    float *rgbs_batch      = (float *)&conic_batch[block_size];                       // [block_size * CDIM]

    // this is the T AFTER the last gaussian in this pixel
    float T_final           = 1.0f - render_alphas[pix_id];
    float T                 = T_final;
    // the contribution from gaussians behind the current one
    float buffer[CDIM]      = {0.f};
    // index of last gaussian to contribute to this pixel
    const int32_t bin_final = inside ? last_ids[pix_id] : 0;

    // df/d_out for this pixel
    float v_render_c[CDIM];
#    pragma unroll
    for(uint32_t k = 0; k < CDIM; ++k)
    {
        v_render_c[k] = v_render_colors[pix_id * CDIM + k];
    }
    const float v_render_a = v_render_alphas[pix_id];

    // The background dot product is invariant across Gaussians for each pixel.
    const auto background_contribution = [&]()
    {
        float accum = 0.f;
#    pragma unroll
        for(uint32_t k = 0; k < CDIM; ++k)
        {
            accum += backgrounds[k] * v_render_c[k];
        }
        return accum;
    };
    // For 128 channels on a 4x4 tile, update each element immediately
    // after consuming its old value to shorten register lifetimes.
    constexpr bool kUpdateBufferEarly = WarpSize == 16 && CDIM == 128;
    using Reducer                     = GradientReducer<CDIM, WarpSize>;
    const float background_dot = Reducer::kCacheBackground && backgrounds != nullptr ? background_contribution() : 0.f;

    // collect and process batches of gaussians
    // each thread loads one gaussian at a time before rasterizing
    const uint32_t tr            = block.thread_rank();
    auto warp                    = cg::tiled_partition<WarpSize>(block);
    const int32_t warp_bin_final = cg::reduce(warp, bin_final, cg::greater<int>());
    for(int64_t b = 0; b < num_batches; ++b)
    {
        // resync all threads before writing next batch of shared mem
        block.sync();

        // each thread fetch 1 gaussian from back to front
        // 0 index will be furthest back in batch
        // index of gaussian to load
        // batch_end_offset is relative to this tile's first intersection.
        const int64_t batch_end_offset = num_intersections - 1 - block_size * b;
        const int64_t remaining        = batch_end_offset + 1;
        const uint32_t batch_size      = static_cast<uint32_t>(remaining < block_size ? remaining : block_size);
        const int64_t idx              = range_start + batch_end_offset - tr;
        if(idx >= range_start)
        {
            int32_t g            = flatten_ids[idx]; // flatten index in [I * N] or [nnz]
            id_batch[tr]         = g;
            const vec2 xy        = means2d[g];
            const float opac     = opacities[g];
            xy_opacity_batch[tr] = {xy.x, xy.y, opac};
            conic_batch[tr]      = conics[g];
#    pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                rgbs_batch[tr * CDIM + k] = colors[g * CDIM + k];
            }
        }
        // wait for other threads to collect the gaussians in batch
        block.sync();
        // process gaussians in the current batch for this pixel
        // 0 index is the furthest back gaussian in the batch
        const int64_t first_t64 = batch_end_offset > warp_bin_final ? batch_end_offset - warp_bin_final : 0;
        const uint32_t first_t  = first_t64 < batch_size ? static_cast<uint32_t>(first_t64) : batch_size;
        for(uint32_t t = first_t; t < batch_size; ++t)
        {
            bool valid = inside;
            if(batch_end_offset - t > bin_final)
            {
                valid = 0;
            }
            float alpha;
            float opac;
            vec2 delta;
            vec3 conic;
            float vis;

            if(valid)
            {
                conic                   = conic_batch[t];
                vec3 xy_opac            = xy_opacity_batch[t];
                opac                    = xy_opac.z;
                delta                   = {xy_opac.x - px, xy_opac.y - py};
                const GaussianWeight gw = eval_gaussian_weight(conic, delta.x, delta.y, opac);
                vis                     = gw.vis;
                alpha                   = gw.alpha;
                if(!gw.valid)
                {
                    valid = false;
                }
            }

            // if all threads are inactive in this warp, skip this loop
            if(!warp.any(valid))
            {
                continue;
            }
            float v_rgb_local[CDIM] = {0.f};
            vec3 v_conic_local      = {0.f, 0.f, 0.f};
            vec2 v_xy_local         = {0.f, 0.f};
            vec2 v_xy_abs_local     = {0.f, 0.f};
            float v_opacity_local   = 0.f;
            // initialize everything to 0, only set if the lane is valid
            if(valid)
            {
                // compute the current T for this gaussian
                float ra         = 1.0f / fmaxf(MIN_ONE_MINUS_ALPHA, 1.0f - alpha);
                T               *= ra;
                // update v_rgb for this gaussian
                const float fac  = alpha * T;
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    v_rgb_local[k] = fac * v_render_c[k];
                }
                // contribution from this pixel
                float v_alpha = 0.f;
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    v_alpha += (rgbs_batch[t * CDIM + k] * T - buffer[k] * ra) * v_render_c[k];
                    if constexpr(kUpdateBufferEarly)
                    {
                        buffer[k] += rgbs_batch[t * CDIM + k] * fac;
                    }
                }

                v_alpha += T_final * ra * v_render_a;
                // contribution from background pixel
                if(backgrounds != nullptr)
                {
                    const float accum  = Reducer::kCacheBackground ? background_dot : background_contribution();
                    v_alpha           += -T_final * ra * accum;
                }

                if(opac * vis <= MAX_ALPHA)
                {
                    const float v_sigma = -opac * vis * v_alpha;
                    v_conic_local
                        = {0.5f * v_sigma * delta.x * delta.x,
                           v_sigma * delta.x * delta.y,
                           0.5f * v_sigma * delta.y * delta.y};
                    v_xy_local
                        = {v_sigma * (conic.x * delta.x + conic.y * delta.y),
                           v_sigma * (conic.y * delta.x + conic.z * delta.y)};
                    if(v_means2d_abs != nullptr)
                    {
                        v_xy_abs_local = {abs(v_xy_local.x), abs(v_xy_local.y)};
                    }
                    v_opacity_local = vis * v_alpha;
                }

                if constexpr(!kUpdateBufferEarly)
                {
#    pragma unroll
                    for(uint32_t k = 0; k < CDIM; ++k)
                    {
                        buffer[k] += rgbs_batch[t * CDIM + k] * fac;
                    }
                }
            }

            Reducer::accumulate(
                warp,
                id_batch,
                t,
                LocalGradients<CDIM>{v_rgb_local, v_conic_local, v_xy_local, v_xy_abs_local, v_opacity_local},
                v_conics,
                v_means2d,
                v_means2d_abs,
                v_colors,
                v_opacities
            );
        }
    }
}

// A 4x4 tile has only 16 threads. Use a matching cooperative group for
// all reductions so no collective waits on lanes outside the block.
template<uint32_t CDIM>
static auto select_3dgs_bwd_kernel(uint32_t tile_size)
{
    return tile_size == 4 ? rasterize_to_pixels_3dgs_bwd_kernel<CDIM, float, 16>
                          : rasterize_to_pixels_3dgs_bwd_kernel<CDIM, float, 32>;
}

void launch_rasterize_to_pixels_3dgs_bwd_kernel(
    // Gaussian parameters
    const at::Tensor means2d,                   // [..., N, 2] or [nnz, 2]
    const at::Tensor conics,                    // [..., N, 3] or [nnz, 3]
    const at::Tensor colors,                    // [..., N, 3] or [nnz, 3]
    const at::Tensor opacities,                 // [..., N] or [nnz]
    const at::optional<at::Tensor> backgrounds, // [..., 3]
    const at::optional<at::Tensor> masks,       // [..., tile_height, tile_width]
    // image size
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    // intersections
    const at::Tensor tile_offsets, // [..., tile_height, tile_width]
    const at::Tensor flatten_ids,  // [n_isects]
    // forward outputs
    const at::Tensor render_alphas, // [..., image_height, image_width, 1]
    const at::Tensor last_ids,      // [..., image_height, image_width]
    // gradients of outputs
    const at::Tensor v_render_colors, // [..., image_height, image_width, 3]
    const at::Tensor v_render_alphas, // [..., image_height, image_width, 1]
    // outputs
    at::optional<at::Tensor> v_means2d_abs, // [..., N, 2] or [nnz, 2]
    at::Tensor v_means2d,                   // [..., N, 2] or [nnz, 2]
    at::Tensor v_conics,                    // [..., N, 3] or [nnz, 3]
    at::Tensor v_colors,                    // [..., N, 3] or [nnz, 3]
    at::Tensor v_opacities                  // [..., N] or [nnz]
)
{
    bool packed = means2d.dim() == 2;

    uint32_t N           = packed ? 0 : means2d.size(-2);                        // number of gaussians
    uint32_t I           = render_alphas.numel() / (image_height * image_width); // number of images
    uint32_t tile_height = tile_offsets.size(-2);
    uint32_t tile_width  = tile_offsets.size(-1);
    int64_t n_isects     = flatten_ids.size(0);

    // Each block covers a tile on the image. In total there are
    // I * tile_height * tile_width blocks.
    dim3 threads     = {tile_size, tile_size, 1};
    uint32_t n_tiles = I * tile_height * tile_width;
    dim3 grid        = {n_tiles, 1, 1};

    if(n_isects == 0)
    {
        // skip the kernel launch if there are no elements
        return;
    }

    const int32_t channels = colors.size(-1);
    TORCH_CHECK_VALUE(
        SupportedChannels::contains(channels),
        "Unsupported number of color channels: ",
        channels,
        ". To add support, rebuild gsplat with this channel count included "
        "in -DGSPLAT_NUM_CHANNELS=... (see gsplat/cuda/csrc/Config.h)."
    );

    auto launch_kernel = [&]<typename ChannelsT>()
    {
        constexpr uint32_t CDIM = ChannelsT::value;
        auto kernel             = select_3dgs_bwd_kernel<CDIM>(tile_size);

        int64_t shmem_size
            = tile_size * tile_size * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3) + sizeof(float) * CDIM);

        if(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size) != cudaSuccess)
        {
            AT_ERROR(
                "Failed to set maximum shared memory size (requested ", shmem_size, " bytes), try lowering tile_size."
            );
        }

        kernel<<<grid, threads, shmem_size, at::cuda::getCurrentCUDAStream()>>>(
            I,
            N,
            n_isects,
            packed,
            reinterpret_cast<const vec2 *>(means2d.const_data_ptr<float>()),
            reinterpret_cast<const vec3 *>(conics.const_data_ptr<float>()),
            colors.const_data_ptr<float>(),
            opacities.const_data_ptr<float>(),
            backgrounds.has_value() ? backgrounds.value().const_data_ptr<float>() : nullptr,
            masks.has_value() ? masks.value().const_data_ptr<bool>() : nullptr,
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            0,
            tile_offsets.const_data_ptr<int64_t>(),
            flatten_ids.const_data_ptr<int32_t>(),
            render_alphas.const_data_ptr<float>(),
            last_ids.const_data_ptr<int32_t>(),
            v_render_colors.const_data_ptr<float>(),
            v_render_alphas.const_data_ptr<float>(),
            v_means2d_abs.has_value() ? reinterpret_cast<vec2 *>(v_means2d_abs.value().data_ptr<float>()) : nullptr,
            reinterpret_cast<vec2 *>(v_means2d.data_ptr<float>()),
            reinterpret_cast<vec3 *>(v_conics.data_ptr<float>()),
            v_colors.data_ptr<float>(),
            v_opacities.data_ptr<float>()
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    const bool dispatched = dispatch::dispatch(SupportedChannels{channels}, std::move(launch_kernel));
    TORCH_CHECK(dispatched, "dispatch failed: no matching compile-time instantiation for runtime parameters");
}

void launch_rasterize_to_pixels_3dgs_bwd_kernels(
    // Gaussian parameters
    const at::Tensor means2d,                   // [..., N, 2] or [nnz, 2]
    const at::Tensor conics,                    // [..., N, 3] or [nnz, 3]
    const at::Tensor colors,                    // [..., N, 3] or [nnz, 3]
    const at::Tensor opacities,                 // [..., N] or [nnz]
    const at::optional<at::Tensor> backgrounds, // [..., 3]
    const at::optional<at::Tensor> masks,       // [..., tile_height, tile_width]
    // image size
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    // intersections
    const at::Tensor tile_offsets, // [..., tile_height, tile_width]
    const at::Tensor flatten_ids,  // [n_isects]
    // forward outputs
    const at::Tensor render_alphas, // [..., image_height, image_width, 1]
    const at::Tensor last_ids,      // [..., image_height, image_width]
    // gradients of outputs
    const at::Tensor v_render_colors, // [..., image_height, image_width, 3]
    const at::Tensor v_render_alphas, // [..., image_height, image_width, 1]
    // outputs
    at::optional<at::Tensor> v_means2d_abs, // [..., N, 2] or [nnz, 2]
    at::Tensor v_means2d,                   // [..., N, 2] or [nnz, 2]
    at::Tensor v_conics,                    // [..., N, 3] or [nnz, 3]
    at::Tensor v_colors,                    // [..., N, 3] or [nnz, 3]
    at::Tensor v_opacities                  // [..., N] or [nnz]
)
{
    bool packed = means2d.dim() == 2;

    uint32_t N           = packed ? 0 : means2d.size(-2);
    uint32_t I           = render_alphas.numel() / (image_height * image_width);
    uint32_t tile_height = tile_offsets.size(-2);
    uint32_t tile_width  = tile_offsets.size(-1);
    int64_t n_isects     = flatten_ids.size(0);
    uint32_t n_tiles     = I * tile_height * tile_width;

    dim3 threads = {tile_size, tile_size, 1};

    if(n_isects == 0)
    {
        return;
    }

    const int32_t channels = colors.size(-1);
    TORCH_CHECK_VALUE(
        SupportedChannels::contains(channels),
        "Unsupported number of color channels: ",
        channels,
        ". To add support, rebuild gsplat with this channel count included "
        "in -DGSPLAT_NUM_CHANNELS=... (see gsplat/cuda/csrc/Config.h)."
    );

    auto launch_kernels = [&]<typename ChannelsT>()
    {
        constexpr uint32_t CDIM = ChannelsT::value;
        auto kernel             = select_3dgs_bwd_kernel<CDIM>(tile_size);

        int64_t shmem_size
            = tile_size * tile_size * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3) + sizeof(float) * CDIM);

        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            C10_CUDA_CHECK(cudaSetDevice(device_id));
            if(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size) != cudaSuccess)
            {
                AT_ERROR(
                    "Failed to set maximum shared memory size (requested ",
                    shmem_size,
                    " bytes), try lowering tile_size."
                );
            }
            auto stream = c10::cuda::getCurrentCUDAStream(device_id);

            int64_t block_offset, block_count;
            std::tie(block_offset, block_count) = chunk(n_tiles, device_id);
            if(block_count > 0)
            {
                dim3 grid = {static_cast<uint32_t>(block_count), 1, 1};
                kernel<<<grid, threads, shmem_size, stream>>>(
                    I,
                    N,
                    n_isects,
                    packed,
                    reinterpret_cast<const vec2 *>(means2d.const_data_ptr<float>()),
                    reinterpret_cast<const vec3 *>(conics.const_data_ptr<float>()),
                    colors.const_data_ptr<float>(),
                    opacities.const_data_ptr<float>(),
                    backgrounds.has_value() ? backgrounds.value().const_data_ptr<float>() : nullptr,
                    masks.has_value() ? masks.value().const_data_ptr<bool>() : nullptr,
                    image_width,
                    image_height,
                    tile_size,
                    tile_width,
                    tile_height,
                    block_offset,
                    tile_offsets.const_data_ptr<int64_t>(),
                    flatten_ids.const_data_ptr<int32_t>(),
                    render_alphas.const_data_ptr<float>(),
                    last_ids.const_data_ptr<int32_t>(),
                    v_render_colors.const_data_ptr<float>(),
                    v_render_alphas.const_data_ptr<float>(),
                    v_means2d_abs.has_value() ? reinterpret_cast<vec2 *>(v_means2d_abs.value().data_ptr<float>())
                                              : nullptr,
                    reinterpret_cast<vec2 *>(v_means2d.data_ptr<float>()),
                    reinterpret_cast<vec3 *>(v_conics.data_ptr<float>()),
                    v_colors.data_ptr<float>(),
                    v_opacities.data_ptr<float>()
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        }
    };
    const bool dispatched = dispatch::dispatch(SupportedChannels{channels}, std::move(launch_kernels));
    TORCH_CHECK(
        dispatched,
        "dispatch failed: no matching compile-time instantiation for runtime "
        "parameters"
    );

    merge_streams();
}
} // namespace gsplat

#endif
