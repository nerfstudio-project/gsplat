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

#pragma once

#include "Common.h"

// Per-(gaussian, pixel) alpha-blending math for 3DGS rasterization, shared by
// the dense and sparse rasterizers so the numerically sensitive forward and
// backward steps live in one place. These describe the contribution of a single
// gaussian to a single pixel; tile iteration, pixel addressing, shared-memory
// batching and warp reductions stay in the kernels.

namespace gsplat
{
// Per-(gaussian, pixel) gaussian-weight evaluation shared by every 3DGS
// conic-based kernel. Computes the Mahalanobis exponent from the conic and the
// pixel offset (dx, dy) = (mean - pixel), the resulting alpha (clamped to
// MAX_ALPHA), and whether the sample contributes. `valid == false` means the
// caller skips this gaussian (negative exponent or sub-threshold alpha). `vis`
// (== exp(-sigma)) is retained for the backward pass, which needs it directly.
struct GaussianWeight
{
    float vis;   // __expf(-sigma)
    float alpha; // min(MAX_ALPHA, opac * vis)
    bool valid;  // sigma >= 0 and alpha >= ALPHA_THRESHOLD
};

// Conservative margin (in sigma units) around the exact log-domain boundary.
// Samples inside the margin take the original __expf path.
constexpr float ALPHA_THRESHOLD_SIGMA_MARGIN = 1e-4f;
static_assert(MAX_ALPHA > ALPHA_THRESHOLD, "MAX_ALPHA must exceed ALPHA_THRESHOLD");

// For finite sigma >= 0, alpha = min(MAX_ALPHA, opac * exp(-sigma)) is at least
// ALPHA_THRESHOLD iff sigma <= log(opac / ALPHA_THRESHOLD) (MAX_ALPHA is above
// the threshold, so the clamp does not move the validity boundary). Non-finite
// opacities produce a NaN/inf cutoff and fall through to the original path.
__device__ __forceinline__ float alpha_threshold_sigma_cutoff(const float opac)
{
    return logf(opac / ALPHA_THRESHOLD);
}

__device__ __forceinline__ GaussianWeight
    eval_gaussian_weight(const vec3 &conic, const float dx, const float dy, const float opac)
{
    const float sigma = 0.5f * (conic.x * dx * dx + conic.z * dy * dy) + conic.y * dx * dy;
    const float vis   = __expf(-sigma);
    const float alpha = min(MAX_ALPHA, opac * vis);
    GaussianWeight out;
    out.vis   = vis;
    out.alpha = alpha;
    out.valid = !(sigma < 0.f || alpha < ALPHA_THRESHOLD);
    return out;
}

__device__ __forceinline__ float quadratic_min_fixed_x(
    const float a, const float b, const float c, const float x, const float y0, const float y1
)
{
    const float ystar = fminf(fmaxf(-b * x / c, y0), y1);
    return a * x * x + 2.f * b * x * ystar + c * ystar * ystar;
}

__device__ __forceinline__ float quadratic_min_fixed_y(
    const float a, const float b, const float c, const float y, const float x0, const float x1
)
{
    const float xstar = fminf(fmaxf(-b * y / a, x0), x1);
    return a * xstar * xstar + 2.f * b * xstar * y + c * y * y;
}

__device__ __forceinline__ float quadratic_abs_bound_over_rect(
    const float a, const float b, const float c, const float x0, const float x1, const float y0, const float y1
)
{
    const float mdx = fmaxf(fabsf(x0), fabsf(x1));
    const float mdy = fmaxf(fabsf(y0), fabsf(y1));
    return fabsf(a) * mdx * mdx + 2.f * fabsf(b) * mdx * mdy + fabsf(c) * mdy * mdy;
}

__device__ __forceinline__ float min_quadratic_over_rect(
    const float a, const float b, const float c, const float x0, const float x1, const float y0, const float y1
)
{
    if(x0 <= 0.f && x1 >= 0.f && y0 <= 0.f && y1 >= 0.f)
    {
        return 0.f;
    }
    // Positive definite a,c -> convex; the minimum is on an edge (or the
    // origin when it is inside the rectangle, handled above).
    float best = quadratic_min_fixed_x(a, b, c, x0, y0, y1);
    best       = fminf(best, quadratic_min_fixed_x(a, b, c, x1, y0, y1));
    best       = fminf(best, quadratic_min_fixed_y(a, b, c, y0, x0, x1));
    best       = fminf(best, quadratic_min_fixed_y(a, b, c, y1, x0, x1));
    return best;
}

// Conservative per-warp null-class mask for one Gaussian within one tile.
//
// A pixel sample contradicts the existing alpha predicate when sigma >= 0
// and opac * exp(-sigma) < ALPHA_THRESHOLD, i.e. when its conic quadratic
// q = 2*sigma exceeds t = 2*(log(opac/ALPHA_THRESHOLD) + margin). The mask
// tests whether the minimum of q over each warp's pixel-center rectangle is
// at most t; if not, the entire warp can skip the Gaussian (including its
// shared-memory loads and __expf). Positive-definite conics make q convex, so
// the minimum over a rectangle is found on an edge (or at the origin).
//
// Non-finite/degenerate/ill-conditioned inputs and finite inputs whose
// arithmetic could overflow or lose precision in a cancellation-heavy conic
// conservatively mark every warp active. In particular, the per-warp test
// widens the threshold by a bound proportional to the largest absolute conic
// term in the tile, covering float32 roundoff in both the mask evaluation and
// the original per-pixel sigma evaluation (the latter may use FMA/fast-math).
// An entire tile outside the cut can only be reached through the 4x4/16x16
// kernel's warp mapping; the exact per-warp tile rectangles are defined by
// the same mapping used in the kernels.
template<uint32_t TILE_SIZE, uint32_t CTA_SIZE>
__device__ __forceinline__ uint32_t gaussian_tile_warp_mask(
    const vec3 &conic, const vec2 &mean, const float opac, const uint32_t tile_col, const uint32_t tile_row
)
{
    constexpr uint32_t WARPS = (CTA_SIZE + 31u) / 32u;
    constexpr uint32_t ALL   = (WARPS >= 32u) ? 0xFFFFFFFFu : ((1u << WARPS) - 1u);
    // Pixel centers are float32; tile origins past 2^24 pixels (2^20 tiles at
    // tile size 16) lose integer exactness, so fall back conservatively there.
    if(tile_col >= (1u << 20) || tile_row >= (1u << 20))
    {
        return ALL;
    }
    // Conservative guard constants for float32 error analysis.
    constexpr float FLOAT_EPS   = 1.1920928955078125e-7f;
    constexpr float DET_ULPS    = 64.f;
    constexpr float Q_ULPS      = 64.f;
    constexpr float BBOX_DET_FR = 1e-3f;
    constexpr float BBOX_PAD    = 1.01f;
    constexpr float BBOX_MIN    = 1e-3f;

    if(!isfinite(opac)
       || !isfinite(mean.x)
       || !isfinite(mean.y)
       || !isfinite(conic.x)
       || !isfinite(conic.y)
       || !isfinite(conic.z))
    {
        return ALL;
    }
    if(opac < ALPHA_THRESHOLD)
    {
        // Keep the conservative fallback here: finite inputs can still make
        // the per-pixel conic arithmetic overflow to NaN, which the original
        // predicate treats differently from a clean numerical rejection.
        return ALL;
    }
    const float a        = conic.x;
    const float b        = conic.y;
    const float c        = conic.z;
    const float ac       = a * c;
    const float b2       = b * b;
    const float det      = ac - b2;
    const float scale_sq = ac + b2;
    if(!(a > 0.f)
       || !(c > 0.f)
       || !(det > 0.f)
       || !isfinite(det)
       || !isfinite(scale_sq)
       || !(det > DET_ULPS * FLOAT_EPS * scale_sq))
    {
        return ALL;
    }
    const float cutoff = alpha_threshold_sigma_cutoff(opac);
    if(!isfinite(cutoff))
    {
        return ALL; // huge opacity (all active) or pathological fallback
    }
    const float sigma_limit = cutoff + ALPHA_THRESHOLD_SIGMA_MARGIN;
    if(!isfinite(sigma_limit) || sigma_limit < 0.f)
    {
        return ALL;
    }

    // Guard the whole tile once. `tile_q_bound` bounds the absolute sum of
    // conic terms for any pixel in the tile; it both rejects arithmetic that
    // could overflow to NaN and sizes the roundoff allowance folded into the
    // effective threshold. The 1e37 cap leaves headroom for partial sums.
    const float tile_x0          = static_cast<float>(tile_col * TILE_SIZE) + 0.5f;
    const float tile_x1          = tile_x0 + static_cast<float>(TILE_SIZE - 1);
    const float tile_y0          = static_cast<float>(tile_row * TILE_SIZE) + 0.5f;
    const float tile_y1          = tile_y0 + static_cast<float>(TILE_SIZE - 1);
    const float tile_q_bound_raw = quadratic_abs_bound_over_rect(
        a, b, c, tile_x0 - mean.x, tile_x1 - mean.x, tile_y0 - mean.y, tile_y1 - mean.y
    );
    if(!(tile_q_bound_raw < 1e37f) || !isfinite(tile_q_bound_raw))
    {
        return ALL;
    }
    const float tile_q_bound = tile_q_bound_raw * BBOX_PAD + 1e-6f;
    const float t_roundoff   = Q_ULPS * FLOAT_EPS * tile_q_bound;
    const float t_eff        = 2.f * sigma_limit + t_roundoff;
    if(!isfinite(t_eff) || t_eff < 0.f)
    {
        return ALL;
    }
    // Extra small guard for the min-over-rect evaluation; prefer keeping a warp.
    const float t_guard = t_eff * 1.00001f + 1e-5f;
    if(!isfinite(t_guard))
    {
        return ALL;
    }

    // Optional axis-extent pruning is only enabled for reasonably conditioned
    // conics; the extents use the widened effective threshold and are inflated
    // to cover float32 rounding and determinant error. Ill-conditioned conics
    // skip this shortcut and are handled by the quadratic-minimum test alone.
    bool bbox_ok = false;
    float x_ext  = 0.f;
    float y_ext  = 0.f;
    if constexpr(!(CTA_SIZE == 64u && TILE_SIZE == 16u))
    {
        if(det > BBOX_DET_FR * ac)
        {
            const float x_ext2 = t_eff * c / det;
            const float y_ext2 = t_eff * a / det;
            if(x_ext2 >= 0.f && y_ext2 >= 0.f && isfinite(x_ext2) && isfinite(y_ext2))
            {
                const float xe = sqrtf(x_ext2) * BBOX_PAD + BBOX_MIN;
                const float ye = sqrtf(y_ext2) * BBOX_PAD + BBOX_MIN;
                if(isfinite(xe) && isfinite(ye))
                {
                    x_ext   = xe;
                    y_ext   = ye;
                    bbox_ok = true;
                }
            }
        }
    }

    if constexpr(CTA_SIZE == 256u && TILE_SIZE == 16u)
    {
        // 4 warp rows x 2 warp columns; each warp owns a 4x8 pixel block.
        // thread mapping: warp = tid>>5; lane = tid&31;
        //   wx = (warp & 1)*8 + (lane & 7), wy = (warp >> 1)*4 + (lane >> 3)
        const float base_x = static_cast<float>(tile_col * TILE_SIZE);
        const float base_y = static_cast<float>(tile_row * TILE_SIZE);
        const float x_lo   = mean.x - x_ext;
        const float x_hi   = mean.x + x_ext;
        const float y_lo   = mean.y - y_ext;
        const float y_hi   = mean.y + y_ext;
        uint32_t mask      = 0u;
#pragma unroll
        for(uint32_t w = 0; w < 8u; ++w)
        {
            const float wx0 = base_x + static_cast<float>((w & 1u) * 8u) + 0.5f;
            const float wy0 = base_y + static_cast<float>((w >> 1u) * 4u) + 0.5f;
            const float wx1 = wx0 + 7.f;
            const float wy1 = wy0 + 3.f;
            if(bbox_ok && (wx1 < x_lo || wx0 > x_hi || wy1 < y_lo || wy0 > y_hi))
            {
                continue;
            }
            const float q_min
                = min_quadratic_over_rect(a, b, c, wx0 - mean.x, wx1 - mean.x, wy0 - mean.y, wy1 - mean.y);
            if(!isfinite(q_min) || q_min <= t_guard)
            {
                mask |= (1u << w);
            }
        }
        return mask;
    }
    else if constexpr(CTA_SIZE == 64u && TILE_SIZE == 16u)
    {
        // 2 warp rows x 1 warp column; each warp owns an 8x16 pixel block and
        // the kernel maps warp 0 to tile rows 0..7, warp 1 to rows 8..15.
        const float base_x = static_cast<float>(tile_col * TILE_SIZE) + 0.5f;
        const float base_y = static_cast<float>(tile_row * TILE_SIZE) + 0.5f;
        uint32_t mask      = 0u;
#pragma unroll
        for(uint32_t w = 0; w < 2u; ++w)
        {
            const float wx0 = base_x;
            const float wx1 = base_x + 15.f;
            const float wy0 = base_y + static_cast<float>(w * 8u);
            const float wy1 = wy0 + 7.f;
            const float q_min
                = min_quadratic_over_rect(a, b, c, wx0 - mean.x, wx1 - mean.x, wy0 - mean.y, wy1 - mean.y);
            if(!isfinite(q_min) || q_min <= t_guard)
            {
                mask |= (1u << w);
            }
        }
        return mask;
    }
    else if constexpr(CTA_SIZE == 16u && TILE_SIZE == 4u)
    {
        if(!bbox_ok)
        {
            return ALL;
        }
        const float base_x = static_cast<float>(tile_col * TILE_SIZE) + 0.5f;
        const float base_y = static_cast<float>(tile_row * TILE_SIZE) + 0.5f;
        const float wx1    = base_x + static_cast<float>(TILE_SIZE - 1);
        const float wy1    = base_y + static_cast<float>(TILE_SIZE - 1);
        const bool overlap
            = !(wx1 < mean.x - x_ext || base_x > mean.x + x_ext || wy1 < mean.y - y_ext || base_y > mean.y + y_ext);
        return overlap ? ALL : 0u;
    }
    else
    {
        return ALL;
    }
}

// Forward: blend one gaussian into one pixel's running color/transmittance.
// Returns true when the pixel has saturated (transmittance fell to the
// threshold) and should stop accumulating -- the caller marks it done and the
// current gaussian is excluded, matching the dense kernel's behavior.
template<uint32_t CDIM>
__device__ __forceinline__ bool rasterize_to_pixels_3dgs_blend_fwd(
    const vec3 &conic,
    const vec3 &xy_opacity, // (mean.x, mean.y, opacity)
    const float px,
    const float py,
    const float *__restrict__ color_ptr, // colors + g * CDIM
    const int32_t intersection_offset,   // tile-relative intersection offset
    float &T,                            // transmittance, updated on accumulate
    float (&pix_out)[CDIM],              // per-channel accumulator, updated
    int32_t &last_intersection_offset    // last contributing intersection, updated
)
{
    const float opac        = xy_opacity.z;
    const float dx          = xy_opacity.x - px;
    const float dy          = xy_opacity.y - py;
    const GaussianWeight gw = eval_gaussian_weight(conic, dx, dy, opac);
    if(!gw.valid)
    {
        return false; // negligible contribution; pixel not done
    }
    const float alpha  = gw.alpha;
    const float next_T = T * (1.0f - alpha);
    if(next_T <= TRANSMITTANCE_THRESHOLD)
    {
        return true; // pixel saturated; exclusive of this gaussian
    }
    const float vis = alpha * T;
#pragma unroll
    for(uint32_t k = 0; k < CDIM; ++k)
    {
        pix_out[k] += color_ptr[k] * vis;
    }
    last_intersection_offset = intersection_offset;
    T                        = next_T;
    return false;
}

// Backward: gradient contribution of one gaussian to one pixel. Walks the
// blend in reverse (the caller iterates gaussians back-to-front), updating the
// running transmittance `T` and color `buffer`, and producing this lane's local
// gradients. The caller zero-initializes the `*_local` outputs and reduces them
// across the warp before the atomic scatter. `compute_abs` mirrors absgrad.
template<uint32_t CDIM>
__device__ __forceinline__ void rasterize_to_pixels_3dgs_blend_bwd(
    const vec3 &conic,
    const vec2 &delta, // (mean.x - px, mean.y - py)
    const float opac,
    const float vis, // __expf(-sigma)
    const float alpha,
    const float *__restrict__ rgbs,       // rgbs_batch + t * CDIM
    const float *__restrict__ v_render_c, // [CDIM]
    const float v_render_a,
    const float T_final,
    const float *__restrict__ backgrounds, // [CDIM] or nullptr
    const bool compute_abs,
    float &T,              // running transmittance, updated
    float (&buffer)[CDIM], // running color buffer, updated
    float (&v_rgb_local)[CDIM],
    vec3 &v_conic_local,
    vec2 &v_xy_local,
    vec2 &v_xy_abs_local,
    float &v_opacity_local
)
{
    // compute the current T for this gaussian
    const float ra   = 1.0f / fmaxf(MIN_ONE_MINUS_ALPHA, 1.0f - alpha);
    T               *= ra;
    // update v_rgb for this gaussian
    const float fac  = alpha * T;
#pragma unroll
    for(uint32_t k = 0; k < CDIM; ++k)
    {
        v_rgb_local[k] = fac * v_render_c[k];
    }
    // contribution from this pixel
    float v_alpha = 0.f;
#pragma unroll
    for(uint32_t k = 0; k < CDIM; ++k)
    {
        v_alpha += (rgbs[k] * T - buffer[k] * ra) * v_render_c[k];
    }
    v_alpha += T_final * ra * v_render_a;
    // contribution from background pixel
    if(backgrounds != nullptr)
    {
        float accum = 0.f;
#pragma unroll
        for(uint32_t k = 0; k < CDIM; ++k)
        {
            accum += backgrounds[k] * v_render_c[k];
        }
        v_alpha += -T_final * ra * accum;
    }
    if(opac * vis <= MAX_ALPHA)
    {
        const float v_sigma = -opac * vis * v_alpha;
        v_conic_local
            = {0.5f * v_sigma * delta.x * delta.x, v_sigma * delta.x * delta.y, 0.5f * v_sigma * delta.y * delta.y};
        v_xy_local
            = {v_sigma * (conic.x * delta.x + conic.y * delta.y), v_sigma * (conic.y * delta.x + conic.z * delta.y)};
        if(compute_abs)
        {
            v_xy_abs_local = {abs(v_xy_local.x), abs(v_xy_local.y)};
        }
        v_opacity_local = vis * v_alpha;
    }
#pragma unroll
    for(uint32_t k = 0; k < CDIM; ++k)
    {
        buffer[k] += rgbs[k] * fac;
    }
}
} // namespace gsplat
