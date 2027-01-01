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

#    include <ATen/core/Tensor.h>
#    include <ATen/ops/empty.h>
#    include <ATen/ops/zeros.h>
#    include <c10/cuda/CUDAException.h>
#    include <c10/cuda/CUDAStream.h>
#    include <cooperative_groups.h>
#    include <cooperative_groups/reduce.h>
#    include <algorithm>
#    include <cstdint>
#    include <limits>

#    include "Common.h"
#    include "Dispatch.h"
#    include "Rasterization.h"
#    include "RasterizeToPixels3DGSDevice.cuh"
#    include "Utils.cuh"

namespace gsplat
{
using SupportedChannels = dispatch::IntParam<GSPLAT_NUM_CHANNELS>;

namespace cg = cooperative_groups;

////////////////////////////////////////////////////////////////
// Deterministic Backward (3DGS)
////////////////////////////////////////////////////////////////

// Deterministic counterpart of rasterize_to_pixels_3dgs_bwd_kernel. One thread
// per tile pixel (block dims tile_size x tile_size); each block owns one tile
// and shares the per-Gaussian blend math in RasterizeToPixels3DGSDevice.cuh.
// Rather than accumulating warp reductions with non-associative float32
// atomicAdd, warp-reduced gradients are quantized to signed 64-bit fixed-point
// integers, accumulated with exact order-independent int64 atomicAdd, and
// dequantized back to binary32 with round-to-nearest-ties-to-even.
//
// Execution flow:
//   1. Fused per-tile Pass 0 scans only unmasked non-empty tiles and their
//      rasterized Gaussians (flatten_ids), computing per-image-per-channel
//      max(|v_render_colors|) and per-Gaussian v_alpha upper bounds (max over
//      touched tiles), then precomputes conservative per-Gaussian power-of-2
//      exponents (packed into uint64_t) for geometry gradients.
//   2. Pass 1 evaluates tile gradients in a single pass using those exponents,
//      setting overflow_flag if any input is non-finite, non-SPD, or exceeds
//      the analytical bound. An overflow-guarded dequantize kernel is enqueued
//      immediately after Pass 1 before checking overflow_flag on the host.
//   3. If overflow_flag is non-zero, an exact two-pass fallback records per-
//      component peak magnitudes and non-finite flags in pass 1, accumulates
//      with per-component exponents in pass 2, and dequantizes with IEEE-754
//      non-finite propagation.

namespace
{
    static_assert(sizeof(int64_t) == sizeof(unsigned long long), "64-bit integer atomicAdd requires 64-bit ULL");

    // IEEE-754 binary32 bit masks, constants, and canonical special values.
    constexpr uint32_t kF32SignMask  = 0x80000000u;
    constexpr uint32_t kF32AbsMask   = 0x7FFFFFFFu;
    constexpr uint32_t kF32ExpMask   = 0x7F800000u;
    constexpr uint32_t kF32MantMask  = 0x007FFFFFu;
    constexpr uint32_t kF32HiddenBit = 0x00800000u;
    constexpr uint32_t kF32PosInf    = 0x7F800000u;
    constexpr uint32_t kF32NegInf    = 0xFF800000u;
    constexpr uint32_t kF32QNaN      = 0x7FC00000u;
    constexpr int kF32ExpBias        = 127;
    constexpr int kF32MantBits       = 23;
    constexpr uint64_t kF32MantCarry = 0x1000000ull;

    // IEEE-754 binary64 bit masks and constants (for conic determinant/bounds).
    constexpr uint64_t kF64AbsMask  = 0x7FFF'FFFF'FFFF'FFFFull;
    constexpr uint64_t kF64ExpMask  = 0x7FF0'0000'0000'0000ull;
    constexpr uint64_t kF64MantMask = 0x000F'FFFF'FFFF'FFFFull;
    constexpr int kF64ExpBias       = 1023;
    constexpr int kF64MantBits      = 52;

    // Packed analytical exponent layout in uint64_t (61 bits):
    // bit 0 is the validity flag; six signed 10-bit shifts in [-512, 511]
    // follow at 10-bit offsets.
    constexpr uint64_t kShiftValidBit  = 1ull;
    constexpr int kShiftBias           = 512;
    constexpr uint64_t kShiftMask      = 0x3FFull;
    constexpr uint32_t kShiftWidth     = 10u;
    constexpr uint32_t kShiftPosOpac   = 1u;
    constexpr uint32_t kShiftPosXyX    = 11u;
    constexpr uint32_t kShiftPosXyY    = 21u;
    constexpr uint32_t kShiftPosConicX = 31u;
    constexpr uint32_t kShiftPosConicY = 41u;
    constexpr uint32_t kShiftPosConicZ = 51u;

    constexpr int32_t kInvalidExpShift = std::numeric_limits<int32_t>::min();

    // Non-finite bitmask flags packed at 4 bits per scalar element in the
    // exact two-pass fallback path.
    constexpr uint32_t kNfPosInf = 1u;
    constexpr uint32_t kNfNegInf = 2u;
    constexpr uint32_t kNfNan    = 4u;

    inline int ceil_log2_i64(int64_t x)
    {
        if(x <= 1)
        {
            return 0;
        }
        int bits  = 0;
        int64_t v = x - 1;
        while(v > 0)
        {
            v >>= 1;
            ++bits;
        }
        return bits;
    }

    __device__ __forceinline__ bool is_finite_f32(const float x)
    {
        return (__float_as_uint(x) & kF32AbsMask) < kF32ExpMask;
    }

    __device__ __forceinline__ bool is_finite_f64(const double x)
    {
        return (static_cast<uint64_t>(__double_as_longlong(x)) & kF64AbsMask) < kF64ExpMask;
    }

    // Map finite floats to order-preserving non-negative IEEE-754 bits, and
    // map NaN/Inf to canonical kF32QNaN (largest uint32) so uint32 max always
    // propagates non-finite inputs.
    __device__ __forceinline__ uint32_t abs_bits_or_nan(const float x)
    {
        const uint32_t abs_bits = __float_as_uint(x) & kF32AbsMask;
        return (abs_bits >= kF32ExpMask) ? kF32QNaN : abs_bits;
    }

    __device__ __forceinline__ void set_overflow_flag(int32_t *overflow_flag)
    {
        if(overflow_flag != nullptr && *static_cast<const volatile int32_t *>(overflow_flag) == 0)
        {
            atomicOr(overflow_flag, 1);
        }
    }

    __device__ __forceinline__ void atomic_add_i64(int64_t *ptr, const int64_t val)
    {
        atomicAdd(reinterpret_cast<unsigned long long *>(ptr), static_cast<unsigned long long>(val));
    }

    // Right-shift an unsigned 64-bit integer by rshift >= 1 with IEEE-754
    // round-to-nearest-ties-to-even.
    __device__ __forceinline__ uint64_t rshift_round_nearest_even_u64(const uint64_t mag, const int rshift)
    {
        if(rshift >= 64)
        {
            if(rshift == 64)
            {
                return (mag > (1ull << 63)) ? 1ull : 0ull;
            }
            return 0ull;
        }
        uint64_t q          = mag >> rshift;
        const uint64_t rem  = mag & ((1ull << rshift) - 1ull);
        const uint64_t half = 1ull << (rshift - 1);
        if(rem > half || (rem == half && (q & 1ull) != 0ull))
        {
            q += 1ull;
        }
        return q;
    }

    // Bit-level IEEE-754 float32 -> int64 fixed-point converter.
    // Computes llrint(v * 2^exp_shift) with round-to-nearest-ties-to-even,
    // without FP64 arithmetic or -use_fast_math dependence.
    // Sets overflowed = true and returns 0 if exp_shift is kInvalidExpShift,
    // v is NaN/Inf, or |v * 2^exp_shift| >= 2^max_mag_bits.
    __device__ __forceinline__ int64_t
        float_to_fixed_i64_checked(const float v, const int exp_shift, const int max_mag_bits, bool &overflowed)
    {
        overflowed              = false;
        const uint32_t bits     = __float_as_uint(v);
        const uint32_t abs_bits = bits & kF32AbsMask;
        if(abs_bits == 0u)
        {
            return 0ll;
        }
        if(exp_shift == kInvalidExpShift)
        {
            overflowed = true;
            return 0ll;
        }
        const uint32_t exp_bits = abs_bits >> kF32MantBits;
        if(exp_bits == 0xFFu)
        {
            overflowed = true;
            return 0ll;
        }

        uint32_t mant;
        int unb_exp;
        const uint32_t frac = abs_bits & kF32MantMask;
        if(exp_bits == 0u)
        {
            // Subnormal: normalize so the leading 1 lands at bit 23.
            const int norm_shift = __clz(static_cast<int>(frac)) - 8; // in [1, 23]
            mant                 = frac << norm_shift;
            unb_exp              = -126 - norm_shift;
        }
        else
        {
            mant    = kF32HiddenBit | frac;
            unb_exp = static_cast<int>(exp_bits) - kF32ExpBias;
        }

        const int msb_pos = unb_exp + exp_shift;
        if(msb_pos >= max_mag_bits)
        {
            overflowed = true;
            return 0ll;
        }

        // kInvalidExpShift (INT32_MIN) is filtered above before forming shift,
        // and filtering shift <= -25 before negation guarantees -shift in [1, 24].
        const int shift = msb_pos - kF32MantBits;
        uint64_t q_abs;
        if(shift >= 0)
        {
            q_abs = static_cast<uint64_t>(mant) << shift;
        }
        else if(shift <= -25)
        {
            return 0ll;
        }
        else
        {
            const int rshift = -shift;
            q_abs            = rshift_round_nearest_even_u64(static_cast<uint64_t>(mant), rshift);
        }

        const bool neg = (bits & kF32SignMask) != 0u;
        return neg ? -static_cast<int64_t>(q_abs) : static_cast<int64_t>(q_abs);
    }

    __device__ __forceinline__ int64_t
        float_to_fixed_i64(const float v, const int exp_shift, const int max_mag_bits, int32_t *overflow_flag)
    {
        bool overflowed = false;
        const int64_t q = float_to_fixed_i64_checked(v, exp_shift, max_mag_bits, overflowed);
        if(overflowed)
        {
            set_overflow_flag(overflow_flag);
            return 0ll;
        }
        return q;
    }

    // Bit-level int64 fixed-point -> IEEE-754 float32 converter.
    // Computes round-to-nearest-ties-to-even of acc * 2^(-exp_shift) without
    // double rounding, intermediate underflow/overflow, or -use_fast_math drift.
    __device__ __forceinline__ float fixed_i64_to_float(const int64_t acc, const int exp_shift)
    {
        if(acc == 0)
        {
            return 0.0f;
        }
        const uint32_t sign = (acc < 0) ? kF32SignMask : 0u;
        const uint64_t mag  = (acc < 0) ? (0ull - static_cast<uint64_t>(acc)) : static_cast<uint64_t>(acc);
        const int msb       = 63 - __clzll(static_cast<long long>(mag));
        int unb_exp         = msb - exp_shift;

        if(unb_exp > kF32ExpBias)
        {
            return __uint_as_float(sign | kF32PosInf);
        }

        if(unb_exp >= -126)
        {
            uint32_t mant;
            if(msb <= kF32MantBits)
            {
                mant = static_cast<uint32_t>(mag << (kF32MantBits - msb));
            }
            else
            {
                uint64_t q = rshift_round_nearest_even_u64(mag, msb - kF32MantBits);
                if(q == kF32MantCarry)
                {
                    q       >>= 1;
                    unb_exp  += 1;
                    if(unb_exp > kF32ExpBias)
                    {
                        return __uint_as_float(sign | kF32PosInf);
                    }
                }
                mant = static_cast<uint32_t>(q);
            }
            const uint32_t bits
                = sign | (static_cast<uint32_t>(unb_exp + kF32ExpBias) << kF32MantBits) | (mant & kF32MantMask);
            return __uint_as_float(bits);
        }

        // Subnormal or underflow to signed zero.
        if(unb_exp < -150)
        {
            return __uint_as_float(sign);
        }
        const int sub_shift = 149 - exp_shift;
        uint32_t mant;
        if(sub_shift >= 0)
        {
            mant = static_cast<uint32_t>(mag << sub_shift);
        }
        else
        {
            mant = static_cast<uint32_t>(rshift_round_nearest_even_u64(mag, -sub_shift));
        }
        return __uint_as_float(sign | mant);
    }

    // Exact ceil(log2(x)) for finite positive x (so x <= 2^e strictly).
    __device__ __forceinline__ int ceil_log2_pos_float(const float x)
    {
        const uint32_t bits     = __float_as_uint(x);
        const uint32_t exp_bits = bits >> kF32MantBits;
        const uint32_t frac     = bits & kF32MantMask;
        if(exp_bits == 0u)
        {
            const int floor_e    = -118 - __clz(static_cast<int>(frac));
            const bool exact_pow = (frac & (frac - 1u)) == 0u;
            return exact_pow ? floor_e : (floor_e + 1);
        }
        const int floor_e = static_cast<int>(exp_bits) - kF32ExpBias;
        return (frac == 0u) ? floor_e : (floor_e + 1);
    }

    // Exact ceil(log2(x)) for finite positive binary64 x (so x <= 2^e strictly).
    __device__ __forceinline__ int ceil_log2_pos_double(const double x)
    {
        const uint64_t bits     = static_cast<uint64_t>(__double_as_longlong(x));
        const uint64_t exp_bits = bits >> kF64MantBits;
        const uint64_t frac     = bits & kF64MantMask;
        if(exp_bits == 0ull)
        {
            const int floor_e    = -1011 - __clzll(static_cast<long long>(frac));
            const bool exact_pow = (frac & (frac - 1ull)) == 0ull;
            return exact_pow ? floor_e : (floor_e + 1);
        }
        const int floor_e = static_cast<int>(exp_bits) - kF64ExpBias;
        return (frac == 0ull) ? floor_e : (floor_e + 1);
    }

    // Exact exp_shift from finite positive IEEE-754 magnitude bits (0 < max_bits < kF32ExpMask).
    // Guarantees msb_pos <= max_mag_bits - 1 for every finite value with |v| <= max_val.
    __device__ __forceinline__ int exp_shift_from_max_bits(const uint32_t max_bits, const int max_mag_bits)
    {
        const uint32_t exp_bits = max_bits >> kF32MantBits;
        int e_max;
        if(exp_bits == 0u)
        {
            e_max = -126 - (__clz(static_cast<int>(max_bits)) - 8);
        }
        else
        {
            e_max = static_cast<int>(exp_bits) - kF32ExpBias;
        }
        return (max_mag_bits - 1) - e_max;
    }

    __device__ __forceinline__ int ceil_div2_i32(const int e)
    {
        return (e >= 0) ? ((e + 1) / 2) : (e / 2);
    }

    // Precompute power-of-2 scale factor and unsigned magnitude cutoff for the
    // direct float-to-int64 conversion path. When exp_shift is in [-126, 124]
    // and max_mag_bits >= 24:
    //   - scale = 2^exp_shift is a normal binary32 power of 2;
    //   - any subnormal input satisfies |val| * 2^exp_shift < 2^-2 < 0.5 -> 0LL
    //     (independent of FTZ or -use_fast_math);
    //   - any normal input with abs_bits < limit_bits has |val| * 2^exp_shift < 2^max_mag_bits
    //     and either underflows below 0.5 (-> 0LL) or scales exactly without rounding,
    //     so __float2ll_rn(__fmul_rn(val, scale)) matches float_to_fixed_i64 bit-for-bit.
    // Outside [-126, 124] (including kInvalidExpShift), limit_bits = 0u routes all
    // nonzero values to the bit-level fallback accum_scalar_slow.
    __device__ __forceinline__ void compute_fast_scale_limit(
        const int exp_shift, const int max_mag_bits, float &scale, uint32_t &limit_bits
    )
    {
        if(exp_shift >= -126 && exp_shift <= 124)
        {
            scale               = __uint_as_float(static_cast<uint32_t>(exp_shift + kF32ExpBias) << kF32MantBits);
            const int limit_exp = max_mag_bits - exp_shift;
            limit_bits
                = (limit_exp >= 128) ? kF32ExpMask : (static_cast<uint32_t>(limit_exp + kF32ExpBias) << kF32MantBits);
        }
        else
        {
            scale      = 0.0f;
            limit_bits = 0u;
        }
    }

    __device__ __noinline__ void accum_scalar_slow(
        const float val, const int exp_shift, const int max_mag_bits, int64_t *dst, int32_t *overflow_flag
    )
    {
        if(exp_shift == kInvalidExpShift)
        {
            set_overflow_flag(overflow_flag);
            return;
        }
        const int64_t q = float_to_fixed_i64(val, exp_shift, max_mag_bits, overflow_flag);
        if(q != 0ll)
        {
            atomic_add_i64(dst, q);
        }
    }

    __device__ __forceinline__ void accum_scalar_fast_prepared(
        const float val,
        const int exp_shift,
        const float scale,
        const uint32_t limit_bits,
        const int max_mag_bits,
        int64_t *dst,
        int32_t *overflow_flag
    )
    {
        const uint32_t abs_bits = __float_as_uint(val) & kF32AbsMask;
        if(abs_bits != 0u)
        {
            if(abs_bits < limit_bits)
            {
                const int64_t q = __float2ll_rn(__fmul_rn(val, scale));
                if(q != 0ll)
                {
                    atomic_add_i64(dst, q);
                }
            }
            else
            {
                accum_scalar_slow(val, exp_shift, max_mag_bits, dst, overflow_flag);
            }
        }
    }

    __device__ __forceinline__ void record_nf_flag(uint32_t *nf_buf, const int64_t elem_idx, const uint32_t flag)
    {
        const uint32_t shift = static_cast<uint32_t>(elem_idx & 7ll) * 4u;
        atomicOr(nf_buf + (elem_idx >> 3), flag << shift);
    }

    __device__ __forceinline__ void accum_scalar_exact(
        const float val,
        const uint32_t max_bits,
        const int max_mag_bits,
        int64_t *dst,
        uint32_t *nf_buf,
        const int64_t elem_idx
    )
    {
        const uint32_t bits     = __float_as_uint(val);
        const uint32_t abs_bits = bits & kF32AbsMask;
        if(abs_bits == 0u)
        {
            return;
        }
        if(abs_bits >= kF32ExpMask)
        {
            const uint32_t flag
                = (abs_bits > kF32ExpMask) ? kNfNan : ((bits & kF32SignMask) != 0u ? kNfNegInf : kNfPosInf);
            record_nf_flag(nf_buf, elem_idx, flag);
            return;
        }
        if(max_bits == 0u)
        {
            record_nf_flag(nf_buf, elem_idx, kNfNan);
            return;
        }
        const int es    = exp_shift_from_max_bits(max_bits, max_mag_bits);
        bool overflowed = false;
        const int64_t q = float_to_fixed_i64_checked(val, es, max_mag_bits, overflowed);
        if(overflowed)
        {
            record_nf_flag(nf_buf, elem_idx, kNfNan);
            return;
        }
        if(q != 0ll)
        {
            atomic_add_i64(dst, q);
        }
    }

    struct AnalyticalExpShifts
    {
        int e_opac;
        int e_xy_x;
        int e_xy_y;
        int e_conic_x;
        int e_conic_y;
        int e_conic_z;
        bool ok;
    };

    // Derive conservative per-Gaussian power-of-2 exponents from the conic and
    // per-Gaussian v_alpha_bound. Uses double precision for the conic SPD
    // determinant and inverse diagonal to avoid fp32 cancellation on elongated
    // Gaussians, and explicit round-to-nearest-even intrinsics so the resulting
    // shifts do not depend on -use_fast_math.
    __device__ __forceinline__ AnalyticalExpShifts
        compute_analytical_exp_shifts(const vec3 &conic, const float v_alpha_bound, const int max_mag_bits)
    {
        AnalyticalExpShifts out{0, 0, 0, 0, 0, 0, false};
        const uint32_t va_bits = __float_as_uint(v_alpha_bound);
        const uint32_t va_abs  = va_bits & kF32AbsMask;
        if(va_abs >= kF32ExpMask || (va_abs != 0u && (va_bits & kF32SignMask) != 0u))
        {
            return out;
        }

        const float cx = conic.x;
        const float cy = conic.y;
        const float cz = conic.z;
        if(!is_finite_f32(cx) || !is_finite_f32(cy) || !is_finite_f32(cz) || !(cx > 0.f) || !(cz > 0.f))
        {
            return out;
        }

        const double d_cx = static_cast<double>(cx);
        const double d_cy = static_cast<double>(cy);
        const double d_cz = static_cast<double>(cz);
        const double det  = __dsub_rn(__dmul_rn(d_cx, d_cz), __dmul_rn(d_cy, d_cy));
        if(!(det > 0.0) || !is_finite_f64(det))
        {
            return out;
        }

        const double inv_det  = __ddiv_rn(1.0, det);
        const double sigma_xx = __dmul_rn(d_cz, inv_det);
        const double sigma_yy = __dmul_rn(d_cx, inv_det);
        if(!(sigma_xx > 0.0) || !(sigma_yy > 0.0) || !is_finite_f64(sigma_xx) || !is_finite_f64(sigma_yy))
        {
            return out;
        }

        if(va_abs == 0u)
        {
            const int zero_shift = (max_mag_bits - 1) + 126;
            out.e_opac           = zero_shift;
            out.e_xy_x           = zero_shift;
            out.e_xy_y           = zero_shift;
            out.e_conic_x        = zero_shift;
            out.e_conic_y        = zero_shift;
            out.e_conic_z        = zero_shift;
            out.ok               = true;
            return out;
        }

        const int e_alpha    = ceil_log2_pos_float(v_alpha_bound);
        const int e_cx       = ceil_log2_pos_float(cx);
        const int e_cz       = ceil_log2_pos_float(cz);
        const int e_sxx      = ceil_log2_pos_double(sigma_xx);
        const int e_syy      = ceil_log2_pos_double(sigma_yy);
        const int e_sqrt_cx  = ceil_div2_i32(e_cx);
        const int e_sqrt_cz  = ceil_div2_i32(e_cz);
        const int e_sqrt_sxx = ceil_div2_i32(e_sxx);
        const int e_sqrt_syy = ceil_div2_i32(e_syy);

        // Conservative per-warp upper bounds (<= 32 lanes * 4x fp32 T/ra drift margin = 2^7):
        //   |warpSum(v_opacity)| <= 2^7  * v_alpha_bound
        //   |warpSum(v_xy.x)|    <= 2^9  * sqrt(cx) * v_alpha_bound
        //   |warpSum(v_xy.y)|    <= 2^9  * sqrt(cz) * v_alpha_bound
        //   |warpSum(v_conic.x)| <= 2^10 * sigma_xx * v_alpha_bound
        //   |warpSum(v_conic.y)| <= 2^11 * sqrt(sigma_xx * sigma_yy) * v_alpha_bound
        //   |warpSum(v_conic.z)| <= 2^10 * sigma_yy * v_alpha_bound
        out.e_opac    = (max_mag_bits - 1) - (e_alpha + 7);
        out.e_xy_x    = (max_mag_bits - 1) - (e_alpha + e_sqrt_cx + 9);
        out.e_xy_y    = (max_mag_bits - 1) - (e_alpha + e_sqrt_cz + 9);
        out.e_conic_x = (max_mag_bits - 1) - (e_alpha + e_sxx + 10);
        out.e_conic_y = (max_mag_bits - 1) - (e_alpha + e_sqrt_sxx + e_sqrt_syy + 11);
        out.e_conic_z = (max_mag_bits - 1) - (e_alpha + e_syy + 10);
        out.ok        = true;
        return out;
    }

    __device__ __forceinline__ uint64_t pack_analytical_shifts(const AnalyticalExpShifts &s)
    {
        if(!s.ok)
        {
            return 0ull;
        }
        const int vals[6] = {s.e_opac, s.e_xy_x, s.e_xy_y, s.e_conic_x, s.e_conic_y, s.e_conic_z};
        uint64_t packed   = kShiftValidBit;
#    pragma unroll
        for(int idx = 0; idx < 6; ++idx)
        {
            const int biased = vals[idx] + kShiftBias;
            if(biased < 0 || biased > static_cast<int>(kShiftMask))
            {
                return 0ull;
            }
            packed |= (static_cast<uint64_t>(biased) << (kShiftPosOpac + static_cast<uint32_t>(idx) * kShiftWidth));
        }
        return packed;
    }

    __device__ __forceinline__ int unpack_shift(const uint64_t packed, const uint32_t bit_offset)
    {
        return static_cast<int>((packed >> bit_offset) & kShiftMask) - kShiftBias;
    }

    // Map geometry gradient lane (0..7) to its value, accumulator slot, and
    // packed shift bit offset.
    __device__ __forceinline__ void select_geom_grad_lane(
        const uint32_t lane,
        const int64_t g,
        const vec3 &v_conic_local,
        const vec2 &v_xy_local,
        const vec2 &v_xy_abs_local,
        const float v_opacity_local,
        int64_t *acc_conics,
        int64_t *acc_means2d,
        int64_t *acc_opacities,
        int64_t *acc_means2d_abs,
        float &val,
        int64_t *&dst_ptr,
        uint32_t &bit_off
    )
    {
        switch(lane)
        {
        case 0u:
            val     = v_conic_local.x;
            dst_ptr = acc_conics + g * 3;
            bit_off = kShiftPosConicX;
            break;
        case 1u:
            val     = v_conic_local.y;
            dst_ptr = acc_conics + g * 3 + 1;
            bit_off = kShiftPosConicY;
            break;
        case 2u:
            val     = v_conic_local.z;
            dst_ptr = acc_conics + g * 3 + 2;
            bit_off = kShiftPosConicZ;
            break;
        case 3u:
            val     = v_xy_local.x;
            dst_ptr = acc_means2d + g * 2;
            bit_off = kShiftPosXyX;
            break;
        case 4u:
            val     = v_xy_local.y;
            dst_ptr = acc_means2d + g * 2 + 1;
            bit_off = kShiftPosXyY;
            break;
        case 5u:
            val     = v_opacity_local;
            dst_ptr = acc_opacities + g;
            bit_off = kShiftPosOpac;
            break;
        case 6u:
            val     = v_xy_abs_local.x;
            dst_ptr = acc_means2d_abs + g * 2;
            bit_off = kShiftPosXyX;
            break;
        default:
            val     = v_xy_abs_local.y;
            dst_ptr = acc_means2d_abs + g * 2 + 1;
            bit_off = kShiftPosXyY;
            break;
        }
    }

    __global__ void precompute_gauss_shifts_kernel(
        const int64_t total_gaussians,
        const vec3 *__restrict__ conics,
        const uint32_t *__restrict__ gauss_va_bound_u32,
        const int max_mag_bits,
        uint64_t *__restrict__ gauss_shifts_out,
        int32_t *__restrict__ overflow_flag
    )
    {
        const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if(g >= total_gaussians)
        {
            return;
        }
        const uint32_t vb_u32 = gauss_va_bound_u32[g];
        if(vb_u32 == 0u)
        {
            // Never rasterized in any unmasked tile: do not read conics[g]
            // (which may hold uninitialized data for culled Gaussians).
            const int zero_shift = (max_mag_bits - 1) + 126;
            const AnalyticalExpShifts zero_shifts{
                zero_shift, zero_shift, zero_shift, zero_shift, zero_shift, zero_shift, true
            };
            gauss_shifts_out[g] = pack_analytical_shifts(zero_shifts);
            return;
        }
        if(vb_u32 >= kF32ExpMask)
        {
            gauss_shifts_out[g] = 0ull;
            set_overflow_flag(overflow_flag);
            return;
        }
        const AnalyticalExpShifts shifts
            = compute_analytical_exp_shifts(conics[g], __uint_as_float(vb_u32), max_mag_bits);
        gauss_shifts_out[g] = pack_analytical_shifts(shifts);
    }

    __device__ __forceinline__ void record_max_abs_and_nf(
        const float val, uint32_t *max_abs_ptr, uint32_t *nf_buf, const int64_t elem_idx
    )
    {
        const uint32_t bits     = __float_as_uint(val);
        const uint32_t abs_bits = bits & kF32AbsMask;
        if(abs_bits >= kF32ExpMask)
        {
            const uint32_t flag
                = (abs_bits > kF32ExpMask) ? kNfNan : ((bits & kF32SignMask) != 0u ? kNfNegInf : kNfPosInf);
            record_nf_flag(nf_buf, elem_idx, flag);
        }
        else if(abs_bits > 0u)
        {
            atomicMax(max_abs_ptr, abs_bits);
        }
    }

    template<bool ACCUM_PASS>
    __device__ __forceinline__ void emit_exact_component(
        const float val,
        uint32_t *max_base,
        uint32_t *nf_base,
        [[maybe_unused]] int64_t *acc_base,
        [[maybe_unused]] const int max_mag_bits,
        const int64_t elem_idx
    )
    {
        if constexpr(ACCUM_PASS)
        {
            accum_scalar_exact(val, max_base[elem_idx], max_mag_bits, acc_base + elem_idx, nf_base, elem_idx);
        }
        else
        {
            record_max_abs_and_nf(val, max_base + elem_idx, nf_base, elem_idx);
        }
    }

    // -----------------------------------------------------------------------
    // Pass 0: Fused per-tile bounds over only unmasked tiles and rasterized
    // Gaussians (flatten_ids), yielding per-Gaussian v_alpha bounds (taking the
    // max across touched tiles) and per-image-per-channel v_render_colors
    // bounds.
    // -----------------------------------------------------------------------

    template<uint32_t CDIM, uint32_t WARP_SIZE>
    __global__ void pass0_tile_bounds_kernel(
        const uint32_t I,
        const int64_t n_isects,
        const bool packed,
        const float *__restrict__ colors,      // [..., N, CDIM] or [nnz, CDIM]
        const float *__restrict__ backgrounds, // [..., CDIM] or nullptr
        const bool *__restrict__ masks,        // [..., tile_height, tile_width] or nullptr
        const uint32_t image_width,
        const uint32_t image_height,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        const int64_t *__restrict__ tile_offsets,  // [..., tile_height, tile_width]
        const int32_t *__restrict__ flatten_ids,   // [n_isects]
        const float *__restrict__ v_render_colors, // [..., image_height, image_width, CDIM]
        const float *__restrict__ v_render_alphas, // [..., image_height, image_width, 1]
        uint32_t *__restrict__ gauss_va_bound_u32, // [total_gaussians], zero-initialized
        uint32_t *__restrict__ img_gc_max_u32      // [n_bound_imgs, CDIM], zero-initialized
    )
    {
        static_assert(WARP_SIZE == 16u || WARP_SIZE == 32u, "WARP_SIZE must be 16 or 32");
        constexpr uint32_t kNumWarps = (WARP_SIZE == 32u) ? 8u : 1u;

        auto block                    = cg::this_thread_block();
        const uint32_t linear_blk_idx = block.group_index().x;
        const uint32_t image_tiles_u  = tile_width * tile_height;
        const uint32_t image_id       = linear_blk_idx / image_tiles_u;
        const uint32_t tile_id        = linear_blk_idx % image_tiles_u;
        const uint32_t tile_y         = tile_id / tile_width;
        const uint32_t tile_x         = tile_id % tile_width;
        const uint32_t i              = tile_y * tile_size + block.thread_index().y;
        const uint32_t j              = tile_x * tile_size + block.thread_index().x;

        const int64_t image_pixels  = static_cast<int64_t>(image_height) * image_width;
        const int64_t image_tiles   = static_cast<int64_t>(tile_height) * tile_width;
        tile_offsets               += static_cast<int64_t>(image_id) * image_tiles;
        if(masks != nullptr)
        {
            masks += static_cast<int64_t>(image_id) * image_tiles;
            if(!masks[tile_id])
            {
                return;
            }
        }

        const int64_t range_start = tile_offsets[tile_id];
        const int64_t range_end
            = (image_id == I - 1) && (tile_id == image_tiles_u - 1u) ? n_isects : tile_offsets[tile_id + 1];
        if(range_start >= range_end)
        {
            return;
        }

        v_render_colors += static_cast<int64_t>(image_id) * image_pixels * CDIM;
        v_render_alphas += static_cast<int64_t>(image_id) * image_pixels;
        if(backgrounds != nullptr)
        {
            backgrounds += static_cast<int64_t>(image_id) * CDIM;
        }

        const bool inside                     = (i < image_height && j < image_width);
        const int64_t pix_id                  = inside ? (static_cast<int64_t>(i) * image_width + j) : 0ll;
        const uint32_t tr                     = block.thread_rank();
        const uint32_t block_size             = block.size();
        cg::thread_block_tile<WARP_SIZE> warp = cg::tiled_partition<WARP_SIZE>(block);
        const uint32_t warp_id                = tr / WARP_SIZE;

        __shared__ uint32_t sh_warp_ga[kNumWarps];
        __shared__ uint32_t sh_gc[CDIM];
        __shared__ uint32_t sh_col[CDIM];
        __shared__ uint32_t sh_tile_va_bound;

        const uint32_t local_ga = inside ? abs_bits_or_nan(v_render_alphas[pix_id]) : 0u;
        const uint32_t warp_ga  = cg::reduce(warp, local_ga, cg::greater<uint32_t>());
        if(warp.thread_rank() == 0u)
        {
            sh_warp_ga[warp_id] = warp_ga;
        }

        if constexpr(CDIM <= 8u)
        {
            __shared__ uint32_t sh_warp_gc[kNumWarps][CDIM];
            __shared__ uint32_t sh_warp_col[kNumWarps][CDIM];

            uint32_t local_gc[CDIM];
            if(inside)
            {
                const float *vrc_ptr = v_render_colors + pix_id * CDIM;
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    local_gc[k] = abs_bits_or_nan(vrc_ptr[k]);
                }
            }
            else
            {
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    local_gc[k] = 0u;
                }
            }

            uint32_t local_col[CDIM];
#    pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                local_col[k] = 0u;
            }
            for(int64_t idx = range_start + tr; idx < range_end; idx += block_size)
            {
                const int64_t g    = static_cast<int64_t>(flatten_ids[idx]);
                const float *c_ptr = colors + g * CDIM;
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    const uint32_t bits = abs_bits_or_nan(c_ptr[k]);
                    if(bits > local_col[k])
                    {
                        local_col[k] = bits;
                    }
                }
            }

#    pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                const uint32_t wgc  = cg::reduce(warp, local_gc[k], cg::greater<uint32_t>());
                const uint32_t wcol = cg::reduce(warp, local_col[k], cg::greater<uint32_t>());
                if(warp.thread_rank() == 0u)
                {
                    sh_warp_gc[warp_id][k]  = wgc;
                    sh_warp_col[warp_id][k] = wcol;
                }
            }
            block.sync();

            if(tr < CDIM)
            {
                uint32_t mgc  = sh_warp_gc[0][tr];
                uint32_t mcol = sh_warp_col[0][tr];
                if constexpr(kNumWarps > 1u)
                {
#    pragma unroll
                    for(uint32_t w = 1; w < kNumWarps; ++w)
                    {
                        if(sh_warp_gc[w][tr] > mgc)
                        {
                            mgc = sh_warp_gc[w][tr];
                        }
                        if(sh_warp_col[w][tr] > mcol)
                        {
                            mcol = sh_warp_col[w][tr];
                        }
                    }
                }
                sh_gc[tr]  = mgc;
                sh_col[tr] = mcol;
            }
            block.sync();
        }
        else
        {
            for(uint32_t k = tr; k < CDIM; k += block_size)
            {
                sh_gc[k]  = 0u;
                sh_col[k] = 0u;
            }
            block.sync();

            for(uint32_t k = 0; k < CDIM; ++k)
            {
                const uint32_t bits = inside ? abs_bits_or_nan(v_render_colors[pix_id * CDIM + k]) : 0u;
                const uint32_t wm   = cg::reduce(warp, bits, cg::greater<uint32_t>());
                if(warp.thread_rank() == 0u && wm > 0u)
                {
                    atomicMax(&sh_gc[k], wm);
                }
            }

            const uint32_t lane = warp.thread_rank();
            if constexpr(CDIM <= 4u * WARP_SIZE)
            {
                constexpr uint32_t kColsPerLane = (CDIM + WARP_SIZE - 1u) / WARP_SIZE;
                uint32_t local_col[kColsPerLane];
#    pragma unroll
                for(uint32_t j_c = 0; j_c < kColsPerLane; ++j_c)
                {
                    local_col[j_c] = 0u;
                }
                for(int64_t idx = range_start + warp_id; idx < range_end; idx += kNumWarps)
                {
                    const int64_t g    = static_cast<int64_t>(flatten_ids[idx]);
                    const float *c_ptr = colors + g * CDIM;
#    pragma unroll
                    for(uint32_t j_c = 0; j_c < kColsPerLane; ++j_c)
                    {
                        const uint32_t k = j_c * WARP_SIZE + lane;
                        if(k < CDIM)
                        {
                            const uint32_t bits = abs_bits_or_nan(c_ptr[k]);
                            if(bits > local_col[j_c])
                            {
                                local_col[j_c] = bits;
                            }
                        }
                    }
                }
#    pragma unroll
                for(uint32_t j_c = 0; j_c < kColsPerLane; ++j_c)
                {
                    const uint32_t k = j_c * WARP_SIZE + lane;
                    if(k < CDIM && local_col[j_c] > 0u)
                    {
                        atomicMax(&sh_col[k], local_col[j_c]);
                    }
                }
            }
            else
            {
                for(int64_t idx = range_start + warp_id; idx < range_end; idx += kNumWarps)
                {
                    const int64_t g    = static_cast<int64_t>(flatten_ids[idx]);
                    const float *c_ptr = colors + g * CDIM;
                    for(uint32_t k = lane; k < CDIM; k += WARP_SIZE)
                    {
                        const uint32_t bits = abs_bits_or_nan(c_ptr[k]);
                        if(bits > 0u)
                        {
                            atomicMax(&sh_col[k], bits);
                        }
                    }
                }
            }
            block.sync();
        }

        // Reduce tile v_render_colors max into per-image-per-channel bound.
        const uint32_t bound_img = packed ? 0u : image_id;
        uint32_t *img_gc_dst     = img_gc_max_u32 + static_cast<int64_t>(bound_img) * CDIM;
        for(uint32_t k = tr; k < CDIM; k += block_size)
        {
            const uint32_t gc_bits = sh_gc[k];
            if(gc_bits > 0u && img_gc_dst[k] < gc_bits)
            {
                atomicMax(img_gc_dst + k, gc_bits);
            }
        }

        // Compute conservative tile v_alpha upper bound with explicit RN ops.
        if(tr == 0u)
        {
            uint32_t ga_bits = sh_warp_ga[0];
            if constexpr(kNumWarps > 1u)
            {
#    pragma unroll
                for(uint32_t w = 1; w < kNumWarps; ++w)
                {
                    if(sh_warp_ga[w] > ga_bits)
                    {
                        ga_bits = sh_warp_ga[w];
                    }
                }
            }

            bool va_nonfinite = (ga_bits >= kF32ExpMask);
            float va_bound    = va_nonfinite ? __uint_as_float(kF32QNaN) : __uint_as_float(ga_bits);

            if(!va_nonfinite)
            {
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    const uint32_t gc_bits = sh_gc[k];
                    const uint32_t c_bits  = sh_col[k];
                    if(gc_bits >= kF32ExpMask || c_bits >= kF32ExpMask)
                    {
                        va_nonfinite = true;
                        break;
                    }
                    float b_abs_val = 0.0f;
                    if(backgrounds != nullptr)
                    {
                        const uint32_t b_abs = __float_as_uint(backgrounds[k]) & kF32AbsMask;
                        if(b_abs >= kF32ExpMask)
                        {
                            va_nonfinite = true;
                            break;
                        }
                        b_abs_val = __uint_as_float(b_abs);
                    }
                    if(gc_bits != 0u)
                    {
                        const float gc_val = __uint_as_float(gc_bits);
                        const float c_val  = __uint_as_float(c_bits);
                        const float term   = __fmul_rn(__fadd_rn(__fmul_rn(2.0f, c_val), b_abs_val), gc_val);
                        va_bound           = __fadd_rn(va_bound, term);
                        if(!is_finite_f32(va_bound))
                        {
                            va_nonfinite = true;
                            break;
                        }
                    }
                }
            }

            if(va_nonfinite)
            {
                sh_tile_va_bound = kF32QNaN;
            }
            else
            {
                // Setting the LSB (1 subnormal ULP) guarantees every rasterized
                // Gaussian receives a nonzero bound while unrasterized ones stay 0u.
                sh_tile_va_bound = (__float_as_uint(va_bound) & kF32AbsMask) | 1u;
            }
        }
        block.sync();

        const uint32_t tile_va_bound_u32 = sh_tile_va_bound;
        for(int64_t idx = range_start + tr; idx < range_end; idx += block_size)
        {
            const int64_t g = static_cast<int64_t>(flatten_ids[idx]);
            if(gauss_va_bound_u32[g] < tile_va_bound_u32)
            {
                atomicMax(gauss_va_bound_u32 + g, tile_va_bound_u32);
            }
        }
    }

    __global__ void finalize_img_e_rgb_kernel(
        const int64_t n_img_c,
        const uint32_t *__restrict__ img_gc_max_u32, // [n_bound_imgs * CDIM]
        const int max_mag_bits,
        int32_t *__restrict__ e_rgb_out // [n_bound_imgs * CDIM]
    )
    {
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if(idx >= n_img_c)
        {
            return;
        }
        const uint32_t gc_bits = img_gc_max_u32[idx];
        if(gc_bits >= kF32ExpMask)
        {
            e_rgb_out[idx] = kInvalidExpShift;
        }
        else if(gc_bits == 0u)
        {
            e_rgb_out[idx] = (max_mag_bits - 1) + 126;
        }
        else
        {
            const int e_gc = ceil_log2_pos_float(__uint_as_float(gc_bits));
            // Per-warp bound: |warpSum(alpha * T * v_render_c[k])| <= 64 * g_c_max[k] (2^6).
            e_rgb_out[idx] = (max_mag_bits - 1) - (e_gc + 6);
        }
    }

    // -----------------------------------------------------------------------
    // Single-pass deterministic backward kernel (analytical exponents)
    // -----------------------------------------------------------------------

    template<uint32_t CDIM, uint32_t WARP_SIZE>
    __global__ void rasterize_to_pixels_3dgs_bwd_det_fast_kernel(
        const uint32_t I,
        const int64_t n_isects,
        const bool packed,
        // fwd inputs
        const vec2 *__restrict__ means2d,      // [..., N, 2] or [nnz, 2]
        const vec3 *__restrict__ conics,       // [..., N, 3] or [nnz, 3]
        const float *__restrict__ colors,      // [..., N, CDIM] or [nnz, CDIM]
        const float *__restrict__ opacities,   // [..., N] or [nnz]
        const float *__restrict__ backgrounds, // [..., CDIM] or nullptr
        const bool *__restrict__ masks,        // [..., tile_height, tile_width] or nullptr
        const uint32_t image_width,
        const uint32_t image_height,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        const int64_t *__restrict__ tile_offsets, // [..., tile_height, tile_width]
        const int32_t *__restrict__ flatten_ids,  // [n_isects]
        // fwd outputs
        const float *__restrict__ render_alphas, // [..., image_height, image_width, 1]
        const int32_t *__restrict__ last_ids,    // [..., image_height, image_width]
        // grad outputs
        const float *__restrict__ v_render_colors, // [..., image_height, image_width, CDIM]
        const float *__restrict__ v_render_alphas, // [..., image_height, image_width, 1]
        // Pass 0 bounds
        const int32_t *__restrict__ e_rgb,         // [n_bound_imgs, CDIM]
        const uint64_t *__restrict__ gauss_shifts, // [total_gaussians]
        const int max_mag_bits,
        // fixed-point int64 accumulators
        int64_t *__restrict__ acc_means2d_abs, // [..., N, 2] or [nnz, 2] or nullptr
        int64_t *__restrict__ acc_means2d,     // [..., N, 2] or [nnz, 2]
        int64_t *__restrict__ acc_conics,      // [..., N, 3] or [nnz, 3]
        int64_t *__restrict__ acc_colors,      // [..., N, CDIM] or [nnz, CDIM]
        int64_t *__restrict__ acc_opacities,   // [..., N] or [nnz]
        int32_t *__restrict__ overflow_flag    // [1]
    )
    {
        static_assert(WARP_SIZE == 16u || WARP_SIZE == 32u, "WARP_SIZE must be 16 or 32");

        auto block              = cg::this_thread_block();
        auto linear_block_index = block.group_index().x;
        dim3 block_index(
            linear_block_index / (tile_width * tile_height),
            (linear_block_index / tile_width) % tile_height,
            linear_block_index % tile_width
        );

        const uint32_t image_id = block_index.x;
        const uint32_t tile_id  = block_index.y * tile_width + block_index.z;
        const uint32_t i        = block_index.y * tile_size + block.thread_index().y;
        const uint32_t j        = block_index.z * tile_size + block.thread_index().x;

        const int64_t image_pixels  = static_cast<int64_t>(image_height) * image_width;
        const int64_t image_tiles   = static_cast<int64_t>(tile_height) * tile_width;
        tile_offsets               += static_cast<int64_t>(image_id) * image_tiles;
        render_alphas              += static_cast<int64_t>(image_id) * image_pixels;
        last_ids                   += static_cast<int64_t>(image_id) * image_pixels;
        v_render_colors            += static_cast<int64_t>(image_id) * image_pixels * CDIM;
        v_render_alphas            += static_cast<int64_t>(image_id) * image_pixels;
        if(backgrounds != nullptr)
        {
            backgrounds += static_cast<int64_t>(image_id) * CDIM;
        }
        if(masks != nullptr)
        {
            masks += static_cast<int64_t>(image_id) * image_tiles;
        }

        if(masks != nullptr && !masks[tile_id])
        {
            return;
        }

        const int64_t range_start = tile_offsets[tile_id];
        const int64_t range_end
            = (image_id == I - 1) && (tile_id == tile_width * tile_height - 1) ? n_isects : tile_offsets[tile_id + 1];
        const uint32_t block_size       = block.size();
        const int64_t num_intersections = range_end - range_start;
        if(num_intersections <= 0)
        {
            return;
        }

        const uint32_t tr = block.thread_rank();
        __shared__ int32_t sh_overflow;
        if(tr == 0u)
        {
            sh_overflow = *static_cast<const volatile int32_t *>(overflow_flag);
        }
        block.sync();
        if(sh_overflow != 0)
        {
            return;
        }

        const float px       = static_cast<float>(j) + 0.5f;
        const float py       = static_cast<float>(i) + 0.5f;
        const int32_t pix_id = min(i * image_width + j, image_width * image_height - 1);
        const bool inside    = (i < image_height && j < image_width);

        const int64_t num_batches = (num_intersections + block_size - 1) / block_size;

        extern __shared__ int s[];
        int32_t *id_batch      = reinterpret_cast<int32_t *>(s);                          // [block_size]
        vec3 *xy_opacity_batch = reinterpret_cast<vec3 *>(&id_batch[block_size]);         // [block_size]
        vec3 *conic_batch      = reinterpret_cast<vec3 *>(&xy_opacity_batch[block_size]); // [block_size]
        float *rgbs_batch      = reinterpret_cast<float *>(&conic_batch[block_size]);     // [block_size * CDIM]

        const float T_final     = 1.0f - render_alphas[pix_id];
        float T                 = T_final;
        float buffer[CDIM]      = {0.f};
        const int32_t bin_final = inside ? last_ids[pix_id] : 0;

        float v_render_c[CDIM];
#    pragma unroll
        for(uint32_t k = 0; k < CDIM; ++k)
        {
            v_render_c[k] = v_render_colors[static_cast<int64_t>(pix_id) * CDIM + k];
        }
        const float v_render_a = v_render_alphas[pix_id];

        const uint32_t bound_img = packed ? 0u : image_id;
        const int32_t *e_rgb_img = e_rgb + static_cast<int64_t>(bound_img) * CDIM;
        const bool compute_abs   = (acc_means2d_abs != nullptr);

        cg::thread_block_tile<WARP_SIZE> warp = cg::tiled_partition<WARP_SIZE>(block);
        const uint32_t lane                   = warp.thread_rank();
        const int32_t warp_bin_final          = cg::reduce(warp, bin_final, cg::greater<int>());

        // Cache per-lane color scale and magnitude cutoff for this tile.
        [[maybe_unused]] int32_t my_e_rgb    = 0;
        [[maybe_unused]] float my_rgb_scale  = 0.0f;
        [[maybe_unused]] uint32_t my_rgb_lim = 0u;
        if constexpr(WARP_SIZE == 32u && CDIM <= 24u)
        {
            if(lane >= 8u && lane < 8u + CDIM)
            {
                my_e_rgb = e_rgb_img[lane - 8u];
                compute_fast_scale_limit(my_e_rgb, max_mag_bits, my_rgb_scale, my_rgb_lim);
            }
        }
        else if constexpr(WARP_SIZE == 32u && CDIM == 32u)
        {
            my_e_rgb = e_rgb_img[lane];
            compute_fast_scale_limit(my_e_rgb, max_mag_bits, my_rgb_scale, my_rgb_lim);
        }

        for(int64_t b = 0; b < num_batches; ++b)
        {
            if(b > 0)
            {
                if(tr == 0u)
                {
                    sh_overflow = *static_cast<const volatile int32_t *>(overflow_flag);
                }
                block.sync();
                if(sh_overflow != 0)
                {
                    return;
                }
            }

            const int64_t batch_end_offset = num_intersections - 1 - static_cast<int64_t>(block_size) * b;
            const int64_t remaining        = batch_end_offset + 1;
            const uint32_t batch_size      = static_cast<uint32_t>(remaining < block_size ? remaining : block_size);
            const int64_t idx              = range_start + batch_end_offset - tr;
            if(idx >= range_start)
            {
                const int32_t g      = flatten_ids[idx];
                id_batch[tr]         = g;
                const vec2 xy        = means2d[g];
                const float opac     = opacities[g];
                xy_opacity_batch[tr] = {xy.x, xy.y, opac};
                conic_batch[tr]      = conics[g];
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    rgbs_batch[tr * CDIM + k] = colors[static_cast<int64_t>(g) * CDIM + k];
                }
            }
            block.sync();

            const int64_t first_t64 = batch_end_offset > warp_bin_final ? batch_end_offset - warp_bin_final : 0;
            const uint32_t first_t  = first_t64 < batch_size ? static_cast<uint32_t>(first_t64) : batch_size;
            for(uint32_t t = first_t; t < batch_size; ++t)
            {
                bool valid = inside;
                if(batch_end_offset - static_cast<int64_t>(t) > bin_final)
                {
                    valid = false;
                }
                float alpha = 0.f;
                float opac  = 0.f;
                vec2 delta  = {0.f, 0.f};
                vec3 conic  = {0.f, 0.f, 0.f};
                float vis   = 0.f;

                if(valid)
                {
                    conic                   = conic_batch[t];
                    const vec3 xy_opac      = xy_opacity_batch[t];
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

                if(!warp.any(valid))
                {
                    continue;
                }

                float v_rgb_local[CDIM] = {0.f};
                vec3 v_conic_local      = {0.f, 0.f, 0.f};
                vec2 v_xy_local         = {0.f, 0.f};
                vec2 v_xy_abs_local     = {0.f, 0.f};
                float v_opacity_local   = 0.f;

                if(valid)
                {
                    rasterize_to_pixels_3dgs_blend_bwd<CDIM>(
                        conic,
                        delta,
                        opac,
                        vis,
                        alpha,
                        rgbs_batch + t * CDIM,
                        v_render_c,
                        v_render_a,
                        T_final,
                        backgrounds,
                        compute_abs,
                        T,
                        buffer,
                        v_rgb_local,
                        v_conic_local,
                        v_xy_local,
                        v_xy_abs_local,
                        v_opacity_local
                    );
                }

                warpSum<CDIM>(v_rgb_local, warp);
                warpSum(v_conic_local, warp);
                warpSum(v_xy_local, warp);
                if(compute_abs)
                {
                    warpSum(v_xy_abs_local, warp);
                }
                warpSum(v_opacity_local, warp);

                // warpSum broadcasts every reduced gradient to all lanes in the
                // partition, so lanes convert and atomically accumulate distinct
                // components in parallel.
                const int64_t g = static_cast<int64_t>(id_batch[t]);
                if constexpr(WARP_SIZE == 32u && CDIM <= 24u)
                {
                    if(lane < 8u + CDIM)
                    {
                        bool do_write    = true;
                        float val        = 0.0f;
                        int es           = 0;
                        float sc_f       = 0.0f;
                        uint32_t lim_b   = 0u;
                        int64_t *dst_ptr = nullptr;

                        if(lane < 8u)
                        {
                            const uint64_t psh = __ldg(gauss_shifts + g);
                            if((psh & kShiftValidBit) == 0ull)
                            {
                                if(lane == 0u)
                                {
                                    set_overflow_flag(overflow_flag);
                                }
                                do_write = false;
                            }
                            else if(lane >= 6u && !compute_abs)
                            {
                                do_write = false;
                            }
                            else
                            {
                                uint32_t bit_off = kShiftPosOpac;
                                select_geom_grad_lane(
                                    lane,
                                    g,
                                    v_conic_local,
                                    v_xy_local,
                                    v_xy_abs_local,
                                    v_opacity_local,
                                    acc_conics,
                                    acc_means2d,
                                    acc_opacities,
                                    acc_means2d_abs,
                                    val,
                                    dst_ptr,
                                    bit_off
                                );
                                es = unpack_shift(psh, bit_off);
                                compute_fast_scale_limit(es, max_mag_bits, sc_f, lim_b);
                            }
                        }
                        else
                        {
                            const uint32_t k = lane - 8u;
#    pragma unroll
                            for(uint32_t c_idx = 0; c_idx < CDIM; ++c_idx)
                            {
                                if(k == c_idx)
                                {
                                    val = v_rgb_local[c_idx];
                                }
                            }
                            es      = my_e_rgb;
                            sc_f    = my_rgb_scale;
                            lim_b   = my_rgb_lim;
                            dst_ptr = acc_colors + g * CDIM + k;
                        }

                        if(do_write)
                        {
                            accum_scalar_fast_prepared(val, es, sc_f, lim_b, max_mag_bits, dst_ptr, overflow_flag);
                        }
                    }
                }
                else
                {
                    // Accumulate color gradients across partition lanes.
                    if constexpr(WARP_SIZE == 32u && CDIM == 32u)
                    {
                        float c_val = 0.0f;
#    pragma unroll
                        for(uint32_t c_idx = 0; c_idx < 32u; ++c_idx)
                        {
                            if(lane == c_idx)
                            {
                                c_val = v_rgb_local[c_idx];
                            }
                        }
                        accum_scalar_fast_prepared(
                            c_val,
                            my_e_rgb,
                            my_rgb_scale,
                            my_rgb_lim,
                            max_mag_bits,
                            acc_colors + g * 32 + lane,
                            overflow_flag
                        );
                    }
                    else if constexpr(CDIM <= 64u)
                    {
#    pragma unroll
                        for(uint32_t base = 0; base < CDIM; base += WARP_SIZE)
                        {
                            const uint32_t k = base + lane;
                            if(k < CDIM)
                            {
                                float c_val = 0.0f;
#    pragma unroll
                                for(uint32_t off = 0; off < WARP_SIZE; ++off)
                                {
                                    if(base + off < CDIM && lane == off)
                                    {
                                        c_val = v_rgb_local[base + off];
                                    }
                                }
                                const int32_t es = e_rgb_img[k];
                                float sc_f;
                                uint32_t lim_b;
                                compute_fast_scale_limit(es, max_mag_bits, sc_f, lim_b);
                                accum_scalar_fast_prepared(
                                    c_val, es, sc_f, lim_b, max_mag_bits, acc_colors + g * CDIM + k, overflow_flag
                                );
                            }
                        }
                    }
                    else
                    {
                        for(uint32_t base = 0; base < CDIM; base += WARP_SIZE)
                        {
                            const uint32_t k = base + lane;
                            if(k < CDIM)
                            {
                                const float c_val = v_rgb_local[k];
                                const int32_t es  = e_rgb_img[k];
                                float sc_f;
                                uint32_t lim_b;
                                compute_fast_scale_limit(es, max_mag_bits, sc_f, lim_b);
                                accum_scalar_fast_prepared(
                                    c_val, es, sc_f, lim_b, max_mag_bits, acc_colors + g * CDIM + k, overflow_flag
                                );
                            }
                        }
                    }

                    // Accumulate geometry gradients on lanes 0..7.
                    if(lane < 8u)
                    {
                        const uint64_t psh = __ldg(gauss_shifts + g);
                        if((psh & kShiftValidBit) == 0ull)
                        {
                            if(lane == 0u)
                            {
                                set_overflow_flag(overflow_flag);
                            }
                        }
                        else if(lane < 6u || compute_abs)
                        {
                            float val        = 0.0f;
                            int64_t *dst_ptr = nullptr;
                            uint32_t bit_off = kShiftPosOpac;
                            select_geom_grad_lane(
                                lane,
                                g,
                                v_conic_local,
                                v_xy_local,
                                v_xy_abs_local,
                                v_opacity_local,
                                acc_conics,
                                acc_means2d,
                                acc_opacities,
                                acc_means2d_abs,
                                val,
                                dst_ptr,
                                bit_off
                            );
                            const int es = unpack_shift(psh, bit_off);
                            float sc_f;
                            uint32_t lim_b;
                            compute_fast_scale_limit(es, max_mag_bits, sc_f, lim_b);
                            accum_scalar_fast_prepared(val, es, sc_f, lim_b, max_mag_bits, dst_ptr, overflow_flag);
                        }
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Dequantize kernel for the analytical-exponent pass
    // -----------------------------------------------------------------------

    template<uint32_t CDIM>
    __global__ void dequantize_det_fast_kernel(
        const int64_t total_gaussians,
        const uint32_t N,
        const bool packed,
        const int32_t *__restrict__ overflow_flag,
        const int32_t *__restrict__ e_rgb,         // [n_bound_imgs, CDIM]
        const uint64_t *__restrict__ gauss_shifts, // [total_gaussians]
        const int64_t *__restrict__ acc_means2d_abs,
        const int64_t *__restrict__ acc_means2d,
        const int64_t *__restrict__ acc_conics,
        const int64_t *__restrict__ acc_colors,
        const int64_t *__restrict__ acc_opacities,
        float *__restrict__ v_means2d_abs,
        float *__restrict__ v_means2d,
        float *__restrict__ v_conics,
        float *__restrict__ v_colors,
        float *__restrict__ v_opacities
    )
    {
        if(*overflow_flag != 0)
        {
            return;
        }
        const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if(g >= total_gaussians)
        {
            return;
        }

        const uint32_t bound_img = packed ? 0u : static_cast<uint32_t>(g / N);
        const int32_t *e_rgb_img = e_rgb + static_cast<int64_t>(bound_img) * CDIM;

        const int64_t *acc_rgb_ptr = acc_colors + g * CDIM;
        float *v_rgb_ptr           = v_colors + g * CDIM;
#    pragma unroll
        for(uint32_t k = 0; k < CDIM; ++k)
        {
            const int64_t acc = acc_rgb_ptr[k];
            v_rgb_ptr[k]      = (acc == 0ll) ? 0.0f : fixed_i64_to_float(acc, e_rgb_img[k]);
        }

        const int64_t a_opac    = acc_opacities[g];
        const int64_t a_xy_x    = acc_means2d[g * 2];
        const int64_t a_xy_y    = acc_means2d[g * 2 + 1];
        const int64_t a_conic_x = acc_conics[g * 3];
        const int64_t a_conic_y = acc_conics[g * 3 + 1];
        const int64_t a_conic_z = acc_conics[g * 3 + 2];
        const int64_t a_abs_x   = (acc_means2d_abs != nullptr) ? acc_means2d_abs[g * 2] : 0ll;
        const int64_t a_abs_y   = (acc_means2d_abs != nullptr) ? acc_means2d_abs[g * 2 + 1] : 0ll;

        const bool any_nonzero
            = (a_opac | a_xy_x | a_xy_y | a_conic_x | a_conic_y | a_conic_z | a_abs_x | a_abs_y) != 0ll;
        if(!any_nonzero)
        {
            v_opacities[g]       = 0.0f;
            v_means2d[g * 2]     = 0.0f;
            v_means2d[g * 2 + 1] = 0.0f;
            v_conics[g * 3]      = 0.0f;
            v_conics[g * 3 + 1]  = 0.0f;
            v_conics[g * 3 + 2]  = 0.0f;
            if(v_means2d_abs != nullptr)
            {
                v_means2d_abs[g * 2]     = 0.0f;
                v_means2d_abs[g * 2 + 1] = 0.0f;
            }
            return;
        }

        const uint64_t psh   = gauss_shifts[g];
        const int e_opac     = unpack_shift(psh, kShiftPosOpac);
        const int e_xy_x     = unpack_shift(psh, kShiftPosXyX);
        const int e_xy_y     = unpack_shift(psh, kShiftPosXyY);
        const int e_conic_x  = unpack_shift(psh, kShiftPosConicX);
        const int e_conic_y  = unpack_shift(psh, kShiftPosConicY);
        const int e_conic_z  = unpack_shift(psh, kShiftPosConicZ);
        v_opacities[g]       = fixed_i64_to_float(a_opac, e_opac);
        v_means2d[g * 2]     = fixed_i64_to_float(a_xy_x, e_xy_x);
        v_means2d[g * 2 + 1] = fixed_i64_to_float(a_xy_y, e_xy_y);
        v_conics[g * 3]      = fixed_i64_to_float(a_conic_x, e_conic_x);
        v_conics[g * 3 + 1]  = fixed_i64_to_float(a_conic_y, e_conic_y);
        v_conics[g * 3 + 2]  = fixed_i64_to_float(a_conic_z, e_conic_z);
        if(v_means2d_abs != nullptr)
        {
            v_means2d_abs[g * 2]     = fixed_i64_to_float(a_abs_x, e_xy_x);
            v_means2d_abs[g * 2 + 1] = fixed_i64_to_float(a_abs_y, e_xy_y);
        }
    }

    // -----------------------------------------------------------------------
    // Exact two-pass fallback kernel:
    //   ACCUM_PASS == false: record per-component max-abs and non-finite flags
    //   ACCUM_PASS == true:  accumulate with per-component fixed-point shifts
    // -----------------------------------------------------------------------

    template<uint32_t CDIM, uint32_t WARP_SIZE, bool ACCUM_PASS>
    __global__ void rasterize_to_pixels_3dgs_bwd_det_exact_kernel(
        const uint32_t I,
        const int64_t n_isects,
        const vec2 *__restrict__ means2d,
        const vec3 *__restrict__ conics,
        const float *__restrict__ colors,
        const float *__restrict__ opacities,
        const float *__restrict__ backgrounds,
        const bool *__restrict__ masks,
        const uint32_t image_width,
        const uint32_t image_height,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        const int64_t *__restrict__ tile_offsets,
        const int32_t *__restrict__ flatten_ids,
        const float *__restrict__ render_alphas,
        const int32_t *__restrict__ last_ids,
        const float *__restrict__ v_render_colors,
        const float *__restrict__ v_render_alphas,
        const int max_mag_bits,
        uint32_t *__restrict__ max_means2d_abs,
        uint32_t *__restrict__ max_means2d,
        uint32_t *__restrict__ max_conics,
        uint32_t *__restrict__ max_colors,
        uint32_t *__restrict__ max_opacities,
        uint32_t *__restrict__ nf_means2d_abs,
        uint32_t *__restrict__ nf_means2d,
        uint32_t *__restrict__ nf_conics,
        uint32_t *__restrict__ nf_colors,
        uint32_t *__restrict__ nf_opacities,
        int64_t *__restrict__ acc_means2d_abs,
        int64_t *__restrict__ acc_means2d,
        int64_t *__restrict__ acc_conics,
        int64_t *__restrict__ acc_colors,
        int64_t *__restrict__ acc_opacities
    )
    {
        static_assert(WARP_SIZE == 16u || WARP_SIZE == 32u, "WARP_SIZE must be 16 or 32");

        auto block              = cg::this_thread_block();
        auto linear_block_index = block.group_index().x;
        dim3 block_index(
            linear_block_index / (tile_width * tile_height),
            (linear_block_index / tile_width) % tile_height,
            linear_block_index % tile_width
        );

        const uint32_t image_id = block_index.x;
        const uint32_t tile_id  = block_index.y * tile_width + block_index.z;
        const uint32_t i        = block_index.y * tile_size + block.thread_index().y;
        const uint32_t j        = block_index.z * tile_size + block.thread_index().x;

        const int64_t image_pixels  = static_cast<int64_t>(image_height) * image_width;
        const int64_t image_tiles   = static_cast<int64_t>(tile_height) * tile_width;
        tile_offsets               += static_cast<int64_t>(image_id) * image_tiles;
        render_alphas              += static_cast<int64_t>(image_id) * image_pixels;
        last_ids                   += static_cast<int64_t>(image_id) * image_pixels;
        v_render_colors            += static_cast<int64_t>(image_id) * image_pixels * CDIM;
        v_render_alphas            += static_cast<int64_t>(image_id) * image_pixels;
        if(backgrounds != nullptr)
        {
            backgrounds += static_cast<int64_t>(image_id) * CDIM;
        }
        if(masks != nullptr)
        {
            masks += static_cast<int64_t>(image_id) * image_tiles;
        }

        if(masks != nullptr && !masks[tile_id])
        {
            return;
        }

        const float px       = static_cast<float>(j) + 0.5f;
        const float py       = static_cast<float>(i) + 0.5f;
        const int32_t pix_id = min(i * image_width + j, image_width * image_height - 1);
        const bool inside    = (i < image_height && j < image_width);

        const int64_t range_start = tile_offsets[tile_id];
        const int64_t range_end
            = (image_id == I - 1) && (tile_id == tile_width * tile_height - 1) ? n_isects : tile_offsets[tile_id + 1];
        const uint32_t block_size       = block.size();
        const int64_t num_intersections = range_end - range_start;
        const int64_t num_batches       = (num_intersections + block_size - 1) / block_size;

        extern __shared__ int s[];
        int32_t *id_batch      = reinterpret_cast<int32_t *>(s);
        vec3 *xy_opacity_batch = reinterpret_cast<vec3 *>(&id_batch[block_size]);
        vec3 *conic_batch      = reinterpret_cast<vec3 *>(&xy_opacity_batch[block_size]);
        float *rgbs_batch      = reinterpret_cast<float *>(&conic_batch[block_size]);

        const float T_final     = 1.0f - render_alphas[pix_id];
        float T                 = T_final;
        float buffer[CDIM]      = {0.f};
        const int32_t bin_final = inside ? last_ids[pix_id] : 0;

        float v_render_c[CDIM];
#    pragma unroll
        for(uint32_t k = 0; k < CDIM; ++k)
        {
            v_render_c[k] = v_render_colors[static_cast<int64_t>(pix_id) * CDIM + k];
        }
        const float v_render_a = v_render_alphas[pix_id];
        const bool compute_abs = (max_means2d_abs != nullptr);

        const uint32_t tr                     = block.thread_rank();
        cg::thread_block_tile<WARP_SIZE> warp = cg::tiled_partition<WARP_SIZE>(block);
        const int32_t warp_bin_final          = cg::reduce(warp, bin_final, cg::greater<int>());

        for(int64_t b = 0; b < num_batches; ++b)
        {
            block.sync();

            const int64_t batch_end_offset = num_intersections - 1 - static_cast<int64_t>(block_size) * b;
            const int64_t remaining        = batch_end_offset + 1;
            const uint32_t batch_size      = static_cast<uint32_t>(remaining < block_size ? remaining : block_size);
            const int64_t idx              = range_start + batch_end_offset - tr;
            if(idx >= range_start)
            {
                const int32_t g      = flatten_ids[idx];
                id_batch[tr]         = g;
                const vec2 xy        = means2d[g];
                const float opac     = opacities[g];
                xy_opacity_batch[tr] = {xy.x, xy.y, opac};
                conic_batch[tr]      = conics[g];
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    rgbs_batch[tr * CDIM + k] = colors[static_cast<int64_t>(g) * CDIM + k];
                }
            }
            block.sync();

            const int64_t first_t64 = batch_end_offset > warp_bin_final ? batch_end_offset - warp_bin_final : 0;
            const uint32_t first_t  = first_t64 < batch_size ? static_cast<uint32_t>(first_t64) : batch_size;
            for(uint32_t t = first_t; t < batch_size; ++t)
            {
                bool valid = inside;
                if(batch_end_offset - static_cast<int64_t>(t) > bin_final)
                {
                    valid = false;
                }
                float alpha = 0.f;
                float opac  = 0.f;
                vec2 delta  = {0.f, 0.f};
                vec3 conic  = {0.f, 0.f, 0.f};
                float vis   = 0.f;

                if(valid)
                {
                    conic                   = conic_batch[t];
                    const vec3 xy_opac      = xy_opacity_batch[t];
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

                if(!warp.any(valid))
                {
                    continue;
                }

                float v_rgb_local[CDIM] = {0.f};
                vec3 v_conic_local      = {0.f, 0.f, 0.f};
                vec2 v_xy_local         = {0.f, 0.f};
                vec2 v_xy_abs_local     = {0.f, 0.f};
                float v_opacity_local   = 0.f;

                if(valid)
                {
                    rasterize_to_pixels_3dgs_blend_bwd<CDIM>(
                        conic,
                        delta,
                        opac,
                        vis,
                        alpha,
                        rgbs_batch + t * CDIM,
                        v_render_c,
                        v_render_a,
                        T_final,
                        backgrounds,
                        compute_abs,
                        T,
                        buffer,
                        v_rgb_local,
                        v_conic_local,
                        v_xy_local,
                        v_xy_abs_local,
                        v_opacity_local
                    );
                }

                warpSum<CDIM>(v_rgb_local, warp);
                warpSum(v_conic_local, warp);
                warpSum(v_xy_local, warp);
                if(compute_abs)
                {
                    warpSum(v_xy_abs_local, warp);
                }
                warpSum(v_opacity_local, warp);

                if(warp.thread_rank() == 0)
                {
                    const int64_t g = static_cast<int64_t>(id_batch[t]);
#    pragma unroll
                    for(uint32_t k = 0; k < CDIM; ++k)
                    {
                        emit_exact_component<ACCUM_PASS>(
                            v_rgb_local[k], max_colors, nf_colors, acc_colors, max_mag_bits, g * CDIM + k
                        );
                    }

                    const int64_t conic_base = g * 3;
                    emit_exact_component<ACCUM_PASS>(
                        v_conic_local.x, max_conics, nf_conics, acc_conics, max_mag_bits, conic_base
                    );
                    emit_exact_component<ACCUM_PASS>(
                        v_conic_local.y, max_conics, nf_conics, acc_conics, max_mag_bits, conic_base + 1
                    );
                    emit_exact_component<ACCUM_PASS>(
                        v_conic_local.z, max_conics, nf_conics, acc_conics, max_mag_bits, conic_base + 2
                    );

                    const int64_t xy_base = g * 2;
                    emit_exact_component<ACCUM_PASS>(
                        v_xy_local.x, max_means2d, nf_means2d, acc_means2d, max_mag_bits, xy_base
                    );
                    emit_exact_component<ACCUM_PASS>(
                        v_xy_local.y, max_means2d, nf_means2d, acc_means2d, max_mag_bits, xy_base + 1
                    );

                    if(compute_abs)
                    {
                        emit_exact_component<ACCUM_PASS>(
                            v_xy_abs_local.x, max_means2d_abs, nf_means2d_abs, acc_means2d_abs, max_mag_bits, xy_base
                        );
                        emit_exact_component<ACCUM_PASS>(
                            v_xy_abs_local.y,
                            max_means2d_abs,
                            nf_means2d_abs,
                            acc_means2d_abs,
                            max_mag_bits,
                            xy_base + 1
                        );
                    }

                    emit_exact_component<ACCUM_PASS>(
                        v_opacity_local, max_opacities, nf_opacities, acc_opacities, max_mag_bits, g
                    );
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Exact two-pass fallback: dequantize and propagate non-finite values
    // -----------------------------------------------------------------------

    __global__ void dequantize_det_exact_1d_kernel(
        const int64_t numel,
        const int64_t *__restrict__ acc,
        const uint32_t *__restrict__ max_abs,
        const uint32_t *__restrict__ nf_buf,
        const int max_mag_bits,
        float *__restrict__ out
    )
    {
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if(idx >= numel)
        {
            return;
        }

        const uint32_t shift = static_cast<uint32_t>(idx & 7ll) * 4u;
        const uint32_t nf    = (nf_buf[idx >> 3] >> shift) & 0xFu;
        if((nf & kNfNan) != 0u || ((nf & kNfPosInf) != 0u && (nf & kNfNegInf) != 0u))
        {
            out[idx] = __uint_as_float(kF32QNaN);
            return;
        }
        if((nf & kNfPosInf) != 0u)
        {
            out[idx] = __uint_as_float(kF32PosInf);
            return;
        }
        if((nf & kNfNegInf) != 0u)
        {
            out[idx] = __uint_as_float(kF32NegInf);
            return;
        }

        const uint32_t max_bits = max_abs[idx];
        const int64_t a         = acc[idx];
        if(max_bits == 0u || a == 0ll)
        {
            out[idx] = 0.0f;
            return;
        }
        const int es = exp_shift_from_max_bits(max_bits, max_mag_bits);
        out[idx]     = fixed_i64_to_float(a, es);
    }

    void launch_dequantize_exact_1d(
        const int64_t numel,
        const at::Tensor &acc,
        const at::Tensor &max_abs,
        const at::Tensor &nf_buf,
        const int max_mag_bits,
        at::Tensor &out,
        const c10::cuda::CUDAStream stream
    )
    {
        if(numel == 0)
        {
            return;
        }
        constexpr uint32_t kThreads = 256;
        const uint32_t blocks       = static_cast<uint32_t>((numel + kThreads - 1) / kThreads);
        dequantize_det_exact_1d_kernel<<<blocks, kThreads, 0, stream>>>(
            numel,
            acc.const_data_ptr<int64_t>(),
            reinterpret_cast<const uint32_t *>(max_abs.const_data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t *>(nf_buf.const_data_ptr<int32_t>()),
            max_mag_bits,
            out.data_ptr<float>()
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
} // namespace

void launch_rasterize_to_pixels_3dgs_bwd_det_kernel(
    // Gaussian parameters
    const at::Tensor means2d,                   // [..., N, 2] or [nnz, 2]
    const at::Tensor conics,                    // [..., N, 3] or [nnz, 3]
    const at::Tensor colors,                    // [..., N, channels] or [nnz, channels]
    const at::Tensor opacities,                 // [..., N] or [nnz]
    const at::optional<at::Tensor> backgrounds, // [..., channels]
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
    const at::Tensor v_render_colors, // [..., image_height, image_width, channels]
    const at::Tensor v_render_alphas, // [..., image_height, image_width, 1]
    // outputs
    at::optional<at::Tensor> v_means2d_abs, // [..., N, 2] or [nnz, 2]
    at::Tensor v_means2d,                   // [..., N, 2] or [nnz, 2]
    at::Tensor v_conics,                    // [..., N, 3] or [nnz, 3]
    at::Tensor v_colors,                    // [..., N, channels] or [nnz, channels]
    at::Tensor v_opacities                  // [..., N] or [nnz]
)
{
    const bool packed             = means2d.dim() == 2;
    const uint32_t N              = packed ? 0u : static_cast<uint32_t>(means2d.size(-2));
    const uint32_t tile_height    = static_cast<uint32_t>(tile_offsets.size(-2));
    const uint32_t tile_width     = static_cast<uint32_t>(tile_offsets.size(-1));
    const int64_t n_isects        = flatten_ids.size(0);
    const int64_t total_gaussians = means2d.numel() / 2;
    const int64_t image_pixels    = static_cast<int64_t>(image_height) * image_width;

    if(n_isects == 0
       || total_gaussians == 0
       || image_width == 0
       || image_height == 0
       || tile_height == 0
       || tile_width == 0
       || render_alphas.numel() < image_pixels)
    {
        return;
    }

    const uint32_t I = static_cast<uint32_t>(render_alphas.numel() / image_pixels);
    if(I == 0)
    {
        return;
    }

    TORCH_CHECK(
        tile_size == 4u || tile_size == 16u, "Unsupported tile_size ", tile_size, "; supported values are {4, 16}."
    );

    const int32_t channels = static_cast<int32_t>(colors.size(-1));
    TORCH_CHECK_VALUE(
        SupportedChannels::contains(channels),
        "Unsupported number of color channels: ",
        channels,
        ". To add support, rebuild gsplat with this channel count included "
        "in -DGSPLAT_NUM_CHANNELS=... (see gsplat/cuda/csrc/Config.h)."
    );

    // Exact upper bound on partition additions hitting any single Gaussian in one image.
    const uint32_t warp_size          = (tile_size == 4u) ? 16u : 32u;
    const int64_t warps_per_tile      = static_cast<int64_t>(tile_size) * tile_size / warp_size;
    const int64_t max_warps_per_image = static_cast<int64_t>(tile_width) * tile_height * warps_per_tile;
    const int max_warps_bits          = std::max(1, ceil_log2_i64(max_warps_per_image));
    TORCH_CHECK(
        max_warps_bits <= 38,
        "Image resolution exceeds deterministic fixed-point warp headroom (max_warps_bits=",
        max_warps_bits,
        ")"
    );
    const int max_mag_bits = 62 - max_warps_bits;

    const dim3 threads     = {tile_size, tile_size, 1};
    const uint32_t n_tiles = I * tile_height * tile_width;
    const dim3 grid        = {n_tiles, 1, 1};
    const auto stream      = at::cuda::getCurrentCUDAStream();

    const auto i64_opt = means2d.options().dtype(at::kLong);
    const auto i32_opt = means2d.options().dtype(at::kInt);

    const uint32_t n_bound_imgs = packed ? 1u : I;

    auto launch_kernel = [&]<typename ChannelsT>()
    {
        constexpr uint32_t CDIM = ChannelsT::value;

        const int64_t shmem_size = static_cast<int64_t>(tile_size)
                                 * tile_size
                                 * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3) + sizeof(float) * CDIM);

        // Pass 0: fused per-tile magnitude bounds over rasterized Gaussians,
        // per-image color shift setup, and per-Gaussian geometry shift precomputation.
        const int64_t n_img_c        = static_cast<int64_t>(n_bound_imgs) * CDIM;
        const int64_t p0_total       = total_gaussians + n_img_c + 1;
        at::Tensor pass0_i32         = at::zeros({p0_total}, i32_opt);
        int32_t *pass0_base          = pass0_i32.data_ptr<int32_t>();
        uint32_t *gauss_va_bound_ptr = reinterpret_cast<uint32_t *>(pass0_base);
        uint32_t *img_gc_max_ptr     = gauss_va_bound_ptr + total_gaussians;
        int32_t *overflow_ptr        = pass0_base + total_gaussians + n_img_c;
        at::Tensor overflow_flag     = pass0_i32.narrow(0, p0_total - 1, 1);

        at::Tensor e_rgb        = at::empty({n_img_c}, i32_opt);
        at::Tensor gauss_shifts = at::empty({total_gaussians}, i64_opt);

        auto launch_pass0 = [&]<uint32_t WARP_SIZE>()
        {
            pass0_tile_bounds_kernel<CDIM, WARP_SIZE><<<grid, threads, 0, stream>>>(
                I,
                n_isects,
                packed,
                colors.const_data_ptr<float>(),
                backgrounds.has_value() ? backgrounds.value().const_data_ptr<float>() : nullptr,
                masks.has_value() ? masks.value().const_data_ptr<bool>() : nullptr,
                image_width,
                image_height,
                tile_size,
                tile_width,
                tile_height,
                tile_offsets.const_data_ptr<int64_t>(),
                flatten_ids.const_data_ptr<int32_t>(),
                v_render_colors.const_data_ptr<float>(),
                v_render_alphas.const_data_ptr<float>(),
                gauss_va_bound_ptr,
                img_gc_max_ptr
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };

        if(tile_size == 16u)
        {
            launch_pass0.template operator()<32u>();
        }
        else
        {
            launch_pass0.template operator()<16u>();
        }

        {
            constexpr uint32_t kFinThreads = 256;
            const uint32_t fin_blocks      = static_cast<uint32_t>((n_img_c + kFinThreads - 1) / kFinThreads);
            finalize_img_e_rgb_kernel<<<fin_blocks, kFinThreads, 0, stream>>>(
                n_img_c, img_gc_max_ptr, max_mag_bits, e_rgb.data_ptr<int32_t>()
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }

        {
            constexpr uint32_t kShThreads = 256;
            const uint32_t sh_blocks      = static_cast<uint32_t>((total_gaussians + kShThreads - 1) / kShThreads);
            precompute_gauss_shifts_kernel<<<sh_blocks, kShThreads, 0, stream>>>(
                total_gaussians,
                reinterpret_cast<const vec3 *>(conics.const_data_ptr<float>()),
                gauss_va_bound_ptr,
                max_mag_bits,
                reinterpret_cast<uint64_t *>(gauss_shifts.data_ptr<int64_t>()),
                overflow_ptr
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }

        // Allocate contiguous int64 fixed-point accumulators.
        const bool has_abs      = v_means2d_abs.has_value();
        const int64_t n_xy      = total_gaussians * 2;
        const int64_t n_conic   = total_gaussians * 3;
        const int64_t n_col     = total_gaussians * CDIM;
        const int64_t n_opac    = total_gaussians;
        const int64_t n_abs     = has_abs ? n_xy : 0;
        const int64_t acc_total = n_xy + n_conic + n_col + n_opac + n_abs;
        at::Tensor acc_all      = at::zeros({acc_total}, i64_opt);

        int64_t off               = 0;
        at::Tensor acc_means2d    = acc_all.narrow(0, off, n_xy);
        off                      += n_xy;
        at::Tensor acc_conics     = acc_all.narrow(0, off, n_conic);
        off                      += n_conic;
        at::Tensor acc_colors     = acc_all.narrow(0, off, n_col);
        off                      += n_col;
        at::Tensor acc_opacities  = acc_all.narrow(0, off, n_opac);
        off                      += n_opac;
        at::Tensor acc_means2d_abs;
        if(has_abs)
        {
            acc_means2d_abs = acc_all.narrow(0, off, n_abs);
        }

        // Pass 1: single-pass fixed-point accumulation with analytical shifts.
        auto launch_fast = [&]<uint32_t WARP_SIZE>()
        {
            if(cudaFuncSetAttribute(
                   rasterize_to_pixels_3dgs_bwd_det_fast_kernel<CDIM, WARP_SIZE>,
                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                   static_cast<int>(shmem_size)
               )
               != cudaSuccess)
            {
                AT_ERROR(
                    "Failed to set maximum shared memory size (requested ",
                    shmem_size,
                    " bytes), try lowering tile_size."
                );
            }
            rasterize_to_pixels_3dgs_bwd_det_fast_kernel<CDIM, WARP_SIZE>
                <<<grid, threads, static_cast<size_t>(shmem_size), stream>>>(
                    I,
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
                    tile_offsets.const_data_ptr<int64_t>(),
                    flatten_ids.const_data_ptr<int32_t>(),
                    render_alphas.const_data_ptr<float>(),
                    last_ids.const_data_ptr<int32_t>(),
                    v_render_colors.const_data_ptr<float>(),
                    v_render_alphas.const_data_ptr<float>(),
                    e_rgb.const_data_ptr<int32_t>(),
                    reinterpret_cast<const uint64_t *>(gauss_shifts.const_data_ptr<int64_t>()),
                    max_mag_bits,
                    has_abs ? acc_means2d_abs.data_ptr<int64_t>() : nullptr,
                    acc_means2d.data_ptr<int64_t>(),
                    acc_conics.data_ptr<int64_t>(),
                    acc_colors.data_ptr<int64_t>(),
                    acc_opacities.data_ptr<int64_t>(),
                    overflow_ptr
                );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };

        if(tile_size == 16u)
        {
            launch_fast.template operator()<32u>();
        }
        else
        {
            launch_fast.template operator()<16u>();
        }

        // Enqueue the overflow-guarded dequantize kernel before reading
        // overflow_flag on the host so the normal path avoids an extra stream stall.
        {
            constexpr uint32_t kDqThreads = 256;
            const uint32_t dq_blocks      = static_cast<uint32_t>((total_gaussians + kDqThreads - 1) / kDqThreads);
            dequantize_det_fast_kernel<CDIM><<<dq_blocks, kDqThreads, 0, stream>>>(
                total_gaussians,
                N,
                packed,
                overflow_ptr,
                e_rgb.const_data_ptr<int32_t>(),
                reinterpret_cast<const uint64_t *>(gauss_shifts.const_data_ptr<int64_t>()),
                has_abs ? acc_means2d_abs.const_data_ptr<int64_t>() : nullptr,
                acc_means2d.const_data_ptr<int64_t>(),
                acc_conics.const_data_ptr<int64_t>(),
                acc_colors.const_data_ptr<int64_t>(),
                acc_opacities.const_data_ptr<int64_t>(),
                has_abs ? v_means2d_abs.value().data_ptr<float>() : nullptr,
                v_means2d.data_ptr<float>(),
                v_conics.data_ptr<float>(),
                v_colors.data_ptr<float>(),
                v_opacities.data_ptr<float>()
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }

        // Check overflow flag (single int32 D2H read; 0 on normal inputs).
        if(overflow_flag.item<int32_t>() == 0)
        {
            return;
        }

        // Fallback: exact two-pass accumulation when Pass 1 flagged overflow or non-finite inputs.
        acc_all.zero_();

        auto nf_words = [](int64_t n) -> int64_t
        {
            return (n + 7) / 8;
        };
        at::Tensor max_means2d = at::zeros({total_gaussians * 2}, i32_opt);
        at::Tensor max_conics  = at::zeros({total_gaussians * 3}, i32_opt);
        at::Tensor max_colors  = at::zeros({total_gaussians * CDIM}, i32_opt);
        at::Tensor max_opac    = at::zeros({total_gaussians}, i32_opt);
        at::Tensor nf_means2d  = at::zeros({nf_words(total_gaussians * 2)}, i32_opt);
        at::Tensor nf_conics   = at::zeros({nf_words(total_gaussians * 3)}, i32_opt);
        at::Tensor nf_colors   = at::zeros({nf_words(total_gaussians * CDIM)}, i32_opt);
        at::Tensor nf_opac     = at::zeros({nf_words(total_gaussians)}, i32_opt);
        at::Tensor max_means2d_abs;
        at::Tensor nf_means2d_abs;
        if(has_abs)
        {
            max_means2d_abs = at::zeros({total_gaussians * 2}, i32_opt);
            nf_means2d_abs  = at::zeros({nf_words(total_gaussians * 2)}, i32_opt);
        }

        auto launch_exact_pass = [&]<uint32_t WARP_SIZE, bool ACCUM_PASS>()
        {
            if(cudaFuncSetAttribute(
                   rasterize_to_pixels_3dgs_bwd_det_exact_kernel<CDIM, WARP_SIZE, ACCUM_PASS>,
                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                   static_cast<int>(shmem_size)
               )
               != cudaSuccess)
            {
                AT_ERROR(
                    "Failed to set maximum shared memory size (requested ",
                    shmem_size,
                    " bytes), try lowering tile_size."
                );
            }
            rasterize_to_pixels_3dgs_bwd_det_exact_kernel<CDIM, WARP_SIZE, ACCUM_PASS>
                <<<grid, threads, static_cast<size_t>(shmem_size), stream>>>(
                    I,
                    n_isects,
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
                    tile_offsets.const_data_ptr<int64_t>(),
                    flatten_ids.const_data_ptr<int32_t>(),
                    render_alphas.const_data_ptr<float>(),
                    last_ids.const_data_ptr<int32_t>(),
                    v_render_colors.const_data_ptr<float>(),
                    v_render_alphas.const_data_ptr<float>(),
                    max_mag_bits,
                    has_abs ? reinterpret_cast<uint32_t *>(max_means2d_abs.data_ptr<int32_t>()) : nullptr,
                    reinterpret_cast<uint32_t *>(max_means2d.data_ptr<int32_t>()),
                    reinterpret_cast<uint32_t *>(max_conics.data_ptr<int32_t>()),
                    reinterpret_cast<uint32_t *>(max_colors.data_ptr<int32_t>()),
                    reinterpret_cast<uint32_t *>(max_opac.data_ptr<int32_t>()),
                    has_abs ? reinterpret_cast<uint32_t *>(nf_means2d_abs.data_ptr<int32_t>()) : nullptr,
                    reinterpret_cast<uint32_t *>(nf_means2d.data_ptr<int32_t>()),
                    reinterpret_cast<uint32_t *>(nf_conics.data_ptr<int32_t>()),
                    reinterpret_cast<uint32_t *>(nf_colors.data_ptr<int32_t>()),
                    reinterpret_cast<uint32_t *>(nf_opac.data_ptr<int32_t>()),
                    (ACCUM_PASS && has_abs) ? acc_means2d_abs.data_ptr<int64_t>() : nullptr,
                    ACCUM_PASS ? acc_means2d.data_ptr<int64_t>() : nullptr,
                    ACCUM_PASS ? acc_conics.data_ptr<int64_t>() : nullptr,
                    ACCUM_PASS ? acc_colors.data_ptr<int64_t>() : nullptr,
                    ACCUM_PASS ? acc_opacities.data_ptr<int64_t>() : nullptr
                );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };

        if(tile_size == 16u)
        {
            launch_exact_pass.template operator()<32u, false>();
            launch_exact_pass.template operator()<32u, true>();
        }
        else
        {
            launch_exact_pass.template operator()<16u, false>();
            launch_exact_pass.template operator()<16u, true>();
        }

        launch_dequantize_exact_1d(
            total_gaussians * 2, acc_means2d, max_means2d, nf_means2d, max_mag_bits, v_means2d, stream
        );
        launch_dequantize_exact_1d(
            total_gaussians * 3, acc_conics, max_conics, nf_conics, max_mag_bits, v_conics, stream
        );
        launch_dequantize_exact_1d(
            total_gaussians * CDIM, acc_colors, max_colors, nf_colors, max_mag_bits, v_colors, stream
        );
        launch_dequantize_exact_1d(
            total_gaussians, acc_opacities, max_opac, nf_opac, max_mag_bits, v_opacities, stream
        );
        if(has_abs)
        {
            launch_dequantize_exact_1d(
                total_gaussians * 2,
                acc_means2d_abs,
                max_means2d_abs,
                nf_means2d_abs,
                max_mag_bits,
                v_means2d_abs.value(),
                stream
            );
        }
    };

    const bool dispatched = dispatch::dispatch(SupportedChannels{channels}, std::move(launch_kernel));
    TORCH_CHECK(dispatched, "dispatch failed: no matching compile-time instantiation for runtime parameters");
}
} // namespace gsplat

#endif
