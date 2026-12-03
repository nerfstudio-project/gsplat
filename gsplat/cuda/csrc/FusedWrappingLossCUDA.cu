// This file contains source code from the fused-ssim library obtained from
// https://github.com/rahul-goel/fused-ssim. The fused-ssim library is licensed under the MIT
// License. Refer to ORSB 5512107 for more. Original license text follows.

// Copyright (c) 2024 Rahul Goel
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Config.h"
#if GSPLAT_BUILD_LOSSES

#    include "Common.h"
#    include "FusedWrappingLoss.h"
#    include "ImagePartition.h"
#    include "Utils.h"

#    include <ATen/Dispatch_v2.h>
#    include <ATen/ops/from_blob.h>
#    include <c10/cuda/CUDAException.h>
#    include <torch/csrc/cuda/nccl.h>
#    include <cub/cub.cuh>
#    include <cooperative_groups.h>

#    include <cmath>
#    include <limits>
#    include <vector>

namespace gsplat
{
namespace
{
    namespace cg = cooperative_groups;

    // Tensor rows: photometric sum, distortion sum/count, normal sum/count, axis sum.
    // Both normal terms use the same valid-pixel count.
    // Float64 keeps counts exact for batches above 2^24 pixels.
    constexpr int kPhotoSum        = 0;
    constexpr int kDistortionSum   = 1;
    constexpr int kDistortionCount = 2;
    constexpr int kNormalSum       = 3;
    constexpr int kNormalCount     = 4;
    constexpr int kAxisSum         = 5;
    constexpr int kStatisticCount  = 6;

    __device__ bool normalValid(
        const float *alpha, const float *target, int b, int y, int x, int H, int W, float min_alpha, bool strict
    )
    {
        const int p = b * H * W + y * W + x;
        if(!(alpha[p] >= min_alpha))
        {
            return false;
        }
        if(strict)
        {
            if(y == 0 || x == 0 || y == H - 1 || x == W - 1)
            {
                return false;
            }
            if(!(alpha[p - W] >= min_alpha
                 && alpha[p + W] >= min_alpha
                 && alpha[p - 1] >= min_alpha
                 && alpha[p + 1] >= min_alpha))
            {
                return false;
            }
        }
        const int q    = b * 3 * H * W + y * W + x;
        const float tx = target[q], ty = target[q + H * W], tz = target[q + 2 * H * W];
        return tx * tx + ty * ty + tz * tz > 0.0f;
    }

    // ------------------------------------------
    // Constant Memory for Gaussian Coefficients
    // ------------------------------------------
    __constant__ float cGauss[11]
        = {0.001028380123898387f,
           0.0075987582094967365f,
           0.036000773310661316f,
           0.10936068743467331f,
           0.21300552785396576f,
           0.26601171493530273f,
           0.21300552785396576f,
           0.10936068743467331f,
           0.036000773310661316f,
           0.0075987582094967365f,
           0.001028380123898387f};

// ------------------------------------------
// Block and Shared Memory Dimensions
// ------------------------------------------
#    define BLOCK_X kImageBlockWidth
#    define BLOCK_Y kImageBlockHeight
#    define HALO    5

#    define SHARED_X (BLOCK_X + 2 * HALO)
#    define SHARED_Y (BLOCK_Y + 2 * HALO)

// For partial results after horizontal pass
#    define CONV_X BLOCK_X
#    define CONV_Y SHARED_Y

    // ------------------------------------------
    // Utility: Safe pixel fetch w/ zero padding
    // ------------------------------------------
    template<typename scalar_t>
    __device__ __forceinline__ float getPixelValue(
        const scalar_t *img, int b, int c, int y, int x, int CH, int H, int W
    )
    {
        if(x < 0 || x >= W || y < 0 || y >= H)
        {
            return 0.0f;
        }
        return img[b * CH * H * W + c * H * W + y * W + x];
    }

    // ------------------------------------------
    // Forward Kernel: Combined Photometric and Geometry Losses
    //  - Reuses SSIM's shared image tile for L1.
    //  - Reduces photometric values over channels and geometry once per pixel.
    //  - Saves SSIM partial derivatives for backward without materializing loss maps.
    // ------------------------------------------
    template<typename scalar_t>
    __global__ void fusedWrappingKernel(
        int localToGlobalOffset,
        int B,
        int H,
        int W,
        int CH,
        float l1_weight,
        float ssim_weight,
        float C1,
        float C2,
        const float *__restrict__ img1,
        const scalar_t *__restrict__ img2,
        double *__restrict__ loss_tiles,
        const float *__restrict__ variance,
        const float *__restrict__ normals,
        const float *__restrict__ target_normals,
        const float *__restrict__ axis_normals,
        const float *__restrict__ alpha,
        float min_alpha,
        bool strict,
        float *__restrict__ pixel_error,
        float *__restrict__ dm_dmu1,
        float *__restrict__ dm_dsigma1_sq,
        float *__restrict__ dm_dsigma12,
        bool normalize_target
    )
    {
        auto block = cg::this_thread_block();

        auto globalLinearGroupIndex = block.group_index().x + localToGlobalOffset;
        dim3 globalGroupDim((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, B);
        dim3 globalGroupIndex(
            globalLinearGroupIndex % globalGroupDim.x,
            (globalLinearGroupIndex / globalGroupDim.x) % globalGroupDim.y,
            (globalLinearGroupIndex / (globalGroupDim.x * globalGroupDim.y))
        );

        const int bIdx    = globalGroupIndex.z; // batch index
        const int pix_y   = globalGroupIndex.y * BLOCK_Y + block.thread_index().y;
        const int pix_x   = globalGroupIndex.x * BLOCK_X + block.thread_index().x;
        const int pix_id  = pix_y * W + pix_x;
        const int num_pix = H * W;

        // Shared memory for the tile (img1, img2)
        __shared__ float sTile[SHARED_Y][SHARED_X][2];
        // After horizontal pass, store partial sums here
        // xconv[y][x] -> (sumX, sumX^2, sumY, sumY^2, sumXY)
        __shared__ float xconv[CONV_Y][CONV_X][5];

        const float normalization = 1.0f / (static_cast<int64_t>(B) * CH * num_pix);
        float loss                = 0.0f;

        // Each block owns one spatial tile and loops over its channels:
        for(int c = 0; c < CH; ++c)
        {
            // ------------------------------------------------------------
            // 1) Load (img1, img2) tile + halo into shared memory
            // ------------------------------------------------------------
            {
                const int tileSize = SHARED_Y * SHARED_X;
                const int threads  = BLOCK_X * BLOCK_Y;
                const int steps    = (tileSize + threads - 1) / threads;

                const int tileStartY = globalGroupIndex.y * BLOCK_Y;
                const int tileStartX = globalGroupIndex.x * BLOCK_X;

                for(int s = 0; s < steps; ++s)
                {
                    int tid = s * threads + block.thread_rank();
                    if(tid < tileSize)
                    {
                        int local_y = tid / SHARED_X;
                        int local_x = tid % SHARED_X;
                        int gy      = tileStartY + local_y - HALO;
                        int gx      = tileStartX + local_x - HALO;

                        float X = getPixelValue(img1, bIdx, c, gy, gx, CH, H, W);
                        float Y = getPixelValue(img2, bIdx, c, gy, gx, CH, H, W);
                        if(normalize_target)
                        {
                            Y /= 255.0f;
                        }

                        sTile[local_y][local_x][0] = X;
                        sTile[local_y][local_x][1] = Y;
                    }
                }
            }
            block.sync();

            // Reuse the loaded center pixels for L1. Read them before the horizontal
            // pass's barrier, so the next channel cannot overwrite sTile too early.
            const float l1_value = fabsf(
                sTile[threadIdx.y + HALO][threadIdx.x + HALO][0] - sTile[threadIdx.y + HALO][threadIdx.x + HALO][1]
            );

            // ------------------------------------------------------------
            // 2) Horizontal convolution (11x1) in shared memory
            //    We'll accumulate symmetrical pairs around center.
            // ------------------------------------------------------------
            {
                int ly = threadIdx.y;
                int lx = threadIdx.x + HALO; // skip left halo

                float sumX  = 0.f;
                float sumX2 = 0.f;
                float sumY  = 0.f;
                float sumY2 = 0.f;
                float sumXY = 0.f;

                // #pragma unroll for those 5 pairs
#    pragma unroll
                for(int d = 1; d <= HALO; ++d)
                {
                    float w      = cGauss[HALO - d];
                    float Xleft  = sTile[ly][lx - d][0];
                    float Yleft  = sTile[ly][lx - d][1];
                    float Xright = sTile[ly][lx + d][0];
                    float Yright = sTile[ly][lx + d][1];

                    sumX  += (Xleft + Xright) * w;
                    sumX2 += ((Xleft * Xleft) + (Xright * Xright)) * w;
                    sumY  += (Yleft + Yright) * w;
                    sumY2 += ((Yleft * Yleft) + (Yright * Yright)) * w;
                    sumXY += ((Xleft * Yleft) + (Xright * Yright)) * w;
                }
                // center
                {
                    float centerX  = sTile[ly][lx][0];
                    float centerY  = sTile[ly][lx][1];
                    float wc       = cGauss[HALO];
                    sumX          += centerX * wc;
                    sumX2         += (centerX * centerX) * wc;
                    sumY          += centerY * wc;
                    sumY2         += (centerY * centerY) * wc;
                    sumXY         += (centerX * centerY) * wc;
                }

                // Write out partial sums
                xconv[ly][threadIdx.x][0] = sumX;
                xconv[ly][threadIdx.x][1] = sumX2;
                xconv[ly][threadIdx.x][2] = sumY;
                xconv[ly][threadIdx.x][3] = sumY2;
                xconv[ly][threadIdx.x][4] = sumXY;

                // Possibly handle second row in same warp
                int ly2 = ly + BLOCK_Y;
                if(ly2 < CONV_Y)
                {
                    sumX  = 0.f;
                    sumX2 = 0.f;
                    sumY  = 0.f;
                    sumY2 = 0.f;
                    sumXY = 0.f;

#    pragma unroll
                    for(int d = 1; d <= HALO; ++d)
                    {
                        float w      = cGauss[HALO - d];
                        float Xleft  = sTile[ly2][lx - d][0];
                        float Yleft  = sTile[ly2][lx - d][1];
                        float Xright = sTile[ly2][lx + d][0];
                        float Yright = sTile[ly2][lx + d][1];

                        sumX  += (Xleft + Xright) * w;
                        sumX2 += ((Xleft * Xleft) + (Xright * Xright)) * w;
                        sumY  += (Yleft + Yright) * w;
                        sumY2 += ((Yleft * Yleft) + (Yright * Yright)) * w;
                        sumXY += ((Xleft * Yleft) + (Xright * Yright)) * w;
                    }
                    // center
                    {
                        float cx  = sTile[ly2][lx][0];
                        float cy  = sTile[ly2][lx][1];
                        float wc  = cGauss[HALO];
                        sumX     += cx * wc;
                        sumX2    += (cx * cx) * wc;
                        sumY     += cy * wc;
                        sumY2    += (cy * cy) * wc;
                        sumXY    += (cx * cy) * wc;
                    }
                    xconv[ly2][threadIdx.x][0] = sumX;
                    xconv[ly2][threadIdx.x][1] = sumX2;
                    xconv[ly2][threadIdx.x][2] = sumY;
                    xconv[ly2][threadIdx.x][3] = sumY2;
                    xconv[ly2][threadIdx.x][4] = sumXY;
                }
            }
            block.sync();

            // ------------------------------------------------------------
            // 3) Vertical convolution (1x11) + final SSIM
            // ------------------------------------------------------------
            {
                int ly = threadIdx.y + HALO;
                int lx = threadIdx.x;

                float out0 = 0.f, out1 = 0.f, out2 = 0.f, out3 = 0.f, out4 = 0.f;

#    pragma unroll
                for(int d = 1; d <= HALO; ++d)
                {
                    float w    = cGauss[HALO - d];
                    float *top = xconv[ly - d][lx];
                    float *bot = xconv[ly + d][lx];

                    out0 += (top[0] + bot[0]) * w;
                    out1 += (top[1] + bot[1]) * w;
                    out2 += (top[2] + bot[2]) * w;
                    out3 += (top[3] + bot[3]) * w;
                    out4 += (top[4] + bot[4]) * w;
                }
                // center
                {
                    float wC    = cGauss[HALO];
                    float *ctr  = xconv[ly][lx];
                    out0       += ctr[0] * wC;
                    out1       += ctr[1] * wC;
                    out2       += ctr[2] * wC;
                    out3       += ctr[3] * wC;
                    out4       += ctr[4] * wC;
                }

                if(pix_x < W && pix_y < H)
                {
                    float mu1    = out0;
                    float mu2    = out2;
                    float mu1_sq = mu1 * mu1;
                    float mu2_sq = mu2 * mu2;

                    float sigma1_sq = out1 - mu1_sq;
                    float sigma2_sq = out3 - mu2_sq;
                    float sigma12   = out4 - mu1 * mu2;

                    float A  = mu1_sq + mu2_sq + C1;
                    float B  = sigma1_sq + sigma2_sq + C2;
                    float C_ = 2.f * mu1 * mu2 + C1;
                    float D_ = 2.f * sigma12 + C2;

                    float val = (C_ * D_) / (A * B);

                    loss += (l1_weight * l1_value + ssim_weight * (1.0f - val)) * normalization;

                    int global_idx = bIdx * CH * num_pix + c * num_pix + pix_id;

                    if(dm_dmu1)
                    {
                        // partial derivatives
                        float d_m_dmu1
                            = ((mu2 * 2.f * D_) / (A * B)
                               - (mu2 * 2.f * C_) / (A * B)
                               - (mu1 * 2.f * C_ * D_) / (A * A * B)
                               + (mu1 * 2.f * C_ * D_) / (A * B * B));
                        float d_m_dsigma1_sq = (-C_ * D_) / (A * B * B);
                        float d_m_dsigma12   = (2.f * C_) / (A * B);

                        dm_dmu1[global_idx]       = d_m_dmu1;
                        dm_dsigma1_sq[global_idx] = d_m_dsigma1_sq;
                        dm_dsigma12[global_idx]   = d_m_dsigma12;
                    }
                }
            }
        }

        // Geometry is evaluated once per spatial pixel, not once per RGB channel.
        double stats[kStatisticCount] = {};
        stats[kPhotoSum]              = loss;
        if(pix_x < W && pix_y < H)
        {
            const int p = bIdx * num_pix + pix_id;
            if(alpha[p] >= min_alpha)
            {
                stats[kDistortionSum]   = variance[p];
                stats[kDistortionCount] = 1.0;
            }
            const bool valid = normalValid(alpha, target_normals, bIdx, pix_y, pix_x, H, W, min_alpha, strict);
            float error      = nanf("");
            if(valid)
            {
                const int q    = bIdx * 3 * num_pix + pix_id;
                const float nx = normals[q], ny = normals[q + num_pix], nz = normals[q + 2 * num_pix];
                const float length  = sqrtf(nx * nx + ny * ny + nz * nz);
                const float denom   = length < 1e-8f ? 1e-8f : length;
                error               = 1.0f
                                    - (nx / denom * target_normals[q]
                                       + ny / denom * target_normals[q + num_pix]
                                       + nz / denom * target_normals[q + 2 * num_pix]);
                stats[kNormalSum]   = error;
                stats[kNormalCount] = 1.0;
                if(axis_normals)
                {
                    const float ax = axis_normals[q], ay = axis_normals[q + num_pix],
                                az          = axis_normals[q + 2 * num_pix];
                    const float axis_length = sqrtf(ax * ax + ay * ay + az * az);
                    const float axis_denom  = axis_length < 1e-8f ? 1e-8f : axis_length;
                    stats[kAxisSum]         = 1.0f
                                            - (ax / axis_denom * target_normals[q]
                                               + ay / axis_denom * target_normals[q + num_pix]
                                               + az / axis_denom * target_normals[q + 2 * num_pix]);
                }
            }
            if(pixel_error)
            {
                pixel_error[p] = error;
            }
        }
        using BlockReduce = cub::BlockReduce<double, BLOCK_X, cub::BLOCK_REDUCE_WARP_REDUCTIONS, BLOCK_Y>;
        __shared__ typename BlockReduce::TempStorage reduction_storage;
        for(int statistic = 0; statistic < kStatisticCount; ++statistic)
        {
            const double tile_sum = BlockReduce(reduction_storage).Sum(stats[statistic]);
            if(block.thread_rank() == 0)
            {
                loss_tiles[statistic * static_cast<int64_t>(gridDim.x) + block.group_index().x] = tile_sum;
            }
            block.sync(); // Reuse CUB shared storage only after all threads finish.
        }
    }

    // ------------------------------------------
    // Backward Kernel: Combined Image and Geometry Gradients
    //  - Applies the normalized upstream scalar while loading SSIM derivatives.
    //  - Adds the weighted L1 sign term after the SSIM convolution.
    //  - Computes and writes only requested gradients on owned pixels.
    // ------------------------------------------
    template<typename scalar_t>
    __global__ void fusedWrappingBackwardKernel(
        int localToGlobalOffset,
        int B,
        int H,
        int W,
        int CH,
        float l1_weight,
        float ssim_weight,
        const float *__restrict__ img1,
        const scalar_t *__restrict__ img2,
        const float *__restrict__ grad_loss,
        const double *__restrict__ stats,
        const float *__restrict__ normals,
        const float *__restrict__ target_normals,
        const float *__restrict__ axis_normals,
        const float *__restrict__ alpha,
        float distortion_weight,
        float normal_weight,
        float axis_weight,
        float min_alpha,
        bool strict,
        float *__restrict__ grad_variance,
        float *__restrict__ grad_normal,
        float *__restrict__ grad_target_normal,
        float *__restrict__ grad_axis_normal,
        float *__restrict__ dL_dimg1,
        const float *__restrict__ dm_dmu1,
        const float *__restrict__ dm_dsigma1_sq,
        const float *__restrict__ dm_dsigma12,
        bool normalize_target
    )
    {
        auto block = cg::this_thread_block();

        auto globalLinearGroupIndex = block.group_index().x + localToGlobalOffset;
        dim3 globalGroupDim((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, B);
        dim3 globalGroupIndex(
            globalLinearGroupIndex % globalGroupDim.x,
            (globalLinearGroupIndex / globalGroupDim.x) % globalGroupDim.y,
            (globalLinearGroupIndex / (globalGroupDim.x * globalGroupDim.y))
        );

        const int bIdx    = globalGroupIndex.z; // batch index
        const int pix_y   = globalGroupIndex.y * BLOCK_Y + block.thread_index().y;
        const int pix_x   = globalGroupIndex.x * BLOCK_X + block.thread_index().x;
        const int pix_id  = pix_y * W + pix_x;
        const int num_pix = H * W;

        // The mean supplies one scalar gradient to every valid SSIM-map pixel.
        const float scale = dL_dimg1 ? *grad_loss / static_cast<float>(static_cast<int64_t>(B) * CH * num_pix) : 0.0f;

        // Shared memory for the fused data:
        // [0]: dm_dmu1*dL, [1]: dm_dsigma1_sq*dL, [2]: dm_dsigma12*dL
        __shared__ float sData[3][SHARED_Y][SHARED_X];
        __shared__ float sScratch[CONV_Y][CONV_X][3];

        // The output pointer is uniform across the block, including its barriers.
        for(int c = 0; dL_dimg1 && c < CH; ++c)
        {
            float p1 = 0.f, p2 = 0.f;
            if(pix_x < W && pix_y < H)
            {
                p1 = getPixelValue(img1, bIdx, c, pix_y, pix_x, CH, H, W);
                p2 = getPixelValue(img2, bIdx, c, pix_y, pix_x, CH, H, W);
                if(normalize_target)
                {
                    p2 /= 255.0f;
                }
            }

            // (1) Load + fuse multiplication
            {
                const int start_y = globalGroupIndex.y * BLOCK_Y;
                const int start_x = globalGroupIndex.x * BLOCK_X;

                int tid          = threadIdx.y * blockDim.x + threadIdx.x;
                int warp_id      = tid / 32;
                int lane_id      = tid % 32;
                int totalThreads = BLOCK_X * BLOCK_Y;
                int num_warps    = (totalThreads + 31) / 32;

                for(int row = warp_id; row < SHARED_Y; row += num_warps)
                {
                    int gy = start_y + row - HALO;
                    for(int col = lane_id; col < SHARED_X; col += 32)
                    {
                        int gx = start_x + col - HALO;

                        float chain = (gx >= 0 && gx < W && gy >= 0 && gy < H) ? scale : 0.0f;
                        float vmu   = getPixelValue(dm_dmu1, bIdx, c, gy, gx, CH, H, W);
                        float vs1   = getPixelValue(dm_dsigma1_sq, bIdx, c, gy, gx, CH, H, W);
                        float vs12  = getPixelValue(dm_dsigma12, bIdx, c, gy, gx, CH, H, W);

                        sData[0][row][col] = vmu * chain;
                        sData[1][row][col] = vs1 * chain;
                        sData[2][row][col] = vs12 * chain;
                    }
                }
            }
            block.sync();

            // (2) Horizontal pass
            {
                int ly = threadIdx.y;
                int lx = threadIdx.x + HALO;

                for(int pass = 0; pass < 2; ++pass)
                {
                    int yy = ly + pass * BLOCK_Y;
                    if(yy < CONV_Y)
                    {
                        float accum0 = 0.f, accum1 = 0.f, accum2 = 0.f;

#    pragma unroll
                        for(int d = 1; d <= HALO; ++d)
                        {
                            float w     = cGauss[HALO - d];
                            float left0 = sData[0][yy][lx - d];
                            float left1 = sData[1][yy][lx - d];
                            float left2 = sData[2][yy][lx - d];

                            float right0 = sData[0][yy][lx + d];
                            float right1 = sData[1][yy][lx + d];
                            float right2 = sData[2][yy][lx + d];

                            accum0 += (left0 + right0) * w;
                            accum1 += (left1 + right1) * w;
                            accum2 += (left2 + right2) * w;
                        }
                        // center
                        {
                            float wc  = cGauss[HALO];
                            float c0  = sData[0][yy][lx];
                            float c1  = sData[1][yy][lx];
                            float c2  = sData[2][yy][lx];
                            accum0   += c0 * wc;
                            accum1   += c1 * wc;
                            accum2   += c2 * wc;
                        }

                        sScratch[yy][threadIdx.x][0] = accum0;
                        sScratch[yy][threadIdx.x][1] = accum1;
                        sScratch[yy][threadIdx.x][2] = accum2;
                    }
                }
            }
            block.sync();

            // (3) Vertical pass -> finalize dL/d(img1)
            if(pix_x < W && pix_y < H)
            {
                int ly = threadIdx.y + HALO;
                int lx = threadIdx.x;

                float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f;

#    pragma unroll
                for(int d = 1; d <= HALO; ++d)
                {
                    float w    = cGauss[HALO - d];
                    float *top = sScratch[ly - d][lx];
                    float *bot = sScratch[ly + d][lx];

                    sum0 += (top[0] + bot[0]) * w;
                    sum1 += (top[1] + bot[1]) * w;
                    sum2 += (top[2] + bot[2]) * w;
                }
                // center
                {
                    float wc    = cGauss[HALO];
                    float *ctr  = sScratch[ly][lx];
                    sum0       += ctr[0] * wc;
                    sum1       += ctr[1] * wc;
                    sum2       += ctr[2] * wc;
                }

                // Combine the SSIM derivative with L1 using the same center pixels.
                const float ssim_gradient = sum0 + (2.f * p1) * sum1 + p2 * sum2;
                const float difference    = p1 - p2;
                // Match the existing L1 subgradient for zero and NaN residuals.
                const float sign          = static_cast<float>((0.0f < difference) - (difference < 0.0f));
                const float l1_gradient   = scale * sign;

                int out_idx       = bIdx * CH * num_pix + c * num_pix + pix_id;
                dL_dimg1[out_idx] = l1_weight * l1_gradient - ssim_weight * ssim_gradient;
            }
            block.sync();
        }
        if(pix_x < W && pix_y < H)
        {
            const int p = bIdx * num_pix + pix_id;
            if(grad_variance)
            {
                grad_variance[p] = alpha[p] >= min_alpha && stats[kDistortionCount] > 0.0
                                     ? static_cast<float>(*grad_loss * distortion_weight / stats[kDistortionCount])
                                     : 0.0f;
            }
            if(grad_normal || grad_target_normal || grad_axis_normal)
            {
                const int q = bIdx * 3 * num_pix + pix_id;
                float gn[3] = {}, gt[3] = {}, ga[3] = {};
                if(stats[kNormalCount] > 0.0
                   && normalValid(alpha, target_normals, bIdx, pix_y, pix_x, H, W, min_alpha, strict))
                {
#    pragma unroll
                    for(int term = 0; term < 2; ++term)
                    {
                        const float *source    = term == 0 ? normals : axis_normals;
                        const float weight     = term == 0 ? normal_weight : axis_weight;
                        const bool need_source = term == 0 ? grad_normal != nullptr : grad_axis_normal != nullptr;
                        if(!source || weight == 0.0f || !(need_source || grad_target_normal))
                        {
                            continue;
                        }
                        const float n[3]    = {source[q], source[q + num_pix], source[q + 2 * num_pix]};
                        const float length  = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                        const float denom   = length < 1e-8f ? 1e-8f : length;
                        const float unit[3] = {n[0] / denom, n[1] / denom, n[2] / denom};
                        const float factor  = static_cast<float>(*grad_loss * weight / stats[kNormalCount]);
                        if(need_source)
                        {
                            const float t[3]
                                = {target_normals[q], target_normals[q + num_pix], target_normals[q + 2 * num_pix]};
                            const float dot = unit[0] * t[0] + unit[1] * t[1] + unit[2] * t[2];
                            float *gradient = term == 0 ? gn : ga;
                            for(int c = 0; c < 3; ++c)
                            {
                                gradient[c] = -factor * (t[c] - (length >= 1e-8f ? unit[c] * dot : 0.0f)) / denom;
                            }
                        }
                        if(grad_target_normal)
                        {
                            for(int c = 0; c < 3; ++c)
                            {
                                gt[c] -= factor * unit[c];
                            }
                        }
                    }
                }
                for(int c = 0; c < 3; ++c)
                {
                    if(grad_normal)
                    {
                        grad_normal[q + c * num_pix] = gn[c];
                    }
                    if(grad_target_normal)
                    {
                        grad_target_normal[q + c * num_pix] = gt[c];
                    }
                    if(grad_axis_normal)
                    {
                        grad_axis_normal[q + c * num_pix] = ga[c];
                    }
                }
            }
        }
    }

    void reduceStats(const torch::Tensor &tiles, const torch::Tensor &output, cudaStream_t stream)
    {
        const int count = tiles.size(1);
        if(count == 0)
        {
            C10_CUDA_CHECK(cudaMemsetAsync(output.data_ptr<double>(), 0, kStatisticCount * sizeof(double), stream));
            return;
        }
        for(int statistic = 0; statistic < kStatisticCount; ++statistic)
        {
            CUB_WRAPPER_ASYNC(
                stream,
                cub::DeviceReduce::Sum,
                tiles.const_data_ptr<double>() + statistic * static_cast<int64_t>(count),
                output.data_ptr<double>() + statistic,
                count
            );
        }
    }

    __global__ void finalizeLoss(
        const double *stats, float *loss, float distortion_weight, float normal_weight, float axis_weight
    )
    {
        double result = stats[kPhotoSum];
        if(distortion_weight != 0.0f && stats[kDistortionCount] > 0.0)
        {
            result += distortion_weight * stats[kDistortionSum] / stats[kDistortionCount];
        }
        if(normal_weight != 0.0f && stats[kNormalCount] > 0.0)
        {
            result += normal_weight * stats[kNormalSum] / stats[kNormalCount];
        }
        if(axis_weight != 0.0f && stats[kNormalCount] > 0.0)
        {
            result += axis_weight * stats[kAxisSum] / stats[kNormalCount];
        }
        *loss = static_cast<float>(result);
    }

    void checkInputs(
        const at::Tensor &rgb,
        const at::Tensor &target_rgb,
        const at::Tensor &variance,
        const at::Tensor &normals,
        const at::Tensor &target_normals,
        const at::Tensor &alpha,
        double l1_weight,
        double ssim_weight,
        double distortion_weight,
        double normal_weight,
        double min_alpha,
        const std::optional<at::Tensor> &axis_normals,
        double axis_weight
    )
    {
        TORCH_CHECK(rgb.dim() == 4 && rgb.numel() > 0, "rgb must be nonempty [B,C,H,W]");
        TORCH_CHECK(rgb.scalar_type() == at::kFloat, "rgb must be float32");
        TORCH_CHECK(rgb.numel() <= std::numeric_limits<int>::max() / 3, "fused wrapping loss image batch is too large");
        const auto B = rgb.size(0), H = rgb.size(2), W = rgb.size(3);
        TORCH_CHECK(target_rgb.sizes() == rgb.sizes(), "target_rgb must match rgb shape");
        TORCH_CHECK(
            target_rgb.scalar_type() == at::kFloat || target_rgb.scalar_type() == at::kByte,
            "target_rgb must be float32 or uint8"
        );
        for(const auto &tensor: {rgb, target_rgb, variance, normals, target_normals, alpha})
        {
            TORCH_CHECK(tensor.device() == rgb.device(), "wrapping loss inputs must share a device");
            TORCH_CHECK(
                tensor.layout() == at::kStrided && tensor.is_contiguous(),
                "wrapping loss inputs must be dense and contiguous"
            );
        }
        for(const auto &tensor: {variance, alpha})
        {
            TORCH_CHECK(
                tensor.sizes() == at::IntArrayRef({B, H, W}) && tensor.scalar_type() == at::kFloat,
                "variance and alpha must be float32 [B,H,W]"
            );
        }
        for(const auto &tensor: {normals, target_normals})
        {
            TORCH_CHECK(
                tensor.sizes() == at::IntArrayRef({B, 3, H, W}) && tensor.scalar_type() == at::kFloat,
                "normals and target_normals must be float32 [B,3,H,W]"
            );
        }
        TORCH_CHECK(axis_normals || axis_weight == 0.0, "axis_normals is required when axis_weight is positive");
        if(axis_normals)
        {
            TORCH_CHECK(
                axis_normals->device() == rgb.device()
                    && axis_normals->layout() == at::kStrided
                    && axis_normals->is_contiguous()
                    && axis_normals->scalar_type() == at::kFloat
                    && axis_normals->sizes() == at::IntArrayRef({B, 3, H, W}),
                "axis_normals must be contiguous float32 [B,3,H,W] on the input device"
            );
        }
        for(double weight: {l1_weight, ssim_weight, distortion_weight, normal_weight, axis_weight})
        {
            TORCH_CHECK(
                std::isfinite(weight) && weight >= 0.0 && weight <= std::numeric_limits<float>::max(),
                "wrapping loss weights must be finite, nonnegative float32 values"
            );
        }
        TORCH_CHECK(std::isfinite(min_alpha) && min_alpha >= 0.0 && min_alpha <= 1.0, "min_alpha must be in [0,1]");
    }

    void forwardTiles(
        const at::Tensor &rgb,
        const at::Tensor &target_rgb,
        const at::Tensor &variance,
        const at::Tensor &normals,
        const at::Tensor &target_normals,
        const at::Tensor &alpha,
        const std::optional<at::Tensor> &axis_normals,
        double axis_weight,
        const at::Tensor &pixel_error,
        const at::Tensor &dmu,
        const at::Tensor &dsigma,
        const at::Tensor &dcross,
        float l1_weight,
        float ssim_weight,
        float min_alpha,
        bool strict,
        bool normalize_target,
        ImageBlockChunk tiles,
        const torch::Tensor &tile_stats,
        cudaStream_t stream
    )
    {
        if(!tiles.count)
        {
            return;
        }
        AT_DISPATCH_V2(
            target_rgb.scalar_type(),
            "fusedWrappingKernel",
            AT_WRAP(
                [&]
                {
                    fusedWrappingKernel<<<tiles.count, dim3(BLOCK_X, BLOCK_Y), 0, stream>>>(
                        tiles.offset,
                        rgb.size(0),
                        rgb.size(2),
                        rgb.size(3),
                        rgb.size(1),
                        l1_weight,
                        ssim_weight,
                        0.01f * 0.01f,
                        0.03f * 0.03f,
                        rgb.const_data_ptr<float>(),
                        target_rgb.const_data_ptr<scalar_t>(),
                        tile_stats.data_ptr<double>(),
                        variance.const_data_ptr<float>(),
                        normals.const_data_ptr<float>(),
                        target_normals.const_data_ptr<float>(),
                        axis_normals && axis_weight != 0.0 ? axis_normals->const_data_ptr<float>() : nullptr,
                        alpha.const_data_ptr<float>(),
                        min_alpha,
                        strict,
                        pixel_error.numel() ? pixel_error.data_ptr<float>() : nullptr,
                        dmu.data_ptr<float>(),
                        dsigma.data_ptr<float>(),
                        dcross.data_ptr<float>(),
                        normalize_target
                    );
                }
            ),
            at::kFloat,
            at::kByte
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    void backwardTiles(
        const at::Tensor &rgb,
        const at::Tensor &target_rgb,
        const at::Tensor &normals,
        const at::Tensor &target_normals,
        const at::Tensor &alpha,
        const std::optional<at::Tensor> &axis_normals,
        const at::Tensor &stats,
        const at::Tensor &dmu,
        const at::Tensor &dsigma,
        const at::Tensor &dcross,
        const at::Tensor &grad_loss,
        const std::optional<at::Tensor> &grad_rgb,
        const std::optional<at::Tensor> &grad_variance,
        const std::optional<at::Tensor> &grad_normals,
        const std::optional<at::Tensor> &grad_target_normals,
        const std::optional<at::Tensor> &grad_axis_normals,
        float l1_weight,
        float ssim_weight,
        float distortion_weight,
        float normal_weight,
        float axis_weight,
        float min_alpha,
        bool strict,
        bool normalize_target,
        ImageBlockChunk tiles,
        cudaStream_t stream
    )
    {
        if(!tiles.count)
        {
            return;
        }
        AT_DISPATCH_V2(
            target_rgb.scalar_type(),
            "fusedWrappingBackwardKernel",
            AT_WRAP(
                [&]
                {
                    fusedWrappingBackwardKernel<<<tiles.count, dim3(BLOCK_X, BLOCK_Y), 0, stream>>>(
                        tiles.offset,
                        rgb.size(0),
                        rgb.size(2),
                        rgb.size(3),
                        rgb.size(1),
                        l1_weight,
                        ssim_weight,
                        rgb.const_data_ptr<float>(),
                        target_rgb.const_data_ptr<scalar_t>(),
                        grad_loss.const_data_ptr<float>(),
                        stats.const_data_ptr<double>(),
                        normals.const_data_ptr<float>(),
                        target_normals.const_data_ptr<float>(),
                        axis_normals ? axis_normals->const_data_ptr<float>() : nullptr,
                        alpha.const_data_ptr<float>(),
                        distortion_weight,
                        normal_weight,
                        axis_weight,
                        min_alpha,
                        strict,
                        grad_variance ? grad_variance->data_ptr<float>() : nullptr,
                        grad_normals ? grad_normals->data_ptr<float>() : nullptr,
                        grad_target_normals ? grad_target_normals->data_ptr<float>() : nullptr,
                        grad_axis_normals ? grad_axis_normals->data_ptr<float>() : nullptr,
                        grad_rgb ? grad_rgb->data_ptr<float>() : nullptr,
                        dmu.const_data_ptr<float>(),
                        dsigma.const_data_ptr<float>(),
                        dcross.const_data_ptr<float>(),
                        normalize_target
                    );
                }
            ),
            at::kFloat,
            at::kByte
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
} // namespace

WrappingLossForward fused_wrapping_loss(
    const at::Tensor &rgb,
    const at::Tensor &target_rgb,
    const at::Tensor &variance,
    const at::Tensor &normals,
    const at::Tensor &target_normals,
    const at::Tensor &alpha,
    double l1_weight,
    double ssim_weight,
    double distortion_weight,
    double normal_weight,
    double min_alpha,
    bool strict,
    bool normalize_target,
    bool return_pixel_error,
    const std::optional<at::Tensor> &axis_normals,
    double axis_weight
)
{
    TORCH_CHECK(rgb.is_cuda(), "incorrect wrapping loss backend");
    checkInputs(
        rgb,
        target_rgb,
        variance,
        normals,
        target_normals,
        alpha,
        l1_weight,
        ssim_weight,
        distortion_weight,
        normal_weight,
        min_alpha,
        axis_normals,
        axis_weight
    );
    DEVICE_GUARD(rgb);
    auto loss        = at::empty({}, rgb.options());
    auto pixel_error = return_pixel_error ? at::empty_like(alpha) : at::empty({0}, rgb.options());
    auto dmu = at::empty_like(rgb), dsigma = at::empty_like(rgb), dcross = at::empty_like(rgb);
    torch::Tensor stats = torch::empty({kStatisticCount}, rgb.options().dtype(at::kDouble));
    const int B = rgb.size(0), H = rgb.size(2), W = rgb.size(3);
    auto stream         = c10::cuda::getCurrentCUDAStream();
    const int count     = B * ((H + BLOCK_Y - 1) / BLOCK_Y) * ((W + BLOCK_X - 1) / BLOCK_X);
    torch::Tensor tiles = torch::empty({kStatisticCount, count}, stats.options());
    forwardTiles(
        rgb,
        target_rgb,
        variance,
        normals,
        target_normals,
        alpha,
        axis_normals,
        axis_weight,
        pixel_error,
        dmu,
        dsigma,
        dcross,
        l1_weight,
        ssim_weight,
        min_alpha,
        strict,
        normalize_target,
        {0, count},
        tiles,
        stream
    );
    reduceStats(tiles, stats, stream);
    finalizeLoss<<<1, 1, 0, stream>>>(
        stats.const_data_ptr<double>(), loss.data_ptr<float>(), distortion_weight, normal_weight, axis_weight
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {loss, pixel_error, dmu, dsigma, dcross, stats};
}

WrappingLossForward fused_wrapping_loss_privateuseone(
    const at::Tensor &rgb,
    const at::Tensor &target_rgb,
    const at::Tensor &variance,
    const at::Tensor &normals,
    const at::Tensor &target_normals,
    const at::Tensor &alpha,
    double l1_weight,
    double ssim_weight,
    double distortion_weight,
    double normal_weight,
    double min_alpha,
    bool strict,
    bool normalize_target,
    bool return_pixel_error,
    const std::optional<at::Tensor> &axis_normals,
    double axis_weight
)
{
    TORCH_CHECK(rgb.is_privateuseone(), "incorrect wrapping loss backend");
    checkInputs(
        rgb,
        target_rgb,
        variance,
        normals,
        target_normals,
        alpha,
        l1_weight,
        ssim_weight,
        distortion_weight,
        normal_weight,
        min_alpha,
        axis_normals,
        axis_weight
    );
    DEVICE_GUARD(rgb);
    auto loss        = at::empty({}, rgb.options());
    auto pixel_error = return_pixel_error ? at::empty_like(alpha) : at::empty({0}, rgb.options());
    auto dmu = at::empty_like(rgb), dsigma = at::empty_like(rgb), dcross = at::empty_like(rgb);
    torch::Tensor stats = torch::empty({kStatisticCount}, rgb.options().dtype(at::kDouble));
    const int B = rgb.size(0), H = rgb.size(2), W = rgb.size(3);
    std::vector<double *> tiles(c10::cuda::device_count(), nullptr);
    std::vector<double *> partial(c10::cuda::device_count(), nullptr);
    for(const auto device_id: c10::irange(c10::cuda::device_count()))
    {
        C10_CUDA_CHECK(cudaSetDevice(device_id));
        auto stream           = c10::cuda::getCurrentCUDAStream(device_id);
        const auto tile_range = imageBlockChunk(B, H, W, device_id);
        const auto options    = stats.options().device(at::kCUDA, device_id);
        if(tile_range.count > 0)
        {
            C10_CUDA_CHECK(cudaMallocAsync(
                &tiles[device_id], kStatisticCount * static_cast<size_t>(tile_range.count) * sizeof(double), stream
            ));
            forwardTiles(
                rgb,
                target_rgb,
                variance,
                normals,
                target_normals,
                alpha,
                axis_normals,
                axis_weight,
                pixel_error,
                dmu,
                dsigma,
                dcross,
                l1_weight,
                ssim_weight,
                min_alpha,
                strict,
                normalize_target,
                tile_range,
                at::for_blob(tiles[device_id], {kStatisticCount, tile_range.count}).options(options).make_tensor(),
                stream
            );
        }
    }
    // Launch every image shard before reduction setup can delay the peer kernels.
    std::vector<torch::Tensor> partial_views;
    partial_views.reserve(partial.size());
    for(const auto device_id: c10::irange(c10::cuda::device_count()))
    {
        C10_CUDA_CHECK(cudaSetDevice(device_id));
        auto stream           = c10::cuda::getCurrentCUDAStream(device_id);
        const auto tile_range = imageBlockChunk(B, H, W, device_id);
        const auto options    = stats.options().device(at::kCUDA, device_id);
        C10_CUDA_CHECK(cudaMallocAsync(&partial[device_id], kStatisticCount * sizeof(double), stream));
        partial_views.push_back(at::for_blob(partial[device_id], {kStatisticCount}).options(options).make_tensor());
        if(tile_range.count > 0)
        {
            reduceStats(
                at::for_blob(tiles[device_id], {kStatisticCount, tile_range.count}).options(options).make_tensor(),
                partial_views.back(),
                stream
            );
            C10_CUDA_CHECK(cudaFreeAsync(tiles[device_id], stream));
        }
        else
        {
            // Idle GPUs still participate in NCCL with zero statistics.
            C10_CUDA_CHECK(cudaMemsetAsync(partial[device_id], 0, kStatisticCount * sizeof(double), stream));
        }
    }
    // CUDA metadata only: NCCL writes directly into the shared PrivateUse1 result.
    auto destination = torch::from_blob(stats.data_ptr<double>(), {kStatisticCount}, partial_views.front().options());
    torch::cuda::nccl::reduce(partial_views, destination);
    for(const auto device_id: c10::irange(c10::cuda::device_count()))
    {
        C10_CUDA_CHECK(cudaSetDevice(device_id));
        auto stream = c10::cuda::getCurrentCUDAStream(device_id);
        C10_CUDA_CHECK(cudaFreeAsync(partial[device_id], stream));
    }
    C10_CUDA_CHECK(cudaSetDevice(0));
    auto stream = c10::cuda::getCurrentCUDAStream(0);
    finalizeLoss<<<1, 1, 0, stream>>>(
        stats.const_data_ptr<double>(), loss.data_ptr<float>(), distortion_weight, normal_weight, axis_weight
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    merge_streams();
    return {loss, pixel_error, dmu, dsigma, dcross, stats};
}

WrappingLossBackward fused_wrapping_loss_bwd(
    const at::Tensor &rgb,
    const at::Tensor &target_rgb,
    const at::Tensor &variance,
    const at::Tensor &normals,
    const at::Tensor &target_normals,
    const at::Tensor &alpha,
    const at::Tensor &stats,
    const at::Tensor &dmu,
    const at::Tensor &dsigma,
    const at::Tensor &dcross,
    const at::Tensor &grad_loss,
    double l1_weight,
    double ssim_weight,
    double distortion_weight,
    double normal_weight,
    double min_alpha,
    bool strict,
    bool normalize_target,
    bool compute_grad_rgb,
    bool compute_grad_variance,
    bool compute_grad_normals,
    bool compute_grad_target_normals,
    const std::optional<at::Tensor> &axis_normals,
    double axis_weight,
    bool compute_grad_axis_normals
)
{
    TORCH_CHECK(rgb.is_cuda(), "incorrect wrapping loss backend");
    checkInputs(
        rgb,
        target_rgb,
        variance,
        normals,
        target_normals,
        alpha,
        l1_weight,
        ssim_weight,
        distortion_weight,
        normal_weight,
        min_alpha,
        axis_normals,
        axis_weight
    );
    for(const auto &tensor: {dmu, dsigma, dcross})
    {
        TORCH_CHECK(
            tensor.device() == rgb.device()
                && tensor.scalar_type() == at::kFloat
                && tensor.sizes() == rgb.sizes()
                && tensor.is_contiguous(),
            "invalid SSIM saved derivatives"
        );
    }
    TORCH_CHECK(
        stats.device() == rgb.device()
            && stats.scalar_type() == at::kDouble
            && stats.sizes() == at::IntArrayRef({kStatisticCount})
            && stats.is_contiguous(),
        "invalid saved loss statistics"
    );
    TORCH_CHECK(
        grad_loss.device() == rgb.device() && grad_loss.scalar_type() == at::kFloat && grad_loss.dim() == 0,
        "grad_loss must be a float32 scalar on the input device"
    );
    DEVICE_GUARD(rgb);
    compute_grad_axis_normals = compute_grad_axis_normals && axis_normals.has_value();
    if(!(compute_grad_rgb
         || compute_grad_variance
         || compute_grad_normals
         || compute_grad_target_normals
         || compute_grad_axis_normals))
    {
        return {std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt};
    }
    auto grad_rgb      = compute_grad_rgb ? std::make_optional(at::empty_like(rgb)) : std::nullopt;
    auto grad_variance = compute_grad_variance ? std::make_optional(at::empty_like(variance)) : std::nullopt;
    auto grad_normals  = compute_grad_normals ? std::make_optional(at::empty_like(normals)) : std::nullopt;
    auto grad_target_normals
        = compute_grad_target_normals ? std::make_optional(at::empty_like(target_normals)) : std::nullopt;
    auto grad_axis_normals
        = compute_grad_axis_normals ? std::make_optional(at::empty_like(*axis_normals)) : std::nullopt;
    const int B = rgb.size(0), H = rgb.size(2), W = rgb.size(3);
    auto launch = [&](ImageBlockChunk tile_range, cudaStream_t stream)
    {
        backwardTiles(
            rgb,
            target_rgb,
            normals,
            target_normals,
            alpha,
            axis_normals,
            stats,
            dmu,
            dsigma,
            dcross,
            grad_loss,
            grad_rgb,
            grad_variance,
            grad_normals,
            grad_target_normals,
            grad_axis_normals,
            l1_weight,
            ssim_weight,
            distortion_weight,
            normal_weight,
            axis_weight,
            min_alpha,
            strict,
            normalize_target,
            tile_range,
            stream
        );
    };
    launch({0, B * ((H + BLOCK_Y - 1) / BLOCK_Y) * ((W + BLOCK_X - 1) / BLOCK_X)}, c10::cuda::getCurrentCUDAStream());
    return {grad_rgb, grad_variance, grad_normals, grad_target_normals, grad_axis_normals};
}

WrappingLossBackward fused_wrapping_loss_bwd_privateuseone(
    const at::Tensor &rgb,
    const at::Tensor &target_rgb,
    const at::Tensor &variance,
    const at::Tensor &normals,
    const at::Tensor &target_normals,
    const at::Tensor &alpha,
    const at::Tensor &stats,
    const at::Tensor &dmu,
    const at::Tensor &dsigma,
    const at::Tensor &dcross,
    const at::Tensor &grad_loss,
    double l1_weight,
    double ssim_weight,
    double distortion_weight,
    double normal_weight,
    double min_alpha,
    bool strict,
    bool normalize_target,
    bool compute_grad_rgb,
    bool compute_grad_variance,
    bool compute_grad_normals,
    bool compute_grad_target_normals,
    const std::optional<at::Tensor> &axis_normals,
    double axis_weight,
    bool compute_grad_axis_normals
)
{
    TORCH_CHECK(rgb.is_privateuseone(), "incorrect wrapping loss backend");
    checkInputs(
        rgb,
        target_rgb,
        variance,
        normals,
        target_normals,
        alpha,
        l1_weight,
        ssim_weight,
        distortion_weight,
        normal_weight,
        min_alpha,
        axis_normals,
        axis_weight
    );
    for(const auto &tensor: {dmu, dsigma, dcross})
    {
        TORCH_CHECK(
            tensor.device() == rgb.device()
                && tensor.scalar_type() == at::kFloat
                && tensor.sizes() == rgb.sizes()
                && tensor.is_contiguous(),
            "invalid SSIM saved derivatives"
        );
    }
    TORCH_CHECK(
        stats.device() == rgb.device()
            && stats.scalar_type() == at::kDouble
            && stats.sizes() == at::IntArrayRef({kStatisticCount})
            && stats.is_contiguous(),
        "invalid saved loss statistics"
    );
    TORCH_CHECK(
        grad_loss.device() == rgb.device() && grad_loss.scalar_type() == at::kFloat && grad_loss.dim() == 0,
        "grad_loss must be a float32 scalar on the input device"
    );
    DEVICE_GUARD(rgb);
    compute_grad_axis_normals = compute_grad_axis_normals && axis_normals.has_value();
    if(!(compute_grad_rgb
         || compute_grad_variance
         || compute_grad_normals
         || compute_grad_target_normals
         || compute_grad_axis_normals))
    {
        return {std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt};
    }
    auto grad_rgb      = compute_grad_rgb ? std::make_optional(at::empty_like(rgb)) : std::nullopt;
    auto grad_variance = compute_grad_variance ? std::make_optional(at::empty_like(variance)) : std::nullopt;
    auto grad_normals  = compute_grad_normals ? std::make_optional(at::empty_like(normals)) : std::nullopt;
    auto grad_target_normals
        = compute_grad_target_normals ? std::make_optional(at::empty_like(target_normals)) : std::nullopt;
    auto grad_axis_normals
        = compute_grad_axis_normals ? std::make_optional(at::empty_like(*axis_normals)) : std::nullopt;
    const int B = rgb.size(0), H = rgb.size(2), W = rgb.size(3);
    auto launch = [&](ImageBlockChunk tile_range, cudaStream_t stream)
    {
        backwardTiles(
            rgb,
            target_rgb,
            normals,
            target_normals,
            alpha,
            axis_normals,
            stats,
            dmu,
            dsigma,
            dcross,
            grad_loss,
            grad_rgb,
            grad_variance,
            grad_normals,
            grad_target_normals,
            grad_axis_normals,
            l1_weight,
            ssim_weight,
            distortion_weight,
            normal_weight,
            axis_weight,
            min_alpha,
            strict,
            normalize_target,
            tile_range,
            stream
        );
    };
    for(const auto device_id: c10::irange(c10::cuda::device_count()))
    {
        C10_CUDA_CHECK(cudaSetDevice(device_id));
        auto stream = c10::cuda::getCurrentCUDAStream(device_id);
        launch(imageBlockChunk(B, H, W, device_id), stream);
    }
    merge_streams();
    return {grad_rgb, grad_variance, grad_normals, grad_target_normals, grad_axis_normals};
}
} // namespace gsplat
#endif // GSPLAT_BUILD_LOSSES
