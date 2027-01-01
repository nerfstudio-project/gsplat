/*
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

#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>

// for CUB_WRAPPER
#include <c10/cuda/CUDACachingAllocator.h>
#include <cub/cub.cuh>

#include "Common.h"
#include "Intersect.h"
#include "Utils.cuh"
#include "Cameras.cuh"
#include "Lidars.cuh"
#include "MathUtils.h"

namespace gsplat
{
namespace cg = cooperative_groups;

__device__ int cdf_region_sum(
    const int32_t *raycdf, int raycdf_stride, int range_min_el, int range_max_el, int range_min_az, int range_max_az
)
{
    // cdf_dense_ray_mask layout: (elevation, azimuth), row-major: flat_idx = el * stride + az
    return raycdf[range_max_el * raycdf_stride + range_max_az]
         - raycdf[range_min_el * raycdf_stride + range_max_az]
         - raycdf[range_max_el * raycdf_stride + range_min_az]
         + raycdf[range_min_el * raycdf_stride + range_min_az];
}

__device__ bool has_any_rays_in_tile(
    const RowOffsetStructuredSpinningLidarModelParametersExtDevice &lidar,
    int raycdf_size_el,
    int raycdf_size_az,
    int range_min_el,
    int range_max_el,
    int range_min_az,
    int range_max_az
)
{
    if(range_min_az >= range_max_az)
    {
        return false;
    }

    assert(0 <= range_min_az && range_min_az <= raycdf_size_az);
    assert(0 <= range_max_az && range_max_az <= raycdf_size_az);

    // Optimization in case of full cover, assumes there are always rays.
    if(range_min_az <= 0 && range_max_az >= raycdf_size_az)
    {
        return true;
    }

    const int raycdf_stride = raycdf_size_az + 1;
    const int *raycdf       = lidar.cdf_dense_ray_mask;
    const int num_rays = cdf_region_sum(raycdf, raycdf_stride, range_min_el, range_max_el, range_min_az, range_max_az);
    return num_rays > 0;
}

constexpr struct
{
    __device__ float operator()(float x) const
    {
        return floorf(x);
    }
} RoundFloor;

constexpr struct
{
    __device__ float operator()(float x) const
    {
        return ceilf(x);
    }
} RoundCeil;

namespace
{
    template<auto RoundFn>
    __device__ int sample_dense_az(float pix_az, float fov_span_pix_az, int cdf_resolution)
    {
        // NOTE: need to use proper fdiv instead of the approximation enabled with -use_fast_math
        // So that if pix_az == fov_span_pix_az, the index is exactly cdf_resolution.
        // It also makes the results match the reference implementation.
        int idx = static_cast<int>(RoundFn(__fdiv_rn(pix_az, fov_span_pix_az) * cdf_resolution));
        assert(0 <= idx);
        assert(idx <= cdf_resolution);
        return idx;
    }

    template<auto RoundFn>
    __device__ int sample_dense_el(float pix_el, float fov_span_pix_el, int cdf_resolution)
    {
        int idx = static_cast<int>(RoundFn(__fdiv_rn(pix_el, fov_span_pix_el) * cdf_resolution));
        assert(0 <= idx);
        assert(idx <= cdf_resolution);
        return idx;
    }

    template<auto RoundFn>
    __device__ int sample_tile_az(float pix_az, float fov_span_pix_az, int n_bins)
    {
        int idx = static_cast<int>(RoundFn(__fdiv_rn(pix_az, fov_span_pix_az) * n_bins));
        assert(0 <= idx);
        assert(idx <= n_bins);
        return idx;
    }

    inline __device__ int sample_tile_el(int dense_el, const int *cdf_elevation, int elevation_cdf_resolution)
    {
        assert(0 <= dense_el);
        assert(dense_el <= elevation_cdf_resolution);
        return cdf_elevation[dense_el];
    }
} // namespace

struct LidarTileRanges
{
    int tile_min_el     = 0;
    int tile_max_el     = 0;
    int az_ranges[2][2] = {
        {0, 0},
        {0, 0}
    };
    bool periodic_az = false;
};

template<typename scalar_t>
__device__ int64_t count_lidar_tiles_for_gaussian(
    const uint32_t idxgauss,
    const RowOffsetStructuredSpinningLidarModel &sensor,
    const scalar_t *__restrict__ means2d,
    const int32_t *__restrict__ radii,
    LidarTileRanges &ranges
)
{
    const float radius_x = radii[idxgauss * 2];
    const float radius_y = radii[idxgauss * 2 + 1];
    if(radius_x <= 0 || radius_y <= 0)
    {
        return 0;
    }

    const RowOffsetStructuredSpinningLidarModelParametersExtDevice &lidar = sensor.parameters.lidar;

    const int raycdf_size_az = lidar.cdf_resolution_azimuth;
    const int raycdf_size_el = lidar.cdf_resolution_elevation;

    vec2 mean2d               = glm::make_vec2(means2d + 2 * idxgauss);
    const float azimuth_pix   = mean2d.x;
    const float elevation_pix = mean2d.y;

    const float fov_span_pix_el = lidar.fov_vert_rad.span * lidar.ANGLE_TO_PIXEL_SCALING_FACTOR;
    const float fov_span_pix_az = lidar.fov_horiz_rad.span * lidar.ANGLE_TO_PIXEL_SCALING_FACTOR;
    const float full_circle_pix = 2 * PI * lidar.ANGLE_TO_PIXEL_SCALING_FACTOR;

    // Compute relative angles once on the mean.
    const auto [mean_rel_el, mean_rel_az]
        = sensor.relative_sensor_angles(elevation_pix, azimuth_pix, lidar.ANGLE_TO_PIXEL_SCALING_FACTOR);

    // Now calculate the gaussian range
    const float beg_az     = mean_rel_az - radius_x;
    const float end_az_raw = mean_rel_az + radius_x;
    const float beg_el     = min(max(mean_rel_el - radius_y, 0.f), fov_span_pix_el);
    const float end_el     = min(max(mean_rel_el + radius_y, 0.f), fov_span_pix_el);

    // Check full_cover before capping to 2*pi, since the cap can push end
    // below fov_span for wide FOVs even though the gaussian covers the full FOV.
    const bool full_cover = (beg_az <= 0.f) && (end_az_raw >= fov_span_pix_az);

    // Don't let gaussian size to be more than 2*pi
    const float end_az = min(end_az_raw, beg_az + full_circle_pix);

    const bool underflows = (beg_az < 0.f) && !full_cover;
    const bool overflows  = (end_az > full_circle_pix) && !full_cover;

    // Compute region A's pixel range.
    // full_cover:  A = [0, fov_span)
    // underflows:  A = [0, end)
    // overflows:   A = [beg, fc)
    // inside:      A = [beg, end)
    float begA_pix_az, endA_pix_az;
    if(full_cover)
    {
        begA_pix_az = 0.f;
        endA_pix_az = fov_span_pix_az;
    }
    else if(underflows)
    {
        begA_pix_az = 0.f;
        endA_pix_az = end_az;
    }
    else if(overflows)
    {
        begA_pix_az = beg_az;
        endA_pix_az = full_circle_pix;
    }
    else
    {
        begA_pix_az = beg_az;
        endA_pix_az = end_az;
    }

    // Clamp pixel regions to [0, fov_span] so that the sampling functions
    // normalize to [0, 1] and produce in-range indices.
    begA_pix_az = min(max(begA_pix_az, 0.f), fov_span_pix_az);
    endA_pix_az = min(max(endA_pix_az, 0.f), fov_span_pix_az);

    const int n_bins_az = (int)lidar.n_bins_azimuth;

    // Sample elevation (shared by A and B).
    const int min_dense_el = sample_dense_el<RoundFloor>(beg_el, fov_span_pix_el, raycdf_size_el);
    const int max_dense_el = sample_dense_el<RoundCeil>(end_el, fov_span_pix_el, raycdf_size_el);
    if(min_dense_el >= max_dense_el)
    {
        return 0;
    }
    // [min_dense_el,max_dense_el) is a half-open range.
    // Make sure that [tile_min_el,tile_max_el) also is.
    // - If min_dense_el==max_dense_el -> tile_min_el==tile_max_el (no tiles)
    // - If min_dense_el<max_dense_el -> tile_min_el<tile_max_el. (at least one tile)
    const int tile_min_el = sample_tile_el(min_dense_el, lidar.cdf_elevation, raycdf_size_el);
    assert(max_dense_el >= 1);
    const int tile_max_el
        = min(sample_tile_el(max_dense_el - 1, lidar.cdf_elevation, raycdf_size_el) + 1, (int)lidar.n_bins_elevation);

    // Sample A azimuth.
    const int begA_dense = sample_dense_az<RoundFloor>(begA_pix_az, fov_span_pix_az, raycdf_size_az);
    const int endA_dense = sample_dense_az<RoundCeil>(endA_pix_az, fov_span_pix_az, raycdf_size_az);
    const bool has_raysA = has_any_rays_in_tile(
        lidar, raycdf_size_el, raycdf_size_az, min_dense_el, max_dense_el, begA_dense, endA_dense
    );

    int begA_tile = 0, endA_tile = 0;
    if(has_raysA)
    {
        begA_tile = sample_tile_az<RoundFloor>(begA_pix_az, fov_span_pix_az, n_bins_az);
        endA_tile = sample_tile_az<RoundCeil>(endA_pix_az, fov_span_pix_az, n_bins_az);
    }

    // Sample B azimuth -- only exists for underflows or overflows.
    // underflows: B = [beg+fc, fc),  overflows: B = [0, end-fc)
    bool has_raysB = false;
    int begB_tile = 0, endB_tile = 0;
    if(underflows || overflows)
    {
        const float begB_pix_az = min(max(underflows ? (beg_az + full_circle_pix) : 0.f, 0.f), fov_span_pix_az);
        const float endB_pix_az
            = min(max(underflows ? full_circle_pix : (end_az - full_circle_pix), 0.f), fov_span_pix_az);

        const int begB_dense = sample_dense_az<RoundFloor>(begB_pix_az, fov_span_pix_az, raycdf_size_az);
        const int endB_dense = sample_dense_az<RoundCeil>(endB_pix_az, fov_span_pix_az, raycdf_size_az);
        has_raysB            = has_any_rays_in_tile(
            lidar, raycdf_size_el, raycdf_size_az, min_dense_el, max_dense_el, begB_dense, endB_dense
        );
        if(has_raysB)
        {
            begB_tile = sample_tile_az<RoundFloor>(begB_pix_az, fov_span_pix_az, n_bins_az);
            endB_tile = sample_tile_az<RoundCeil>(endB_pix_az, fov_span_pix_az, n_bins_az);
        }
    }

    if(!has_raysA && !has_raysB)
    {
        return 0;
    }

    const bool periodic_az = fov_span_pix_az >= full_circle_pix;

    auto &az_ranges = ranges.az_ranges;
    if(has_raysA)
    {
        az_ranges[0][0] = begA_tile;
        az_ranges[0][1] = endA_tile;
    }
    if(has_raysB)
    {
        az_ranges[1][0] = begB_tile;
        az_ranges[1][1] = endB_tile;
    }

    if(periodic_az)
    {
        // For periodic azimuth, tiles wrap around (tile n_bins-1 is adjacent
        // to tile 0). Merge B into A by extending A across the 0/n_bins seam:
        //   underflows: A=[0, endA), B=[begB, n_bins) -> merged=[begB-n_bins, endA)
        //   overflows:  A=[begA, n_bins), B=[0, endB) -> merged=[begA, endB+n_bins)
        // The kernel then uses az % n_bins to map back to valid tile indices.
        if(has_raysB && underflows)
        {
            az_ranges[0][0] = az_ranges[1][0] - n_bins_az;
        }
        if(has_raysB && overflows)
        {
            az_ranges[0][1] = az_ranges[1][1] + n_bins_az;
        }
        // Cap to at most n_bins wide to prevent double-counting tiles at the
        // seam when ceil(endA) and floor(begB) produce overlapping tile indices.
        az_ranges[0][0] = max(az_ranges[0][0], az_ranges[0][1] - n_bins_az);
        az_ranges[0][1] = min(az_ranges[0][1], az_ranges[0][0] + n_bins_az);
        az_ranges[1][0] = 0;
        az_ranges[1][1] = 0;
    }
    else
    {
        // For non-periodic azimuth, A and B are generally disjoint (e.g.,
        // behind-sensor gaussians with tips at both edges of the FOV).
        // However, when extent is very close to pi, ceil(endA) and floor(begB)
        // can produce overlapping tile indices. Since one range always anchors
        // at 0 and the other at n_bins, any overlap means the gaussian covers
        // the entire FOV. Merge into [0, n_bins) in that case.
        if(has_raysA && has_raysB && az_ranges[1][0] < az_ranges[0][1] && az_ranges[0][0] < az_ranges[1][1])
        {
            az_ranges[0][0] = 0;
            az_ranges[0][1] = n_bins_az;
            az_ranges[1][0] = 0;
            az_ranges[1][1] = 0;
        }
    }

    assert(tile_min_el <= tile_max_el);

    ranges.tile_min_el = tile_min_el;
    ranges.tile_max_el = tile_max_el;
    ranges.periodic_az = periodic_az;

    const int az_span = max(az_ranges[0][1] - az_ranges[0][0], 0) + max(az_ranges[1][1] - az_ranges[1][0], 0);
    return static_cast<int64_t>(tile_max_el - tile_min_el) * az_span;
}

template<typename scalar_t>
__global__ void intersect_tile_lidar_kernel(
    // if the data is [...,  N, ...] or [nnz, ...] (packed)
    const bool packed,
    // parallelize over I * N, only used if packed is False
    const uint32_t I,
    const uint32_t N,
    // parallelize over nnz, only used if packed is True
    const uint32_t nnz,
    RowOffsetStructuredSpinningLidarModel::KernelParameters sensor_params,
    const int64_t *__restrict__ image_ids,    // [nnz] optional
    const int64_t *__restrict__ gaussian_ids, // [nnz] optional
    // data
    const scalar_t *__restrict__ means2d,            // [..., N, 2] or [nnz, 2]
    const int32_t *__restrict__ radii,               // [..., N, 2] or [nnz, 2]
    const scalar_t *__restrict__ depths,             // [..., N] or [nnz]
    const int64_t *__restrict__ cum_tiles_per_block, // [ceil(n_elements / INTERSECT_TILE_BLOCK_SIZE)]
    const uint32_t tile_n_bits,
    const uint32_t image_n_bits,
    int64_t *__restrict__ tiles_per_block, // [ceil(n_elements / INTERSECT_TILE_BLOCK_SIZE)]
    int64_t *__restrict__ isect_ids,       // [n_isects]
    int32_t *__restrict__ flatten_ids,     // [n_isects]
    int64_t *__restrict__ image_offsets    // [I + 1], dense segmented sort only
)
{
    const uint32_t idxgauss = cg::this_grid().thread_rank();
    const bool first_pass   = cum_tiles_per_block == nullptr;
    int64_t block_start     = 0;
    if(!first_pass)
    {
        block_start = blockIdx.x == 0 ? 0 : cum_tiles_per_block[blockIdx.x - 1];
        if(image_offsets == nullptr && block_start == cum_tiles_per_block[blockIdx.x])
        {
            return; // Uniform across the block: nothing to emit.
        }
    }

    const bool active = idxgauss < (packed ? nnz : static_cast<int64_t>(I) * N);
    const RowOffsetStructuredSpinningLidarModel sensor(sensor_params, 0);
    const RowOffsetStructuredSpinningLidarModelParametersExtDevice &lidar = sensor.parameters.lidar;
    const int64_t image_id = active ? (packed ? image_ids[idxgauss] : idxgauss / N) : 0;

    // Keep the ranges in registers for emission after reconstructing offsets.
    LidarTileRanges ranges;
    const int64_t tile_count = active ? count_lidar_tiles_for_gaussian(idxgauss, sensor, means2d, radii, ranges) : 0;
    // All lanes participate in the collectives, including inactive and culled Gaussians.
    if(first_pass)
    {
        using BlockReduce = cub::BlockReduce<int64_t, INTERSECT_TILE_BLOCK_SIZE>;
        __shared__ typename BlockReduce::TempStorage reduce_storage;
        const int64_t block_count = BlockReduce(reduce_storage).Sum(tile_count);
        if(threadIdx.x == 0)
        {
            tiles_per_block[blockIdx.x] = block_count;
        }
        return;
    }

    using BlockScan = cub::BlockScan<int64_t, INTERSECT_TILE_BLOCK_SIZE>;
    __shared__ typename BlockScan::TempStorage scan_storage;
    int64_t local_offset;
    BlockScan(scan_storage).ExclusiveSum(tile_count, local_offset);
    const int64_t gaussian_offset = block_start + local_offset;
    // Image boundaries can fall inside a block, including an empty one.
    if(image_offsets != nullptr && active && idxgauss % N == 0)
    {
        image_offsets[idxgauss / N] = gaussian_offset;
    }
    if(image_offsets != nullptr && idxgauss == static_cast<int64_t>(I) * N - 1)
    {
        image_offsets[I] = gaussian_offset + tile_count;
    }
    if(tile_count == 0)
    {
        return;
    }

    const int tile_min_el  = ranges.tile_min_el;
    const int tile_max_el  = ranges.tile_max_el;
    const auto &az_ranges  = ranges.az_ranges;
    const bool periodic_az = ranges.periodic_az;
    const int n_bins_az    = static_cast<int>(lidar.n_bins_azimuth);

    const int64_t image_id_enc = image_id << (32 + tile_n_bits);

    // Narrow to float so the 32-bit depth field is a monotonic ordering for
    // any scalar_t; a 32-bit slice of a double would be its low mantissa bits
    // (non-monotonic). The float-bit key is monotonic only for non-negative
    // values, which holds here because lidar range is >= 0. Matches the
    // __float_as_uint reinterpret in intersect_tile_kernel.
    const float depth_f = static_cast<float>(depths[idxgauss]);
    // Pin the non-negativity the float-bit key relies on (a set sign bit would
    // invert the unsigned ordering).
    assert(depth_f >= 0.f);
    const int64_t depth_id_enc = static_cast<int64_t>(__float_as_uint(depth_f));

    int64_t idxflatten = gaussian_offset;
#pragma unroll
    for(int r = 0; r < 2; ++r)
    {
        for(int32_t az = az_ranges[r][0]; az < az_ranges[r][1]; ++az)
        {
            const int32_t actual_az = periodic_az ? ((az + n_bins_az) % n_bins_az) : az;
            for(int32_t el = tile_min_el; el < tile_max_el; ++el)
            {
                const int64_t tile_id_enc  = el * lidar.n_bins_azimuth + actual_az;
                isect_ids[idxflatten]      = image_id_enc | (tile_id_enc << 32) | depth_id_enc;
                flatten_ids[idxflatten]    = idxgauss;
                idxflatten                += 1;
            }
        }
    }
    assert(idxflatten == gaussian_offset + tile_count);
}

void launch_intersect_tile_lidar_kernel(
    // inputs
    const c10::intrusive_ptr<gsplat::RowOffsetStructuredSpinningLidarModelParametersExt> &lidar,
    const at::Tensor means2d,                    // [..., N, 2] or [nnz, 2]
    const at::Tensor radii,                      // [..., N, 2] or [nnz, 2]
    const at::Tensor depths,                     // [..., N] or [nnz]
    const at::optional<at::Tensor> image_ids,    // [nnz]
    const at::optional<at::Tensor> gaussian_ids, // [nnz]
    const uint32_t I,
    const at::optional<at::Tensor> cum_tiles_per_block, // [ceil(n_elements / INTERSECT_TILE_BLOCK_SIZE)]
    // outputs
    at::optional<at::Tensor> tiles_per_block, // [ceil(n_elements / INTERSECT_TILE_BLOCK_SIZE)]
    at::optional<at::Tensor> isect_ids,       // [n_isects]
    at::optional<at::Tensor> flatten_ids,     // [n_isects]
    at::optional<at::Tensor> image_offsets    // [I + 1], segmented-sort boundaries written during emit
)
{
    bool packed = means2d.dim() == 2;

    uint32_t N = 0, nnz = 0;
    int64_t n_elements;
    if(packed)
    {
        nnz        = means2d.size(0); // total number of gaussians
        n_elements = nnz;
    }
    else
    {
        nnz        = 0;                // Won't be used, but at least initialize it.
        N          = means2d.size(-2); // number of gaussians per image
        n_elements = I * N;
    }

    uint32_t n_tiles            = lidar->n_bins_azimuth * lidar->n_bins_elevation;
    // Number of bits to encode the image id and tile id; must match the sort
    // side (intersect_tile_lidar in Intersect.cpp) so the (image, tile) id
    // round-trips through the radix sort with the same field widths.
    const uint32_t image_n_bits = bits_for_count(I);
    const uint32_t tile_n_bits  = bits_for_count(n_tiles);
    // the first 32 bits are used for the image id and tile id altogether, so
    // check if we have enough bits for them.
    TORCH_CHECK(
        image_n_bits + tile_n_bits <= 32,
        "intersect_tile_lidar: (image, tile) id packing needs ",
        image_n_bits + tile_n_bits,
        " bits but only 32 are available (I=",
        I,
        ", n_tiles=",
        n_tiles,
        ")."
    );

    dim3 threads(INTERSECT_TILE_BLOCK_SIZE);
    dim3 grid((n_elements + threads.x - 1) / threads.x);

    if(n_elements == 0)
    {
        // skip the kernel launch if there are no elements
        return;
    }

    AT_DISPATCH_FLOATING_TYPES(
        means2d.scalar_type(),
        "intersect_tile_lidar_kernel",
        [&]()
        {
            intersect_tile_lidar_kernel<scalar_t><<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
                packed,
                I,
                N,
                nnz,
                *lidar,
                image_ids.has_value() ? image_ids.value().const_data_ptr<int64_t>() : nullptr,
                gaussian_ids.has_value() ? gaussian_ids.value().const_data_ptr<int64_t>() : nullptr,
                means2d.const_data_ptr<scalar_t>(),
                radii.const_data_ptr<int32_t>(),
                depths.const_data_ptr<scalar_t>(),
                cum_tiles_per_block.has_value() ? cum_tiles_per_block.value().const_data_ptr<int64_t>() : nullptr,
                tile_n_bits,
                image_n_bits,
                tiles_per_block.has_value() ? tiles_per_block.value().data_ptr<int64_t>() : nullptr,
                isect_ids.has_value() ? isect_ids.value().data_ptr<int64_t>() : nullptr,
                flatten_ids.has_value() ? flatten_ids.value().data_ptr<int32_t>() : nullptr,
                image_offsets.has_value() ? image_offsets.value().data_ptr<int64_t>() : nullptr
            );
        }
    );
}
} // namespace gsplat
