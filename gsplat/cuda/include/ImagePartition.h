// Copyright Contributors to the OpenVDB Project
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Utils.h"

namespace gsplat
{
// Uploads, rasterization, image losses, and error accumulation share full-width tile rows on each GPU.
inline constexpr int kImageBlockWidth  = 16;
inline constexpr int kImageBlockHeight = 16;

struct ImageBlockChunk
{
    int offset;
    int count;
    size_t tileRowOffset = 0;
    size_t tileRowCount  = 0;
};

// Keep full-width rows contiguous and distribute the remainder one row per GPU.
// For 21 rows, eight GPUs receive [3, 3, 3, 3, 3, 2, 2, 2], matching torch-dgx's
// layout-copy helper. NCCL padding does not change these logical ranges.
inline std::tuple<size_t, size_t> imageTileRowChunk(size_t rows, int device)
{
    return partition::range(rows, device);
}

inline ImageBlockChunk imageBlockChunk(int B, int H, int W, int device)
{
    const size_t columns       = (W + kImageBlockWidth - 1) / kImageBlockWidth;
    const size_t rows          = B * static_cast<size_t>((H + kImageBlockHeight - 1) / kImageBlockHeight);
    const auto [offset, count] = imageTileRowChunk(rows, device);
    return {static_cast<int>(offset * columns), static_cast<int>(count * columns), offset, count};
}
} // namespace gsplat
