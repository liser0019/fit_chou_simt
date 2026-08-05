/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#include <cstdint>
#include "simt_api/asc_simt.h"

namespace {
constexpr uint32_t SPARSE_COPY_GRID_DIM = 32;
constexpr uint32_t SPARSE_COPY_THREADS_PER_BLOCK = 256;
}

// One thread block walks a strided subset of copy descriptors. Threads in the
// block cooperatively copy one descriptor, which is a good fit for the
// scattered, independently-addressed KV ranges produced by the address kernel.
extern "C" __global__ void OffloadSparseCopySimtOps(uint64_t *src_ptrs, uint64_t *dst_ptrs,
                                                     uint32_t *lengths, uint32_t *task_count)
{
    uint32_t count = *task_count;
    for (uint32_t task = blockIdx.x; task < count; task += gridDim.x) {
        uint64_t src_addr = src_ptrs[task];
        uint64_t dst_addr = dst_ptrs[task];
        uint32_t bytes = lengths[task];

        // KV storage is normally naturally aligned. Use 64-bit transactions in
        // that case and retain a byte-copy fallback for the public sparse-copy
        // API, which permits arbitrary addresses and lengths.
        if (((src_addr | dst_addr | static_cast<uint64_t>(bytes)) & 0x7U) == 0) {
            uint64_t *src = reinterpret_cast<uint64_t *>(src_addr);
            uint64_t *dst = reinterpret_cast<uint64_t *>(dst_addr);
            uint32_t words = bytes / sizeof(uint64_t);
            for (uint32_t i = threadIdx.x; i < words; i += blockDim.x) {
                dst[i] = src[i];
            }
        } else {
            uint8_t *src = reinterpret_cast<uint8_t *>(src_addr);
            uint8_t *dst = reinterpret_cast<uint8_t *>(dst_addr);
            for (uint32_t i = threadIdx.x; i < bytes; i += blockDim.x) {
                dst[i] = src[i];
            }
        }
    }
}

extern "C" void OffloadOpsSparseCopy(uint64_t *src_ptrs, uint64_t *dst_ptrs, uint32_t *lengths,
                                      uint32_t *task_count, void *stream)
{
    OffloadSparseCopySimtOps<<<SPARSE_COPY_GRID_DIM, SPARSE_COPY_THREADS_PER_BLOCK, 0, stream>>>(
        src_ptrs, dst_ptrs, lengths, task_count);
}
