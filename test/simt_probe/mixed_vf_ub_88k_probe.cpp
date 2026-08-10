/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 *
 * Production-shape dynamic-UB declaration/copy probe. This is not an LRU
 * algorithm test.
 */

#include <cstdint>

#include "c_api/asc_simd.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace MemFabricProbe {

constexpr uint32_t PROBE_SIMT_THREADS = 128;
constexpr uint32_t TOPK_ELEMENTS = 2048;
constexpr uint32_t CAPACITY_ELEMENTS = 4096;
constexpr uint32_t TOPK_BYTES = TOPK_ELEMENTS * sizeof(int32_t);
constexpr uint32_t CAPACITY_BYTES = CAPACITY_ELEMENTS * sizeof(int32_t);
constexpr uint32_t PROBE_UB_BYTES = 3 * TOPK_BYTES + 4 * CAPACITY_BYTES;
constexpr uint32_t PROBE_UB_BLOCKS = PROBE_UB_BYTES / 32U;
constexpr uint32_t TOPK_OFFSET = 0;
constexpr uint32_t SLOT_TO_TOKEN_OFFSET = TOPK_OFFSET + TOPK_ELEMENTS;
constexpr uint32_t LRU_SLOTS_OFFSET = SLOT_TO_TOKEN_OFFSET + CAPACITY_ELEMENTS;
constexpr uint32_t CURRENT_SLOTS_OFFSET = LRU_SLOTS_OFFSET + CAPACITY_ELEMENTS;
constexpr uint32_t MISS_TOKENS_OFFSET = CURRENT_SLOTS_OFFSET + TOPK_ELEMENTS;
constexpr uint32_t TOKEN_MARK_OFFSET = MISS_TOKENS_OFFSET + TOPK_ELEMENTS;
constexpr uint32_t TOKEN_POS_OFFSET = TOKEN_MARK_OFFSET + CAPACITY_ELEMENTS;
constexpr uint32_t WORKSPACE_ELEMENTS = TOKEN_POS_OFFSET + CAPACITY_ELEMENTS;

static_assert(PROBE_UB_BYTES == 88U * 1024U, "unexpected production UB payload");
static_assert(PROBE_UB_BYTES % 32U == 0, "dynamic UB copy must be 32-byte aligned");
static_assert(WORKSPACE_ELEMENTS * sizeof(int32_t) == PROBE_UB_BYTES,
              "probe offsets do not cover the dynamic UB payload");

template<AscendC::HardEvent event>
__aicore__ inline void SyncHardEvent()
{
    auto eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(eventId);
    AscendC::WaitFlag<event>(eventId);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(PROBE_SIMT_THREADS) inline void IncrementAllProductionRegions(
    __ubuf__ int32_t *workspace)
{
    uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t pos = index; pos < TOPK_ELEMENTS; pos += stride) {
        workspace[TOPK_OFFSET + pos] += 1;
    }
    for (uint32_t pos = index; pos < CAPACITY_ELEMENTS; pos += stride) {
        workspace[SLOT_TO_TOKEN_OFFSET + pos] += 1;
    }
    for (uint32_t pos = index; pos < CAPACITY_ELEMENTS; pos += stride) {
        workspace[LRU_SLOTS_OFFSET + pos] += 1;
    }
    for (uint32_t pos = index; pos < TOPK_ELEMENTS; pos += stride) {
        workspace[CURRENT_SLOTS_OFFSET + pos] += 1;
    }
    for (uint32_t pos = index; pos < TOPK_ELEMENTS; pos += stride) {
        workspace[MISS_TOKENS_OFFSET + pos] += 1;
    }
    for (uint32_t pos = index; pos < CAPACITY_ELEMENTS; pos += stride) {
        workspace[TOKEN_MARK_OFFSET + pos] += 1;
    }
    for (uint32_t pos = index; pos < CAPACITY_ELEMENTS; pos += stride) {
        workspace[TOKEN_POS_OFFSET + pos] += 1;
    }
}

} // namespace MemFabricProbe

extern "C" __global__ __vector__ void MixedVfUb88kProbeKernel(
    GM_ADDR input, GM_ADDR output)
{
    // CANN's mixed SIMD+SIMT model requires dynamic UB to be declared by one
    // allocation method and sized by the second launch parameter. Do not add
    // TPipe::InitBuffer or LocalMemAllocator allocation for this workspace:
    // those methods start at the same dynamic-UB base and would overlap it.
    extern __ubuf__ int32_t workspace[];

    // A TPipe object is retained only to own the hard-event IDs used by the
    // already server-validated MTE2_V/V_MTE3 synchronization sequence. It does
    // not allocate UB in this probe.
    AscendC::TPipe pipe;
    auto *inputPtr = reinterpret_cast<__gm__ int32_t *>(input);
    auto *outputPtr = reinterpret_cast<__gm__ int32_t *>(output);

    // The complete payload is contiguous and 32-byte aligned, so a single raw
    // MTE transfer is sufficient and no DataCopyPad tail handling is needed.
    copy_gm_to_ubuf(workspace, inputPtr, 0, 1,
                    MemFabricProbe::PROBE_UB_BLOCKS, 0, 0);
    MemFabricProbe::SyncHardEvent<AscendC::HardEvent::MTE2_V>();

    asc_vf_call<MemFabricProbe::IncrementAllProductionRegions>(
        dim3(MemFabricProbe::PROBE_SIMT_THREADS), workspace);

    // This explicit VF-to-MTE3 dependency is part of the server-validated
    // mixed-programming sequence. The following arch3510 SIMD C API is the
    // documented aligned UB-to-GM interface; unlike the rejected low-level
    // copy_ubuf_to_gm intrinsic, it is declared for the vector target used by
    // this mixed translation unit.
    MemFabricProbe::SyncHardEvent<AscendC::HardEvent::V_MTE3>();
    asc_copy_ub2gm_align(
        outputPtr, workspace, 1, MemFabricProbe::PROBE_UB_BYTES,
        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
    asc_sync();
}

extern "C" void LaunchMixedVfUb88kProbe(
    uint64_t *input, uint64_t *output, void *stream)
{
    if (input == nullptr || output == nullptr) {
        return;
    }
    auto inputBytes = reinterpret_cast<uint8_t *>(input);
    auto outputBytes = reinterpret_cast<uint8_t *>(output);
    MixedVfUb88kProbeKernel<<<1, MemFabricProbe::PROBE_UB_BYTES, stream>>>(
        inputBytes, outputBytes);
}
