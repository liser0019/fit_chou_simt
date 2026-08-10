/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 *
 * Mixed SIMD+SIMT Compact Plan experiment for Ascend 950. The algorithm and
 * ordering remain serial; only the hot-array storage changes from GM to UB.
 */

#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace {

constexpr uint32_t LRU_MIXED_SIMT_THREADS = 128;
constexpr uint32_t LRU_MIXED_TOPK = 2048;
constexpr uint32_t LRU_MIXED_CAPACITY = 4096;
constexpr uint32_t LRU_MIXED_MAX_TOKEN = 4096;
constexpr int64_t LRU_MIXED_WORKSPACE_THREADS = 8;
constexpr int32_t LRU_EPOCH_RESET_THRESHOLD = 1 << 30;
constexpr int32_t LRU_INVALID_TOKEN = -1;
constexpr uint32_t LRU_MIXED_TOPK_BYTES = LRU_MIXED_TOPK * sizeof(int32_t);
constexpr uint32_t LRU_MIXED_CAPACITY_BYTES = LRU_MIXED_CAPACITY * sizeof(int32_t);
constexpr uint32_t LRU_MIXED_TOPK_BLOCKS = LRU_MIXED_TOPK_BYTES / 32U;
constexpr uint32_t LRU_MIXED_CAPACITY_BLOCKS = LRU_MIXED_CAPACITY_BYTES / 32U;
constexpr uint32_t LRU_MIXED_UB_PAYLOAD_BYTES =
    3 * LRU_MIXED_TOPK_BYTES + 4 * LRU_MIXED_CAPACITY_BYTES;
constexpr uint32_t TOPK_OFFSET = 0;
constexpr uint32_t SLOT_TO_TOKEN_OFFSET = TOPK_OFFSET + LRU_MIXED_TOPK;
constexpr uint32_t LRU_SLOTS_OFFSET = SLOT_TO_TOKEN_OFFSET + LRU_MIXED_CAPACITY;
constexpr uint32_t CURRENT_SLOTS_OFFSET = LRU_SLOTS_OFFSET + LRU_MIXED_CAPACITY;
constexpr uint32_t MISS_TOKENS_OFFSET = CURRENT_SLOTS_OFFSET + LRU_MIXED_TOPK;
constexpr uint32_t TOKEN_MARK_OFFSET = MISS_TOKENS_OFFSET + LRU_MIXED_TOPK;
constexpr uint32_t TOKEN_POS_OFFSET = TOKEN_MARK_OFFSET + LRU_MIXED_MAX_TOKEN;
constexpr uint32_t WORKSPACE_ELEMENTS = TOKEN_POS_OFFSET + LRU_MIXED_MAX_TOKEN;

static_assert(LRU_MIXED_TOPK_BYTES % 32U == 0,
              "mixed Compact Top-K transfer must be 32-byte aligned");
static_assert(LRU_MIXED_CAPACITY_BYTES % 32U == 0,
              "mixed Compact capacity transfer must be 32-byte aligned");
static_assert(LRU_MIXED_UB_PAYLOAD_BYTES == 88U * 1024U,
              "unexpected mixed Compact UB payload");
static_assert(WORKSPACE_ELEMENTS * sizeof(int32_t) == LRU_MIXED_UB_PAYLOAD_BYTES,
              "mixed Compact UB offsets do not cover the payload");

// Keep the production Plan's exact ordering and duplicate semantics. Only
// logical thread zero executes; launching 128 lanes deliberately does not turn
// this first experiment into a parallel LRU algorithm.
//
// Hot membership/classification state remains in UB. State consumed by the
// following Assign/Rebuild kernels is written directly to GM by the ordering
// thread. This follows the server-validated mixed Gather-style path and avoids
// the unresolved SIMT-written-dynamic-UB -> MTE3 visibility path.
__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_MIXED_SIMT_THREADS) inline void LruCompactPlanUbVf(
    __ubuf__ int32_t *workspace, __gm__ int32_t *currentSlotsOut,
    __gm__ int32_t *missCountOut, __gm__ int32_t *missTokensOut,
    __gm__ int32_t *tokenMarkOut, __gm__ int32_t *tokenPosOut,
    __gm__ int32_t *epochOut)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    __ubuf__ int32_t *topkIndices = workspace + TOPK_OFFSET;
    __ubuf__ int32_t *slotToToken = workspace + SLOT_TO_TOKEN_OFFSET;
    __ubuf__ int32_t *lruSlots = workspace + LRU_SLOTS_OFFSET;
    __ubuf__ int32_t *currentSlots = workspace + CURRENT_SLOTS_OFFSET;
    __ubuf__ int32_t *missTokens = workspace + MISS_TOKENS_OFFSET;
    __ubuf__ int32_t *tokenMark = workspace + TOKEN_MARK_OFFSET;
    __ubuf__ int32_t *tokenPos = workspace + TOKEN_POS_OFFSET;

    int32_t previousEpoch = *epochOut;
    int32_t currentEpoch = -2;
    if (previousEpoch >= -1 || previousEpoch <= 1 - LRU_EPOCH_RESET_THRESHOLD) {
        for (uint32_t token = 0; token < LRU_MIXED_MAX_TOKEN; ++token) {
            tokenMark[token] = 0;
            tokenPos[token] = LRU_INVALID_TOKEN;
        }
    } else {
        currentEpoch = previousEpoch - 1;
    }
    *epochOut = currentEpoch;

    // Preserve the AIV/CPU compatibility rule: tokenPos records the first
    // Top-K occurrence. Later duplicate positions remain independent misses.
    for (uint32_t pos = 0; pos < LRU_MIXED_TOPK; ++pos) {
        int32_t token = topkIndices[pos];
        if (token >= 0 && token < static_cast<int32_t>(LRU_MIXED_MAX_TOKEN) &&
            tokenMark[token] != currentEpoch) {
            tokenMark[token] = currentEpoch;
            tokenPos[token] = static_cast<int32_t>(pos);
        }
    }

    for (uint32_t order = 0; order < LRU_MIXED_CAPACITY; ++order) {
        int32_t slot = lruSlots[order];
        if (slot < 0 || slot >= static_cast<int32_t>(LRU_MIXED_CAPACITY)) {
            lruSlots[order] = LRU_INVALID_TOKEN;
            continue;
        }
        int32_t token = slotToToken[slot];
        if (token >= 0 && token < static_cast<int32_t>(LRU_MIXED_MAX_TOKEN) &&
            tokenMark[token] == currentEpoch) {
            int32_t pos = tokenPos[token];
            currentSlots[pos] = slot;
            currentSlotsOut[pos] = slot;
            lruSlots[order] = -slot - 2;
        } else {
            lruSlots[order] = slot;
        }
    }

    int32_t evictableCount = 0;
    int32_t hitCount = 0;
    for (uint32_t order = 0; order < LRU_MIXED_CAPACITY; ++order) {
        int32_t encoded = lruSlots[order];
        if (encoded <= -2) {
            int32_t slot = -encoded - 2;
            int32_t output = static_cast<int32_t>(LRU_MIXED_MAX_TOKEN) - 1 - hitCount;
            tokenMark[output] = slot;
            tokenMarkOut[output] = slot;
            ++hitCount;
        } else if (encoded >= 0 && encoded < static_cast<int32_t>(LRU_MIXED_CAPACITY)) {
            tokenMark[evictableCount] = encoded;
            tokenMarkOut[evictableCount] = encoded;
            ++evictableCount;
        }
    }

    int32_t localMissCount = 0;
    for (uint32_t pos = 0; pos < LRU_MIXED_TOPK; ++pos) {
        int32_t token = topkIndices[pos];
        if (token >= 0 && token < static_cast<int32_t>(LRU_MIXED_MAX_TOKEN) &&
            currentSlots[pos] < 0) {
            missTokens[localMissCount] = token;
            tokenPos[localMissCount] = static_cast<int32_t>(pos);
            missTokensOut[localMissCount] = token;
            tokenPosOut[localMissCount] = static_cast<int32_t>(pos);
            ++localMissCount;
        }
    }

    int32_t assignCount = localMissCount < evictableCount ? localMissCount : evictableCount;
    *missCountOut = assignCount;
    tokenPos[LRU_MIXED_MAX_TOKEN - 2] = evictableCount;
    tokenPos[LRU_MIXED_MAX_TOKEN - 1] = hitCount;
    tokenPosOut[LRU_MIXED_MAX_TOKEN - 2] = evictableCount;
    tokenPosOut[LRU_MIXED_MAX_TOKEN - 1] = hitCount;
}

__aicore__ inline void CopyGmToUb(
    __ubuf__ int32_t *destination, __gm__ int32_t *source,
    uint32_t blocks)
{
    copy_gm_to_ubuf(destination, source, 0, 1, blocks, 0, 0);
}

} // namespace

extern "C" __global__ __vector__ void OffloadLruCompactPlanMixedUbKernel(
    GM_ADDR topkIndices, GM_ADDR slotToToken, GM_ADDR lruSlots,
    GM_ADDR currentSlots, GM_ADDR missCount, GM_ADDR missTokens,
    GM_ADDR tokenMark, GM_ADDR tokenPos, GM_ADDR epoch, int64_t row)
{
    AscendC::InitSocState();
    constexpr event_t MTE2_V_EVENT = static_cast<event_t>(0);

    // The 88 KiB allocation is shared by this block's VF threads and is sized
    // by the kernel launch's second argument. Do not combine this allocation
    // with a second, framework-managed dynamic-memory allocation method.
    extern __ubuf__ int32_t workspace[];

    auto *topkIndicesRow = reinterpret_cast<__gm__ int32_t *>(topkIndices) +
                           row * LRU_MIXED_TOPK;
    auto *slotToTokenRow = reinterpret_cast<__gm__ int32_t *>(slotToToken) +
                           row * LRU_MIXED_CAPACITY;
    auto *lruSlotsRow = reinterpret_cast<__gm__ int32_t *>(lruSlots) +
                        row * LRU_MIXED_CAPACITY;
    auto *currentSlotsRow = reinterpret_cast<__gm__ int32_t *>(currentSlots) +
                            row * LRU_MIXED_TOPK;
    auto *missCountRow = reinterpret_cast<__gm__ int32_t *>(missCount) + row;
    auto *missTokensRow = reinterpret_cast<__gm__ int32_t *>(missTokens) +
                          row * LRU_MIXED_TOPK;
    auto *tokenMarkRow = reinterpret_cast<__gm__ int32_t *>(tokenMark);
    auto *tokenPosRow = reinterpret_cast<__gm__ int32_t *>(tokenPos);
    auto *epochRow = reinterpret_cast<__gm__ int32_t *>(epoch);

    CopyGmToUb(workspace + TOPK_OFFSET, topkIndicesRow, LRU_MIXED_TOPK_BLOCKS);
    CopyGmToUb(workspace + SLOT_TO_TOKEN_OFFSET, slotToTokenRow,
               LRU_MIXED_CAPACITY_BLOCKS);
    CopyGmToUb(workspace + LRU_SLOTS_OFFSET, lruSlotsRow,
               LRU_MIXED_CAPACITY_BLOCKS);
    CopyGmToUb(workspace + CURRENT_SLOTS_OFFSET, currentSlotsRow,
               LRU_MIXED_TOPK_BLOCKS);
    CopyGmToUb(workspace + MISS_TOKENS_OFFSET, missTokensRow,
               LRU_MIXED_TOPK_BLOCKS);
    CopyGmToUb(workspace + TOKEN_MARK_OFFSET, tokenMarkRow,
               LRU_MIXED_CAPACITY_BLOCKS);
    CopyGmToUb(workspace + TOKEN_POS_OFFSET, tokenPosRow,
               LRU_MIXED_CAPACITY_BLOCKS);

    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);

    asc_vf_call<LruCompactPlanUbVf>(
        dim3(LRU_MIXED_SIMT_THREADS), workspace, currentSlotsRow,
        missCountRow, missTokensRow, tokenMarkRow, tokenPosRow, epochRow);

    // NEEDS_SERVER_CONFIRMATION: the next pure-SIMT kernel is submitted on the
    // same stream and must observe these direct SIMT GM stores. The 88 KiB A5
    // probe already validated this output mechanism; production cross-library
    // visibility and latency still require the server A/B.
}

extern "C" void OffloadOpsLruCompactPlanMixedUb(
    uint64_t topk_indices, uint64_t slot_to_token, uint64_t lru_slots,
    uint64_t current_slots, uint64_t miss_count, uint64_t miss_tokens,
    uint64_t token_mark_workspace, uint64_t token_pos_workspace,
    uint64_t epochs, int64_t row, int64_t topk, int64_t capacity,
    int64_t max_token, void *stream)
{
    if (row < 0 || topk != LRU_MIXED_TOPK || capacity != LRU_MIXED_CAPACITY ||
        max_token != LRU_MIXED_MAX_TOKEN) {
        return;
    }
    int64_t workspaceIndex = row % LRU_MIXED_WORKSPACE_THREADS;
    auto *markRow = reinterpret_cast<int32_t *>(token_mark_workspace) +
                    workspaceIndex * max_token;
    auto *posRow = reinterpret_cast<int32_t *>(token_pos_workspace) +
                   workspaceIndex * max_token;
    auto *epoch = reinterpret_cast<int32_t *>(epochs) + workspaceIndex;
    // Bisheng rejects a direct int32_t* -> GM_ADDR address-space cast in a
    // mixed translation unit. Pass ordinary byte pointers through the Host
    // launch wrapper, matching the server-validated Probe launch pattern.
    auto *markBytes = reinterpret_cast<uint8_t *>(markRow);
    auto *posBytes = reinterpret_cast<uint8_t *>(posRow);
    auto *epochBytes = reinterpret_cast<uint8_t *>(epoch);

    OffloadLruCompactPlanMixedUbKernel<<<1, LRU_MIXED_UB_PAYLOAD_BYTES, stream>>>(
        reinterpret_cast<GM_ADDR>(topk_indices),
        reinterpret_cast<GM_ADDR>(slot_to_token),
        reinterpret_cast<GM_ADDR>(lru_slots),
        reinterpret_cast<GM_ADDR>(current_slots),
        reinterpret_cast<GM_ADDR>(miss_count),
        reinterpret_cast<GM_ADDR>(miss_tokens),
        markBytes, posBytes, epochBytes, row);
}
