/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 *
 * Experimental one-kernel mixed SIMD+SIMT LRU Compact.  V1 deliberately
 * preserves the validated 1024-lane Plan algorithm and direct-GM publication;
 * it only fuses Reset, Prepare, Plan, Assign, and Rebuild into one dynamic-UB
 * lifetime.
 */

#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace {

constexpr uint32_t LRU_FUSED_THREADS = 1024;
constexpr uint32_t LRU_FUSED_TOPK = 2048;
constexpr uint32_t LRU_FUSED_CAPACITY = 4096;
constexpr uint32_t LRU_FUSED_MAX_TOKEN = 4096;
constexpr int64_t LRU_FUSED_WORKSPACE_THREADS = 8;
constexpr int32_t LRU_EPOCH_RESET_THRESHOLD = 1 << 30;
constexpr int32_t LRU_INVALID_TOKEN = -1;

constexpr uint32_t LRU_FUSED_TOPK_BYTES =
    LRU_FUSED_TOPK * sizeof(int32_t);
constexpr uint32_t LRU_FUSED_CAPACITY_BYTES =
    LRU_FUSED_CAPACITY * sizeof(int32_t);
constexpr uint32_t LRU_FUSED_TOPK_BLOCKS = LRU_FUSED_TOPK_BYTES / 32U;
constexpr uint32_t LRU_FUSED_CAPACITY_BLOCKS =
    LRU_FUSED_CAPACITY_BYTES / 32U;

// Preserve every offset from the server-validated seven-region 88 KiB Plan
// workspace.  Fused V1 appends miss_slots and scan scratch; it does not move a
// golden region or introduce a second dynamic-memory allocator.
constexpr uint32_t TOPK_OFFSET = 0;
constexpr uint32_t SLOT_TO_TOKEN_OFFSET = TOPK_OFFSET + LRU_FUSED_TOPK;
constexpr uint32_t LRU_SLOTS_OFFSET =
    SLOT_TO_TOKEN_OFFSET + LRU_FUSED_CAPACITY;
constexpr uint32_t CURRENT_SLOTS_OFFSET =
    LRU_SLOTS_OFFSET + LRU_FUSED_CAPACITY;
constexpr uint32_t MISS_TOKENS_OFFSET =
    CURRENT_SLOTS_OFFSET + LRU_FUSED_TOPK;
constexpr uint32_t TOKEN_MARK_OFFSET =
    MISS_TOKENS_OFFSET + LRU_FUSED_TOPK;
constexpr uint32_t TOKEN_POS_OFFSET =
    TOKEN_MARK_OFFSET + LRU_FUSED_MAX_TOKEN;
constexpr uint32_t GOLDEN_PAYLOAD_ELEMENTS =
    TOKEN_POS_OFFSET + LRU_FUSED_MAX_TOKEN;
constexpr uint32_t GOLDEN_PAYLOAD_BYTES =
    GOLDEN_PAYLOAD_ELEMENTS * sizeof(int32_t);

constexpr uint32_t MISS_SLOTS_OFFSET = GOLDEN_PAYLOAD_ELEMENTS;
constexpr uint32_t SCAN_EVICT_A_OFFSET =
    MISS_SLOTS_OFFSET + LRU_FUSED_TOPK;
constexpr uint32_t SCAN_EVICT_B_OFFSET =
    SCAN_EVICT_A_OFFSET + LRU_FUSED_THREADS;
constexpr uint32_t SCAN_HIT_A_OFFSET =
    SCAN_EVICT_B_OFFSET + LRU_FUSED_THREADS;
constexpr uint32_t SCAN_HIT_B_OFFSET =
    SCAN_HIT_A_OFFSET + LRU_FUSED_THREADS;
constexpr uint32_t SCAN_CONTROL_OFFSET =
    SCAN_HIT_B_OFFSET + LRU_FUSED_THREADS;

constexpr uint32_t CONTROL_CURRENT_EPOCH = 0;
constexpr uint32_t CONTROL_RESET_TOKEN_INDEX = 1;
constexpr uint32_t CONTROL_EVICTABLE_COUNT = 2;
constexpr uint32_t CONTROL_HIT_COUNT = 3;
constexpr uint32_t CONTROL_MISS_COUNT = 4;
constexpr uint32_t CONTROL_RESET_ROW = 5;
constexpr uint32_t CONTROL_STABLE_PREFIX = 6;
constexpr uint32_t CONTROL_ELEMENTS_ALIGNED = 8;

// 1024 lanes use an even number of Hillis-Steele stages, so the inclusive
// result finishes in the A ping-pong arrays, matching the validated Plan.
constexpr uint32_t SCAN_EVICT_RESULT_OFFSET = SCAN_EVICT_A_OFFSET;
constexpr uint32_t SCAN_HIT_RESULT_OFFSET = SCAN_HIT_A_OFFSET;
constexpr uint32_t FUSED_DYNAMIC_UB_ELEMENTS =
    SCAN_CONTROL_OFFSET + CONTROL_ELEMENTS_ALIGNED;
constexpr uint32_t FUSED_DYNAMIC_UB_BYTES =
    FUSED_DYNAMIC_UB_ELEMENTS * sizeof(int32_t);

static_assert(GOLDEN_PAYLOAD_BYTES == 88U * 1024U,
              "fused Compact must preserve the golden 88 KiB offsets");
static_assert(MISS_SLOTS_OFFSET * sizeof(int32_t) == 88U * 1024U,
              "fused miss_slots must follow the golden payload");
static_assert(FUSED_DYNAMIC_UB_BYTES == 114720U,
              "unexpected fused Compact dynamic UB size");
static_assert(FUSED_DYNAMIC_UB_BYTES % 32U == 0,
              "fused Compact dynamic UB must be 32-byte aligned");

__simt_callee__ __aicore__ inline void InclusiveScanPair1024(
    __ubuf__ int32_t *evictA, __ubuf__ int32_t *evictB,
    __ubuf__ int32_t *hitA, __ubuf__ int32_t *hitB, uint32_t thread)
{
    asc_syncthreads();
    bool sourceIsA = true;
    for (uint32_t offset = 1; offset < LRU_FUSED_THREADS; offset <<= 1) {
        if (sourceIsA) {
            int32_t evict = evictA[thread];
            int32_t hit = hitA[thread];
            if (thread >= offset) {
                evict += evictA[thread - offset];
                hit += hitA[thread - offset];
            }
            evictB[thread] = evict;
            hitB[thread] = hit;
        } else {
            int32_t evict = evictB[thread];
            int32_t hit = hitB[thread];
            if (thread >= offset) {
                evict += evictB[thread - offset];
                hit += hitB[thread - offset];
            }
            evictA[thread] = evict;
            hitA[thread] = hit;
        }
        asc_syncthreads();
        sourceIsA = !sourceIsA;
    }
}

// UB-local equivalent of the old Reset and Prepare kernels.  The only GM
// reads are the three scalar controls.  All array state needed by later phases
// remains in the shared dynamic UB.
__simt_callee__ __aicore__ inline void FusedResetPrepareUb(
    __ubuf__ int32_t *workspace, __gm__ int64_t *reqId,
    __gm__ int64_t *lastReqId, __gm__ int32_t *stablePrefix)
{
    uint32_t thread = static_cast<uint32_t>(threadIdx.x);
    __ubuf__ int32_t *slotToToken = workspace + SLOT_TO_TOKEN_OFFSET;
    __ubuf__ int32_t *lruSlots = workspace + LRU_SLOTS_OFFSET;
    __ubuf__ int32_t *currentSlots = workspace + CURRENT_SLOTS_OFFSET;
    __ubuf__ int32_t *missTokens = workspace + MISS_TOKENS_OFFSET;
    __ubuf__ int32_t *missSlots = workspace + MISS_SLOTS_OFFSET;
    __ubuf__ int32_t *control = workspace + SCAN_CONTROL_OFFSET;

    if (thread == 0) {
        control[CONTROL_RESET_ROW] = *lastReqId != *reqId ? 1 : 0;
        int32_t prefix = *stablePrefix;
        if (prefix < 0) {
            prefix = 0;
        } else if (prefix > static_cast<int32_t>(LRU_FUSED_MAX_TOKEN)) {
            prefix = static_cast<int32_t>(LRU_FUSED_MAX_TOKEN);
        }
        control[CONTROL_STABLE_PREFIX] = prefix;
    }
    asc_syncthreads();

    bool resetRow = control[CONTROL_RESET_ROW] != 0;
    int32_t stablePrefixLen = control[CONTROL_STABLE_PREFIX];
    for (uint32_t pos = thread; pos < LRU_FUSED_TOPK;
         pos += LRU_FUSED_THREADS) {
        currentSlots[pos] = LRU_INVALID_TOKEN;
        missTokens[pos] = LRU_INVALID_TOKEN;
        missSlots[pos] = LRU_INVALID_TOKEN;
    }
    for (uint32_t slot = thread; slot < LRU_FUSED_CAPACITY;
         slot += LRU_FUSED_THREADS) {
        if (resetRow) {
            slotToToken[slot] = LRU_INVALID_TOKEN;
            lruSlots[slot] = static_cast<int32_t>(slot);
        } else {
            int32_t token = slotToToken[slot];
            if (token >= 0 && token < static_cast<int32_t>(LRU_FUSED_MAX_TOKEN) &&
                token >= stablePrefixLen) {
                slotToToken[slot] = LRU_INVALID_TOKEN;
            }
        }
    }
    asc_syncthreads();
}

// This is the validated 1024-lane mixed_ub_parallel Plan with only its
// phase-boundary GM publications removed.  Ordering, duplicate handling,
// Hillis-Steele scans, and scratch layout remain unchanged.
__simt_callee__ __aicore__ inline void FusedPlanUb1024(
    __ubuf__ int32_t *workspace, __gm__ int32_t *epochOut)
{
    uint32_t thread = static_cast<uint32_t>(threadIdx.x);
    __ubuf__ int32_t *topkIndices = workspace + TOPK_OFFSET;
    __ubuf__ int32_t *slotToToken = workspace + SLOT_TO_TOKEN_OFFSET;
    __ubuf__ int32_t *lruSlots = workspace + LRU_SLOTS_OFFSET;
    __ubuf__ int32_t *currentSlots = workspace + CURRENT_SLOTS_OFFSET;
    __ubuf__ int32_t *missTokens = workspace + MISS_TOKENS_OFFSET;
    __ubuf__ int32_t *tokenMark = workspace + TOKEN_MARK_OFFSET;
    __ubuf__ int32_t *tokenPos = workspace + TOKEN_POS_OFFSET;
    __ubuf__ int32_t *scanEvictA = workspace + SCAN_EVICT_A_OFFSET;
    __ubuf__ int32_t *scanEvictB = workspace + SCAN_EVICT_B_OFFSET;
    __ubuf__ int32_t *scanHitA = workspace + SCAN_HIT_A_OFFSET;
    __ubuf__ int32_t *scanHitB = workspace + SCAN_HIT_B_OFFSET;
    __ubuf__ int32_t *scanEvictResult =
        workspace + SCAN_EVICT_RESULT_OFFSET;
    __ubuf__ int32_t *scanHitResult = workspace + SCAN_HIT_RESULT_OFFSET;
    __ubuf__ int32_t *control = workspace + SCAN_CONTROL_OFFSET;

    if (thread == 0) {
        int32_t previousEpoch = *epochOut;
        int32_t currentEpoch = -2;
        int32_t resetTokenIndex = 1;
        if (previousEpoch < -1 &&
            previousEpoch > 1 - LRU_EPOCH_RESET_THRESHOLD) {
            currentEpoch = previousEpoch - 1;
            resetTokenIndex = 0;
        }
        control[CONTROL_CURRENT_EPOCH] = currentEpoch;
        control[CONTROL_RESET_TOKEN_INDEX] = resetTokenIndex;
        control[CONTROL_EVICTABLE_COUNT] = 0;
        control[CONTROL_HIT_COUNT] = 0;
        control[CONTROL_MISS_COUNT] = 0;
    }
    asc_syncthreads();

    if (control[CONTROL_RESET_TOKEN_INDEX] != 0) {
        for (uint32_t token = thread; token < LRU_FUSED_MAX_TOKEN;
             token += LRU_FUSED_THREADS) {
            tokenMark[token] = 0;
            tokenPos[token] = LRU_INVALID_TOKEN;
        }
    }
    asc_syncthreads();

    int32_t currentEpoch = control[CONTROL_CURRENT_EPOCH];
    if (thread == 0) {
        for (uint32_t pos = 0; pos < LRU_FUSED_TOPK; ++pos) {
            int32_t token = topkIndices[pos];
            if (token >= 0 &&
                token < static_cast<int32_t>(LRU_FUSED_MAX_TOKEN) &&
                tokenMark[token] != currentEpoch) {
                tokenMark[token] = currentEpoch;
                tokenPos[token] = static_cast<int32_t>(pos);
            }
        }
    }
    asc_syncthreads();

    for (uint32_t tile = 0; tile < LRU_FUSED_CAPACITY;
         tile += LRU_FUSED_THREADS) {
        uint32_t order = tile + thread;
        int32_t slot = lruSlots[order];
        int32_t encoded = LRU_INVALID_TOKEN;
        if (slot >= 0 && slot < static_cast<int32_t>(LRU_FUSED_CAPACITY)) {
            int32_t token = slotToToken[slot];
            if (token >= 0 &&
                token < static_cast<int32_t>(LRU_FUSED_MAX_TOKEN) &&
                tokenMark[token] == currentEpoch) {
                encoded = -slot - 2;
            } else {
                encoded = slot;
            }
        }
        lruSlots[order] = encoded;
        asc_syncthreads();

        if (encoded <= -2) {
            slot = -encoded - 2;
            int32_t token = slotToToken[slot];
            bool isLastMatchingHitInTile = true;
            for (uint32_t later = thread + 1; later < LRU_FUSED_THREADS;
                 ++later) {
                int32_t laterEncoded = lruSlots[tile + later];
                if (laterEncoded <= -2) {
                    int32_t laterSlot = -laterEncoded - 2;
                    if (slotToToken[laterSlot] == token) {
                        isLastMatchingHitInTile = false;
                        break;
                    }
                }
            }
            if (isLastMatchingHitInTile) {
                currentSlots[tokenPos[token]] = slot;
            }
        }
        asc_syncthreads();
    }

    for (uint32_t tile = 0; tile < LRU_FUSED_CAPACITY;
         tile += LRU_FUSED_THREADS) {
        uint32_t order = tile + thread;
        int32_t encoded = lruSlots[order];
        int32_t evictFlag =
            encoded >= 0 && encoded < static_cast<int32_t>(LRU_FUSED_CAPACITY);
        int32_t hitFlag = encoded <= -2;
        scanEvictA[thread] = evictFlag;
        scanHitA[thread] = hitFlag;
        InclusiveScanPair1024(scanEvictA, scanEvictB, scanHitA, scanHitB,
                              thread);

        int32_t evictBase = control[CONTROL_EVICTABLE_COUNT];
        int32_t hitBase = control[CONTROL_HIT_COUNT];
        int32_t evictRank = scanEvictResult[thread] - evictFlag;
        int32_t hitRank = scanHitResult[thread] - hitFlag;
        if (evictFlag != 0) {
            tokenMark[evictBase + evictRank] = encoded;
        }
        if (hitFlag != 0) {
            int32_t output = static_cast<int32_t>(LRU_FUSED_MAX_TOKEN) - 1 -
                             hitBase - hitRank;
            tokenMark[output] = -encoded - 2;
        }
        if (thread == 0) {
            control[CONTROL_EVICTABLE_COUNT] =
                evictBase + scanEvictResult[LRU_FUSED_THREADS - 1];
            control[CONTROL_HIT_COUNT] =
                hitBase + scanHitResult[LRU_FUSED_THREADS - 1];
        }
        asc_syncthreads();
    }

    for (uint32_t tile = 0; tile < LRU_FUSED_TOPK;
         tile += LRU_FUSED_THREADS) {
        uint32_t pos = tile + thread;
        int32_t token = topkIndices[pos];
        int32_t missFlag =
            token >= 0 && token < static_cast<int32_t>(LRU_FUSED_MAX_TOKEN) &&
            currentSlots[pos] < 0;
        scanEvictA[thread] = missFlag;
        scanHitA[thread] = 0;
        InclusiveScanPair1024(scanEvictA, scanEvictB, scanHitA, scanHitB,
                              thread);

        int32_t missBase = control[CONTROL_MISS_COUNT];
        int32_t missRank = scanEvictResult[thread] - missFlag;
        if (missFlag != 0) {
            int32_t output = missBase + missRank;
            missTokens[output] = token;
            tokenPos[output] = static_cast<int32_t>(pos);
        }
        if (thread == 0) {
            control[CONTROL_MISS_COUNT] =
                missBase + scanEvictResult[LRU_FUSED_THREADS - 1];
        }
        asc_syncthreads();
    }

    if (thread == 0) {
        int32_t evictableCount = control[CONTROL_EVICTABLE_COUNT];
        int32_t hitCount = control[CONTROL_HIT_COUNT];
        int32_t localMissCount = control[CONTROL_MISS_COUNT];
        control[CONTROL_MISS_COUNT] =
            localMissCount < evictableCount ? localMissCount : evictableCount;
        tokenPos[LRU_FUSED_MAX_TOKEN - 2] = evictableCount;
        tokenPos[LRU_FUSED_MAX_TOKEN - 1] = hitCount;
    }
    asc_syncthreads();
}

__simt_callee__ __aicore__ inline void FusedAssignRebuildUb(
    __ubuf__ int32_t *workspace)
{
    uint32_t thread = static_cast<uint32_t>(threadIdx.x);
    __ubuf__ int32_t *slotToToken = workspace + SLOT_TO_TOKEN_OFFSET;
    __ubuf__ int32_t *lruSlots = workspace + LRU_SLOTS_OFFSET;
    __ubuf__ int32_t *currentSlots = workspace + CURRENT_SLOTS_OFFSET;
    __ubuf__ int32_t *missTokens = workspace + MISS_TOKENS_OFFSET;
    __ubuf__ int32_t *tokenMark = workspace + TOKEN_MARK_OFFSET;
    __ubuf__ int32_t *tokenPos = workspace + TOKEN_POS_OFFSET;
    __ubuf__ int32_t *missSlots = workspace + MISS_SLOTS_OFFSET;
    __ubuf__ int32_t *control = workspace + SCAN_CONTROL_OFFSET;

    int32_t assignCount = control[CONTROL_MISS_COUNT];
    for (int32_t missIndex = static_cast<int32_t>(thread);
         missIndex < assignCount;
         missIndex += static_cast<int32_t>(LRU_FUSED_THREADS)) {
        int32_t slot = tokenMark[missIndex];
        int32_t token = missTokens[missIndex];
        int32_t pos = tokenPos[missIndex];
        if (slot >= 0 && slot < static_cast<int32_t>(LRU_FUSED_CAPACITY) &&
            pos >= 0 && pos < static_cast<int32_t>(LRU_FUSED_TOPK)) {
            slotToToken[slot] = token;
            currentSlots[pos] = slot;
            missSlots[missIndex] = slot;
        }
    }
    asc_syncthreads();

    int32_t evictableCount = tokenPos[LRU_FUSED_MAX_TOKEN - 2];
    int32_t hitCount = tokenPos[LRU_FUSED_MAX_TOKEN - 1];
    int32_t unassignedCount = evictableCount - assignCount;
    int32_t validCount = evictableCount + hitCount;
    for (uint32_t output = thread; output < LRU_FUSED_CAPACITY;
         output += LRU_FUSED_THREADS) {
        int32_t slot = LRU_INVALID_TOKEN;
        if (static_cast<int32_t>(output) < unassignedCount) {
            slot = tokenMark[assignCount + output];
        } else if (static_cast<int32_t>(output) < evictableCount) {
            slot = missSlots[output - unassignedCount];
        } else if (static_cast<int32_t>(output) < validCount) {
            int32_t hitIndex = static_cast<int32_t>(output) - evictableCount;
            slot = tokenMark[LRU_FUSED_MAX_TOKEN - 1 - hitIndex];
        }
        lruSlots[output] = slot;
    }
    asc_syncthreads();
}

__simt_callee__ __aicore__ inline void PublishFusedStateDirectGm(
    __ubuf__ int32_t *workspace, __gm__ int64_t *reqId,
    __gm__ int64_t *lastReqIdOut, __gm__ int32_t *slotToTokenOut,
    __gm__ int32_t *lruSlotsOut, __gm__ int32_t *currentSlotsOut,
    __gm__ int32_t *missCountOut, __gm__ int32_t *missTokensOut,
    __gm__ int32_t *missSlotsOut, __gm__ int32_t *tokenMarkOut,
    __gm__ int32_t *tokenPosOut, __gm__ int32_t *epochOut)
{
    uint32_t thread = static_cast<uint32_t>(threadIdx.x);
    __ubuf__ int32_t *slotToToken = workspace + SLOT_TO_TOKEN_OFFSET;
    __ubuf__ int32_t *lruSlots = workspace + LRU_SLOTS_OFFSET;
    __ubuf__ int32_t *currentSlots = workspace + CURRENT_SLOTS_OFFSET;
    __ubuf__ int32_t *missTokens = workspace + MISS_TOKENS_OFFSET;
    __ubuf__ int32_t *tokenMark = workspace + TOKEN_MARK_OFFSET;
    __ubuf__ int32_t *tokenPos = workspace + TOKEN_POS_OFFSET;
    __ubuf__ int32_t *missSlots = workspace + MISS_SLOTS_OFFSET;
    __ubuf__ int32_t *control = workspace + SCAN_CONTROL_OFFSET;

    for (uint32_t index = thread; index < LRU_FUSED_CAPACITY;
         index += LRU_FUSED_THREADS) {
        slotToTokenOut[index] = slotToToken[index];
        lruSlotsOut[index] = lruSlots[index];
        tokenMarkOut[index] = tokenMark[index];
        tokenPosOut[index] = tokenPos[index];
    }
    for (uint32_t index = thread; index < LRU_FUSED_TOPK;
         index += LRU_FUSED_THREADS) {
        currentSlotsOut[index] = currentSlots[index];
        missTokensOut[index] = missTokens[index];
        missSlotsOut[index] = missSlots[index];
    }
    if (thread == 0) {
        *lastReqIdOut = *reqId;
        *missCountOut = control[CONTROL_MISS_COUNT];
        *epochOut = control[CONTROL_CURRENT_EPOCH];
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_FUSED_THREADS) inline void
LruCompactFusedUbVf(
    __ubuf__ int32_t *workspace, __gm__ int64_t *reqId,
    __gm__ int64_t *lastReqIdOut, __gm__ int32_t *stablePrefix,
    __gm__ int32_t *slotToTokenOut, __gm__ int32_t *lruSlotsOut,
    __gm__ int32_t *currentSlotsOut, __gm__ int32_t *missCountOut,
    __gm__ int32_t *missTokensOut, __gm__ int32_t *missSlotsOut,
    __gm__ int32_t *tokenMarkOut, __gm__ int32_t *tokenPosOut,
    __gm__ int32_t *epochOut)
{
    FusedResetPrepareUb(workspace, reqId, lastReqIdOut, stablePrefix);
    FusedPlanUb1024(workspace, epochOut);
    FusedAssignRebuildUb(workspace);
    PublishFusedStateDirectGm(
        workspace, reqId, lastReqIdOut, slotToTokenOut, lruSlotsOut,
        currentSlotsOut, missCountOut, missTokensOut, missSlotsOut,
        tokenMarkOut, tokenPosOut, epochOut);
}

__aicore__ inline void CopyGmToUb(
    __ubuf__ int32_t *destination, __gm__ int32_t *source,
    uint32_t blocks)
{
    copy_gm_to_ubuf(destination, source, 0, 1, blocks, 0, 0);
}

} // namespace

extern "C" __global__ __vector__ void OffloadLruCompactFusedMixedUbKernel(
    GM_ADDR reqIds, GM_ADDR lastReqIds, GM_ADDR topkIndices,
    GM_ADDR stablePrefixLens, GM_ADDR slotToToken, GM_ADDR lruSlots,
    GM_ADDR currentSlots, GM_ADDR missCount, GM_ADDR missTokens,
    GM_ADDR missSlots, GM_ADDR tokenMark, GM_ADDR tokenPos, GM_ADDR epoch,
    int64_t row)
{
    AscendC::InitSocState();
    constexpr event_t MTE2_V_EVENT = static_cast<event_t>(0);
    extern __ubuf__ int32_t workspace[];

    auto *reqIdRow = reinterpret_cast<__gm__ int64_t *>(reqIds) + row;
    auto *lastReqIdRow = reinterpret_cast<__gm__ int64_t *>(lastReqIds) + row;
    auto *topkIndicesRow = reinterpret_cast<__gm__ int32_t *>(topkIndices) +
                           row * LRU_FUSED_TOPK;
    auto *stablePrefixRow =
        reinterpret_cast<__gm__ int32_t *>(stablePrefixLens) + row;
    auto *slotToTokenRow = reinterpret_cast<__gm__ int32_t *>(slotToToken) +
                           row * LRU_FUSED_CAPACITY;
    auto *lruSlotsRow = reinterpret_cast<__gm__ int32_t *>(lruSlots) +
                        row * LRU_FUSED_CAPACITY;
    auto *currentSlotsRow = reinterpret_cast<__gm__ int32_t *>(currentSlots) +
                            row * LRU_FUSED_TOPK;
    auto *missCountRow = reinterpret_cast<__gm__ int32_t *>(missCount) + row;
    auto *missTokensRow = reinterpret_cast<__gm__ int32_t *>(missTokens) +
                          row * LRU_FUSED_TOPK;
    auto *missSlotsRow = reinterpret_cast<__gm__ int32_t *>(missSlots) +
                         row * LRU_FUSED_TOPK;
    auto *tokenMarkRow = reinterpret_cast<__gm__ int32_t *>(tokenMark);
    auto *tokenPosRow = reinterpret_cast<__gm__ int32_t *>(tokenPos);
    auto *epochRow = reinterpret_cast<__gm__ int32_t *>(epoch);

    // Keep the seven server-validated MTE2 regions unchanged in V1.  The
    // current/miss arrays are subsequently initialized in UB, but retaining
    // these transfers makes kernel fusion the only structural experiment.
    CopyGmToUb(workspace + TOPK_OFFSET, topkIndicesRow,
               LRU_FUSED_TOPK_BLOCKS);
    CopyGmToUb(workspace + SLOT_TO_TOKEN_OFFSET, slotToTokenRow,
               LRU_FUSED_CAPACITY_BLOCKS);
    CopyGmToUb(workspace + LRU_SLOTS_OFFSET, lruSlotsRow,
               LRU_FUSED_CAPACITY_BLOCKS);
    CopyGmToUb(workspace + CURRENT_SLOTS_OFFSET, currentSlotsRow,
               LRU_FUSED_TOPK_BLOCKS);
    CopyGmToUb(workspace + MISS_TOKENS_OFFSET, missTokensRow,
               LRU_FUSED_TOPK_BLOCKS);
    CopyGmToUb(workspace + TOKEN_MARK_OFFSET, tokenMarkRow,
               LRU_FUSED_CAPACITY_BLOCKS);
    CopyGmToUb(workspace + TOKEN_POS_OFFSET, tokenPosRow,
               LRU_FUSED_CAPACITY_BLOCKS);

    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);

    asc_vf_call<LruCompactFusedUbVf>(
        dim3(LRU_FUSED_THREADS), workspace, reqIdRow, lastReqIdRow,
        stablePrefixRow, slotToTokenRow, lruSlotsRow, currentSlotsRow,
        missCountRow, missTokensRow, missSlotsRow, tokenMarkRow, tokenPosRow,
        epochRow);

    // NEEDS_SERVER_CONFIRMATION: A5 must validate the single mixed launch,
    // 114720-byte dynamic UB allocation, and visibility of the final direct
    // SIMT GM stores.  Fused V1 deliberately has no MTE3 dependency.
}

extern "C" void OffloadOpsLruCompactFusedMixedUb(
    uint64_t req_ids, uint64_t last_req_ids, uint64_t topk_indices,
    uint64_t stable_prefix_lens, uint64_t slot_to_token, uint64_t lru_slots,
    uint64_t current_slots, uint64_t miss_count, uint64_t miss_tokens,
    uint64_t miss_slots, uint64_t token_mark_workspace,
    uint64_t token_pos_workspace, uint64_t epochs, int64_t row,
    int64_t topk, int64_t capacity, int64_t max_token, void *stream)
{
    if (row < 0 || topk != LRU_FUSED_TOPK ||
        capacity != LRU_FUSED_CAPACITY || max_token != LRU_FUSED_MAX_TOKEN) {
        return;
    }
    int64_t workspaceIndex = row % LRU_FUSED_WORKSPACE_THREADS;
    auto *markRow = reinterpret_cast<int32_t *>(token_mark_workspace) +
                    workspaceIndex * max_token;
    auto *posRow = reinterpret_cast<int32_t *>(token_pos_workspace) +
                   workspaceIndex * max_token;
    auto *epochRow = reinterpret_cast<int32_t *>(epochs) + workspaceIndex;
    auto *markBytes = reinterpret_cast<uint8_t *>(markRow);
    auto *posBytes = reinterpret_cast<uint8_t *>(posRow);
    auto *epochBytes = reinterpret_cast<uint8_t *>(epochRow);

    OffloadLruCompactFusedMixedUbKernel<<<1, FUSED_DYNAMIC_UB_BYTES, stream>>>(
        reinterpret_cast<GM_ADDR>(req_ids),
        reinterpret_cast<GM_ADDR>(last_req_ids),
        reinterpret_cast<GM_ADDR>(topk_indices),
        reinterpret_cast<GM_ADDR>(stable_prefix_lens),
        reinterpret_cast<GM_ADDR>(slot_to_token),
        reinterpret_cast<GM_ADDR>(lru_slots),
        reinterpret_cast<GM_ADDR>(current_slots),
        reinterpret_cast<GM_ADDR>(miss_count),
        reinterpret_cast<GM_ADDR>(miss_tokens),
        reinterpret_cast<GM_ADDR>(miss_slots), markBytes, posBytes, epochBytes,
        row);
}
