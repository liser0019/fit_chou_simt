/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 *
 * Fused Compact V2 keeps the A5-validated V1 ABI and dynamic-UB layout while
 * removing overwritten/workspace GM traffic and adding an exact reset-row
 * fast path.  Two VF entries share the same business logic: the conservative
 * backend retains the validated Hillis-Steele scan, while the warp backend
 * replaces only that scan with 32-lane shuffle prefixes.
 *
 * V3 is appended without changing either golden V2 entry. It replaces serial
 * first-position and quadratic resident-owner work with deterministic UB
 * atomics, adds an all-hit continuation, and isolates a SIMD-staged MTE3
 * publication experiment behind its own exported backend.
 */

#include <cstdint>

#include "kernel_operator.h"
#include "c_api/asc_simd.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_warp_functions.h"
#include "utils/debug/asc_time.h"

namespace {

constexpr uint32_t LRU_FUSED_V2_THREADS = 1024;
constexpr uint32_t LRU_FUSED_V2_WARP_SIZE = 32;
constexpr uint32_t LRU_FUSED_V2_WARP_COUNT =
    LRU_FUSED_V2_THREADS / LRU_FUSED_V2_WARP_SIZE;
constexpr uint32_t LRU_FUSED_V2_TOPK = 2048;
constexpr uint32_t LRU_FUSED_V2_CAPACITY = 4096;
constexpr uint32_t LRU_FUSED_V2_MAX_TOKEN = 4096;
constexpr int64_t LRU_FUSED_V2_WORKSPACE_THREADS = 8;
constexpr int32_t LRU_INVALID_TOKEN = -1;
constexpr int32_t LRU_FUSED_V2_EPOCH = -2;

constexpr uint32_t LRU_FUSED_V2_TOPK_BYTES =
    LRU_FUSED_V2_TOPK * sizeof(int32_t);
constexpr uint32_t LRU_FUSED_V2_CAPACITY_BYTES =
    LRU_FUSED_V2_CAPACITY * sizeof(int32_t);
constexpr uint32_t LRU_FUSED_V2_TOPK_BLOCKS =
    LRU_FUSED_V2_TOPK_BYTES / 32U;
constexpr uint32_t LRU_FUSED_V2_CAPACITY_BLOCKS =
    LRU_FUSED_V2_CAPACITY_BYTES / 32U;
constexpr uint32_t LRU_FUSED_V2_GM_INPUT_BYTES =
    LRU_FUSED_V2_TOPK_BYTES + 2U * LRU_FUSED_V2_CAPACITY_BYTES;
constexpr uint32_t LRU_FUSED_V2_GM_OUTPUT_BYTES =
    2U * LRU_FUSED_V2_CAPACITY_BYTES +
    3U * LRU_FUSED_V2_TOPK_BYTES + sizeof(int64_t) + 2U * sizeof(int32_t);

// Preserve the complete V1 layout.  V2 changes traffic and workspace
// lifetime, not addresses, so server failures remain easy to bisect against
// the 114720-byte golden allocation.
constexpr uint32_t TOPK_OFFSET = 0;
constexpr uint32_t SLOT_TO_TOKEN_OFFSET = TOPK_OFFSET + LRU_FUSED_V2_TOPK;
constexpr uint32_t LRU_SLOTS_OFFSET =
    SLOT_TO_TOKEN_OFFSET + LRU_FUSED_V2_CAPACITY;
constexpr uint32_t CURRENT_SLOTS_OFFSET =
    LRU_SLOTS_OFFSET + LRU_FUSED_V2_CAPACITY;
constexpr uint32_t MISS_TOKENS_OFFSET =
    CURRENT_SLOTS_OFFSET + LRU_FUSED_V2_TOPK;
constexpr uint32_t TOKEN_MARK_OFFSET =
    MISS_TOKENS_OFFSET + LRU_FUSED_V2_TOPK;
constexpr uint32_t TOKEN_POS_OFFSET =
    TOKEN_MARK_OFFSET + LRU_FUSED_V2_MAX_TOKEN;
constexpr uint32_t GOLDEN_PAYLOAD_ELEMENTS =
    TOKEN_POS_OFFSET + LRU_FUSED_V2_MAX_TOKEN;
constexpr uint32_t GOLDEN_PAYLOAD_BYTES =
    GOLDEN_PAYLOAD_ELEMENTS * sizeof(int32_t);
constexpr uint32_t MISS_SLOTS_OFFSET = GOLDEN_PAYLOAD_ELEMENTS;
constexpr uint32_t SCAN_EVICT_A_OFFSET =
    MISS_SLOTS_OFFSET + LRU_FUSED_V2_TOPK;
constexpr uint32_t SCAN_EVICT_B_OFFSET =
    SCAN_EVICT_A_OFFSET + LRU_FUSED_V2_THREADS;
constexpr uint32_t SCAN_HIT_A_OFFSET =
    SCAN_EVICT_B_OFFSET + LRU_FUSED_V2_THREADS;
constexpr uint32_t SCAN_HIT_B_OFFSET =
    SCAN_HIT_A_OFFSET + LRU_FUSED_V2_THREADS;
constexpr uint32_t SCAN_CONTROL_OFFSET =
    SCAN_HIT_B_OFFSET + LRU_FUSED_V2_THREADS;

constexpr uint32_t CONTROL_CURRENT_EPOCH = 0;
constexpr uint32_t CONTROL_EVICTABLE_COUNT = 1;
constexpr uint32_t CONTROL_HIT_COUNT = 2;
constexpr uint32_t CONTROL_MISS_COUNT = 3;
constexpr uint32_t CONTROL_RESET_ROW = 4;
constexpr uint32_t CONTROL_STABLE_PREFIX = 5;
constexpr uint32_t CONTROL_HAS_MISS = 6;
constexpr uint32_t CONTROL_ELEMENTS_ALIGNED = 8;

constexpr uint32_t SCAN_EVICT_RESULT_OFFSET = SCAN_EVICT_A_OFFSET;
constexpr uint32_t SCAN_HIT_RESULT_OFFSET = SCAN_HIT_A_OFFSET;
constexpr uint32_t FUSED_V2_DYNAMIC_UB_ELEMENTS =
    SCAN_CONTROL_OFFSET + CONTROL_ELEMENTS_ALIGNED;
constexpr uint32_t FUSED_V2_DYNAMIC_UB_BYTES =
    FUSED_V2_DYNAMIC_UB_ELEMENTS * sizeof(int32_t);

// V3 direct-GM keeps the exact V2 layout.  The publication experiment adds a
// disjoint SIMD-produced staging tail so MTE3 never consumes a buffer whose
// last producer was SIMT.
constexpr uint32_t V3_STAGE_SLOT_TO_TOKEN_OFFSET =
    FUSED_V2_DYNAMIC_UB_ELEMENTS;
constexpr uint32_t V3_STAGE_LRU_SLOTS_OFFSET =
    V3_STAGE_SLOT_TO_TOKEN_OFFSET + LRU_FUSED_V2_CAPACITY;
constexpr uint32_t V3_STAGE_CURRENT_SLOTS_OFFSET =
    V3_STAGE_LRU_SLOTS_OFFSET + LRU_FUSED_V2_CAPACITY;
constexpr uint32_t V3_STAGE_MISS_TOKENS_OFFSET =
    V3_STAGE_CURRENT_SLOTS_OFFSET + LRU_FUSED_V2_TOPK;
constexpr uint32_t V3_STAGE_MISS_SLOTS_OFFSET =
    V3_STAGE_MISS_TOKENS_OFFSET + LRU_FUSED_V2_TOPK;
constexpr uint32_t FUSED_V3_MTE3_DYNAMIC_UB_ELEMENTS =
    V3_STAGE_MISS_SLOTS_OFFSET + LRU_FUSED_V2_TOPK;
constexpr uint32_t FUSED_V3_MTE3_DYNAMIC_UB_BYTES =
    FUSED_V3_MTE3_DYNAMIC_UB_ELEMENTS * sizeof(int32_t);
constexpr uint32_t V3_PROFILE_STAMPS = 8;

static_assert(LRU_FUSED_V2_WARP_COUNT == 32U,
              "1024 lanes must form 32 A5 warps");
static_assert(GOLDEN_PAYLOAD_BYTES == 88U * 1024U,
              "V2 must preserve the seven V1 offsets");
static_assert(MISS_SLOTS_OFFSET * sizeof(int32_t) == 88U * 1024U,
              "V2 miss_slots must preserve the V1 offset");
static_assert(FUSED_V2_DYNAMIC_UB_BYTES == 114720U,
              "V2 must preserve the validated dynamic UB allocation");
static_assert(FUSED_V2_DYNAMIC_UB_BYTES % 32U == 0,
              "V2 dynamic UB must be 32-byte aligned");
static_assert(LRU_FUSED_V2_GM_INPUT_BYTES == 40960U,
              "V2 large-array input must be exactly 40 KiB");
static_assert(LRU_FUSED_V2_GM_OUTPUT_BYTES == 57360U,
              "V2 external publication size changed unexpectedly");
static_assert(FUSED_V3_MTE3_DYNAMIC_UB_BYTES == 172064U,
              "V3 MTE3 staging allocation changed unexpectedly");
static_assert(FUSED_V3_MTE3_DYNAMIC_UB_BYTES < 216U * 1024U,
              "V3 must retain the minimum 32 KiB SIMT data cache");

__simt_callee__ __aicore__ inline void HillisSteeleScanPair1024(
    __ubuf__ int32_t *evictA, __ubuf__ int32_t *evictB,
    __ubuf__ int32_t *hitA, __ubuf__ int32_t *hitB, uint32_t thread)
{
    asc_syncthreads();
    bool sourceIsA = true;
    for (uint32_t offset = 1; offset < LRU_FUSED_V2_THREADS; offset <<= 1) {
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

// A5 warp size is 32.  Each warp performs a five-stage register shuffle scan,
// lane 31 publishes its two category counts, and warp 0 scans those 32 counts.
// Three block barriers replace the Hillis-Steele helper's eleven barriers.
__simt_callee__ __aicore__ inline void WarpScanPair1024(
    __ubuf__ int32_t *evictA, __ubuf__ int32_t *evictB,
    __ubuf__ int32_t *hitA, __ubuf__ int32_t *hitB,
    int32_t evictFlag, int32_t hitFlag, uint32_t thread)
{
    uint32_t lane = thread & (LRU_FUSED_V2_WARP_SIZE - 1U);
    uint32_t warp = thread / LRU_FUSED_V2_WARP_SIZE;
    int32_t evictInclusive = evictFlag;
    int32_t hitInclusive = hitFlag;
    for (uint32_t offset = 1; offset < LRU_FUSED_V2_WARP_SIZE;
         offset <<= 1) {
        int32_t priorEvict =
            asc_shfl_up(evictInclusive, offset, LRU_FUSED_V2_WARP_SIZE);
        int32_t priorHit =
            asc_shfl_up(hitInclusive, offset, LRU_FUSED_V2_WARP_SIZE);
        if (lane >= offset) {
            evictInclusive += priorEvict;
            hitInclusive += priorHit;
        }
    }
    if (lane == LRU_FUSED_V2_WARP_SIZE - 1U) {
        evictA[warp] = evictInclusive;
        hitA[warp] = hitInclusive;
    }
    asc_syncthreads();

    if (warp == 0) {
        int32_t warpEvict = evictA[lane];
        int32_t warpHit = hitA[lane];
        int32_t warpEvictInclusive = warpEvict;
        int32_t warpHitInclusive = warpHit;
        for (uint32_t offset = 1; offset < LRU_FUSED_V2_WARP_COUNT;
             offset <<= 1) {
            int32_t priorEvict = asc_shfl_up(
                warpEvictInclusive, offset, LRU_FUSED_V2_WARP_SIZE);
            int32_t priorHit = asc_shfl_up(
                warpHitInclusive, offset, LRU_FUSED_V2_WARP_SIZE);
            if (lane >= offset) {
                warpEvictInclusive += priorEvict;
                warpHitInclusive += priorHit;
            }
        }
        evictB[lane] = warpEvictInclusive - warpEvict;
        hitB[lane] = warpHitInclusive - warpHit;
    }
    asc_syncthreads();

    evictA[thread] = evictB[warp] + evictInclusive;
    hitA[thread] = hitB[warp] + hitInclusive;
    asc_syncthreads();
}

template <bool USE_WARP_SCAN>
__simt_callee__ __aicore__ inline void StableScanPair1024(
    __ubuf__ int32_t *workspace, int32_t evictFlag, int32_t hitFlag,
    uint32_t thread)
{
    __ubuf__ int32_t *evictA = workspace + SCAN_EVICT_A_OFFSET;
    __ubuf__ int32_t *evictB = workspace + SCAN_EVICT_B_OFFSET;
    __ubuf__ int32_t *hitA = workspace + SCAN_HIT_A_OFFSET;
    __ubuf__ int32_t *hitB = workspace + SCAN_HIT_B_OFFSET;
    if (USE_WARP_SCAN) {
        WarpScanPair1024(evictA, evictB, hitA, hitB, evictFlag, hitFlag,
                         thread);
    } else {
        evictA[thread] = evictFlag;
        hitA[thread] = hitFlag;
        HillisSteeleScanPair1024(evictA, evictB, hitA, hitB, thread);
    }
}

__simt_callee__ __aicore__ inline void FusedV2ResetPrepareUb(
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
        control[CONTROL_CURRENT_EPOCH] = LRU_FUSED_V2_EPOCH;
        control[CONTROL_EVICTABLE_COUNT] = 0;
        control[CONTROL_HIT_COUNT] = 0;
        control[CONTROL_MISS_COUNT] = 0;
        control[CONTROL_RESET_ROW] = *lastReqId != *reqId ? 1 : 0;
        int32_t prefix = *stablePrefix;
        if (prefix < 0) {
            prefix = 0;
        } else if (prefix > static_cast<int32_t>(LRU_FUSED_V2_MAX_TOKEN)) {
            prefix = static_cast<int32_t>(LRU_FUSED_V2_MAX_TOKEN);
        }
        control[CONTROL_STABLE_PREFIX] = prefix;
    }
    asc_syncthreads();

    bool resetRow = control[CONTROL_RESET_ROW] != 0;
    int32_t stablePrefixLen = control[CONTROL_STABLE_PREFIX];
    for (uint32_t pos = thread; pos < LRU_FUSED_V2_TOPK;
         pos += LRU_FUSED_V2_THREADS) {
        currentSlots[pos] = LRU_INVALID_TOKEN;
        missTokens[pos] = LRU_INVALID_TOKEN;
        missSlots[pos] = LRU_INVALID_TOKEN;
    }
    for (uint32_t slot = thread; slot < LRU_FUSED_V2_CAPACITY;
         slot += LRU_FUSED_V2_THREADS) {
        if (resetRow) {
            slotToToken[slot] = LRU_INVALID_TOKEN;
            lruSlots[slot] = static_cast<int32_t>(slot);
        } else {
            int32_t token = slotToToken[slot];
            if (token >= 0 &&
                token < static_cast<int32_t>(LRU_FUSED_V2_MAX_TOKEN) &&
                token >= stablePrefixLen) {
                slotToToken[slot] = LRU_INVALID_TOKEN;
            }
        }
    }
    asc_syncthreads();
}

template <bool USE_WARP_SCAN>
__simt_callee__ __aicore__ inline void FusedV2ResetFastPath(
    __ubuf__ int32_t *workspace)
{
    uint32_t thread = static_cast<uint32_t>(threadIdx.x);
    __ubuf__ int32_t *topkIndices = workspace + TOPK_OFFSET;
    __ubuf__ int32_t *slotToToken = workspace + SLOT_TO_TOKEN_OFFSET;
    __ubuf__ int32_t *lruSlots = workspace + LRU_SLOTS_OFFSET;
    __ubuf__ int32_t *currentSlots = workspace + CURRENT_SLOTS_OFFSET;
    __ubuf__ int32_t *missTokens = workspace + MISS_TOKENS_OFFSET;
    __ubuf__ int32_t *missSlots = workspace + MISS_SLOTS_OFFSET;
    __ubuf__ int32_t *scanResult = workspace + SCAN_EVICT_RESULT_OFFSET;
    __ubuf__ int32_t *control = workspace + SCAN_CONTROL_OFFSET;

    int32_t missBase = 0;
    for (uint32_t tile = 0; tile < LRU_FUSED_V2_TOPK;
         tile += LRU_FUSED_V2_THREADS) {
        uint32_t pos = tile + thread;
        int32_t token = topkIndices[pos];
        int32_t validFlag = token >= 0 &&
            token < static_cast<int32_t>(LRU_FUSED_V2_MAX_TOKEN);
        StableScanPair1024<USE_WARP_SCAN>(workspace, validFlag, 0, thread);

        int32_t rank = missBase + scanResult[thread] - validFlag;
        if (validFlag != 0 &&
            rank < static_cast<int32_t>(LRU_FUSED_V2_CAPACITY)) {
            currentSlots[pos] = rank;
            missTokens[rank] = token;
            missSlots[rank] = rank;
            slotToToken[rank] = token;
        }
        missBase += scanResult[LRU_FUSED_V2_THREADS - 1];
        asc_syncthreads();
    }

    int32_t assignCount = missBase;
    if (assignCount > static_cast<int32_t>(LRU_FUSED_V2_CAPACITY)) {
        assignCount = static_cast<int32_t>(LRU_FUSED_V2_CAPACITY);
    }
    if (thread == 0) {
        control[CONTROL_MISS_COUNT] = assignCount;
    }
    int32_t remainingCount =
        static_cast<int32_t>(LRU_FUSED_V2_CAPACITY) - assignCount;
    for (uint32_t output = thread; output < LRU_FUSED_V2_CAPACITY;
         output += LRU_FUSED_V2_THREADS) {
        lruSlots[output] = static_cast<int32_t>(output) < remainingCount ?
            assignCount + static_cast<int32_t>(output) :
            static_cast<int32_t>(output) - remainingCount;
    }
    asc_syncthreads();
}

template <bool USE_WARP_SCAN>
__simt_callee__ __aicore__ inline void FusedV2NormalPlan(
    __ubuf__ int32_t *workspace)
{
    uint32_t thread = static_cast<uint32_t>(threadIdx.x);
    __ubuf__ int32_t *topkIndices = workspace + TOPK_OFFSET;
    __ubuf__ int32_t *slotToToken = workspace + SLOT_TO_TOKEN_OFFSET;
    __ubuf__ int32_t *lruSlots = workspace + LRU_SLOTS_OFFSET;
    __ubuf__ int32_t *currentSlots = workspace + CURRENT_SLOTS_OFFSET;
    __ubuf__ int32_t *missTokens = workspace + MISS_TOKENS_OFFSET;
    __ubuf__ int32_t *tokenMark = workspace + TOKEN_MARK_OFFSET;
    __ubuf__ int32_t *tokenPos = workspace + TOKEN_POS_OFFSET;
    __ubuf__ int32_t *scanEvictResult =
        workspace + SCAN_EVICT_RESULT_OFFSET;
    __ubuf__ int32_t *scanHitResult = workspace + SCAN_HIT_RESULT_OFFSET;
    __ubuf__ int32_t *control = workspace + SCAN_CONTROL_OFFSET;

    // token_mark/token_pos are internal V2 workspace. Rebuilding them every
    // invocation makes their GM contents and the historical epoch irrelevant.
    for (uint32_t token = thread; token < LRU_FUSED_V2_MAX_TOKEN;
         token += LRU_FUSED_V2_THREADS) {
        tokenMark[token] = 0;
        tokenPos[token] = LRU_INVALID_TOKEN;
    }
    asc_syncthreads();

    if (thread == 0) {
        for (uint32_t pos = 0; pos < LRU_FUSED_V2_TOPK; ++pos) {
            int32_t token = topkIndices[pos];
            if (token >= 0 &&
                token < static_cast<int32_t>(LRU_FUSED_V2_MAX_TOKEN) &&
                tokenMark[token] != LRU_FUSED_V2_EPOCH) {
                tokenMark[token] = LRU_FUSED_V2_EPOCH;
                tokenPos[token] = static_cast<int32_t>(pos);
            }
        }
    }
    asc_syncthreads();

    // Preserve V1 duplicate-resident last-wins behavior exactly. Tiles execute
    // in old-LRU order; only the last matching lane in a tile publishes, and
    // a later tile deterministically overwrites an earlier tile.
    int32_t evictBase = 0;
    int32_t hitBase = 0;
    for (uint32_t tile = 0; tile < LRU_FUSED_V2_CAPACITY;
         tile += LRU_FUSED_V2_THREADS) {
        uint32_t order = tile + thread;
        int32_t slot = lruSlots[order];
        int32_t encoded = LRU_INVALID_TOKEN;
        if (slot >= 0 && slot < static_cast<int32_t>(LRU_FUSED_V2_CAPACITY)) {
            int32_t token = slotToToken[slot];
            if (token >= 0 &&
                token < static_cast<int32_t>(LRU_FUSED_V2_MAX_TOKEN) &&
                tokenMark[token] == LRU_FUSED_V2_EPOCH) {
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
            for (uint32_t later = thread + 1;
                 later < LRU_FUSED_V2_THREADS; ++later) {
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

    for (uint32_t tile = 0; tile < LRU_FUSED_V2_CAPACITY;
         tile += LRU_FUSED_V2_THREADS) {
        uint32_t order = tile + thread;
        int32_t encoded = lruSlots[order];
        int32_t evictFlag = encoded >= 0 &&
            encoded < static_cast<int32_t>(LRU_FUSED_V2_CAPACITY);
        int32_t hitFlag = encoded <= -2;
        StableScanPair1024<USE_WARP_SCAN>(workspace, evictFlag, hitFlag,
                                          thread);

        int32_t evictRank = scanEvictResult[thread] - evictFlag;
        int32_t hitRank = scanHitResult[thread] - hitFlag;
        if (evictFlag != 0) {
            tokenMark[evictBase + evictRank] = encoded;
        }
        if (hitFlag != 0) {
            int32_t output = static_cast<int32_t>(LRU_FUSED_V2_MAX_TOKEN) -
                             1 - hitBase - hitRank;
            tokenMark[output] = -encoded - 2;
        }
        evictBase += scanEvictResult[LRU_FUSED_V2_THREADS - 1];
        hitBase += scanHitResult[LRU_FUSED_V2_THREADS - 1];
        asc_syncthreads();
    }

    int32_t missBase = 0;
    for (uint32_t tile = 0; tile < LRU_FUSED_V2_TOPK;
         tile += LRU_FUSED_V2_THREADS) {
        uint32_t pos = tile + thread;
        int32_t token = topkIndices[pos];
        int32_t missFlag = token >= 0 &&
            token < static_cast<int32_t>(LRU_FUSED_V2_MAX_TOKEN) &&
            currentSlots[pos] < 0;
        StableScanPair1024<USE_WARP_SCAN>(workspace, missFlag, 0, thread);

        int32_t missRank = scanEvictResult[thread] - missFlag;
        if (missFlag != 0) {
            int32_t output = missBase + missRank;
            missTokens[output] = token;
            tokenPos[output] = static_cast<int32_t>(pos);
        }
        missBase += scanEvictResult[LRU_FUSED_V2_THREADS - 1];
        asc_syncthreads();
    }

    if (thread == 0) {
        control[CONTROL_EVICTABLE_COUNT] = evictBase;
        control[CONTROL_HIT_COUNT] = hitBase;
        control[CONTROL_MISS_COUNT] = missBase < evictBase ?
            missBase : evictBase;
        tokenPos[LRU_FUSED_V2_MAX_TOKEN - 2] = evictBase;
        tokenPos[LRU_FUSED_V2_MAX_TOKEN - 1] = hitBase;
    }
    asc_syncthreads();
}

__simt_callee__ __aicore__ inline void FusedV2AssignRebuildUb(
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
         missIndex += static_cast<int32_t>(LRU_FUSED_V2_THREADS)) {
        int32_t slot = tokenMark[missIndex];
        int32_t token = missTokens[missIndex];
        int32_t pos = tokenPos[missIndex];
        if (slot >= 0 && slot < static_cast<int32_t>(LRU_FUSED_V2_CAPACITY) &&
            pos >= 0 && pos < static_cast<int32_t>(LRU_FUSED_V2_TOPK)) {
            slotToToken[slot] = token;
            currentSlots[pos] = slot;
            missSlots[missIndex] = slot;
        }
    }
    asc_syncthreads();

    int32_t evictableCount = tokenPos[LRU_FUSED_V2_MAX_TOKEN - 2];
    int32_t hitCount = tokenPos[LRU_FUSED_V2_MAX_TOKEN - 1];
    int32_t unassignedCount = evictableCount - assignCount;
    int32_t validCount = evictableCount + hitCount;
    for (uint32_t output = thread; output < LRU_FUSED_V2_CAPACITY;
         output += LRU_FUSED_V2_THREADS) {
        int32_t slot = LRU_INVALID_TOKEN;
        if (static_cast<int32_t>(output) < unassignedCount) {
            slot = tokenMark[assignCount + output];
        } else if (static_cast<int32_t>(output) < evictableCount) {
            slot = missSlots[output - unassignedCount];
        } else if (static_cast<int32_t>(output) < validCount) {
            int32_t hitIndex = static_cast<int32_t>(output) - evictableCount;
            slot = tokenMark[LRU_FUSED_V2_MAX_TOKEN - 1 - hitIndex];
        }
        lruSlots[output] = slot;
    }
    asc_syncthreads();
}

__simt_callee__ __aicore__ inline void PublishFusedV2StateDirectGm(
    __ubuf__ int32_t *workspace, __gm__ int64_t *reqId,
    __gm__ int64_t *lastReqIdOut, __gm__ int32_t *slotToTokenOut,
    __gm__ int32_t *lruSlotsOut, __gm__ int32_t *currentSlotsOut,
    __gm__ int32_t *missCountOut, __gm__ int32_t *missTokensOut,
    __gm__ int32_t *missSlotsOut, __gm__ int32_t *epochOut)
{
    uint32_t thread = static_cast<uint32_t>(threadIdx.x);
    __ubuf__ int32_t *slotToToken = workspace + SLOT_TO_TOKEN_OFFSET;
    __ubuf__ int32_t *lruSlots = workspace + LRU_SLOTS_OFFSET;
    __ubuf__ int32_t *currentSlots = workspace + CURRENT_SLOTS_OFFSET;
    __ubuf__ int32_t *missTokens = workspace + MISS_TOKENS_OFFSET;
    __ubuf__ int32_t *missSlots = workspace + MISS_SLOTS_OFFSET;
    __ubuf__ int32_t *control = workspace + SCAN_CONTROL_OFFSET;

    for (uint32_t index = thread; index < LRU_FUSED_V2_CAPACITY;
         index += LRU_FUSED_V2_THREADS) {
        slotToTokenOut[index] = slotToToken[index];
        lruSlotsOut[index] = lruSlots[index];
    }
    for (uint32_t index = thread; index < LRU_FUSED_V2_TOPK;
         index += LRU_FUSED_V2_THREADS) {
        currentSlotsOut[index] = currentSlots[index];
        missTokensOut[index] = missTokens[index];
        missSlotsOut[index] = missSlots[index];
    }
    if (thread == 0) {
        *lastReqIdOut = *reqId;
        *missCountOut = control[CONTROL_MISS_COUNT];
        // V2 rebuilds token workspace every invocation, so epoch history no
        // longer participates in correctness. Keep the tested ABI state.
        *epochOut = LRU_FUSED_V2_EPOCH;
    }
}

template <bool USE_WARP_SCAN>
__simt_callee__ __aicore__ inline void LruCompactFusedV2Body(
    __ubuf__ int32_t *workspace, __gm__ int64_t *reqId,
    __gm__ int64_t *lastReqIdOut, __gm__ int32_t *stablePrefix,
    __gm__ int32_t *slotToTokenOut, __gm__ int32_t *lruSlotsOut,
    __gm__ int32_t *currentSlotsOut, __gm__ int32_t *missCountOut,
    __gm__ int32_t *missTokensOut, __gm__ int32_t *missSlotsOut,
    __gm__ int32_t *epochOut)
{
    FusedV2ResetPrepareUb(workspace, reqId, lastReqIdOut, stablePrefix);
    __ubuf__ int32_t *control = workspace + SCAN_CONTROL_OFFSET;
    if (control[CONTROL_RESET_ROW] != 0) {
        FusedV2ResetFastPath<USE_WARP_SCAN>(workspace);
    } else {
        FusedV2NormalPlan<USE_WARP_SCAN>(workspace);
        FusedV2AssignRebuildUb(workspace);
    }
    PublishFusedV2StateDirectGm(
        workspace, reqId, lastReqIdOut, slotToTokenOut, lruSlotsOut,
        currentSlotsOut, missCountOut, missTokensOut, missSlotsOut, epochOut);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_FUSED_V2_THREADS) inline void
LruCompactFusedV2HillisVf(
    __ubuf__ int32_t *workspace, __gm__ int64_t *reqId,
    __gm__ int64_t *lastReqIdOut, __gm__ int32_t *stablePrefix,
    __gm__ int32_t *slotToTokenOut, __gm__ int32_t *lruSlotsOut,
    __gm__ int32_t *currentSlotsOut, __gm__ int32_t *missCountOut,
    __gm__ int32_t *missTokensOut, __gm__ int32_t *missSlotsOut,
    __gm__ int32_t *epochOut)
{
    LruCompactFusedV2Body<false>(
        workspace, reqId, lastReqIdOut, stablePrefix, slotToTokenOut,
        lruSlotsOut, currentSlotsOut, missCountOut, missTokensOut,
        missSlotsOut, epochOut);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_FUSED_V2_THREADS) inline void
LruCompactFusedV2WarpVf(
    __ubuf__ int32_t *workspace, __gm__ int64_t *reqId,
    __gm__ int64_t *lastReqIdOut, __gm__ int32_t *stablePrefix,
    __gm__ int32_t *slotToTokenOut, __gm__ int32_t *lruSlotsOut,
    __gm__ int32_t *currentSlotsOut, __gm__ int32_t *missCountOut,
    __gm__ int32_t *missTokensOut, __gm__ int32_t *missSlotsOut,
    __gm__ int32_t *epochOut)
{
    LruCompactFusedV2Body<true>(
        workspace, reqId, lastReqIdOut, stablePrefix, slotToTokenOut,
        lruSlotsOut, currentSlotsOut, missCountOut, missTokensOut,
        missSlotsOut, epochOut);
}

__simt_callee__ __aicore__ inline void RecordV3Stage(
    __gm__ uint64_t *profileOut, uint32_t profileEnabled, uint32_t stage)
{
    if (profileEnabled != 0 && threadIdx.x == 0 &&
        stage < V3_PROFILE_STAMPS) {
        profileOut[stage] = clock();
    }
}

// Reduce a per-thread predicate to one block-wide value without a full 1024
// lane prefix.  Five warp shuffles plus two block barriers are sufficient.
__simt_callee__ __aicore__ inline int32_t BlockAny1024(
    __ubuf__ int32_t *workspace, int32_t predicate, uint32_t thread)
{
    uint32_t lane = thread & (LRU_FUSED_V2_WARP_SIZE - 1U);
    uint32_t warp = thread / LRU_FUSED_V2_WARP_SIZE;
    int32_t any = predicate;
    for (uint32_t offset = 1; offset < LRU_FUSED_V2_WARP_SIZE;
         offset <<= 1) {
        int32_t prior = asc_shfl_up(any, offset, LRU_FUSED_V2_WARP_SIZE);
        if (lane >= offset && prior != 0) {
            any = 1;
        }
    }
    __ubuf__ int32_t *warpAny = workspace + SCAN_EVICT_A_OFFSET;
    __ubuf__ int32_t *control = workspace + SCAN_CONTROL_OFFSET;
    if (lane == LRU_FUSED_V2_WARP_SIZE - 1U) {
        warpAny[warp] = any;
    }
    asc_syncthreads();
    if (warp == 0) {
        int32_t blockAny = warpAny[lane];
        for (uint32_t offset = 1; offset < LRU_FUSED_V2_WARP_COUNT;
             offset <<= 1) {
            int32_t prior =
                asc_shfl_up(blockAny, offset, LRU_FUSED_V2_WARP_SIZE);
            if (lane >= offset && prior != 0) {
                blockAny = 1;
            }
        }
        if (lane == LRU_FUSED_V2_WARP_SIZE - 1U) {
            control[CONTROL_HAS_MISS] = blockAny;
        }
    }
    asc_syncthreads();
    return control[CONTROL_HAS_MISS];
}

// V3 replaces two serial/quadratic ownership operations with associative UB
// atomics. atomicMin is exactly Top-K first occurrence; atomicMax is exactly
// old-LRU global last-wins. Neither result depends on lane scheduling.
__simt_callee__ __aicore__ inline void FusedV3NormalPlan(
    __ubuf__ int32_t *workspace, __gm__ uint64_t *profileOut,
    uint32_t profileEnabled)
{
    uint32_t thread = static_cast<uint32_t>(threadIdx.x);
    __ubuf__ int32_t *topkIndices = workspace + TOPK_OFFSET;
    __ubuf__ int32_t *slotToToken = workspace + SLOT_TO_TOKEN_OFFSET;
    __ubuf__ int32_t *lruSlots = workspace + LRU_SLOTS_OFFSET;
    __ubuf__ int32_t *currentSlots = workspace + CURRENT_SLOTS_OFFSET;
    __ubuf__ int32_t *missTokens = workspace + MISS_TOKENS_OFFSET;
    __ubuf__ int32_t *tokenMark = workspace + TOKEN_MARK_OFFSET;
    __ubuf__ int32_t *tokenPos = workspace + TOKEN_POS_OFFSET;
    __ubuf__ int32_t *scanEvictResult =
        workspace + SCAN_EVICT_RESULT_OFFSET;
    __ubuf__ int32_t *scanHitResult = workspace + SCAN_HIT_RESULT_OFFSET;
    __ubuf__ int32_t *control = workspace + SCAN_CONTROL_OFFSET;

    for (uint32_t token = thread; token < LRU_FUSED_V2_MAX_TOKEN;
         token += LRU_FUSED_V2_THREADS) {
        tokenMark[token] = LRU_INVALID_TOKEN;
        tokenPos[token] = static_cast<int32_t>(LRU_FUSED_V2_TOPK);
    }
    asc_syncthreads();

    for (uint32_t pos = thread; pos < LRU_FUSED_V2_TOPK;
         pos += LRU_FUSED_V2_THREADS) {
        int32_t token = topkIndices[pos];
        if (token >= 0 &&
            token < static_cast<int32_t>(LRU_FUSED_V2_MAX_TOKEN)) {
            asc_atomic_min(tokenPos + token, static_cast<int32_t>(pos));
        }
    }
    asc_syncthreads();
    RecordV3Stage(profileOut, profileEnabled, 2);

    // Encode all old-LRU entries and concurrently elect the greatest global
    // old-LRU order for every resident token. This removes V2's O(tile^2)
    // later-lane search, which is largest in the all-hit workload.
    for (uint32_t order = thread; order < LRU_FUSED_V2_CAPACITY;
         order += LRU_FUSED_V2_THREADS) {
        int32_t slot = lruSlots[order];
        int32_t encoded = LRU_INVALID_TOKEN;
        if (slot >= 0 && slot < static_cast<int32_t>(LRU_FUSED_V2_CAPACITY)) {
            int32_t token = slotToToken[slot];
            if (token >= 0 &&
                token < static_cast<int32_t>(LRU_FUSED_V2_MAX_TOKEN) &&
                tokenPos[token] < static_cast<int32_t>(LRU_FUSED_V2_TOPK)) {
                encoded = -slot - 2;
                asc_atomic_max(tokenMark + token,
                               static_cast<int32_t>(order));
            } else {
                encoded = slot;
            }
        }
        lruSlots[order] = encoded;
    }
    asc_syncthreads();

    for (uint32_t order = thread; order < LRU_FUSED_V2_CAPACITY;
         order += LRU_FUSED_V2_THREADS) {
        int32_t encoded = lruSlots[order];
        if (encoded <= -2) {
            int32_t slot = -encoded - 2;
            int32_t token = slotToToken[slot];
            if (tokenMark[token] == static_cast<int32_t>(order)) {
                currentSlots[tokenPos[token]] = slot;
            }
        }
    }
    asc_syncthreads();
    RecordV3Stage(profileOut, profileEnabled, 3);

    int32_t evictBase = 0;
    int32_t hitBase = 0;
    for (uint32_t tile = 0; tile < LRU_FUSED_V2_CAPACITY;
         tile += LRU_FUSED_V2_THREADS) {
        uint32_t order = tile + thread;
        int32_t encoded = lruSlots[order];
        int32_t evictFlag = encoded >= 0 &&
            encoded < static_cast<int32_t>(LRU_FUSED_V2_CAPACITY);
        int32_t hitFlag = encoded <= -2;
        StableScanPair1024<true>(workspace, evictFlag, hitFlag, thread);
        int32_t evictRank = scanEvictResult[thread] - evictFlag;
        int32_t hitRank = scanHitResult[thread] - hitFlag;
        if (evictFlag != 0) {
            tokenMark[evictBase + evictRank] = encoded;
        }
        if (hitFlag != 0) {
            int32_t output = static_cast<int32_t>(LRU_FUSED_V2_MAX_TOKEN) -
                             1 - hitBase - hitRank;
            tokenMark[output] = -encoded - 2;
        }
        evictBase += scanEvictResult[LRU_FUSED_V2_THREADS - 1];
        hitBase += scanHitResult[LRU_FUSED_V2_THREADS - 1];
        asc_syncthreads();
    }
    RecordV3Stage(profileOut, profileEnabled, 4);

    int32_t localHasMiss = 0;
    for (uint32_t pos = thread; pos < LRU_FUSED_V2_TOPK;
         pos += LRU_FUSED_V2_THREADS) {
        int32_t token = topkIndices[pos];
        if (token >= 0 &&
            token < static_cast<int32_t>(LRU_FUSED_V2_MAX_TOKEN) &&
            currentSlots[pos] < 0) {
            localHasMiss = 1;
        }
    }
    int32_t hasMiss = BlockAny1024(workspace, localHasMiss, thread);

    int32_t missBase = 0;
    if (hasMiss != 0) {
        for (uint32_t tile = 0; tile < LRU_FUSED_V2_TOPK;
             tile += LRU_FUSED_V2_THREADS) {
            uint32_t pos = tile + thread;
            int32_t token = topkIndices[pos];
            int32_t missFlag = token >= 0 &&
                token < static_cast<int32_t>(LRU_FUSED_V2_MAX_TOKEN) &&
                currentSlots[pos] < 0;
            StableScanPair1024<true>(workspace, missFlag, 0, thread);
            int32_t missRank = scanEvictResult[thread] - missFlag;
            if (missFlag != 0) {
                int32_t output = missBase + missRank;
                missTokens[output] = token;
                tokenPos[output] = static_cast<int32_t>(pos);
            }
            missBase += scanEvictResult[LRU_FUSED_V2_THREADS - 1];
            asc_syncthreads();
        }
    }

    if (thread == 0) {
        control[CONTROL_EVICTABLE_COUNT] = evictBase;
        control[CONTROL_HIT_COUNT] = hitBase;
        control[CONTROL_MISS_COUNT] = missBase < evictBase ?
            missBase : evictBase;
        tokenPos[LRU_FUSED_V2_MAX_TOKEN - 2] = evictBase;
        tokenPos[LRU_FUSED_V2_MAX_TOKEN - 1] = hitBase;
    }
    asc_syncthreads();
    RecordV3Stage(profileOut, profileEnabled, 5);
}

__simt_callee__ __aicore__ inline void PublishFusedV3ScalarsDirectGm(
    __ubuf__ int32_t *workspace, __gm__ int64_t *reqId,
    __gm__ int64_t *lastReqIdOut, __gm__ int32_t *missCountOut,
    __gm__ int32_t *epochOut)
{
    if (threadIdx.x == 0) {
        __ubuf__ int32_t *control = workspace + SCAN_CONTROL_OFFSET;
        *lastReqIdOut = *reqId;
        *missCountOut = control[CONTROL_MISS_COUNT];
        *epochOut = LRU_FUSED_V2_EPOCH;
    }
}

template <bool DIRECT_GM>
__simt_callee__ __aicore__ inline void LruCompactFusedV3Body(
    __ubuf__ int32_t *workspace, __gm__ int64_t *reqId,
    __gm__ int64_t *lastReqIdOut, __gm__ int32_t *stablePrefix,
    __gm__ int32_t *slotToTokenOut, __gm__ int32_t *lruSlotsOut,
    __gm__ int32_t *currentSlotsOut, __gm__ int32_t *missCountOut,
    __gm__ int32_t *missTokensOut, __gm__ int32_t *missSlotsOut,
    __gm__ int32_t *epochOut, __gm__ uint64_t *profileOut,
    uint32_t profileEnabled)
{
    RecordV3Stage(profileOut, profileEnabled, 0);
    FusedV2ResetPrepareUb(workspace, reqId, lastReqIdOut, stablePrefix);
    RecordV3Stage(profileOut, profileEnabled, 1);
    __ubuf__ int32_t *control = workspace + SCAN_CONTROL_OFFSET;
    if (control[CONTROL_RESET_ROW] != 0) {
        FusedV2ResetFastPath<true>(workspace);
    } else {
        FusedV3NormalPlan(workspace, profileOut, profileEnabled);
        FusedV2AssignRebuildUb(workspace);
    }
    RecordV3Stage(profileOut, profileEnabled, 6);
    if (DIRECT_GM) {
        PublishFusedV2StateDirectGm(
            workspace, reqId, lastReqIdOut, slotToTokenOut, lruSlotsOut,
            currentSlotsOut, missCountOut, missTokensOut, missSlotsOut,
            epochOut);
    } else {
        PublishFusedV3ScalarsDirectGm(
            workspace, reqId, lastReqIdOut, missCountOut, epochOut);
    }
    RecordV3Stage(profileOut, profileEnabled, 7);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_FUSED_V2_THREADS) inline void
LruCompactFusedV3DirectVf(
    __ubuf__ int32_t *workspace, __gm__ int64_t *reqId,
    __gm__ int64_t *lastReqIdOut, __gm__ int32_t *stablePrefix,
    __gm__ int32_t *slotToTokenOut, __gm__ int32_t *lruSlotsOut,
    __gm__ int32_t *currentSlotsOut, __gm__ int32_t *missCountOut,
    __gm__ int32_t *missTokensOut, __gm__ int32_t *missSlotsOut,
    __gm__ int32_t *epochOut, __gm__ uint64_t *profileOut,
    uint32_t profileEnabled)
{
    LruCompactFusedV3Body<true>(
        workspace, reqId, lastReqIdOut, stablePrefix, slotToTokenOut,
        lruSlotsOut, currentSlotsOut, missCountOut, missTokensOut,
        missSlotsOut, epochOut, profileOut, profileEnabled);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_FUSED_V2_THREADS) inline void
LruCompactFusedV3Mte3Vf(
    __ubuf__ int32_t *workspace, __gm__ int64_t *reqId,
    __gm__ int64_t *lastReqIdOut, __gm__ int32_t *stablePrefix,
    __gm__ int32_t *slotToTokenOut, __gm__ int32_t *lruSlotsOut,
    __gm__ int32_t *currentSlotsOut, __gm__ int32_t *missCountOut,
    __gm__ int32_t *missTokensOut, __gm__ int32_t *missSlotsOut,
    __gm__ int32_t *epochOut, __gm__ uint64_t *profileOut,
    uint32_t profileEnabled)
{
    LruCompactFusedV3Body<false>(
        workspace, reqId, lastReqIdOut, stablePrefix, slotToTokenOut,
        lruSlotsOut, currentSlotsOut, missCountOut, missTokensOut,
        missSlotsOut, epochOut, profileOut, profileEnabled);
}

// This identity VF is intentional: official mixed-programming sequencing
// makes a SIMD-produced UB buffer a supported V_MTE3 producer. It also keeps
// the experimental path disjoint from the failed direct SIMT->MTE3 probe.
__simd_vf__ inline void StageInt32ForMte3(
    __ubuf__ int32_t *destination, __ubuf__ int32_t *source,
    uint32_t count)
{
    AscendC::Reg::RegTensor<int32_t> values;
    AscendC::Reg::MaskReg mask;
    constexpr uint32_t oneRepeat = AscendC::GetVecLen() / sizeof(int32_t);
    uint32_t remaining = count;
    for (uint32_t offset = 0; offset < count; offset += oneRepeat) {
        mask = AscendC::Reg::UpdateMask<int32_t>(remaining);
        AscendC::Reg::LoadAlign(values, source + offset);
        AscendC::Reg::StoreAlign(destination + offset, values, mask);
    }
}

__aicore__ inline void CopyGmToUb(
    __ubuf__ int32_t *destination, __gm__ int32_t *source,
    uint32_t blocks)
{
    copy_gm_to_ubuf(destination, source, 0, 1, blocks, 0, 0);
}

} // namespace

extern "C" __global__ __vector__ void OffloadLruCompactFusedMixedUbV2Kernel(
    GM_ADDR reqIds, GM_ADDR lastReqIds, GM_ADDR topkIndices,
    GM_ADDR stablePrefixLens, GM_ADDR slotToToken, GM_ADDR lruSlots,
    GM_ADDR currentSlots, GM_ADDR missCount, GM_ADDR missTokens,
    GM_ADDR missSlots, GM_ADDR epoch, int64_t row, uint32_t useWarpScan)
{
    AscendC::InitSocState();
    constexpr event_t MTE2_V_EVENT = static_cast<event_t>(0);
    extern __ubuf__ int32_t workspace[];

    auto *reqIdRow = reinterpret_cast<__gm__ int64_t *>(reqIds) + row;
    auto *lastReqIdRow = reinterpret_cast<__gm__ int64_t *>(lastReqIds) + row;
    auto *topkIndicesRow = reinterpret_cast<__gm__ int32_t *>(topkIndices) +
                           row * LRU_FUSED_V2_TOPK;
    auto *stablePrefixRow =
        reinterpret_cast<__gm__ int32_t *>(stablePrefixLens) + row;
    auto *slotToTokenRow = reinterpret_cast<__gm__ int32_t *>(slotToToken) +
                           row * LRU_FUSED_V2_CAPACITY;
    auto *lruSlotsRow = reinterpret_cast<__gm__ int32_t *>(lruSlots) +
                        row * LRU_FUSED_V2_CAPACITY;
    auto *currentSlotsRow = reinterpret_cast<__gm__ int32_t *>(currentSlots) +
                            row * LRU_FUSED_V2_TOPK;
    auto *missCountRow = reinterpret_cast<__gm__ int32_t *>(missCount) + row;
    auto *missTokensRow = reinterpret_cast<__gm__ int32_t *>(missTokens) +
                          row * LRU_FUSED_V2_TOPK;
    auto *missSlotsRow = reinterpret_cast<__gm__ int32_t *>(missSlots) +
                         row * LRU_FUSED_V2_TOPK;
    auto *epochRow = reinterpret_cast<__gm__ int32_t *>(epoch);

    // V1 copied seven arrays (88 KiB). V2 copies only true inputs (40 KiB):
    // current/miss arrays are initialized in UB, and token workspace is local.
    CopyGmToUb(workspace + TOPK_OFFSET, topkIndicesRow,
               LRU_FUSED_V2_TOPK_BLOCKS);
    CopyGmToUb(workspace + SLOT_TO_TOKEN_OFFSET, slotToTokenRow,
               LRU_FUSED_V2_CAPACITY_BLOCKS);
    CopyGmToUb(workspace + LRU_SLOTS_OFFSET, lruSlotsRow,
               LRU_FUSED_V2_CAPACITY_BLOCKS);

    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);

    if (useWarpScan != 0) {
        asc_vf_call<LruCompactFusedV2WarpVf>(
            dim3(LRU_FUSED_V2_THREADS), workspace, reqIdRow, lastReqIdRow,
            stablePrefixRow, slotToTokenRow, lruSlotsRow, currentSlotsRow,
            missCountRow, missTokensRow, missSlotsRow, epochRow);
    } else {
        asc_vf_call<LruCompactFusedV2HillisVf>(
            dim3(LRU_FUSED_V2_THREADS), workspace, reqIdRow, lastReqIdRow,
            stablePrefixRow, slotToTokenRow, lruSlotsRow, currentSlotsRow,
            missCountRow, missTokensRow, missSlotsRow, epochRow);
    }

    // NEEDS_SERVER_CONFIRMATION: Bisheng must validate both specialized VF
    // entries, 32-lane asc_shfl_up semantics, and direct-GM visibility.
}

extern "C" __global__ __vector__ void OffloadLruCompactFusedMixedUbV3Kernel(
    GM_ADDR reqIds, GM_ADDR lastReqIds, GM_ADDR topkIndices,
    GM_ADDR stablePrefixLens, GM_ADDR slotToToken, GM_ADDR lruSlots,
    GM_ADDR currentSlots, GM_ADDR missCount, GM_ADDR missTokens,
    GM_ADDR missSlots, GM_ADDR epoch, GM_ADDR profileOutput, int64_t row,
    uint32_t useMte3, uint32_t profileEnabled)
{
    AscendC::InitSocState();
    constexpr event_t MTE2_V_EVENT = static_cast<event_t>(0);
    constexpr event_t V_MTE3_EVENT = static_cast<event_t>(1);
    extern __ubuf__ int32_t workspace[];

    auto *reqIdRow = reinterpret_cast<__gm__ int64_t *>(reqIds) + row;
    auto *lastReqIdRow = reinterpret_cast<__gm__ int64_t *>(lastReqIds) + row;
    auto *topkIndicesRow = reinterpret_cast<__gm__ int32_t *>(topkIndices) +
                           row * LRU_FUSED_V2_TOPK;
    auto *stablePrefixRow =
        reinterpret_cast<__gm__ int32_t *>(stablePrefixLens) + row;
    auto *slotToTokenRow = reinterpret_cast<__gm__ int32_t *>(slotToToken) +
                           row * LRU_FUSED_V2_CAPACITY;
    auto *lruSlotsRow = reinterpret_cast<__gm__ int32_t *>(lruSlots) +
                        row * LRU_FUSED_V2_CAPACITY;
    auto *currentSlotsRow = reinterpret_cast<__gm__ int32_t *>(currentSlots) +
                            row * LRU_FUSED_V2_TOPK;
    auto *missCountRow = reinterpret_cast<__gm__ int32_t *>(missCount) + row;
    auto *missTokensRow = reinterpret_cast<__gm__ int32_t *>(missTokens) +
                          row * LRU_FUSED_V2_TOPK;
    auto *missSlotsRow = reinterpret_cast<__gm__ int32_t *>(missSlots) +
                         row * LRU_FUSED_V2_TOPK;
    auto *epochRow = reinterpret_cast<__gm__ int32_t *>(epoch);
    auto *profileRow = reinterpret_cast<__gm__ uint64_t *>(profileOutput);

    CopyGmToUb(workspace + TOPK_OFFSET, topkIndicesRow,
               LRU_FUSED_V2_TOPK_BLOCKS);
    CopyGmToUb(workspace + SLOT_TO_TOKEN_OFFSET, slotToTokenRow,
               LRU_FUSED_V2_CAPACITY_BLOCKS);
    CopyGmToUb(workspace + LRU_SLOTS_OFFSET, lruSlotsRow,
               LRU_FUSED_V2_CAPACITY_BLOCKS);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);

    if (useMte3 == 0) {
        asc_vf_call<LruCompactFusedV3DirectVf>(
            dim3(LRU_FUSED_V2_THREADS), workspace, reqIdRow, lastReqIdRow,
            stablePrefixRow, slotToTokenRow, lruSlotsRow, currentSlotsRow,
            missCountRow, missTokensRow, missSlotsRow, epochRow, profileRow,
            profileEnabled);
        return;
    }

    asc_vf_call<LruCompactFusedV3Mte3Vf>(
        dim3(LRU_FUSED_V2_THREADS), workspace, reqIdRow, lastReqIdRow,
        stablePrefixRow, slotToTokenRow, lruSlotsRow, currentSlotsRow,
        missCountRow, missTokensRow, missSlotsRow, epochRow, profileRow,
        profileEnabled);

    asc_vf_call<StageInt32ForMte3>(
        workspace + V3_STAGE_SLOT_TO_TOKEN_OFFSET,
        workspace + SLOT_TO_TOKEN_OFFSET, LRU_FUSED_V2_CAPACITY);
    asc_vf_call<StageInt32ForMte3>(
        workspace + V3_STAGE_LRU_SLOTS_OFFSET,
        workspace + LRU_SLOTS_OFFSET, LRU_FUSED_V2_CAPACITY);
    asc_vf_call<StageInt32ForMte3>(
        workspace + V3_STAGE_CURRENT_SLOTS_OFFSET,
        workspace + CURRENT_SLOTS_OFFSET, LRU_FUSED_V2_TOPK);
    asc_vf_call<StageInt32ForMte3>(
        workspace + V3_STAGE_MISS_TOKENS_OFFSET,
        workspace + MISS_TOKENS_OFFSET, LRU_FUSED_V2_TOPK);
    asc_vf_call<StageInt32ForMte3>(
        workspace + V3_STAGE_MISS_SLOTS_OFFSET,
        workspace + MISS_SLOTS_OFFSET, LRU_FUSED_V2_TOPK);

    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_EVENT);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_EVENT);
    asc_copy_ub2gm_align(
        slotToTokenRow, workspace + V3_STAGE_SLOT_TO_TOKEN_OFFSET,
        LRU_FUSED_V2_CAPACITY_BYTES);
    asc_copy_ub2gm_align(
        lruSlotsRow, workspace + V3_STAGE_LRU_SLOTS_OFFSET,
        LRU_FUSED_V2_CAPACITY_BYTES);
    asc_copy_ub2gm_align(
        currentSlotsRow, workspace + V3_STAGE_CURRENT_SLOTS_OFFSET,
        LRU_FUSED_V2_TOPK_BYTES);
    asc_copy_ub2gm_align(
        missTokensRow, workspace + V3_STAGE_MISS_TOKENS_OFFSET,
        LRU_FUSED_V2_TOPK_BYTES);
    asc_copy_ub2gm_align(
        missSlotsRow, workspace + V3_STAGE_MISS_SLOTS_OFFSET,
        LRU_FUSED_V2_TOPK_BYTES);
    AscendC::PipeBarrier<PIPE_ALL>();
}

namespace {

void LaunchFusedV2(
    uint64_t reqIds, uint64_t lastReqIds, uint64_t topkIndices,
    uint64_t stablePrefixLens, uint64_t slotToToken, uint64_t lruSlots,
    uint64_t currentSlots, uint64_t missCount, uint64_t missTokens,
    uint64_t missSlots, uint64_t tokenMarkWorkspace,
    uint64_t tokenPosWorkspace, uint64_t epochs, int64_t row,
    int64_t topk, int64_t capacity, int64_t maxToken, void *stream,
    uint32_t useWarpScan)
{
    if (row < 0 || topk != LRU_FUSED_V2_TOPK ||
        capacity != LRU_FUSED_V2_CAPACITY ||
        maxToken != LRU_FUSED_V2_MAX_TOKEN) {
        return;
    }
    // Kept in the public/Host ABI for compatibility. V2 deliberately has no
    // GM reads or writes through these two workspace addresses.
    (void)tokenMarkWorkspace;
    (void)tokenPosWorkspace;
    int64_t workspaceIndex = row % LRU_FUSED_V2_WORKSPACE_THREADS;
    auto *epochRow = reinterpret_cast<int32_t *>(epochs) + workspaceIndex;
    auto *epochBytes = reinterpret_cast<uint8_t *>(epochRow);

    OffloadLruCompactFusedMixedUbV2Kernel<<<
        1, FUSED_V2_DYNAMIC_UB_BYTES, stream>>>(
        reinterpret_cast<GM_ADDR>(reqIds),
        reinterpret_cast<GM_ADDR>(lastReqIds),
        reinterpret_cast<GM_ADDR>(topkIndices),
        reinterpret_cast<GM_ADDR>(stablePrefixLens),
        reinterpret_cast<GM_ADDR>(slotToToken),
        reinterpret_cast<GM_ADDR>(lruSlots),
        reinterpret_cast<GM_ADDR>(currentSlots),
        reinterpret_cast<GM_ADDR>(missCount),
        reinterpret_cast<GM_ADDR>(missTokens),
        reinterpret_cast<GM_ADDR>(missSlots), epochBytes, row, useWarpScan);
}

void LaunchFusedV3(
    uint64_t reqIds, uint64_t lastReqIds, uint64_t topkIndices,
    uint64_t stablePrefixLens, uint64_t slotToToken, uint64_t lruSlots,
    uint64_t currentSlots, uint64_t missCount, uint64_t missTokens,
    uint64_t missSlots, uint64_t tokenMarkWorkspace,
    uint64_t tokenPosWorkspace, uint64_t epochs, int64_t row,
    int64_t topk, int64_t capacity, int64_t maxToken, void *stream,
    uint32_t useMte3, uint32_t profileEnabled)
{
    if (row < 0 || topk != LRU_FUSED_V2_TOPK ||
        capacity != LRU_FUSED_V2_CAPACITY ||
        maxToken != LRU_FUSED_V2_MAX_TOKEN) {
        return;
    }
    (void)tokenPosWorkspace;
    int64_t workspaceIndex = row % LRU_FUSED_V2_WORKSPACE_THREADS;
    auto *epochRow = reinterpret_cast<int32_t *>(epochs) + workspaceIndex;
    auto *epochBytes = reinterpret_cast<uint8_t *>(epochRow);
    auto *profileRow = reinterpret_cast<uint64_t *>(tokenMarkWorkspace) +
                       workspaceIndex * (LRU_FUSED_V2_MAX_TOKEN / 2U);
    auto *profileBytes = reinterpret_cast<uint8_t *>(profileRow);
    uint32_t dynamicUbBytes = useMte3 != 0 ?
        FUSED_V3_MTE3_DYNAMIC_UB_BYTES : FUSED_V2_DYNAMIC_UB_BYTES;

    OffloadLruCompactFusedMixedUbV3Kernel<<<1, dynamicUbBytes, stream>>>(
        reinterpret_cast<GM_ADDR>(reqIds),
        reinterpret_cast<GM_ADDR>(lastReqIds),
        reinterpret_cast<GM_ADDR>(topkIndices),
        reinterpret_cast<GM_ADDR>(stablePrefixLens),
        reinterpret_cast<GM_ADDR>(slotToToken),
        reinterpret_cast<GM_ADDR>(lruSlots),
        reinterpret_cast<GM_ADDR>(currentSlots),
        reinterpret_cast<GM_ADDR>(missCount),
        reinterpret_cast<GM_ADDR>(missTokens),
        reinterpret_cast<GM_ADDR>(missSlots), epochBytes, profileBytes, row,
        useMte3, profileEnabled);
}

} // namespace

extern "C" void OffloadOpsLruCompactFusedMixedUbV2(
    uint64_t req_ids, uint64_t last_req_ids, uint64_t topk_indices,
    uint64_t stable_prefix_lens, uint64_t slot_to_token, uint64_t lru_slots,
    uint64_t current_slots, uint64_t miss_count, uint64_t miss_tokens,
    uint64_t miss_slots, uint64_t token_mark_workspace,
    uint64_t token_pos_workspace, uint64_t epochs, int64_t row,
    int64_t topk, int64_t capacity, int64_t max_token, void *stream)
{
    LaunchFusedV2(
        req_ids, last_req_ids, topk_indices, stable_prefix_lens,
        slot_to_token, lru_slots, current_slots, miss_count, miss_tokens,
        miss_slots, token_mark_workspace, token_pos_workspace, epochs, row,
        topk, capacity, max_token, stream, 0);
}

extern "C" void OffloadOpsLruCompactFusedMixedUbV2Warp(
    uint64_t req_ids, uint64_t last_req_ids, uint64_t topk_indices,
    uint64_t stable_prefix_lens, uint64_t slot_to_token, uint64_t lru_slots,
    uint64_t current_slots, uint64_t miss_count, uint64_t miss_tokens,
    uint64_t miss_slots, uint64_t token_mark_workspace,
    uint64_t token_pos_workspace, uint64_t epochs, int64_t row,
    int64_t topk, int64_t capacity, int64_t max_token, void *stream)
{
    LaunchFusedV2(
        req_ids, last_req_ids, topk_indices, stable_prefix_lens,
        slot_to_token, lru_slots, current_slots, miss_count, miss_tokens,
        miss_slots, token_mark_workspace, token_pos_workspace, epochs, row,
        topk, capacity, max_token, stream, 1);
}

extern "C" void OffloadOpsLruCompactFusedMixedUbV3(
    uint64_t req_ids, uint64_t last_req_ids, uint64_t topk_indices,
    uint64_t stable_prefix_lens, uint64_t slot_to_token, uint64_t lru_slots,
    uint64_t current_slots, uint64_t miss_count, uint64_t miss_tokens,
    uint64_t miss_slots, uint64_t token_mark_workspace,
    uint64_t token_pos_workspace, uint64_t epochs, int64_t row,
    int64_t topk, int64_t capacity, int64_t max_token, void *stream,
    uint32_t profile_enabled)
{
    LaunchFusedV3(
        req_ids, last_req_ids, topk_indices, stable_prefix_lens,
        slot_to_token, lru_slots, current_slots, miss_count, miss_tokens,
        miss_slots, token_mark_workspace, token_pos_workspace, epochs, row,
        topk, capacity, max_token, stream, 0, profile_enabled);
}

extern "C" void OffloadOpsLruCompactFusedMixedUbV3Mte3(
    uint64_t req_ids, uint64_t last_req_ids, uint64_t topk_indices,
    uint64_t stable_prefix_lens, uint64_t slot_to_token, uint64_t lru_slots,
    uint64_t current_slots, uint64_t miss_count, uint64_t miss_tokens,
    uint64_t miss_slots, uint64_t token_mark_workspace,
    uint64_t token_pos_workspace, uint64_t epochs, int64_t row,
    int64_t topk, int64_t capacity, int64_t max_token, void *stream,
    uint32_t profile_enabled)
{
    LaunchFusedV3(
        req_ids, last_req_ids, topk_indices, stable_prefix_lens,
        slot_to_token, lru_slots, current_slots, miss_count, miss_tokens,
        miss_slots, token_mark_workspace, token_pos_workspace, epochs, row,
        topk, capacity, max_token, stream, 1, profile_enabled);
}
