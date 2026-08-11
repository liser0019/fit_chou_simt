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
constexpr uint32_t CONTROL_CURRENT_EPOCH = 0;
constexpr uint32_t CONTROL_RESET_TOKEN_INDEX = 1;
constexpr uint32_t CONTROL_EVICTABLE_COUNT = 2;
constexpr uint32_t CONTROL_HIT_COUNT = 3;
constexpr uint32_t CONTROL_MISS_COUNT = 4;
constexpr uint32_t CONTROL_ELEMENTS_ALIGNED = 8;

template <uint32_t THREADS>
struct ParallelUbLayout {
    static_assert(THREADS == 64U || THREADS == 128U || THREADS == 256U ||
                      THREADS == 512U || THREADS == 1024U,
                  "unsupported parallel Compact thread specialization");
    static constexpr uint32_t SCAN_EVICT_A_OFFSET = WORKSPACE_ELEMENTS;
    static constexpr uint32_t SCAN_EVICT_B_OFFSET =
        SCAN_EVICT_A_OFFSET + THREADS;
    static constexpr uint32_t SCAN_HIT_A_OFFSET =
        SCAN_EVICT_B_OFFSET + THREADS;
    static constexpr uint32_t SCAN_HIT_B_OFFSET =
        SCAN_HIT_A_OFFSET + THREADS;
    static constexpr uint32_t SCAN_CONTROL_OFFSET =
        SCAN_HIT_B_OFFSET + THREADS;
    // Hillis-Steele ping-pongs once per log2(THREADS) stage.
    static constexpr bool SCAN_RESULT_IN_B = THREADS == 128U || THREADS == 512U;
    static constexpr uint32_t SCAN_EVICT_RESULT_OFFSET =
        SCAN_RESULT_IN_B ? SCAN_EVICT_B_OFFSET : SCAN_EVICT_A_OFFSET;
    static constexpr uint32_t SCAN_HIT_RESULT_OFFSET =
        SCAN_RESULT_IN_B ? SCAN_HIT_B_OFFSET : SCAN_HIT_A_OFFSET;
    static constexpr uint32_t REQUIRED_SCRATCH_BYTES =
        (4U * THREADS + CONTROL_ELEMENTS_ALIGNED) * sizeof(int32_t);
    static constexpr uint32_t SCRATCH_BYTES =
        REQUIRED_SCRATCH_BYTES < 4U * 1024U ? 4U * 1024U :
                                               REQUIRED_SCRATCH_BYTES;
    static constexpr uint32_t DYNAMIC_UB_BYTES =
        LRU_MIXED_UB_PAYLOAD_BYTES + SCRATCH_BYTES;
};

static_assert(LRU_MIXED_TOPK_BYTES % 32U == 0,
              "mixed Compact Top-K transfer must be 32-byte aligned");
static_assert(LRU_MIXED_CAPACITY_BYTES % 32U == 0,
              "mixed Compact capacity transfer must be 32-byte aligned");
static_assert(LRU_MIXED_UB_PAYLOAD_BYTES == 88U * 1024U,
              "unexpected mixed Compact UB payload");
static_assert(WORKSPACE_ELEMENTS * sizeof(int32_t) == LRU_MIXED_UB_PAYLOAD_BYTES,
              "mixed Compact UB offsets do not cover the payload");
static_assert(ParallelUbLayout<64>::SCRATCH_BYTES == 4096U &&
                  ParallelUbLayout<64>::DYNAMIC_UB_BYTES == 94208U,
              "unexpected 64-lane mixed Compact UB layout");
static_assert(ParallelUbLayout<128>::SCRATCH_BYTES == 4096U &&
                  ParallelUbLayout<128>::DYNAMIC_UB_BYTES == 94208U,
              "unexpected 128-lane mixed Compact UB layout");
static_assert(ParallelUbLayout<256>::SCRATCH_BYTES == 4128U &&
                  ParallelUbLayout<256>::DYNAMIC_UB_BYTES == 94240U,
              "unexpected 256-lane mixed Compact UB layout");
static_assert(ParallelUbLayout<512>::SCRATCH_BYTES == 8224U &&
                  ParallelUbLayout<512>::DYNAMIC_UB_BYTES == 98336U,
              "unexpected 512-lane mixed Compact UB layout");
static_assert(ParallelUbLayout<1024>::SCRATCH_BYTES == 16416U &&
                  ParallelUbLayout<1024>::DYNAMIC_UB_BYTES == 106528U,
              "unexpected 1024-lane mixed Compact UB layout");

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

// Inclusive Hillis-Steele scan for two independent predicates. Callers place
// their flags in evictA/hitA before entering. Every specialization follows the
// same convergent barrier path. The layout records which ping-pong side holds
// the final inclusive values for each compile-time lane count.
template <uint32_t THREADS>
__simt_callee__ __aicore__ inline void InclusiveScanPair(
    __ubuf__ int32_t *evictA, __ubuf__ int32_t *evictB,
    __ubuf__ int32_t *hitA, __ubuf__ int32_t *hitB,
    uint32_t thread)
{
    asc_syncthreads();
    bool sourceIsA = true;
    for (uint32_t offset = 1; offset < THREADS; offset <<= 1) {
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

// Parallel V1 deliberately retains the duplicate-sensitive Top-K index build
// on thread zero. Large reset, LRU classification/stable compaction, miss
// compaction, and direct GM publication use every lane in the specialization.
template <uint32_t THREADS>
__simt_callee__ __aicore__ inline void LruCompactPlanUbParallelBody(
    __ubuf__ int32_t *workspace, __gm__ int32_t *currentSlotsOut,
    __gm__ int32_t *missCountOut, __gm__ int32_t *missTokensOut,
    __gm__ int32_t *tokenMarkOut, __gm__ int32_t *tokenPosOut,
    __gm__ int32_t *epochOut)
{
    using Layout = ParallelUbLayout<THREADS>;
    uint32_t thread = static_cast<uint32_t>(threadIdx.x);
    __ubuf__ int32_t *topkIndices = workspace + TOPK_OFFSET;
    __ubuf__ int32_t *slotToToken = workspace + SLOT_TO_TOKEN_OFFSET;
    __ubuf__ int32_t *lruSlots = workspace + LRU_SLOTS_OFFSET;
    __ubuf__ int32_t *currentSlots = workspace + CURRENT_SLOTS_OFFSET;
    __ubuf__ int32_t *missTokens = workspace + MISS_TOKENS_OFFSET;
    __ubuf__ int32_t *tokenMark = workspace + TOKEN_MARK_OFFSET;
    __ubuf__ int32_t *tokenPos = workspace + TOKEN_POS_OFFSET;
    __ubuf__ int32_t *scanEvictA = workspace + Layout::SCAN_EVICT_A_OFFSET;
    __ubuf__ int32_t *scanEvictB = workspace + Layout::SCAN_EVICT_B_OFFSET;
    __ubuf__ int32_t *scanHitA = workspace + Layout::SCAN_HIT_A_OFFSET;
    __ubuf__ int32_t *scanHitB = workspace + Layout::SCAN_HIT_B_OFFSET;
    __ubuf__ int32_t *scanEvictResult =
        workspace + Layout::SCAN_EVICT_RESULT_OFFSET;
    __ubuf__ int32_t *scanHitResult =
        workspace + Layout::SCAN_HIT_RESULT_OFFSET;
    __ubuf__ int32_t *control = workspace + Layout::SCAN_CONTROL_OFFSET;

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
        for (uint32_t token = thread; token < LRU_MIXED_MAX_TOKEN;
             token += THREADS) {
            tokenMark[token] = 0;
            tokenPos[token] = LRU_INVALID_TOKEN;
        }
    }
    asc_syncthreads();

    int32_t currentEpoch = control[CONTROL_CURRENT_EPOCH];
    if (thread == 0) {
        // Preserve first Top-K occurrence exactly; later duplicate positions
        // intentionally remain independent miss candidates.
        for (uint32_t pos = 0; pos < LRU_MIXED_TOPK; ++pos) {
            int32_t token = topkIndices[pos];
            if (token >= 0 &&
                token < static_cast<int32_t>(LRU_MIXED_MAX_TOKEN) &&
                tokenMark[token] != currentEpoch) {
                tokenMark[token] = currentEpoch;
                tokenPos[token] = static_cast<int32_t>(pos);
            }
        }
    }
    asc_syncthreads();

    // First classify every LRU entry while tokenMark still contains the Top-K
    // membership epoch. Tiles execute in old-LRU order. Within a tile only the
    // last matching resident writes currentSlots; later tiles deterministically
    // overwrite earlier ones, reproducing the serial last-resident winner.
    for (uint32_t tile = 0; tile < LRU_MIXED_CAPACITY;
         tile += THREADS) {
        uint32_t order = tile + thread;
        int32_t slot = lruSlots[order];
        int32_t encoded = LRU_INVALID_TOKEN;
        if (slot >= 0 && slot < static_cast<int32_t>(LRU_MIXED_CAPACITY)) {
            int32_t token = slotToToken[slot];
            if (token >= 0 &&
                token < static_cast<int32_t>(LRU_MIXED_MAX_TOKEN) &&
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
            for (uint32_t later = thread + 1;
                 later < THREADS; ++later) {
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
                int32_t pos = tokenPos[token];
                currentSlots[pos] = slot;
                currentSlotsOut[pos] = slot;
            }
        }
        asc_syncthreads();
    }

    // With all hit predicates encoded, tokenMark can now be reused for the
    // stable evictable/front and hit/reverse-tail lists.
    for (uint32_t tile = 0; tile < LRU_MIXED_CAPACITY;
         tile += THREADS) {
        uint32_t order = tile + thread;
        int32_t encoded = lruSlots[order];
        int32_t evictFlag =
            encoded >= 0 && encoded < static_cast<int32_t>(LRU_MIXED_CAPACITY);
        int32_t hitFlag = encoded <= -2;
        scanEvictA[thread] = evictFlag;
        scanHitA[thread] = hitFlag;
        InclusiveScanPair<THREADS>(scanEvictA, scanEvictB, scanHitA, scanHitB,
                                   thread);

        int32_t evictBase = control[CONTROL_EVICTABLE_COUNT];
        int32_t hitBase = control[CONTROL_HIT_COUNT];
        int32_t evictRank = scanEvictResult[thread] - evictFlag;
        int32_t hitRank = scanHitResult[thread] - hitFlag;
        if (evictFlag != 0) {
            int32_t output = evictBase + evictRank;
            tokenMark[output] = encoded;
            tokenMarkOut[output] = encoded;
        }
        if (hitFlag != 0) {
            int32_t slot = -encoded - 2;
            int32_t output = LRU_MIXED_MAX_TOKEN - 1 - hitBase - hitRank;
            tokenMark[output] = slot;
            tokenMarkOut[output] = slot;
        }
        if (thread == 0) {
            control[CONTROL_EVICTABLE_COUNT] =
                evictBase + scanEvictResult[THREADS - 1];
            control[CONTROL_HIT_COUNT] =
                hitBase + scanHitResult[THREADS - 1];
        }
        asc_syncthreads();
    }

    // A one-predicate stable scan reuses the pair scratch with zero hit flags.
    for (uint32_t tile = 0; tile < LRU_MIXED_TOPK;
         tile += THREADS) {
        uint32_t pos = tile + thread;
        int32_t token = topkIndices[pos];
        int32_t missFlag =
            token >= 0 && token < static_cast<int32_t>(LRU_MIXED_MAX_TOKEN) &&
            currentSlots[pos] < 0;
        scanEvictA[thread] = missFlag;
        scanHitA[thread] = 0;
        InclusiveScanPair<THREADS>(scanEvictA, scanEvictB, scanHitA, scanHitB,
                                   thread);

        int32_t missBase = control[CONTROL_MISS_COUNT];
        int32_t missRank = scanEvictResult[thread] - missFlag;
        if (missFlag != 0) {
            int32_t output = missBase + missRank;
            missTokens[output] = token;
            tokenPos[output] = static_cast<int32_t>(pos);
            missTokensOut[output] = token;
            tokenPosOut[output] = static_cast<int32_t>(pos);
        }
        if (thread == 0) {
            control[CONTROL_MISS_COUNT] =
                missBase + scanEvictResult[THREADS - 1];
        }
        asc_syncthreads();
    }

    if (thread == 0) {
        int32_t evictableCount = control[CONTROL_EVICTABLE_COUNT];
        int32_t hitCount = control[CONTROL_HIT_COUNT];
        int32_t localMissCount = control[CONTROL_MISS_COUNT];
        int32_t assignCount =
            localMissCount < evictableCount ? localMissCount : evictableCount;
        control[CONTROL_MISS_COUNT] = assignCount;
        tokenPos[LRU_MIXED_MAX_TOKEN - 2] = evictableCount;
        tokenPos[LRU_MIXED_MAX_TOKEN - 1] = hitCount;
        tokenPosOut[LRU_MIXED_MAX_TOKEN - 2] = evictableCount;
        tokenPosOut[LRU_MIXED_MAX_TOKEN - 1] = hitCount;
        *missCountOut = control[CONTROL_MISS_COUNT];
        *epochOut = currentEpoch;
    }
}

#define DEFINE_LRU_COMPACT_PARALLEL_VF(NAME, THREADS)                               \
    __simt_vf__ __aicore__ LAUNCH_BOUND(THREADS) inline void NAME(                 \
        __ubuf__ int32_t *workspace, __gm__ int32_t *currentSlotsOut,              \
        __gm__ int32_t *missCountOut, __gm__ int32_t *missTokensOut,               \
        __gm__ int32_t *tokenMarkOut, __gm__ int32_t *tokenPosOut,                 \
        __gm__ int32_t *epochOut)                                                   \
    {                                                                                \
        LruCompactPlanUbParallelBody<THREADS>(                                       \
            workspace, currentSlotsOut, missCountOut, missTokensOut,                \
            tokenMarkOut, tokenPosOut, epochOut);                                    \
    }

DEFINE_LRU_COMPACT_PARALLEL_VF(LruCompactPlanUbParallelVf64, 64)
DEFINE_LRU_COMPACT_PARALLEL_VF(LruCompactPlanUbParallelVf128, 128)
DEFINE_LRU_COMPACT_PARALLEL_VF(LruCompactPlanUbParallelVf256, 256)
DEFINE_LRU_COMPACT_PARALLEL_VF(LruCompactPlanUbParallelVf512, 512)
DEFINE_LRU_COMPACT_PARALLEL_VF(LruCompactPlanUbParallelVf1024, 1024)

#undef DEFINE_LRU_COMPACT_PARALLEL_VF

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

extern "C" __global__ __vector__ void OffloadLruCompactPlanMixedUbParallelKernel(
    GM_ADDR topkIndices, GM_ADDR slotToToken, GM_ADDR lruSlots,
    GM_ADDR currentSlots, GM_ADDR missCount, GM_ADDR missTokens,
    GM_ADDR tokenMark, GM_ADDR tokenPos, GM_ADDR epoch, int64_t row,
    uint32_t parallelThreads)
{
    AscendC::InitSocState();
    constexpr event_t MTE2_V_EVENT = static_cast<event_t>(0);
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

    switch (parallelThreads) {
        case 64:
            asc_vf_call<LruCompactPlanUbParallelVf64>(
                dim3(64), workspace, currentSlotsRow, missCountRow,
                missTokensRow, tokenMarkRow, tokenPosRow, epochRow);
            break;
        case 128:
            asc_vf_call<LruCompactPlanUbParallelVf128>(
                dim3(128), workspace, currentSlotsRow, missCountRow,
                missTokensRow, tokenMarkRow, tokenPosRow, epochRow);
            break;
        case 256:
            asc_vf_call<LruCompactPlanUbParallelVf256>(
                dim3(256), workspace, currentSlotsRow, missCountRow,
                missTokensRow, tokenMarkRow, tokenPosRow, epochRow);
            break;
        case 512:
            asc_vf_call<LruCompactPlanUbParallelVf512>(
                dim3(512), workspace, currentSlotsRow, missCountRow,
                missTokensRow, tokenMarkRow, tokenPosRow, epochRow);
            break;
        case 1024:
            asc_vf_call<LruCompactPlanUbParallelVf1024>(
                dim3(1024), workspace, currentSlotsRow, missCountRow,
                missTokensRow, tokenMarkRow, tokenPosRow, epochRow);
            break;
        default:
            break;
    }

    // NEEDS_SERVER_CONFIRMATION: validate every specialized barrier contract and
    // visibility of the final coalesced direct-GM stores to same-stream
    // pure-SIMT Assign/Rebuild on CANN 9.1/dav-c310.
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

extern "C" void OffloadOpsLruCompactPlanMixedUbParallel(
    uint64_t topk_indices, uint64_t slot_to_token, uint64_t lru_slots,
    uint64_t current_slots, uint64_t miss_count, uint64_t miss_tokens,
    uint64_t token_mark_workspace, uint64_t token_pos_workspace,
    uint64_t epochs, int64_t row, int64_t topk, int64_t capacity,
    int64_t max_token, int32_t parallel_threads, void *stream)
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
    auto *markBytes = reinterpret_cast<uint8_t *>(markRow);
    auto *posBytes = reinterpret_cast<uint8_t *>(posRow);
    auto *epochBytes = reinterpret_cast<uint8_t *>(epoch);

    uint32_t dynamicUbBytes = 0;
    switch (parallel_threads) {
        case 64:
            dynamicUbBytes = ParallelUbLayout<64>::DYNAMIC_UB_BYTES;
            break;
        case 128:
            dynamicUbBytes = ParallelUbLayout<128>::DYNAMIC_UB_BYTES;
            break;
        case 256:
            dynamicUbBytes = ParallelUbLayout<256>::DYNAMIC_UB_BYTES;
            break;
        case 512:
            dynamicUbBytes = ParallelUbLayout<512>::DYNAMIC_UB_BYTES;
            break;
        case 1024:
            dynamicUbBytes = ParallelUbLayout<1024>::DYNAMIC_UB_BYTES;
            break;
        default:
            return;
    }

    OffloadLruCompactPlanMixedUbParallelKernel<<<
        1, dynamicUbBytes, stream>>>(
        reinterpret_cast<GM_ADDR>(topk_indices),
        reinterpret_cast<GM_ADDR>(slot_to_token),
        reinterpret_cast<GM_ADDR>(lru_slots),
        reinterpret_cast<GM_ADDR>(current_slots),
        reinterpret_cast<GM_ADDR>(miss_count),
        reinterpret_cast<GM_ADDR>(miss_tokens),
        markBytes, posBytes, epochBytes, row,
        static_cast<uint32_t>(parallel_threads));
}
