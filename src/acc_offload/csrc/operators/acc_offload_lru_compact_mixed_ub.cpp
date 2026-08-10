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

static_assert(LRU_MIXED_UB_PAYLOAD_BYTES == 88U * 1024U,
              "unexpected mixed Compact UB payload");
static_assert(WORKSPACE_ELEMENTS * sizeof(int32_t) == LRU_MIXED_UB_PAYLOAD_BYTES,
              "mixed Compact UB offsets do not cover the payload");

template<AscendC::HardEvent event>
__aicore__ inline void SyncHardEvent()
{
    auto eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(eventId);
    AscendC::WaitFlag<event>(eventId);
}

// Keep the production Plan's exact ordering and duplicate semantics. Only
// logical thread zero executes; launching 128 lanes deliberately does not turn
// this first experiment into a parallel LRU algorithm.
__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_MIXED_SIMT_THREADS) inline void LruCompactPlanUbVf(
    __ubuf__ int32_t *workspace, __gm__ int32_t *missCount,
    __gm__ int32_t *epoch)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    // One VF-visible UB base avoids passing physical addresses from separate
    // TBuf allocations. Offsets are int32 elements and all begin on 8/16 KiB
    // boundaries, hence also satisfy 32-byte alignment.
    __ubuf__ int32_t *topkIndices = workspace + TOPK_OFFSET;
    __ubuf__ int32_t *slotToToken = workspace + SLOT_TO_TOKEN_OFFSET;
    __ubuf__ int32_t *lruSlots = workspace + LRU_SLOTS_OFFSET;
    __ubuf__ int32_t *currentSlots = workspace + CURRENT_SLOTS_OFFSET;
    __ubuf__ int32_t *missTokens = workspace + MISS_TOKENS_OFFSET;
    __ubuf__ int32_t *tokenMark = workspace + TOKEN_MARK_OFFSET;
    __ubuf__ int32_t *tokenPos = workspace + TOKEN_POS_OFFSET;

    int32_t previousEpoch = *epoch;
    int32_t currentEpoch = -2;
    if (previousEpoch >= -1 || previousEpoch <= 1 - LRU_EPOCH_RESET_THRESHOLD) {
        for (uint32_t token = 0; token < LRU_MIXED_MAX_TOKEN; ++token) {
            tokenMark[token] = 0;
            tokenPos[token] = LRU_INVALID_TOKEN;
        }
    } else {
        currentEpoch = previousEpoch - 1;
    }
    *epoch = currentEpoch;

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
            tokenMark[LRU_MIXED_MAX_TOKEN - 1 - hitCount] = slot;
            ++hitCount;
        } else if (encoded >= 0 && encoded < static_cast<int32_t>(LRU_MIXED_CAPACITY)) {
            tokenMark[evictableCount] = encoded;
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
            ++localMissCount;
        }
    }

    int32_t assignCount = localMissCount < evictableCount ? localMissCount : evictableCount;
    *missCount = assignCount;
    tokenPos[LRU_MIXED_MAX_TOKEN - 2] = evictableCount;
    tokenPos[LRU_MIXED_MAX_TOKEN - 1] = hitCount;
}

class LruCompactMixedUbKernel {
public:
    __aicore__ inline void Init(
        GM_ADDR topkIndices, GM_ADDR slotToToken, GM_ADDR lruSlots,
        GM_ADDR currentSlots, GM_ADDR missCount, GM_ADDR missTokens,
        GM_ADDR tokenMark, GM_ADDR tokenPos, GM_ADDR epoch, int64_t row,
        AscendC::TPipe *pipe)
    {
        pipe_ = pipe;
        topkIndicesGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(topkIndices) + row * LRU_MIXED_TOPK,
            LRU_MIXED_TOPK);
        slotToTokenGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(slotToToken) + row * LRU_MIXED_CAPACITY,
            LRU_MIXED_CAPACITY);
        lruSlotsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(lruSlots) + row * LRU_MIXED_CAPACITY,
            LRU_MIXED_CAPACITY);
        currentSlotsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(currentSlots) + row * LRU_MIXED_TOPK,
            LRU_MIXED_TOPK);
        missTokensGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(missTokens) + row * LRU_MIXED_TOPK,
            LRU_MIXED_TOPK);
        missCountGm_ = reinterpret_cast<__gm__ int32_t *>(missCount) + row;
        tokenMarkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tokenMark),
                                     LRU_MIXED_MAX_TOKEN);
        tokenPosGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tokenPos),
                                    LRU_MIXED_MAX_TOKEN);
        epochGm_ = reinterpret_cast<__gm__ int32_t *>(epoch);

        // One contiguous 88 KiB buffer. No TQue or double buffering is used.
        // Actual A5 compiler resource acceptance remains
        // NEEDS_SERVER_CONFIRMATION because 256 KiB is a hardware total, not
        // a promise that all of it is available to LocalTensor payloads.
        pipe_->InitBuffer(workspaceBuf_, LRU_MIXED_UB_PAYLOAD_BYTES);
    }

    __aicore__ inline void Process()
    {
        auto workspace = workspaceBuf_.Get<int32_t>();
        auto topk = workspace[TOPK_OFFSET];
        auto slotToToken = workspace[SLOT_TO_TOKEN_OFFSET];
        auto lruSlots = workspace[LRU_SLOTS_OFFSET];
        auto currentSlots = workspace[CURRENT_SLOTS_OFFSET];
        auto missTokens = workspace[MISS_TOKENS_OFFSET];
        auto tokenMark = workspace[TOKEN_MARK_OFFSET];
        auto tokenPos = workspace[TOKEN_POS_OFFSET];

        CopyIn(topk, topkIndicesGm_, LRU_MIXED_TOPK_BYTES);
        CopyIn(slotToToken, slotToTokenGm_, LRU_MIXED_CAPACITY_BYTES);
        CopyIn(lruSlots, lruSlotsGm_, LRU_MIXED_CAPACITY_BYTES);
        CopyIn(currentSlots, currentSlotsGm_, LRU_MIXED_TOPK_BYTES);
        CopyIn(missTokens, missTokensGm_, LRU_MIXED_TOPK_BYTES);
        CopyIn(tokenMark, tokenMarkGm_, LRU_MIXED_CAPACITY_BYTES);
        CopyIn(tokenPos, tokenPosGm_, LRU_MIXED_CAPACITY_BYTES);

        // Server-validated Probe C ordering. DataSyncBarrier<UB> alone was
        // insufficient for MTE2-produced data consumed by a SIMT VF.
        SyncHardEvent<AscendC::HardEvent::MTE2_V>();
        asc_vf_call<LruCompactPlanUbVf>(
            dim3(LRU_MIXED_SIMT_THREADS),
            reinterpret_cast<__ubuf__ int32_t *>(workspace.GetPhyAddr()),
            missCountGm_, epochGm_);

        SyncHardEvent<AscendC::HardEvent::V_MTE3>();
        CopyOut(lruSlotsGm_, lruSlots, LRU_MIXED_CAPACITY_BYTES);
        CopyOut(currentSlotsGm_, currentSlots, LRU_MIXED_TOPK_BYTES);
        CopyOut(missTokensGm_, missTokens, LRU_MIXED_TOPK_BYTES);
        CopyOut(tokenMarkGm_, tokenMark, LRU_MIXED_CAPACITY_BYTES);
        CopyOut(tokenPosGm_, tokenPos, LRU_MIXED_CAPACITY_BYTES);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void CopyIn(
        AscendC::LocalTensor<int32_t> local,
        AscendC::GlobalTensor<int32_t> global, uint32_t bytes)
    {
        AscendC::DataCopyExtParams params{1, bytes, 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(local, global, params, pad);
    }

    __aicore__ inline void CopyOut(
        AscendC::GlobalTensor<int32_t> global,
        AscendC::LocalTensor<int32_t> local, uint32_t bytes)
    {
        AscendC::DataCopyExtParams params{1, bytes, 0, 0, 0};
        AscendC::DataCopyPad(global, local, params);
    }

    AscendC::TPipe *pipe_ = nullptr;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workspaceBuf_;
    AscendC::GlobalTensor<int32_t> topkIndicesGm_;
    AscendC::GlobalTensor<int32_t> slotToTokenGm_;
    AscendC::GlobalTensor<int32_t> lruSlotsGm_;
    AscendC::GlobalTensor<int32_t> currentSlotsGm_;
    AscendC::GlobalTensor<int32_t> missTokensGm_;
    AscendC::GlobalTensor<int32_t> tokenMarkGm_;
    AscendC::GlobalTensor<int32_t> tokenPosGm_;
    __gm__ int32_t *missCountGm_ = nullptr;
    __gm__ int32_t *epochGm_ = nullptr;
};

} // namespace

extern "C" __global__ __vector__ void OffloadLruCompactPlanMixedUbKernel(
    GM_ADDR topkIndices, GM_ADDR slotToToken, GM_ADDR lruSlots,
    GM_ADDR currentSlots, GM_ADDR missCount, GM_ADDR missTokens,
    GM_ADDR tokenMark, GM_ADDR tokenPos, GM_ADDR epoch, int64_t row)
{
    AscendC::TPipe pipe;
    LruCompactMixedUbKernel kernel;
    kernel.Init(topkIndices, slotToToken, lruSlots, currentSlots, missCount,
                missTokens, tokenMark, tokenPos, epoch, row, &pipe);
    kernel.Process();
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

    OffloadLruCompactPlanMixedUbKernel<<<1, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(topk_indices),
        reinterpret_cast<GM_ADDR>(slot_to_token),
        reinterpret_cast<GM_ADDR>(lru_slots),
        reinterpret_cast<GM_ADDR>(current_slots),
        reinterpret_cast<GM_ADDR>(miss_count),
        reinterpret_cast<GM_ADDR>(miss_tokens),
        reinterpret_cast<GM_ADDR>(markRow),
        reinterpret_cast<GM_ADDR>(posRow),
        reinterpret_cast<GM_ADDR>(epoch), row);
}
