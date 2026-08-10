/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 *
 * Production-shape UB capacity/copy probe. This is not an LRU algorithm test.
 */

#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace MemFabricProbe {

constexpr uint32_t PROBE_SIMT_THREADS = 128;
constexpr uint32_t TOPK_ELEMENTS = 2048;
constexpr uint32_t CAPACITY_ELEMENTS = 4096;
constexpr uint32_t TOPK_BYTES = TOPK_ELEMENTS * sizeof(int32_t);
constexpr uint32_t CAPACITY_BYTES = CAPACITY_ELEMENTS * sizeof(int32_t);
constexpr uint32_t PROBE_UB_BYTES = 3 * TOPK_BYTES + 4 * CAPACITY_BYTES;

static_assert(PROBE_UB_BYTES == 88U * 1024U, "unexpected production UB payload");

template<AscendC::HardEvent event>
__aicore__ inline void SyncHardEvent()
{
    auto eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(eventId);
    AscendC::WaitFlag<event>(eventId);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(PROBE_SIMT_THREADS) inline void TouchProductionBuffers(
    __ubuf__ int32_t *topk, __ubuf__ int32_t *slotToToken,
    __ubuf__ int32_t *lruSlots, __ubuf__ int32_t *currentSlots,
    __ubuf__ int32_t *missTokens, __ubuf__ int32_t *tokenMark,
    __ubuf__ int32_t *tokenPos)
{
    uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t pos = index; pos < TOPK_ELEMENTS; pos += stride) {
        topk[pos] += 1;
        currentSlots[pos] += 1;
        missTokens[pos] += 1;
    }
    for (uint32_t pos = index; pos < CAPACITY_ELEMENTS; pos += stride) {
        slotToToken[pos] += 1;
        lruSlots[pos] += 1;
        tokenMark[pos] += 1;
        tokenPos[pos] += 1;
    }
}

class MixedVfUb88kProbe {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output)
    {
        auto *inputPtr = reinterpret_cast<__gm__ int32_t *>(input);
        auto *outputPtr = reinterpret_cast<__gm__ int32_t *>(output);

        SetGlobalPair(topkInput_, topkOutput_, inputPtr, outputPtr, 0, TOPK_ELEMENTS);
        SetGlobalPair(slotToTokenInput_, slotToTokenOutput_, inputPtr, outputPtr,
                      TOPK_ELEMENTS, CAPACITY_ELEMENTS);
        SetGlobalPair(lruSlotsInput_, lruSlotsOutput_, inputPtr, outputPtr,
                      TOPK_ELEMENTS + CAPACITY_ELEMENTS, CAPACITY_ELEMENTS);
        SetGlobalPair(currentSlotsInput_, currentSlotsOutput_, inputPtr, outputPtr,
                      TOPK_ELEMENTS + 2 * CAPACITY_ELEMENTS, TOPK_ELEMENTS);
        SetGlobalPair(missTokensInput_, missTokensOutput_, inputPtr, outputPtr,
                      2 * TOPK_ELEMENTS + 2 * CAPACITY_ELEMENTS, TOPK_ELEMENTS);
        SetGlobalPair(tokenMarkInput_, tokenMarkOutput_, inputPtr, outputPtr,
                      3 * TOPK_ELEMENTS + 2 * CAPACITY_ELEMENTS, CAPACITY_ELEMENTS);
        SetGlobalPair(tokenPosInput_, tokenPosOutput_, inputPtr, outputPtr,
                      3 * TOPK_ELEMENTS + 3 * CAPACITY_ELEMENTS, CAPACITY_ELEMENTS);

        // Seven single buffers. There is intentionally no TQue or double
        // buffering: the production payload itself is 88 KiB.
        pipe_.InitBuffer(topkBuf_, TOPK_BYTES);
        pipe_.InitBuffer(slotToTokenBuf_, CAPACITY_BYTES);
        pipe_.InitBuffer(lruSlotsBuf_, CAPACITY_BYTES);
        pipe_.InitBuffer(currentSlotsBuf_, TOPK_BYTES);
        pipe_.InitBuffer(missTokensBuf_, TOPK_BYTES);
        pipe_.InitBuffer(tokenMarkBuf_, CAPACITY_BYTES);
        pipe_.InitBuffer(tokenPosBuf_, CAPACITY_BYTES);
    }

    __aicore__ inline void Process()
    {
        auto topk = topkBuf_.Get<int32_t>();
        auto slotToToken = slotToTokenBuf_.Get<int32_t>();
        auto lruSlots = lruSlotsBuf_.Get<int32_t>();
        auto currentSlots = currentSlotsBuf_.Get<int32_t>();
        auto missTokens = missTokensBuf_.Get<int32_t>();
        auto tokenMark = tokenMarkBuf_.Get<int32_t>();
        auto tokenPos = tokenPosBuf_.Get<int32_t>();

        CopyIn(topk, topkInput_, TOPK_BYTES);
        CopyIn(slotToToken, slotToTokenInput_, CAPACITY_BYTES);
        CopyIn(lruSlots, lruSlotsInput_, CAPACITY_BYTES);
        CopyIn(currentSlots, currentSlotsInput_, TOPK_BYTES);
        CopyIn(missTokens, missTokensInput_, TOPK_BYTES);
        CopyIn(tokenMark, tokenMarkInput_, CAPACITY_BYTES);
        CopyIn(tokenPos, tokenPosInput_, CAPACITY_BYTES);

        SyncHardEvent<AscendC::HardEvent::MTE2_V>();
        asc_vf_call<TouchProductionBuffers>(
            dim3(PROBE_SIMT_THREADS),
            reinterpret_cast<__ubuf__ int32_t *>(topk.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t *>(slotToToken.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t *>(lruSlots.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t *>(currentSlots.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t *>(missTokens.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t *>(tokenMark.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t *>(tokenPos.GetPhyAddr()));
        SyncHardEvent<AscendC::HardEvent::V_MTE3>();

        CopyOut(topkOutput_, topk, TOPK_BYTES);
        CopyOut(slotToTokenOutput_, slotToToken, CAPACITY_BYTES);
        CopyOut(lruSlotsOutput_, lruSlots, CAPACITY_BYTES);
        CopyOut(currentSlotsOutput_, currentSlots, TOPK_BYTES);
        CopyOut(missTokensOutput_, missTokens, TOPK_BYTES);
        CopyOut(tokenMarkOutput_, tokenMark, CAPACITY_BYTES);
        CopyOut(tokenPosOutput_, tokenPos, CAPACITY_BYTES);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void SetGlobalPair(
        AscendC::GlobalTensor<int32_t> &inputTensor,
        AscendC::GlobalTensor<int32_t> &outputTensor,
        __gm__ int32_t *input, __gm__ int32_t *output,
        uint32_t offset, uint32_t count)
    {
        inputTensor.SetGlobalBuffer(input + offset, count);
        outputTensor.SetGlobalBuffer(output + offset, count);
    }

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

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> topkBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> slotToTokenBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lruSlotsBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> currentSlotsBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> missTokensBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tokenMarkBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tokenPosBuf_;
    AscendC::GlobalTensor<int32_t> topkInput_, topkOutput_;
    AscendC::GlobalTensor<int32_t> slotToTokenInput_, slotToTokenOutput_;
    AscendC::GlobalTensor<int32_t> lruSlotsInput_, lruSlotsOutput_;
    AscendC::GlobalTensor<int32_t> currentSlotsInput_, currentSlotsOutput_;
    AscendC::GlobalTensor<int32_t> missTokensInput_, missTokensOutput_;
    AscendC::GlobalTensor<int32_t> tokenMarkInput_, tokenMarkOutput_;
    AscendC::GlobalTensor<int32_t> tokenPosInput_, tokenPosOutput_;
};

} // namespace MemFabricProbe

extern "C" __global__ __vector__ void MixedVfUb88kProbeKernel(
    GM_ADDR input, GM_ADDR output)
{
    MemFabricProbe::MixedVfUb88kProbe probe;
    probe.Init(input, output);
    probe.Process();
}

extern "C" void LaunchMixedVfUb88kProbe(
    uint64_t *input, uint64_t *output, void *stream)
{
    if (input == nullptr || output == nullptr) {
        return;
    }
    MixedVfUb88kProbeKernel<<<1, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(input), reinterpret_cast<GM_ADDR>(output));
}
