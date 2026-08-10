/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 *
 * Minimal Ascend950 SIMD+SIMT mixed-programming probe.
 * This file is deliberately independent of the production offload operators.
 */

#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace MemFabricProbe {

constexpr uint32_t PROBE_SIMT_THREADS = 128;
constexpr uint32_t PROBE_MAX_ELEMENTS = 256;
constexpr uint32_t PROBE_UB_BYTES = PROBE_MAX_ELEMENTS * sizeof(int32_t);

// Match the declaration used by CANN arch35 built-in operators such as erfinv
// and avg_pool_3d. The callee may only receive scalar, __gm__, and __ubuf__
// arguments.
__simt_vf__ __aicore__ LAUNCH_BOUND(PROBE_SIMT_THREADS) inline void MixedVfAddOne(
    __ubuf__ int32_t *data, uint32_t count)
{
    for (uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
         index < count; index += gridDim.x * blockDim.x) {
        data[index] += 1;
    }
}

template<AscendC::HardEvent event>
__aicore__ inline void SyncHardEvent()
{
    auto eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(eventId);
    AscendC::WaitFlag<event>(eventId);
}

class MixedVfUbProbe {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, uint32_t count)
    {
        count_ = count;
        inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(input), count_);
        outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(output), count_);
        pipe_.InitBuffer(dataBuf_, PROBE_UB_BYTES);
    }

    __aicore__ inline void Process()
    {
        AscendC::LocalTensor<int32_t> data = dataBuf_.Get<int32_t>();
        AscendC::DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(count_ * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};

        AscendC::DataCopyPad(data, inputGm_, copyParams, padParams);

        // A DataSyncBarrier<UB> alone produced stale reads on the target A5.
        // The MTE2_V event is the server-validated producer/consumer edge.
        SyncHardEvent<AscendC::HardEvent::MTE2_V>();
        asc_vf_call<MixedVfAddOne>(
            dim3(PROBE_SIMT_THREADS),
            reinterpret_cast<__ubuf__ int32_t *>(data.GetPhyAddr()),
            count_);

        // Likewise, explicitly order VF writes before the MTE3 consumer.
        SyncHardEvent<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopyPad(outputGm_, data, copyParams);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dataBuf_;
    AscendC::GlobalTensor<int32_t> inputGm_;
    AscendC::GlobalTensor<int32_t> outputGm_;
    uint32_t count_ = 0;
};

} // namespace MemFabricProbe

extern "C" __global__ __vector__ void MixedVfUbProbeKernel(
    GM_ADDR input, GM_ADDR output, uint32_t count)
{
    MemFabricProbe::MixedVfUbProbe probe;
    probe.Init(input, output, count);
    probe.Process();
}

// Host-callable launch stub emitted in the same mixed translation unit. This
// is an AIV outer launch containing an asc_vf_call, not a pure-SIMT global
// kernel and not an AIV/SIMT object-library mixture.
extern "C" void LaunchMixedVfUbProbe(
    uint64_t *input, uint64_t *output, uint32_t count, void *stream)
{
    if (input == nullptr || output == nullptr || count == 0 ||
        count > MemFabricProbe::PROBE_MAX_ELEMENTS) {
        return;
    }

    auto inputBytes = reinterpret_cast<uint8_t *>(input);
    auto outputBytes = reinterpret_cast<uint8_t *>(output);
    MixedVfUbProbeKernel<<<1, nullptr, stream>>>(inputBytes, outputBytes, count);
}
