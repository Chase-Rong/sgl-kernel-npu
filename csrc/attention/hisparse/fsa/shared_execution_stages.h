#pragma once
#include "kernel_operator.h"
#if __CCE_AICORE__ == 310
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "shared_execution_adapter_kernel.h"
#endif

using namespace AscendC;

namespace SharedExecutionStages {
// Caller owns pipe lifetime and all inter-stage drains, barriers, and resets.
__aicore__ inline void Complete(TPipe &pipe, GM_ADDR owners, GM_ADDR identity, GM_ADDR completion, GM_ADDR status,
                                GM_ADDR ready, GM_ADDR counts, GM_ADDR active, GM_ADDR terminal, GM_ADDR serial,
                                GM_ADDR currentSerial, GM_ADDR inflight, GM_ADDR payload, GM_ADDR reusable,
                                GM_ADDR error, GM_ADDR success, uint32_t batches, uint32_t requests, uint32_t width,
                                uint32_t capacity)
{
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIV {
        TBuf<TPosition::VECCALC> scratchBuffer;
        pipe.InitBuffer(scratchBuffer, 256 * sizeof(uint32_t));
        auto scratch = scratchBuffer.Get<uint32_t>();
        for (uint32_t request = GetBlockIdx(); request < requests; request += GetBlockNum() * 2) {
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<SharedExecutionAdapter::Complete>(
                dim3(256), (__gm__ const int64_t *)owners, (__gm__ const int64_t *)identity,
                (__gm__ const int64_t *)completion, (__gm__ const int32_t *)status, (__gm__ const int32_t *)ready,
                (__gm__ const int32_t *)counts, (__gm__ const bool *)active, (__gm__ const bool *)terminal,
                (__gm__ const int64_t *)serial, (__gm__ const int64_t *)currentSerial, (__gm__ const int32_t *)inflight,
                (__gm__ bool *)payload, (__gm__ bool *)reusable, (__gm__ int32_t *)error, (__gm__ bool *)success,
                (__ubuf__ uint32_t *)scratch.GetPhyAddr(), request, batches, requests, width, capacity);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
        }
    }
#endif
}
}  // namespace SharedExecutionStages
