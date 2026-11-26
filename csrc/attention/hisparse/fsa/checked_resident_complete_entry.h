#pragma once
#include "fsa_finish_request_kernel.h"

#if __CCE_AICORE__ == 310
namespace CheckedResidentComplete {
__simt_vf__ __launch_bounds__(256) void Prepare(__gm__ const bool *active, __gm__ const int8_t *release,
                                                __gm__ int32_t *aggregate, __gm__ const int64_t *owners,
                                                __gm__ const int32_t *counts, __gm__ const int32_t *status,
                                                __gm__ bool *success, __gm__ int32_t *error,
                                                __ubuf__ uint32_t *selected, uint32_t first, uint32_t stride,
                                                uint32_t requests, uint32_t rows, uint32_t topk, uint32_t capacity)
{
    for (uint32_t index = threadIdx.x; first + index * stride < requests; index += blockDim.x) {
        const uint32_t request = first + index * stride;
        const bool retain = active[request] || release[request] == ResidentLifecycle::kPending;
        selected[index] = retain;
        if (retain) continue;
        success[request] = false;
        bool invalidCount = false, statusError = false;
        for (uint32_t row = 0; row < rows; ++row) {
            statusError |= status[row] != 0;
            if (counts != nullptr && owners[row] == request)
                invalidCount |= counts[row] < 0 || counts[row] > static_cast<int32_t>(topk) ||
                                counts[row] > static_cast<int32_t>(capacity);
        }
        if (statusError) asc_atomic_max(error, int32_t{8});
        const int32_t remaining = asc_atomic_add(aggregate + request, int32_t{0});
        if (invalidCount || remaining < 0) asc_atomic_max(error, int32_t{2});
    }
    asc_threadfence();
}
}  // namespace CheckedResidentComplete
#endif

extern "C" __global__ __aicore__ void shared_checked_resident_complete(
    GM_ADDR active, GM_ADDR generation, GM_ADDR epoch, GM_ADDR version, GM_ADDR serial, GM_ADDR terminal,
    GM_ADDR owners, GM_ADDR keys, GM_ADDR slots, GM_ADDR cacheable, GM_ADDR identity, GM_ADDR allocated,
    GM_ADDR payload, GM_ADDR reusable, GM_ADDR currentGeneration, GM_ADDR currentEpoch, GM_ADDR currentVersion,
    GM_ADDR release, GM_ADDR blocked, GM_ADDR inflight, GM_ADDR currentSerial, GM_ADDR aggregate, GM_ADDR success,
    GM_ADDR checkedEpoch, GM_ADDR error, GM_ADDR counts, uint32_t rows, uint32_t topk, uint32_t requests,
    uint32_t capacity, uint32_t layers, uint32_t layer, uint32_t checkEpoch, GM_ADDR directoryEntries,
    GM_ADDR directoryControl, uint32_t directoryWidth, GM_ADDR adapterOwners, GM_ADDR expected, GM_ADDR completion,
    GM_ADDR status, GM_ADDR ready, GM_ADDR selectedCounts, GM_ADDR finishOutput, GM_ADDR finishRows,
    GM_ADDR finishOwners, uint32_t finishTokens, uint32_t queryHeads)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIV {
        if (GetBlockIdx() >= requests) return;
        TPipe pipe;
        TBuf<TPosition::VECCALC> scratchBuffer, selectedBuffer;
        pipe.InitBuffer(scratchBuffer, (capacity < 128 ? 256 : 2 * capacity) * sizeof(uint32_t));
        const uint32_t requestStride = GetBlockNum() * 2;
        const bool pruneRequests = requests > requestStride;
        auto scratch = scratchBuffer.Get<uint32_t>();
        LocalTensor<uint32_t> selected;
        const uint64_t bankOffset = static_cast<uint64_t>(layer) * (static_cast<uint64_t>(requests) * capacity + 1);
        if (pruneRequests) {
            const uint32_t requestSlots = (requests + requestStride - 1) / requestStride;
            pipe.InitBuffer(selectedBuffer, ((requestSlots + 7) / 8) * 32);
            selected = selectedBuffer.Get<uint32_t>();
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<CheckedResidentComplete::Prepare>(
                dim3(256), (__gm__ const bool *)active, (__gm__ const int8_t *)release, (__gm__ int32_t *)aggregate,
                (__gm__ const int64_t *)owners, (__gm__ const int32_t *)counts, (__gm__ const int32_t *)status,
                (__gm__ bool *)success, (__gm__ int32_t *)error, (__ubuf__ uint32_t *)selected.GetPhyAddr(),
                GetBlockIdx(), requestStride, requests, rows, topk, capacity);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
        }
        for (uint32_t request = GetBlockIdx(); request < requests; request += GetBlockNum() * 2) {
            if (finishOutput != nullptr) {
                SetFlag<HardEvent::S_V>(EVENT_ID7);
                WaitFlag<HardEvent::S_V>(EVENT_ID7);
                asc_vf_call<FsaFinishRequest::Finish>(
                    dim3(256), (__gm__ uint16_t *)finishOutput, (__gm__ const int32_t *)finishRows,
                    (__gm__ const int64_t *)adapterOwners, (__gm__ const int64_t *)finishOwners,
                    (__gm__ const int64_t *)expected, (__gm__ const int32_t *)status, (__gm__ int64_t *)completion,
                    request, requests, rows, finishTokens, queryHeads);
                SetFlag<HardEvent::V_S>(EVENT_ID7);
                WaitFlag<HardEvent::V_S>(EVENT_ID7);
            }
            if (pruneRequests && selected.GetValue((request - GetBlockIdx()) / requestStride) == 0) continue;
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<SharedExecutionAdapter::Complete>(
                dim3(256), (__gm__ const int64_t *)adapterOwners, (__gm__ const int64_t *)expected,
                (__gm__ const int64_t *)completion, (__gm__ const int32_t *)status, (__gm__ const int32_t *)ready,
                (__gm__ const int32_t *)selectedCounts, (__gm__ const bool *)active, (__gm__ const bool *)terminal,
                (__gm__ const int64_t *)serial, (__gm__ const int64_t *)currentSerial, (__gm__ const int32_t *)inflight,
                (__gm__ bool *)payload + bankOffset, (__gm__ bool *)reusable + bankOffset, (__gm__ int32_t *)error,
                (__gm__ bool *)success, (__ubuf__ uint32_t *)scratch.GetPhyAddr(), request, rows, requests, topk,
                capacity);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<ResidentLifecycle::Complete>(
                dim3(256), (__gm__ const bool *)active, (__gm__ const int64_t *)generation,
                (__gm__ const int64_t *)epoch, (__gm__ const int64_t *)version, (__gm__ const int64_t *)serial,
                (__gm__ bool *)terminal, (__gm__ const int64_t *)owners, (__gm__ const int64_t *)keys,
                (__gm__ const int64_t *)slots, (__gm__ const bool *)cacheable, (__gm__ int64_t *)identity,
                (__gm__ bool *)allocated, (__gm__ bool *)payload, (__gm__ bool *)reusable,
                (__gm__ const int64_t *)currentGeneration, (__gm__ const int64_t *)currentEpoch,
                (__gm__ const int64_t *)currentVersion, (__gm__ int8_t *)release, (__gm__ const bool *)blocked,
                (__gm__ int32_t *)inflight, (__gm__ const int64_t *)currentSerial, (__gm__ int32_t *)aggregate,
                (__gm__ const bool *)success, (__gm__ const int64_t *)checkedEpoch, (__gm__ int32_t *)error,
                (__ubuf__ uint32_t *)scratch.GetPhyAddr(), request, rows, topk, requests, capacity, layers, layer,
                checkEpoch, (__gm__ const int32_t *)counts, true, (__gm__ int32_t *)directoryEntries,
                (__gm__ int64_t *)directoryControl, directoryWidth);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
        }
    }
#endif
}
