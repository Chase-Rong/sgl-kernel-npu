#include "control_runtime.h"
#pragma once

extern "C" __global__ __aicore__ void shared_adapter_complete(
    GM_ADDR owners, GM_ADDR identity, GM_ADDR completion, GM_ADDR status,
    GM_ADDR ready, GM_ADDR counts, GM_ADDR active, GM_ADDR terminal,
    GM_ADDR serial, GM_ADDR currentSerial, GM_ADDR inflight, GM_ADDR payload,
    GM_ADDR reusable, GM_ADDR error, GM_ADDR success, uint32_t batches,
    uint32_t requests, uint32_t width, uint32_t capacity) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FsaA3Control::Invocation a3Invocation(owners);
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
    if (FsaA3Control::IsExecutor()) {
        TPipe pipe;
        TBuf<TPosition::VECCALC> scratchBuffer;
        pipe.InitBuffer(scratchBuffer, 256 * sizeof(uint32_t));
        auto scratch = scratchBuffer.Get<uint32_t>();
        for (uint32_t request = 0; request < requests; request += 1U) {
            FsaA3Control::Fence();
            SharedExecutionAdapter::Complete(
                (__gm__ const int64_t *)owners, (__gm__ const int64_t *)identity,
                (__gm__ const int64_t *)completion, (__gm__ const int32_t *)status,
                (__gm__ const int32_t *)ready, (__gm__ const int32_t *)counts,
                (__gm__ const bool *)active, (__gm__ const bool *)terminal,
                (__gm__ const int64_t *)serial, (__gm__ const int64_t *)currentSerial,
                (__gm__ const int32_t *)inflight, (__gm__ bool *)payload,
                (__gm__ bool *)reusable, (__gm__ int32_t *)error, (__gm__ bool *)success,
                (__ubuf__ uint32_t *)scratch.GetPhyAddr(), request, batches,
                requests, width, capacity);
            FsaA3Control::Fence();
        }
    }
#endif
}
