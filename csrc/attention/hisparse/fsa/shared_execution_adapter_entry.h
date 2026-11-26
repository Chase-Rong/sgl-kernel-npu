#pragma once

extern "C" __global__ __aicore__ void shared_adapter_preflight(GM_ADDR keys, GM_ADDR ends, GM_ADDR owners,
                                                               GM_ADDR generations, GM_ADDR error, GM_ADDR prepared,
                                                               GM_ADDR selectedGenerations, uint32_t batches,
                                                               uint32_t rows, uint32_t topk, uint32_t requests,
                                                               uint32_t routes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIV {
        TPipe pipe;
        TBuf<TPosition::VECCALC> scratchBuffer;
        pipe.InitBuffer(scratchBuffer, 256 * sizeof(uint32_t));
        auto scratch = scratchBuffer.Get<uint32_t>();
        for (uint32_t batch = GetBlockIdx(); batch < batches; batch += GetBlockNum() * 2) {
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<SharedExecutionAdapter::Preflight>(
                dim3(256), (__gm__ const int64_t *)keys, (__gm__ const int32_t *)ends, (__gm__ const int64_t *)owners,
                (__gm__ const int64_t *)generations, (__gm__ int32_t *)error, (__gm__ int64_t *)prepared,
                (__gm__ int64_t *)selectedGenerations, (__ubuf__ uint32_t *)scratch.GetPhyAddr(), batch, batches, rows,
                topk, requests, routes);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
        }
    }
#endif
}

extern "C" __global__ __aicore__ void shared_adapter_inputs(GM_ADDR owners, GM_ADDR rowBatch, GM_ADDR logical,
                                                            GM_ADDR rowUnion, GM_ADDR active, GM_ADDR generation,
                                                            GM_ADDR epoch, GM_ADDR version, GM_ADDR serial,
                                                            GM_ADDR identity, GM_ADDR nativeOwners, GM_ADDR nativeRows,
                                                            GM_ADDR nativeLogical, GM_ADDR nativeUnion,
                                                            uint32_t batches, uint32_t rows, uint32_t topk,
                                                            uint32_t requests, int64_t instance, int64_t layer)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIV {
        asc_vf_call<SharedExecutionAdapter::Inputs>(
            dim3(256), (__gm__ const int64_t *)owners, (__gm__ const int32_t *)rowBatch,
            (__gm__ const int32_t *)logical, (__gm__ const int32_t *)rowUnion, (__gm__ const bool *)active,
            (__gm__ const int64_t *)generation, (__gm__ const int64_t *)epoch, (__gm__ const int64_t *)version,
            (__gm__ const int64_t *)serial, (__gm__ int64_t *)identity, (__gm__ int64_t *)nativeOwners,
            (__gm__ int32_t *)nativeRows, (__gm__ int32_t *)nativeLogical, (__gm__ int32_t *)nativeUnion, batches, rows,
            topk, requests, instance, layer, GetBlockIdx() * 256, GetBlockNum() * 2 * 256);
    }
#endif
}

extern "C" __global__ __aicore__ void shared_adapter_complete(
    GM_ADDR owners, GM_ADDR identity, GM_ADDR completion, GM_ADDR status, GM_ADDR ready, GM_ADDR counts, GM_ADDR active,
    GM_ADDR terminal, GM_ADDR serial, GM_ADDR currentSerial, GM_ADDR inflight, GM_ADDR payload, GM_ADDR reusable,
    GM_ADDR error, GM_ADDR success, uint32_t batches, uint32_t requests, uint32_t width, uint32_t capacity)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIV {
        TPipe pipe;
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
