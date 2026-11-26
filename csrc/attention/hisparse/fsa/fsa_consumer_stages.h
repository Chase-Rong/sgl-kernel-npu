#pragma once
#include "fsa_consumer_kernel.h"

using namespace AscendC;

namespace FsaConsumerStages {
// Caller owns pipe lifetime and all inter-stage drains, barriers, and resets.
__aicore__ inline void RunPrepare(TPipe &pipe, GM_ADDR hostKv, GM_ADDR selectionKv, GM_ADDR table, GM_ADDR lengths,
                                  GM_ADDR ends, GM_ADDR logical, GM_ADDR requests, GM_ADDR rows, GM_ADDR rowUnion,
                                  GM_ADDR keys, GM_ADDR slots, GM_ADDR counts, GM_ADDR misses, GM_ADDR first,
                                  GM_ADDR ready, GM_ADDR status, GM_ADDR completion, GM_ADDR counters, GM_ADDR safe,
                                  GM_ADDR membership, GM_ADDR selectionTable, GM_ADDR selectionStatus, uint32_t B,
                                  uint32_t T, uint32_t K, uint32_t W, uint32_t C, uint32_t Q, int64_t N, int64_t S,
                                  int64_t hostPages, uint32_t elementBytes, uint32_t headSize, uint32_t phase)
{
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIV {
        TBuf<TPosition::VECCALC> hashBuffer, scratchBuffer, transferBuffer;
        uint32_t hashSize = 2;
        while (hashSize < 2 * C && hashSize < 32768)
            hashSize <<= 1;
        pipe.InitBuffer(hashBuffer, hashSize * sizeof(int32_t));
        pipe.InitBuffer(scratchBuffer, 256 * sizeof(uint32_t));
        pipe.InitBuffer(transferBuffer, 16 * 512 * sizeof(uint16_t));
        auto hash = hashBuffer.Get<int32_t>();
        auto scratch = scratchBuffer.Get<uint32_t>();
        auto transfer = transferBuffer.Get<uint16_t>();
        uint32_t payloadValid = hostKv != nullptr && selectionKv != nullptr && elementBytes == 2 && headSize == 512;
        uint32_t requestsToRun = phase == 0 ? 1 : B;
        for (uint32_t b = GetBlockIdx(); b < requestsToRun; b += GetBlockNum() * 2) {
            scratch.SetValue(255, FsaPreparedPlan::kInvalid);
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<FsaConsumer::Prepare>(
                dim3(256), (__gm__ const int32_t *)table, (__gm__ const int32_t *)lengths, (__gm__ const int32_t *)ends,
                (__gm__ const int32_t *)logical, (__gm__ const int64_t *)requests, (__gm__ const int32_t *)rows,
                (__gm__ const int32_t *)rowUnion, (__gm__ const int64_t *)keys, (__gm__ const int32_t *)slots,
                (__gm__ const int32_t *)counts, (__gm__ const bool *)misses, (__gm__ const int32_t *)first,
                (__gm__ const int32_t *)ready, (__gm__ int32_t *)status, (__gm__ int64_t *)completion,
                (__gm__ const int64_t *)counters, (__gm__ int32_t *)safe, (__gm__ int16_t *)membership,
                (__gm__ int32_t *)selectionTable, (__gm__ int32_t *)selectionStatus,
                (__ubuf__ int32_t *)hash.GetPhyAddr(), (__ubuf__ uint32_t *)scratch.GetPhyAddr(), b, B, T, K, W, C, Q,
                N, S, hostPages, payloadValid, phase);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
            if ((phase == 1 || phase == 2) && payloadValid &&
                scratch.GetValue(255) == FsaPreparedPlan::kPreloadShared) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
                auto copied = FsaConsumerDma::PreloadAlias(
                    hostKv, selectionKv, keys, slots, misses, hashBuffer.Get<int64_t>(), hashBuffer.Get<int32_t>()[128],
                    hashBuffer.Get<uint8_t>()[768], transfer, scratch.GetValue(253), scratch.GetValue(254), b, W, C);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
                SetFlag<HardEvent::S_V>(EVENT_ID7);
                WaitFlag<HardEvent::S_V>(EVENT_ID7);
                asc_vf_call<FsaConsumer::PublishAlias>(
                    dim3(256), (__gm__ const int32_t *)ends, (__gm__ const int32_t *)rowUnion,
                    (__gm__ const int32_t *)slots, (__gm__ const int32_t *)counts, (__gm__ const bool *)misses,
                    (__gm__ int32_t *)ready, (__gm__ int32_t *)status, (__gm__ int64_t *)counters,
                    (__gm__ int32_t *)safe, (__gm__ int16_t *)membership, (__ubuf__ uint32_t *)scratch.GetPhyAddr(), b,
                    B, T, K, W, C, copied.loads, copied.writes);
                SetFlag<HardEvent::V_S>(EVENT_ID7);
                WaitFlag<HardEvent::V_S>(EVENT_ID7);
            }
        }
    }
#endif
}

__aicore__ inline void RunPost(TPipe &pipe, GM_ADDR ends, GM_ADDR counts, GM_ADDR misses, GM_ADDR ready, GM_ADDR status,
                               GM_ADDR counters, GM_ADDR membership, uint32_t B, uint32_t T, uint32_t W, uint32_t C)
{
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIV {
        TBuf<TPosition::VECCALC> scratchBuffer;
        pipe.InitBuffer(scratchBuffer, 256 * sizeof(uint32_t));
        auto scratch = scratchBuffer.Get<uint32_t>();
        for (uint32_t b = GetBlockIdx(); b < B; b += GetBlockNum() * 2) {
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<FsaConsumer::Post>(
                dim3(256), (__gm__ const int32_t *)ends, (__gm__ const int32_t *)counts, (__gm__ const bool *)misses,
                (__gm__ int32_t *)ready, (__gm__ int32_t *)status, (__gm__ int64_t *)counters,
                (__gm__ const int16_t *)membership, (__ubuf__ uint32_t *)scratch.GetPhyAddr(), b, B, T, W, C);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
        }
    }
#endif
}

}  // namespace FsaConsumerStages
