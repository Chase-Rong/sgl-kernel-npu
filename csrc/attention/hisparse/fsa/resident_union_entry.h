#pragma once

extern "C" __global__ __aicore__ void resident_union_snapshot(GM_ADDR owners, GM_ADDR keys, GM_ADDR slots,
                                                              GM_ADDR cacheable, GM_ADDR counts, GM_ADDR error,
                                                              GM_ADDR lease_owners, GM_ADDR lease_keys,
                                                              GM_ADDR lease_slots, GM_ADDR lease_cacheable,
                                                              GM_ADDR lease_counts, uint32_t batches, uint32_t width,
                                                              uint32_t requests, uint32_t capacity)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIV {
        TPipe pipe;
        TBuf<TPosition::VECCALC> scratch_buffer;
        pipe.InitBuffer(scratch_buffer, (capacity < 256 ? 256 : capacity) * sizeof(uint32_t));
        auto scratch = scratch_buffer.Get<uint32_t>();
        for (uint32_t batch = GetBlockIdx(); batch < batches; batch += GetBlockNum() * 2) {
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<ResidentUnion::Snapshot>(
                dim3(256), (__gm__ const int64_t *)owners, (__gm__ const int64_t *)keys, (__gm__ const int32_t *)slots,
                (__gm__ const bool *)cacheable, (__gm__ const int32_t *)counts, (__gm__ int32_t *)error,
                (__gm__ int64_t *)lease_owners, (__gm__ int64_t *)lease_keys, (__gm__ int64_t *)lease_slots,
                (__gm__ bool *)lease_cacheable, (__gm__ int32_t *)lease_counts,
                (__ubuf__ uint32_t *)scratch.GetPhyAddr(), batch, batches, width, requests, capacity);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
        }
    }
#endif
}
