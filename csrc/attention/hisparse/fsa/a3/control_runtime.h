#pragma once

#include <cstdint>

#ifdef FSA_A3_CONTROL_CPU_TEST
#include <atomic>
#ifndef __aicore__
#define __aicore__
#endif
#else
#include "kernel_operator.h"
#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 0 && __CCE_AICORE__ != 220
#error A3 control kernels require DAV_2201
#endif
#endif

namespace FsaA3Control {

__aicore__ inline void Fence() {
#ifdef FSA_A3_CONTROL_CPU_TEST
    std::atomic_thread_fence(std::memory_order_seq_cst);
#else
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

#ifdef FSA_A3_CONTROL_CPU_TEST
inline uint32_t cpuBlockIndex = 0;
inline uint32_t cpuSubBlockIndex = 0;
inline bool cpuIsAic = false;
inline bool IsExecutor() {
    return !cpuIsAic && cpuBlockIndex == 0 && cpuSubBlockIndex == 0;
}
inline void Flush(void *) { Fence(); }
class Invocation {
public:
    explicit Invocation(void *address) { if (IsExecutor()) Flush(address); }
    ~Invocation() { if (IsExecutor()) Fence(); }
};
#else
__aicore__ inline bool IsExecutor() {
    if ASCEND_IS_AIC { return false; }
    return AscendC::GetBlockIdx() == 0 && AscendC::GetSubBlockIdx() == 0;
}

__aicore__ inline void Flush(__gm__ void *address) {
    Fence();
    AscendC::GlobalTensor<int8_t> anchor;
    anchor.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(address));
    AscendC::DataCacheCleanAndInvalid<int8_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
        AscendC::DcciDst::CACHELINE_OUT>(anchor);
    Fence();
}

class Invocation {
public:
    __aicore__ explicit Invocation(GM_ADDR address) : address_(address), selected_(IsExecutor()) {
        if (selected_) Flush(address_);
    }
    __aicore__ ~Invocation() {
        if (selected_) Flush(address_);
    }
private:
    GM_ADDR address_;
    bool selected_;
};
#endif

template <typename Value, typename Pointer>
__aicore__ inline Value ExclusiveAdd(Pointer address, Value value) {
    Value previous = *address;
    *address = static_cast<Value>(static_cast<uint64_t>(previous) + static_cast<uint64_t>(value));
    return previous;
}

template <typename Value, typename Pointer>
__aicore__ inline Value ExclusiveOr(Pointer address, Value value) {
    Value previous = *address;
    *address = previous | value;
    return previous;
}

template <typename Value, typename Pointer>
__aicore__ inline Value ExclusiveMin(Pointer address, Value value) {
    Value previous = *address;
    if (value < previous) *address = value;
    return previous;
}

template <typename Value, typename Pointer>
__aicore__ inline Value ExclusiveMax(Pointer address, Value value) {
    Value previous = *address;
    if (value > previous) *address = value;
    return previous;
}

template <typename Value, typename Pointer>
__aicore__ inline Value ExclusiveCompareExchange(Pointer address, Value compare, Value value) {
    Value previous = *address;
    if (previous == compare) *address = value;
    return previous;
}

}
