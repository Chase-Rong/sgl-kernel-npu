#pragma once

#include "control_runtime.h"
#include "kernel_operator.h"

#include <type_traits>

namespace FsaA3Dma {
using namespace AscendC;

__aicore__ inline void Fill32(LocalTensor<uint32_t> local, uint32_t count, uint32_t value) {
    if (count == 0) return;
#ifdef FSA_A3_CONTROL_CPU_TEST
    auto values = reinterpret_cast<__ubuf__ uint32_t *>(local.GetPhyAddr());
    for (uint32_t index = 0; index < count; ++index) values[index] = value;
#else
    SetFlag<HardEvent::S_V>(5);
    WaitFlag<HardEvent::S_V>(5);
    for (uint32_t offset = 0; offset < count; offset += 16320) {
        const uint32_t size = count - offset < 16320 ? count - offset : 16320;
        Duplicate(local.ReinterpretCast<int32_t>()[offset], static_cast<int32_t>(value), size);
    }
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
#endif
}

template<class Value>
__aicore__ inline bool FillConstant(LocalTensor<Value> local, uint32_t count, Value value) {
    static_assert(std::is_integral<Value>::value);
    const uint32_t bytes = count * uint32_t(sizeof(Value));
    if (bytes < 256) return false;
    uint32_t pattern = uint32_t(value);
    if constexpr (sizeof(Value) == 8) {
        if (uint64_t(value) >> 32 != uint64_t(pattern)) return false;
    } else if constexpr (sizeof(Value) == 2) {
        pattern = uint32_t(uint16_t(value)) * 0x00010001U;
    } else if constexpr (sizeof(Value) == 1) {
        pattern = uint32_t(uint8_t(value)) * 0x01010101U;
    }
    Fill32(local.template ReinterpretCast<uint32_t>(), bytes / 4, pattern);
    for (uint32_t index = bytes / 4 * 4 / sizeof(Value); index < count; ++index)
        local.SetValue(index, value);
    return true;
}

__aicore__ inline void IntersectFlags(LocalTensor<uint8_t> target,
    LocalTensor<uint8_t> payload, LocalTensor<uint8_t> reusable, uint32_t count) {
#ifdef FSA_A3_CONTROL_CPU_TEST
    auto destination = reinterpret_cast<__ubuf__ uint8_t *>(target.GetPhyAddr());
    const auto valid = reinterpret_cast<__ubuf__ const uint8_t *>(payload.GetPhyAddr());
    const auto stable = reinterpret_cast<__ubuf__ const uint8_t *>(reusable.GetPhyAddr());
    for (uint32_t index = 0; index < count; ++index)
        destination[index] &= valid[index] & stable[index];
#else
    SetFlag<HardEvent::S_V>(5);
    WaitFlag<HardEvent::S_V>(5);
    And(target.ReinterpretCast<uint16_t>(), target.ReinterpretCast<uint16_t>(),
        payload.ReinterpretCast<uint16_t>(), count / 2);
    PipeBarrier<PIPE_V>();
    And(target.ReinterpretCast<uint16_t>(), target.ReinterpretCast<uint16_t>(),
        reusable.ReinterpretCast<uint16_t>(), count / 2);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
#endif
}

template<class Value>
__aicore__ inline void Load(LocalTensor<Value> local, __gm__ const Value *source, uint32_t count) {
    if (count == 0) return;
    GlobalTensor<Value> global;
    global.SetGlobalBuffer(const_cast<__gm__ Value *>(source));
    SetFlag<HardEvent::S_MTE2>(EVENT_ID6);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID6);
    DataCopyPad(local, global, DataCopyExtParams{1, count * uint32_t(sizeof(Value)), 0, 0, 0},
        DataCopyPadExtParams<Value>{false, 0, 0, Value{}});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
}

template<class Value>
__aicore__ inline void Store(__gm__ Value *destination, LocalTensor<Value> local, uint32_t count) {
    if (count == 0) return;
    GlobalTensor<Value> global;
    global.SetGlobalBuffer(destination);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID6);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID6);
    DataCopyPad(global, local, DataCopyExtParams{1, count * uint32_t(sizeof(Value)), 0, 0, 0});
    SetFlag<HardEvent::MTE3_S>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID6);
}
}
