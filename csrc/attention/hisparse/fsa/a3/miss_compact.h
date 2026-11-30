#pragma once

#include "kernel_operator.h"

namespace FsaA3MissCompact {
using namespace AscendC;

__aicore__ inline uint32_t Compact(LocalTensor<int32_t> output,
    LocalTensor<int32_t> slots, LocalTensor<int32_t> indices,
    LocalTensor<uint32_t> predicate, uint32_t count, int32_t capacity) {
    if (count == 0) return 0;
#ifdef FSA_A3_CONTROL_CPU_TEST
    const auto input = reinterpret_cast<__ubuf__ const int32_t *>(slots.GetPhyAddr());
    auto destination = reinterpret_cast<__ubuf__ int32_t *>(output.GetPhyAddr());
    uint32_t selected = 0;
    for (uint32_t index = 0; index < count; ++index)
        if (input[index] == capacity) destination[selected++] = index;
    return selected;
#else
    auto values = reinterpret_cast<__ubuf__ int32_t *>(indices.GetPhyAddr());
    const uint32_t seed = count < 8 ? count : 8;
    for (uint32_t index = 0; index < seed; ++index) values[index] = index;
    SetFlag<HardEvent::S_V>(5);
    WaitFlag<HardEvent::S_V>(5);
    for (uint32_t filled = 8; filled < count; filled *= 2) {
        const uint32_t length = count - filled < filled ? count - filled : filled;
        Adds(indices[filled], indices, int32_t(filled), length);
        PipeBarrier<PIPE_V>();
    }
    const uint32_t aligned = count / 64 * 64;
    if (aligned != 0)
        CompareScalar(predicate.ReinterpretCast<uint8_t>(), slots, capacity, CMPMODE::EQ, aligned);
    PipeBarrier<PIPE_V>();
    if (aligned != count) {
        SetFlag<HardEvent::V_S>(5);
        WaitFlag<HardEvent::V_S>(5);
        const auto source = reinterpret_cast<__ubuf__ const int32_t *>(slots.GetPhyAddr());
        auto bits = reinterpret_cast<__ubuf__ uint32_t *>(predicate.GetPhyAddr()) + aligned / 32;
        const uint32_t tail = count - aligned;
        const uint32_t lowCount = tail < 32 ? tail : 32;
        uint32_t low = 0, high = 0;
        for (uint32_t index = 0; index < lowCount; ++index)
            if (source[aligned + index] == capacity) low |= 1U << index;
        for (uint32_t index = 32; index < tail; ++index)
            if (source[aligned + index] == capacity) high |= 1U << (index - 32);
        bits[0] = low;
        if (tail > 32) bits[1] = high;
        SetFlag<HardEvent::S_V>(5);
        WaitFlag<HardEvent::S_V>(5);
    }
    uint64_t selected = 0;
    GatherMask(output, indices, predicate, true, count, GatherMaskParams(1, 1, 8, 1), selected);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
    return uint32_t(selected);
#endif
}

}
