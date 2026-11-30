#pragma once

#include "kernel_operator.h"

namespace FsaA3PackedReady {
using namespace AscendC;

__aicore__ inline void Generate(LocalTensor<int32_t> destination,
    LocalTensor<uint32_t> packed, LocalTensor<int32_t> constants, uint32_t count) {
#ifdef FSA_A3_CONTROL_CPU_TEST
    auto output = reinterpret_cast<__ubuf__ int32_t *>(destination.GetPhyAddr());
    const auto source = reinterpret_cast<__ubuf__ const uint32_t *>(packed.GetPhyAddr());
    for (uint32_t index = 0; index < count; ++index)
        output[index] = source[index] & (1U << 16) ? 1 : 2;
#else
    if (count == 0) return;
    SetFlag<HardEvent::S_V>(5);
    WaitFlag<HardEvent::S_V>(5);
    ShiftRight(destination.ReinterpretCast<uint32_t>(), packed, uint32_t{16}, count);
    Duplicate(constants, int32_t{2}, count);
    PipeBarrier<PIPE_V>();
    Sub(destination, constants, destination, count);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
#endif
}

}
