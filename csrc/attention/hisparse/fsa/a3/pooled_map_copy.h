#pragma once

#include "kernel_operator.h"

namespace FsaA3PooledMapCopy {
using namespace AscendC;

__aicore__ inline void Copy(LocalTensor<uint32_t> destination,
    LocalTensor<uint32_t> source) {
#ifdef FSA_A3_CONTROL_CPU_TEST
    const auto input = reinterpret_cast<__ubuf__ const uint32_t *>(source.GetPhyAddr());
    auto output = reinterpret_cast<__ubuf__ uint32_t *>(destination.GetPhyAddr());
    for (uint32_t index = 0; index < 512; ++index)
        output[index] = input[index] == UINT32_MAX ? UINT32_MAX : input[index] & ~(1U << 31);
#else
    SetFlag<HardEvent::S_V>(5);
    WaitFlag<HardEvent::S_V>(5);
    ShiftLeft(destination, source, uint32_t{1}, 512);
    PipeBarrier<PIPE_V>();
    ShiftRight(destination.ReinterpretCast<int32_t>(), destination.ReinterpretCast<int32_t>(),
        int32_t{1}, 512);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
#endif
}

}
