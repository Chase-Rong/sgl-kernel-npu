#pragma once

#include "kernel_operator.h"
#include "resident_directory_kernel.h"

namespace FsaA3CompactHash {
using namespace AscendC;

__aicore__ inline void XorInPlace(LocalTensor<uint32_t> destination,
    LocalTensor<uint32_t> operand, LocalTensor<uint16_t> temporary, uint32_t count) {
    auto destination16 = destination.ReinterpretCast<uint16_t>();
    const auto operand16 = operand.ReinterpretCast<uint16_t>();
    And(temporary, destination16, operand16, count * 2);
    PipeBarrier<PIPE_V>();
    Or(destination16, destination16, operand16, count * 2);
    PipeBarrier<PIPE_V>();
    Sub(destination.ReinterpretCast<int16_t>(), destination.ReinterpretCast<int16_t>(),
        temporary.ReinterpretCast<int16_t>(), count * 2);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void Mix(LocalTensor<uint32_t> values,
    LocalTensor<uint32_t> shifted, LocalTensor<uint16_t> temporary, uint32_t count) {
    ShiftRight(shifted, values, uint32_t{16}, count);
    PipeBarrier<PIPE_V>();
    XorInPlace(values, shifted, temporary, count);
    Muls(values.ReinterpretCast<int32_t>(), values.ReinterpretCast<int32_t>(),
        int32_t{0x7feb352d}, count);
    PipeBarrier<PIPE_V>();
    ShiftRight(shifted, values, uint32_t{15}, count);
    PipeBarrier<PIPE_V>();
    XorInPlace(values, shifted, temporary, count);
    Muls(values.ReinterpretCast<int32_t>(), values.ReinterpretCast<int32_t>(),
        static_cast<int32_t>(uint32_t{0x846ca68b}), count);
    PipeBarrier<PIPE_V>();
    ShiftRight(shifted, values, uint32_t{16}, count);
    PipeBarrier<PIPE_V>();
    XorInPlace(values, shifted, temporary, count);
}

__aicore__ inline void Compute(LocalTensor<uint32_t> output,
    LocalTensor<int64_t> keys, LocalTensor<uint32_t> high,
    LocalTensor<uint32_t> shifted, LocalTensor<uint16_t> temporary,
    uint32_t count, int64_t hostTokens) {
#ifdef FSA_A3_CONTROL_CPU_TEST
    const auto input = reinterpret_cast<__ubuf__ const int64_t *>(keys.GetPhyAddr());
    auto result = reinterpret_cast<__ubuf__ uint32_t *>(output.GetPhyAddr());
    for (uint32_t index = 0; index < count; ++index)
        result[index] = ResidentDirectory::KeyHash(input[index]);
#else
    if (count == 0) return;
    SetFlag<HardEvent::S_V>(5);
    WaitFlag<HardEvent::S_V>(5);
    uint64_t selected = 0;
    GatherMask(output, keys.ReinterpretCast<uint32_t>(), uint8_t{1}, true,
        2 * count, GatherMaskParams(1, 1, 8, 0), selected);
    PipeBarrier<PIPE_V>();
    if (hostTokens > INT64_C(0x100000000)) {
        GatherMask(high, keys.ReinterpretCast<uint32_t>(), uint8_t{2}, true,
            2 * count, GatherMaskParams(1, 1, 8, 0), selected);
        PipeBarrier<PIPE_V>();
        Mix(high, shifted, temporary, count);
        XorInPlace(output, high, temporary, count);
    }
    Mix(output, shifted, temporary, count);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
#endif
}

}
