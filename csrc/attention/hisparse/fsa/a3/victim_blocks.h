#pragma once

#include "kernel_operator.h"

namespace FsaA3VictimBlocks {

__aicore__ inline uint32_t Pick(__ubuf__ uint32_t *output,
    __ubuf__ const uint8_t *allocated, __ubuf__ const uint32_t *protectedSlots,
    uint32_t capacity, uint32_t missing, uint32_t start) {
    uint32_t count = 0;
    const auto words = reinterpret_cast<__ubuf__ const uint64_t *>(allocated);
    for (uint32_t base = 0; base < capacity && count < missing; base += 32) {
        const uint32_t available = ~protectedSlots[base / 32];
        if (available == 0) continue;
        const uint32_t word = base / 8;
        if ((words[word] & words[word + 1] & words[word + 2] & words[word + 3]) ==
            UINT64_C(0x0101010101010101)) continue;
        for (uint32_t lane = 0; lane < 32 && count < missing; ++lane)
            if ((available & (1U << lane)) && !allocated[base + lane])
                output[count++] = base + lane;
    }
    for (uint32_t offset = 0; offset < capacity && count < missing; offset += 32) {
        const uint32_t position = start + offset;
        const uint32_t base = position >= capacity ? position - capacity : position;
        const uint32_t available = ~protectedSlots[base / 32];
        if (available == 0) continue;
        const uint32_t word = base / 8;
        if ((words[word] | words[word + 1] | words[word + 2] | words[word + 3]) == 0)
            continue;
        for (uint32_t lane = 0; lane < 32 && count < missing; ++lane)
            if ((available & (1U << lane)) && allocated[base + lane])
                output[count++] = base + lane;
    }
    return count;
}

}
