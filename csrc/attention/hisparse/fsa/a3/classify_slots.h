#pragma once

#include "kernel_operator.h"

namespace FsaA3ClassifySlots {
using namespace AscendC;

constexpr uint32_t kColumns = 2080;
constexpr uint32_t kCapacity = 16384;

__aicore__ inline bool PackBits(LocalTensor<uint8_t> flags,
    __ubuf__ const uint32_t *bitset, uint32_t count) {
    if (count > kColumns) return false;
    auto packed = reinterpret_cast<__ubuf__ uint32_t *>(flags.GetPhyAddr());
    uint32_t index = 0;
    for (; index + 4 <= count; index += 4) {
        const uint32_t bits = bitset[index / 32] >> (index % 32);
        packed[index / 4] = (bits & 1U) | ((bits & 2U) << 7) |
            ((bits & 4U) << 14) | ((bits & 8U) << 21);
    }
    auto bytes = reinterpret_cast<__ubuf__ uint8_t *>(flags.GetPhyAddr());
    for (; index < count; ++index)
        bytes[index] = (bitset[index / 32] >> (index % 32)) & 1U;
    return true;
}

template<class Scratch>
__aicore__ inline bool Classify(Scratch scratch, uint32_t count,
    int32_t capacity, uint32_t &missing, bool protectAllHits = false) {
    if (count > kColumns || capacity <= 0 || uint32_t(capacity) > kCapacity) return false;
    if (count == 0) { missing = 0; return true; }
    auto slots = reinterpret_cast<__ubuf__ const int32_t *>(scratch.Integers().GetPhyAddr());
    auto predicate = scratch.Stability().template ReinterpretCast<uint32_t>();
    auto bits = reinterpret_cast<__ubuf__ uint32_t *>(predicate.GetPhyAddr());
    const uint32_t aligned = count / 64 * 64;
    if (aligned != 0) {
        SetFlag<HardEvent::S_V>(5);
        WaitFlag<HardEvent::S_V>(5);
        CompareScalar(predicate.template ReinterpretCast<uint8_t>(), scratch.Integers(),
            capacity, CMPMODE::EQ, aligned);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(5);
        WaitFlag<HardEvent::V_S>(5);
    }
    for (uint32_t begin = aligned; begin < count; begin += 32) {
        const uint32_t length = count - begin < 32 ? count - begin : 32;
        uint32_t word = 0;
        for (uint32_t offset = 0; offset < length; ++offset)
            if (slots[begin + offset] == capacity) word |= 1U << offset;
        bits[begin / 32] = word;
    }
    PackBits(scratch.Flags(), bits, count);
    bool allHit = true;
    for (uint32_t begin = 0; begin < count; begin += 32) {
        const uint32_t length = count - begin < 32 ? count - begin : 32;
        const uint32_t mask = length == 32 ? UINT32_MAX : (1U << length) - 1;
        bits[begin / 32] = ~bits[begin / 32] & mask;
        allHit = allHit && bits[begin / 32] == mask;
    }
    uint32_t hits = 0;
    auto protectedSlots = reinterpret_cast<__ubuf__ uint32_t *>(scratch.Protected().GetPhyAddr());
    if (!allHit) {
        SetFlag<HardEvent::S_V>(5);
        WaitFlag<HardEvent::S_V>(5);
        uint64_t selected = 0;
        GatherMask(scratch.Map(), scratch.Integers(), predicate, true, count,
            GatherMaskParams(1, 1, 8, 1), selected);
        SetFlag<HardEvent::V_S>(5);
        WaitFlag<HardEvent::V_S>(5);
        hits = uint32_t(selected);
        const auto compact = reinterpret_cast<__ubuf__ const int32_t *>(scratch.Map().GetPhyAddr());
        for (uint32_t index = 0; index < hits; ++index) {
            const int32_t slot = compact[index];
            if (slot < 0 || slot >= capacity) return false;
            protectedSlots[uint32_t(slot) / 32] |= 1U << (uint32_t(slot) % 32);
        }
    } else {
        uint32_t outsideHitRange = 0;
        for (uint32_t index = 0; index < count; ++index)
            outsideHitRange |= uint32_t(slots[index]) >= uint32_t(capacity);
        if (outsideHitRange == 0 && !protectAllHits) {
            missing = 0;
            return true;
        }
        for (uint32_t index = 0; index < count; ++index) {
            const int32_t slot = slots[index];
            if (slot < 0 || slot > capacity) return false;
            if (slot == capacity) continue;
            protectedSlots[uint32_t(slot) / 32] |= 1U << (uint32_t(slot) % 32);
            ++hits;
        }
    }
    missing = count - hits;
    return true;
}
}
