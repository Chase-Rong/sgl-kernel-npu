#pragma once

#include "kernel_operator.h"
#include "resident_directory_kernel.h"

namespace FsaA3AdaptiveProbe {
using namespace AscendC;

constexpr uint32_t kNarrowQueries = 128;
constexpr uint32_t kWideQueries = 256;
constexpr uint32_t kPredicateBytes = 32;
template <uint32_t Queries>
inline constexpr uint32_t kStorageBytes = 13 * Queries * sizeof(uint32_t) + 10 * kPredicateBytes;

template<class Value>
__aicore__ inline __ubuf__ Value *Pointer(LocalTensor<Value> tensor) {
    return reinterpret_cast<__ubuf__ Value *>(tensor.GetPhyAddr());
}

template <uint32_t kQueries>
__aicore__ inline bool Run(LocalTensor<int16_t> directory, LocalTensor<int64_t> identities,
    LocalTensor<uint8_t> eligibility, LocalTensor<int64_t> keys,
    LocalTensor<uint32_t> hashes, LocalTensor<int32_t> output, LocalTensor<uint8_t> workspace,
    __ubuf__ const uint32_t *cacheable, uint32_t columnOffset, uint32_t count,
    uint32_t capacity, uint32_t width, int64_t hostTokens, bool unionKeysValidated = false) {
    if (count == 0) return true;
    const auto keyValues = Pointer(keys);
    const auto identityValues = Pointer(identities);
    const auto eligibleValues = Pointer(eligibility);
    const auto directoryValues = Pointer(directory);
    auto resultValues = Pointer(output);
    const uint32_t limit = width < 128 ? width : 128;
    for (uint32_t index = 0; !unionKeysValidated && index < count; ++index) {
        const uint32_t column = columnOffset + index;
        if ((cacheable[column / 32] & (1U << (column % 32))) &&
            (keyValues[index] < 0 || keyValues[index] >= hostTokens)) return false;
    }
    constexpr uint32_t vectorBytes = kQueries * sizeof(uint32_t);
    constexpr uint32_t maskHalfWords = kQueries / 16;
    constexpr uint32_t maskWords = kQueries / 32;
    auto offsets = workspace.ReinterpretCast<uint32_t>();
    auto keyLow = workspace[vectorBytes].ReinterpretCast<uint32_t>();
    auto keyHigh = workspace[2 * vectorBytes].ReinterpretCast<uint32_t>();
    auto slotValues = workspace[3 * vectorBytes].ReinterpretCast<float>();
    auto identityLow = workspace[4 * vectorBytes].ReinterpretCast<uint32_t>();
    auto identityHigh = workspace[5 * vectorBytes].ReinterpretCast<uint32_t>();
    auto indices = workspace[6 * vectorBytes].ReinterpretCast<uint32_t>();
    auto selectedValues = workspace[7 * vectorBytes].ReinterpretCast<float>();
    auto temporary = workspace[8 * vectorBytes].ReinterpretCast<float>();
    auto constants = workspace[9 * vectorBytes].ReinterpretCast<uint32_t>();
    auto flagValues = workspace[10 * vectorBytes].ReinterpretCast<int16_t>();
    auto converted = workspace[11 * vectorBytes].ReinterpretCast<float>();
    auto gatheredSlots = workspace[12 * vectorBytes].ReinterpretCast<int16_t>();
    auto gatheredFlags = workspace[12 * vectorBytes + vectorBytes / 2].ReinterpretCast<uint16_t>();
    auto predicates = workspace[13 * vectorBytes];
    auto active = predicates;
    auto matchLow = predicates[32];
    auto matchHigh = predicates[64];
    auto match = predicates[96];
    auto nonnegative = predicates[128];
    auto eligible = predicates[160];
    auto empty = predicates[192];
    auto bad = predicates[224];
    auto badAny = predicates[256];
    auto predicateTemporary = predicates[288];
    auto activeWords = Pointer(active.ReinterpretCast<uint32_t>());
    for (uint32_t index = 0; index < kPredicateBytes / sizeof(uint32_t); ++index) activeWords[index] = 0;
    for (uint32_t begin = 0; begin < count; begin += 32) {
        const uint32_t column = columnOffset + begin;
        const uint32_t shift = column % 32;
        const uint32_t length = count - begin < 32 ? count - begin : 32;
        uint32_t bits = cacheable[column / 32] >> shift;
        if (shift != 0 && length > 32 - shift)
            bits |= cacheable[column / 32 + 1] << (32 - shift);
        activeWords[begin / 32] = length == 32 ? bits : bits & ((1U << length) - 1);
    }
    uint32_t trim = 32;
    for (uint32_t span = width * 2; span > 1; span >>= 1) --trim;
    SetFlag<HardEvent::S_V>(5);
    WaitFlag<HardEvent::S_V>(5);
    Duplicate(offsets.ReinterpretCast<int32_t>(), int32_t{0}, kQueries);
    Duplicate(keyLow.ReinterpretCast<int32_t>(), int32_t{0}, kQueries);
    Duplicate(keyHigh.ReinterpretCast<int32_t>(), int32_t{0}, kQueries);
    Duplicate(selectedValues, float(int32_t(capacity)), kQueries);
    Duplicate(constants.ReinterpretCast<int32_t>(), int32_t{0x00010001}, kQueries / 2);
    Duplicate(constants[kQueries / 2].ReinterpretCast<int32_t>(), int32_t{0x00ff00ff}, kQueries / 2);
    Duplicate(badAny.ReinterpretCast<int16_t>(), int16_t{0}, maskHalfWords);
    PipeBarrier<PIPE_V>();
    ShiftLeft(offsets, hashes, uint32_t{1}, count);
    uint64_t gathered = 0;
    GatherMask(keyLow, keys.ReinterpretCast<uint32_t>(), uint8_t{1}, true,
        2 * count, GatherMaskParams(1, 1, 8, 0), gathered);
    GatherMask(keyHigh, keys.ReinterpretCast<uint32_t>(), uint8_t{2}, true,
        2 * count, GatherMaskParams(1, 1, 8, 0), gathered);
    PipeBarrier<PIPE_V>();
    uint32_t vectorLimit = limit < 4 ? limit : 4;
    uint32_t rounds = 0;
    for (; rounds < vectorLimit;) {
        ShiftLeft(offsets, offsets, trim, kQueries);
        PipeBarrier<PIPE_V>();
        ShiftRight(offsets, offsets, trim, kQueries);
        PipeBarrier<PIPE_V>();
        Gather(gatheredSlots, directory, offsets, 0, kQueries);
        PipeBarrier<PIPE_V>();
        Cast(slotValues, gatheredSlots, RoundMode::CAST_NONE, kQueries);
        And(flagValues.ReinterpretCast<uint16_t>(), gatheredSlots.ReinterpretCast<uint16_t>(),
            constants.ReinterpretCast<uint16_t>(), kQueries);
        Duplicate(temporary, 0.0f, kQueries);
        PipeBarrier<PIPE_V>();
        Max(converted, slotValues, temporary, kQueries);
        CompareScalar(nonnegative, slotValues, 0.0f, CMPMODE::GE, kQueries);
        CompareScalar(empty, slotValues, -1.0f, CMPMODE::EQ, kQueries);
        PipeBarrier<PIPE_V>();
        Cast(indices.ReinterpretCast<int32_t>(), converted, RoundMode::CAST_RINT, kQueries);
        PipeBarrier<PIPE_V>();
        ShiftLeft(indices, indices, uint32_t{3}, kQueries);
        PipeBarrier<PIPE_V>();
        Gather(identityLow, identities.ReinterpretCast<uint32_t>(), indices, 0, kQueries);
        PipeBarrier<PIPE_V>();
        Adds(indices.ReinterpretCast<int32_t>(), indices.ReinterpretCast<int32_t>(), int32_t{4}, kQueries);
        PipeBarrier<PIPE_V>();
        Gather(identityHigh, identities.ReinterpretCast<uint32_t>(), indices, 0, kQueries);
        PipeBarrier<PIPE_V>();
        ShiftRight(indices, indices, uint32_t{4}, kQueries);
        PipeBarrier<PIPE_V>();
        ShiftLeft(indices, indices, uint32_t{1}, kQueries);
        PipeBarrier<PIPE_V>();
        Gather(gatheredFlags, eligibility.ReinterpretCast<uint16_t>(), indices, 0, kQueries);
        Compare(matchLow, identityLow.ReinterpretCast<int32_t>(), keyLow.ReinterpretCast<int32_t>(),
            CMPMODE::EQ, kQueries);
        Compare(matchHigh, identityHigh.ReinterpretCast<int32_t>(), keyHigh.ReinterpretCast<int32_t>(),
            CMPMODE::EQ, kQueries);
        Cast(converted, identityHigh.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, kQueries);
        PipeBarrier<PIPE_V>();
        CompareScalar(bad, converted, 0.0f, CMPMODE::LT, kQueries);
        ShiftRight(flagValues[kQueries].ReinterpretCast<uint16_t>(), gatheredFlags, uint16_t{8}, kQueries);
        And(gatheredFlags, gatheredFlags, constants[kQueries / 2].ReinterpretCast<uint16_t>(), kQueries);
        And(match.ReinterpretCast<uint16_t>(), matchLow.ReinterpretCast<uint16_t>(),
            matchHigh.ReinterpretCast<uint16_t>(), maskHalfWords);
        PipeBarrier<PIPE_V>();
        Sub(flagValues[kQueries], flagValues[kQueries], gatheredFlags.ReinterpretCast<int16_t>(), kQueries);
        And(bad.ReinterpretCast<uint16_t>(), bad.ReinterpretCast<uint16_t>(),
            nonnegative.ReinterpretCast<uint16_t>(), maskHalfWords);
        And(match.ReinterpretCast<uint16_t>(), match.ReinterpretCast<uint16_t>(),
            nonnegative.ReinterpretCast<uint16_t>(), maskHalfWords);
        PipeBarrier<PIPE_V>();
        Mul(flagValues, flagValues, flagValues[kQueries], kQueries);
        And(bad.ReinterpretCast<uint16_t>(), bad.ReinterpretCast<uint16_t>(),
            active.ReinterpretCast<uint16_t>(), maskHalfWords);
        And(match.ReinterpretCast<uint16_t>(), match.ReinterpretCast<uint16_t>(),
            active.ReinterpretCast<uint16_t>(), maskHalfWords);
        PipeBarrier<PIPE_V>();
        Add(flagValues, flagValues, gatheredFlags.ReinterpretCast<int16_t>(), kQueries);
        Or(badAny.ReinterpretCast<uint16_t>(), badAny.ReinterpretCast<uint16_t>(),
            bad.ReinterpretCast<uint16_t>(), maskHalfWords);
        PipeBarrier<PIPE_V>();
        Cast(temporary, flagValues, RoundMode::CAST_NONE, kQueries);
        PipeBarrier<PIPE_V>();
        CompareScalar(eligible, temporary, 0.0f, CMPMODE::NE, kQueries);
        PipeBarrier<PIPE_V>();
        And(match.ReinterpretCast<uint16_t>(), match.ReinterpretCast<uint16_t>(),
            eligible.ReinterpretCast<uint16_t>(), maskHalfWords);
        Duplicate(predicateTemporary.ReinterpretCast<int16_t>(), int16_t{-1}, maskHalfWords);
        PipeBarrier<PIPE_V>();
        Duplicate(converted, float(int32_t(capacity)), 8);
        PipeBarrier<PIPE_V>();
        SetCmpMask(converted.ReinterpretCast<uint64_t>());
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        SetVectorMask<uint8_t, MaskMode::COUNTER>(0, kQueries);
        Select(temporary, match, slotValues, uint8_t{1}, BinaryRepeatParams{});
        PipeBarrier<PIPE_V>();
        ResetMask();
        SetMaskNorm();
        Sub(predicateTemporary.ReinterpretCast<int16_t>(), predicateTemporary.ReinterpretCast<int16_t>(),
            empty.ReinterpretCast<int16_t>(), maskHalfWords);
        PipeBarrier<PIPE_V>();
        Min(selectedValues, selectedValues, temporary, kQueries);
        And(active.ReinterpretCast<uint16_t>(), active.ReinterpretCast<uint16_t>(),
            predicateTemporary.ReinterpretCast<uint16_t>(), maskHalfWords);
        Adds(offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(), int32_t{2}, kQueries);
        PipeBarrier<PIPE_V>();
        ++rounds;
        if (rounds == 1 || rounds == vectorLimit) {
            SetFlag<HardEvent::V_S>(5);
            WaitFlag<HardEvent::V_S>(5);
            uint32_t remaining = 0;
            for (uint32_t word = 0; word < maskWords; ++word) remaining |= activeWords[word];
            if (remaining == 0) break;
            if (count == kQueries && rounds == 4 && limit > 4) {
                uint32_t survivors = 0;
                for (uint32_t word = 0; word < maskWords; ++word) {
                    uint32_t bits = activeWords[word];
                    bits -= (bits >> 1) & 0x55555555U;
                    bits = (bits & 0x33333333U) + ((bits >> 2) & 0x33333333U);
                    bits = (bits + (bits >> 4)) & 0x0f0f0f0fU;
                    survivors += (bits * 0x01010101U) >> 24;
                }
                if (survivors >= kQueries / 4) vectorLimit = limit < 8 ? limit : 8;
            }
            SetFlag<HardEvent::S_V>(5);
            WaitFlag<HardEvent::S_V>(5);
        }
    }
    Cast(output, selectedValues, RoundMode::CAST_RINT, count);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
    const auto errorWords = Pointer(badAny.ReinterpretCast<uint32_t>());
    uint32_t remaining = 0, error = 0;
    for (uint32_t index = 0; index < maskWords; ++index) {
        remaining |= activeWords[index];
        error |= errorWords[index];
    }
    if (error != 0) return false;
    if (remaining == 0) return true;
    const auto nextOffsets = Pointer(offsets);
    for (uint32_t index = 0; index < count; ++index) {
        if (!(activeWords[index / 32] & (1U << (index % 32)))) continue;
        int32_t selected = resultValues[index];
        bool terminated = false;
        for (uint32_t probe = rounds; probe < limit; ++probe) {
            const uint32_t position = nextOffsets[index] / 2 + probe - rounds;
            const int32_t slot = directoryValues[position & (width - 1)];
            if (slot == ResidentDirectory::kEmpty) { terminated = true; break; }
            if (slot == ResidentDirectory::kTombstone) continue;
            if (identityValues[slot] < 0) return false;
            if (identityValues[slot] == keyValues[index] && eligibleValues[slot] && slot < selected)
                selected = slot;
        }
        if (!terminated) return false;
        resultValues[index] = selected;
    }
    return true;
}

}
