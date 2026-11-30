#pragma once

#include "compact_hash.h"

namespace FsaA3LiveIdentityPack {
using namespace AscendC;

constexpr uint32_t kTile = 1024;
constexpr uint32_t kUsedBytes = 33024;
constexpr uint32_t kTransientBytes = 65536;
static_assert(kUsedBytes <= kTransientBytes);

struct Scratch {
    LocalTensor<uint8_t> memory;
    __aicore__ inline LocalTensor<int64_t> Keys() const { return memory.ReinterpretCast<int64_t>(); }
    __aicore__ inline LocalTensor<uint32_t> Low() const { return memory[8192].ReinterpretCast<uint32_t>(); }
    __aicore__ inline LocalTensor<uint32_t> High() const { return memory[12288].ReinterpretCast<uint32_t>(); }
    __aicore__ inline LocalTensor<int32_t> Indices() const { return memory[16384].ReinterpretCast<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> Slots() const { return memory[20480].ReinterpretCast<int32_t>(); }
    __aicore__ inline LocalTensor<uint32_t> PackedLow() const { return memory[24576].ReinterpretCast<uint32_t>(); }
    __aicore__ inline LocalTensor<uint32_t> PackedHigh() const { return memory[28672].ReinterpretCast<uint32_t>(); }
    __aicore__ inline LocalTensor<uint32_t> Shifted() const { return memory[12288].ReinterpretCast<uint32_t>(); }
    __aicore__ inline LocalTensor<uint16_t> Temporary() const { return memory[16384].ReinterpretCast<uint16_t>(); }
    __aicore__ inline LocalTensor<uint32_t> Work() const { return memory.ReinterpretCast<uint32_t>(); }
    __aicore__ inline LocalTensor<uint32_t> Predicate() const { return memory[32768].ReinterpretCast<uint32_t>(); }
    __aicore__ inline LocalTensor<uint32_t> Hashes() const { return memory[4096].ReinterpretCast<uint32_t>(); }
};

__aicore__ inline uint32_t Pack(Scratch scratch, uint32_t count, int32_t slotBase) {
    if (count == 0 || count > kTile) return 0;
    const uint32_t padded = (count + 63) / 64 * 64;
    auto keys = reinterpret_cast<__ubuf__ int64_t *>(scratch.Keys().GetPhyAddr());
    for (uint32_t index = count; index < padded; ++index) keys[index] = -1;
    auto indices = reinterpret_cast<__ubuf__ int32_t *>(scratch.Indices().GetPhyAddr());
    for (uint32_t index = 0; index < 8; ++index) indices[index] = slotBase + index;
    SetFlag<HardEvent::S_V>(5);
    WaitFlag<HardEvent::S_V>(5);
    for (uint32_t filled = 8; filled < padded; filled *= 2) {
        const uint32_t length = padded - filled < filled ? padded - filled : filled;
        Adds(scratch.Indices()[filled], scratch.Indices(), int32_t(filled), length);
        PipeBarrier<PIPE_V>();
    }
    uint64_t selected = 0;
    GatherMask(scratch.Low(), scratch.Keys().ReinterpretCast<uint32_t>(), uint8_t{1},
        true, padded * 2, GatherMaskParams(1, 1, 8, 0), selected);
    GatherMask(scratch.High(), scratch.Keys().ReinterpretCast<uint32_t>(), uint8_t{2},
        true, padded * 2, GatherMaskParams(1, 1, 8, 0), selected);
    PipeBarrier<PIPE_V>();
    ShiftRight(scratch.Work(), scratch.High(), uint32_t{31}, padded);
    PipeBarrier<PIPE_V>();
    CompareScalar(scratch.Predicate().ReinterpretCast<uint8_t>(),
        scratch.Work().ReinterpretCast<int32_t>(), int32_t{0}, CMPMODE::EQ, padded);
    PipeBarrier<PIPE_V>();
    GatherMask(scratch.Slots(), scratch.Indices(), scratch.Predicate(), true,
        padded, GatherMaskParams(1, 1, 8, 1), selected);
    GatherMask(scratch.PackedLow(), scratch.Low(), scratch.Predicate(), true,
        padded, GatherMaskParams(1, 1, 8, 1), selected);
    GatherMask(scratch.PackedHigh(), scratch.High(), scratch.Predicate(), true,
        padded, GatherMaskParams(1, 1, 8, 1), selected);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
    return uint32_t(selected);
}

__aicore__ inline void Hash(Scratch scratch, uint32_t live) {
    if (live == 0) return;
    SetFlag<HardEvent::S_V>(5);
    WaitFlag<HardEvent::S_V>(5);
    Adds(scratch.Hashes().ReinterpretCast<int32_t>(),
        scratch.PackedLow().ReinterpretCast<int32_t>(), int32_t{0}, live);
    Adds(scratch.Work().ReinterpretCast<int32_t>(),
        scratch.PackedHigh().ReinterpretCast<int32_t>(), int32_t{0}, live);
    PipeBarrier<PIPE_V>();
    FsaA3CompactHash::Mix(scratch.Work(), scratch.Shifted(), scratch.Temporary(), live);
    FsaA3CompactHash::XorInPlace(scratch.Hashes(), scratch.Work(), scratch.Temporary(), live);
    FsaA3CompactHash::Mix(scratch.Hashes(), scratch.Shifted(), scratch.Temporary(), live);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
}
}
