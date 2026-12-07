#pragma once

#include "dma.h"
#include "resident_directory_kernel.h"
#include "mutable_directory.h"
#include "compact_directory.h"
#include "pooled_map_copy.h"
#include "packed_ready.h"
#include "miss_compact.h"
#include "victim_blocks.h"
#include "classify_slots.h"
#include "parallel_lookup.h"
#include "../../fsa_attention/op_kernel/arch35/fsa_prepared_plan.h"

namespace FsaA3ClosedPlan {
using namespace AscendC;

constexpr uint32_t kColumns = 2080;
constexpr uint32_t kWorkspaceBytes = 64 * 1024;
constexpr uint32_t kMaxWidth = 16384;
constexpr uint32_t kIndexBits = 14;
constexpr uint32_t kIndexMask = (1U << kIndexBits) - 1;
constexpr uint32_t kMissing = 1U << 16;
constexpr uint32_t kPooledBodyColumns = 2048;
constexpr uint32_t kRowWorkStride = 8;
constexpr uint32_t kRowWorkWords = (FsaA3ParallelLookup::kQueryRows + 1) * kRowWorkStride;
constexpr int32_t kRowsPending = -2;
constexpr uint32_t kIndependentRows = 1U << 2;

struct Inputs {
    __gm__ const int64_t *physical;
    __gm__ const int32_t *ends;
    __gm__ const int64_t *owners;
    __gm__ const bool *stable;
    __gm__ const int32_t *logical;
    __gm__ const int32_t *lengths;
    __gm__ const int64_t *identity;
    __gm__ const bool *allocated;
    __gm__ const bool *payload;
    __gm__ const bool *reusable;
    __gm__ const int32_t *inflight;
    __gm__ const bool *blocked;
    __gm__ const int8_t *release;
    __gm__ const int64_t *generation;
    __gm__ const int64_t *epoch;
    __gm__ const int64_t *version;
    __gm__ const int64_t *serial;
    __gm__ const int32_t *directory;
    __gm__ const int64_t *control;
};

struct Outputs {
    __gm__ int64_t *unionKeys;
    __gm__ int32_t *unionSlots;
    __gm__ int32_t *unionOwners;
    __gm__ bool *unionMiss;
    __gm__ bool *unionCache;
    __gm__ int32_t *counts;
    __gm__ bool *overflow;
    __gm__ int64_t *victims;
    __gm__ int32_t *ready;
    __gm__ int32_t *status;
    __gm__ int64_t *completion;
    __gm__ int64_t *counters;
    __gm__ int32_t *rowUnion;
    __gm__ int32_t *safe;
    __gm__ int16_t *membership;
    __gm__ int32_t *selectionTable;
    __gm__ int32_t *selectionStatus;
    __gm__ int32_t *rowRequests;
};

struct Geometry {
    uint32_t batches, rows, topk, width, capacity, requests, routes, statusStride;
    uint32_t directoryWidth;
    int64_t hostTokens;
};

struct Scratch {
    LocalTensor<uint32_t> hash;
    LocalTensor<uint8_t> memory;

    __aicore__ inline LocalTensor<int64_t> Keys() const { return memory.ReinterpretCast<int64_t>(); }
    __aicore__ inline LocalTensor<int32_t> Map() const { return memory[16640].ReinterpretCast<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> Integers() const { return memory[24960].ReinterpretCast<int32_t>(); }
    __aicore__ inline LocalTensor<uint8_t> Stability() const { return memory[33280]; }
    __aicore__ inline LocalTensor<int16_t> Plan() const { return memory[35360].ReinterpretCast<int16_t>(); }
    __aicore__ inline LocalTensor<uint32_t> Protected() const { return memory[39520].ReinterpretCast<uint32_t>(); }
    __aicore__ inline LocalTensor<uint8_t> Allocated() const { return memory[41568]; }
    __aicore__ inline LocalTensor<uint8_t> Flags() const { return memory[58208]; }
    __aicore__ inline LocalTensor<int64_t> Small() const { return memory[60288].ReinterpretCast<int64_t>(); }
    __aicore__ inline LocalTensor<uint32_t> Cacheable() const { return memory[60416].ReinterpretCast<uint32_t>(); }
};

template<class Value>
__aicore__ inline __ubuf__ Value *Pointer(LocalTensor<Value> tensor) {
    return reinterpret_cast<__ubuf__ Value *>(tensor.GetPhyAddr());
}

__aicore__ inline bool SameKeys(Scratch scratch, uint32_t count) {
#ifdef FSA_A3_CONTROL_CPU_TEST
    const auto current = Pointer(scratch.Keys());
    const auto previous = Pointer(scratch.Allocated().ReinterpretCast<int64_t>());
    for (uint32_t index = 0; index < count; ++index)
        if (current[index] != previous[index]) return false;
    return true;
#else
    auto left = scratch.Map().ReinterpretCast<float>();
    auto right = scratch.Integers().ReinterpretCast<float>();
    auto temporary = scratch.Plan().ReinterpretCast<float>();
    auto result = scratch.Small().ReinterpretCast<float>();
    constexpr uint32_t tile = 1024;
    for (uint32_t offset = 0; offset < count * 4; offset += tile) {
        const uint32_t remaining = count * 4 - offset;
        const uint32_t size = remaining < tile ? remaining : tile;
        SetFlag<HardEvent::S_V>(5);
        WaitFlag<HardEvent::S_V>(5);
        Cast(left, scratch.Keys().ReinterpretCast<int16_t>()[offset], RoundMode::CAST_NONE, size);
        Cast(right, scratch.Allocated().ReinterpretCast<int16_t>()[offset], RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Sub(left, left, right, size);
        PipeBarrier<PIPE_V>();
        Abs(left, left, size);
        PipeBarrier<PIPE_V>();
        ReduceMax(result, left, temporary, int32_t(size), false);
        SetFlag<HardEvent::V_S>(5);
        WaitFlag<HardEvent::V_S>(5);
        if (result.GetValue(0) != 0.0f) return false;
    }
    return true;
#endif
}

__aicore__ inline bool AllStableColumns(Scratch scratch, uint32_t count) {
#ifdef FSA_A3_CONTROL_CPU_TEST
    const auto stable = Pointer(scratch.Stability());
    for (uint32_t index = 0; index < count; ++index)
        if (stable[index] != 1) return false;
    return true;
#else
    const uint32_t pairs = count / 2;
    auto converted = scratch.Map().ReinterpretCast<float>();
    auto temporary = scratch.Integers().ReinterpretCast<float>();
    auto result = scratch.Small().ReinterpretCast<float>();
    constexpr uint32_t tile = 1024;
    for (uint32_t offset = 0; offset < pairs; offset += tile) {
        const uint32_t remaining = pairs - offset;
        const uint32_t size = remaining < tile ? remaining : tile;
        SetFlag<HardEvent::S_V>(5);
        WaitFlag<HardEvent::S_V>(5);
        Cast(converted, scratch.Stability().ReinterpretCast<int16_t>()[offset], RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Adds(converted, converted, -257.0f, size);
        PipeBarrier<PIPE_V>();
        Abs(converted, converted, size);
        PipeBarrier<PIPE_V>();
        ReduceMax(result, converted, temporary, int32_t(size), false);
        SetFlag<HardEvent::V_S>(5);
        WaitFlag<HardEvent::V_S>(5);
        if (result.GetValue(0) != 0.0f) return false;
    }
    return count % 2 == 0 || Pointer(scratch.Stability())[count - 1] == 1;
#endif
}

__aicore__ inline bool SameBodyMap(Scratch scratch) {
#ifdef FSA_A3_CONTROL_CPU_TEST
    const auto current = Pointer(scratch.Map());
    const auto previous = Pointer(scratch.Allocated().ReinterpretCast<int32_t>());
    for (uint32_t index = 0; index < 2048; ++index)
        if (current[index] != previous[index]) return false;
    return true;
#else
    auto left = scratch.Keys().ReinterpretCast<float>();
    auto right = left[1024];
    auto temporary = left[2048];
    auto result = scratch.Small().ReinterpretCast<float>();
    for (uint32_t offset = 0; offset < 4096; offset += 1024) {
        SetFlag<HardEvent::S_V>(5);
        WaitFlag<HardEvent::S_V>(5);
        Cast(left, scratch.Map().ReinterpretCast<int16_t>()[offset], RoundMode::CAST_NONE, 1024);
        Cast(right, scratch.Allocated().ReinterpretCast<int16_t>()[offset], RoundMode::CAST_NONE, 1024);
        PipeBarrier<PIPE_V>();
        Sub(left, left, right, 1024);
        PipeBarrier<PIPE_V>();
        Abs(left, left, 1024);
        PipeBarrier<PIPE_V>();
        ReduceMax(result, left, temporary, int32_t{1024}, false);
        SetFlag<HardEvent::V_S>(5);
        WaitFlag<HardEvent::V_S>(5);
        if (result.GetValue(0) != 0.0f) return false;
    }
    return true;
#endif
}

__aicore__ inline uint32_t GenerateContiguousBody(Scratch scratch) {
#ifdef FSA_A3_CONTROL_CPU_TEST
    const auto packed = Pointer(scratch.hash);
    auto plan = Pointer(scratch.Plan());
    uint32_t missing = 0;
    for (uint32_t column = 0; column < kPooledBodyColumns; ++column) {
        const int32_t slot = int32_t(packed[column] & 65535U) + 1;
        const int32_t miss = (packed[column] & kMissing) != 0;
        plan[column] = int16_t(slot * (1 - 2 * miss));
        missing += miss;
    }
    return missing;
#else
    const auto packed = scratch.hash.ReinterpretCast<int16_t>();
    auto signs = scratch.Keys().ReinterpretCast<int16_t>();
    auto counts = signs[kPooledBodyColumns].ReinterpretCast<float>();
    auto temporary = counts[kPooledBodyColumns];
    auto result = scratch.Small().ReinterpretCast<float>();
    auto plan = scratch.Plan();
    uint64_t selected = 0;
    SetFlag<HardEvent::S_V>(5);
    WaitFlag<HardEvent::S_V>(5);
    GatherMask(plan, packed, uint8_t{1}, true,
        2 * kPooledBodyColumns, GatherMaskParams(1, 1, 8, 0), selected);
    GatherMask(signs, packed, uint8_t{2}, true,
        2 * kPooledBodyColumns, GatherMaskParams(1, 1, 8, 0), selected);
    PipeBarrier<PIPE_V>();
    Cast(counts, signs, RoundMode::CAST_NONE, kPooledBodyColumns);
    Adds(plan, plan, int16_t{1}, kPooledBodyColumns);
    PipeBarrier<PIPE_V>();
    Muls(signs, signs, int16_t{-2}, kPooledBodyColumns);
    ReduceSum(result, counts, temporary, int32_t(kPooledBodyColumns));
    PipeBarrier<PIPE_V>();
    Adds(signs, signs, int16_t{1}, kPooledBodyColumns);
    PipeBarrier<PIPE_V>();
    Mul(plan, plan, signs, kPooledBodyColumns);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
    return uint32_t(int32_t(result.GetValue(0)));
#endif
}

template<class Value>
__aicore__ inline void FillStore(__gm__ Value *destination, LocalTensor<Value> local,
    uint32_t count, uint32_t chunk, Value value) {
    const uint32_t size = count < chunk ? count : chunk;
    auto values = Pointer(local);
    if (!FsaA3Dma::FillConstant(local, size, value))
        for (uint32_t index = 0; index < size; ++index) values[index] = value;
    for (uint32_t begin = 0; begin < count; begin += chunk) {
        const uint32_t length = count - begin < chunk ? count - begin : chunk;
        FsaA3Dma::Store(destination + begin, local, length);
    }
}

__aicore__ inline int32_t Lookup(const Inputs &input, const Geometry &g,
    uint32_t owner, int64_t key, __ubuf__ const int32_t *snapshot = nullptr) {
    const auto entries = input.directory + uint64_t(owner) * g.directoryWidth;
    const uint64_t base = uint64_t(owner) * g.capacity;
    const uint32_t start = ResidentDirectory::KeyHash(key);
    int32_t minimum = static_cast<int32_t>(g.capacity);
    const uint32_t limit = g.directoryWidth < 128 ? g.directoryWidth : 128;
    for (uint32_t probe = 0; probe < limit; ++probe) {
        const uint32_t bucket = (start + probe) & (g.directoryWidth - 1);
        const int32_t slot = snapshot != nullptr ? snapshot[bucket] : entries[bucket];
        if (slot == ResidentDirectory::kEmpty) return minimum;
        if (slot == ResidentDirectory::kTombstone) continue;
        if (slot < 0 || uint32_t(slot) >= g.capacity) return -1;
        const int64_t found = input.identity[base + slot];
        if (found < 0) return -1;
        if (found == key && input.allocated[base + slot] && input.payload[base + slot] &&
            input.reusable[base + slot] && slot < minimum) minimum = slot;
    }
    return -1;
}

__aicore__ inline bool LookupResidentTile(const Inputs &input, const Geometry &g,
    uint32_t owner, uint32_t count, Scratch scratch, __gm__ const int64_t *keySource = nullptr,
    bool unionKeysValidated = false) {
    const int32_t compact = FsaA3CompactDirectory::Lookup(input, g, owner, count, keySource,
        scratch, unionKeysValidated);
    if (compact != 0) return compact > 0;
    const uint32_t hashWords = 2 * g.width > g.directoryWidth ? 2 * g.width : g.directoryWidth;
    if (count == 0 || count > kColumns || g.capacity == 0 || g.capacity % 128 != 0 ||
        g.capacity > kMaxWidth || g.capacity > 60416 - 41568 ||
        uint64_t(g.capacity) * 10 > uint64_t(hashWords) * 4) return false;
    const auto keys = Pointer(scratch.Keys());
    const auto cacheable = Pointer(scratch.Cacheable());
    auto identities = scratch.hash.ReinterpretCast<int64_t>();
    const auto identity = Pointer(identities);
    const auto eligible = Pointer(scratch.Allocated());
    const uint64_t ownerBase = uint64_t(owner) * g.capacity;
    FsaA3Dma::Load(identities, input.identity + ownerBase, g.capacity);
    auto payload = scratch.hash.ReinterpretCast<uint8_t>()[g.capacity * 8];
    auto reusable = scratch.hash.ReinterpretCast<uint8_t>()[g.capacity * 9];
    FsaA3Dma::Load(scratch.Allocated(), reinterpret_cast<__gm__ const uint8_t *>(input.allocated) + ownerBase, g.capacity);
    FsaA3Dma::Load(payload, reinterpret_cast<__gm__ const uint8_t *>(input.payload) + ownerBase, g.capacity);
    FsaA3Dma::Load(reusable, reinterpret_cast<__gm__ const uint8_t *>(input.reusable) + ownerBase, g.capacity);
    FsaA3Dma::IntersectFlags(scratch.Allocated(), payload, reusable, g.capacity);
    auto slots = Pointer(scratch.Integers());
    const auto directory = input.directory + uint64_t(owner) * g.directoryWidth;
    const uint32_t bound = g.directoryWidth < 128 ? g.directoryWidth : 128;
    for (uint32_t index = 0; index < count; ++index) {
        slots[index] = g.capacity;
        if (!(cacheable[index / 32] & (1U << (index % 32)))) continue;
        const uint32_t start = ResidentDirectory::KeyHash(keys[index]);
        bool complete = false;
        for (uint32_t probe = 0; probe < bound; ++probe) {
            const int32_t slot = directory[(start + probe) & (g.directoryWidth - 1)];
            if (slot == ResidentDirectory::kEmpty) { complete = true; break; }
            if (slot == ResidentDirectory::kTombstone) continue;
            if (slot < 0 || uint32_t(slot) >= g.capacity || identity[slot] < 0) return false;
            if (identity[slot] == keys[index] && eligible[slot] && slot < slots[index])
                slots[index] = slot;
        }
        if (!complete) return false;
    }
    return true;
}

__aicore__ inline bool TryDirectColumns(const Inputs &input, const Outputs &output,
    const Geometry &g, uint32_t batch, uint32_t begin, uint32_t end,
    uint32_t owner, Scratch scratch, uint32_t &missing) {
    if (g.topk > g.capacity) return false;
    for (uint32_t row = begin; row < end; ++row) {
        const uint64_t offset = uint64_t(row) * g.topk;
        FsaA3Dma::Load(scratch.Stability(), reinterpret_cast<__gm__ const uint8_t *>(input.stable) + offset, g.topk);
        if (!AllStableColumns(scratch, g.topk)) return false;
        FsaA3Dma::Load(scratch.Keys(), input.physical + offset, g.topk);
        if (row == begin && end - begin > 1)
            FsaA3Dma::Load(scratch.Allocated().ReinterpretCast<int64_t>(), input.physical + offset, g.topk);
        if (row != begin && !SameKeys(scratch, g.topk)) return false;
    }
    if (end - begin > 1)
        FsaA3Dma::Load(scratch.Keys(), input.physical + uint64_t(begin) * g.topk, g.topk);
    auto cacheable = Pointer(scratch.Cacheable());
    for (uint32_t index = 0; index < (g.topk + 31) / 32; ++index) cacheable[index] = UINT32_MAX;
    if (!LookupResidentTile(input, g, owner, g.topk, scratch,
        input.physical + uint64_t(begin) * g.topk)) return false;
    auto protectedSlots = Pointer(scratch.Protected());
    for (uint32_t index = 0; index < (g.capacity + 31) / 32; ++index) protectedSlots[index] = 0;
    const auto keys = Pointer(scratch.Keys());
    const auto slots = Pointer(scratch.Integers());
    auto hash = Pointer(scratch.hash);
    uint32_t hashWords = 2;
    while (hashWords < 2 * g.topk) hashWords *= 2;
    uint32_t misses = 0;
    for (uint32_t column = 0; column < g.topk; ++column) {
        if (keys[column] < 0 || keys[column] == INT64_MAX || keys[column] >= g.hostTokens) return false;
        const uint32_t slot = uint32_t(slots[column]);
        if (slot < g.capacity) {
            const uint32_t bit = 1U << (slot % 32);
            if (protectedSlots[slot / 32] & bit) return false;
            protectedSlots[slot / 32] |= bit;
            continue;
        }
        if (slot != g.capacity) return false;
        if (misses == 0) FsaA3Dma::Fill32(scratch.hash, hashWords, UINT32_MAX);
        uint32_t bucket = ResidentDirectory::KeyHash(keys[column]) & (hashWords - 1);
        bool inserted = false;
        for (uint32_t probe = 0; probe < hashWords; ++probe) {
            const uint32_t previous = hash[bucket];
            if (previous == UINT32_MAX) {
                hash[bucket] = column;
                inserted = true;
                break;
            }
            if (keys[previous] == keys[column]) return false;
            bucket = (bucket + 1) & (hashWords - 1);
        }
        if (!inserted) return false;
        ++misses;
    }
    const uint64_t unionBase = uint64_t(batch) * g.width;
    FsaA3Dma::Store(output.unionKeys + unionBase, scratch.Keys(), g.topk);
    FsaA3Dma::Store(output.unionSlots + unionBase, scratch.Integers(), g.topk);
    auto map = Pointer(scratch.Map());
    auto flags = Pointer(scratch.Flags());
    for (uint32_t column = 0; column < g.topk; ++column) {
        map[column] = begin * g.topk + column;
        flags[column] = uint32_t(slots[column]) == g.capacity;
    }
    FsaA3Dma::Store(output.unionOwners + unionBase, scratch.Map(), g.topk);
    FsaA3Dma::Store(reinterpret_cast<__gm__ uint8_t *>(output.unionMiss) + unionBase, scratch.Flags(), g.topk);
    for (uint32_t column = 0; column < g.topk; ++column) {
        map[column] = column;
        flags[column] = 1;
    }
    FsaA3Dma::Store(reinterpret_cast<__gm__ uint8_t *>(output.unionCache) + unionBase, scratch.Flags(), g.topk);
    for (uint32_t row = begin; row < end; ++row)
        FsaA3Dma::Store(output.rowUnion + uint64_t(row) * g.topk, scratch.Map(), g.topk);
    missing = misses;
    return true;
}

__aicore__ inline uint32_t PooledColumn(uint32_t unit) {
    return unit < 512 ? unit * 4 : 2048 + unit - 512;
}

__aicore__ inline uint32_t PooledHash(int64_t key) {
    return ResidentDirectory::KeyHash(key) ^ 0x9e3779b9U;
}

__aicore__ inline void ClearUnstableQuad(__ubuf__ uint32_t *cacheable,
    __ubuf__ const uint8_t *stable, uint32_t column, uint32_t index) {
    const auto words = reinterpret_cast<__ubuf__ const uint32_t *>(stable);
    if (words[column / 4] == 0x01010101U) return;
    for (uint32_t lane = 0; lane < 4; ++lane) {
        if (stable[column + lane]) continue;
        const uint32_t selected = index + lane;
        cacheable[selected / 32] &= ~(1U << (selected % 32));
    }
}

struct PooledTailQuads {
    static constexpr uint32_t kBuckets = 32;
    __ubuf__ int64_t *keys;
    __ubuf__ uint32_t *lanes;

    __aicore__ inline uint32_t Find(int64_t key, uint32_t hash) const {
        uint32_t bucket = hash & (kBuckets - 1);
        while (keys[bucket] != -1 && keys[bucket] != key)
            bucket = (bucket + 1) & (kBuckets - 1);
        return bucket;
    }
};

__aicore__ inline bool ReusePooledBody(Scratch scratch, __ubuf__ uint32_t *destination,
    __ubuf__ const uint32_t *source) {
    if (!AllStableColumns(scratch, 2048) || !SameKeys(scratch, 2048)) return false;
    const auto hash = Pointer(scratch.hash);
    FsaA3PooledMapCopy::Copy(scratch.hash[uint32_t(destination - hash)],
        scratch.hash[uint32_t(source - hash)]);
    return true;
}

__aicore__ inline void GeneratePooledBodyMetadata(Scratch scratch, int32_t rowOffset) {
    auto map = scratch.Map();
    auto owners = scratch.Integers();
#ifdef FSA_A3_CONTROL_CPU_TEST
    for (uint32_t column = 0; column < kPooledBodyColumns; ++column) {
        map.SetValue(column, int32_t(column));
        owners.SetValue(column, rowOffset + int32_t(column));
    }
#else
    for (uint32_t column = 0; column < 8; ++column) map.SetValue(column, int32_t(column));
    SetFlag<HardEvent::S_V>(5);
    WaitFlag<HardEvent::S_V>(5);
    for (uint32_t filled = 8; filled < kPooledBodyColumns; filled *= 2) {
        Adds(map[filled], map, int32_t(filled), filled);
        PipeBarrier<PIPE_V>();
    }
    Adds(owners, map, rowOffset, kPooledBodyColumns);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
#endif
}

__aicore__ inline uint32_t FindPooledQuad(const __ubuf__ int64_t *keys,
    const __ubuf__ uint32_t *quads, uint32_t buckets, int64_t key) {
    const uint32_t mask = buckets - 1;
    uint32_t bucket = PooledHash(key) & mask;
    while (quads[bucket] != UINT32_MAX && keys[quads[bucket]] != key)
        bucket = (bucket + 1) & mask;
    return bucket;
}

__aicore__ inline bool TryUniquePooledRow(const Inputs &input, const Outputs &output,
    const Geometry &geometry, uint32_t batch, uint32_t row, Scratch scratch,
    uint32_t &unique) {
    // At most 512 body quads occupy this table. Keep a column index so probes
    // compare the full physical key across disjoint host pages.
    constexpr uint32_t quadBuckets = 2048;
    if (geometry.width < 2051 || geometry.capacity < kPooledBodyColumns) return false;
    const uint64_t rowOffset = uint64_t(row) * geometry.topk;
    FsaA3Dma::Load(scratch.Keys(), input.physical + rowOffset, geometry.topk);
    FsaA3Dma::Load(scratch.Stability(),
        reinterpret_cast<__gm__ const uint8_t *>(input.stable) + rowOffset, geometry.topk);
    FsaA3Dma::Fill32(scratch.hash, quadBuckets, UINT32_MAX);
    const auto keys = Pointer(scratch.Keys());
    const auto stable = Pointer(scratch.Stability());
    auto quads = Pointer(scratch.hash);
    for (uint32_t column = 0; column < kPooledBodyColumns; column += 4) {
        const int64_t key = keys[column];
        if (key < 0 || (key & 3) != 0 || key > geometry.hostTokens - 4) return false;
        for (uint32_t offset = 1; offset < 4; ++offset)
            if (keys[column + offset] != key + offset) return false;
        const uint32_t bucket = FindPooledQuad(keys, quads, quadBuckets, key);
        if (quads[bucket] != UINT32_MAX) return false;
        quads[bucket] = column;
    }
    uint32_t selected = kPooledBodyColumns;
    for (uint32_t column = kPooledBodyColumns; column < geometry.topk; ++column) {
        const int64_t key = keys[column];
        if (key < -1 || key >= geometry.hostTokens) return false;
        if (key < 0) continue;
        const int64_t quad = key - (key & 3);
        if (quads[FindPooledQuad(keys, quads, quadBuckets, quad)] != UINT32_MAX) return false;
        for (uint32_t previous = kPooledBodyColumns; previous < column; ++previous)
            if (keys[previous] == key) return false;
        ++selected;
    }
    if (selected > geometry.capacity) return false;
    FsaA3Dma::Fill32(scratch.Cacheable(), (geometry.width + 31) / 32, UINT32_MAX);
    auto cacheable = Pointer(scratch.Cacheable());
    for (uint32_t column = 0; column < kPooledBodyColumns; column += 4)
        ClearUnstableQuad(cacheable, stable, column, column);
    GeneratePooledBodyMetadata(scratch, int32_t(rowOffset));
    auto map = Pointer(scratch.Map());
    auto owners = Pointer(scratch.Integers());
    selected = kPooledBodyColumns;
    for (uint32_t column = kPooledBodyColumns; column < geometry.topk; ++column) {
        const int64_t key = keys[column];
        map[column] = key < 0 ? -1 : int32_t(selected);
        if (key < 0) continue;
        if (!stable[column]) cacheable[selected / 32] &= ~(1U << (selected % 32));
        keys[selected] = key;
        owners[selected++] = int32_t(rowOffset + column);
    }
    const uint64_t unionBase = uint64_t(batch) * geometry.width;
    FsaA3Dma::Store(output.rowUnion + rowOffset, scratch.Map(), geometry.topk);
    FsaA3Dma::Store(output.unionKeys + unionBase, scratch.Keys(), selected);
    FsaA3Dma::Store(output.unionOwners + unionBase, scratch.Integers(), selected);
    unique = selected;
    return true;
}

__aicore__ inline bool TryPooledUnion(const Inputs &input, const Outputs &output,
    const Geometry &geometry, uint32_t batch, uint32_t begin, uint32_t end,
    Scratch scratch, uint32_t &unique, bool &sharedColumns, bool &contiguousFirstBody, bool &reusedBody) {
    constexpr uint32_t unitsPerRow = 515;
    constexpr uint32_t mapStride = 520;
    constexpr uint32_t representative = 1U << 31;
    constexpr uint32_t splitQuad = 1U << 30;
    const uint32_t rows = end - begin;
    const uint32_t units = rows * unitsPerRow;
    uint32_t hashSize = 2;
    while (hashSize < 2 * units) hashSize *= 2;
    const uint32_t keysOffset = hashSize + rows * mapStride;
    if (keysOffset + 2 * units > 2 * geometry.width) return false;
    auto hash = Pointer(scratch.hash);
    auto mappings = hash + hashSize;
    auto groupKeys = Pointer(scratch.hash[keysOffset].ReinterpretCast<int64_t>());
    auto cacheable = Pointer(scratch.Cacheable());
    auto tailScratch = scratch.Protected();
    PooledTailQuads tailQuads{Pointer(tailScratch.ReinterpretCast<int64_t>()),
        Pointer(tailScratch[PooledTailQuads::kBuckets * 2])};
    FsaA3Dma::Fill32(tailScratch, PooledTailQuads::kBuckets * 6, UINT32_MAX);
    uint64_t tailFilter = 0;
    for (uint32_t row = begin; row < end; ++row) {
        FsaA3Dma::Load(scratch.Keys(), input.physical + uint64_t(row) * geometry.topk +
            kPooledBodyColumns, geometry.topk - kPooledBodyColumns);
        const auto tail = Pointer(scratch.Keys());
        for (uint32_t column = 0; column < geometry.topk - kPooledBodyColumns; ++column) {
            if (tail[column] < 0) continue;
            const int64_t base = tail[column] & ~int64_t{3};
            const uint32_t groupHash = PooledHash(base);
            tailFilter |= uint64_t{1} << (groupHash & 63U);
            tailQuads.keys[tailQuads.Find(base, groupHash)] = base;
        }
    }
    FsaA3Dma::Fill32(scratch.hash, hashSize, UINT32_MAX);
    for (uint32_t index = 0; index < (geometry.width + 31) / 32; ++index)
        cacheable[index] = UINT32_MAX;
    uint32_t count = 0;
    uint32_t referenceRow = UINT32_MAX;
    uint32_t bodyReferences[6];
    bool shared = true;
    bool firstBody = false;
    const uint32_t limit = geometry.width < geometry.capacity ? geometry.width : geometry.capacity;
    for (uint32_t row = begin; row < end; ++row) {
        const uint64_t rowOffset = uint64_t(row) * geometry.topk;
        FsaA3Dma::Load(scratch.Keys(), input.physical + rowOffset, geometry.topk);
        FsaA3Dma::Load(scratch.Stability(), reinterpret_cast<__gm__ const uint8_t *>(input.stable) + rowOffset, geometry.topk);
        const auto keys = Pointer(scratch.Keys());
        const auto stable = Pointer(scratch.Stability());
        const bool reused = referenceRow != UINT32_MAX && ReusePooledBody(scratch,
            mappings + (row - begin) * mapStride, mappings + (referenceRow - begin) * mapStride);
        reusedBody |= reused;
        bodyReferences[row - begin] = reused ? referenceRow : UINT32_MAX;
        for (uint32_t unit = reused ? 512 : 0; unit < unitsPerRow; ++unit) {
            const uint32_t column = PooledColumn(unit);
            const uint32_t width = unit < 512 ? 4 : 1;
            const uint32_t occurrence = (row - begin) * unitsPerRow + unit;
            const uint32_t mapPosition = (row - begin) * mapStride + unit;
            const int64_t key = keys[column];
            groupKeys[occurrence] = key;
            if (key < -1 || key >= geometry.hostTokens ||
                (width == 4 && key >= 0 && ((key & 3) != 0 || key > geometry.hostTokens - 4)))
                return false;
            for (uint32_t offset = 1; offset < width; ++offset)
                if (keys[column + offset] != (key < 0 ? -1 : key + offset)) return false;
            if (row != begin && groupKeys[unit] != key)
                shared = false;
            mappings[mapPosition] = UINT32_MAX;
            if (key < 0) continue;
            const uint32_t firstLane = uint32_t(key) & 3U;
            const int64_t base = key - firstLane;
            const uint32_t groupHash = PooledHash(base);
            if ((tailFilter & (uint64_t{1} << (groupHash & 63U))) != 0) {
                const uint32_t quad = tailQuads.Find(base, groupHash);
                if (tailQuads.keys[quad] == base) {
                    mappings[mapPosition] = splitQuad | quad;
                    for (uint32_t offset = 0; offset < width; ++offset) {
                        const uint32_t positionInQuad = quad * 4 + firstLane + offset;
                        uint32_t lane = tailQuads.lanes[positionInQuad];
                        if (lane == UINT32_MAX) {
                            if (count == limit) return false;
                            const uint32_t position = (row - begin) * geometry.topk + column + offset;
                            lane = count++ | (position << kIndexBits);
                            tailQuads.lanes[positionInQuad] = lane;
                        }
                        const uint32_t selected = lane & kIndexMask;
                        if (!stable[column + offset])
                            cacheable[selected / 32] &= ~(1U << (selected % 32));
                    }
                    continue;
                }
            }
            uint32_t bucket = groupHash & (hashSize - 1);
            bool found = false;
            for (uint32_t probe = 0; probe < hashSize; ++probe) {
                const uint32_t previous = hash[bucket];
                if (previous == UINT32_MAX) {
                    if (count + width > limit) return false;
                    mappings[mapPosition] = count | representative;
                    hash[bucket] = occurrence;
                    count += width;
                    found = true;
                    break;
                }
                const uint32_t previousUnit = previous % unitsPerRow;
                if (groupKeys[previous] == key) {
                    mappings[mapPosition] = mappings[previous / unitsPerRow * mapStride + previousUnit] & ~representative;
                    found = true;
                    break;
                }
                bucket = (bucket + 1) & (hashSize - 1);
            }
            if (!found) return false;
            const uint32_t selected = mappings[mapPosition] & ~representative;
            ClearUnstableQuad(cacheable, stable, column, selected);
        }
        if (row == begin) firstBody = count >= kPooledBodyColumns;
        if (!reused && row + 1 < end && AllStableColumns(scratch, 2048)) {
            FsaA3Dma::Load(scratch.Allocated().ReinterpretCast<int64_t>(), input.physical + rowOffset, 2048);
            referenceRow = row;
        }
    }
    const uint64_t unionBase = uint64_t(batch) * geometry.width;
    uint32_t published = 0;
    for (uint32_t row = begin; row < end; ++row) {
        const uint64_t rowOffset = uint64_t(row) * geometry.topk;
        FsaA3Dma::Load(scratch.Keys(), input.physical + rowOffset, geometry.topk);
        auto keys = Pointer(scratch.Keys());
        auto owners = Pointer(scratch.Integers());
        auto map = Pointer(scratch.Map());
        const uint32_t bodyReference = bodyReferences[row - begin];
        if (bodyReference != UINT32_MAX)
            FsaA3Dma::Load(scratch.Map(), output.rowUnion + uint64_t(bodyReference) * geometry.topk, 2048);
        const bool identityBody = row == begin && firstBody;
        if (identityBody) GeneratePooledBodyMetadata(scratch, int32_t(rowOffset));
        uint32_t added = identityBody ? kPooledBodyColumns : 0;
        for (uint32_t unit = bodyReference != UINT32_MAX || identityBody ? 512 : 0;
            unit < unitsPerRow; ++unit) {
            const uint32_t column = PooledColumn(unit);
            const uint32_t width = unit < 512 ? 4 : 1;
            const uint32_t value = mappings[(row - begin) * mapStride + unit];
            const bool fresh = value != UINT32_MAX && (value & representative) != 0;
            const int32_t selected = value == UINT32_MAX ? -1 : int32_t(value & ~representative);
            const int64_t key = keys[column];
            if (value != UINT32_MAX && (value & splitQuad) != 0) {
                const uint32_t quad = value & ~splitQuad;
                const uint32_t laneBase = quad * 4 + (uint32_t(key) & 3U);
                for (uint32_t offset = 0; offset < width; ++offset) {
                    const uint32_t lane = tailQuads.lanes[laneBase + offset];
                    map[column + offset] = int32_t(lane & kIndexMask);
                    if ((lane >> kIndexBits) == (row - begin) * geometry.topk + column + offset) {
                        keys[added] = key + offset;
                        owners[added++] = rowOffset + column + offset;
                    }
                }
                continue;
            }
            for (uint32_t offset = 0; offset < width; ++offset) {
                map[column + offset] = selected < 0 ? -1 : selected + offset;
                if (fresh) {
                    keys[added] = key + offset;
                    owners[added++] = rowOffset + column + offset;
                }
            }
        }
        FsaA3Dma::Store(output.rowUnion + rowOffset, scratch.Map(), geometry.topk);
        FsaA3Dma::Store(output.unionKeys + unionBase + published, scratch.Keys(), added);
        FsaA3Dma::Store(output.unionOwners + unionBase + published, scratch.Integers(), added);
        published += added;
    }
    unique = count;
    sharedColumns = shared;
    contiguousFirstBody = firstBody;
    return true;
}

__aicore__ inline bool FinishClosedPlan(const Inputs &input, const Outputs &output,
    const Geometry &g, uint32_t batch, Scratch scratch, uint32_t begin, uint32_t end,
    uint32_t owner, int64_t length, uint32_t unique, uint32_t missing, bool direct,
    bool sparsePack, bool sharedColumns, bool contiguousFirstBody, bool pooledFour, bool deferRows = false);

__aicore__ inline bool TryPrepare(const Inputs &input, const Outputs &output,
    const Geometry &g, uint32_t batch, Scratch scratch, bool generatedMetadata = false,
    bool pooledFour = false, bool *pending = nullptr) {
    using namespace FsaPreparedPlan;
    int32_t previous = 0;
    for (uint32_t index = 0; index < g.batches; ++index) {
        const int32_t end = input.ends[index];
        if (end < previous || end < 0 || uint32_t(end) > g.rows) return false;
        previous = end;
    }
    const uint32_t begin = batch == 0 ? 0 : input.ends[batch - 1];
    const uint32_t end = input.ends[batch];
    const int64_t length = input.lengths[batch];
    const int64_t incomingOwner = input.owners[batch];
    if (incomingOwner <= 0 || incomingOwner >= g.requests || end <= begin ||
        end - begin > g.routes ||
        length < int64_t(end - begin)) return false;
    const uint32_t owner = static_cast<uint32_t>(incomingOwner);
    for (uint32_t index = 0; index < g.batches; ++index)
        if (index != batch && input.owners[index] == incomingOwner &&
            input.ends[index] > (index == 0 ? 0 : input.ends[index - 1])) return false;
    if (input.inflight[owner] != 0 || input.blocked[owner] || input.release[owner] != 0) return false;
    const auto control = input.control + uint64_t(owner) * ResidentDirectory::kControlWidth;
    if (!ResidentDirectory::LookupReady(control, g.capacity, g.directoryWidth, input.generation[owner],
        input.epoch[owner], input.version[owner], input.serial[owner])) return false;

    const uint32_t hashWords = 2 * g.width;
    const bool powerOfTwo = (hashWords & (hashWords - 1)) == 0;
    auto hash = Pointer(scratch.hash);
    auto protectedSlots = Pointer(scratch.Protected());
    auto cacheable = Pointer(scratch.Cacheable());
    const uint64_t unionBase = uint64_t(batch) * g.width;
    uint32_t unique = 0, missing = 0;
    bool sparsePack = false;
    bool sharedColumns = true;
    const bool pooled = generatedMetadata && pooledFour && g.topk == 2051 &&
        end - begin <= 6 && g.hostTokens >= 4;
    // A unique KPool4 row can validate and expand four adjacent keys at a time.
    bool contiguousFirstBody = pooled && end - begin == 1 &&
        TryUniquePooledRow(input, output, g, batch, begin, scratch, unique);
    const bool direct = generatedMetadata && !contiguousFirstBody &&
        TryDirectColumns(input, output, g, batch, begin, end, owner, scratch, missing);
    if (direct) unique = g.topk;
    else {
        bool reusedBody = false;
        const bool grouped = contiguousFirstBody || (pooled &&
            TryPooledUnion(input, output, g, batch, begin, end, scratch, unique, sharedColumns,
                contiguousFirstBody, reusedBody));
        if (!grouped) {
            FsaA3Dma::Fill32(scratch.hash, hashWords, UINT32_MAX);
            for (uint32_t index = 0; index < (g.width + 31) / 32; ++index) cacheable[index] = UINT32_MAX;
            auto firstKeys = Pointer(scratch.Allocated().ReinterpretCast<int64_t>());
            for (uint32_t row = begin; row < end; ++row) {
                const uint64_t offset = uint64_t(row) * g.topk;
                FsaA3Dma::Load(scratch.Keys(), input.physical + offset, g.topk);
                FsaA3Dma::Load(scratch.Stability(), reinterpret_cast<__gm__ const uint8_t *>(input.stable) + offset, g.topk);
                if (!generatedMetadata) FsaA3Dma::Load(scratch.Integers(), input.logical + offset, g.topk);
                auto keys = Pointer(scratch.Keys());
                auto stable = Pointer(scratch.Stability());
                auto map = Pointer(scratch.Map());
                auto integers = Pointer(scratch.Integers());
                bool sameColumns = row != begin && generatedMetadata ? SameKeys(scratch, g.topk) : row != begin;
                for (uint32_t column = 0; !generatedMetadata && column < g.topk; ++column) {
                    const int64_t key = keys[column];
                    if (!generatedMetadata) {
                        const int32_t token = integers[column];
                        if (key < -1 || key == INT64_MAX || key >= g.hostTokens ||
                            (key >= 0 && (token < 0 || token >= length ||
                            token > length - int64_t(end - row))) ||
                            (key == -1 && token != -1)) return false;
                    }
                    if (row != begin) sameColumns &= firstKeys[column] == key;
                }
                if (row == begin)
                    for (uint32_t column = 0; column < g.topk; ++column) firstKeys[column] = keys[column];
                if (sameColumns) {
                    const bool allStable = generatedMetadata && AllStableColumns(scratch, g.topk);
                    FsaA3Dma::Load(scratch.Map(), output.rowUnion + uint64_t(begin) * g.topk, g.topk);
                    for (uint32_t column = 0; !allStable && column < g.topk; ++column)
                        if (map[column] >= 0 && !stable[column])
                            cacheable[uint32_t(map[column]) / 32] &= ~(1U << (uint32_t(map[column]) % 32));
                    FsaA3Dma::Store(output.rowUnion + offset, scratch.Map(), g.topk);
                    continue;
                }
                if (row != begin) sharedColumns = false;
                const uint32_t rowBase = unique;
                for (uint32_t column = 0; column < g.topk; ++column) {
                    const int64_t key = keys[column];
                    int32_t selected = -1;
                    if (key >= 0) {
                        const uint32_t keyHash = ResidentDirectory::KeyHash(key);
                        uint32_t bucket = powerOfTwo ? keyHash & (hashWords - 1) : keyHash % hashWords;
                        bool found = false;
                        for (uint32_t probe = 0; probe < hashWords; ++probe) {
                            const uint32_t packed = hash[bucket];
                            if (packed == UINT32_MAX) {
                                if (unique >= g.width || unique >= g.capacity) return false;
                                selected = unique++;
                                hash[bucket] = uint32_t(selected) | ((row - begin) * g.topk + column) << kIndexBits;
                                keys[uint32_t(selected) - rowBase] = key;
                                integers[uint32_t(selected) - rowBase] = offset + column;
                                found = true;
                                break;
                            }
                            const uint32_t index = packed & kIndexMask;
                            const int64_t candidate = index < rowBase ?
                                input.physical[uint64_t(begin) * g.topk + (packed >> kIndexBits)] : keys[index - rowBase];
                            if (candidate == key) { selected = index; found = true; break; }
                            bucket = bucket + 1 == hashWords ? 0 : bucket + 1;
                        }
                        if (!found) return false;
                    }
                    map[column] = selected;
                    if (selected >= 0 && !stable[column])
                        cacheable[uint32_t(selected) / 32] &= ~(1U << (uint32_t(selected) % 32));
                }
                const uint32_t added = unique - rowBase;
                FsaA3Dma::Store(output.rowUnion + offset, scratch.Map(), g.topk);
                FsaA3Dma::Store(output.unionKeys + unionBase + rowBase, scratch.Keys(), added);
                FsaA3Dma::Store(output.unionOwners + unionBase + rowBase, scratch.Integers(), added);
            }
        }
        if (pending != nullptr && end - begin == FsaA3ParallelLookup::kQueryRows && unique > kColumns) {
            const uint32_t mode = uint32_t(sharedColumns) | (uint32_t(contiguousFirstBody) << 1) |
                (grouped && !reusedBody ? kIndependentRows : 0U);
            FsaA3ParallelLookup::Publish(output.ready + unionBase, scratch, {unique, mode});
            *pending = true;
            return true;
        }
        sparsePack = unique != 0 && unique <= kColumns &&
            FsaA3CompactDirectory::Align32(unique * 4) / 4 <= g.width;
        bool scanned = false;
        if (unique != 0 && unique <= kColumns) {
            FsaA3Dma::Load(scratch.Keys(), output.unionKeys + unionBase, unique);
            scanned = LookupResidentTile(input, g, owner, unique, scratch,
                output.unionKeys + unionBase, grouped);
        }
        const bool tiled = unique > kColumns && FsaA3CompactDirectory::Lookup(input, g, owner,
            unique, output.unionKeys + unionBase, scratch, true, output.unionSlots + unionBase) > 0;
        for (uint32_t index = 0; index < (g.capacity + 31) / 32; ++index) protectedSlots[index] = 0;
        const bool localDirectory = !scanned && !tiled && unique != 0 && g.directoryWidth <= 2 * g.width;
        if (localDirectory)
            FsaA3Dma::Load(scratch.hash.ReinterpretCast<int32_t>(),
                input.directory + uint64_t(owner) * g.directoryWidth, g.directoryWidth);
        const auto directorySnapshot = localDirectory ?
            reinterpret_cast<__ubuf__ const int32_t *>(hash) : nullptr;
        for (uint32_t beginUnion = 0; beginUnion < unique; beginUnion += kColumns) {
            const uint32_t count = unique - beginUnion < kColumns ? unique - beginUnion : kColumns;
            if (scanned || tiled) {
                if (tiled) FsaA3Dma::Load(scratch.Integers(), output.unionSlots + unionBase + beginUnion, count);
                uint32_t tileMissing = 0;
                if (!FsaA3ClassifySlots::Classify(scratch, count, int32_t(g.capacity), tileMissing, tiled)) return false;
                missing += tileMissing;
            } else {
                FsaA3Dma::Load(scratch.Keys(), output.unionKeys + unionBase + beginUnion, count);
                auto keys = Pointer(scratch.Keys());
                auto integers = Pointer(scratch.Integers());
                auto flags = Pointer(scratch.Flags());
                for (uint32_t index = 0; index < count; ++index) {
                    const uint32_t entry = beginUnion + index;
                    const bool stable = (cacheable[entry / 32] & (1U << (entry % 32))) != 0;
                    const int32_t slot = stable ? Lookup(input, g, owner, keys[index], directorySnapshot) : int32_t(g.capacity);
                    if (slot < 0) return false;
                    integers[index] = slot;
                    flags[index] = uint32_t(slot) == g.capacity;
                    missing += flags[index];
                    if (!flags[index]) protectedSlots[uint32_t(slot) / 32] |= 1U << (uint32_t(slot) % 32);
                }
            }
            if (!tiled) FsaA3Dma::Store(output.unionSlots + unionBase + beginUnion, scratch.Integers(), count);
            FsaA3Dma::Store(reinterpret_cast<__gm__ uint8_t *>(output.unionMiss) + unionBase + beginUnion, scratch.Flags(), count);
            FsaA3ClassifySlots::PackBits(scratch.Flags(), cacheable + beginUnion / 32, count);
            FsaA3Dma::Store(reinterpret_cast<__gm__ uint8_t *>(output.unionCache) + unionBase + beginUnion, scratch.Flags(), count);
        }

    }
    return FinishClosedPlan(input, output, g, batch, scratch, begin, end, owner, length,
        unique, missing, direct, sparsePack, sharedColumns, contiguousFirstBody, pooledFour);
}

__aicore__ inline void StoreClosedRowPlan(const Outputs &output, const Geometry &geometry,
    Scratch scratch, uint32_t batch, uint32_t row, uint32_t owner, bool active) {
    using namespace FsaPreparedPlan;
    const uint64_t offset = uint64_t(row) * geometry.topk;
    if (!active) FsaA3Dma::Store(output.rowUnion + offset, scratch.Map(), geometry.topk);
    FsaA3Dma::Store(output.safe + offset, scratch.Integers(), geometry.topk);
    const int64_t membership = int64_t(row) * kMembershipInt16Stride + kControlInt16Offset;
    FsaA3Dma::Store(output.membership + membership - geometry.topk, scratch.Plan(), geometry.topk);
    auto header = Pointer(scratch.Small().ReinterpretCast<int16_t>());
    header[0] = 0x5A4D; header[1] = 0x5A45; header[2] = geometry.topk;
    header[3] = kControlInt16Offset - geometry.topk; header[4] = active ? owner : 0;
    header[5] = 0x5A53; header[6] = geometry.capacity; header[7] = 3; header[8] = geometry.width;
    for (uint32_t index = 9; index < 16; ++index) header[index] = 0;
    FsaA3Dma::Store(output.membership + membership, scratch.Small().ReinterpretCast<int16_t>(), 16);
    FillStore(output.selectionTable + uint64_t(row) * (geometry.capacity / 128), scratch.Integers(),
        geometry.capacity / 128, kColumns, int32_t{0});
    FillStore(output.selectionStatus + uint64_t(row) * geometry.statusStride, scratch.Integers(), geometry.statusStride,
        kColumns, int32_t{0});
    auto reports = reinterpret_cast<__gm__ int32_t *>(output.membership) + int64_t(row) * kMembershipInt32Stride + kReportInt32Offset;
    FillStore(reports, scratch.Integers(), kReportFields, kColumns, int32_t{0});
    FillStore(reports + kReportSubblockStride, scratch.Integers(), kReportFields, kColumns, int32_t{0});
    Pointer(scratch.Integers())[0] = active ? int32_t(batch) : -1;
    FsaA3Dma::Store(output.rowRequests + row, scratch.Integers(), 1);
}

__aicore__ inline void PublishClosedPlan(const Outputs &output, const Geometry &geometry,
    Scratch scratch, uint32_t batch, uint32_t end, int64_t length,
    uint32_t unique, uint32_t missing, uint32_t occurrenceMisses) {
    using namespace FsaPreparedPlan;
    FillStore(output.counters + uint64_t(batch) * 8, scratch.Keys(), 8, kColumns, int64_t{0});
    FillStore(output.completion + uint64_t(batch) * 9, scratch.Keys(), 9, kColumns, int64_t{-1});
    Pointer(scratch.Integers())[0] = unique;
    FsaA3Dma::Store(output.counts + batch, scratch.Integers(), 1);
    Pointer(scratch.Integers())[0] = 0;
    FsaA3Dma::Store(output.status + batch, scratch.Integers(), 1);
    Pointer(scratch.Flags())[0] = 0;
    FsaA3Dma::Store(reinterpret_cast<__gm__ uint8_t *>(output.overflow) + batch, scratch.Flags(), 1);
    auto sequence = reinterpret_cast<__gm__ int32_t *>(output.membership);
    Pointer(scratch.Integers())[0] = end;
    FsaA3Dma::Store(sequence + batch, scratch.Integers(), 1);
    Pointer(scratch.Integers())[0] = length;
    FsaA3Dma::Store(sequence + geometry.batches + batch, scratch.Integers(), 1);
    Pointer(scratch.Integers())[0] = kPreparedMagic | (missing == 0 ? kReadOnly :
        occurrenceMisses == missing ? kInlineUnique : kPreloadShared);
    FsaA3Dma::Store(sequence + 2 * geometry.batches + batch, scratch.Integers(), 1);
}

__aicore__ inline __gm__ int32_t *RowWork(const Outputs &output, const Geometry &geometry, uint32_t batch) {
    return output.ready + uint64_t(batch + 1) * geometry.width - kRowWorkWords;
}

__aicore__ inline bool FinishClosedPlan(const Inputs &input, const Outputs &output,
    const Geometry &g, uint32_t batch, Scratch scratch, uint32_t begin, uint32_t end,
    uint32_t owner, int64_t length, uint32_t unique, uint32_t missing, bool direct,
    bool sparsePack, bool sharedColumns, bool contiguousFirstBody, bool pooledFour, bool deferRows) {
    auto hash = Pointer(scratch.hash);
    auto protectedSlots = Pointer(scratch.Protected());
    const uint64_t unionBase = uint64_t(batch) * g.width;
    const bool readOnlyDirect = direct && missing == 0;
    auto packed = hash;
    if (readOnlyDirect) {
        const auto slots = Pointer(scratch.Integers());
        auto plan = Pointer(scratch.Plan());
        for (uint32_t column = 0; column < g.topk; ++column)
            plan[column] = int16_t(slots[column] + 1);
        FillStore(output.ready + unionBase, scratch.Integers(), unique, kColumns, int32_t{2});
    } else {
        auto victims = hash + g.width;
        uint32_t victimCount = 0;
        if (missing != 0) {
            FsaA3Dma::Load(scratch.Allocated(), reinterpret_cast<__gm__ const uint8_t *>(input.allocated) + uint64_t(owner) * g.capacity, g.capacity);
            const auto allocated = Pointer(scratch.Allocated());
            const uint32_t start = ResidentDirectory::Hash(uint32_t(length)) % ((g.capacity + 2047) / 2048) * 2048;
            victimCount = FsaA3VictimBlocks::Pick(victims, allocated, protectedSlots,
                g.capacity, missing, start);
            if (victimCount != missing) return false;
        }
        if (sparsePack) {
            FsaA3Dma::Load(scratch.Integers(), output.unionSlots + unionBase, unique);
            FsaA3CompactDirectory::Move(scratch.hash.ReinterpretCast<uint8_t>(),
                scratch.Integers().ReinterpretCast<uint8_t>(), FsaA3CompactDirectory::Align32(unique * 4));
            if (missing != 0 && FsaA3MissCompact::Compact(scratch.Map(), scratch.Integers(),
                scratch.Keys().ReinterpretCast<int32_t>(), scratch.Stability().ReinterpretCast<uint32_t>(),
                unique, int32_t(g.capacity)) != missing) return false;
            auto slots = Pointer(scratch.Integers());
            const auto indices = Pointer(scratch.Map());
            for (uint32_t index = 0; index < missing; ++index) {
                const uint32_t entry = uint32_t(indices[index]);
                const uint32_t slot = victims[index];
                slots[entry] = int32_t(slot);
                packed[entry] = slot | kMissing;
            }
            FsaA3Dma::Store(output.unionSlots + unionBase, scratch.Integers(), unique);
            FsaA3PackedReady::Generate(scratch.Integers(), scratch.hash, scratch.Map(), unique);
            FsaA3Dma::Store(output.ready + unionBase, scratch.Integers(), unique);
        } else {
        uint32_t nextVictim = 0;
        for (uint32_t beginUnion = 0; beginUnion < unique; beginUnion += kColumns) {
            const uint32_t count = unique - beginUnion < kColumns ? unique - beginUnion : kColumns;
            FsaA3Dma::Load(scratch.Integers(), output.unionSlots + unionBase + beginUnion, count);
            auto slots = Pointer(scratch.Integers());
            for (uint32_t index = 0; index < count; ++index) {
                const bool miss = uint32_t(slots[index]) == g.capacity;
                if (miss) slots[index] = victims[nextVictim++];
                packed[beginUnion + index] = uint32_t(slots[index]) | (miss ? kMissing : 0U);
            }
            FsaA3Dma::Store(output.unionSlots + unionBase + beginUnion, scratch.Integers(), count);
            for (uint32_t index = 0; index < count; ++index) slots[index] = packed[beginUnion + index] & kMissing ? 1 : 2;
            FsaA3Dma::Store(output.ready + unionBase + beginUnion, scratch.Integers(), count);
        }
        }
        for (uint32_t start = 0; start < missing; start += kColumns) {
            const uint32_t count = missing - start < kColumns ? missing - start : kColumns;
            auto keys = Pointer(scratch.Keys());
            for (uint32_t index = 0; index < count; ++index) keys[index] = victims[start + index];
            FsaA3Dma::Store(output.victims + uint64_t(batch) * g.capacity + start, scratch.Keys(), count);
        }
        const uint32_t topologyTotal = sharedColumns ? g.topk : (end - begin) * g.topk;
        const uint32_t tail = topologyTotal - unique;
        FillStore(output.unionKeys + unionBase + unique, scratch.Keys(), tail, kColumns, int64_t{-1});
        FillStore(output.unionSlots + unionBase + unique, scratch.Integers(), tail, kColumns, int32_t{-1});
        FillStore(output.unionOwners + unionBase + unique, scratch.Integers(), tail, kColumns, int32_t{-1});
        FillStore(output.ready + unionBase + unique, scratch.Integers(), tail, kColumns, int32_t{0});
        FillStore(reinterpret_cast<__gm__ uint8_t *>(output.unionMiss) + unionBase + unique, scratch.Flags(), tail, kColumns, uint8_t{0});
        FillStore(reinterpret_cast<__gm__ uint8_t *>(output.unionCache) + unionBase + unique, scratch.Flags(), tail, kColumns, uint8_t{0});
    }

    if (deferRows) {
        auto info = scratch.Small().ReinterpretCast<int32_t>();
        Pointer(info)[0] = unique;
        Pointer(info)[1] = missing;
        FsaA3Dma::Store(RowWork(output, g, batch), info, 2);
        return true;
    }
    uint32_t occurrenceMisses = 0;
    uint32_t sharedRowMisses = 0;
    uint32_t cachedBodyMisses = 0;
    bool cachedBody = false;
    const bool reuseBody = pooledFour && g.topk == 2051 && !sharedColumns;
    const uint32_t clearEnd = batch + 1 == g.batches ? g.rows : end;
    for (uint32_t row = begin; row < clearEnd; ++row) {
        const uint64_t offset = uint64_t(row) * g.topk;
        auto map = Pointer(scratch.Map());
        auto tokens = Pointer(scratch.Integers());
        auto plan = Pointer(scratch.Plan());
        const bool reusePlan = row < end && (readOnlyDirect || (sharedColumns && row > begin));
        if (row < end) {
            if (!reusePlan) FsaA3Dma::Load(scratch.Map(), output.rowUnion + offset, g.topk);
            FsaA3Dma::Load(scratch.Integers(), input.logical + offset, g.topk);
        }
        const bool sameBody = row < end && !reusePlan && reuseBody && cachedBody && SameBodyMap(scratch);
        if (sameBody)
            FsaA3CompactDirectory::Move(scratch.Plan().ReinterpretCast<uint8_t>(), scratch.Allocated()[8192], 4096);
        const bool contiguousBody = !sameBody && !reusePlan && row == begin && contiguousFirstBody;
        uint32_t bodyMisses = contiguousBody ? GenerateContiguousBody(scratch) : 0;
        uint32_t rowMisses = sameBody ? cachedBodyMisses : bodyMisses;
        for (uint32_t column = sameBody || contiguousBody ? kPooledBodyColumns : 0;
            !reusePlan && column < g.topk; ++column) {
            if (row >= end || map[column] < 0) {
                map[column] = -1; tokens[column] = -1; plan[column] = 0;
            } else {
                const uint32_t value = packed[map[column]];
                const int32_t slot = value & 65535U;
                const bool miss = (value & kMissing) != 0;
                plan[column] = miss ? int16_t(-slot - 1) : int16_t(slot + 1);
                rowMisses += miss;
                if (column < 2048) bodyMisses += miss;
            }
        }
        if (reuseBody && row + 1 < end && !sameBody && !reusePlan) {
            FsaA3CompactDirectory::Move(scratch.Allocated(), scratch.Map().ReinterpretCast<uint8_t>(), 8192);
            FsaA3CompactDirectory::Move(scratch.Allocated()[8192], scratch.Plan().ReinterpretCast<uint8_t>(), 4096);
            cachedBodyMisses = bodyMisses;
            cachedBody = true;
        }
        if (row == begin) sharedRowMisses = rowMisses;
        occurrenceMisses += reusePlan ? sharedRowMisses : rowMisses;
        StoreClosedRowPlan(output, g, scratch, batch, row, owner, row < end);
    }
    PublishClosedPlan(output, g, scratch, batch, end, length, unique, missing, occurrenceMisses);
    return true;
}

__aicore__ inline bool FinishParallelClosedPlan(const Inputs &input, const Outputs &output,
    const Geometry &g, uint32_t batch, Scratch scratch, bool pooledFour, bool &rowsPending) {
    auto workspace = output.ready + uint64_t(batch) * g.width;
    const auto job = FsaA3ParallelLookup::ReadJob(workspace, scratch);
    uint32_t missing = 0;
    if (!FsaA3ParallelLookup::Merge(workspace, scratch, g.capacity, job.count, missing))
        return TryPrepare(input, output, g, batch, scratch, true, pooledFour);
    const uint32_t begin = batch == 0 ? 0 : input.ends[batch - 1];
    const uint32_t end = input.ends[batch];
    const bool deferRows = (job.mode & kIndependentRows) != 0 && (job.mode & 1U) == 0 &&
        g.width >= (end - begin) * g.topk + kRowWorkWords && (batch + 1 < g.batches || end == g.rows);
    const bool success = FinishClosedPlan(input, output, g, batch, scratch, begin, end,
        uint32_t(input.owners[batch]), input.lengths[batch], job.count, missing, false, false,
        (job.mode & 1U) != 0, (job.mode & 2U) != 0, pooledFour, deferRows);
    rowsPending = success && deferRows;
    return success;
}

__aicore__ inline void EncodeParallelRow(const Inputs &input, const Outputs &output,
    const Geometry &geometry, uint32_t batch, uint32_t worker, Scratch scratch) {
    const uint32_t row = (batch == 0 ? 0 : input.ends[batch - 1]) + worker;
    const uint64_t offset = uint64_t(row) * geometry.topk;
    const uint64_t unionBase = uint64_t(batch) * geometry.width;
    const auto work = RowWork(output, geometry, batch);
    auto info = scratch.Small().ReinterpretCast<int32_t>();
    FsaA3Dma::Load(info, work, 1);
    const uint32_t unique = uint32_t(Pointer(info)[0]);
    auto unionSlots = scratch.hash.ReinterpretCast<int32_t>();
    auto unionMiss = scratch.hash[FsaA3CompactDirectory::Align32(unique * 4) / 4].ReinterpretCast<uint8_t>();
    FsaA3Dma::Load(unionSlots, output.unionSlots + unionBase, unique);
    FsaA3Dma::Load(unionMiss, reinterpret_cast<__gm__ const uint8_t *>(output.unionMiss) + unionBase, unique);
    FsaA3Dma::Load(scratch.Map(), output.rowUnion + offset, geometry.topk);
    FsaA3Dma::Load(scratch.Integers(), input.logical + offset, geometry.topk);
    const auto slots = Pointer(unionSlots);
    const auto misses = Pointer(unionMiss);
    const auto map = Pointer(scratch.Map());
    auto tokens = Pointer(scratch.Integers());
    auto plan = Pointer(scratch.Plan());
    uint32_t rowMissing = 0;
    for (uint32_t column = 0; column < geometry.topk; ++column) {
        const int32_t selected = map[column];
        if (selected < 0) {
            tokens[column] = -1;
            plan[column] = 0;
        } else {
            const int32_t slot = slots[selected] + 1;
            const bool miss = misses[selected] != 0;
            plan[column] = int16_t(miss ? -slot : slot);
            rowMissing += miss;
        }
    }
    StoreClosedRowPlan(output, geometry, scratch, batch, row, uint32_t(input.owners[batch]), true);
    Pointer(info)[0] = rowMissing;
    FsaA3Dma::Store(work + (worker + 1) * kRowWorkStride, info, 1);
}

__aicore__ inline void PublishParallelRows(const Inputs &input, const Outputs &output,
    const Geometry &geometry, uint32_t batch, Scratch scratch) {
    const auto work = RowWork(output, geometry, batch);
    auto info = scratch.Integers();
    FsaA3Dma::Load(info, work, kRowWorkWords);
    const auto values = Pointer(info);
    const uint32_t unique = uint32_t(values[0]);
    const uint32_t missing = uint32_t(values[1]);
    uint32_t occurrenceMisses = 0;
    for (uint32_t row = 0; row < FsaA3ParallelLookup::kQueryRows; ++row)
        occurrenceMisses += uint32_t(values[(row + 1) * kRowWorkStride]);
    FillStore(work, info, kRowWorkWords, kRowWorkWords, int32_t{0});
    PublishClosedPlan(output, geometry, scratch, batch, uint32_t(input.ends[batch]), input.lengths[batch],
        unique, missing, occurrenceMisses);
}

__aicore__ inline bool InvalidateMutable(const Inputs &input, const Outputs &output,
    const Geometry &g, uint32_t batch, Scratch scratch) {
    if (batch >= g.batches || g.width == 0 || g.width > kMaxWidth ||
        g.capacity == 0 || g.capacity > kMaxWidth || g.capacity % 128 != 0) return false;
    const int64_t owner = input.owners[batch];
    if (owner <= 0 || owner >= g.requests || input.inflight[owner] != 0 ||
        input.blocked[owner] || input.release[owner] != 0) return false;
    if (input.control == nullptr || !ResidentDirectory::Match(
        input.control + uint64_t(owner) * ResidentDirectory::kControlWidth,
        input.generation[owner], input.epoch[owner], input.version[owner], input.serial[owner])) return false;
    FsaA3Dma::Load(scratch.Integers(), output.status + batch, 1);
    if (Pointer(scratch.Integers())[0] != 0) return false;
    FsaA3Dma::Load(scratch.Integers(), output.counts + batch, 1);
    const int32_t selected = Pointer(scratch.Integers())[0];
    if (selected < 0 || uint32_t(selected) > g.width || uint32_t(selected) > g.capacity) return false;
    const int32_t begin = batch == 0 ? 0 : input.ends[batch - 1], end = input.ends[batch];
    if (begin < 0 || end <= begin || end > g.rows || g.topk == 0 ||
        g.topk > 2051 || end - begin > 6) return false;
    const uint32_t hashWords = 2 * g.width;
    const bool powerOfTwo = (hashWords & (hashWords - 1)) == 0;
    auto hash = Pointer(scratch.hash);
    FsaA3Dma::Fill32(scratch.hash, hashWords, UINT32_MAX);
    const uint64_t unionBase = uint64_t(batch) * g.width;
    uint32_t mutableKeys = 0;
    auto mutablePositions = Pointer(scratch.Small().ReinterpretCast<int32_t>());
    for (uint32_t offset = 0; offset < uint32_t(selected); offset += kColumns) {
        const uint32_t count = uint32_t(selected) - offset < kColumns ? uint32_t(selected) - offset : kColumns;
        FsaA3Dma::Load(scratch.Keys(), output.unionKeys + unionBase + offset, count);
        FsaA3Dma::Load(scratch.Map(), output.unionOwners + unionBase + offset, count);
        FsaA3Dma::Load(scratch.Flags(), reinterpret_cast<__gm__ const uint8_t *>(output.unionCache) + unionBase + offset, count);
        const auto keys = Pointer(scratch.Keys());
        const auto owners = Pointer(scratch.Map());
        const auto flags = Pointer(scratch.Flags());
        for (uint32_t index = 0; index < count; ++index) {
            if (flags[index]) continue;
            const int64_t key = keys[index];
            const int32_t position = owners[index];
            if (key < 0 || key >= g.hostTokens || position < int64_t(begin) * g.topk ||
                position >= int64_t(end) * g.topk || input.physical[position] != key) return false;
            const uint32_t keyHash = ResidentDirectory::KeyHash(key);
            uint32_t bucket = powerOfTwo ? keyHash & (hashWords - 1) : keyHash % hashWords;
            bool found = false;
            for (uint32_t probe = 0; probe < hashWords; ++probe) {
                const uint32_t prior = hash[bucket];
                if (prior == UINT32_MAX) {
                    hash[bucket] = position;
                    if (mutableKeys < FsaA3MutableDirectory::kMaxKeys)
                        mutablePositions[mutableKeys] = position;
                    ++mutableKeys;
                    found = true;
                    break;
                }
                if (input.physical[prior] == key) { found = true; break; }
                bucket = bucket + 1 == hashWords ? 0 : bucket + 1;
            }
            if (!found) return false;
        }
    }
    if (mutableKeys == 0) return true;
    if (mutableKeys <= FsaA3MutableDirectory::kMaxKeys &&
        FsaA3MutableDirectory::Invalidate(input, g, uint32_t(owner), mutablePositions, mutableKeys, scratch))
        return true;
    const uint64_t ownerBase = uint64_t(owner) * g.capacity;
    FsaA3Dma::Load(scratch.Allocated(), reinterpret_cast<__gm__ const uint8_t *>(input.reusable) + ownerBase, g.capacity);
    auto reusable = Pointer(scratch.Allocated());
    bool changed = false;
    for (uint32_t offset = 0; offset < g.capacity; offset += kColumns) {
        const uint32_t count = g.capacity - offset < kColumns ? g.capacity - offset : kColumns;
        FsaA3Dma::Load(scratch.Keys(), input.identity + ownerBase + offset, count);
        const auto identities = Pointer(scratch.Keys());
        for (uint32_t index = 0; index < count; ++index) {
            if (!reusable[offset + index] || identities[index] < 0) continue;
            const int64_t key = identities[index];
            const uint32_t keyHash = ResidentDirectory::KeyHash(key);
            uint32_t bucket = powerOfTwo ? keyHash & (hashWords - 1) : keyHash % hashWords;
            for (uint32_t probe = 0; probe < hashWords; ++probe) {
                const uint32_t prior = hash[bucket];
                if (prior == UINT32_MAX) break;
                if (input.physical[prior] == key) {
                    reusable[offset + index] = 0;
                    changed = true;
                    break;
                }
                bucket = bucket + 1 == hashWords ? 0 : bucket + 1;
            }
        }
    }
    if (changed)
        FsaA3Dma::Store(reinterpret_cast<__gm__ uint8_t *>(const_cast<__gm__ bool *>(input.reusable)) + ownerBase,
            scratch.Allocated(), g.capacity);
    return true;
}
}
