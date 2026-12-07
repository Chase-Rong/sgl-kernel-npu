#pragma once

#include "dma.h"
#include "compact_hash.h"
#include "resident_directory_kernel.h"
#include "adaptive_probe.h"

namespace FsaA3CompactDirectory {
using namespace AscendC;

constexpr uint32_t kColumns = 2080;
constexpr uint32_t kDirectoryTile = 512;
constexpr uint32_t kQueryTile = FsaA3AdaptiveProbe::kWideQueries;

__aicore__ inline uint32_t Align32(uint32_t bytes) {
    return (bytes + 31) / 32 * 32;
}

__aicore__ inline uint32_t LookupScratchWords(uint32_t width, uint32_t capacity,
    uint32_t directoryWidth) {
    const uint32_t base = 2 * width > directoryWidth ? 2 * width : directoryWidth;
    const uint32_t cachedColumns = width > kColumns ? width : kColumns;
    const uint32_t probeOffset = Align32(capacity * 9) + kColumns * sizeof(int32_t) +
        Align32((cachedColumns + 31) / 32 * sizeof(uint32_t)) +
        kQueryTile * (sizeof(int64_t) + sizeof(uint32_t));
    constexpr uint32_t limit = (192 - 64) * 1024 / sizeof(uint32_t);
    const uint32_t wide = (probeOffset + FsaA3AdaptiveProbe::kStorageBytes<kQueryTile>) / sizeof(uint32_t);
    const uint32_t narrow = (probeOffset +
        FsaA3AdaptiveProbe::kStorageBytes<FsaA3AdaptiveProbe::kNarrowQueries>) / sizeof(uint32_t);
    const uint32_t required = wide <= limit ? wide : narrow;
    return required > base && required <= limit ? required : base;
}

__aicore__ inline void Move(LocalTensor<uint8_t> destination,
    LocalTensor<uint8_t> source, uint32_t bytes) {
#ifdef FSA_A3_CONTROL_CPU_TEST
    auto output = reinterpret_cast<__ubuf__ uint8_t *>(destination.GetPhyAddr());
    const auto input = reinterpret_cast<__ubuf__ const uint8_t *>(source.GetPhyAddr());
    for (uint32_t index = 0; index < bytes; ++index) output[index] = input[index];
#else
    SetFlag<HardEvent::S_V>(5);
    WaitFlag<HardEvent::S_V>(5);
    DataCopy(destination.ReinterpretCast<uint32_t>(), source.ReinterpretCast<uint32_t>(), bytes / 4);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
#endif
}

__aicore__ inline bool Compress(LocalTensor<int16_t> destination,
    LocalTensor<int32_t> source, LocalTensor<float> values,
    LocalTensor<float> result, LocalTensor<float> temporary,
    uint32_t count, uint32_t capacity) {
#ifdef FSA_A3_CONTROL_CPU_TEST
    const auto input = reinterpret_cast<__ubuf__ const int32_t *>(source.GetPhyAddr());
    auto output = reinterpret_cast<__ubuf__ int16_t *>(destination.GetPhyAddr());
    for (uint32_t index = 0; index < count; ++index) {
        if (input[index] < ResidentDirectory::kTombstone || input[index] >= int32_t(capacity))
            return false;
        output[index] = int16_t(input[index]);
    }
    return true;
#else
    SetFlag<HardEvent::S_V>(5);
    WaitFlag<HardEvent::S_V>(5);
    Cast(values, source, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    ReduceMax(result, values, temporary, count, false);
    PipeBarrier<PIPE_V>();
    ReduceMin(result[8], values, temporary, count, false);
    PipeBarrier<PIPE_V>();
    uint64_t selected = 0;
    GatherMask(destination, source.ReinterpretCast<int16_t>(), uint8_t{1}, true,
        2 * count, GatherMaskParams(1, 1, 8, 0), selected);
    SetFlag<HardEvent::V_S>(5);
    WaitFlag<HardEvent::V_S>(5);
    const auto limits = reinterpret_cast<__ubuf__ const float *>(result.GetPhyAddr());
    return limits[0] < float(int32_t(capacity)) && limits[8] >= float(ResidentDirectory::kTombstone);
#endif
}

template<class Inputs, class Geometry, class Scratch>
__aicore__ inline int32_t Lookup(const Inputs &input, const Geometry &geometry,
    uint32_t owner, uint32_t count, __gm__ const int64_t *keySource, Scratch scratch,
    bool unionKeysValidated = false, __gm__ int32_t *slotOutput = nullptr) {
    const bool tiled = count > kColumns;
    const uint32_t hashWords = LookupScratchWords(geometry.width, geometry.capacity, geometry.directoryWidth);
    const uint32_t eligibleOffset = geometry.capacity * 8;
    const uint32_t slotsOffset = Align32(eligibleOffset + geometry.capacity);
    const uint32_t cacheOffset = slotsOffset + kColumns * 4;
    const uint32_t cacheBytes = Align32((count + 31) / 32 * 4);
    const uint32_t queryOffset = cacheOffset + cacheBytes;
    const uint32_t sourceOffset = queryOffset + kQueryTile * 8;
    const uint32_t valuesOffset = sourceOffset + kDirectoryTile * 4;
    const uint32_t resultOffset = valuesOffset + kDirectoryTile * 4;
    const uint32_t temporaryOffset = resultOffset + 64;
    if (count == 0 || count > geometry.width || (tiled && slotOutput == nullptr) || geometry.capacity == 0 ||
        geometry.capacity >= 32768 || geometry.capacity % 128 != 0 ||
        uint64_t(geometry.directoryWidth) * 2 > 64 * 1024 ||
        uint64_t(temporaryOffset) + 1024 > uint64_t(hashWords) * 4 ||
        uint64_t(geometry.capacity) * 2 > 60288 || keySource == nullptr ||
        !ResidentDirectory::ValidShape(geometry.capacity, geometry.directoryWidth)) return 0;

    auto storage = scratch.hash.template ReinterpretCast<uint8_t>();
    const auto identities = storage.template ReinterpretCast<int64_t>();
    const auto eligible = storage[eligibleOffset];
    const auto slots = storage[slotsOffset].template ReinterpretCast<int32_t>();
    const auto cached = storage[cacheOffset];
    const auto queries = storage[queryOffset].template ReinterpretCast<int64_t>();
    const auto source = storage[sourceOffset].template ReinterpretCast<int32_t>();
    const auto values = storage[valuesOffset].template ReinterpretCast<float>();
    const auto result = storage[resultOffset].template ReinterpretCast<float>();
    const auto temporary = storage[temporaryOffset].template ReinterpretCast<float>();
    const auto directory = scratch.memory.template ReinterpretCast<int16_t>();
    const uint64_t base = uint64_t(owner) * geometry.capacity;
    FsaA3Dma::Load(identities, input.identity + base, geometry.capacity);
    FsaA3Dma::Load(eligible, reinterpret_cast<__gm__ const uint8_t *>(input.allocated) + base, geometry.capacity);
    FsaA3Dma::Load(scratch.memory, reinterpret_cast<__gm__ const uint8_t *>(input.payload) + base, geometry.capacity);
    FsaA3Dma::Load(scratch.memory[geometry.capacity],
        reinterpret_cast<__gm__ const uint8_t *>(input.reusable) + base, geometry.capacity);
    FsaA3Dma::IntersectFlags(eligible, scratch.memory, scratch.memory[geometry.capacity], geometry.capacity);
    Move(cached, scratch.Cacheable().template ReinterpretCast<uint8_t>(), cacheBytes);
    bool valid = true;
    for (uint32_t offset = 0; valid && offset < geometry.directoryWidth; offset += kDirectoryTile) {
        const uint32_t size = geometry.directoryWidth - offset < kDirectoryTile ?
            geometry.directoryWidth - offset : kDirectoryTile;
        FsaA3Dma::Load(source, input.directory + uint64_t(owner) * geometry.directoryWidth + offset, size);
        valid = Compress(directory[offset], source, values, result, temporary, size, geometry.capacity);
    }
    FsaA3Dma::Fill32(slots.template ReinterpretCast<uint32_t>(), kColumns, geometry.capacity);
    const auto localDirectory = reinterpret_cast<__ubuf__ const int16_t *>(directory.GetPhyAddr());
    const auto identity = reinterpret_cast<__ubuf__ const int64_t *>(identities.GetPhyAddr());
    const auto flags = reinterpret_cast<__ubuf__ const uint8_t *>(eligible.GetPhyAddr());
    const auto cacheable = reinterpret_cast<__ubuf__ const uint32_t *>(cached.GetPhyAddr());
    const auto output = reinterpret_cast<__ubuf__ int32_t *>(slots.GetPhyAddr());
    const uint32_t limit = geometry.directoryWidth < 128 ? geometry.directoryWidth : 128;
    const uint32_t probeOffset = sourceOffset + kQueryTile * sizeof(uint32_t);
    const auto probeWorkspace = storage[probeOffset];
    const bool wideProbe = uint64_t(probeOffset) + FsaA3AdaptiveProbe::kStorageBytes<kQueryTile> <= uint64_t(hashWords) * 4;
    constexpr uint32_t narrowQueries = FsaA3AdaptiveProbe::kNarrowQueries;
    const bool narrowProbe = uint64_t(probeOffset) + FsaA3AdaptiveProbe::kStorageBytes<narrowQueries> <= uint64_t(hashWords) * 4;
    for (uint32_t offset = 0; valid && offset < count; offset += kQueryTile) {
        const uint32_t size = count - offset < kQueryTile ? count - offset : kQueryTile;
        const uint32_t slotOffset = tiled ? 0 : offset;
        FsaA3Dma::Load(queries, keySource + offset, size);
        FsaA3CompactHash::Compute(source.template ReinterpretCast<uint32_t>(), queries,
            source[kQueryTile].template ReinterpretCast<uint32_t>(),
            values.template ReinterpretCast<uint32_t>(),
            values[kQueryTile].template ReinterpretCast<uint16_t>(), size, geometry.hostTokens);
        if (wideProbe && size > narrowQueries) {
            valid = FsaA3AdaptiveProbe::Run<kQueryTile>(directory, identities, eligible, queries,
                source.template ReinterpretCast<uint32_t>(), slots[slotOffset],
                probeWorkspace, cacheable, offset, size,
                geometry.capacity, geometry.directoryWidth, geometry.hostTokens, unionKeysValidated);
        } else if (narrowProbe) {
            for (uint32_t begin = 0; valid && begin < size; begin += narrowQueries) {
                const uint32_t active = size - begin < narrowQueries ? size - begin : narrowQueries;
                valid = FsaA3AdaptiveProbe::Run<narrowQueries>(directory, identities, eligible, queries[begin],
                    source[begin].template ReinterpretCast<uint32_t>(), slots[slotOffset + begin],
                    probeWorkspace, cacheable, offset + begin, active,
                    geometry.capacity, geometry.directoryWidth, geometry.hostTokens, unionKeysValidated);
            }
        } else {
            const auto keys = reinterpret_cast<__ubuf__ const int64_t *>(queries.GetPhyAddr());
            const auto hashes = reinterpret_cast<__ubuf__ const uint32_t *>(source.GetPhyAddr());
            for (uint32_t index = 0; valid && index < size; ++index) {
                const uint32_t column = offset + index;
                if (!(cacheable[column / 32] & (1U << (column % 32)))) {
                    output[slotOffset + index] = geometry.capacity;
                    continue;
                }
                const int64_t key = keys[index];
                if (key < 0 || key >= geometry.hostTokens) { valid = false; break; }
                const uint32_t start = hashes[index];
                bool terminated = false;
                int32_t selected = int32_t(geometry.capacity);
                for (uint32_t probe = 0; probe < limit; ++probe) {
                    const int32_t slot = localDirectory[(start + probe) & (geometry.directoryWidth - 1)];
                    if (slot == ResidentDirectory::kEmpty) { terminated = true; break; }
                    if (slot == ResidentDirectory::kTombstone) continue;
                    if (identity[slot] < 0) { valid = false; break; }
                    if (identity[slot] == key && flags[slot] && slot < selected) selected = slot;
                }
                valid &= terminated;
                output[slotOffset + index] = selected;
            }
        }
        if (valid && tiled) FsaA3Dma::Store(slotOutput + offset, slots, size);
    }
    Move(scratch.Cacheable().template ReinterpretCast<uint8_t>(), cached, cacheBytes);
    if (!valid) return -1;
    if (!tiled) {
        FsaA3Dma::Load(scratch.Keys(), keySource, count);
        Move(scratch.Integers().template ReinterpretCast<uint8_t>(), storage[slotsOffset], kColumns * 4);
    }
    return 1;
}

}
