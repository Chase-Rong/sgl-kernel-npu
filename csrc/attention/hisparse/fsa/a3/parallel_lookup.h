#pragma once

#include "classify_slots.h"
#include "compact_directory.h"

namespace FsaA3ParallelLookup {
using namespace AscendC;

constexpr uint32_t kWorkers = 4;
constexpr uint32_t kQueryRows = 4;
constexpr uint32_t kColumns = FsaA3CompactDirectory::kColumns;
constexpr uint32_t kPartition = FsaA3CompactDirectory::kQueryTile;
constexpr uint32_t kHeaderWords = 8;
constexpr uint32_t kBitsetWords = FsaA3ClassifySlots::kCapacity / 32;
constexpr uint32_t kWorkerWords = kHeaderWords + kBitsetWords;
constexpr uint32_t kWorkspaceWords = kHeaderWords + kBitsetWords + kWorkers * kWorkerWords;
constexpr int32_t kPending = -1;
static_assert(kWorkspaceWords < kQueryRows * 2051);
static_assert(kColumns % 32 == 0);

template<class Value>
__aicore__ inline __ubuf__ Value *Pointer(LocalTensor<Value> tensor) {
    return reinterpret_cast<__ubuf__ Value *>(tensor.GetPhyAddr());
}

struct Job {
    uint32_t count;
    uint32_t mode;
};

struct Partition {
    uint32_t begin;
    uint32_t end;
};

__aicore__ inline Partition Split(uint32_t count, uint32_t worker) {
    const uint32_t tiles = (count + kPartition - 1) / kPartition;
    const uint32_t begin = tiles * worker / kWorkers * kPartition;
    const uint32_t end = tiles * (worker + 1) / kWorkers * kPartition;
    return {begin, end < count ? end : count};
}

template<class Scratch>
__aicore__ inline void Publish(__gm__ int32_t *workspace, Scratch scratch, Job job) {
    auto header = scratch.Small().template ReinterpretCast<int32_t>();
    Pointer(header)[0] = int32_t(job.count);
    Pointer(header)[1] = int32_t(job.mode);
    FsaA3Dma::Store(workspace, header, 2);
    FsaA3Dma::Store(reinterpret_cast<__gm__ uint32_t *>(workspace + kHeaderWords),
        scratch.Cacheable(), (job.count + 31) / 32);
}

template<class Scratch>
__aicore__ inline Job ReadJob(__gm__ const int32_t *workspace, Scratch scratch) {
    auto header = scratch.Small().template ReinterpretCast<int32_t>();
    FsaA3Dma::Load(header, workspace, 2);
    return {uint32_t(Pointer(header)[0]), uint32_t(Pointer(header)[1])};
}

template<class Scratch>
__aicore__ inline void Record(__gm__ int32_t *workerSpace, Scratch scratch, int32_t value) {
    auto header = scratch.Small().template ReinterpretCast<int32_t>();
    Pointer(header)[0] = value;
    FsaA3Dma::Store(workerSpace, header, 1);
}

template<class Inputs, class Outputs, class Geometry, class Scratch>
__aicore__ inline void Probe(const Inputs &input, const Outputs &output, const Geometry &geometry,
    uint32_t batch, uint32_t worker, Scratch scratch) {
    const uint64_t base = uint64_t(batch) * geometry.width;
    auto workspace = output.ready + base;
    auto workerSpace = workspace + kHeaderWords + kBitsetWords + worker * kWorkerWords;
    const auto job = ReadJob(workspace, scratch);
    const auto range = Split(job.count, worker);
    const uint32_t count = range.end - range.begin;
    if (count == 0) {
        Record(workerSpace, scratch, -1);
        return;
    }
    FsaA3Dma::Load(scratch.Cacheable(), reinterpret_cast<__gm__ const uint32_t *>(workspace + kHeaderWords) +
        range.begin / 32, (count + 31) / 32);
    auto slotOutput = output.unionSlots + base + range.begin;
    const uint32_t owner = uint32_t(input.owners[batch]);
    if (FsaA3CompactDirectory::Lookup(input, geometry, owner, count, output.unionKeys + base + range.begin,
            scratch, true, slotOutput) <= 0) {
        Record(workerSpace, scratch, -1);
        return;
    }

    const uint32_t protectedWords = (geometry.capacity + 31) / 32;
    auto protectedSlots = Pointer(scratch.Protected());
    for (uint32_t word = 0; word < protectedWords; ++word) protectedSlots[word] = 0;
    const bool tiled = count > kColumns;
    uint32_t missing = 0;
    for (uint32_t offset = 0; offset < count; offset += kColumns) {
        const uint32_t size = count - offset < kColumns ? count - offset : kColumns;
        if (tiled) FsaA3Dma::Load(scratch.Integers(), slotOutput + offset, size);
        uint32_t tileMissing = 0;
        if (!FsaA3ClassifySlots::Classify(scratch, size, int32_t(geometry.capacity), tileMissing, true)) {
            Record(workerSpace, scratch, -1);
            return;
        }
        missing += tileMissing;
        if (!tiled) FsaA3Dma::Store(slotOutput + offset, scratch.Integers(), size);
        FsaA3Dma::Store(reinterpret_cast<__gm__ uint8_t *>(output.unionMiss) + base + range.begin + offset,
            scratch.Flags(), size);
        FsaA3ClassifySlots::PackBits(scratch.Flags(), Pointer(scratch.Cacheable()) + offset / 32, size);
        FsaA3Dma::Store(reinterpret_cast<__gm__ uint8_t *>(output.unionCache) + base + range.begin + offset,
            scratch.Flags(), size);
    }
    FsaA3Dma::Store(reinterpret_cast<__gm__ uint32_t *>(workerSpace + kHeaderWords),
        scratch.Protected(), protectedWords);
    Record(workerSpace, scratch, int32_t(missing));
}

template<class Scratch>
__aicore__ inline bool Merge(__gm__ const int32_t *workspace, Scratch scratch, uint32_t capacity,
    uint32_t count, uint32_t &missing) {
    auto header = scratch.Small().template ReinterpretCast<int32_t>();
    auto parts = workspace + kHeaderWords + kBitsetWords;
    for (uint32_t worker = 0; worker < kWorkers; ++worker) {
        FsaA3Dma::Load(header, parts + worker * kWorkerWords, 1);
        const auto range = Split(count, worker);
        const int32_t workerMissing = Pointer(header)[0];
        if (workerMissing < 0 || uint32_t(workerMissing) > range.end - range.begin) return false;
        missing += uint32_t(workerMissing);
    }
    if (missing == 0) return true;

    const uint32_t words = (capacity + 31) / 32;
    auto first = reinterpret_cast<__gm__ const uint32_t *>(parts + kHeaderWords);
    auto temporary = scratch.Keys().template ReinterpretCast<uint32_t>();
    auto accumulated = scratch.Protected();
    FsaA3Dma::Load(accumulated, first, words);
    for (uint32_t worker = 1; worker < kWorkers; ++worker) {
        FsaA3Dma::Load(temporary, first + worker * kWorkerWords, words);
        SetFlag<HardEvent::S_V>(5);
        WaitFlag<HardEvent::S_V>(5);
        Or(accumulated.template ReinterpretCast<uint16_t>(), accumulated.template ReinterpretCast<uint16_t>(),
            temporary.template ReinterpretCast<uint16_t>(), words * 2);
        SetFlag<HardEvent::V_S>(5);
        WaitFlag<HardEvent::V_S>(5);
    }
    return true;
}
}
