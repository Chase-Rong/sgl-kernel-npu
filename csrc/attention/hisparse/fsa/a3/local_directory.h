#pragma once

#include "resident_directory_kernel.h"
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
#include "dma.h"
#endif

namespace FsaA3LocalDirectory {

__aicore__ inline uint32_t ProbeStart(int64_t key) {
    const auto bits = static_cast<uint64_t>(key);
    const uint32_t high = static_cast<uint32_t>(bits >> 32U);
    const uint32_t low = static_cast<uint32_t>(bits);
    return ResidentDirectory::Hash(high == 0 ? low : low ^ ResidentDirectory::Hash(high));
}

template<class Identity>
__aicore__ inline int32_t InsertKnownAbsent(
    __ubuf__ int32_t *entries, uint32_t mask, Identity identity, uint32_t capacity,
    int32_t slot, uint32_t start, uint32_t bound) {
    for (uint32_t distance = 0; distance < bound; ++distance) {
        const uint32_t bucket = (start + distance) & mask;
        const int32_t entry = entries[bucket];
        if (entry == ResidentDirectory::kEmpty || entry == ResidentDirectory::kTombstone) {
            entries[bucket] = slot;
            return entry == ResidentDirectory::kTombstone ? 1 : 0;
        }
        if (entry < 0 || static_cast<uint32_t>(entry) >= capacity ||
            identity[entry] < 0 || entry == slot) return -2;
    }
    return -1;
}

template<class Identity>
__aicore__ inline int32_t Insert(
    __ubuf__ int32_t *entries, uint32_t size, Identity identity,
    uint32_t capacity, int64_t slot, uint32_t probeLimit = 128,
    __ubuf__ uint32_t *reusedTombstone = nullptr, bool knownAbsent = false) {
    if (reusedTombstone != nullptr) *reusedTombstone = 0;
    if (!ResidentDirectory::ValidShape(capacity, size) || slot < 0 || slot >= capacity)
        return -2;
    if (identity[slot] < 0) return -2;
    const int32_t target = static_cast<int32_t>(slot);
    const uint32_t start = ResidentDirectory::KeyHash(identity[slot]);
    const uint32_t bound = probeLimit < size ? probeLimit : size;
    bool complete = knownAbsent;
    for (uint32_t distance = 0; !knownAbsent && distance < bound; ++distance) {
        const int32_t entry = entries[(start + distance) & (size - 1)];
        if (entry == ResidentDirectory::kEmpty) {
            complete = true;
            break;
        }
        if (entry == ResidentDirectory::kTombstone) continue;
        if (entry < 0 || static_cast<uint32_t>(entry) >= capacity) return -2;
        if (identity[entry] < 0 || entry == slot) return -2;
    }
    if (!complete) return -1;
    const int32_t result = InsertKnownAbsent(entries, size - 1, identity, capacity, target, start, bound);
    if (reusedTombstone != nullptr && result == 1) *reusedTombstone = 1;
    return result == 1 ? 0 : result;
}

template<class Identity>
__aicore__ inline int32_t RemovePresent(
    __ubuf__ int32_t *entries, uint32_t mask, Identity identity, uint32_t capacity,
    int32_t slot, uint32_t start, uint32_t bound) {
    for (uint32_t distance = 0; distance < bound; ++distance) {
        const uint32_t bucket = (start + distance) & mask;
        const int32_t entry = entries[bucket];
        if (entry == slot) {
            entries[bucket] = ResidentDirectory::kTombstone;
            return 0;
        }
        if (static_cast<uint32_t>(entry) >= capacity) {
            if (entry == ResidentDirectory::kTombstone) continue;
            return -2;
        }
        if (identity[entry] < 0) return -2;
    }
    return -1;
}

template<class Identity>
__aicore__ inline int32_t Remove(
    __ubuf__ int32_t *entries, uint32_t size, Identity identity,
    uint32_t capacity, int64_t slot, uint32_t probeLimit = 128) {
    if (!ResidentDirectory::ValidShape(capacity, size) || slot < 0 || slot >= capacity)
        return -2;
    if (identity[slot] < 0) return -2;
    const uint32_t bound = probeLimit < size ? probeLimit : size;
    return RemovePresent(entries, size - 1, identity, capacity, static_cast<int32_t>(slot),
        ProbeStart(identity[slot]), bound);
}

#ifndef RESIDENT_LIFECYCLE_CPU_TEST
__aicore__ inline bool Load(AscendC::LocalTensor<int32_t> local,
    __gm__ const int32_t *ownerEntries, uint32_t size, uint32_t capacity) {
    if (!ResidentDirectory::ValidShape(capacity, size) || size > UINT32_MAX / sizeof(int32_t))
        return false;
    FsaA3Dma::Load(local, ownerEntries, size);
    return true;
}

__aicore__ inline bool Store(__gm__ int32_t *ownerEntries,
    AscendC::LocalTensor<int32_t> local, uint32_t size, uint32_t capacity) {
    if (!ResidentDirectory::ValidShape(capacity, size) || size > UINT32_MAX / sizeof(int32_t))
        return false;
    FsaA3Dma::Store(ownerEntries, local, size);
    return true;
}
#endif

}
