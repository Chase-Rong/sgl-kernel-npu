#pragma once

#include <cstdint>

namespace ResidentDirectory {

constexpr int32_t kEmpty = -1;
constexpr int32_t kTombstone = -2;
constexpr int64_t kCold = 0;
constexpr int64_t kReady = 1;
constexpr int64_t kDirty = 2;
constexpr int64_t kBypass = 3;
constexpr uint32_t kControlWidth = 8;
constexpr uint32_t kState = 0;
constexpr uint32_t kGeneration = 1;
constexpr uint32_t kEpoch = 2;
constexpr uint32_t kVersion = 3;
constexpr uint32_t kSerial = 4;
constexpr uint32_t kLive = 5;
constexpr uint32_t kTombs = 6;
constexpr uint32_t kCooldown = 7;

__simt_callee__ inline uint32_t Hash(uint32_t key)
{
    key ^= key >> 16U;
    key *= 0x7feb352dU;
    key ^= key >> 15U;
    key *= 0x846ca68bU;
    return key ^ (key >> 16U);
}

__simt_callee__ inline uint32_t KeyHash(int64_t key)
{
    return Hash(static_cast<uint32_t>(key) ^ Hash(static_cast<uint64_t>(key) >> 32U));
}

__simt_callee__ inline bool ValidShape(uint32_t capacity, uint32_t size)
{
    return capacity > 0 && capacity <= INT32_MAX && size >= 2 && (size & (size - 1)) == 0 &&
           static_cast<uint64_t>(size) >= 2ULL * capacity && static_cast<uint64_t>(size) < 4ULL * capacity;
}

__simt_callee__ inline bool Match(__gm__ const int64_t *control, int64_t generation, int64_t epoch, int64_t version,
                                  int64_t serial)
{
    return control[kState] == kReady && control[kGeneration] == generation && control[kEpoch] == epoch &&
           control[kVersion] == version && control[kSerial] == serial;
}

__simt_callee__ inline int32_t Insert(__gm__ int32_t *entries, uint32_t size, __gm__ const int64_t *identity,
                                      uint32_t capacity, int64_t slot, uint32_t probeLimit = 128,
                                      __ubuf__ uint32_t *reusedTombstone = nullptr, bool knownAbsent = false)
{
    if (reusedTombstone != nullptr) *reusedTombstone = 0;
    if (!ValidShape(capacity, size) || slot < 0 || slot >= capacity) return -2;
    if (identity[slot] < 0) return -2;
    const int32_t target = static_cast<int32_t>(slot);
    const uint32_t start = KeyHash(identity[slot]);
    const uint32_t bound = probeLimit < size ? probeLimit : size;
    bool complete = knownAbsent;
    for (uint32_t distance = 0; !knownAbsent && distance < bound; ++distance) {
        const uint32_t bucket = (start + distance) & (size - 1);
        const int32_t entry = asc_atomic_cas(entries + bucket, kEmpty, kEmpty);
        if (entry == kEmpty) {
            complete = true;
            break;
        }
        if (entry == kTombstone) continue;
        if (entry < 0 || static_cast<uint32_t>(entry) >= capacity) return -2;
        if (identity[entry] < 0 || entry == slot) return -2;
    }
    if (!complete) return -1;
    for (uint32_t distance = 0; distance < bound; ++distance) {
        const uint32_t bucket = (start + distance) & (size - 1);
        const int32_t entry = asc_atomic_cas(entries + bucket, kEmpty, target);
        if (entry == kEmpty) return 0;
        if (entry == kTombstone && asc_atomic_cas(entries + bucket, kTombstone, target) == kTombstone) {
            if (reusedTombstone != nullptr) *reusedTombstone = 1;
            return 0;
        }
        if (entry != kTombstone) {
            if (entry < 0 || static_cast<uint32_t>(entry) >= capacity) return -2;
            if (identity[entry] < 0 || entry == slot) return -2;
        }
    }
    return -1;
}

__simt_callee__ inline int32_t Remove(__gm__ int32_t *entries, uint32_t size, __gm__ const int64_t *identity,
                                      uint32_t capacity, int64_t slot, uint32_t probeLimit = 128)
{
    if (!ValidShape(capacity, size) || slot < 0 || slot >= capacity) return -2;
    if (identity[slot] < 0) return -2;
    const int32_t target = static_cast<int32_t>(slot);
    const uint32_t start = KeyHash(identity[slot]);
    const uint32_t bound = probeLimit < size ? probeLimit : size;
    for (uint32_t distance = 0; distance < bound; ++distance) {
        const uint32_t bucket = (start + distance) & (size - 1);
        const int32_t entry = asc_atomic_cas(entries + bucket, kEmpty, kEmpty);
        if (entry == kEmpty) return -2;
        if (entry == kTombstone) continue;
        if (entry < 0 || static_cast<uint32_t>(entry) >= capacity) return -2;
        if (identity[entry] < 0) return -2;
        if (entry == slot) {
            return asc_atomic_cas(entries + bucket, target, kTombstone) == target ? 0 : -2;
        }
    }
    return -1;
}

__simt_callee__ inline int32_t Lookup(__gm__ const int32_t *entries, uint32_t size, __gm__ const int64_t *identity,
                                      __gm__ const bool *allocated, __gm__ const bool *payload, __gm__ bool *reusable,
                                      uint32_t capacity, int64_t key, bool cacheable, uint32_t probeLimit = 128)
{
    if (!ValidShape(capacity, size) || key < 0) return -2;
    const uint32_t start = KeyHash(key);
    const uint32_t bound = probeLimit < size ? probeLimit : size;
    int32_t minimum = static_cast<int32_t>(capacity);
    for (uint32_t distance = 0; distance < bound; ++distance) {
        const int32_t entry = entries[(start + distance) & (size - 1)];
        if (entry == kEmpty) return minimum;
        if (entry == kTombstone) continue;
        if (entry < 0 || static_cast<uint32_t>(entry) >= capacity) return -2;
        const int64_t found = identity[entry];
        if (found < 0) return -2;
        if (found != key) continue;
        if (!cacheable)
            reusable[entry] = false;
        else if (allocated[entry] && payload[entry] && reusable[entry] && entry < minimum)
            minimum = entry;
    }
    return -1;
}

__simt_callee__ inline bool Ensure(__gm__ int32_t *entries, __gm__ int64_t *control, __gm__ const int64_t *identity,
                                   uint32_t capacity, uint32_t size, int64_t generation, int64_t epoch, int64_t version,
                                   int64_t serial, __ubuf__ uint32_t *scratch)
{
    if (Match(control, generation, epoch, version, serial) && control[kLive] >= 0 && control[kLive] <= capacity &&
        control[kTombs] >= 0 && control[kTombs] <= size / 8 &&
        control[kLive] + control[kTombs] <= static_cast<int64_t>(3ULL * size / 4))
        return true;
    const uint32_t lane = threadIdx.x;
    const bool cooling = control[kState] == kBypass && control[kCooldown] > 0;
    if (cooling) {
        asc_syncthreads();
        if (lane == 0) --control[kCooldown];
        asc_threadfence();
        asc_syncthreads();
        return false;
    }
    if (!ValidShape(capacity, size)) {
        asc_syncthreads();
        if (lane == 0) {
            control[kState] = kDirty;
            control[kCooldown] = 0;
        }
        asc_threadfence();
        asc_syncthreads();
        return false;
    }
    asc_syncthreads();
    if (lane == 0) control[kState] = kDirty;
    for (uint32_t bucket = lane; bucket < size; bucket += blockDim.x)
        entries[bucket] = kEmpty;
    scratch[lane] = 0;
    asc_threadfence();
    asc_syncthreads();
    uint32_t live = 0;
    uint32_t invalid = 0;
    for (uint32_t slot = lane; slot < capacity; slot += blockDim.x) {
        if (identity[slot] < 0) continue;
        ++live;
        const int32_t result =
            Insert(entries, size, identity, capacity, static_cast<int32_t>(slot), 128, nullptr, true);
        invalid |= result == -1 ? 1U : result == -2 ? 2U : 0U;
    }
    if (invalid) asc_atomic_or(scratch, invalid);
    asc_threadfence();
    asc_syncthreads();
    const uint32_t failures = scratch[0];
    asc_syncthreads();
    scratch[lane] = live;
    asc_syncthreads();
    if (lane == 0) {
        uint32_t total = 0;
        for (uint32_t thread = 0; thread < blockDim.x; ++thread)
            total += scratch[thread];
        control[kGeneration] = generation;
        control[kEpoch] = epoch;
        control[kVersion] = version;
        control[kSerial] = serial;
        control[kLive] = total;
        control[kTombs] = 0;
        control[kCooldown] = failures == 1 ? 128 : 0;
    }
    asc_threadfence();
    asc_syncthreads();
    if (lane == 0) control[kState] = failures & 2U ? kDirty : failures ? kBypass : kReady;
    asc_threadfence();
    asc_syncthreads();
    return failures == 0;
}

}  // namespace ResidentDirectory
