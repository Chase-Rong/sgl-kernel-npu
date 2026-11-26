#pragma once

#include <cstdint>

#ifndef RESIDENT_LIFECYCLE_INLINE
#define RESIDENT_LIFECYCLE_INLINE inline
#endif

namespace ResidentLifecycle {

constexpr int64_t kAbi = 1;
constexpr int64_t kMaxCapacity = 16384;
constexpr int64_t kMaxRows = 6144;
constexpr int64_t kMaxTopk = 2051;
constexpr int64_t kMaxRequests = 32767;
constexpr int8_t kActive = 0;
constexpr int8_t kPending = 1;
constexpr int8_t kReleased = 2;
constexpr uint32_t kUnstable = uint32_t{1} << 31;
constexpr uint32_t kOccurrence = kUnstable - 1;
constexpr uint32_t kThreads = 256;

RESIDENT_LIFECYCLE_INLINE bool ValidDestination(int64_t owner, int64_t key, int64_t slot, uint32_t requests,
                                                uint32_t capacity, bool blocked)
{
    return owner > 0 && owner < requests && key >= 0 && key < INT64_MAX && slot >= 0 && slot < capacity && !blocked;
}

RESIDENT_LIFECYCLE_INLINE bool RecordHit(int64_t old_identity, int64_t key, bool payload, bool reusable)
{
    return old_identity == key && payload && reusable;
}

RESIDENT_LIFECYCLE_INLINE bool Executing(bool active, bool terminal, int64_t lease_serial, int64_t layer_serial,
                                         int32_t inflight)
{
    return active && !terminal && lease_serial == layer_serial && inflight > 0;
}

RESIDENT_LIFECYCLE_INLINE bool Publish(bool executing, bool success, int64_t lease_generation, int64_t generation,
                                       int64_t lease_epoch, int64_t epoch, int64_t lease_version,
                                       int64_t planner_version, int8_t release, bool check_epoch, int64_t current_epoch)
{
    return executing && success && lease_generation == generation && lease_epoch == epoch &&
           lease_version == planner_version && release == kActive && (!check_epoch || lease_epoch == current_epoch);
}

RESIDENT_LIFECYCLE_INLINE int64_t NextSerial(int64_t serial, bool active)
{
    return static_cast<int64_t>(static_cast<uint64_t>(serial) + static_cast<uint64_t>(active));
}

RESIDENT_LIFECYCLE_INLINE uint32_t Candidate(uint32_t position, bool unstable)
{
    return (position + 1) | (unstable ? kUnstable : 0U);
}

RESIDENT_LIFECYCLE_INLINE uint64_t BankOffset(uint32_t layer, uint32_t owner, uint32_t slot, uint32_t requests,
                                              uint32_t capacity)
{
    return static_cast<uint64_t>(layer) * (static_cast<uint64_t>(requests) * capacity + 1) +
           static_cast<uint64_t>(owner) * capacity + slot;
}

static_assert(2 * kMaxCapacity * sizeof(uint32_t) <= 128 * 1024);
static_assert(kMaxRows * kMaxTopk < kOccurrence);

}  // namespace ResidentLifecycle
