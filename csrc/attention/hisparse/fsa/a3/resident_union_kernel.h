#include "control_runtime.h"
#pragma once

namespace ResidentUnion {

__aicore__ inline void Snapshot(
    __gm__ const int64_t *owners, __gm__ const int64_t *keys,
    __gm__ const int32_t *slots, __gm__ const bool *cacheable,
    __gm__ const int32_t *counts, __gm__ int32_t *error,
    __gm__ int64_t *lease_owners, __gm__ int64_t *lease_keys,
    __gm__ int64_t *lease_slots, __gm__ bool *lease_cacheable,
    __gm__ int32_t *lease_counts, __ubuf__ uint32_t *scratch,
    uint32_t batch, uint32_t batches, uint32_t width,
    uint32_t requests, uint32_t capacity) {
    const uint32_t lane = 0U;
    const int64_t owner = owners[batch];
    const int32_t count = counts[batch];
    uint32_t bad = owner < 0 || owner >= requests || count < 0 || count > static_cast<int32_t>(width) ||
        count > static_cast<int32_t>(capacity) || (owner == 0 && count != 0);
    for (uint32_t other = lane; other < batches; other += 1U)
        bad |= owner > 0 && other != batch && owners[other] == owner;
    for (uint32_t slot = lane; slot < capacity; slot += 1U) scratch[slot] = 0;
    FsaA3Control::Fence();
    const bool range = owner > 0 && owner < requests && count >= 0 &&
        count <= static_cast<int32_t>(width) && count <= static_cast<int32_t>(capacity);
    for (uint32_t entry = lane; range && entry < static_cast<uint32_t>(count); entry += 1U) {
        const uint32_t position = batch * width + entry;
        const int64_t key = keys[position];
        const int32_t slot = slots[position];
        const bool valid_slot = slot >= 0 && slot < capacity;
        bad |= key < 0 || key == INT64_MAX || !valid_slot;
        if (valid_slot) bad |= FsaA3Control::ExclusiveAdd(scratch + slot, 1U) != 0;
        lease_keys[position] = key;
        lease_slots[position] = slot;
        lease_cacheable[position] = cacheable[position];
    }
    FsaA3Control::Fence();
    scratch[lane] = bad;
    FsaA3Control::Fence();
    if (lane == 0) {
        uint32_t invalid = 0;
        for (uint32_t thread = 0; thread < 1U; ++thread) invalid |= scratch[thread];
        lease_counts[batch] = invalid || owner == 0 ? 0 : count;
        lease_owners[batch] = !invalid && owner > 0 && count > 0 ? owner : 0;
        if (invalid) FsaA3Control::ExclusiveMax(error, int32_t{2});
    }
    FsaA3Control::Fence();
}

}
