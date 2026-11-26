#pragma once

namespace ResidentUnion {

__simt_vf__ __launch_bounds__(256) void Snapshot(
    __gm__ const int64_t *owners, __gm__ const int64_t *keys, __gm__ const int32_t *slots, __gm__ const bool *cacheable,
    __gm__ const int32_t *counts, __gm__ int32_t *error, __gm__ int64_t *lease_owners, __gm__ int64_t *lease_keys,
    __gm__ int64_t *lease_slots, __gm__ bool *lease_cacheable, __gm__ int32_t *lease_counts, __ubuf__ uint32_t *scratch,
    uint32_t batch, uint32_t batches, uint32_t width, uint32_t requests, uint32_t capacity)
{
    const uint32_t lane = threadIdx.x;
    const int64_t owner = owners[batch];
    const int32_t count = counts[batch];
    uint32_t bad = owner < 0 || owner >= requests || count < 0 || count > static_cast<int32_t>(width) ||
                   count > static_cast<int32_t>(capacity) || (owner == 0 && count != 0);
    for (uint32_t other = lane; other < batches; other += blockDim.x)
        bad |= owner > 0 && other != batch && owners[other] == owner;
    for (uint32_t slot = lane; slot < capacity; slot += blockDim.x)
        scratch[slot] = 0;
    asc_syncthreads();
    const bool range = owner > 0 && owner < requests && count >= 0 && count <= static_cast<int32_t>(width) &&
                       count <= static_cast<int32_t>(capacity);
    for (uint32_t entry = lane; range && entry < static_cast<uint32_t>(count); entry += blockDim.x) {
        const uint32_t position = batch * width + entry;
        const int64_t key = keys[position];
        const int32_t slot = slots[position];
        const bool valid_slot = slot >= 0 && slot < capacity;
        bad |= key < 0 || key == INT64_MAX || !valid_slot;
        if (valid_slot) bad |= asc_atomic_add(scratch + slot, 1U) != 0;
        lease_keys[position] = key;
        lease_slots[position] = slot;
        lease_cacheable[position] = cacheable[position];
    }
    asc_syncthreads();
    scratch[lane] = bad;
    asc_syncthreads();
    if (lane == 0) {
        uint32_t invalid = 0;
        for (uint32_t thread = 0; thread < blockDim.x; ++thread)
            invalid |= scratch[thread];
        lease_counts[batch] = invalid || owner == 0 ? 0 : count;
        lease_owners[batch] = !invalid && owner > 0 && count > 0 ? owner : 0;
        if (invalid) asc_atomic_max(error, int32_t{2});
    }
    asc_threadfence();
}

}  // namespace ResidentUnion
