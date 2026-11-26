#pragma once

namespace ExternalPlan {
__simt_callee__ inline uint32_t GroupedPosition(uint32_t unit)
{
    const uint32_t column = unit % 515;
    return unit / 515 * 2051 + (column < 512 ? column * 4 : 2048 + column - 512);
}

__simt_callee__ inline uint32_t GroupedWidth(uint32_t unit)
{
    return unit % 515 < 512 ? 4 : 1;
}

__simt_callee__ inline uint32_t GroupedHash(int64_t key, uint32_t width)
{
    return KeyHash(key) ^ (width == 4 ? 0x9e3779b9U : 0x85ebca6bU);
}

__simt_callee__ inline int32_t TryGroupedUnion(__gm__ const int64_t *keys, __gm__ const bool *stable,
                                               __gm__ int32_t *rowUnion, __gm__ int64_t *unionKeys,
                                               __gm__ int32_t *unionOwners, __ubuf__ int32_t *storage,
                                               __ubuf__ uint32_t *scratch, __ubuf__ int32_t *columnMap, uint32_t begin,
                                               uint32_t end, uint32_t K, uint32_t W, int64_t hostTokens,
                                               bool sharedColumns, bool enabled)
{
    if (!enabled || K != 2051 || end <= begin || end - begin > 6 || hostTokens < 4) return -1;
    const uint32_t rowCount = sharedColumns ? 1 : end - begin;
    const uint32_t units = rowCount * 515;
    uint32_t hashSize = 2;
    while (hashSize < 2 * units)
        hashSize <<= 1;
    if (static_cast<uint64_t>(hashSize) + units > static_cast<uint64_t>(W) * 2 ||
        static_cast<uint64_t>(end - begin) * K > W)
        return -1;

    const uint32_t lane = threadIdx.x;
    uint32_t invalid = 0;
    for (uint32_t unit = lane; unit < (end - begin) * 515; unit += blockDim.x) {
        const uint32_t position = begin * K + GroupedPosition(unit);
        const int64_t key = keys[position];
        const uint32_t width = GroupedWidth(unit);
        if (width == 4) {
            if (key == -1) {
                for (uint32_t offset = 1; offset < 4; ++offset)
                    invalid |= keys[position + offset] != -1 || stable[position + offset] != stable[position];
            } else if (key < 0 || (key & 3) != 0 || key > hostTokens - 4)
                invalid = 1;
            else
                for (uint32_t offset = 1; offset < 4; ++offset)
                    invalid |= keys[position + offset] != key + offset || stable[position + offset] != stable[position];
        } else
            invalid |= key < -1 || key >= hostTokens;
    }
    if (Flags(scratch, invalid) != 0) return -1;

    auto unitMap = storage + hashSize;
    for (uint32_t bucket = lane; bucket < hashSize; bucket += blockDim.x)
        storage[bucket] = INT32_MAX;
    asc_syncthreads();
    uint32_t exhausted = 0;
    for (uint32_t unit = lane; unit < units; unit += blockDim.x) {
        const int64_t key = keys[begin * K + GroupedPosition(unit)];
        unitMap[unit] = -1;
        if (key < 0) continue;
        const uint32_t width = GroupedWidth(unit);
        uint32_t bucket = GroupedHash(key, width) & (hashSize - 1);
        bool inserted = false;
        for (uint32_t probe = 0; probe < hashSize; ++probe) {
            const int32_t found = asc_atomic_cas(storage + bucket, INT32_MAX, static_cast<int32_t>(unit));
            if (found == INT32_MAX ||
                (GroupedWidth(found) == width && keys[begin * K + GroupedPosition(found)] == key)) {
                asc_atomic_min(storage + bucket, static_cast<int32_t>(unit));
                unitMap[unit] = bucket;
                inserted = true;
                break;
            }
            bucket = (bucket + 1) & (hashSize - 1);
        }
        exhausted |= !inserted;
    }
    asc_syncthreads();
    uint32_t overlap = exhausted;
    for (uint32_t unit = lane; unit < units; unit += blockDim.x) {
        if (GroupedWidth(unit) != 1) continue;
        const int64_t key = keys[begin * K + GroupedPosition(unit)];
        if (key < 0) continue;
        const int64_t quad = key - (key & 3);
        uint32_t bucket = GroupedHash(quad, 4) & (hashSize - 1);
        for (uint32_t probe = 0; probe < hashSize; ++probe) {
            const int32_t found = storage[bucket];
            if (found == INT32_MAX) break;
            if (GroupedWidth(found) == 4 && keys[begin * K + GroupedPosition(found)] == quad) {
                overlap = 1;
                break;
            }
            bucket = (bucket + 1) & (hashSize - 1);
        }
    }
    if (Flags(scratch, overlap) != 0) return -1;

    const uint32_t span = (units + blockDim.x - 1) / blockDim.x;
    const uint32_t lower = lane * span;
    const uint32_t upper = lower + span < units ? lower + span : units;
    uint32_t contribution = 0;
    for (uint32_t unit = lower; unit < upper; ++unit) {
        const int32_t bucket = unitMap[unit];
        if (bucket >= 0 && storage[bucket] == unit) contribution += GroupedWidth(unit);
    }
    uint32_t prefix = Prefix(scratch, contribution);
    const uint32_t count = scratch[255];
    if (count > W) return -1;
    for (uint32_t unit = lower; unit < upper; ++unit) {
        const int32_t bucket = unitMap[unit];
        if (bucket < 0 || storage[bucket] != unit) continue;
        const uint32_t position = begin * K + GroupedPosition(unit);
        for (uint32_t offset = 0; offset < GroupedWidth(unit); ++offset) {
            unionKeys[prefix + offset] = keys[position + offset];
            unionOwners[prefix + offset] = position + offset;
        }
        unitMap[unit] = -static_cast<int32_t>(prefix) - 2;
        prefix += GroupedWidth(unit);
    }
    asc_threadfence();
    asc_syncthreads();
    for (uint32_t bucket = lane; bucket < hashSize; bucket += blockDim.x) {
        const int32_t firstUnit = storage[bucket];
        if (firstUnit != INT32_MAX) storage[bucket] = -unitMap[firstUnit] - 2;
    }
    asc_syncthreads();
    for (uint32_t unit = lane; unit < units; unit += blockDim.x) {
        const int32_t mapped = unitMap[unit];
        const int32_t unionIndex = mapped <= -2 ? -mapped - 2 : (mapped >= 0 ? storage[mapped] : -1);
        const uint32_t position = begin * K + GroupedPosition(unit);
        for (uint32_t offset = 0; offset < GroupedWidth(unit); ++offset) {
            const int32_t value = unionIndex >= 0 ? unionIndex + offset : -1;
            rowUnion[position + offset] = value;
            if (columnMap != nullptr) columnMap[position + offset - begin * K] = value;
        }
    }
    asc_syncthreads();
    if (sharedColumns)
        for (uint32_t position = (begin + 1) * K + lane; position < end * K; position += blockDim.x)
            rowUnion[position] = rowUnion[begin * K + (position - begin * K) % K];
    asc_threadfence();
    asc_syncthreads();
    return static_cast<int32_t>(count);
}

__simt_callee__ inline void GroupedRestoreHash(__ubuf__ int32_t *hash, uint32_t hashSize,
                                               __gm__ const int64_t *unionKeys, uint32_t count)
{
    for (uint32_t bucket = threadIdx.x; bucket < hashSize; bucket += blockDim.x)
        hash[bucket] = INT32_MAX;
    asc_syncthreads();
    for (uint32_t entry = threadIdx.x; entry < count; entry += blockDim.x) {
        uint32_t bucket = KeyHash(unionKeys[entry]) & (hashSize - 1);
        for (uint32_t probe = 0; probe < hashSize; ++probe) {
            if (asc_atomic_cas(hash + bucket, INT32_MAX, static_cast<int32_t>(entry)) == INT32_MAX) break;
            bucket = (bucket + 1) & (hashSize - 1);
        }
    }
    asc_syncthreads();
}
}  // namespace ExternalPlan
