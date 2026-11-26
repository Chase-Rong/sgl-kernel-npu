#pragma once
#include "../fsa_attention/op_kernel/arch35/fsa_prepared_plan.h"

namespace FsaProducerLease {

__simt_vf__ __launch_bounds__(256) void Acquire(
    __gm__ const int64_t *owners, __gm__ const int32_t *ends, __gm__ const int64_t *keys, __gm__ const int32_t *slots,
    __gm__ const bool *cacheable, __gm__ const int32_t *counts, __gm__ const int64_t *bankIdentity,
    __gm__ bool *bankAllocated, __gm__ bool *bankPayload, __gm__ bool *bankReusable, __gm__ const int64_t *generation,
    __gm__ const int64_t *epoch, __gm__ const int64_t *version, __gm__ const int8_t *release,
    __gm__ const bool *blocked, __gm__ int32_t *inflight, __gm__ int64_t *serial, __gm__ int32_t *aggregate,
    __gm__ int32_t *error, __gm__ bool *leaseActive, __gm__ int64_t *leaseGeneration, __gm__ int64_t *leaseEpoch,
    __gm__ int64_t *leaseVersion, __gm__ int64_t *leaseSerial, __gm__ bool *leaseTerminal, __gm__ int64_t *leaseOwners,
    __gm__ int64_t *leaseKeys, __gm__ int64_t *leaseSlots, __gm__ bool *leaseCacheable, __gm__ int32_t *leaseCounts,
    __gm__ int64_t *expected, __gm__ int64_t *nativeOwners, __gm__ int32_t *nativeRows, __gm__ int32_t *nativeLogical,
    __gm__ int32_t *nativeUnion, __gm__ const int32_t *rowBatch, __gm__ const int32_t *safe,
    __gm__ const int32_t *rowUnion, __gm__ int16_t *membership, __gm__ int32_t *status, __ubuf__ uint32_t *scratch,
    uint32_t batch, uint32_t B, uint32_t T, uint32_t K, uint32_t W, uint32_t C, uint32_t Q, int64_t instance,
    int64_t layerId, __gm__ const bool *misses = nullptr, bool verifiedBorrow = false)
{
    using namespace FsaPreparedPlan;
    const uint32_t lane = threadIdx.x;
    const int64_t owner = owners[batch];
    const int32_t count = counts[batch];
    const bool validOwner = owner > 0 && owner < Q;
    const bool range = validOwner && count >= 0 && count <= static_cast<int32_t>(W) && count <= static_cast<int32_t>(C);
    const auto sequence = reinterpret_cast<__gm__ const int32_t *>(membership);
    const bool readOnly = sequence[2 * B + batch] == (kPreparedMagic | kReadOnly);
    uint32_t bad = owner < 0 || owner >= Q || count < 0 || count > static_cast<int32_t>(W) ||
                   count > static_cast<int32_t>(C) || (owner == 0 && count != 0);
    for (uint32_t other = lane; other < B; other += blockDim.x)
        bad |= owner > 0 && other != batch && owners[other] == owner;
    uint32_t destinations = 0;
    for (uint32_t entry = lane; range && !(verifiedBorrow && readOnly) && entry < static_cast<uint32_t>(count);
         entry += blockDim.x) {
        const uint64_t position = uint64_t(batch) * W + entry;
        const int64_t key = keys[position];
        const int32_t slot = slots[position];
        bad |= key < 0 || key == INT64_MAX || slot < 0 || slot >= C;
        const bool borrowed = readOnly || (misses != nullptr && !misses[position]);
        destinations += !borrowed;
        if (borrowed) {
            if (slot >= 0 && slot < C) {
                const uint64_t bank = uint64_t(owner) * C + slot;
                bad |= !cacheable[position] || bankIdentity[bank] != key || !bankAllocated[bank] ||
                       !bankPayload[bank] || !bankReusable[bank];
            }
        } else if (misses == nullptr) {
            leaseKeys[position] = key;
            leaseSlots[position] = slot;
            leaseCacheable[position] = cacheable[position];
        }
    }
    uint32_t warpBad = asc_reduce_add(bad);
    if (lane % warpSize == 0) scratch[lane / warpSize] = warpBad;
    asc_syncthreads();
    if (lane == 0) {
        uint32_t invalid = 0;
        for (uint32_t warp = 0; warp < blockDim.x / warpSize; ++warp)
            invalid |= scratch[warp];
        int32_t previous = 0;
        uint32_t begin = 0, end = 0;
        bool malformed = false;
        for (uint32_t index = 0; index < B; ++index) {
            const int32_t next = ends[index];
            malformed |= next < 0 || next > static_cast<int32_t>(T) || next < previous;
            if (index == batch) {
                begin = static_cast<uint32_t>(previous);
                end = static_cast<uint32_t>(next);
            }
            previous = next;
        }
        invalid |= malformed;
        uint32_t clearEnd = batch + 1 == B ? T : end;
        if (malformed) {
            begin = 0;
            end = batch == 0 ? T : 0;
            clearEnd = end;
        }
        const bool busy = validOwner && inflight[owner] > 0;
        const bool rejected = invalid || status[batch] != 0;
        const bool active =
            !rejected && range && count > 0 && inflight[owner] == 0 && release[owner] == 0 && !blocked[owner];
        if (busy) asc_atomic_max(error, int32_t{1});
        if (invalid) {
            asc_atomic_max(error, int32_t{2});
            asc_atomic_max(status + batch, int32_t{4});
        }
        leaseOwners[batch] = !rejected && range && count > 0 ? owner : 0;
        leaseCounts[batch] = !rejected && range && !readOnly ? count : 0;
        scratch[0] = uint32_t(active) | (uint32_t(rejected) << 1);
        scratch[1] = begin;
        scratch[2] = end;
        scratch[3] = clearEnd;
    }
    asc_syncthreads();
    const bool active = (scratch[0] & 1U) != 0;
    const bool invalid = (scratch[0] & 2U) != 0;
    const uint32_t begin = scratch[1];
    const uint32_t end = scratch[2];
    const uint32_t clearEnd = scratch[3];
    asc_syncthreads();
    if (misses != nullptr && !readOnly) {
        const uint32_t warp = lane / warpSize;
        const uint32_t offset = lane % warpSize;
        uint32_t inclusive = destinations;
        for (uint32_t step = 1; step < warpSize; step <<= 1) {
            const uint32_t previous = asc_shfl_up(inclusive, step);
            if (offset >= step) inclusive += previous;
        }
        if (offset + 1 == warpSize) scratch[warp] = inclusive;
        asc_syncthreads();
        uint32_t preceding = 0;
        for (uint32_t previous = 0; previous < warp; ++previous)
            preceding += scratch[previous];
        uint32_t destination = preceding + inclusive - destinations;
        if (lane == 0) {
            uint32_t total = 0;
            for (uint32_t previous = 0; previous < blockDim.x / warpSize; ++previous)
                total += scratch[previous];
            leaseCounts[batch] = active ? total : 0;
        }
        asc_syncthreads();
        for (uint32_t entry = lane; active && entry < static_cast<uint32_t>(count); entry += blockDim.x) {
            const uint64_t source = uint64_t(batch) * W + entry;
            if (!misses[source]) continue;
            const uint64_t output = uint64_t(batch) * W + destination++;
            leaseKeys[output] = keys[source];
            leaseSlots[output] = slots[source];
            leaseCacheable[output] = cacheable[source];
        }
        asc_threadfence();
        asc_syncthreads();
    }
    for (uint32_t entry = lane; active && !readOnly && entry < static_cast<uint32_t>(leaseCounts[batch]);
         entry += blockDim.x) {
        const uint64_t position = uint64_t(batch) * W + entry;
        const uint64_t bank = uint64_t(owner) * C + leaseSlots[position];
        const bool hit = bankIdentity[bank] == leaseKeys[position] && bankPayload[bank] && bankReusable[bank];
        bankAllocated[bank] = true;
        bankPayload[bank] = hit;
        bankReusable[bank] = hit;
    }
    if (lane == 0) {
        nativeOwners[batch] = active ? owner : 0;
        if (active) {
            const int64_t next = static_cast<int64_t>(static_cast<uint64_t>(serial[owner]) + uint64_t{1});
            leaseActive[owner] = true;
            leaseTerminal[owner] = false;
            leaseGeneration[owner] = generation[owner];
            leaseEpoch[owner] = epoch[owner];
            leaseVersion[owner] = version[owner];
            leaseSerial[owner] = next;
            serial[owner] = next;
            inflight[owner] += 1;
            asc_atomic_add(aggregate + owner, int32_t{1});
            expected[batch * 9] = 0x485350335631LL;
            expected[batch * 9 + 1] = instance;
            expected[batch * 9 + 2] = layerId;
            expected[batch * 9 + 3] = owner;
            expected[batch * 9 + 4] = generation[owner];
            expected[batch * 9 + 5] = epoch[owner];
            expected[batch * 9 + 6] = next;
            expected[batch * 9 + 7] = next;
            expected[batch * 9 + 8] = version[owner];
        } else {
            for (uint32_t field = 0; field < 9; ++field)
                expected[batch * 9 + field] = -1;
            auto seq = reinterpret_cast<__gm__ int32_t *>(membership);
            seq[B + batch] = 0;
            seq[2 * B + batch] = kPreparedMagic | (invalid ? kInvalid : kReadOnly);
        }
    }
    if (nativeLogical == nullptr && nativeUnion == nullptr && active) {
        for (uint32_t row = begin + lane; row < clearEnd; row += blockDim.x)
            nativeRows[row] =
                row < end && rowBatch[row] == static_cast<int32_t>(batch) ? static_cast<int32_t>(batch) : -1;
    } else {
        for (uint32_t offset = lane; offset < (clearEnd - begin) * K; offset += blockDim.x) {
            const uint32_t position = begin * K + offset;
            const uint32_t row = position / K;
            const bool selected = active && row < end && rowBatch[row] == static_cast<int32_t>(batch);
            if (nativeLogical != nullptr) nativeLogical[position] = selected ? safe[position] : -1;
            if (nativeUnion != nullptr) nativeUnion[position] = selected ? rowUnion[position] : -1;
            if (position % K == 0) nativeRows[row] = selected ? static_cast<int32_t>(batch) : -1;
            if (!active && row < end)
                membership[int64_t(row) * kMembershipInt16Stride + kControlInt16Offset - K + position % K] = 0;
        }
    }
    for (uint32_t row = begin + lane; !active && row < end; row += blockDim.x) {
        const int64_t base = int64_t(row) * kMembershipInt16Stride + kControlInt16Offset;
        membership[base] = 0x5A4D;
        membership[base + 1] = 0x5A45;
        membership[base + 2] = K;
        membership[base + 3] = kControlInt16Offset - K;
        membership[base + 4] = 0;
        membership[base + 5] = 0x5A53;
        membership[base + 6] = C;
        membership[base + 7] = 3;
        membership[base + 8] = W;
        for (uint32_t field = 9; field < 16; ++field)
            membership[base + field] = 0;
    }
    asc_threadfence();
}

}  // namespace FsaProducerLease
