#pragma once
#include "kernel_operator.h"
#include "../fsa_attention/op_kernel/arch35/fsa_prepared_plan.h"

#if __CCE_AICORE__ == 310
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "simt_stage_cache.h"
using namespace AscendC;

namespace FsaConsumer {
using namespace FsaPreparedPlan;

__simt_callee__ inline uint32_t Sum(__ubuf__ uint32_t *scratch, uint32_t value)
{
    uint32_t lane = threadIdx.x;
    uint32_t warp = lane / warpSize;
    uint32_t reduced = asc_reduce_add(value);
    if (lane % warpSize == 0) scratch[warp] = reduced;
    asc_syncthreads();
    uint32_t partial = lane < blockDim.x / warpSize ? scratch[lane] : 0;
    uint32_t total = asc_reduce_add(partial);
    if (lane == 0) scratch[0] = total;
    asc_syncthreads();
    uint32_t result = scratch[0];
    asc_syncthreads();
    return result;
}

__simt_callee__ inline bool Header(__gm__ const int16_t *membership, uint32_t row, uint32_t K, uint32_t C, uint32_t W,
                                   int64_t owner)
{
    int64_t base = int64_t(row) * kMembershipInt16Stride + kControlInt16Offset;
    return membership[base] == 0x5A4D && membership[base + 1] == 0x5A45 && membership[base + 2] == K &&
           membership[base + 3] == kControlInt16Offset - K && membership[base + 4] == owner &&
           membership[base + 5] == 0x5A53 && membership[base + 6] == C && membership[base + 7] == 3 &&
           membership[base + 8] == W;
}

__simt_callee__ inline void SafeRows(__gm__ int32_t *safe, __gm__ int16_t *membership, uint32_t begin, uint32_t end,
                                     uint32_t K, uint32_t C, uint32_t W)
{
    for (uint32_t offset = threadIdx.x; offset < (end - begin) * K; offset += blockDim.x) {
        uint32_t position = begin * K + offset;
        safe[position] = -1;
        membership[int64_t(position / K) * kMembershipInt16Stride + kControlInt16Offset - K + position % K] = 0;
    }
    for (uint32_t row = begin + threadIdx.x; row < end; row += blockDim.x) {
        int64_t base = int64_t(row) * kMembershipInt16Stride + kControlInt16Offset;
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
}

__simt_callee__ inline uint32_t HashWord(uint32_t value)
{
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

__simt_callee__ inline uint32_t KeyHash(int64_t key)
{
    return HashWord(static_cast<uint32_t>(key) ^ HashWord(static_cast<uint64_t>(key) >> 32));
}

__simt_callee__ inline uint32_t KeyHashSize(uint32_t capacity)
{
    uint32_t size = 2;
    while (size < 2 * capacity && size < 32768)
        size <<= 1;
    return size;
}

__simt_vf__ __launch_bounds__(256) void Prepare(
    __gm__ const int32_t *table, __gm__ const int32_t *lengths, __gm__ const int32_t *ends,
    __gm__ const int32_t *logical, __gm__ const int64_t *requests, __gm__ const int32_t *rows,
    __gm__ const int32_t *rowUnion, __gm__ const int64_t *keys, __gm__ const int32_t *slots,
    __gm__ const int32_t *counts, __gm__ const bool *misses, __gm__ const int32_t *first, __gm__ const int32_t *ready,
    __gm__ int32_t *status, __gm__ int64_t *completion, __gm__ const int64_t *counters, __gm__ int32_t *safe,
    __gm__ int16_t *membership, __gm__ int32_t *selectionTable, __gm__ int32_t *selectionStatus, __ubuf__ int32_t *hash,
    __ubuf__ uint32_t *scratch, uint32_t b, uint32_t B, uint32_t T, uint32_t K, uint32_t W, uint32_t C, uint32_t Q,
    int64_t N, int64_t S, int64_t hostPages, uint32_t payloadValid, uint32_t phase)
{
    FsaSimtStageCache::Begin(status);
    uint32_t lane = threadIdx.x;
    auto seq = reinterpret_cast<__gm__ int32_t *>(membership);
    if (phase == 0) {
        uint32_t bad = payloadValid == 0;
        for (uint32_t batch = lane; batch < B; batch += blockDim.x) {
            int32_t begin = batch == 0 ? 0 : ends[batch - 1];
            int32_t end = ends[batch];
            bad |= begin < 0 || end < begin || end > T || lengths[batch] < 0 || int64_t(lengths[batch]) > N * 128 ||
                   seq[batch] != end || seq[B + batch] != lengths[batch];
        }
        bool invalid = Sum(scratch, bad) != 0;
        if (!invalid) {
            uint32_t end = ends[B - 1];
            for (uint32_t row = end + lane; row < T; row += blockDim.x)
                bad |= rows[row] != -1 || !Header(membership, row, K, C, W, 0);
            for (uint32_t pos = end * K + lane; pos < T * K; pos += blockDim.x)
                bad |= safe[pos] != -1 || rowUnion[pos] != -1 ||
                       membership[int64_t(pos / K) * kMembershipInt16Stride + kControlInt16Offset - K + pos % K] != 0;
            invalid = Sum(scratch, bad) != 0;
        }
        for (uint32_t row = lane; row < T; row += blockDim.x) {
            for (uint32_t subblock = 0; subblock < 2; ++subblock)
                for (uint32_t field = 0; field < kReportFields; ++field)
                    seq[int64_t(row) * kMembershipInt32Stride + kReportInt32Offset + subblock * kReportSubblockStride +
                        field] = 0;
        }
        for (uint32_t batch = lane; batch < B; batch += blockDim.x) {
            seq[2 * B + batch] = kPreparedMagic | (invalid ? kInvalid : kReadOnly);
            for (uint32_t field = 0; field < 9; ++field)
                completion[batch * 9 + field] = -1;
            if (invalid) {
                asc_atomic_max(status + batch, 4);
                seq[batch] = T;
                seq[B + batch] = 0;
            }
        }
        for (int64_t pos = lane; pos < int64_t(T) * (C / 128); pos += blockDim.x)
            selectionTable[pos] = 0;
        for (int64_t pos = lane; pos < int64_t(T) * S; pos += blockDim.x)
            selectionStatus[pos] = 0;
        if (invalid) SafeRows(safe, membership, 0, T, K, C, W);
        asc_threadfence();
        return;
    }
    if (phase == 2) {
        uint32_t begin = b == 0 ? 0 : ends[b - 1], end = ends[b];
        bool partition = begin <= end && end <= T;
        if (!partition) return;
        if (requests[b] == 0 || status[b] != 0) {
            SafeRows(safe, membership, begin, end, K, C, W);
            if (lane == 0) {
                seq[B + b] = 0;
                seq[2 * B + b] = kPreparedMagic | (status[b] ? kInvalid : kReadOnly);
            }
        }
        asc_syncthreads();
        if (lane == 0) {
            scratch[253] = static_cast<uint32_t>(requests[b]);
            scratch[254] = counts[b] >= 0 ? static_cast<uint32_t>(counts[b]) : 0;
            scratch[255] = seq[2 * B + b] & ~kPreparedMask;
        }
        asc_threadfence();
        return;
    }
    if (seq[2 * B + b] == (kPreparedMagic | kInvalid)) return;
    uint32_t begin = b == 0 ? 0 : ends[b - 1], end = ends[b];
    uint32_t total = (end - begin) * K;
    int64_t owner = requests[b];
    int32_t count = counts[b];
    uint32_t bad = status[b] != 0 || owner < 0 || owner >= Q || count < 0 || count > W || count > C || count > total ||
                   ((owner == 0 || begin == end) && count != 0);
    for (uint32_t other = lane; other < B; other += blockDim.x) {
        uint32_t otherBegin = other == 0 ? 0 : ends[other - 1];
        if (other != b && owner > 0 && begin < end && ends[other] > otherBegin && requests[other] == owner) bad = 1;
    }
    for (uint32_t field = lane; field < 4; field += blockDim.x)
        bad |= counters[b * 8 + field] != 0;
    for (uint32_t row = begin + lane; row < end; row += blockDim.x) {
        bad |= rows[row] != (owner > 0 ? static_cast<int32_t>(b) : -1) ||
               (owner > 0 && !Header(membership, row, K, C, W, owner));
        if (rows[row] >= 0 && rows[row] < B && rows[row] != b) asc_atomic_max(status + rows[row], 4);
    }
    if (owner == 0)
        for (uint32_t offset = lane; offset < total; offset += blockDim.x) {
            uint32_t position = begin * K + offset;
            bad |= logical[position] != -1 || rowUnion[position] != -1;
        }
    bool invalid = Sum(scratch, bad) != 0;
    uint32_t missOccurrences = 0, missing = 0;
    if (!invalid && owner > 0) {
        for (uint32_t slot = lane; slot < C; slot += blockDim.x)
            hash[slot] = -1;
        asc_syncthreads();
        for (uint32_t entry = lane; entry < count; entry += blockDim.x) {
            uint32_t index = b * W + entry;
            int32_t slot = slots[index], position = first[index];
            int64_t key = keys[index];
            bool inRange = slot >= 0 && slot < C && position >= begin * K && position < end * K;
            bool keyValid = key >= 0 && key / 128 < hostPages;
            bad |= !inRange || !keyValid || ready[index] != (misses[index] ? 1 : 2);
            if (entry > 0) bad |= first[index - 1] >= position;
            if (inRange) {
                bad |= rowUnion[position] != entry || safe[position] < 0;
                bad |= asc_atomic_cas(hash + slot, -1, static_cast<int32_t>(entry)) != -1;
            }
            missing += misses[index];
        }
        for (uint32_t offset = lane; offset < total; offset += blockDim.x) {
            uint32_t position = begin * K + offset;
            int32_t entry = rowUnion[position], token = safe[position];
            int32_t plan =
                membership[int64_t(position / K) * kMembershipInt16Stride + kControlInt16Offset - K + position % K];
            if (entry == -1) {
                bad |= token != -1 || plan != 0;
                continue;
            }
            if (entry < 0 || entry >= count || owner <= 0) {
                bad = 1;
                continue;
            }
            uint32_t index = b * W + entry;
            int32_t slot = slots[index];
            if (slot < 0 || slot >= C) {
                bad = 1;
                continue;
            }
            missOccurrences += misses[index];
            int64_t limit = int64_t(lengths[b]) - (end - begin) + offset / K;
            bad |=
                token != logical[position] || first[index] > position || plan != (misses[index] ? -slot - 1 : slot + 1);
            if (token < 0 || token >= lengths[b] || token > limit || int64_t(token) / 128 >= N) {
                bad = 1;
                continue;
            }
            int32_t page = table[int64_t(b) * N + token / 128];
            bad |= page < 0 || page >= hostPages || int64_t(page) * 128 + token % 128 != keys[index];
        }
        invalid = Sum(scratch, bad) != 0;
        if (!invalid) {
            uint32_t hashSize = KeyHashSize(static_cast<uint32_t>(count));
            for (uint32_t bucket = lane; bucket < hashSize; bucket += blockDim.x)
                hash[bucket] = -1;
            asc_syncthreads();
            for (uint32_t entry = lane; entry < count; entry += blockDim.x) {
                int64_t key = keys[b * W + entry];
                uint32_t bucket = KeyHash(key) & (hashSize - 1);
                bool inserted = false;
                for (uint32_t probe = 0; probe < hashSize; ++probe) {
                    int32_t found = asc_atomic_cas(hash + bucket, -1, static_cast<int32_t>(entry));
                    if (found == -1) {
                        inserted = true;
                        break;
                    }
                    if (keys[b * W + found] == key) {
                        bad = 1;
                        break;
                    }
                    bucket = (bucket + 1) & (hashSize - 1);
                }
                bad |= !inserted;
            }
            invalid = Sum(scratch, bad) != 0;
        }
    }
    uint32_t occurrenceMissCount = Sum(scratch, missOccurrences);
    uint32_t missCount = Sum(scratch, missing);
    if (invalid || owner == 0) SafeRows(safe, membership, begin, end, K, C, W);
    asc_threadfence();
    asc_syncthreads();
    if (lane == 0) {
        int32_t mode = missCount == 0 ? kReadOnly : (occurrenceMissCount == missCount ? kInlineUnique : kPreloadShared);
        if (owner == 0) seq[B + b] = 0;
        if (invalid) {
            asc_atomic_max(status + b, 4);
            seq[B + b] = 0;
            mode = kInvalid;
        }
        seq[2 * B + b] = kPreparedMagic | mode;
        scratch[253] = static_cast<uint32_t>(owner);
        scratch[254] = count >= 0 ? static_cast<uint32_t>(count) : 0;
        scratch[255] = mode;
    }
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(256) void PublishAlias(
    __gm__ const int32_t *ends, __gm__ const int32_t *rowUnion, __gm__ const int32_t *slots,
    __gm__ const int32_t *counts, __gm__ const bool *misses, __gm__ int32_t *ready, __gm__ int32_t *status,
    __gm__ int64_t *counters, __gm__ int32_t *safe, __gm__ int16_t *membership, __ubuf__ uint32_t *scratch, uint32_t b,
    uint32_t B, uint32_t T, uint32_t K, uint32_t W, uint32_t C, uint32_t actualLoads, uint32_t actualWrites)
{
    FsaSimtStageCache::Begin(status);
    uint32_t lane = threadIdx.x;
    auto seq = reinterpret_cast<__gm__ int32_t *>(membership);
    if (seq[2 * B + b] != (kPreparedMagic | kPreloadShared)) return;
    int32_t begin = b == 0 ? 0 : ends[b - 1], end = ends[b], count = counts[b];
    uint32_t bad = status[b] != 0 || begin < 0 || end <= begin || end > T || count < 0 || count > W || count > C;
    bool invalid = Sum(scratch, bad) != 0;
    uint32_t missing = 0, occurrences = 0;
#if defined(FSA_V4_PARALLEL_PRELOAD) && FSA_V4_PARALLEL_PRELOAD
    const int64_t recordedLoads = counters[b * 8];
    const int64_t recordedWrites = counters[b * 8 + 1];
    actualLoads = static_cast<uint32_t>(recordedLoads);
    actualWrites = static_cast<uint32_t>(recordedWrites);
    bad |= recordedLoads != actualLoads || recordedWrites != actualWrites;
#endif
    if (!invalid) {
        for (uint32_t entry = lane; entry < count; entry += blockDim.x) {
            uint32_t index = b * W + entry;
            bad |= ready[index] != (misses[index] ? 1 : 2);
            missing += misses[index];
        }
        for (uint32_t offset = lane; offset < uint32_t(end - begin) * K; offset += blockDim.x) {
            uint32_t position = begin * K + offset;
            int32_t entry = rowUnion[position];
            if (entry >= 0 && entry < count) occurrences += misses[b * W + entry];
            int32_t plan =
                membership[int64_t(position / K) * kMembershipInt16Stride + kControlInt16Offset - K + position % K];
            if (entry == -1)
                bad |= plan != 0 || safe[position] != -1;
            else if (entry < 0 || entry >= count)
                bad = 1;
            else {
                uint32_t index = b * W + entry;
                int32_t slot = slots[index];
                if (slot < 0 || slot >= C)
                    bad = 1;
                else
                    bad |= plan != (misses[index] ? -slot - 1 : slot + 1);
            }
        }
    }
    uint32_t expected = Sum(scratch, missing);
    uint32_t expectedOccurrences = Sum(scratch, occurrences);
    if (lane == 0)
        bad |= actualLoads != expected || actualWrites != expected ||
#if !defined(FSA_V4_PARALLEL_PRELOAD) || !FSA_V4_PARALLEL_PRELOAD
               counters[b * 8] != 0 || counters[b * 8 + 1] != 0 ||
#endif
               counters[b * 8 + 2] != 0 || counters[b * 8 + 3] != 0;
    invalid |= Sum(scratch, bad) != 0;
    if (!invalid) {
        for (uint32_t entry = lane; entry < count; entry += blockDim.x)
            if (misses[b * W + entry]) ready[b * W + entry] = 2;
        for (uint32_t offset = lane; offset < uint32_t(end - begin) * K; offset += blockDim.x) {
            uint32_t position = begin * K + offset;
            int64_t address = int64_t(position / K) * kMembershipInt16Stride + kControlInt16Offset - K + position % K;
            int32_t plan = membership[address];
            if (plan < 0) membership[address] = -plan;
        }
    } else if (begin >= 0 && end >= begin && end <= T) {
        SafeRows(safe, membership, begin, end, K, C, W);
    }
    asc_threadfence();
    asc_syncthreads();
    if (lane == 0) {
        counters[b * 8] = actualLoads;
        counters[b * 8 + 1] = actualWrites;
        counters[b * 8 + 4] = actualLoads;
        counters[b * 8 + 5] = actualLoads;
        counters[b * 8 + 6] = expectedOccurrences;
        counters[b * 8 + 7] = 0;
        if (invalid) {
            asc_atomic_max(status + b, 4);
            counters[b * 8 + 3] = 4;
            seq[B + b] = 0;
            seq[2 * B + b] = kPreparedMagic | kInvalid;
        }
    }
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(256) void Post(__gm__ const int32_t *ends, __gm__ const int32_t *counts,
                                             __gm__ const bool *misses, __gm__ int32_t *ready, __gm__ int32_t *status,
                                             __gm__ int64_t *counters, __gm__ const int16_t *membership,
                                             __ubuf__ uint32_t *scratch, uint32_t b, uint32_t B, uint32_t T, uint32_t W,
                                             uint32_t C)
{
    FsaSimtStageCache::Begin(status);
    uint32_t lane = threadIdx.x;
    auto seq = reinterpret_cast<__gm__ const int32_t *>(membership);
    int32_t flag = seq[2 * B + b];
    if (status[b] != 0) return;
    int32_t mode = flag & ~kPreparedMask;
    if ((flag & kPreparedMask) != kPreparedMagic ||
        (mode != kReadOnly && mode != kInlineUnique && mode != kPreloadShared)) {
        if (lane == 0) asc_atomic_max(status + b, 4);
        asc_threadfence();
        return;
    }
    if (mode == kReadOnly) return;
    int32_t begin = b == 0 ? 0 : ends[b - 1], end = ends[b], count = counts[b];
    uint32_t bad = begin < 0 || end <= begin || end > T || count < 0 || count > W || count > C;
    bool invalid = Sum(scratch, bad) != 0;
    if (invalid) {
        if (lane == 0) asc_atomic_max(status + b, 4);
        asc_threadfence();
        return;
    }
    uint32_t missing = 0;
    for (uint32_t entry = lane; entry < count; entry += blockDim.x) {
        uint32_t index = b * W + entry;
        bad |= ready[index] != (mode == kInlineUnique && misses[index] ? 1 : 2);
        missing += misses[index];
    }
    uint32_t expected = Sum(scratch, missing);
    if (mode == kPreloadShared) {
        if (lane == 0)
            bad |= counters[b * 8] != expected || counters[b * 8 + 1] != expected || counters[b * 8 + 2] != 0 ||
                   counters[b * 8 + 3] != 0;
        invalid = Sum(scratch, bad) != 0;
        if (invalid && lane == 0) asc_atomic_max(status + b, 4);
        asc_threadfence();
        return;
    }
    int64_t loads = 0, writes = 0;
    for (int64_t row = int64_t(begin) + lane; row < end; row += blockDim.x) {
        for (uint32_t subblock = 0; subblock < 2; ++subblock) {
            int64_t report = row * kMembershipInt32Stride + kReportInt32Offset + subblock * kReportSubblockStride;
            int32_t done = seq[report + kReportDone];
            int32_t loaded = seq[report + kReportLoads], written = seq[report + kReportWrites];
            bad |=
                done != 1 || loaded < 0 || written < 0 || loaded != written || loaded > expected || written > expected;
            if (loaded >= 0 && loaded <= expected) loads += loaded;
            if (written >= 0 && written <= expected) writes += written;
        }
    }
    bad |= loads > expected || writes > expected;
    uint32_t totalLoads = Sum(scratch, loads <= expected ? static_cast<uint32_t>(loads) : 0);
    uint32_t totalWrites = Sum(scratch, writes <= expected ? static_cast<uint32_t>(writes) : 0);
    if (lane == 0)
        bad |= totalLoads != expected || totalWrites != expected || counters[b * 8] != 0 || counters[b * 8 + 1] != 0 ||
               counters[b * 8 + 2] != 0 || counters[b * 8 + 3] != 0;
    invalid = Sum(scratch, bad) != 0;
    if (!invalid)
        for (uint32_t entry = lane; entry < count; entry += blockDim.x)
            if (misses[b * W + entry]) ready[b * W + entry] = 2;
    asc_threadfence();
    asc_syncthreads();
    if (lane == 0) {
        if (invalid)
            asc_atomic_max(status + b, 4);
        else {
            counters[b * 8] = totalLoads;
            counters[b * 8 + 1] = totalWrites;
        }
    }
    asc_threadfence();
}
}  // namespace FsaConsumer

namespace FsaConsumerDma {
template <typename Value>
__aicore__ inline GlobalTensor<Value> Global(GM_ADDR address)
{
    GlobalTensor<Value> tensor;
    tensor.SetGlobalBuffer((__gm__ Value *)address);
    return tensor;
}

struct CopyCounts {
    uint32_t loads = 0, writes = 0;
};

__aicore__ inline CopyCounts PreloadAlias(GM_ADDR hostKv, GM_ADDR selectionKv, GM_ADDR keys, GM_ADDR slots,
                                          GM_ADDR misses, LocalTensor<int64_t> keyTile, LocalTensor<int32_t> slotTile,
                                          LocalTensor<uint8_t> missTile, LocalTensor<uint16_t> transfer, uint32_t owner,
                                          uint32_t count, uint32_t batch, uint32_t width, uint32_t capacity)
{
    auto source = Global<uint16_t>(hostKv), destination = Global<uint16_t>(selectionKv);
    auto physical = Global<int64_t>(keys);
    auto residentSlots = Global<int32_t>(slots);
    auto unionMisses = Global<uint8_t>(misses);
    CopyCounts copied;
    DataCopyExtParams copy{1, 512 * sizeof(uint16_t), 0, 0, 0};
    DataCopyPadExtParams<uint16_t> padding{false, 0, 0, 0};
    for (uint32_t firstEntry = 0; firstEntry < count; firstEntry += 64) {
        const uint32_t entries = count - firstEntry < 64 ? count - firstEntry : 64;
        const int64_t index = int64_t(batch) * width + firstEntry;
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        DataCopyPad(keyTile, physical[index],
                    DataCopyExtParams{1, static_cast<uint32_t>(entries * sizeof(int64_t)), 0, 0, 0},
                    DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        DataCopyPad(slotTile, residentSlots[index],
                    DataCopyExtParams{1, static_cast<uint32_t>(entries * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(missTile, unionMisses[index],
                    DataCopyExtParams{1, static_cast<uint32_t>(entries * sizeof(uint8_t)), 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t group = 0; group < entries; group += 16) {
            const uint32_t end = group + 16 < entries ? group + 16 : entries;
            for (uint32_t entry = group; entry < end; ++entry) {
                if (!missTile.GetValue(entry)) continue;
                DataCopyPad(transfer[(entry - group) * 512], source[keyTile.GetValue(entry) * 512], copy, padding);
                ++copied.loads;
            }
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            for (uint32_t entry = group; entry < end; ++entry) {
                if (!missTile.GetValue(entry)) continue;
                const int64_t output = (int64_t(owner) * capacity + slotTile.GetValue(entry)) * 512;
                DataCopyPad(destination[output], transfer[(entry - group) * 512], copy);
                ++copied.writes;
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    return copied;
}
#if defined(FSA_V4_PARALLEL_PRELOAD) && FSA_V4_PARALLEL_PRELOAD
__aicore__ inline CopyCounts PreloadAliasSharded(GM_ADDR hostKv, GM_ADDR selectionKv, GM_ADDR keys, GM_ADDR slots,
                                                 GM_ADDR misses, LocalTensor<int64_t> keyTile,
                                                 LocalTensor<int32_t> slotTile, LocalTensor<uint8_t> missTile,
                                                 LocalTensor<uint16_t> transfer, uint32_t owner, uint32_t count,
                                                 uint32_t batch, uint32_t width, uint32_t capacity, uint32_t shard,
                                                 uint32_t shards)
{
    auto source = Global<uint16_t>(hostKv), destination = Global<uint16_t>(selectionKv);
    auto physical = Global<int64_t>(keys);
    auto residentSlots = Global<int32_t>(slots);
    auto unionMisses = Global<uint8_t>(misses);
    CopyCounts copied;
    DataCopyExtParams copy{1, 512 * sizeof(uint16_t), 0, 0, 0};
    DataCopyPadExtParams<uint16_t> padding{false, 0, 0, 0};
    for (uint32_t firstEntry = shard * 64; firstEntry < count; firstEntry += shards * 64) {
        const uint32_t entries = count - firstEntry < 64 ? count - firstEntry : 64;
        const int64_t index = int64_t(batch) * width + firstEntry;
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        DataCopyPad(keyTile, physical[index],
                    DataCopyExtParams{1, static_cast<uint32_t>(entries * sizeof(int64_t)), 0, 0, 0},
                    DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        DataCopyPad(slotTile, residentSlots[index],
                    DataCopyExtParams{1, static_cast<uint32_t>(entries * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(missTile, unionMisses[index],
                    DataCopyExtParams{1, static_cast<uint32_t>(entries * sizeof(uint8_t)), 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t group = 0; group < entries; group += 16) {
            const uint32_t end = group + 16 < entries ? group + 16 : entries;
            for (uint32_t entry = group; entry < end; ++entry) {
                if (!missTile.GetValue(entry)) continue;
                DataCopyPad(transfer[(entry - group) * 512], source[keyTile.GetValue(entry) * 512], copy, padding);
                ++copied.loads;
            }
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            for (uint32_t entry = group; entry < end; ++entry) {
                if (!missTile.GetValue(entry)) continue;
                const int64_t output = (int64_t(owner) * capacity + slotTile.GetValue(entry)) * 512;
                DataCopyPad(destination[output], transfer[(entry - group) * 512], copy);
                ++copied.writes;
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    return copied;
}
#endif
}  // namespace FsaConsumerDma
#endif
