#include "control_runtime.h"
#pragma once

#include "kernel_operator.h"
#include "../../fsa_attention/op_kernel/arch35/fsa_prepared_plan.h"

#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
#include "dma.h"
using namespace AscendC;

namespace FsaConsumer {
using namespace FsaPreparedPlan;

__aicore__ inline uint32_t Sum(__ubuf__ uint32_t *scratch, uint32_t value) {
    scratch[0] = value;
    return value;
}


__aicore__ inline bool Header(__gm__ const int16_t *membership, uint32_t row,
                                  uint32_t K, uint32_t C, uint32_t W, int64_t owner) {
    int64_t base = int64_t(row) * kMembershipInt16Stride + kControlInt16Offset;
    return membership[base] == 0x5A4D && membership[base + 1] == 0x5A45 &&
        membership[base + 2] == K && membership[base + 3] == kControlInt16Offset - K &&
        membership[base + 4] == owner && membership[base + 5] == 0x5A53 &&
        membership[base + 6] == C && membership[base + 7] == 3 && membership[base + 8] == W;
}

__aicore__ inline void SafeRows(__gm__ int32_t *safe, __gm__ int16_t *membership,
                                    uint32_t begin, uint32_t end, uint32_t K,
                                    uint32_t C, uint32_t W) {
    for (uint32_t offset = 0U; offset < (end - begin) * K; offset += 1U) {
        uint32_t position = begin * K + offset;
        safe[position] = -1;
        membership[int64_t(position / K) * kMembershipInt16Stride +
                   kControlInt16Offset - K + position % K] = 0;
    }
    for (uint32_t row = begin + 0U; row < end; row += 1U) {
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
        for (uint32_t field = 9; field < 16; ++field) membership[base + field] = 0;
    }
}

__aicore__ inline uint32_t HashWord(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

__aicore__ inline uint32_t KeyHash(int64_t key) {
    return HashWord(static_cast<uint32_t>(key) ^
        HashWord(static_cast<uint64_t>(key) >> 32));
}

__aicore__ inline uint32_t KeyHashSize(uint32_t capacity) {
    uint32_t size = 2;
    while (size < 2 * capacity && size < 32768) size <<= 1;
    return size;
}

__aicore__ inline void RejectPrepared(
    __gm__ const int32_t *ends, __gm__ int32_t *status,
    __gm__ int32_t *safe, __gm__ int16_t *membership,
    uint32_t batch, uint32_t batches, uint32_t rows,
    uint32_t topk, uint32_t capacity, uint32_t width) {
    const int32_t begin = batch == 0 ? 0 : ends[batch - 1];
    const int32_t end = ends[batch];
    if (begin >= 0 && end >= begin && end <= rows)
        SafeRows(safe, membership, begin, end, topk, capacity, width);
    auto sequence = reinterpret_cast<__gm__ int32_t *>(membership);
    FsaA3Control::ExclusiveMax(status + batch, int32_t{4});
    sequence[batches + batch] = 0;
    sequence[2 * batches + batch] = kPreparedMagic | kInvalid;
    FsaA3Control::Fence();
}

__aicore__ inline uint32_t InspectPrepared(
    __gm__ const int32_t *ends, __gm__ const int64_t *owners,
    __gm__ const int32_t *counts, __gm__ int32_t *status,
    __gm__ int32_t *safe, __gm__ int16_t *membership,
    uint32_t batch, uint32_t batches, uint32_t rows, uint32_t topk,
    uint32_t width, uint32_t capacity, uint32_t requests, bool payloadValid,
    bool reject = true) {
    const auto sequence = reinterpret_cast<__gm__ const int32_t *>(membership);
    const int32_t flag = sequence[2 * batches + batch];
    if (status[batch] == 0 && (flag == (kPreparedMagic | kReadOnly) ||
        flag == (kPreparedMagic | kInlineUnique))) return flag & ~kPreparedMask;
    const int32_t mode = flag & ~kPreparedMask;
    const int32_t begin = batch == 0 ? 0 : ends[batch - 1];
    const int32_t end = ends[batch];
    const int64_t owner = owners[batch];
    const int32_t count = counts[batch];
    bool invalid = status[batch] != 0 || (flag & kPreparedMask) != kPreparedMagic ||
        mode > kPreloadShared || begin < 0 || end < begin || end > rows ||
        owner < 0 || owner >= requests || count < 0 || count > width || count > capacity;
    invalid |= (owner == 0 || begin == end) && (count != 0 || mode != kReadOnly);
    if (mode == kPreloadShared)
        invalid |= !payloadValid || count <= 0 ||
            int64_t(count) > int64_t(end - begin) * topk;
    if (invalid) {
        if (reject)
            RejectPrepared(ends, status, safe, membership, batch, batches, rows, topk, capacity, width);
        return kInvalid;
    }
    return mode;
}

struct ScalarPostWriter {
    __aicore__ inline uint32_t InspectReady(__gm__ const int32_t *ready,
        __gm__ const bool *misses, uint32_t count, bool inlineUnique, uint32_t &bad) const {
        uint32_t missing = 0;
        for (uint32_t entry = 0; entry < count; ++entry) {
            const bool miss = misses[entry];
            bad |= ready[entry] != (inlineUnique && miss ? 1 : 2);
            missing += miss;
        }
        return missing;
    }

    __aicore__ inline void Fail(__gm__ int32_t *status) const {
        FsaA3Control::ExclusiveMax(status, int32_t{4});
    }

    __aicore__ inline void MarkReady(__gm__ int32_t *ready, __gm__ const bool *misses, uint32_t count) const {
        for (uint32_t entry = 0; entry < count; ++entry)
            if (misses[entry]) ready[entry] = 2;
    }

    __aicore__ inline void CopyCounts(__gm__ int64_t *counters, uint32_t loads, uint32_t writes) const {
        counters[0] = loads;
        counters[1] = writes;
    }
};

template<class Writer = ScalarPostWriter>
__aicore__ inline void PreparedSharedPost(
    __gm__ const int32_t *counts, __gm__ int32_t *status,
    __gm__ const int64_t *counters, uint32_t batch, uint32_t width, uint32_t capacity,
    Writer writer = {}) {
    if (status[batch] != 0) return;
    const int32_t count = counts[batch];
    const int64_t loads = counters[batch * 8], writes = counters[batch * 8 + 1];
    const bool invalid = count <= 0 || count > width || count > capacity ||
        loads < 0 || loads > count || loads != writes ||
        loads != counters[batch * 8 + 4] || writes != counters[batch * 8 + 5] ||
        counters[batch * 8 + 2] != 0 || counters[batch * 8 + 3] != 0;
    if (invalid) writer.Fail(status + batch);
}

__aicore__ inline void Prepare(
    __gm__ const int32_t *table, __gm__ const int32_t *lengths, __gm__ const int32_t *ends,
    __gm__ const int32_t *logical, __gm__ const int64_t *requests,
    __gm__ const int32_t *rows, __gm__ const int32_t *rowUnion,
    __gm__ const int64_t *keys, __gm__ const int32_t *slots, __gm__ const int32_t *counts,
    __gm__ const bool *misses, __gm__ const int32_t *first, __gm__ const int32_t *ready,
    __gm__ int32_t *status, __gm__ int64_t *completion, __gm__ const int64_t *counters,
    __gm__ int32_t *safe, __gm__ int16_t *membership,
    __gm__ int32_t *selectionTable, __gm__ int32_t *selectionStatus,
    __ubuf__ int32_t *hash, __ubuf__ uint32_t *scratch,
    uint32_t b, uint32_t B, uint32_t T, uint32_t K, uint32_t W,
    uint32_t C, uint32_t Q, int64_t N, int64_t S, int64_t hostPages,
    uint32_t payloadValid, uint32_t phase) {
    uint32_t lane = 0U;
    auto seq = reinterpret_cast<__gm__ int32_t *>(membership);
    if (phase == 0) {
        uint32_t bad = payloadValid == 0;
        for (uint32_t batch = lane; batch < B; batch += 1U) {
            int32_t begin = batch == 0 ? 0 : ends[batch - 1];
            int32_t end = ends[batch];
            const bool normalizedInactive = requests[batch] == 0 && seq[B + batch] == 0;
            bad |= begin < 0 || end < begin || end > T || seq[batch] != end ||
                (!normalizedInactive && (lengths[batch] < 0 ||
                 int64_t(lengths[batch]) > N * 128 || seq[B + batch] != lengths[batch]));
        }
        bool invalid = Sum(scratch, bad) != 0;
        if (!invalid) {
            uint32_t end = ends[B - 1];
            for (uint32_t row = end + lane; row < T; row += 1U)
                bad |= rows[row] != -1 || !Header(membership, row, K, C, W, 0);
            for (uint32_t pos = end * K + lane; pos < T * K; pos += 1U)
                bad |= safe[pos] != -1 || rowUnion[pos] != -1 ||
                    membership[int64_t(pos / K) * kMembershipInt16Stride +
                               kControlInt16Offset - K + pos % K] != 0;
            invalid = Sum(scratch, bad) != 0;
        }
        for (uint32_t row = lane; row < T; row += 1U) {
            for (uint32_t subblock = 0; subblock < 2; ++subblock)
                for (uint32_t field = 0; field < kReportFields; ++field)
                    seq[int64_t(row) * kMembershipInt32Stride + kReportInt32Offset +
                        subblock * kReportSubblockStride + field] = 0;
        }
        for (uint32_t batch = lane; batch < B; batch += 1U) {
            seq[2 * B + batch] = kPreparedMagic | (invalid ? kInvalid : kReadOnly);
            for (uint32_t field = 0; field < 9; ++field) completion[batch * 9 + field] = -1;
            if (invalid) {
                FsaA3Control::ExclusiveMax(status + batch, 4);
                seq[batch] = T;
                seq[B + batch] = 0;
            }
        }
        for (int64_t pos = lane; pos < int64_t(T) * (C / 128); pos += 1U)
            selectionTable[pos] = 0;
        for (int64_t pos = lane; pos < int64_t(T) * S; pos += 1U)
            selectionStatus[pos] = 0;
        if (invalid) SafeRows(safe, membership, 0, T, K, C, W);
        FsaA3Control::Fence();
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
        FsaA3Control::Fence();
        if (lane == 0) {
            scratch[253] = static_cast<uint32_t>(requests[b]);
            scratch[254] = counts[b] >= 0 ? static_cast<uint32_t>(counts[b]) : 0;
            scratch[255] = seq[2 * B + b] & ~kPreparedMask;
        }
        FsaA3Control::Fence();
        return;
    }
    if (seq[2 * B + b] == (kPreparedMagic | kInvalid)) return;
    uint32_t begin = b == 0 ? 0 : ends[b - 1], end = ends[b];
    uint32_t total = (end - begin) * K;
    int64_t owner = requests[b];
    int32_t count = counts[b];
    uint32_t bad = status[b] != 0 || owner < 0 || owner >= Q ||
        count < 0 || count > W || count > C || count > total ||
        ((owner == 0 || begin == end) && count != 0);
    for (uint32_t other = lane; other < B; other += 1U) {
        uint32_t otherBegin = other == 0 ? 0 : ends[other - 1];
        if (other != b && owner > 0 && begin < end && ends[other] > otherBegin &&
            requests[other] == owner) bad = 1;
    }
    for (uint32_t field = lane; field < 4; field += 1U)
        bad |= counters[b * 8 + field] != 0;
    for (uint32_t row = begin + lane; row < end; row += 1U) {
        bad |= rows[row] != (owner > 0 ? static_cast<int32_t>(b) : -1) ||
            (owner > 0 && !Header(membership, row, K, C, W, owner));
        if (rows[row] >= 0 && rows[row] < B && rows[row] != b)
            FsaA3Control::ExclusiveMax(status + rows[row], 4);
    }
    if (owner == 0)
        for (uint32_t offset = lane; offset < total; offset += 1U) {
            uint32_t position = begin * K + offset;
            bad |= logical[position] != -1 || rowUnion[position] != -1;
        }
    bool invalid = Sum(scratch, bad) != 0;
    uint32_t missOccurrences = 0, missing = 0;
    if (!invalid && owner > 0) {
        for (uint32_t slot = lane; slot < C; slot += 1U) hash[slot] = -1;
        FsaA3Control::Fence();
        for (uint32_t entry = lane; entry < count; entry += 1U) {
            uint32_t index = b * W + entry;
            int32_t slot = slots[index], position = first[index];
            int64_t key = keys[index];
            bool inRange = slot >= 0 && slot < C && position >= begin * K && position < end * K;
            bool keyValid = key >= 0 && key / 128 < hostPages;
            bad |= !inRange || !keyValid ||
                ready[index] != (misses[index] ? 1 : 2);
            if (entry > 0) bad |= first[index - 1] >= position;
            if (inRange) {
                bad |= rowUnion[position] != entry || safe[position] < 0;
                bad |= FsaA3Control::ExclusiveCompareExchange(hash + slot, -1, static_cast<int32_t>(entry)) != -1;
            }
            missing += misses[index];
        }
        for (uint32_t offset = lane; offset < total; offset += 1U) {
            uint32_t position = begin * K + offset;
            int32_t entry = rowUnion[position], token = safe[position];
            int32_t plan = membership[int64_t(position / K) * kMembershipInt16Stride +
                                      kControlInt16Offset - K + position % K];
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
            bad |= token != logical[position] || first[index] > position ||
                plan != (misses[index] ? -slot - 1 : slot + 1);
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
            for (uint32_t bucket = lane; bucket < hashSize; bucket += 1U) hash[bucket] = -1;
            FsaA3Control::Fence();
            for (uint32_t entry = lane; entry < count; entry += 1U) {
                int64_t key = keys[b * W + entry];
                uint32_t bucket = KeyHash(key) & (hashSize - 1);
                bool inserted = false;
                for (uint32_t probe = 0; probe < hashSize; ++probe) {
                    int32_t found = FsaA3Control::ExclusiveCompareExchange(hash + bucket, -1, static_cast<int32_t>(entry));
                    if (found == -1) { inserted = true; break; }
                    if (keys[b * W + found] == key) { bad = 1; break; }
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
    FsaA3Control::Fence();
    FsaA3Control::Fence();
    if (lane == 0) {
        int32_t mode = missCount == 0 ? kReadOnly :
            (occurrenceMissCount == missCount ? kInlineUnique : kPreloadShared);
        if (owner == 0) seq[B + b] = 0;
        if (invalid) {
            FsaA3Control::ExclusiveMax(status + b, 4);
            seq[B + b] = 0;
            mode = kInvalid;
        }
        seq[2 * B + b] = kPreparedMagic | mode;
        scratch[253] = static_cast<uint32_t>(owner);
        scratch[254] = count >= 0 ? static_cast<uint32_t>(count) : 0;
        scratch[255] = mode;
    }
    FsaA3Control::Fence();
}

__aicore__ inline void PublishAlias(
    __gm__ const int32_t *ends, __gm__ const int32_t *rowUnion,
    __gm__ const int32_t *slots, __gm__ const int32_t *counts, __gm__ const bool *misses,
    __gm__ int32_t *ready, __gm__ int32_t *status, __gm__ int64_t *counters,
    __gm__ int32_t *safe, __gm__ int16_t *membership, __ubuf__ uint32_t *scratch,
    uint32_t b, uint32_t B, uint32_t T, uint32_t K, uint32_t W, uint32_t C,
    uint32_t actualLoads, uint32_t actualWrites) {
    uint32_t lane = 0U;
    auto seq = reinterpret_cast<__gm__ int32_t *>(membership);
    if (seq[2 * B + b] != (kPreparedMagic | kPreloadShared)) return;
    int32_t begin = b == 0 ? 0 : ends[b - 1], end = ends[b], count = counts[b];
    uint32_t bad = status[b] != 0 || begin < 0 || end <= begin || end > T ||
        count < 0 || count > W || count > C;
    bool invalid = Sum(scratch, bad) != 0;
    uint32_t missing = 0, occurrences = 0;
    if (!invalid) {
        for (uint32_t entry = lane; entry < count; entry += 1U) {
            uint32_t index = b * W + entry;
            bad |= ready[index] != (misses[index] ? 1 : 2);
            missing += misses[index];
        }
        for (uint32_t offset = lane; offset < uint32_t(end - begin) * K; offset += 1U) {
            uint32_t position = begin * K + offset;
            int32_t entry = rowUnion[position];
            if (entry >= 0 && entry < count) occurrences += misses[b * W + entry];
            int32_t plan = membership[int64_t(position / K) * kMembershipInt16Stride +
                                      kControlInt16Offset - K + position % K];
            if (entry == -1) bad |= plan != 0 || safe[position] != -1;
            else if (entry < 0 || entry >= count) bad = 1;
            else {
                uint32_t index = b * W + entry;
                int32_t slot = slots[index];
                if (slot < 0 || slot >= C) bad = 1;
                else bad |= plan != (misses[index] ? -slot - 1 : slot + 1);
            }
        }
    }
    uint32_t expected = Sum(scratch, missing);
    uint32_t expectedOccurrences = Sum(scratch, occurrences);
    if (lane == 0)
        bad |= actualLoads != expected || actualWrites != expected ||
            counters[b * 8] != 0 || counters[b * 8 + 1] != 0 ||
            counters[b * 8 + 2] != 0 || counters[b * 8 + 3] != 0;
    invalid |= Sum(scratch, bad) != 0;
    if (!invalid) {
        for (uint32_t entry = lane; entry < count; entry += 1U)
            if (misses[b * W + entry]) ready[b * W + entry] = 2;
        for (uint32_t offset = lane; offset < uint32_t(end - begin) * K; offset += 1U) {
            uint32_t position = begin * K + offset;
            int64_t address = int64_t(position / K) * kMembershipInt16Stride +
                kControlInt16Offset - K + position % K;
            int32_t plan = membership[address];
            if (plan < 0) membership[address] = -plan;
        }
    } else if (begin >= 0 && end >= begin && end <= T) {
        SafeRows(safe, membership, begin, end, K, C, W);
    }
    FsaA3Control::Fence();
    FsaA3Control::Fence();
    if (lane == 0) {
        counters[b * 8] = actualLoads;
        counters[b * 8 + 1] = actualWrites;
        counters[b * 8 + 4] = actualLoads;
        counters[b * 8 + 5] = actualLoads;
        counters[b * 8 + 6] = expectedOccurrences;
        counters[b * 8 + 7] = 0;
        if (invalid) {
            FsaA3Control::ExclusiveMax(status + b, 4);
            counters[b * 8 + 3] = 4;
            seq[B + b] = 0;
            seq[2 * B + b] = kPreparedMagic | kInvalid;
        }
    }
    FsaA3Control::Fence();
}

template<class Writer = ScalarPostWriter>
__aicore__ inline bool Post(
    __gm__ const int32_t *ends, __gm__ const int32_t *counts, __gm__ const bool *misses,
    __gm__ int32_t *ready, __gm__ int32_t *status, __gm__ int64_t *counters,
    __gm__ const int16_t *membership, __ubuf__ uint32_t *scratch,
    uint32_t b, uint32_t B, uint32_t T, uint32_t W, uint32_t C,
    Writer writer = {}) {
    uint32_t lane = 0U;
    auto seq = reinterpret_cast<__gm__ const int32_t *>(membership);
    int32_t flag = seq[2 * B + b];
    if (status[b] != 0) return false;
    int32_t mode = flag & ~kPreparedMask;
    if ((flag & kPreparedMask) != kPreparedMagic ||
        (mode != kReadOnly && mode != kInlineUnique && mode != kPreloadShared)) {
        if (lane == 0) writer.Fail(status + b);
        FsaA3Control::Fence();
        return false;
    }
    if (mode == kReadOnly) return false;
    int32_t begin = b == 0 ? 0 : ends[b - 1], end = ends[b], count = counts[b];
    uint32_t bad = begin < 0 || end <= begin || end > T ||
        count < 0 || count > W || count > C;
    bool invalid = Sum(scratch, bad) != 0;
    if (invalid) {
        if (lane == 0) writer.Fail(status + b);
        FsaA3Control::Fence();
        return false;
    }
    const uint32_t missing = writer.InspectReady(ready + b * W, misses + b * W,
        count, mode == kInlineUnique, bad);
    uint32_t expected = Sum(scratch, missing);
    if (mode == kPreloadShared) {
        if (lane == 0)
            bad |= counters[b * 8] != expected || counters[b * 8 + 1] != expected ||
                counters[b * 8 + 2] != 0 || counters[b * 8 + 3] != 0;
        invalid = Sum(scratch, bad) != 0;
        if (invalid && lane == 0) writer.Fail(status + b);
        FsaA3Control::Fence();
        return false;
    }
    int64_t loads = 0, writes = 0;
    for (int64_t row = int64_t(begin) + lane; row < end; row += 1U) {
        for (uint32_t subblock = 0; subblock < 2; ++subblock) {
            int64_t report = row * kMembershipInt32Stride + kReportInt32Offset +
                subblock * kReportSubblockStride;
            int32_t done = seq[report + kReportDone];
            int32_t loaded = seq[report + kReportLoads], written = seq[report + kReportWrites];
            bad |= done != 1 || loaded < 0 || written < 0 || loaded != written ||
                loaded > expected || written > expected;
            if (loaded >= 0 && loaded <= expected) loads += loaded;
            if (written >= 0 && written <= expected) writes += written;
        }
    }
    bad |= loads > expected || writes > expected;
    uint32_t totalLoads = Sum(scratch, loads <= expected ? static_cast<uint32_t>(loads) : 0);
    uint32_t totalWrites = Sum(scratch, writes <= expected ? static_cast<uint32_t>(writes) : 0);
    if (lane == 0)
        bad |= totalLoads != expected || totalWrites != expected || counters[b * 8] != 0 ||
            counters[b * 8 + 1] != 0 || counters[b * 8 + 2] != 0 || counters[b * 8 + 3] != 0;
    invalid = Sum(scratch, bad) != 0;
    if (!invalid) writer.MarkReady(ready + b * W, misses + b * W, count);
    FsaA3Control::Fence();
    FsaA3Control::Fence();
    if (lane == 0) {
        if (invalid) writer.Fail(status + b);
        else writer.CopyCounts(counters + b * 8, totalLoads, totalWrites);
    }
    FsaA3Control::Fence();
    return !invalid;
}
}

namespace FsaConsumerDma {
template<typename Value>
__aicore__ inline GlobalTensor<Value> Global(GM_ADDR address) {
    GlobalTensor<Value> tensor;
    tensor.SetGlobalBuffer((__gm__ Value *)address);
    return tensor;
}

struct CopyCounts { uint32_t loads = 0, writes = 0; };

__aicore__ inline CopyCounts PreloadAlias(
    GM_ADDR hostKv, GM_ADDR selectionKv, GM_ADDR keys, GM_ADDR slots, GM_ADDR misses,
    LocalTensor<int64_t> keyTile, LocalTensor<int32_t> slotTile, LocalTensor<uint8_t> missTile,
    LocalTensor<uint16_t> transfer, uint32_t owner, uint32_t count,
    uint32_t batch, uint32_t width, uint32_t capacity) {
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
                DataCopyPad(transfer[(entry - group) * 512],
                    source[keyTile.GetValue(entry) * 512], copy, padding);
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
}
namespace FsaConsumerDma {
__aicore__ inline void PrepareBatch(

    GM_ADDR hostKv, GM_ADDR selectionKv,
    GM_ADDR table, GM_ADDR lengths, GM_ADDR ends, GM_ADDR logical, GM_ADDR requests,
    GM_ADDR rows, GM_ADDR rowUnion, GM_ADDR keys, GM_ADDR slots, GM_ADDR counts,
    GM_ADDR misses, GM_ADDR first, GM_ADDR ready, GM_ADDR status, GM_ADDR completion,
    GM_ADDR counters, GM_ADDR safe, GM_ADDR membership, GM_ADDR selectionTable, GM_ADDR selectionStatus,
    uint32_t B, uint32_t T, uint32_t K, uint32_t W, uint32_t C, uint32_t Q,
    int64_t N, int64_t S, int64_t hostPages, uint32_t elementBytes, uint32_t headSize,
    uint32_t phase,
    uint32_t b, LocalTensor<int32_t> hash, LocalTensor<uint32_t> scratch,
    LocalTensor<uint16_t> transfer) {
    uint32_t payloadValid = hostKv != nullptr && selectionKv != nullptr && elementBytes == 2 && headSize == 512;

            scratch.SetValue(255, FsaPreparedPlan::kInvalid);
            FsaA3Control::Fence();
            FsaConsumer::Prepare(
                (__gm__ const int32_t *)table, (__gm__ const int32_t *)lengths,
                (__gm__ const int32_t *)ends, (__gm__ const int32_t *)logical,
                (__gm__ const int64_t *)requests, (__gm__ const int32_t *)rows,
                (__gm__ const int32_t *)rowUnion, (__gm__ const int64_t *)keys,
                (__gm__ const int32_t *)slots, (__gm__ const int32_t *)counts,
                (__gm__ const bool *)misses, (__gm__ const int32_t *)first,
                (__gm__ const int32_t *)ready, (__gm__ int32_t *)status,
                (__gm__ int64_t *)completion, (__gm__ const int64_t *)counters,
                (__gm__ int32_t *)safe, (__gm__ int16_t *)membership,
                (__gm__ int32_t *)selectionTable, (__gm__ int32_t *)selectionStatus,
                (__ubuf__ int32_t *)hash.GetPhyAddr(), (__ubuf__ uint32_t *)scratch.GetPhyAddr(),
                b, B, T, K, W, C, Q, N, S, hostPages, payloadValid, phase);
            FsaA3Control::Fence();
            if ((phase == 1 || phase == 2) && payloadValid && scratch.GetValue(255) == FsaPreparedPlan::kPreloadShared) {
                SetFlag<HardEvent::S_MTE2>(EVENT_ID6);
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID6);
                FsaA3Control::Flush(keys);
                auto copied = FsaConsumerDma::PreloadAlias(hostKv, selectionKv, keys, slots, misses,
                    hash.template ReinterpretCast<int64_t>(), hash[128], hash.template ReinterpretCast<uint8_t>()[768],
                    transfer, scratch.GetValue(253), scratch.GetValue(254), b, W, C);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
                FsaA3Control::Fence();
                FsaA3Control::Flush(keys);
                FsaConsumer::PublishAlias(
                    (__gm__ const int32_t *)ends, (__gm__ const int32_t *)rowUnion,
                    (__gm__ const int32_t *)slots, (__gm__ const int32_t *)counts,
                    (__gm__ const bool *)misses, (__gm__ int32_t *)ready, (__gm__ int32_t *)status,
                    (__gm__ int64_t *)counters, (__gm__ int32_t *)safe, (__gm__ int16_t *)membership,
                    (__ubuf__ uint32_t *)scratch.GetPhyAddr(), b, B, T, K, W, C, copied.loads, copied.writes);
                FsaA3Control::Fence();
            }

}
}

namespace FsaConsumerDma {
inline constexpr uint32_t kShardReportByteOffset = 2048;
inline constexpr uint32_t kShardReportWords = 16;
inline constexpr uint32_t kShardReportMaxWorkers = 64;
inline constexpr uint32_t kLayoutByteOffset =
    kShardReportByteOffset + kShardReportMaxWorkers * kShardReportWords * sizeof(uint32_t);
inline constexpr uint32_t kStagedPlanByteOffset = 18432;
inline constexpr uint32_t kShardReportMagic = 0x50524c44;
static_assert(kLayoutByteOffset + sizeof(uint32_t) <= 8192);
static_assert(kStagedPlanByteOffset > (FsaPreparedPlan::kReportInt32Offset +
    FsaPreparedPlan::kReportSubblockStride + FsaPreparedPlan::kReportFields) * sizeof(int32_t));
static_assert(kStagedPlanByteOffset + 2051 * sizeof(int16_t) <=
    (FsaPreparedPlan::kControlInt16Offset - 2051) * sizeof(int16_t));

struct PreloadShardReport {
    uint32_t invalid = 0;
    uint32_t missing = 0;
    uint32_t loads = 0;
    uint32_t writes = 0;
    uint32_t occurrences = 0;
    uint32_t rows = 0;
    uint32_t entries = 0;
};

struct PostWriter {
    static constexpr uint32_t kTile = 1024;
    static constexpr uint32_t kScratchBytes = 19 * kTile + 64;
    LocalTensor<uint8_t> scratch;
    bool parallel;

    __aicore__ inline uint32_t InspectReady(__gm__ const int32_t *ready,
        __gm__ const bool *misses, uint32_t count, bool inlineUnique, uint32_t &bad) {
        if (!inlineUnique)
            return FsaConsumer::ScalarPostWriter{}.InspectReady(ready, misses, count, inlineUnique, bad);
        auto states = scratch.ReinterpretCast<int32_t>();
        auto flags = scratch[kTile * sizeof(int32_t)];
        const auto values = (__ubuf__ const int32_t *)states.GetPhyAddr();
        const auto missingFlags = (__ubuf__ const uint8_t *)flags.GetPhyAddr();
        uint32_t missing = 0;
        for (uint32_t offset = 0; offset < count; offset += kTile) {
            const uint32_t size = count - offset < kTile ? count - offset : kTile;
            FsaA3Dma::Load(states, ready + offset, size);
            FsaA3Dma::Load(flags, (__gm__ const uint8_t *)misses + offset, size);
#ifndef FSA_A3_CONTROL_CPU_TEST
            if (size >= 256) {
                auto halfFlags = scratch[5 * kTile].ReinterpretCast<half>();
                auto floatFlags = scratch[7 * kTile].ReinterpretCast<float>();
                auto floatStates = scratch[11 * kTile].ReinterpretCast<float>();
                auto work = scratch[15 * kTile].ReinterpretCast<float>();
                auto scalars = scratch[19 * kTile].ReinterpretCast<float>();
                SetFlag<HardEvent::S_V>(EVENT_ID7);
                WaitFlag<HardEvent::S_V>(EVENT_ID7);
                Cast(halfFlags, flags, RoundMode::CAST_NONE, size);
                Cast(floatStates, states, RoundMode::CAST_NONE, size);
                PipeBarrier<PIPE_V>();
                Mins(halfFlags, halfFlags, static_cast<half>(1), size);
                PipeBarrier<PIPE_V>();
                Cast(floatFlags, halfFlags, RoundMode::CAST_NONE, size);
                PipeBarrier<PIPE_V>();
                ReduceSum(scalars, floatFlags, work, static_cast<int32_t>(size));
                PipeBarrier<PIPE_V>();
                Add(floatStates, floatStates, floatFlags, size);
                PipeBarrier<PIPE_V>();
                Adds(floatStates, floatStates, -2.0f, size);
                PipeBarrier<PIPE_V>();
                Abs(floatStates, floatStates, size);
                PipeBarrier<PIPE_V>();
                ReduceMax(scalars[8], floatStates, work, static_cast<int32_t>(size), false);
                SetFlag<HardEvent::V_S>(EVENT_ID7);
                WaitFlag<HardEvent::V_S>(EVENT_ID7);
                missing += static_cast<uint32_t>(static_cast<int32_t>(scalars.GetValue(0)));
                bad |= scalars.GetValue(8) != 0.0f;
                continue;
            }
#endif
            for (uint32_t entry = 0; entry < size; ++entry) {
                const bool miss = missingFlags[entry] != 0;
                bad |= values[entry] != (miss ? 1 : 2);
                missing += miss;
            }
        }
        return missing;
    }

    __aicore__ inline void Fail(__gm__ int32_t *status) {
        if (!parallel) {
            FsaConsumer::ScalarPostWriter{}.Fail(status);
            return;
        }
        auto word = scratch.ReinterpretCast<int32_t>();
        word.SetValue(0, *status > 4 ? *status : 4);
        FsaA3Dma::Store(status, word, 1);
    }

    __aicore__ inline void MarkReady(__gm__ int32_t *ready, __gm__ const bool *misses, uint32_t count) {
        if (!parallel) {
            FsaConsumer::ScalarPostWriter{}.MarkReady(ready, misses, count);
            return;
        }
        auto values = scratch.ReinterpretCast<int32_t>();
        FsaA3Dma::Fill32(scratch.ReinterpretCast<uint32_t>(), count < kTile ? count : kTile, 2);
        for (uint32_t offset = 0; offset < count; offset += kTile)
            FsaA3Dma::Store(ready + offset, values, count - offset < kTile ? count - offset : kTile);
    }

    __aicore__ inline void CopyCounts(__gm__ int64_t *counters, uint32_t loads, uint32_t writes) {
        if (!parallel) {
            FsaConsumer::ScalarPostWriter{}.CopyCounts(counters, loads, writes);
            return;
        }
        auto values = scratch.ReinterpretCast<int64_t>();
        values.SetValue(0, loads);
        values.SetValue(1, writes);
        FsaA3Dma::Store(counters, values, 2);
    }
};

__aicore__ inline bool ShardedLayout(uint32_t batches, uint32_t rows,
    uint32_t topk, uint32_t workers) {
    return batches > 0 && batches <= rows && 3 * uint64_t(batches) * sizeof(int32_t) <= kShardReportByteOffset &&
        workers > 0 && workers <= kShardReportMaxWorkers &&
        topk > 0 && uint64_t(kStagedPlanByteOffset) + topk * sizeof(int16_t) <=
            (FsaPreparedPlan::kControlInt16Offset - int64_t(topk)) * sizeof(int16_t);
}

__aicore__ inline __gm__ uint32_t *ParallelLayout(GM_ADDR membership) {
    return reinterpret_cast<__gm__ uint32_t *>(membership + kLayoutByteOffset);
}

__aicore__ inline void StoreParallelLayout(GM_ADDR membership, GM_ADDR ends,
    LocalTensor<uint32_t> word, uint32_t batches, uint32_t rows) {
    const auto boundaries = reinterpret_cast<__gm__ const int32_t *>(ends);
    int32_t previous = 0;
    bool disjoint = true;
    for (uint32_t batch = 0; batch < batches; ++batch) {
        const int32_t end = boundaries[batch];
        disjoint &= end >= previous && end >= 0 && end <= rows;
        previous = end;
    }
    word.SetValue(0, disjoint);
    FsaA3Dma::Store(ParallelLayout(membership), word, 1);
}

__aicore__ inline void RejectPrepared(GM_ADDR ends, GM_ADDR status, GM_ADDR safe, GM_ADDR membership,
    LocalTensor<uint16_t> scratch, uint32_t batch, uint32_t batches, uint32_t rows,
    uint32_t topk, uint32_t capacity, uint32_t width, bool parallel) {
    const auto boundaries = reinterpret_cast<__gm__ const int32_t *>(ends);
    auto statuses = reinterpret_cast<__gm__ int32_t *>(status);
    auto tokens = reinterpret_cast<__gm__ int32_t *>(safe);
    auto plans = reinterpret_cast<__gm__ int16_t *>(membership);
    if (!parallel) {
        FsaConsumer::RejectPrepared(boundaries, statuses, tokens, plans,
            batch, batches, rows, topk, capacity, width);
        return;
    }
    const uint32_t begin = batch == 0 ? 0 : boundaries[batch - 1], end = boundaries[batch];
    auto words = scratch.ReinterpretCast<int32_t>();
    if (begin != end) {
        auto bits = scratch.ReinterpretCast<uint32_t>();
        FsaA3Dma::Fill32(bits, topk, UINT32_MAX);
        for (uint32_t row = begin; row < end; ++row)
            FsaA3Dma::Store(tokens + uint64_t(row) * topk, words, topk);
        FsaA3Dma::Fill32(bits, (topk + 17) / 2, 0);
        auto plan = scratch.ReinterpretCast<int16_t>();
        plan.SetValue(topk, 0x5A4D);
        plan.SetValue(topk + 1, 0x5A45);
        plan.SetValue(topk + 2, topk);
        plan.SetValue(topk + 3, FsaPreparedPlan::kControlInt16Offset - topk);
        plan.SetValue(topk + 5, 0x5A53);
        plan.SetValue(topk + 6, capacity);
        plan.SetValue(topk + 7, 3);
        plan.SetValue(topk + 8, width);
        for (uint32_t row = begin; row < end; ++row)
            FsaA3Dma::Store(plans + uint64_t(row) * FsaPreparedPlan::kMembershipInt16Stride +
                FsaPreparedPlan::kControlInt16Offset - topk, plan, topk + 16);
    }
    auto sequence = reinterpret_cast<__gm__ int32_t *>(membership);
    words.SetValue(0, statuses[batch] > 4 ? statuses[batch] : 4);
    FsaA3Dma::Store(statuses + batch, words, 1);
    words.SetValue(0, 0);
    FsaA3Dma::Store(sequence + batches + batch, words, 1);
    words.SetValue(0, FsaPreparedPlan::kPreparedMagic | FsaPreparedPlan::kInvalid);
    FsaA3Dma::Store(sequence + 2 * batches + batch, words, 1);
}

__aicore__ inline uint32_t ShardsFor(uint32_t batch, uint32_t batches, uint32_t workers) {
    return batches > workers ? 1 : (workers - batch % workers + batches - 1) / batches;
}

__aicore__ inline __gm__ uint32_t *ShardReports(GM_ADDR membership, uint32_t batch) {
    return reinterpret_cast<__gm__ uint32_t *>(membership +
        int64_t(batch) * FsaPreparedPlan::kMembershipInt16Stride * sizeof(int16_t) + kShardReportByteOffset);
}

template<typename Value>
__aicore__ inline void EnqueuePreparedTile(
    LocalTensor<Value> tile, GlobalTensor<Value> source, uint32_t count) {
    DataCopyPad(tile, source,
        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(Value)), 0, 0, 0},
        DataCopyPadExtParams<Value>{false, 0, 0, 0});
}

__aicore__ inline PreloadShardReport PrepareAliasShard(
    GM_ADDR hostKv, GM_ADDR selectionKv, GM_ADDR ends, GM_ADDR owners,
    GM_ADDR keys, GM_ADDR slots, GM_ADDR misses, GM_ADDR ready, GM_ADDR counters,
    GM_ADDR membership, LocalTensor<uint8_t> metadata, LocalTensor<uint16_t> transfer,
    uint32_t batch, uint32_t batches, uint32_t rows, uint32_t topk, uint32_t width,
    uint32_t capacity, uint32_t requests, uint32_t count, int64_t hostPages,
    uint32_t shard, uint32_t shards, bool payloadValid) {
    PreloadShardReport report;
    const auto boundaries = reinterpret_cast<__gm__ const int32_t *>(ends);
    int32_t previous = 0;
    for (uint32_t index = 0; index < batches; ++index) {
        const int32_t end = boundaries[index];
        report.invalid |= end < previous || end < 0 || end > rows;
        previous = end;
    }
    const int64_t owner = reinterpret_cast<__gm__ const int64_t *>(owners)[batch];
    const int32_t begin = batch == 0 ? 0 : boundaries[batch - 1], end = boundaries[batch];
    report.invalid |= !payloadValid || owner <= 0 || owner >= requests || count == 0 ||
        count > width || count > capacity || int64_t(count) > int64_t(end - begin) * topk;
    const auto statistics = reinterpret_cast<__gm__ const int64_t *>(counters);
    for (uint32_t field = 0; field < 4; ++field) report.invalid |= statistics[batch * 8 + field] != 0;
    for (uint32_t other = 0; other < batches; ++other)
        report.invalid |= other != batch && owner > 0 &&
            reinterpret_cast<__gm__ const int64_t *>(owners)[other] == owner;
    if (report.invalid) return report;
    auto keyTile = metadata.template ReinterpretCast<int64_t>();
    auto slotTile = metadata.template ReinterpretCast<int32_t>()[128];
    auto missTile = metadata[768];
    auto readyTile = transfer.template ReinterpretCast<int32_t>();
    auto source = Global<uint16_t>(hostKv), destination = Global<uint16_t>(selectionKv);
    const DataCopyExtParams payloadCopy{1, 512 * sizeof(uint16_t), 0, 0, 0};
    const DataCopyPadExtParams<uint16_t> padding{false, 0, 0, 0};
    for (uint32_t start = shard * 64; start < count; start += shards * 64) {
        const uint32_t size = count - start < 64 ? count - start : 64;
        const int64_t index = int64_t(batch) * width + start;
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        EnqueuePreparedTile(keyTile, Global<int64_t>(keys)[index], size);
        EnqueuePreparedTile(slotTile, Global<int32_t>(slots)[index], size);
        EnqueuePreparedTile(missTile, Global<uint8_t>(misses)[index], size);
        EnqueuePreparedTile(readyTile, Global<int32_t>(ready)[index], size);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t entry = 0; entry < size; ++entry) {
            const int64_t key = keyTile.GetValue(entry);
            const int32_t slot = slotTile.GetValue(entry);
            const uint8_t miss = missTile.GetValue(entry);
            report.invalid |= key < 0 || key / 128 >= hostPages || slot < 0 || slot >= capacity ||
                miss > 1 || readyTile.GetValue(entry) != (miss ? 1 : 2);
            report.missing += miss;
        }
        if (report.invalid) return report;
        report.entries += size;
        for (uint32_t group = 0; group < size; group += 16) {
            const uint32_t groupEnd = group + 16 < size ? group + 16 : size;
            bool copying = false;
            for (uint32_t entry = group; entry < groupEnd; ++entry) {
                if (missTile.GetValue(entry) == 0) continue;
                DataCopyPad(transfer[(entry - group) * 512], source[keyTile.GetValue(entry) * 512],
                    payloadCopy, padding);
                ++report.loads;
                copying = true;
            }
            if (!copying) continue;
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            for (uint32_t entry = group; entry < groupEnd; ++entry) {
                if (missTile.GetValue(entry) == 0) continue;
                const int64_t output = (owner * capacity + slotTile.GetValue(entry)) * 512;
                DataCopyPad(destination[output], transfer[(entry - group) * 512], payloadCopy);
                ++report.writes;
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    auto planTile = transfer.template ReinterpretCast<int16_t>();
    auto plans = reinterpret_cast<__gm__ int16_t *>(membership);
    for (uint32_t row = uint32_t(begin) + shard; row < uint32_t(end); row += shards) {
        if (!FsaConsumer::Header(plans, row, topk, capacity, width, owner)) {
            report.invalid = 1;
            return report;
        }
        const int64_t base = int64_t(row) * FsaPreparedPlan::kMembershipInt16Stride;
        FsaA3Dma::Load(planTile, plans + base + FsaPreparedPlan::kControlInt16Offset - topk, topk);
        for (uint32_t entry = 0; entry < topk; ++entry) {
            const int32_t plan = planTile.GetValue(entry);
            report.invalid |= plan < -int32_t(capacity) || plan > int32_t(capacity);
            if (plan < 0) {
                ++report.occurrences;
                planTile.SetValue(entry, static_cast<int16_t>(-plan));
            }
        }
        if (report.invalid) return report;
        FsaA3Dma::Store(plans + base + kStagedPlanByteOffset / sizeof(int16_t), planTile, topk);
        ++report.rows;
    }
    return report;
}

__aicore__ inline void StoreShardReport(GM_ADDR membership, LocalTensor<uint8_t> metadata,
    uint32_t batch, uint32_t shard, const PreloadShardReport &report) {
    auto words = metadata.template ReinterpretCast<uint32_t>();
    words.SetValue(0, kShardReportMagic);
    words.SetValue(1, report.invalid);
    words.SetValue(2, report.missing);
    words.SetValue(3, report.loads);
    words.SetValue(4, report.writes);
    words.SetValue(5, report.occurrences);
    words.SetValue(6, report.rows);
    words.SetValue(7, report.entries);
    for (uint32_t field = 8; field < kShardReportWords; ++field) words.SetValue(field, 0);
    FsaA3Dma::Store(ShardReports(membership, batch) + shard * kShardReportWords, words, kShardReportWords);
}

__aicore__ inline bool GatherShardReports(GM_ADDR membership, LocalTensor<uint8_t> metadata,
    uint32_t batch, uint32_t shards, uint32_t count, uint32_t rows,
    uint32_t topk, PreloadShardReport &total) {
    auto words = metadata.template ReinterpretCast<uint32_t>();
    FsaA3Dma::Load(words, ShardReports(membership, batch), shards * kShardReportWords);
    for (uint32_t shard = 0; shard < shards; ++shard) {
        const uint32_t base = shard * kShardReportWords;
        if (words.GetValue(base) != kShardReportMagic || words.GetValue(base + 1) != 0) return false;
        const uint32_t missing = words.GetValue(base + 2), loads = words.GetValue(base + 3);
        const uint32_t writes = words.GetValue(base + 4);
        const uint32_t copiedRows = words.GetValue(base + 6), entries = words.GetValue(base + 7);
        const uint32_t occurrences = words.GetValue(base + 5);
        if (missing > entries || entries > count || loads != missing || writes != missing || copiedRows > rows ||
            uint64_t(occurrences) > uint64_t(copiedRows) * topk ||
            uint64_t(total.rows) + copiedRows > rows || uint64_t(total.entries) + entries > count)
            return false;
        total.missing += missing;
        total.loads += loads;
        total.writes += writes;
        total.occurrences += occurrences;
        total.rows += copiedRows;
        total.entries += entries;
    }
    return total.entries == count && total.rows == rows && total.missing > 0 &&
        total.occurrences > total.missing;
}

__aicore__ inline void PublishShardedAlias(GM_ADDR ends, GM_ADDR ready, GM_ADDR counters,
    GM_ADDR membership, LocalTensor<uint16_t> transfer, LocalTensor<int32_t> readyTile, uint32_t batch,
    uint32_t topk, uint32_t width, uint32_t count, const PreloadShardReport &report) {
    const auto boundaries = reinterpret_cast<__gm__ const int32_t *>(ends);
    const uint32_t begin = batch == 0 ? 0 : boundaries[batch - 1], end = boundaries[batch];
    auto planTile = transfer.template ReinterpretCast<int16_t>();
    auto plans = reinterpret_cast<__gm__ int16_t *>(membership);
    for (uint32_t row = begin; row < end; ++row) {
        const int64_t base = int64_t(row) * FsaPreparedPlan::kMembershipInt16Stride;
        FsaA3Dma::Load(planTile, plans + base + kStagedPlanByteOffset / sizeof(int16_t), topk);
        FsaA3Dma::Store(plans + base + FsaPreparedPlan::kControlInt16Offset - topk, planTile, topk);
    }
    for (uint32_t start = 0; start < count; start += 1024)
        FsaA3Dma::Store(reinterpret_cast<__gm__ int32_t *>(ready) + int64_t(batch) * width + start,
            readyTile, count - start < 1024 ? count - start : 1024);
    auto statistics = reinterpret_cast<__gm__ int64_t *>(counters) + uint64_t(batch) * 8;
    auto values = transfer.ReinterpretCast<int64_t>();
    values.SetValue(0, report.loads);
    values.SetValue(1, report.writes);
    values.SetValue(2, statistics[2]);
    values.SetValue(3, statistics[3]);
    values.SetValue(4, report.loads);
    values.SetValue(5, report.writes);
    values.SetValue(6, report.occurrences);
    values.SetValue(7, 0);
    FsaA3Dma::Store(statistics, values, 8);
}

__aicore__ inline bool InspectPreparedAlias(
    GM_ADDR keys, GM_ADDR slots, GM_ADDR misses, GM_ADDR ready, GM_ADDR counters,
    LocalTensor<uint8_t> metadata, LocalTensor<uint16_t> transfer,
    uint32_t batch, uint32_t width, uint32_t capacity, uint32_t count,
    int64_t hostPages, uint32_t &missing) {
    const auto statistics = reinterpret_cast<__gm__ const int64_t *>(counters);
    for (uint32_t field = 0; field < 4; ++field)
        if (statistics[batch * 8 + field] != 0) return false;
    auto keyTile = metadata.template ReinterpretCast<int64_t>();
    auto slotTile = metadata.template ReinterpretCast<int32_t>()[128];
    auto missTile = metadata[768];
    auto readyTile = transfer.template ReinterpretCast<int32_t>();
    missing = 0;
    for (uint32_t start = 0; start < count; start += 64) {
        const uint32_t size = count - start < 64 ? count - start : 64;
        const int64_t index = int64_t(batch) * width + start;
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        EnqueuePreparedTile(keyTile, Global<int64_t>(keys)[index], size);
        EnqueuePreparedTile(slotTile, Global<int32_t>(slots)[index], size);
        EnqueuePreparedTile(missTile, Global<uint8_t>(misses)[index], size);
        EnqueuePreparedTile(readyTile, Global<int32_t>(ready)[index], size);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t entry = 0; entry < size; ++entry) {
            const int64_t key = keyTile.GetValue(entry);
            const int32_t slot = slotTile.GetValue(entry);
            const uint8_t miss = missTile.GetValue(entry);
            if (key < 0 || key / 128 >= hostPages || slot < 0 || slot >= capacity ||
                miss > 1 || readyTile.GetValue(entry) != (miss ? 1 : 2)) return false;
            missing += miss;
        }
    }
    return missing != 0;
}

__aicore__ inline bool PublishPreparedAlias(
    GM_ADDR ends, GM_ADDR ready, GM_ADDR counters, GM_ADDR membership,
    LocalTensor<uint16_t> transfer, uint32_t batch, uint32_t topk,
    uint32_t width, uint32_t capacity, uint32_t count, CopyCounts copied) {
    const auto boundaries = reinterpret_cast<__gm__ const int32_t *>(ends);
    const uint32_t begin = batch == 0 ? 0 : boundaries[batch - 1];
    const uint32_t end = boundaries[batch];
    auto planTile = transfer.template ReinterpretCast<int16_t>();
    auto plans = reinterpret_cast<__gm__ int16_t *>(membership);
    uint32_t occurrences = 0;
    for (uint32_t row = begin; row < end; ++row) {
        for (uint32_t start = 0; start < topk; start += 512) {
            const uint32_t size = topk - start < 512 ? topk - start : 512;
            const int64_t index = int64_t(row) * FsaPreparedPlan::kMembershipInt16Stride +
                FsaPreparedPlan::kControlInt16Offset - topk + start;
            FsaA3Dma::Load(planTile, plans + index, size);
            bool changed = false;
            for (uint32_t entry = 0; entry < size; ++entry) {
                const int32_t plan = planTile.GetValue(entry);
                if (plan < -int32_t(capacity) || plan > int32_t(capacity)) return false;
                if (plan < 0) {
                    ++occurrences;
                    changed = true;
                    planTile.SetValue(entry, static_cast<int16_t>(-plan));
                }
            }
            if (changed) FsaA3Dma::Store(plans + index, planTile, size);
        }
    }
    if (occurrences <= copied.loads) return false;
    auto readyTile = transfer.template ReinterpretCast<int32_t>();
    for (uint32_t entry = 0; entry < 64; ++entry) readyTile.SetValue(entry, 2);
    for (uint32_t start = 0; start < count; start += 64) {
        const uint32_t size = count - start < 64 ? count - start : 64;
        FsaA3Dma::Store(reinterpret_cast<__gm__ int32_t *>(ready) + int64_t(batch) * width + start,
            readyTile, size);
    }
    auto statistics = reinterpret_cast<__gm__ int64_t *>(counters);
    statistics[batch * 8] = copied.loads;
    statistics[batch * 8 + 1] = copied.writes;
    statistics[batch * 8 + 4] = copied.loads;
    statistics[batch * 8 + 5] = copied.writes;
    statistics[batch * 8 + 6] = occurrences;
    statistics[batch * 8 + 7] = 0;
    return true;
}
}
#endif
