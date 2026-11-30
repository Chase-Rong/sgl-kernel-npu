#include "control_runtime.h"
// Independent external_plan physical-key adapter. PrefixCounts, empty-first
// protected victim compaction, and hash scan seed are derived from the local
// SGLang LIM implementation (lim_postprocess.h / lim_schedule.h). No LIM state,
// includes, planner entry, or binary is shared. Physical alias lookup replaces
// LIM's logical-source map and float sort, which cannot represent int64 keys.
#include "kernel_operator.h"
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
#include "fsa_producer_prepare_kernel.h"
#include "fsa_producer_lease_kernel.h"
#include "resident_directory_kernel.h"
#include "fsa_builtin_metadata_kernel.h"
#include "fsa_consumer_prepare_device.h"
#include "plan_dma.h"
#include "lease_data.h"
using namespace AscendC;
namespace ExternalPlan {
__aicore__ inline uint32_t Flags(__ubuf__ uint32_t *scratch, uint32_t value) {
    if (0U == 0) scratch[0] = 0;
    FsaA3Control::Fence();
    if (value) FsaA3Control::ExclusiveOr(scratch, value);
    FsaA3Control::Fence();
    const uint32_t flags = scratch[0];
    FsaA3Control::Fence();
    return flags;
}
__aicore__ inline uint32_t Prefix(__ubuf__ uint32_t *scratch, uint32_t count) {
    scratch[255] = count;
    return 0;

}
__aicore__ inline uint32_t Hash(uint32_t key) {
    key ^= key >> 16U; key *= 0x7feb352dU;
    key ^= key >> 15U; key *= 0x846ca68bU;
    return key ^ (key >> 16U);
}
__aicore__ inline uint32_t KeyHash(int64_t key) {
    return Hash(static_cast<uint32_t>(key) ^ Hash(static_cast<uint64_t>(key) >> 32U));
}

}
#include "pooled_union.h"
namespace ExternalPlan {

struct ScalarTransfer {
    static constexpr bool kEnabled = false;
};

template <bool exportRows = true, class Transfer = ScalarTransfer>
__aicore__ inline void Prepare(
    __gm__ const int64_t *keys, __gm__ const int32_t *ends,
    __gm__ const int64_t *owners, __gm__ const bool *stable,
    __gm__ const int32_t *logical, __gm__ const int32_t *lengths,
    __gm__ const int64_t *identity, __gm__ const bool *allocated,
    __gm__ const bool *payload, __gm__ bool *reusable,
    __gm__ const int32_t *inflight, __gm__ const bool *blocked,
    __gm__ const int8_t *release, __gm__ int32_t *error,
    __gm__ int64_t *rowSlots, __gm__ bool *rowMiss, __gm__ bool *rowWriter,
    __gm__ bool *rowCache, __gm__ int64_t *rowOwners, __gm__ int32_t *rowRequests,
    __gm__ int32_t *rowUnion, __gm__ int64_t *unionKeys, __gm__ int32_t *unionSlots,
    __gm__ int32_t *unionOwners, __gm__ bool *unionMiss, __gm__ bool *unionCache,
    __gm__ int32_t *counts, __gm__ bool *overflow, __gm__ int64_t *victims,
    __gm__ int32_t *ready, __gm__ int32_t *status, __gm__ int64_t *completion,
    __gm__ int64_t *counters, __gm__ int32_t *safe, __gm__ int16_t *membership,
    __gm__ int32_t *selectionTable, __gm__ int32_t *selectionStatus,
    __ubuf__ int32_t *hash, __ubuf__ uint32_t *protect,
    __ubuf__ uint32_t *scratch,
    uint32_t b, uint32_t B, uint32_t T, uint32_t K, uint32_t W,
    uint32_t C, uint32_t Q, uint32_t R, uint32_t S, int64_t hostTokens,
    __gm__ const int64_t *generation, __gm__ const int64_t *mappingEpoch,
    __gm__ const int64_t *plannerVersion, __gm__ int64_t *physicalSnapshot,
    __gm__ int32_t *rowUnionCache, __gm__ int64_t *unionKeysCache,
    __gm__ int32_t *unionOwnersCache, __gm__ int32_t *unionCountCache,
    __gm__ int64_t *header, __gm__ int64_t *stats, int64_t namespaceTag,
    __gm__ const int32_t *executionTable = nullptr, uint32_t tableColumns = 0,
    __ubuf__ int32_t *columnMap = nullptr,
    __gm__ int32_t *directoryEntries = nullptr, __gm__ int64_t *directoryControl = nullptr,
    uint32_t directoryWidth = 0, __gm__ const int64_t *executionSerial = nullptr,
    bool builtinMetadata = false, bool pooledFour = false, Transfer *transfer = nullptr) {
    uint32_t lane = 0U, H = 2 * W;
    bool partition = true;
    int32_t previous = 0;
    for (uint32_t j = 0; j < B; ++j) {
        int32_t next = ends[j];
        if (next < previous || next < 0 || next > T) partition = false;
        previous = next;
    }
    // The Python validation permits only explicitly invalid orphan padding.
    uint32_t orphanBad = 0;
    if (partition && !builtinMetadata) for (uint32_t pos = previous * K + lane; pos < T * K; pos += 1U)
        orphanBad |= keys[pos] != -1;
    partition &= Flags(scratch, orphanBad) == 0;
    FsaA3Control::Fence();
    int32_t begin = partition ? (b ? ends[b - 1] : 0) : 0;
    int32_t end = partition ? ends[b] : 0;
    int64_t owner = owners[b];
    bool invalid = !partition || end - begin > R || owner < 0 || owner >= Q || lengths[b] < 0;
    if (executionTable != nullptr)
        invalid |= tableColumns == 0 || static_cast<int64_t>(lengths[b]) > static_cast<int64_t>(tableColumns) * 128;
    if (owner > 0 && end > begin) for (uint32_t j = 0; j < B; ++j) {
        int32_t otherStart = j ? ends[j - 1] : 0;
        if (j != b && owners[j] == owner && ends[j] > otherStart) invalid = true;
    }
    bool active = !invalid && owner > 0 && end > begin;
    bool busy = active && inflight[owner] > 0;
    active &= !busy && (!active || (!blocked[owner] && release[owner] == 0));
    uint32_t total = partition ? (end - begin) * K : 0;
    bool directoryPrepared = false;
    if (directoryEntries != nullptr && active && header == nullptr && columnMap != nullptr) {
        directoryPrepared = ResidentDirectory::Ensure(
            directoryEntries + static_cast<uint64_t>(owner) * directoryWidth,
            directoryControl + static_cast<uint64_t>(owner) * ResidentDirectory::kControlWidth,
            identity + owner * C, C, directoryWidth, generation[owner], mappingEpoch[owner],
            plannerVersion[owner], executionSerial[owner], scratch);
        for (uint32_t slot = lane; directoryPrepared && slot < C; slot += 1U)
            protect[slot] = INT32_MAX;
        FsaA3Control::Fence();
    }
    uint32_t badKey = 0, differentColumns = 0, paddedKeys = 0, unstableKeys = 0;
    uint32_t classification = 0;
    bool classified = false;
    if constexpr (Transfer::kEnabled) {
        if (transfer != nullptr && builtinMetadata && active) {
            classification = transfer->Classify(keys, stable, identity, allocated, payload,
                reusable, directoryEntries, membership, protect, begin, end, K, C,
                directoryWidth, owner, hostTokens, directoryPrepared);
            classified = true;
        }
    }
    for (uint32_t i = lane; !classified && i < total; i += 1U) {
        int64_t key = keys[begin * K + i];
        paddedKeys |= key == -1;
        unstableKeys |= key >= 0 && !stable[begin * K + i];
        if (i >= K) differentColumns |= key != keys[begin * K + i % K];
        if (directoryPrepared && i < K) {
            int32_t slot = key >= 0 && key < hostTokens ? ResidentDirectory::Lookup(
                directoryEntries + static_cast<uint64_t>(owner) * directoryWidth, directoryWidth,
                identity + owner * C, allocated + owner * C, payload + owner * C,
                reusable + owner * C, C, key, true) : static_cast<int32_t>(C);
            if (slot < 0) classification |= slot == -1 ? 64U : 128U;
            else if (slot == C) classification |= 16U;
            else classification |= FsaA3Control::ExclusiveCompareExchange(protect + slot, static_cast<uint32_t>(INT32_MAX), static_cast<uint32_t>(i)) !=
                INT32_MAX ? 32U : 0U;
            membership[static_cast<int64_t>(begin) * 16400 + 16384 - K + i] =
                slot >= 0 && slot < C ? slot + 1 : 0;
        }
        if (!builtinMetadata) {
        badKey |= key < -1 || key == INT64_MAX || key >= hostTokens;
        int32_t token = logical[begin * K + i];
        if (key >= 0) badKey |= token < 0 || token >= lengths[b] ||
            token > lengths[b] - (end - begin) + static_cast<int32_t>(i / K);
        if (executionTable != nullptr) {
            bool tokenValid = token >= 0 && token < lengths[b] &&
                static_cast<uint32_t>(token) / 128 < tableColumns;
            if (key >= 0 && tokenValid) {
                int32_t page = executionTable[static_cast<int64_t>(b) * tableColumns + token / 128];
                badKey |= page < 0 || static_cast<int64_t>(page) >= hostTokens / 128 ||
                    static_cast<int64_t>(page) * 128 + token % 128 != key;
            } else if (key >= 0 || token != -1) badKey = 1;
        }
        }
    }
    uint32_t inputFlags = Flags(scratch, badKey | (differentColumns << 1) | (paddedKeys << 2) |
        (unstableKeys << 3) | classification);
    if (directoryPrepared && (inputFlags & 192U) != 0) {
        directoryPrepared = false;
        if (lane == 0) {
            auto control = directoryControl + static_cast<uint64_t>(owner) * ResidentDirectory::kControlWidth;
            control[0] = ResidentDirectory::kBypass;
            control[7] = 128;
            if ((inputFlags & 128U) != 0) FsaA3Control::ExclusiveMax(error, int32_t{16});
        }
        if ((inputFlags & 128U) != 0) inputFlags |= 1U;
    }
    invalid |= (inputFlags & 1U) != 0;
    const bool sharedColumns = (inputFlags & 2U) == 0;
    const uint32_t topologyTotal = sharedColumns ? K : total;
    columnMap = sharedColumns ? columnMap : nullptr;
    active &= !invalid;
    if (executionTable != nullptr && active) {
        H = 2;
        while (H < 2 * topologyTotal) H <<= 1;
    }
    const bool fastPlan = active && directoryPrepared && inputFlags == 0;
    const uint32_t initializeUnion = executionTable != nullptr && active ? topologyTotal : W;
    if (lane == 0) {
        counts[b] = 0; overflow[b] = invalid;
        status[b] = invalid || busy ? 1 : 0;
        if (invalid || busy) FsaA3Control::ExclusiveMax(error, invalid ? 2 : 1);
    }
    for (uint32_t i = lane; i < 8; i += 1U) counters[b * 8 + i] = 0;
    for (uint32_t i = lane; i < 9; i += 1U) completion[b * 9 + i] = -1;
    uint32_t clearBegin = partition ? begin : (b == 0 ? 0 : T);
    uint32_t clearEnd = partition ? (b + 1 == B ? T : end) : T;
    bool cleared = false;
    if constexpr (Transfer::kEnabled) {
        if (transfer != nullptr) {
            transfer->Zeros(selectionTable + clearBegin * (C / 128), (clearEnd - clearBegin) * (C / 128), 2 * W * 4);
            transfer->Zeros(selectionStatus + clearBegin * S, (clearEnd - clearBegin) * S, 2 * W * 4);
            cleared = true;
        }
    }
    for (uint32_t i = lane; !fastPlan && i < H; i += 1U) hash[i] = INT32_MAX;
    for (uint32_t i = lane; !fastPlan && i < C; i += 1U) protect[i] = 1;
    for (uint32_t i = lane; !fastPlan && i < initializeUnion; i += 1U) {
        uint32_t u = b * W + i;
        unionKeys[u] = -1; unionSlots[u] = C; unionOwners[u] = -1;
        unionMiss[u] = false; unionCache[u] = false; ready[u] = 0;
    }
    uint32_t initializeBegin = active && (inputFlags & 4U) == 0 ? end : clearBegin;
    for (uint32_t p = lane; p < (clearEnd - initializeBegin) * K; p += 1U) {
        uint32_t pos = initializeBegin * K + p;
        rowSlots[pos] = -1;
        if constexpr (exportRows) {
            rowMiss[pos] = false; rowWriter[pos] = false; rowCache[pos] = false;
        }
        rowUnion[pos] = -1; safe[pos] = -1;
        if (!(active && directoryPrepared && pos / K == static_cast<uint32_t>(begin)))
        membership[(pos / K) * 16400 + 16384 - K + pos % K] = 0;
    }
    for (uint32_t p = lane; !cleared && p < (clearEnd - clearBegin) * (C / 128); p += 1U)
        selectionTable[clearBegin * (C / 128) + p] = 0;
    for (uint32_t p = lane; !cleared && p < (clearEnd - clearBegin) * S; p += 1U)
        selectionStatus[clearBegin * S + p] = 0;
    FsaA3Control::Fence(); FsaA3Control::Fence();
    bool topologyEnabled = header != nullptr;
    bool topologyHit = false;
    uint32_t count = 0, missCount = 0;
    bool groupedUnion = false;
    bool directPlan = active && directoryPrepared && (inputFlags & ~16U) == 0;
    const bool classifiedColumns = directoryPrepared && sharedColumns && (inputFlags & 12U) == 0;
    if (directPlan && !fastPlan) {
        uint32_t duplicate = 0;
        for (uint32_t column = lane; column < K; column += 1U) {
            if (membership[static_cast<int64_t>(begin) * 16400 + 16384 - K + column] != 0)
                continue;
            const int64_t key = keys[begin * K + column];
            uint32_t bucket = KeyHash(key) & (H - 1);
            bool inserted = false;
            for (uint32_t probe = 0; probe < H; ++probe) {
                const int32_t found = FsaA3Control::ExclusiveCompareExchange(hash + bucket, INT32_MAX,
                                                    static_cast<int32_t>(column));
                if (found == INT32_MAX) {
                    inserted = true;
                    break;
                }
                if (keys[begin * K + found] == key) {
                    duplicate = 1;
                    inserted = true;
                    break;
                }
                bucket = (bucket + 1) & (H - 1);
            }
            duplicate |= !inserted;
        }
        directPlan = Flags(scratch, duplicate) == 0;
        if (!directPlan)
            for (uint32_t bucket = lane; bucket < H; bucket += 1U)
                hash[bucket] = INT32_MAX;
        FsaA3Control::Fence();
    }
    if (directPlan) {
        count = K;
        bool transferred = false;
        if constexpr (Transfer::kEnabled && !exportRows) {
            if (transfer != nullptr && fastPlan) {
                transfer->Direct(keys, logical, unionKeys, unionSlots, unionOwners,
                    unionMiss, unionCache, ready, rowUnion, safe, membership, columnMap,
                    b, begin, end, K, W);
                transferred = true;
            }
        }
        for (uint32_t column = lane; !transferred && column < K; column += 1U) {
            uint32_t index = b * W + column;
            const int32_t planned = membership[static_cast<int64_t>(begin) * 16400 + 16384 - K + column];
            unionSlots[index] = planned > 0 ? planned - 1 : C;
            unionKeys[index] = keys[begin * K + column];
            unionOwners[index] = begin * K + column;
            unionMiss[index] = planned == 0;
            unionCache[index] = true;
            ready[index] = planned > 0 ? 2 : 1;
            columnMap[column] = column;
            if (fastPlan) for (uint32_t row = begin; row < end; ++row) {
                const uint32_t position = row * K + column;
                if constexpr (exportRows) {
                    rowSlots[position] = planned - 1;
                    rowMiss[position] = false;
                    rowWriter[position] = false;
                    rowCache[position] = true;
                }
                rowUnion[position] = column;
                safe[position] = logical[position];
                membership[static_cast<int64_t>(row) * 16400 + 16384 - K + column] = planned;
            }
        }
        for (uint32_t position = begin * K + lane;
             !fastPlan && !(Transfer::kEnabled && transfer != nullptr) && position < end * K; position += 1U)
            rowUnion[position] = position % K;
    } else {
    if (topologyEnabled && active) {
        uint32_t headerBase = b * 9;
        bool candidate = header[headerBase] == 1 && header[headerBase + 1] == namespaceTag &&
            header[headerBase + 2] == owner && header[headerBase + 3] == begin &&
            header[headerBase + 4] == end && header[headerBase + 5] == generation[owner] &&
            header[headerBase + 6] == mappingEpoch[owner] &&
            header[headerBase + 7] == plannerVersion[owner] &&
            header[headerBase + 8] == hostTokens;
        int32_t cachedCount = candidate ? unionCountCache[b] : -1;
        candidate &= cachedCount >= 0 && cachedCount <= topologyTotal && cachedCount <= W && cachedCount <= C;
        if (candidate) {
            uint32_t cacheBad = 0;
            for (uint32_t unionIndex = lane; unionIndex < cachedCount; unionIndex += 1U) {
                uint32_t cacheIndex = b * W + unionIndex;
                int64_t cachedKey = unionKeysCache[cacheIndex];
                int32_t cachedOwner = unionOwnersCache[cacheIndex];
                bool ownerValid = cachedOwner >= begin * K && cachedOwner < end * K;
                cacheBad |= cachedKey < 0 || cachedKey >= hostTokens || !ownerValid;
                if (ownerValid) cacheBad |= keys[cachedOwner] != cachedKey ||
                    rowUnionCache[cachedOwner] != unionIndex;
                if (unionIndex > 0) cacheBad |= unionOwnersCache[cacheIndex - 1] >= cachedOwner;
                uint32_t bucket = KeyHash(cachedKey) & (H - 1);
                for (uint32_t probe = 0; probe < H; ++probe) {
                    int32_t found = FsaA3Control::ExclusiveCompareExchange(hash + bucket, INT32_MAX,
                                                   static_cast<int32_t>(unionIndex));
                    if (found == INT32_MAX) break;
                    if (unionKeysCache[b * W + found] == cachedKey) {
                        cacheBad = 1;
                        break;
                    }
                    bucket = (bucket + 1) & (H - 1);
                }
            }
            for (uint32_t occurrence = lane; occurrence < total; occurrence += 1U) {
                uint32_t position = begin * K + occurrence;
                int64_t key = keys[position];
                int32_t unionIndex = rowUnionCache[position];
                cacheBad |= physicalSnapshot[position] != key;
                if (key < 0) cacheBad |= unionIndex != -1;
                else if (unionIndex < 0 || unionIndex >= cachedCount) cacheBad = 1;
                else cacheBad |= unionKeysCache[b * W + unionIndex] != key ||
                    unionOwnersCache[b * W + unionIndex] > position;
            }
            topologyHit = Flags(scratch, cacheBad) == 0;
            if (topologyHit) count = cachedCount;
        }
    }
    FsaA3Control::Fence();
    if (topologyEnabled && lane == 0) header[b * 9] = 0;
    if (topologyEnabled && !topologyHit) for (uint32_t bucket = lane; bucket < H; bucket += 1U)
        hash[bucket] = INT32_MAX;
    if (topologyHit) {
        for (uint32_t unionIndex = lane; unionIndex < count; unionIndex += 1U) {
            uint32_t cacheIndex = b * W + unionIndex;
            unionKeys[cacheIndex] = unionKeysCache[cacheIndex];
            unionOwners[cacheIndex] = unionOwnersCache[cacheIndex];
        }
        for (uint32_t occurrence = lane; occurrence < total; occurrence += 1U) {
            uint32_t position = begin * K + occurrence;
            rowUnion[position] = rowUnionCache[position];
        }
    }
    FsaA3Control::Fence(); FsaA3Control::Fence();
    if (pooledFour && active && !topologyEnabled) {
        const int32_t groupedCount = TryGroupedUnion(keys, stable, rowUnion, unionKeys + b * W,
            unionOwners + b * W, hash, scratch, columnMap, begin, end, K, W,
            hostTokens, sharedColumns, true);
        groupedUnion = groupedCount >= 0;
        if (groupedUnion) count = static_cast<uint32_t>(groupedCount);
        if (!groupedUnion)
            for (uint32_t bucket = lane; bucket < H; bucket += 1U) hash[bucket] = INT32_MAX;
        FsaA3Control::Fence();
    }
    if (!groupedUnion) {
    // CAS publishes an immutable occurrence index, whose key was present
    // before launch. A later atomicMin only changes it to the same key's first
    // occurrence, so comparison never waits for a separate key publication.
    for (uint32_t i = lane; active && !topologyHit && i < topologyTotal; i += 1U) {
        uint32_t pos = begin * K + i;
        int64_t key = keys[pos];
        if (columnMap != nullptr) columnMap[i] = -1;
        if (key < 0) continue;
        if (i >= K && keys[begin * K + i % K] == key) {
            rowUnion[pos] = -3;
            continue;
        }
        if (i >= K && keys[pos - K] == key) {
            rowUnion[pos] = -2;
            continue;
        }
        uint32_t bucket = KeyHash(key) & (H - 1);
        for (uint32_t probe = 0; probe < H; ++probe) {
            int32_t found = FsaA3Control::ExclusiveCompareExchange(hash + bucket, INT32_MAX, static_cast<int32_t>(i));
            if (found == INT32_MAX || keys[begin * K + found] == key) {
                FsaA3Control::ExclusiveMin(hash + bucket, static_cast<int32_t>(i));
                rowUnion[pos] = bucket;
                if (columnMap != nullptr) columnMap[i] = bucket;
                if (end - begin > 1 && i < K) rowSlots[pos] = bucket;
                break;
            }
            bucket = (bucket + 1) & (H - 1);
        }
    }
    FsaA3Control::Fence(); FsaA3Control::Fence();
    uint32_t span = topologyTotal, lo = lane * span;
    uint32_t hi = lo + span < topologyTotal ? lo + span : topologyTotal;
    uint32_t unique = 0;
    for (uint32_t i = lo; active && !topologyHit && i < hi; ++i) {
        int32_t bucket = columnMap != nullptr ? columnMap[i] : rowUnion[begin * K + i];
        unique += bucket >= 0 && hash[bucket] == i;
    }
    uint32_t prefix = Prefix(scratch, unique);
    if (!topologyHit) count = scratch[255];
    // Use unionOwners to retain first occurrence before hash entries change.
    for (uint32_t i = lo; active && !topologyHit && i < hi; ++i) {
        int32_t bucket = columnMap != nullptr ? columnMap[i] : rowUnion[begin * K + i];
        if (bucket >= 0 && hash[bucket] == i) {
            uint32_t u = b * W + prefix++;
            unionKeys[u] = keys[begin * K + i]; unionOwners[u] = begin * K + i;
        }
    }
    FsaA3Control::Fence(); FsaA3Control::Fence();
    if (!topologyHit) for (uint32_t u = lane; u < count; u += 1U) {
        uint32_t position = unionOwners[b * W + u];
        int32_t bucket = columnMap != nullptr ? columnMap[position - begin * K] : rowUnion[position];
        hash[bucket] = u;
    }
    FsaA3Control::Fence();
    if (columnMap != nullptr) {
        for (uint32_t column = lane; active && column < K; column += 1U) {
            if (topologyHit) columnMap[column] = rowUnion[begin * K + column];
            else {
                int32_t bucket = columnMap[column];
                columnMap[column] = bucket >= 0 ? hash[bucket] : -1;
            }
        }
        FsaA3Control::Fence();
    }
    for (uint32_t i = lane; active && i < total; i += 1U) {
        uint32_t pos = begin * K + i;
        if (columnMap != nullptr) {
            if constexpr (Transfer::kEnabled && !exportRows) {
                if (transfer != nullptr) continue;
            }
            rowUnion[pos] = columnMap[i % K];
            continue;
        }
        int32_t bucket = !topologyHit && sharedColumns && i >= K ?
            (keys[pos] >= 0 ? static_cast<int32_t>(rowSlots[begin * K + i % K]) : -1) : rowUnion[pos];
        if (!topologyHit && bucket == -3)
            bucket = static_cast<int32_t>(rowSlots[begin * K + i % K]);
        if (!topologyHit && bucket == -2) {
            uint32_t candidate = KeyHash(keys[pos]) & (H - 1);
            for (uint32_t probe = 0; probe < H; ++probe) {
                int32_t index = hash[candidate];
                if (index == INT32_MAX) break;
                if (unionKeys[b * W + index] == keys[pos]) {
                    bucket = candidate;
                    break;
                }
                candidate = (candidate + 1) & (H - 1);
            }
        }
        if (!topologyHit) rowUnion[pos] = bucket >= 0 ? hash[bucket] : -1;
    }
    FsaA3Control::Fence();
    }
    for (uint32_t i = lane; active && i < total; i += 1U) {
        uint32_t pos = begin * K + i;
        int32_t unionIndex = columnMap != nullptr ? columnMap[i % K] : rowUnion[pos];
        if (unionIndex >= 0 && !stable[pos]) FsaA3Control::ExclusiveMin(protect + unionIndex, 0U);
    }
    FsaA3Control::Fence();
    for (uint32_t unionIndex = lane; unionIndex < count; unionIndex += 1U)
        unionCache[b * W + unionIndex] = protect[unionIndex] != 0;
    FsaA3Control::Fence();
    for (uint32_t slot = lane; slot < C; slot += 1U) protect[slot] = 1;
    if (topologyEnabled && active) {
        if (!topologyHit) {
            for (uint32_t occurrence = lane; occurrence < total; occurrence += 1U) {
                uint32_t position = begin * K + occurrence;
                physicalSnapshot[position] = keys[position];
                rowUnionCache[position] = rowUnion[position];
            }
            for (uint32_t unionIndex = lane; unionIndex < count; unionIndex += 1U) {
                uint32_t cacheIndex = b * W + unionIndex;
                unionKeysCache[cacheIndex] = unionKeys[cacheIndex];
                unionOwnersCache[cacheIndex] = unionOwners[cacheIndex];
            }
            if (lane == 0) unionCountCache[b] = count;
        }
        FsaA3Control::Fence(); FsaA3Control::Fence();
        if (lane == 0) {
            uint32_t headerBase = b * 9;
            header[headerBase + 1] = namespaceTag;
            header[headerBase + 2] = owner;
            header[headerBase + 3] = begin;
            header[headerBase + 4] = end;
            header[headerBase + 5] = generation[owner];
            header[headerBase + 6] = mappingEpoch[owner];
            header[headerBase + 7] = plannerVersion[owner];
            header[headerBase + 8] = hostTokens;
            stats[b * 2 + (topologyHit ? 0 : 1)] += 1;
            FsaA3Control::Fence();
            header[headerBase] = 1;
        }
    }
    FsaA3Control::Fence(); FsaA3Control::Fence();
    }
    if (!fastPlan) {
    // Scan the resident once. All physical aliases of a mutable selected key
    // lose reusable eligibility before hit classification. Payload stays valid.
    bool indexed = directoryEntries != nullptr && active;
    if (indexed) {
        auto entries = directoryEntries + static_cast<uint64_t>(owner) * directoryWidth;
        auto control = directoryControl + static_cast<uint64_t>(owner) * ResidentDirectory::kControlWidth;
        indexed = directoryPrepared || ResidentDirectory::Ensure(entries, control, identity + owner * C,
            C, directoryWidth, generation[owner], mappingEpoch[owner], plannerVersion[owner],
            executionSerial[owner], scratch);
        if (indexed) {
            uint32_t failure = 0;
            for (uint32_t entry = lane; entry < count; entry += 1U) {
                uint32_t position = b * W + entry;
                const bool reuseFirstRow = directoryPrepared &&
                    unionCache[position] && unionOwners[position] >= begin * K &&
                    unionOwners[position] < (begin + 1) * K;
                const bool useClassified = classifiedColumns || reuseFirstRow;
                int32_t slot = useClassified ?
                    membership[static_cast<int64_t>(begin) * 16400 + 16384 - K +
                        (unionOwners[position] - begin * K)] - 1 :
                    ResidentDirectory::Lookup(entries, directoryWidth,
                    identity + owner * C, allocated + owner * C, payload + owner * C,
                    reusable + owner * C, C, unionKeys[position], unionCache[position]);
                if (useClassified && slot < 0) slot = C;
                if (slot >= 0) unionSlots[position] = slot;
                else failure |= slot == -1 ? 1U : 2U;
            }
            uint32_t flags = Flags(scratch, failure);
            if (flags != 0) {
                indexed = false;
                for (uint32_t entry = lane; entry < count; entry += 1U)
                    unionSlots[b * W + entry] = C;
                if (lane == 0) {
                    control[0] = ResidentDirectory::kBypass;
                    control[7] = 128;
                    if ((flags & 2U) != 0) FsaA3Control::ExclusiveMax(error, int32_t{16});
                }
                if ((flags & 2U) != 0 && directoryPrepared && (inputFlags & 4U) != 0)
                    for (uint32_t column = lane; column < K; column += 1U)
                        membership[static_cast<int64_t>(begin) * 16400 + 16384 - K + column] = 0;
                invalid |= (flags & 2U) != 0;
            }
        }
    }
    FsaA3Control::Fence(); FsaA3Control::Fence();
    if (groupedUnion && active && !indexed)
        GroupedRestoreHash(hash, H, unionKeys + b * W, count);
    for (uint32_t s = lane; active && !indexed && s < C; s += 1U) {
        uint32_t ix = owner * C + s;
        int64_t key = identity[ix];
        if (key < 0) continue;
        uint32_t bucket = KeyHash(key) & (H - 1);
        for (uint32_t probe = 0; probe < H && hash[bucket] != INT32_MAX; ++probe) {
            int32_t u = hash[bucket];
            if (u < count && unionKeys[b * W + u] == key) {
                if (!unionCache[b * W + u]) reusable[ix] = false;
                if (allocated[ix] && payload[ix] && reusable[ix] && unionCache[b * W + u])
                    FsaA3Control::ExclusiveMin(unionSlots + b * W + u, static_cast<int32_t>(s));
                break;
            }
            bucket = (bucket + 1) & (H - 1);
        }
    }
    FsaA3Control::Fence(); FsaA3Control::Fence();
    active &= !invalid;
    uint32_t unionSpan = count;
    uint32_t lo = lane * unionSpan, hi = lo + unionSpan < count ? lo + unionSpan : count;
    uint32_t missing = 0;
    for (uint32_t u = lo; u < hi; ++u) {
        uint32_t ix = b * W + u;
        bool miss = unionSlots[ix] == C;
        unionMiss[ix] = miss;
        missing += miss;
        if (!miss) FsaA3Control::ExclusiveMin(protect + unionSlots[ix], 0U);
    }
    uint32_t prefix = Prefix(scratch, missing);
    missCount = scratch[255];
    for (uint32_t u = lo; u < hi; ++u)
        if (unionMiss[b * W + u]) ready[b * W + u] = ++prefix;
    FsaA3Control::Fence(); FsaA3Control::Fence();
    // Derived from LIM SelectVictims: compact unallocated slots in ascending
    // order, then unprotected allocated slots from a hashed 2048-slot chunk.
    uint32_t slotSpan = C;
    lo = lane * slotSpan; hi = lo + slotSpan < C ? lo + slotSpan : C;
    if (missCount != 0) {
        uint32_t empty = 0;
        for (uint32_t s = lo; active && s < hi; ++s) empty += protect[s] && !allocated[owner * C + s];
        prefix = Prefix(scratch, empty);
        uint32_t totalEmpty = scratch[255];
        for (uint32_t s = lo; active && s < hi; ++s)
            if (protect[s] && !allocated[owner * C + s]) {
                if (prefix < missCount) victims[b * C + prefix] = s;
                ++prefix;
            }
        FsaA3Control::Fence();
        uint32_t first = Hash(static_cast<uint32_t>(lengths[b])) % ((C + 2047) / 2048) * 2048;
        uint32_t eligible = 0;
        if (totalEmpty < missCount) {
            for (uint32_t i = lo; active && i < hi; ++i) {
                uint32_t s = (first + i) % C;
                eligible += protect[s] && allocated[owner * C + s];
            }
            prefix = Prefix(scratch, eligible) + totalEmpty;
            for (uint32_t i = lo; active && i < hi; ++i) {
                uint32_t s = (first + i) % C;
                if (protect[s] && allocated[owner * C + s]) {
                    if (prefix < missCount) victims[b * C + prefix] = s;
                    ++prefix;
                }
            }
        }
    }
    FsaA3Control::Fence(); FsaA3Control::Fence();
    for (uint32_t u = lane; u < initializeUnion; u += 1U) {
        uint32_t ix = b * W + u;
        if (u < count) {
            if (unionMiss[ix]) unionSlots[ix] = victims[b * C + ready[ix] - 1];
            ready[ix] = unionMiss[ix] ? 1 : 2;
        } else unionSlots[ix] = -1;
    }
    FsaA3Control::Fence(); FsaA3Control::Fence();
    }
    uint32_t nonemptyRows = 0, occurrenceMisses = 0;
    if (!fastPlan) {
    if (columnMap != nullptr) {
        for (uint32_t entry = lane; active && entry < count; entry += 1U) {
            uint32_t index = b * W + entry;
            protect[entry] = static_cast<uint32_t>(unionSlots[index]) |
                (static_cast<uint32_t>(unionMiss[index]) << 14) |
                (static_cast<uint32_t>(unionCache[index]) << 15) |
                (static_cast<uint32_t>(unionOwners[index] - begin * K) << 16);
        }
    } else for (uint32_t row = lane; active && row < end - begin; row += 1U)
        protect[row] = 0;
    FsaA3Control::Fence();
    bool published = false;
    if constexpr (Transfer::kEnabled && !exportRows) {
        if (transfer != nullptr && columnMap != nullptr && active) {
            occurrenceMisses = transfer->PublishShared(logical, rowUnion, safe, membership,
                columnMap, protect, begin, end, K);
            published = true;
        }
    }
    for (uint32_t i = lane; active && !published && i < total; i += 1U) {
        uint32_t pos = begin * K + i;
        int32_t u = columnMap != nullptr ? columnMap[i % K] : rowUnion[pos];
        if (u < 0) continue;
        uint32_t ix = b * W + u;
        uint32_t packed = columnMap != nullptr ? protect[u] : 0;
        int32_t slot = columnMap != nullptr ? static_cast<int32_t>(packed & 16383U) : unionSlots[ix];
        bool missing = columnMap != nullptr ? (packed & (1U << 14)) != 0 : unionMiss[ix];
        if constexpr (exportRows) {
            rowSlots[pos] = slot; rowMiss[pos] = missing;
            rowCache[pos] = columnMap != nullptr ? (packed & (1U << 15)) != 0 : unionCache[ix];
            rowWriter[pos] = missing && (columnMap != nullptr ?
                pos == begin * K + (packed >> 16) : unionOwners[ix] == pos);
        }
        occurrenceMisses += missing;
        safe[pos] = logical[pos];
        nonemptyRows |= 1U << (pos / K - begin);
        membership[(pos / K) * 16400 + 16384 - K + pos % K] =
            missing ? -slot - 1 : slot + 1;
    }
    for (uint32_t row = 0; active && columnMap == nullptr && row < end - begin; ++row)
        if (nonemptyRows & (1U << row)) FsaA3Control::ExclusiveMax(protect + row, 1U);
    FsaA3Control::Fence();
    }
    for (uint32_t row = clearBegin + lane; row < clearEnd; row += 1U) {
        bool rowActive = active && row < end;
        if constexpr (exportRows)
            rowOwners[row] = rowActive && (columnMap != nullptr ? count != 0 : protect[row - clearBegin]) ? owner : 0;
        rowRequests[row] = rowActive ? b : -1;
        uint32_t h = row * 16400 + 16384;
        membership[h] = 0x5A4D; membership[h + 1] = 0x5A45;
        membership[h + 2] = K; membership[h + 3] = 16384 - K;
        membership[h + 4] = rowActive ? owner : 0; membership[h + 5] = 0x5A53;
        membership[h + 6] = C; membership[h + 7] = 3; membership[h + 8] = W;
        for (uint32_t j = 9; j < 16; ++j) membership[h + j] = 0;
    }
    FsaA3Control::Fence(); FsaA3Control::Fence();
    if (lane == 0) {
        auto seq = reinterpret_cast<__gm__ int32_t *>(membership);
        seq[b] = partition ? ends[b] : T;
        if (executionTable == nullptr) seq[B + b] = partition ? lengths[b] : 0;
    }
    if (executionTable != nullptr && lane == 0)
        reinterpret_cast<__gm__ int32_t *>(membership)[B + b] = active ? lengths[b] : 0;
    if (lane == 0) counts[b] = count;
    FsaA3Control::Fence();
    if (executionTable != nullptr) {
        FsaA3Control::Fence();
        FsaProducer::Build(safe, membership, status,
            scratch, b, B, T, K, W, C, clearBegin, partition ? end : clearEnd,
            missCount, occurrenceMisses, active, invalid || busy);
        FsaA3Control::Fence();
        if (lane == 0) scratch[252] = fastPlan ? 1U : 0U;
        FsaA3Control::Fence();
    }
}
}

#endif

struct ProducerLeaseArguments {
    GM_ADDR generation;
    GM_ADDR epoch;
    GM_ADDR version;
    GM_ADDR release;
    GM_ADDR blocked;
    GM_ADDR inflight;
    GM_ADDR serial;
    GM_ADDR aggregate;
    GM_ADDR active;
    GM_ADDR leaseGeneration;
    GM_ADDR leaseEpoch;
    GM_ADDR leaseVersion;
    GM_ADDR leaseSerial;
    GM_ADDR terminal;
    GM_ADDR owners;
    GM_ADDR keys;
    GM_ADDR slots;
    GM_ADDR cacheable;
    GM_ADDR counts;
    GM_ADDR expected;
    GM_ADDR nativeOwners;
    GM_ADDR nativeRows;
    GM_ADDR nativeLogical;
    GM_ADDR nativeUnion;
    int64_t layerId;
};

struct BuiltinMetadataArguments {
    GM_ADDR topk;
    GM_ADDR table;
    GM_ADDR positions;
    GM_ADDR generations;
    GM_ADDR epoch;
    GM_ADDR identity;
    GM_ADDR allocated;
    GM_ADDR payload;
    GM_ADDR reusable;
    uint32_t positionBytes;
    uint32_t mutableTail;
    uint32_t layers;
    int64_t tableStride;
    int64_t columnStride;
};

struct ConsumerPayloadArguments {
    GM_ADDR hostKv;
    GM_ADDR selectionKv;
    int64_t hostPages;
    uint32_t elementBytes;
    uint32_t headSize;
};

template <bool exportRows = true>
__aicore__ inline void LaunchPlannerPrepare(
    GM_ADDR keys, GM_ADDR ends, GM_ADDR owners, GM_ADDR stable, GM_ADDR logical, GM_ADDR lengths,
    GM_ADDR identity, GM_ADDR allocated, GM_ADDR payload, GM_ADDR reusable,
    GM_ADDR inflight, GM_ADDR blocked, GM_ADDR release, GM_ADDR error,
    GM_ADDR rowSlots, GM_ADDR rowMiss, GM_ADDR rowWriter, GM_ADDR rowCache,
    GM_ADDR rowOwners, GM_ADDR rowRequests, GM_ADDR rowUnion,
    GM_ADDR unionKeys, GM_ADDR unionSlots, GM_ADDR unionOwners, GM_ADDR unionMiss, GM_ADDR unionCache,
    GM_ADDR counts, GM_ADDR overflow, GM_ADDR victims, GM_ADDR ready, GM_ADDR status,
    GM_ADDR completion, GM_ADDR counters, GM_ADDR safe, GM_ADDR membership,
    GM_ADDR selectionTable, GM_ADDR selectionStatus,
    uint32_t B, uint32_t T, uint32_t K, uint32_t W, uint32_t C, uint32_t Q,
    uint32_t R, uint32_t S, int64_t hostTokens,
    GM_ADDR generation, GM_ADDR mappingEpoch, GM_ADDR plannerVersion,
    GM_ADDR physicalSnapshot, GM_ADDR rowUnionCache, GM_ADDR unionKeysCache,
    GM_ADDR unionOwnersCache, GM_ADDR unionCountCache, GM_ADDR header,
    GM_ADDR stats, int64_t namespaceTag, GM_ADDR executionTable = nullptr,
    uint32_t tableColumns = 0, const ProducerLeaseArguments *lease = nullptr,
    GM_ADDR directoryEntries = nullptr, GM_ADDR directoryControl = nullptr,
    uint32_t directoryWidth = 0, const BuiltinMetadataArguments *metadata = nullptr,
    const ConsumerPayloadArguments *consumer = nullptr,
    bool generatedMetadata = false, uint32_t executionPhase = 0, bool pooledFour = false,
    __gm__ const int32_t *prepared = nullptr) {
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
    if (FsaA3Control::IsExecutor()) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> hashBuffer, protectedBuffer, scratchBuffer;
    const uint32_t hashBytes = 2 * W * 4 < 77824 ? 77824 : 2 * W * 4;
    pipe.InitBuffer(hashBuffer, hashBytes);
    const uint32_t protectedWords = C + K <= 16384 ? C + K : C;
    pipe.InitBuffer(protectedBuffer, protectedWords * 4);
    pipe.InitBuffer(scratchBuffer, 256 * 4);
    auto hash = hashBuffer.Get<int32_t>();
    auto protect = protectedBuffer.Get<uint32_t>();
    auto scratch = scratchBuffer.Get<uint32_t>();
    FsaA3PlanDma::Transfer transfer{hashBuffer.Get<uint8_t>()};
    for (uint32_t b = 0; b < B; b += 1U) {
        if (executionPhase != 2) {
        if (prepared != nullptr && prepared[b] != 0) continue;
        if (metadata != nullptr) {
            FsaA3Control::Fence();
            FsaBuiltinMetadata::Generate(
                (__gm__ const int32_t *)metadata->topk, (__gm__ const int32_t *)metadata->table,
                metadata->tableStride, metadata->columnStride,
                (__gm__ const void *)metadata->positions, metadata->positionBytes,
                (__gm__ const int64_t *)metadata->generations, (__gm__ const int64_t *)metadata->epoch,
                (__gm__ const int32_t *)ends, (__gm__ const int64_t *)owners, (__gm__ const int32_t *)lengths,
                (__gm__ int32_t *)logical, (__gm__ int64_t *)keys, (__gm__ bool *)stable,
                (__gm__ int32_t *)executionTable, (__gm__ int64_t *)metadata->identity,
                (__gm__ bool *)metadata->allocated, (__gm__ bool *)metadata->payload,
                (__gm__ bool *)metadata->reusable, (__gm__ int64_t *)lease->generation,
                (__gm__ int64_t *)lease->epoch, (__gm__ int64_t *)lease->version,
                (__gm__ int8_t *)lease->release, (__gm__ bool *)lease->blocked,
                (__gm__ const int32_t *)lease->aggregate, (__gm__ int32_t *)error,
                reinterpret_cast<__ubuf__ int64_t *>(scratch.GetPhyAddr()),
                b, B, T, K, Q, C, metadata->layers, tableColumns, R, hostTokens, metadata->mutableTail,
                false, (__gm__ const int32_t *)nullptr, uint32_t{1}, uint32_t{1},
                uint32_t{0}, uint32_t{0}, int64_t{0}, int64_t{1}, int64_t{1},
                uint32_t{0}, (__gm__ int64_t *)nullptr, (__gm__ int32_t *)nullptr);
            FsaA3Control::Fence();
        }
        FsaA3Control::Fence();
        ExternalPlan::Prepare<exportRows>(
            (__gm__ const int64_t *)keys, (__gm__ const int32_t *)ends,
            (__gm__ const int64_t *)owners, (__gm__ const bool *)stable,
            (__gm__ const int32_t *)logical, (__gm__ const int32_t *)lengths,
            (__gm__ const int64_t *)identity, (__gm__ const bool *)allocated,
            (__gm__ const bool *)payload, (__gm__ bool *)reusable,
            (__gm__ const int32_t *)inflight, (__gm__ const bool *)blocked,
            (__gm__ const int8_t *)release, (__gm__ int32_t *)error,
            (__gm__ int64_t *)rowSlots, (__gm__ bool *)rowMiss, (__gm__ bool *)rowWriter,
            (__gm__ bool *)rowCache, (__gm__ int64_t *)rowOwners, (__gm__ int32_t *)rowRequests,
            (__gm__ int32_t *)rowUnion, (__gm__ int64_t *)unionKeys, (__gm__ int32_t *)unionSlots,
            (__gm__ int32_t *)unionOwners, (__gm__ bool *)unionMiss, (__gm__ bool *)unionCache,
            (__gm__ int32_t *)counts, (__gm__ bool *)overflow, (__gm__ int64_t *)victims,
            (__gm__ int32_t *)ready, (__gm__ int32_t *)status, (__gm__ int64_t *)completion,
            (__gm__ int64_t *)counters, (__gm__ int32_t *)safe, (__gm__ int16_t *)membership,
            (__gm__ int32_t *)selectionTable, (__gm__ int32_t *)selectionStatus,
            (__ubuf__ int32_t *)hash.GetPhyAddr(), (__ubuf__ uint32_t *)protect.GetPhyAddr(),
            (__ubuf__ uint32_t *)scratch.GetPhyAddr(), b, B, T, K, W, C, Q, R, S, hostTokens,
            (__gm__ const int64_t *)generation, (__gm__ const int64_t *)mappingEpoch,
            (__gm__ const int64_t *)plannerVersion, (__gm__ int64_t *)physicalSnapshot,
            (__gm__ int32_t *)rowUnionCache, (__gm__ int64_t *)unionKeysCache,
            (__gm__ int32_t *)unionOwnersCache, (__gm__ int32_t *)unionCountCache,
            (__gm__ int64_t *)header, (__gm__ int64_t *)stats, namespaceTag,
            (__gm__ const int32_t *)executionTable, tableColumns,
            protectedWords > C ? reinterpret_cast<__ubuf__ int32_t *>(protect.GetPhyAddr()) + C : nullptr,
            (__gm__ int32_t *)directoryEntries, (__gm__ int64_t *)directoryControl,
            directoryWidth, lease != nullptr ? (__gm__ const int64_t *)lease->serial : nullptr,
            metadata != nullptr || generatedMetadata, pooledFour, &transfer);
        FsaA3Control::Fence();
        }
        if (lease != nullptr && executionPhase != 1) {
            FsaA3Control::Fence();
            FsaProducerLease::Acquire(
                (__gm__ const int64_t *)owners, (__gm__ const int32_t *)ends,
                (__gm__ const int64_t *)unionKeys, (__gm__ const int32_t *)unionSlots,
                (__gm__ const bool *)unionCache, (__gm__ const int32_t *)counts,
                (__gm__ const int64_t *)identity, (__gm__ bool *)allocated,
                (__gm__ bool *)payload, (__gm__ bool *)reusable,
                (__gm__ const int64_t *)lease->generation, (__gm__ const int64_t *)lease->epoch,
                (__gm__ const int64_t *)lease->version, (__gm__ const int8_t *)lease->release,
                (__gm__ const bool *)lease->blocked, (__gm__ int32_t *)lease->inflight,
                (__gm__ int64_t *)lease->serial, (__gm__ int32_t *)lease->aggregate,
                (__gm__ int32_t *)error, (__gm__ bool *)lease->active,
                (__gm__ int64_t *)lease->leaseGeneration, (__gm__ int64_t *)lease->leaseEpoch,
                (__gm__ int64_t *)lease->leaseVersion, (__gm__ int64_t *)lease->leaseSerial,
                (__gm__ bool *)lease->terminal, (__gm__ int64_t *)lease->owners,
                (__gm__ int64_t *)lease->keys, (__gm__ int64_t *)lease->slots,
                (__gm__ bool *)lease->cacheable, (__gm__ int32_t *)lease->counts,
                (__gm__ int64_t *)lease->expected, (__gm__ int64_t *)lease->nativeOwners,
                (__gm__ int32_t *)lease->nativeRows,
                executionPhase == 0 ? (__gm__ int32_t *)nullptr : (__gm__ int32_t *)lease->nativeLogical,
                executionPhase == 0 ? (__gm__ int32_t *)nullptr : (__gm__ int32_t *)lease->nativeUnion, (__gm__ const int32_t *)rowRequests,
                (__gm__ const int32_t *)safe, (__gm__ const int32_t *)rowUnion,
                (__gm__ int16_t *)membership, (__gm__ int32_t *)status,
                (__ubuf__ uint32_t *)scratch.GetPhyAddr(),
                b, B, T, K, W, C, Q, namespaceTag, lease->layerId,
                (__gm__ const bool *)unionMiss, generatedMetadata ||
                    (executionPhase == 0 && scratch.GetValue(252) != 0),
                prepared != nullptr && prepared[b] == 2);
            FsaA3Control::Fence();
            if (consumer != nullptr) {
                FsaConsumerDma::PrepareBatch(consumer->hostKv, consumer->selectionKv,
                    executionTable, lengths, ends, logical, lease->nativeOwners,
                    lease->nativeRows, rowUnion, unionKeys, unionSlots, counts,
                    unionMiss, unionOwners, ready, status, completion, counters, safe,
                    membership, selectionTable, selectionStatus, B, T, K, W, C, Q,
                    tableColumns, S, consumer->hostPages, consumer->elementBytes,
                    consumer->headSize, 2, b, hash, scratch,
                    hash.template ReinterpretCast<uint16_t>()[512]);
            }
        }
    }
    if (B == 1 && lease != nullptr && executionPhase == 2 &&
        prepared != nullptr && prepared[0] == 2) {
        FsaA3Control::Fence();
        pipe.Reset();
        TBuf<TPosition::VECCALC> dataBuffer;
        pipe.InitBuffer(dataBuffer, 11 * C + 16 * FsaA3LeaseData::kTileEntries);
        FsaA3LeaseData::Apply((__gm__ const int64_t *)lease->nativeOwners,
            (__gm__ const int64_t *)lease->keys, (__gm__ const int64_t *)lease->slots,
            (__gm__ const int32_t *)lease->counts, (__gm__ const int64_t *)identity,
            (__gm__ bool *)allocated, (__gm__ bool *)payload, (__gm__ bool *)reusable,
            0, W, C, dataBuffer.Get<uint8_t>());
    }
    }
#endif
}

extern "C" __global__ __aicore__ void external_plan_prepare(
    GM_ADDR keys, GM_ADDR ends, GM_ADDR owners, GM_ADDR stable, GM_ADDR logical, GM_ADDR lengths,
    GM_ADDR identity, GM_ADDR allocated, GM_ADDR payload, GM_ADDR reusable,
    GM_ADDR inflight, GM_ADDR blocked, GM_ADDR release, GM_ADDR error,
    GM_ADDR rowSlots, GM_ADDR rowMiss, GM_ADDR rowWriter, GM_ADDR rowCache,
    GM_ADDR rowOwners, GM_ADDR rowRequests, GM_ADDR rowUnion,
    GM_ADDR unionKeys, GM_ADDR unionSlots, GM_ADDR unionOwners, GM_ADDR unionMiss, GM_ADDR unionCache,
    GM_ADDR counts, GM_ADDR overflow, GM_ADDR victims, GM_ADDR ready, GM_ADDR status,
    GM_ADDR completion, GM_ADDR counters, GM_ADDR safe, GM_ADDR membership,
    GM_ADDR selectionTable, GM_ADDR selectionStatus,
    uint32_t B, uint32_t T, uint32_t K, uint32_t W, uint32_t C, uint32_t Q,
    uint32_t R, uint32_t S, int64_t hostTokens) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FsaA3Control::Invocation a3Invocation(keys);
    LaunchPlannerPrepare(keys, ends, owners, stable, logical, lengths,
        identity, allocated, payload, reusable, inflight, blocked, release, error,
        rowSlots, rowMiss, rowWriter, rowCache, rowOwners, rowRequests, rowUnion,
        unionKeys, unionSlots, unionOwners, unionMiss, unionCache, counts, overflow,
        victims, ready, status, completion, counters, safe, membership, selectionTable,
        selectionStatus, B, T, K, W, C, Q, R, S, hostTokens,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, 0);
}

extern "C" __global__ __aicore__ void external_plan_prepare_cached(
    GM_ADDR keys, GM_ADDR ends, GM_ADDR owners, GM_ADDR stable, GM_ADDR logical, GM_ADDR lengths,
    GM_ADDR identity, GM_ADDR allocated, GM_ADDR payload, GM_ADDR reusable,
    GM_ADDR inflight, GM_ADDR blocked, GM_ADDR release, GM_ADDR error,
    GM_ADDR rowSlots, GM_ADDR rowMiss, GM_ADDR rowWriter, GM_ADDR rowCache,
    GM_ADDR rowOwners, GM_ADDR rowRequests, GM_ADDR rowUnion,
    GM_ADDR unionKeys, GM_ADDR unionSlots, GM_ADDR unionOwners, GM_ADDR unionMiss, GM_ADDR unionCache,
    GM_ADDR counts, GM_ADDR overflow, GM_ADDR victims, GM_ADDR ready, GM_ADDR status,
    GM_ADDR completion, GM_ADDR counters, GM_ADDR safe, GM_ADDR membership,
    GM_ADDR selectionTable, GM_ADDR selectionStatus,
    uint32_t B, uint32_t T, uint32_t K, uint32_t W, uint32_t C, uint32_t Q,
    uint32_t R, uint32_t S, int64_t hostTokens,
    GM_ADDR generation, GM_ADDR mappingEpoch, GM_ADDR plannerVersion,
    GM_ADDR physicalSnapshot, GM_ADDR rowUnionCache, GM_ADDR unionKeysCache,
    GM_ADDR unionOwnersCache, GM_ADDR unionCountCache, GM_ADDR header,
    GM_ADDR stats, int64_t namespaceTag) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FsaA3Control::Invocation a3Invocation(keys);
    LaunchPlannerPrepare(keys, ends, owners, stable, logical, lengths,
        identity, allocated, payload, reusable, inflight, blocked, release, error,
        rowSlots, rowMiss, rowWriter, rowCache, rowOwners, rowRequests, rowUnion,
        unionKeys, unionSlots, unionOwners, unionMiss, unionCache, counts, overflow,
        victims, ready, status, completion, counters, safe, membership, selectionTable,
        selectionStatus, B, T, K, W, C, Q, R, S, hostTokens,
        generation, mappingEpoch, plannerVersion, physicalSnapshot, rowUnionCache,
        unionKeysCache, unionOwnersCache, unionCountCache, header, stats, namespaceTag);
}
#include "planner_execution_entry.h"
#include "planner_fused_entry.h"
