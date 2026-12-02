#include "control_runtime.h"
#pragma once
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
#include "kernel_operator.h"
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
#endif
#endif

#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
#ifndef RESIDENT_LIFECYCLE_INLINE
#define RESIDENT_LIFECYCLE_INLINE __aicore__ inline
#endif
#include "stage_cache.h"
#include "../resident_lifecycle_contract.h"
#include "resident_directory_kernel.h"
#include "local_directory.h"
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
#include "dma.h"
#endif

namespace ResidentLifecycle {

template <typename IdentityBank, typename FlagBank>
__aicore__ inline void InvalidatePreparedOwner(
    IdentityBank bank_identity, FlagBank bank_allocated, FlagBank bank_payload,
    FlagBank bank_reusable, uint32_t flags, uint32_t lane, uint32_t threads,
    uint32_t request, uint32_t requests, uint32_t capacity, uint32_t layers) {
    if (flags == 0) return;
    for (uint64_t position = lane; position < static_cast<uint64_t>(layers) * capacity;
         position += threads) {
        const uint64_t bank_position = BankOffset(position / capacity, request,
            position % capacity, requests, capacity);
        if ((flags & 1U) != 0) {
            bank_identity[bank_position] = -1;
            bank_allocated[bank_position] = false;
            bank_payload[bank_position] = false;
        }
        bank_reusable[bank_position] = false;
    }
}

__aicore__ inline void Prepare(
    __gm__ const int64_t *slots, __gm__ const int64_t *generations,
    __gm__ const int64_t *current_epoch, __gm__ int64_t *bank_identity,
    __gm__ bool *bank_allocated, __gm__ bool *bank_payload, __gm__ bool *bank_reusable,
    __gm__ int64_t *generation, __gm__ int64_t *epoch, __gm__ int64_t *planner_version,
    __gm__ int8_t *release, __gm__ bool *blocked, __gm__ const int32_t *aggregate_inflight,
    __gm__ int32_t *lifecycle_error, __ubuf__ int64_t *scratch,
    uint32_t request, uint32_t rows, uint32_t requests, uint32_t capacity, uint32_t layers) {
    const uint32_t lane = 0U;
    if (lane == 0) {
        uint32_t occurrences = 0;
        int64_t incoming_generation = -1;
        bool invalid = false;
        for (uint32_t row = 0; row < rows; ++row) {
            const int64_t owner = slots[row];
            if (request == 0) invalid |= owner < 0 || owner >= requests;
            else if (owner == request) {
                ++occurrences;
                incoming_generation = generations[row];
            }
        }
        invalid |= request != 0 &&
            (occurrences > 1 || (occurrences == 1 && incoming_generation < 0));
        if (invalid) FsaA3Control::ExclusiveMax(lifecycle_error, int32_t{2});
        uint32_t flags = 0;
        if (request != 0 && occurrences == 1 && !invalid) {
            const bool changed_generation = generation[request] != incoming_generation;
            const int64_t incoming_epoch = current_epoch[0];
            const bool changed_epoch = epoch[request] != incoming_epoch;
            const bool busy = changed_generation && aggregate_inflight[request] > 0;
            blocked[request] = busy;
            if (busy) FsaA3Control::ExclusiveMax(lifecycle_error, int32_t{1});
            else {
                flags = static_cast<uint32_t>(changed_generation) |
                    (static_cast<uint32_t>(changed_epoch) << 1);
                scratch[1] = incoming_generation;
                scratch[2] = incoming_epoch;
            }
        }
        scratch[0] = flags;
    }
    FsaA3Control::Fence();
    const uint32_t flags = static_cast<uint32_t>(scratch[0]);
    InvalidatePreparedOwner(bank_identity, bank_allocated, bank_payload, bank_reusable,
        flags, lane, 1U, request, requests, capacity, layers);
    FsaA3Control::Fence();
    FsaA3Control::Fence();
    if (lane == 0 && flags != 0) {
        generation[request] = scratch[1];
        epoch[request] = scratch[2];
        planner_version[request] = static_cast<int64_t>(
            static_cast<uint64_t>(planner_version[request]) +
            static_cast<uint64_t>((flags & 1U) != 0) +
            static_cast<uint64_t>((flags & 2U) != 0));
        if ((flags & 1U) != 0) release[request] = kActive;
    }
    FsaA3Control::Fence();
}

__aicore__ inline void PrepareGather(
    __gm__ const int64_t *slots, __gm__ const int64_t *planner_version,
    __gm__ int64_t *output, uint32_t rows, uint32_t requests,
    uint32_t first_row, uint32_t stride) {
    for (uint32_t row = first_row + 0U; row < rows; row += stride) {
        const int64_t owner = slots[row];
        const uint32_t safe = owner < 0 ? 0 :
            (owner >= requests ? requests - 1 : static_cast<uint32_t>(owner));
        output[row] = planner_version[safe];
    }
}

__aicore__ inline void Snapshot(
    __gm__ const int64_t *row_owners, __gm__ const int64_t *keys,
    __gm__ const int64_t *slots, __gm__ const bool *cacheable,
    __gm__ const bool *blocked, __gm__ int64_t *lease_owners,
    __gm__ int64_t *lease_keys, __gm__ int64_t *lease_slots,
    __gm__ bool *lease_cacheable, __ubuf__ uint32_t *scratch,
    uint32_t row, uint32_t topk, uint32_t requests, uint32_t capacity) {
    const uint32_t lane = 0U;
    const int64_t owner = row_owners[row];
    const bool owner_blocked = owner > 0 && owner < requests ? blocked[owner] : true;
    uint32_t any_valid = 0;
    for (uint32_t column = lane; column < topk; column += 1U) {
        const uint32_t position = row * topk + column;
        const int64_t key = keys[position];
        const int64_t slot = slots[position];
        lease_keys[position] = key;
        lease_slots[position] = slot;
        lease_cacheable[position] = cacheable[position];
        any_valid |= ValidDestination(owner, key, slot, requests, capacity, owner_blocked);
    }
    scratch[lane] = any_valid;
    FsaA3Control::Fence();
    if (lane == 0) {
        uint32_t row_valid = 0;
        for (uint32_t thread = 0; thread < 1U; ++thread) row_valid |= scratch[thread];
        lease_owners[row] = row_valid ? owner : 0;
    }
    FsaA3Control::Fence();
}

__aicore__ inline void Acquire(
    __gm__ const int64_t *row_owners, __gm__ const int64_t *bank_identity,
    __gm__ bool *bank_allocated, __gm__ bool *bank_payload, __gm__ bool *bank_reusable,
    __gm__ const int64_t *generation, __gm__ const int64_t *epoch,
    __gm__ const int64_t *planner_version, __gm__ const int8_t *release,
    __gm__ const bool *blocked, __gm__ int32_t *layer_inflight,
    __gm__ int64_t *layer_serial, __gm__ int32_t *aggregate_inflight,
    __gm__ int32_t *lifecycle_error, __gm__ bool *lease_active,
    __gm__ int64_t *lease_generation, __gm__ int64_t *lease_epoch,
    __gm__ int64_t *lease_version, __gm__ int64_t *lease_serial,
    __gm__ bool *terminal, __gm__ const int64_t *lease_owners,
    __gm__ const int64_t *lease_keys, __gm__ const int64_t *lease_slots,
    __ubuf__ uint32_t *scratch, uint32_t request, uint32_t rows,
    uint32_t topk, uint32_t requests, uint32_t capacity, uint32_t layer,
    __gm__ const int32_t *counts = nullptr) {
    const uint32_t lane = 0U;
    if (lane == 0) {
        bool requested = false;
        bool nonempty = false;
        bool invalid_count = false;
        if (request != 0) {
            for (uint32_t row = 0; row < rows; ++row) {
                requested |= row_owners[row] == request;
                nonempty |= lease_owners[row] == request;
                if (counts != nullptr && lease_owners[row] == request)
                    invalid_count |= counts[row] < 0 || counts[row] > static_cast<int32_t>(topk) ||
                        counts[row] > static_cast<int32_t>(capacity);
            }
        }
        if (invalid_count) FsaA3Control::ExclusiveMax(lifecycle_error, int32_t{2});
        const bool busy = requested && layer_inflight[request] > 0;
        if (busy) FsaA3Control::ExclusiveMax(lifecycle_error, int32_t{1});
        const bool record = requested && !invalid_count && layer_inflight[request] == 0 &&
                            release[request] == kActive && !blocked[request];
        const bool active = nonempty && !invalid_count && !blocked[request] && !busy &&
                            release[request] == kActive;
        scratch[0] = static_cast<uint32_t>(record) | (static_cast<uint32_t>(active) << 1);
    }
    FsaA3Control::Fence();
    const bool record = (scratch[0] & 1U) != 0;
    const bool active = (scratch[0] & 2U) != 0;
    FsaA3Control::Fence();
    for (uint32_t slot = lane; record && slot < capacity; slot += 1U) scratch[slot] = 0;
    FsaA3Control::Fence();
    for (uint32_t row = 0; record && row < rows; ++row) {
        if (lease_owners[row] != request) continue;
        const uint32_t selected = counts != nullptr ? static_cast<uint32_t>(counts[row]) : topk;
        for (uint32_t column = lane; column < selected; column += 1U) {
            const uint32_t position = row * topk + column;
            const int64_t key = lease_keys[position];
            const int64_t slot = lease_slots[position];
            if (!ValidDestination(request, key, slot, requests, capacity, blocked[request])) continue;
            const uint64_t bank_position = BankOffset(layer, request, slot, requests, capacity);
            const bool hit = RecordHit(bank_identity[bank_position], key,
                                       bank_payload[bank_position], bank_reusable[bank_position]);
            FsaA3Control::ExclusiveOr(scratch + slot, hit ? 1U : 3U);
        }
    }
    FsaA3Control::Fence();
    for (uint32_t slot = lane; record && slot < capacity; slot += 1U) {
        const uint32_t state = scratch[slot];
        if (state == 0) continue;
        const uint64_t bank_position = BankOffset(layer, request, slot, requests, capacity);
        bank_allocated[bank_position] = true;
        bank_payload[bank_position] = (state & 2U) == 0;
        bank_reusable[bank_position] = (state & 2U) == 0;
    }
    FsaA3Control::Fence();
    FsaA3Control::Fence();
    if (lane == 0) {
        const int64_t serial = NextSerial(layer_serial[request], active);
        lease_active[request] = active;
        lease_generation[request] = generation[request];
        lease_epoch[request] = epoch[request];
        lease_version[request] = planner_version[request];
        lease_serial[request] = serial;
        terminal[request] = false;
        if (active) {
            layer_serial[request] = serial;
            layer_inflight[request] += 1;
            FsaA3Control::ExclusiveAdd(aggregate_inflight + request, int32_t{1});
        }
    }
    FsaA3Control::Fence();
}

constexpr uint32_t kPublicationTileEntries = 1024;
constexpr uint32_t kIdentityBatchEntries = 64;
constexpr uint32_t kIdentityBatchBytes = kIdentityBatchEntries * 48;
constexpr uint32_t kPublicationTileBytes = kPublicationTileEntries * 17 + 2 * kIdentityBatchBytes;

struct PublicationTile {
#ifdef RESIDENT_LIFECYCLE_CPU_TEST
    int64_t keys[kPublicationTileEntries], slots[kPublicationTileEntries];
    uint8_t cacheable[kPublicationTileEntries];
#else
    AscendC::LocalTensor<uint8_t> storage;
    __ubuf__ int64_t *keys;
    __ubuf__ int64_t *slots;
    __ubuf__ uint8_t *cacheable;

    __aicore__ explicit PublicationTile(AscendC::LocalTensor<uint8_t> buffer) : storage(buffer),
        keys((__ubuf__ int64_t *)buffer.GetPhyAddr()),
        slots((__ubuf__ int64_t *)buffer[kPublicationTileEntries * 8].GetPhyAddr()),
        cacheable((__ubuf__ uint8_t *)buffer[kPublicationTileEntries * 16].GetPhyAddr()) {}
#endif

    __aicore__ inline void Load(__gm__ const int64_t *sourceKeys,
        __gm__ const int64_t *sourceSlots, __gm__ const bool *sourceCacheable,
        uint32_t position, uint32_t count) {
#ifdef RESIDENT_LIFECYCLE_CPU_TEST
        for (uint32_t entry = 0; entry < count; ++entry) {
            keys[entry] = sourceKeys[position + entry];
            slots[entry] = sourceSlots[position + entry];
            cacheable[entry] = sourceCacheable[position + entry];
        }
#else
        using namespace AscendC;
        AscendC::GlobalTensor<int64_t> globalKeys, globalSlots;
        AscendC::GlobalTensor<uint8_t> globalCacheable;
        globalKeys.SetGlobalBuffer(const_cast<__gm__ int64_t *>(sourceKeys));
        globalSlots.SetGlobalBuffer(const_cast<__gm__ int64_t *>(sourceSlots));
        globalCacheable.SetGlobalBuffer((__gm__ uint8_t *)sourceCacheable);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID7);
        AscendC::DataCopyPad(storage.ReinterpretCast<int64_t>(), globalKeys[position],
            AscendC::DataCopyExtParams{1, count * 8, 0, 0, 0},
            AscendC::DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        AscendC::DataCopyPad(storage[kPublicationTileEntries * 8].ReinterpretCast<int64_t>(),
            globalSlots[position], AscendC::DataCopyExtParams{1, count * 8, 0, 0, 0},
            AscendC::DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        AscendC::DataCopyPad(storage[kPublicationTileEntries * 16], globalCacheable[position],
            AscendC::DataCopyExtParams{1, count, 0, 0, 0},
            AscendC::DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID7);
#endif
    }
};

struct IdentityPublication {
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
    AscendC::LocalTensor<uint8_t> storage;
    __aicore__ explicit IdentityPublication(PublicationTile &tile) :
        storage(tile.storage[kPublicationTileEntries * 17]) {}
#else
    alignas(32) uint8_t storage[2 * kIdentityBatchBytes];
    __aicore__ explicit IdentityPublication(PublicationTile &) {}
#endif
    uint32_t bank = 0, entries = 0, runs = 0, used = 0;
    bool pending[2] = {false, false};

    __aicore__ inline __ubuf__ int64_t *Values(uint32_t selected) {
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
        return (__ubuf__ int64_t *)storage[selected * kIdentityBatchBytes].GetPhyAddr();
#else
        return reinterpret_cast<int64_t *>(storage + selected * kIdentityBatchBytes);
#endif
    }

    __aicore__ inline void Wait(uint32_t selected) {
        if (!pending[selected]) return;
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
        if (selected == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(6);
        else AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(7);
#endif
        pending[selected] = false;
    }

    __aicore__ inline void Issue(__gm__ int64_t *identity) {
        if (entries == 0) return;
        auto values = Values(bank);
        auto descriptors = values + kIdentityBatchEntries * 4;
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(6);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(6);
#endif
        uint32_t offset = 0;
        for (uint32_t run = 0; run < runs; ++run) {
            const uint32_t count = static_cast<uint32_t>(descriptors[2 * run + 1]);
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
            AscendC::GlobalTensor<int64_t> destination;
            destination.SetGlobalBuffer(identity + descriptors[2 * run]);
            AscendC::DataCopyPad(destination,
                storage[bank * kIdentityBatchBytes + offset * 8].ReinterpretCast<int64_t>(),
                AscendC::DataCopyExtParams{1, count * 8, 0, 0, 0});
#else
            for (uint32_t entry = 0; entry < count; ++entry)
                identity[descriptors[2 * run] + entry] = values[offset + entry];
#endif
            offset += (count + 3) / 4 * 4;
        }
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
        if (bank == 0) AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(6);
        else AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(7);
#endif
        pending[bank] = true;
        bank ^= 1;
        entries = runs = used = 0;
    }

    __aicore__ inline void Add(__gm__ int64_t *identity, int64_t slot, int64_t key) {
        if (entries == kIdentityBatchEntries) Issue(identity);
        Wait(bank);
        auto values = Values(bank);
        auto descriptors = values + kIdentityBatchEntries * 4;
        if (runs == 0 || descriptors[2 * (runs - 1)] + descriptors[2 * runs - 1] != slot) {
            used = (used + 3) / 4 * 4;
            descriptors[2 * runs] = slot;
            descriptors[2 * runs + 1] = 0;
            ++runs;
        }
        values[used++] = key;
        ++descriptors[2 * runs - 1];
        ++entries;
    }

    __aicore__ inline void Finish(__gm__ int64_t *identity) {
        Issue(identity);
        Wait(0);
        Wait(1);
    }
};

struct ParallelPublication {
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
    AscendC::LocalTensor<uint8_t> storage;
    __ubuf__ uint8_t *flags;
    __ubuf__ int64_t *control;
    uint32_t capacity;
    __aicore__ explicit ParallelPublication(AscendC::LocalTensor<uint8_t> buffer, uint32_t size) :
        storage(buffer), flags((__ubuf__ uint8_t *)buffer.GetPhyAddr()),
        control((__ubuf__ int64_t *)buffer[3 * size].GetPhyAddr()), capacity(size) {}

    __aicore__ inline void Load(__gm__ const bool *allocated, __gm__ const bool *payload,
        __gm__ const bool *reusable, __gm__ const int64_t *sourceControl, bool withFlags) {
        if (withFlags) {
            FsaA3Dma::Load(storage, (__gm__ const uint8_t *)allocated, capacity);
            FsaA3Dma::Load(storage[capacity], (__gm__ const uint8_t *)payload, capacity);
            FsaA3Dma::Load(storage[2 * capacity], (__gm__ const uint8_t *)reusable, capacity);
        }
        FsaA3Dma::Load(storage[3 * capacity].ReinterpretCast<int64_t>(), sourceControl, 8);
    }

    __aicore__ inline void Store(__gm__ bool *allocated, __gm__ bool *payload,
        __gm__ bool *reusable, __gm__ int64_t *destinationControl, bool withFlags) {
        if (withFlags) {
            FsaA3Dma::Store((__gm__ uint8_t *)allocated, storage, capacity);
            FsaA3Dma::Store((__gm__ uint8_t *)payload, storage[capacity], capacity);
            FsaA3Dma::Store((__gm__ uint8_t *)reusable, storage[2 * capacity], capacity);
        }
        FsaA3Dma::Store(destinationControl, storage[3 * capacity].ReinterpretCast<int64_t>(), 8);
    }
#else
    __ubuf__ uint8_t *flags;
    uint32_t capacity;
#endif
    __aicore__ inline void SetFlags(uint32_t slot, bool cacheable) {
        flags[slot] = 1;
        flags[capacity + slot] = 1;
        flags[2 * capacity + slot] = cacheable;
    }
};

struct OwnerIdentity {
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
    AscendC::LocalTensor<int64_t> storage;
    __ubuf__ int64_t *values;
    __aicore__ explicit OwnerIdentity(AscendC::LocalTensor<int64_t> buffer) :
        storage(buffer), values((__ubuf__ int64_t *)buffer.GetPhyAddr()) {}
    __aicore__ inline void Load(__gm__ const int64_t *identity, uint32_t capacity) {
        FsaA3Dma::Load(storage, identity, capacity);
    }
    __aicore__ inline void Store(__gm__ int64_t *identity, uint32_t capacity) {
        FsaA3Dma::Store(identity, storage, capacity);
    }
#else
    __ubuf__ int64_t *values;
    __aicore__ inline void Store(__gm__ int64_t *identity, uint32_t capacity) {
        for (uint32_t slot = 0; slot < capacity; ++slot) identity[slot] = values[slot];
    }
#endif
};

__aicore__ inline uint32_t IdentityMissThreshold(uint32_t capacity) {
    const uint32_t proportional = capacity / 32 + (capacity % 32 != 0);
    return proportional > 128 ? proportional : 128;
}

struct OwnerPublicationResult {
    uint32_t changed, failures, removed, inserted, reused;
};

__aicore__ inline OwnerPublicationResult EditOwnerLocal(
    __gm__ const int64_t *leaseKeys, __gm__ const int64_t *leaseSlots,
    __gm__ const bool *leaseCacheable, __ubuf__ uint32_t *changed,
    uint32_t rowOffset, uint32_t selected, uint32_t request, uint32_t requests,
    uint32_t capacity, uint32_t directoryWidth, PublicationTile &tile,
    ParallelPublication &bank, __ubuf__ int32_t *directory, __ubuf__ int64_t *identity) {
    OwnerPublicationResult result{};
    const uint32_t mask = directoryWidth - 1;
    const uint32_t bound = directoryWidth < 128 ? directoryWidth : 128;
    for (uint32_t begin = 0; begin < selected; begin += kPublicationTileEntries) {
        const uint32_t count = selected - begin < kPublicationTileEntries ?
            selected - begin : kPublicationTileEntries;
        tile.Load(leaseKeys, leaseSlots, leaseCacheable, rowOffset + begin, count);
        for (uint32_t entry = 0; entry < count; ++entry) {
            const int64_t key = tile.keys[entry], slot = tile.slots[entry];
            if (!ValidDestination(request, key, slot, requests, capacity, false)) continue;
            const int64_t previous = identity[slot];
            if (previous == key) {
                bank.SetFlags(slot, tile.cacheable[entry] != 0);
                continue;
            }
            changed[result.changed++] = begin + entry;
            if (previous < 0) continue;
            const int32_t removed = FsaA3LocalDirectory::RemovePresent(directory, mask, identity,
                capacity, static_cast<int32_t>(slot), FsaA3LocalDirectory::ProbeStart(previous), bound);
            result.failures |= removed == -1 ? 1U : removed == -2 ? 2U : 0U;
            result.removed += removed == 0;
        }
    }
    uint32_t loadedBegin = (selected - 1) / kPublicationTileEntries * kPublicationTileEntries;
    for (uint32_t index = 0; index < result.changed; ++index) {
        const uint32_t column = changed[index];
        const uint32_t begin = column / kPublicationTileEntries * kPublicationTileEntries;
        if (loadedBegin != begin) {
            const uint32_t count = selected - begin < kPublicationTileEntries ?
                selected - begin : kPublicationTileEntries;
            tile.Load(leaseKeys, leaseSlots, leaseCacheable, rowOffset + begin, count);
            loadedBegin = begin;
        }
        const uint32_t entry = column - begin;
        const uint32_t slot = static_cast<uint32_t>(tile.slots[entry]);
        identity[slot] = tile.keys[entry];
        bank.SetFlags(slot, tile.cacheable[entry] != 0);
        changed[index] = slot;
    }
    if (result.failures != 0) return result;
    for (uint32_t index = 0; index < result.changed; ++index) {
        const uint32_t slot = changed[index];
        const int32_t inserted = FsaA3LocalDirectory::InsertKnownAbsent(directory, mask, identity,
            capacity, static_cast<int32_t>(slot), FsaA3LocalDirectory::ProbeStart(identity[slot]), bound);
        result.failures |= inserted == -1 ? 1U : inserted == -2 ? 2U : 0U;
        result.inserted += inserted >= 0;
        result.reused += inserted == 1;
    }
    return result;
}

template<class Control>
__aicore__ inline void PublishDirectoryControl(Control control, uint32_t selected,
    uint32_t capacity, uint32_t directoryWidth, int64_t serial, OwnerPublicationResult result) {
    control[ResidentDirectory::kLive] += static_cast<int64_t>(result.inserted) - result.removed;
    control[ResidentDirectory::kTombs] += static_cast<int64_t>(result.removed) - result.reused;
    if (selected != 0 && (control[ResidentDirectory::kLive] < 0 ||
        control[ResidentDirectory::kLive] > capacity || control[ResidentDirectory::kTombs] < 0 ||
        control[ResidentDirectory::kLive] + control[ResidentDirectory::kTombs] > directoryWidth))
        result.failures |= 2U;
    control[ResidentDirectory::kState] = result.failures == 0 ? ResidentDirectory::kReady : ResidentDirectory::kBypass;
    control[ResidentDirectory::kCooldown] = result.failures == 0 ? 0 : 128;
    if (result.failures == 0) control[ResidentDirectory::kSerial] = serial;
}

template<class Control>
__aicore__ inline void PublishUnique(
    __gm__ const int64_t *leaseKeys, __gm__ const int64_t *leaseSlots,
    __gm__ const bool *leaseCacheable, __gm__ int64_t *identity,
    __gm__ bool *allocated, __gm__ bool *payload, __gm__ bool *reusable,
    __gm__ int32_t *directory, Control control,
    __ubuf__ uint32_t *changed,
    uint32_t row, uint32_t topk, uint32_t selected, uint32_t request,
    uint32_t requests, uint32_t capacity, uint32_t directoryWidth,
    bool blocked, bool indexed, int64_t serial, PublicationTile &tile,
    ParallelPublication *parallel = nullptr, __ubuf__ int32_t *localDirectory = nullptr,
    OwnerIdentity *localIdentity = nullptr) {
    if (localIdentity != nullptr) {
        const auto result = EditOwnerLocal(leaseKeys, leaseSlots, leaseCacheable, changed,
            row * topk, selected, request, requests, capacity, directoryWidth,
            tile, *parallel, localDirectory, localIdentity->values);
        if (result.changed != 0) localIdentity->Store(identity, capacity);
        PublishDirectoryControl(control, selected, capacity, directoryWidth, serial, result);
        return;
    }
    uint32_t changedCount = 0, failures = 0, removed = 0;
    IdentityPublication identities(tile);
    if (indexed && selected != 0) control[ResidentDirectory::kState] = ResidentDirectory::kDirty;
    const uint32_t rowOffset = row * topk;
    for (uint32_t begin = 0; begin < selected; begin += kPublicationTileEntries) {
        const uint32_t count = selected - begin < kPublicationTileEntries ?
            selected - begin : kPublicationTileEntries;
        tile.Load(leaseKeys, leaseSlots, leaseCacheable, rowOffset + begin, count);
        for (uint32_t entry = 0; entry < count; ++entry) {
            const int64_t key = tile.keys[entry], slot = tile.slots[entry];
            if (!ValidDestination(request, key, slot, requests, capacity, blocked)) continue;
            const int64_t previous = identity[slot];
            if (indexed && previous != key) {
                changed[changedCount++] = begin + entry;
                if (previous < 0) continue;
                const int32_t result = localDirectory != nullptr ?
                    FsaA3LocalDirectory::Remove(localDirectory, directoryWidth, identity, capacity, slot) :
                    ResidentDirectory::Remove(directory, directoryWidth, identity, capacity, slot);
                failures |= result == -1 ? 1U : result == -2 ? 2U : 0U;
                removed += result == 0;
                continue;
            }
            const bool cacheable = tile.cacheable[entry] != 0;
            if (parallel != nullptr) {
                if (previous != key) identities.Add(identity, slot, key);
                parallel->SetFlags(slot, cacheable);
            } else {
                if (previous != key) identity[slot] = key;
                if (!allocated[slot]) allocated[slot] = true;
                if (!payload[slot]) payload[slot] = true;
                if (reusable[slot] != cacheable) reusable[slot] = cacheable;
            }
        }
    }
    uint32_t loadedBegin = selected;
    for (uint32_t index = 0; index < changedCount; ++index) {
        const uint32_t column = changed[index];
        const uint32_t begin = column / kPublicationTileEntries * kPublicationTileEntries;
        if (loadedBegin != begin) {
            const uint32_t count = selected - begin < kPublicationTileEntries ?
                selected - begin : kPublicationTileEntries;
            tile.Load(leaseKeys, leaseSlots, leaseCacheable, rowOffset + begin, count);
            loadedBegin = begin;
        }
        const uint32_t entry = column - begin;
        const int64_t slot = tile.slots[entry];
        if (parallel != nullptr) {
            identities.Add(identity, slot, tile.keys[entry]);
            parallel->SetFlags(slot, tile.cacheable[entry] != 0);
        } else {
            identity[slot] = tile.keys[entry];
            allocated[slot] = true;
            payload[slot] = true;
            reusable[slot] = tile.cacheable[entry] != 0;
        }
    }
    if (parallel != nullptr) identities.Finish(identity);
    FsaA3Control::Fence();
    if (parallel != nullptr) FsaA3Control::Flush(identity);
    uint32_t inserted = 0, reused = 0;
    const uint32_t removeFailures = failures;
    for (uint32_t index = 0; removeFailures == 0 && index < changedCount; ++index) {
        const int64_t slot = leaseSlots[rowOffset + changed[index]];
        const int32_t result = localDirectory != nullptr ?
            FsaA3LocalDirectory::Insert(localDirectory, directoryWidth, identity,
                capacity, slot, 128, changed + selected, true) :
            ResidentDirectory::Insert(directory, directoryWidth, identity,
                capacity, slot, 128, changed + selected, true);
        failures |= result == -1 ? 1U : result == -2 ? 2U : 0U;
        inserted += result == 0;
        reused += result == 0 ? changed[selected] : 0;
    }
    if (indexed)
        PublishDirectoryControl(control, selected, capacity, directoryWidth, serial,
            {changedCount, failures, removed, inserted, reused});
}

__aicore__ inline int32_t ReleaseReference(
    __gm__ bool *terminal, __gm__ int32_t *layerInflight,
    __gm__ int32_t *aggregateInflight, uint32_t request, bool active, bool executing) {
    terminal[request] = terminal[request] || active;
    if (executing) {
        --layerInflight[request];
        FsaA3Control::ExclusiveAdd(aggregateInflight + request, int32_t{-1});
    }
    return aggregateInflight[request];
}

__aicore__ inline void Complete(
    __gm__ const bool *lease_active, __gm__ const int64_t *lease_generation,
    __gm__ const int64_t *lease_epoch, __gm__ const int64_t *lease_version,
    __gm__ const int64_t *lease_serial, __gm__ bool *terminal,
    __gm__ const int64_t *lease_owners, __gm__ const int64_t *lease_keys,
    __gm__ const int64_t *lease_slots, __gm__ const bool *lease_cacheable,
    __gm__ int64_t *bank_identity, __gm__ bool *bank_allocated,
    __gm__ bool *bank_payload, __gm__ bool *bank_reusable,
    __gm__ const int64_t *generation, __gm__ const int64_t *epoch,
    __gm__ const int64_t *planner_version, __gm__ int8_t *release,
    __gm__ const bool *blocked, __gm__ int32_t *layer_inflight,
    __gm__ const int64_t *layer_serial, __gm__ int32_t *aggregate_inflight,
    __gm__ const bool *success, __gm__ const int64_t *current_epoch,
    __gm__ int32_t *lifecycle_error, __ubuf__ uint32_t *unstable,
    uint32_t request, uint32_t rows, uint32_t topk, uint32_t requests,
    uint32_t capacity, uint32_t layers, uint32_t layer, uint32_t check_epoch,
    __gm__ const int32_t *counts = nullptr, bool unique_union = false,
    __gm__ int32_t *directory_entries = nullptr, __gm__ int64_t *directory_control = nullptr,
    uint32_t directory_width = 0, PublicationTile *publication = nullptr,
    bool alreadyPublished = false) {
    const uint32_t lane = 0U;
    // The parallel stage has already checked the counts and published this bank.
    // Only the single completion executor writes the lease and reference arrays.
    if (alreadyPublished && release[request] != kPending) {
        const bool active = lease_active[request];
        const bool executing = Executing(active, terminal[request], lease_serial[request],
            layer_serial[request], layer_inflight[request]);
        ReleaseReference(terminal, layer_inflight, aggregate_inflight, request, active, executing);
        return;
    }
    FsaA3StageCache::Begin(lifecycle_error);
    const bool active = lease_active[request];
    const bool executing = Executing(active, terminal[request], lease_serial[request],
                                      layer_serial[request], layer_inflight[request]);
    bool invalid_count = false, has_entries = counts == nullptr;
    uint32_t matching_rows = 0, selected_row = 0;
    if (counts != nullptr)
        for (uint32_t row = 0; row < rows; ++row)
            if (lease_owners[row] == request) {
                ++matching_rows;
                selected_row = row;
                has_entries |= counts[row] > 0;
                invalid_count |= counts[row] < 0 || counts[row] > static_cast<int32_t>(topk) ||
                    counts[row] > static_cast<int32_t>(capacity);
            }
    if (lane == 0 && invalid_count) FsaA3Control::ExclusiveMax(lifecycle_error, int32_t{2});
    const bool publish = !alreadyPublished && !invalid_count && Publish(executing, success[request], lease_generation[request],
        generation[request], lease_epoch[request], epoch[request], lease_version[request],
        planner_version[request], release[request], check_epoch != 0,
        check_epoch ? current_epoch[0] : int64_t{0});
    __ubuf__ uint32_t *occurrences = unstable + capacity;
    auto directory = directory_entries != nullptr ?
        directory_entries + static_cast<uint64_t>(request) * directory_width : nullptr;
    auto control = directory_control != nullptr ?
        directory_control + static_cast<uint64_t>(request) * ResidentDirectory::kControlWidth : nullptr;
    auto owner_identity = bank_identity + BankOffset(layer, request, 0, requests, capacity);
    const bool indexed = directory != nullptr && unique_union && publish &&
        ResidentDirectory::Match(control, generation[request], epoch[request], planner_version[request],
            static_cast<int64_t>(static_cast<uint64_t>(lease_serial[request]) - uint64_t{1}));
    const bool tiled = publication != nullptr && publish && unique_union && counts != nullptr && matching_rows == 1;
    if (tiled) {
        const uint64_t offset = BankOffset(layer, request, 0, requests, capacity);
        PublishUnique(lease_keys, lease_slots, lease_cacheable, owner_identity,
            bank_allocated + offset, bank_payload + offset, bank_reusable + offset,
            directory, control, unstable, selected_row, topk,
            static_cast<uint32_t>(counts[selected_row]), request, requests, capacity,
            directory_width, blocked[request], indexed, lease_serial[request], *publication);
    }
    if (!tiled) {
    for (uint32_t slot = lane; publish && !unique_union && slot < capacity; slot += 1U) {
        unstable[slot] = 0;
        occurrences[slot] = 0;
    }
    FsaA3Control::Fence();
    uint32_t directory_failures = 0;
    if (indexed && has_entries) {
        if (lane == 0) {
            control[ResidentDirectory::kState] = ResidentDirectory::kDirty;
            occurrences[0] = 0;
            occurrences[1] = 0;
            occurrences[2] = 0;
            occurrences[3] = 0;
        }
        FsaA3Control::Fence(); FsaA3Control::Fence();
        uint32_t failures = 0, removed = 0;
        for (uint32_t row = 0; row < rows; ++row) {
            if (lease_owners[row] != request) continue;
            for (uint32_t column = lane; column < static_cast<uint32_t>(counts[row]); column += 1U) {
                const uint32_t position = row * topk + column;
                const int64_t slot = lease_slots[position];
                bool valid = ValidDestination(request, lease_keys[position], slot, requests, capacity,
                                              blocked[request]);
                bool changed = valid && owner_identity[slot] != lease_keys[position];
                unstable[column] = changed;
                if (!changed || owner_identity[slot] < 0) continue;
                int32_t result = ResidentDirectory::Remove(directory, directory_width, owner_identity,
                                                           capacity, slot);
                failures |= result == -1 ? 1U : result == -2 ? 2U : 0U;
                removed += result == 0;
            }
        }
        if (failures) FsaA3Control::ExclusiveOr(occurrences, failures);
        if (removed) FsaA3Control::ExclusiveAdd(occurrences + 1, removed);
        FsaA3Control::Fence(); FsaA3Control::Fence();
        directory_failures = occurrences[0];
    }
    for (uint32_t row = 0; publish && row < rows; ++row) {
        if (lease_owners[row] != request) continue;
        const uint32_t selected = counts != nullptr ? static_cast<uint32_t>(counts[row]) : topk;
        for (uint32_t column = lane; column < selected; column += 1U) {
            const uint32_t position = row * topk + column;
            const int64_t slot = lease_slots[position];
            if (!ValidDestination(request, lease_keys[position], slot, requests, capacity,
                                  blocked[request])) continue;
            if (unique_union) {
                const uint64_t bank_position = BankOffset(layer, request, slot, requests, capacity);
                bank_identity[bank_position] = lease_keys[position];
                bank_allocated[bank_position] = true;
                bank_payload[bank_position] = true;
                bank_reusable[bank_position] = lease_cacheable[position];
            } else {
                if (!lease_cacheable[position]) FsaA3Control::ExclusiveOr(unstable + slot, kUnstable);
                FsaA3Control::ExclusiveMax(occurrences + slot, position + 1);
            }
        }
    }
    FsaA3Control::Fence();
    for (uint32_t slot = lane; publish && !unique_union && slot < capacity; slot += 1U) {
        const uint32_t occurrence = occurrences[slot];
        if (occurrence == 0) continue;
        const uint64_t bank_position = BankOffset(layer, request, slot, requests, capacity);
        bank_identity[bank_position] = lease_keys[occurrence - 1];
        bank_allocated[bank_position] = true;
        bank_payload[bank_position] = true;
        bank_reusable[bank_position] = unstable[slot] == 0;
    }
    FsaA3Control::Fence();
    FsaA3Control::Fence();
    if (indexed && has_entries) {
        uint32_t failures = 0, inserted = 0, reused = 0;
        for (uint32_t row = 0; directory_failures == 0 && row < rows; ++row) {
            if (lease_owners[row] != request) continue;
            for (uint32_t column = lane; column < static_cast<uint32_t>(counts[row]); column += 1U) {
                if (!unstable[column]) continue;
                int32_t result = ResidentDirectory::Insert(directory, directory_width, owner_identity,
                    capacity, lease_slots[row * topk + column], 128, unstable + column, true);
                failures |= result == -1 ? 1U : result == -2 ? 2U : 0U;
                inserted += result == 0;
                reused += result == 0 ? unstable[column] : 0;
            }
        }
        if (failures) FsaA3Control::ExclusiveOr(occurrences, failures);
        if (inserted) FsaA3Control::ExclusiveAdd(occurrences + 2, inserted);
        if (reused) FsaA3Control::ExclusiveAdd(occurrences + 3, reused);
        FsaA3Control::Fence(); FsaA3Control::Fence();
        directory_failures = occurrences[0];
        if (lane == 0) {
            control[ResidentDirectory::kLive] += static_cast<int64_t>(occurrences[2]) - occurrences[1];
            control[ResidentDirectory::kTombs] += static_cast<int64_t>(occurrences[1]) - occurrences[3];
            if (control[ResidentDirectory::kLive] < 0 || control[ResidentDirectory::kLive] > capacity ||
                control[ResidentDirectory::kTombs] < 0 ||
                control[ResidentDirectory::kLive] + control[ResidentDirectory::kTombs] > directory_width)
                occurrences[0] |= 2U;
        }
        FsaA3Control::Fence(); FsaA3Control::Fence();
        directory_failures = occurrences[0];
    }
    if (lane == 0 && indexed) {
        control[ResidentDirectory::kState] = directory_failures == 0 ?
            ResidentDirectory::kReady : ResidentDirectory::kBypass;
        control[ResidentDirectory::kCooldown] = directory_failures == 0 ? 0 : 128;
        if (directory_failures == 0) control[ResidentDirectory::kSerial] = lease_serial[request];
    }
    }
    FsaA3Control::Fence(); FsaA3Control::Fence();
    if (lane == 0) {
        const int32_t remaining = ReleaseReference(terminal, layer_inflight, aggregate_inflight,
            request, active, executing);
        unstable[0] = remaining == 0 && release[request] == kPending ? 1U : 0U;
    }
    FsaA3Control::Fence();
    const bool finalize = unstable[0] != 0;
    if (finalize) {
        if (lane == 0 && control != nullptr) control[ResidentDirectory::kState] = ResidentDirectory::kCold;
        for (uint64_t position = lane; position < static_cast<uint64_t>(layers) * capacity;
             position += 1U) {
            const uint64_t bank_position = BankOffset(position / capacity, request,
                                                       position % capacity, requests, capacity);
            bank_identity[bank_position] = -1;
            bank_allocated[bank_position] = false;
            bank_payload[bank_position] = false;
            bank_reusable[bank_position] = false;
        }
    }
    FsaA3Control::Fence();
    FsaA3Control::Fence();
    if (lane == 0 && finalize) release[request] = kReleased;
    FsaA3Control::Fence();
}

}
#endif
