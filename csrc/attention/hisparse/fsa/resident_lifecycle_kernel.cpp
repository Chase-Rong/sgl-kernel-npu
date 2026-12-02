#ifndef RESIDENT_LIFECYCLE_CPU_TEST
#include "kernel_operator.h"
#if __CCE_AICORE__ == 310
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#endif
#endif

#if __CCE_AICORE__ == 310
#define RESIDENT_LIFECYCLE_INLINE __simt_callee__ inline
#include "resident_lifecycle_contract.h"
#include "resident_directory_kernel.h"
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
#include "resident_union_kernel.h"
#endif
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
#include "shared_execution_adapter_kernel.h"
#endif

namespace ResidentLifecycle {

template <typename IdentityBank, typename FlagBank>
__simt_callee__ inline void InvalidatePreparedOwner(IdentityBank bank_identity, FlagBank bank_allocated,
                                                    FlagBank bank_payload, FlagBank bank_reusable, uint32_t flags,
                                                    uint32_t lane, uint32_t threads, uint32_t request,
                                                    uint32_t requests, uint32_t capacity, uint32_t layers)
{
    if (flags == 0) return;
    for (uint64_t position = lane; position < static_cast<uint64_t>(layers) * capacity; position += threads) {
        const uint64_t bank_position =
            BankOffset(position / capacity, request, position % capacity, requests, capacity);
        if ((flags & 1U) != 0) {
            bank_identity[bank_position] = -1;
            bank_allocated[bank_position] = false;
            bank_payload[bank_position] = false;
        }
        bank_reusable[bank_position] = false;
    }
}

__simt_vf__ __launch_bounds__(256) void Prepare(
    __gm__ const int64_t *slots, __gm__ const int64_t *generations, __gm__ const int64_t *current_epoch,
    __gm__ int64_t *bank_identity, __gm__ bool *bank_allocated, __gm__ bool *bank_payload, __gm__ bool *bank_reusable,
    __gm__ int64_t *generation, __gm__ int64_t *epoch, __gm__ int64_t *planner_version, __gm__ int8_t *release,
    __gm__ bool *blocked, __gm__ const int32_t *aggregate_inflight, __gm__ int32_t *lifecycle_error,
    __ubuf__ int64_t *scratch, uint32_t request, uint32_t rows, uint32_t requests, uint32_t capacity, uint32_t layers)
{
    const uint32_t lane = threadIdx.x;
    if (lane == 0) {
        uint32_t occurrences = 0;
        int64_t incoming_generation = -1;
        bool invalid = false;
        for (uint32_t row = 0; row < rows; ++row) {
            const int64_t owner = slots[row];
            if (request == 0)
                invalid |= owner < 0 || owner >= requests;
            else if (owner == request) {
                ++occurrences;
                incoming_generation = generations[row];
            }
        }
        invalid |= request != 0 && (occurrences > 1 || (occurrences == 1 && incoming_generation < 0));
        if (invalid) asc_atomic_max(lifecycle_error, int32_t{2});
        uint32_t flags = 0;
        if (request != 0 && occurrences == 1 && !invalid) {
            const bool changed_generation = generation[request] != incoming_generation;
            const int64_t incoming_epoch = current_epoch[0];
            const bool changed_epoch = epoch[request] != incoming_epoch;
            const bool busy = changed_generation && aggregate_inflight[request] > 0;
            blocked[request] = busy;
            if (busy)
                asc_atomic_max(lifecycle_error, int32_t{1});
            else {
                flags = static_cast<uint32_t>(changed_generation) | (static_cast<uint32_t>(changed_epoch) << 1);
                scratch[1] = incoming_generation;
                scratch[2] = incoming_epoch;
            }
        }
        scratch[0] = flags;
    }
    asc_syncthreads();
    const uint32_t flags = static_cast<uint32_t>(scratch[0]);
    InvalidatePreparedOwner(bank_identity, bank_allocated, bank_payload, bank_reusable, flags, lane, blockDim.x,
                            request, requests, capacity, layers);
    asc_threadfence();
    asc_syncthreads();
    if (lane == 0 && flags != 0) {
        generation[request] = scratch[1];
        epoch[request] = scratch[2];
        planner_version[request] =
            static_cast<int64_t>(static_cast<uint64_t>(planner_version[request]) +
                                 static_cast<uint64_t>((flags & 1U) != 0) + static_cast<uint64_t>((flags & 2U) != 0));
        if ((flags & 1U) != 0) release[request] = kActive;
    }
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(256) void PrepareGather(__gm__ const int64_t *slots,
                                                      __gm__ const int64_t *planner_version, __gm__ int64_t *output,
                                                      uint32_t rows, uint32_t requests, uint32_t first_row,
                                                      uint32_t stride)
{
    for (uint32_t row = first_row + threadIdx.x; row < rows; row += stride) {
        const int64_t owner = slots[row];
        const uint32_t safe = owner < 0 ? 0 : (owner >= requests ? requests - 1 : static_cast<uint32_t>(owner));
        output[row] = planner_version[safe];
    }
}

__simt_vf__ __launch_bounds__(256) void Snapshot(__gm__ const int64_t *row_owners, __gm__ const int64_t *keys,
                                                 __gm__ const int64_t *slots, __gm__ const bool *cacheable,
                                                 __gm__ const bool *blocked, __gm__ int64_t *lease_owners,
                                                 __gm__ int64_t *lease_keys, __gm__ int64_t *lease_slots,
                                                 __gm__ bool *lease_cacheable, __ubuf__ uint32_t *scratch, uint32_t row,
                                                 uint32_t topk, uint32_t requests, uint32_t capacity)
{
    const uint32_t lane = threadIdx.x;
    const int64_t owner = row_owners[row];
    const bool owner_blocked = owner > 0 && owner < requests ? blocked[owner] : true;
    uint32_t any_valid = 0;
    for (uint32_t column = lane; column < topk; column += blockDim.x) {
        const uint32_t position = row * topk + column;
        const int64_t key = keys[position];
        const int64_t slot = slots[position];
        lease_keys[position] = key;
        lease_slots[position] = slot;
        lease_cacheable[position] = cacheable[position];
        any_valid |= ValidDestination(owner, key, slot, requests, capacity, owner_blocked);
    }
    scratch[lane] = any_valid;
    asc_syncthreads();
    if (lane == 0) {
        uint32_t row_valid = 0;
        for (uint32_t thread = 0; thread < blockDim.x; ++thread)
            row_valid |= scratch[thread];
        lease_owners[row] = row_valid ? owner : 0;
    }
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(256) void Acquire(
    __gm__ const int64_t *row_owners, __gm__ const int64_t *bank_identity, __gm__ bool *bank_allocated,
    __gm__ bool *bank_payload, __gm__ bool *bank_reusable, __gm__ const int64_t *generation,
    __gm__ const int64_t *epoch, __gm__ const int64_t *planner_version, __gm__ const int8_t *release,
    __gm__ const bool *blocked, __gm__ int32_t *layer_inflight, __gm__ int64_t *layer_serial,
    __gm__ int32_t *aggregate_inflight, __gm__ int32_t *lifecycle_error, __gm__ bool *lease_active,
    __gm__ int64_t *lease_generation, __gm__ int64_t *lease_epoch, __gm__ int64_t *lease_version,
    __gm__ int64_t *lease_serial, __gm__ bool *terminal, __gm__ const int64_t *lease_owners,
    __gm__ const int64_t *lease_keys, __gm__ const int64_t *lease_slots, __ubuf__ uint32_t *scratch, uint32_t request,
    uint32_t rows, uint32_t topk, uint32_t requests, uint32_t capacity, uint32_t layer,
    __gm__ const int32_t *counts = nullptr)
{
    const uint32_t lane = threadIdx.x;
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
        if (invalid_count) asc_atomic_max(lifecycle_error, int32_t{2});
        const bool busy = requested && layer_inflight[request] > 0;
        if (busy) asc_atomic_max(lifecycle_error, int32_t{1});
        const bool record = requested && !invalid_count && layer_inflight[request] == 0 &&
                            release[request] == kActive && !blocked[request];
        const bool active = nonempty && !invalid_count && !blocked[request] && !busy && release[request] == kActive;
        scratch[0] = static_cast<uint32_t>(record) | (static_cast<uint32_t>(active) << 1);
    }
    asc_syncthreads();
    const bool record = (scratch[0] & 1U) != 0;
    const bool active = (scratch[0] & 2U) != 0;
    asc_syncthreads();
    for (uint32_t slot = lane; record && slot < capacity; slot += blockDim.x)
        scratch[slot] = 0;
    asc_syncthreads();
    for (uint32_t row = 0; record && row < rows; ++row) {
        if (lease_owners[row] != request) continue;
        const uint32_t selected = counts != nullptr ? static_cast<uint32_t>(counts[row]) : topk;
        for (uint32_t column = lane; column < selected; column += blockDim.x) {
            const uint32_t position = row * topk + column;
            const int64_t key = lease_keys[position];
            const int64_t slot = lease_slots[position];
            if (!ValidDestination(request, key, slot, requests, capacity, blocked[request])) continue;
            const uint64_t bank_position = BankOffset(layer, request, slot, requests, capacity);
            const bool hit =
                RecordHit(bank_identity[bank_position], key, bank_payload[bank_position], bank_reusable[bank_position]);
            asc_atomic_or(scratch + slot, hit ? 1U : 3U);
        }
    }
    asc_syncthreads();
    for (uint32_t slot = lane; record && slot < capacity; slot += blockDim.x) {
        const uint32_t state = scratch[slot];
        if (state == 0) continue;
        const uint64_t bank_position = BankOffset(layer, request, slot, requests, capacity);
        bank_allocated[bank_position] = true;
        bank_payload[bank_position] = (state & 2U) == 0;
        bank_reusable[bank_position] = (state & 2U) == 0;
    }
    asc_threadfence();
    asc_syncthreads();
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
            asc_atomic_add(aggregate_inflight + request, int32_t{1});
        }
    }
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(256) void Complete(
    __gm__ const bool *lease_active, __gm__ const int64_t *lease_generation, __gm__ const int64_t *lease_epoch,
    __gm__ const int64_t *lease_version, __gm__ const int64_t *lease_serial, __gm__ bool *terminal,
    __gm__ const int64_t *lease_owners, __gm__ const int64_t *lease_keys, __gm__ const int64_t *lease_slots,
    __gm__ const bool *lease_cacheable, __gm__ int64_t *bank_identity, __gm__ bool *bank_allocated,
    __gm__ bool *bank_payload, __gm__ bool *bank_reusable, __gm__ const int64_t *generation,
    __gm__ const int64_t *epoch, __gm__ const int64_t *planner_version, __gm__ int8_t *release,
    __gm__ const bool *blocked, __gm__ int32_t *layer_inflight, __gm__ const int64_t *layer_serial,
    __gm__ int32_t *aggregate_inflight, __gm__ const bool *success, __gm__ const int64_t *current_epoch,
    __gm__ int32_t *lifecycle_error, __ubuf__ uint32_t *unstable, uint32_t request, uint32_t rows, uint32_t topk,
    uint32_t requests, uint32_t capacity, uint32_t layers, uint32_t layer, uint32_t check_epoch,
    __gm__ const int32_t *counts = nullptr, bool unique_union = false, __gm__ int32_t *directory_entries = nullptr,
    __gm__ int64_t *directory_control = nullptr, uint32_t directory_width = 0)
{
    const uint32_t lane = threadIdx.x;
    const bool active = lease_active[request];
    const bool executing =
        Executing(active, terminal[request], lease_serial[request], layer_serial[request], layer_inflight[request]);
    bool invalid_count = false, has_entries = counts == nullptr;
    if (counts != nullptr)
        for (uint32_t row = 0; row < rows; ++row)
            if (lease_owners[row] == request) {
                has_entries |= counts[row] > 0;
                invalid_count |= counts[row] < 0 || counts[row] > static_cast<int32_t>(topk) ||
                                 counts[row] > static_cast<int32_t>(capacity);
            }
    if (lane == 0 && invalid_count) asc_atomic_max(lifecycle_error, int32_t{2});
    const bool publish = !invalid_count &&
                         Publish(executing, success[request], lease_generation[request], generation[request],
                                 lease_epoch[request], epoch[request], lease_version[request], planner_version[request],
                                 release[request], check_epoch != 0, check_epoch ? current_epoch[0] : int64_t{0});
    __ubuf__ uint32_t *occurrences = unstable + capacity;
    auto directory =
        directory_entries != nullptr ? directory_entries + static_cast<uint64_t>(request) * directory_width : nullptr;
    auto control = directory_control != nullptr
                       ? directory_control + static_cast<uint64_t>(request) * ResidentDirectory::kControlWidth
                       : nullptr;
    auto owner_identity = bank_identity + BankOffset(layer, request, 0, requests, capacity);
    const bool indexed =
        directory != nullptr && unique_union && publish &&
        ResidentDirectory::Match(control, generation[request], epoch[request], planner_version[request],
                                 static_cast<int64_t>(static_cast<uint64_t>(lease_serial[request]) - uint64_t{1}));
    for (uint32_t slot = lane; publish && !unique_union && slot < capacity; slot += blockDim.x) {
        unstable[slot] = 0;
        occurrences[slot] = 0;
    }
    asc_syncthreads();
    uint32_t directory_failures = 0;
    if (indexed && has_entries) {
        if (lane == 0) {
            control[ResidentDirectory::kState] = ResidentDirectory::kDirty;
            occurrences[0] = 0;
            occurrences[1] = 0;
            occurrences[2] = 0;
            occurrences[3] = 0;
        }
        asc_threadfence();
        asc_syncthreads();
        uint32_t failures = 0, removed = 0;
        for (uint32_t row = 0; row < rows; ++row) {
            if (lease_owners[row] != request) continue;
            for (uint32_t column = lane; column < static_cast<uint32_t>(counts[row]); column += blockDim.x) {
                const uint32_t position = row * topk + column;
                const int64_t slot = lease_slots[position];
                bool valid =
                    ValidDestination(request, lease_keys[position], slot, requests, capacity, blocked[request]);
                bool changed = valid && owner_identity[slot] != lease_keys[position];
                unstable[column] = changed;
                if (!changed || owner_identity[slot] < 0) continue;
                int32_t result = ResidentDirectory::Remove(directory, directory_width, owner_identity, capacity, slot);
                failures |= result == -1 ? 1U : result == -2 ? 2U : 0U;
                removed += result == 0;
            }
        }
        if (failures) asc_atomic_or(occurrences, failures);
        if (removed) asc_atomic_add(occurrences + 1, removed);
        asc_threadfence();
        asc_syncthreads();
        directory_failures = occurrences[0];
    }
    for (uint32_t row = 0; publish && row < rows; ++row) {
        if (lease_owners[row] != request) continue;
        const uint32_t selected = counts != nullptr ? static_cast<uint32_t>(counts[row]) : topk;
        for (uint32_t column = lane; column < selected; column += blockDim.x) {
            const uint32_t position = row * topk + column;
            const int64_t slot = lease_slots[position];
            if (!ValidDestination(request, lease_keys[position], slot, requests, capacity, blocked[request])) continue;
            if (unique_union) {
                const uint64_t bank_position = BankOffset(layer, request, slot, requests, capacity);
                bank_identity[bank_position] = lease_keys[position];
                bank_allocated[bank_position] = true;
                bank_payload[bank_position] = true;
                bank_reusable[bank_position] = lease_cacheable[position];
            } else {
                if (!lease_cacheable[position]) asc_atomic_or(unstable + slot, kUnstable);
                asc_atomic_max(occurrences + slot, position + 1);
            }
        }
    }
    asc_syncthreads();
    for (uint32_t slot = lane; publish && !unique_union && slot < capacity; slot += blockDim.x) {
        const uint32_t occurrence = occurrences[slot];
        if (occurrence == 0) continue;
        const uint64_t bank_position = BankOffset(layer, request, slot, requests, capacity);
        bank_identity[bank_position] = lease_keys[occurrence - 1];
        bank_allocated[bank_position] = true;
        bank_payload[bank_position] = true;
        bank_reusable[bank_position] = unstable[slot] == 0;
    }
    asc_threadfence();
    asc_syncthreads();
    if (indexed && has_entries) {
        uint32_t failures = 0, inserted = 0, reused = 0;
        for (uint32_t row = 0; directory_failures == 0 && row < rows; ++row) {
            if (lease_owners[row] != request) continue;
            for (uint32_t column = lane; column < static_cast<uint32_t>(counts[row]); column += blockDim.x) {
                if (!unstable[column]) continue;
                int32_t result =
                    ResidentDirectory::Insert(directory, directory_width, owner_identity, capacity,
                                              lease_slots[row * topk + column], 128, unstable + column, true);
                failures |= result == -1 ? 1U : result == -2 ? 2U : 0U;
                inserted += result == 0;
                reused += result == 0 ? unstable[column] : 0;
            }
        }
        if (failures) asc_atomic_or(occurrences, failures);
        if (inserted) asc_atomic_add(occurrences + 2, inserted);
        if (reused) asc_atomic_add(occurrences + 3, reused);
        asc_threadfence();
        asc_syncthreads();
        directory_failures = occurrences[0];
        if (lane == 0) {
            control[ResidentDirectory::kLive] += static_cast<int64_t>(occurrences[2]) - occurrences[1];
            control[ResidentDirectory::kTombs] += static_cast<int64_t>(occurrences[1]) - occurrences[3];
            if (control[ResidentDirectory::kLive] < 0 || control[ResidentDirectory::kLive] > capacity ||
                control[ResidentDirectory::kTombs] < 0 ||
                control[ResidentDirectory::kLive] + control[ResidentDirectory::kTombs] > directory_width)
                occurrences[0] |= 2U;
        }
        asc_threadfence();
        asc_syncthreads();
        directory_failures = occurrences[0];
    }
    if (lane == 0 && indexed) {
        control[ResidentDirectory::kState] =
            directory_failures == 0 ? ResidentDirectory::kReady : ResidentDirectory::kBypass;
        control[ResidentDirectory::kCooldown] = directory_failures == 0 ? 0 : 128;
        if (directory_failures == 0) control[ResidentDirectory::kSerial] = lease_serial[request];
        if ((directory_failures & 2U) != 0) asc_atomic_max(lifecycle_error, int32_t{16});
    }
    asc_threadfence();
    asc_syncthreads();
    if (lane == 0) {
        terminal[request] = terminal[request] || active;
        if (executing) layer_inflight[request] -= 1;
        const int32_t previous = asc_atomic_add(aggregate_inflight + request, executing ? int32_t{-1} : int32_t{0});
        const int32_t remaining = previous - static_cast<int32_t>(executing);
        if (remaining < 0) asc_atomic_max(lifecycle_error, int32_t{2});
        unstable[0] = remaining == 0 && release[request] == kPending ? 1U : 0U;
    }
    asc_syncthreads();
    const bool finalize = unstable[0] != 0;
    if (finalize) {
        if (lane == 0 && control != nullptr) control[ResidentDirectory::kState] = ResidentDirectory::kCold;
        for (uint64_t position = lane; position < static_cast<uint64_t>(layers) * capacity; position += blockDim.x) {
            const uint64_t bank_position =
                BankOffset(position / capacity, request, position % capacity, requests, capacity);
            bank_identity[bank_position] = -1;
            bank_allocated[bank_position] = false;
            bank_payload[bank_position] = false;
            bank_reusable[bank_position] = false;
        }
    }
    asc_threadfence();
    asc_syncthreads();
    if (lane == 0 && finalize) release[request] = kReleased;
    asc_threadfence();
}

}  // namespace ResidentLifecycle
#endif

#ifndef RESIDENT_LIFECYCLE_CPU_TEST
using namespace AscendC;

extern "C" __global__ __aicore__ void resident_prepare(GM_ADDR slots, GM_ADDR generations, GM_ADDR current_epoch,
                                                       GM_ADDR bank_identity, GM_ADDR bank_allocated,
                                                       GM_ADDR bank_payload, GM_ADDR bank_reusable, GM_ADDR generation,
                                                       GM_ADDR epoch, GM_ADDR planner_version, GM_ADDR release,
                                                       GM_ADDR blocked, GM_ADDR aggregate_inflight,
                                                       GM_ADDR lifecycle_error, uint32_t rows, uint32_t requests,
                                                       uint32_t capacity, uint32_t layers)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIV {
        TPipe pipe;
        TBuf<TPosition::VECCALC> scratch_buffer;
        pipe.InitBuffer(scratch_buffer, 4 * sizeof(int64_t));
        auto scratch = scratch_buffer.Get<int64_t>();
        for (uint32_t request = GetBlockIdx(); request < requests; request += GetBlockNum() * 2) {
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<ResidentLifecycle::Prepare>(
                dim3(256), (__gm__ const int64_t *)slots, (__gm__ const int64_t *)generations,
                (__gm__ const int64_t *)current_epoch, (__gm__ int64_t *)bank_identity, (__gm__ bool *)bank_allocated,
                (__gm__ bool *)bank_payload, (__gm__ bool *)bank_reusable, (__gm__ int64_t *)generation,
                (__gm__ int64_t *)epoch, (__gm__ int64_t *)planner_version, (__gm__ int8_t *)release,
                (__gm__ bool *)blocked, (__gm__ const int32_t *)aggregate_inflight, (__gm__ int32_t *)lifecycle_error,
                (__ubuf__ int64_t *)scratch.GetPhyAddr(), request, rows, requests, capacity, layers);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
        }
    }
#endif
}

extern "C" __global__ __aicore__ void resident_prepare_gather(GM_ADDR slots, GM_ADDR planner_version, GM_ADDR output,
                                                              uint32_t rows, uint32_t requests)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIV {
        asc_vf_call<ResidentLifecycle::PrepareGather>(dim3(256), (__gm__ const int64_t *)slots,
                                                      (__gm__ const int64_t *)planner_version, (__gm__ int64_t *)output,
                                                      rows, requests, GetBlockIdx() * ResidentLifecycle::kThreads,
                                                      GetBlockNum() * 2 * ResidentLifecycle::kThreads);
    }
#endif
}

extern "C" __global__ __aicore__ void resident_snapshot(GM_ADDR row_owners, GM_ADDR keys, GM_ADDR slots,
                                                        GM_ADDR cacheable, GM_ADDR blocked, GM_ADDR lease_owners,
                                                        GM_ADDR lease_keys, GM_ADDR lease_slots,
                                                        GM_ADDR lease_cacheable, uint32_t rows, uint32_t topk,
                                                        uint32_t requests, uint32_t capacity)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIV {
        TPipe pipe;
        TBuf<TPosition::VECCALC> scratch_buffer;
        pipe.InitBuffer(scratch_buffer, ResidentLifecycle::kThreads * sizeof(uint32_t));
        auto scratch = scratch_buffer.Get<uint32_t>();
        for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum() * 2) {
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<ResidentLifecycle::Snapshot>(
                dim3(256), (__gm__ const int64_t *)row_owners, (__gm__ const int64_t *)keys,
                (__gm__ const int64_t *)slots, (__gm__ const bool *)cacheable, (__gm__ const bool *)blocked,
                (__gm__ int64_t *)lease_owners, (__gm__ int64_t *)lease_keys, (__gm__ int64_t *)lease_slots,
                (__gm__ bool *)lease_cacheable, (__ubuf__ uint32_t *)scratch.GetPhyAddr(), row, topk, requests,
                capacity);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
        }
    }
#endif
}

extern "C" __global__ __aicore__ void resident_acquire(
    GM_ADDR row_owners, GM_ADDR bank_identity, GM_ADDR bank_allocated, GM_ADDR bank_payload, GM_ADDR bank_reusable,
    GM_ADDR generation, GM_ADDR epoch, GM_ADDR planner_version, GM_ADDR release, GM_ADDR blocked,
    GM_ADDR layer_inflight, GM_ADDR layer_serial, GM_ADDR aggregate_inflight, GM_ADDR lifecycle_error,
    GM_ADDR lease_active, GM_ADDR lease_generation, GM_ADDR lease_epoch, GM_ADDR lease_version, GM_ADDR lease_serial,
    GM_ADDR terminal, GM_ADDR lease_owners, GM_ADDR lease_keys, GM_ADDR lease_slots, GM_ADDR counts, uint32_t rows,
    uint32_t topk, uint32_t requests, uint32_t capacity, uint32_t layer)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIV {
        TPipe pipe;
        TBuf<TPosition::VECCALC> scratch_buffer;
        pipe.InitBuffer(scratch_buffer, capacity * sizeof(uint32_t));
        auto scratch = scratch_buffer.Get<uint32_t>();
        for (uint32_t request = GetBlockIdx(); request < requests; request += GetBlockNum() * 2) {
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<ResidentLifecycle::Acquire>(
                dim3(256), (__gm__ const int64_t *)row_owners, (__gm__ const int64_t *)bank_identity,
                (__gm__ bool *)bank_allocated, (__gm__ bool *)bank_payload, (__gm__ bool *)bank_reusable,
                (__gm__ const int64_t *)generation, (__gm__ const int64_t *)epoch,
                (__gm__ const int64_t *)planner_version, (__gm__ const int8_t *)release, (__gm__ const bool *)blocked,
                (__gm__ int32_t *)layer_inflight, (__gm__ int64_t *)layer_serial, (__gm__ int32_t *)aggregate_inflight,
                (__gm__ int32_t *)lifecycle_error, (__gm__ bool *)lease_active, (__gm__ int64_t *)lease_generation,
                (__gm__ int64_t *)lease_epoch, (__gm__ int64_t *)lease_version, (__gm__ int64_t *)lease_serial,
                (__gm__ bool *)terminal, (__gm__ const int64_t *)lease_owners, (__gm__ const int64_t *)lease_keys,
                (__gm__ const int64_t *)lease_slots, (__ubuf__ uint32_t *)scratch.GetPhyAddr(), request, rows, topk,
                requests, capacity, layer, (__gm__ const int32_t *)counts);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
        }
    }
#endif
}

__aicore__ inline void LaunchResidentComplete(
    GM_ADDR lease_active, GM_ADDR lease_generation, GM_ADDR lease_epoch, GM_ADDR lease_version, GM_ADDR lease_serial,
    GM_ADDR terminal, GM_ADDR lease_owners, GM_ADDR lease_keys, GM_ADDR lease_slots, GM_ADDR lease_cacheable,
    GM_ADDR bank_identity, GM_ADDR bank_allocated, GM_ADDR bank_payload, GM_ADDR bank_reusable, GM_ADDR generation,
    GM_ADDR epoch, GM_ADDR planner_version, GM_ADDR release, GM_ADDR blocked, GM_ADDR layer_inflight,
    GM_ADDR layer_serial, GM_ADDR aggregate_inflight, GM_ADDR success, GM_ADDR current_epoch, GM_ADDR lifecycle_error,
    GM_ADDR counts, uint32_t rows, uint32_t topk, uint32_t requests, uint32_t capacity, uint32_t layers, uint32_t layer,
    uint32_t check_epoch, bool unique_union, GM_ADDR directory_entries = nullptr, GM_ADDR directory_control = nullptr,
    uint32_t directory_width = 0)
{
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIV {
        TPipe pipe;
        TBuf<TPosition::VECCALC> unstable_buffer;
        pipe.InitBuffer(unstable_buffer, 2 * capacity * sizeof(uint32_t));
        auto unstable = unstable_buffer.Get<uint32_t>();
        for (uint32_t request = GetBlockIdx(); request < requests; request += GetBlockNum() * 2) {
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<ResidentLifecycle::Complete>(
                dim3(256), (__gm__ const bool *)lease_active, (__gm__ const int64_t *)lease_generation,
                (__gm__ const int64_t *)lease_epoch, (__gm__ const int64_t *)lease_version,
                (__gm__ const int64_t *)lease_serial, (__gm__ bool *)terminal, (__gm__ const int64_t *)lease_owners,
                (__gm__ const int64_t *)lease_keys, (__gm__ const int64_t *)lease_slots,
                (__gm__ const bool *)lease_cacheable, (__gm__ int64_t *)bank_identity, (__gm__ bool *)bank_allocated,
                (__gm__ bool *)bank_payload, (__gm__ bool *)bank_reusable, (__gm__ const int64_t *)generation,
                (__gm__ const int64_t *)epoch, (__gm__ const int64_t *)planner_version, (__gm__ int8_t *)release,
                (__gm__ const bool *)blocked, (__gm__ int32_t *)layer_inflight, (__gm__ const int64_t *)layer_serial,
                (__gm__ int32_t *)aggregate_inflight, (__gm__ const bool *)success,
                (__gm__ const int64_t *)current_epoch, (__gm__ int32_t *)lifecycle_error,
                (__ubuf__ uint32_t *)unstable.GetPhyAddr(), request, rows, topk, requests, capacity, layers, layer,
                check_epoch, (__gm__ const int32_t *)counts, unique_union, (__gm__ int32_t *)directory_entries,
                (__gm__ int64_t *)directory_control, directory_width);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
        }
    }
#endif
}

extern "C" __global__ __aicore__ void resident_complete(
    GM_ADDR active, GM_ADDR generation, GM_ADDR epoch, GM_ADDR version, GM_ADDR serial, GM_ADDR terminal,
    GM_ADDR owners, GM_ADDR keys, GM_ADDR slots, GM_ADDR cacheable, GM_ADDR identity, GM_ADDR allocated,
    GM_ADDR payload, GM_ADDR reusable, GM_ADDR currentGeneration, GM_ADDR currentEpoch, GM_ADDR currentVersion,
    GM_ADDR release, GM_ADDR blocked, GM_ADDR inflight, GM_ADDR currentSerial, GM_ADDR aggregate, GM_ADDR success,
    GM_ADDR checkedEpoch, GM_ADDR error, GM_ADDR counts, uint32_t rows, uint32_t topk, uint32_t requests,
    uint32_t capacity, uint32_t layers, uint32_t layer, uint32_t checkEpoch)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    LaunchResidentComplete(active, generation, epoch, version, serial, terminal, owners, keys, slots, cacheable,
                           identity, allocated, payload, reusable, currentGeneration, currentEpoch, currentVersion,
                           release, blocked, inflight, currentSerial, aggregate, success, checkedEpoch, error, counts,
                           rows, topk, requests, capacity, layers, layer, checkEpoch, false);
}

#include "shared_execution_adapter_entry.h"
#include "resident_union_entry.h"
#endif
