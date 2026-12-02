#include "control_runtime.h"
#include "resident_lifecycle_device.h"
#include "resident_union_kernel.h"
#include "shared_execution_adapter_kernel.h"

#ifndef RESIDENT_LIFECYCLE_CPU_TEST
using namespace AscendC;

extern "C" __global__ __aicore__ void resident_prepare(
    GM_ADDR slots, GM_ADDR generations, GM_ADDR current_epoch,
    GM_ADDR bank_identity, GM_ADDR bank_allocated, GM_ADDR bank_payload,
    GM_ADDR bank_reusable, GM_ADDR generation, GM_ADDR epoch, GM_ADDR planner_version,
    GM_ADDR release, GM_ADDR blocked, GM_ADDR aggregate_inflight, GM_ADDR lifecycle_error,
    uint32_t rows, uint32_t requests, uint32_t capacity, uint32_t layers) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FsaA3Control::Invocation a3Invocation(slots);
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
    if (FsaA3Control::IsExecutor()) {
        TPipe pipe;
        TBuf<TPosition::VECCALC> scratch_buffer;
        pipe.InitBuffer(scratch_buffer, 4 * sizeof(int64_t));
        auto scratch = scratch_buffer.Get<int64_t>();
        for (uint32_t request = 0; request < requests; request += 1U) {
            FsaA3Control::Fence();
            ResidentLifecycle::Prepare(
                (__gm__ const int64_t *)slots, (__gm__ const int64_t *)generations,
                (__gm__ const int64_t *)current_epoch, (__gm__ int64_t *)bank_identity,
                (__gm__ bool *)bank_allocated, (__gm__ bool *)bank_payload,
                (__gm__ bool *)bank_reusable, (__gm__ int64_t *)generation,
                (__gm__ int64_t *)epoch, (__gm__ int64_t *)planner_version,
                (__gm__ int8_t *)release, (__gm__ bool *)blocked,
                (__gm__ const int32_t *)aggregate_inflight, (__gm__ int32_t *)lifecycle_error,
                (__ubuf__ int64_t *)scratch.GetPhyAddr(), request, rows, requests, capacity, layers);
            FsaA3Control::Fence();
        }
    }
#endif
}

extern "C" __global__ __aicore__ void resident_prepare_gather(
    GM_ADDR slots, GM_ADDR planner_version, GM_ADDR output, uint32_t rows, uint32_t requests) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FsaA3Control::Invocation a3Invocation(slots);
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
    if (FsaA3Control::IsExecutor()) {
        ResidentLifecycle::PrepareGather(
            (__gm__ const int64_t *)slots, (__gm__ const int64_t *)planner_version,
            (__gm__ int64_t *)output, rows, requests, 0U,
            1U);
    }
#endif
}

extern "C" __global__ __aicore__ void resident_snapshot(
    GM_ADDR row_owners, GM_ADDR keys, GM_ADDR slots, GM_ADDR cacheable,
    GM_ADDR blocked, GM_ADDR lease_owners, GM_ADDR lease_keys,
    GM_ADDR lease_slots, GM_ADDR lease_cacheable, uint32_t rows,
    uint32_t topk, uint32_t requests, uint32_t capacity) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FsaA3Control::Invocation a3Invocation(row_owners);
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
    if (FsaA3Control::IsExecutor()) {
        TPipe pipe;
        TBuf<TPosition::VECCALC> scratch_buffer;
        pipe.InitBuffer(scratch_buffer, 256 * sizeof(uint32_t));
        auto scratch = scratch_buffer.Get<uint32_t>();
        for (uint32_t row = 0; row < rows; row += 1U) {
            FsaA3Control::Fence();
            ResidentLifecycle::Snapshot(
                (__gm__ const int64_t *)row_owners, (__gm__ const int64_t *)keys,
                (__gm__ const int64_t *)slots, (__gm__ const bool *)cacheable,
                (__gm__ const bool *)blocked, (__gm__ int64_t *)lease_owners,
                (__gm__ int64_t *)lease_keys, (__gm__ int64_t *)lease_slots,
                (__gm__ bool *)lease_cacheable, (__ubuf__ uint32_t *)scratch.GetPhyAddr(),
                row, topk, requests, capacity);
            FsaA3Control::Fence();
        }
    }
#endif
}

extern "C" __global__ __aicore__ void resident_acquire(
    GM_ADDR row_owners, GM_ADDR bank_identity, GM_ADDR bank_allocated,
    GM_ADDR bank_payload, GM_ADDR bank_reusable, GM_ADDR generation,
    GM_ADDR epoch, GM_ADDR planner_version, GM_ADDR release, GM_ADDR blocked,
    GM_ADDR layer_inflight, GM_ADDR layer_serial, GM_ADDR aggregate_inflight,
    GM_ADDR lifecycle_error, GM_ADDR lease_active, GM_ADDR lease_generation,
    GM_ADDR lease_epoch, GM_ADDR lease_version, GM_ADDR lease_serial,
    GM_ADDR terminal, GM_ADDR lease_owners, GM_ADDR lease_keys, GM_ADDR lease_slots, GM_ADDR counts,
    uint32_t rows, uint32_t topk, uint32_t requests, uint32_t capacity, uint32_t layer) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FsaA3Control::Invocation a3Invocation(row_owners);
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
    if (FsaA3Control::IsExecutor()) {
        TPipe pipe;
        TBuf<TPosition::VECCALC> scratch_buffer;
        pipe.InitBuffer(scratch_buffer, capacity * sizeof(uint32_t));
        auto scratch = scratch_buffer.Get<uint32_t>();
        for (uint32_t request = 0; request < requests; request += 1U) {
            FsaA3Control::Fence();
            ResidentLifecycle::Acquire(
                (__gm__ const int64_t *)row_owners, (__gm__ const int64_t *)bank_identity,
                (__gm__ bool *)bank_allocated, (__gm__ bool *)bank_payload,
                (__gm__ bool *)bank_reusable, (__gm__ const int64_t *)generation,
                (__gm__ const int64_t *)epoch, (__gm__ const int64_t *)planner_version,
                (__gm__ const int8_t *)release, (__gm__ const bool *)blocked,
                (__gm__ int32_t *)layer_inflight, (__gm__ int64_t *)layer_serial,
                (__gm__ int32_t *)aggregate_inflight, (__gm__ int32_t *)lifecycle_error,
                (__gm__ bool *)lease_active, (__gm__ int64_t *)lease_generation,
                (__gm__ int64_t *)lease_epoch, (__gm__ int64_t *)lease_version,
                (__gm__ int64_t *)lease_serial, (__gm__ bool *)terminal,
                (__gm__ const int64_t *)lease_owners, (__gm__ const int64_t *)lease_keys,
                (__gm__ const int64_t *)lease_slots, (__ubuf__ uint32_t *)scratch.GetPhyAddr(),
                request, rows, topk, requests, capacity, layer, (__gm__ const int32_t *)counts);
            FsaA3Control::Fence();
        }
    }
#endif
}

__aicore__ inline void LaunchResidentComplete(
    GM_ADDR lease_active, GM_ADDR lease_generation, GM_ADDR lease_epoch,
    GM_ADDR lease_version, GM_ADDR lease_serial, GM_ADDR terminal,
    GM_ADDR lease_owners, GM_ADDR lease_keys, GM_ADDR lease_slots, GM_ADDR lease_cacheable,
    GM_ADDR bank_identity, GM_ADDR bank_allocated, GM_ADDR bank_payload, GM_ADDR bank_reusable,
    GM_ADDR generation, GM_ADDR epoch, GM_ADDR planner_version, GM_ADDR release,
    GM_ADDR blocked, GM_ADDR layer_inflight, GM_ADDR layer_serial, GM_ADDR aggregate_inflight,
    GM_ADDR success, GM_ADDR current_epoch, GM_ADDR lifecycle_error, GM_ADDR counts,
    uint32_t rows, uint32_t topk, uint32_t requests, uint32_t capacity,
    uint32_t layers, uint32_t layer, uint32_t check_epoch, bool unique_union,
    GM_ADDR directory_entries = nullptr, GM_ADDR directory_control = nullptr,
    uint32_t directory_width = 0) {
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
    if (FsaA3Control::IsExecutor()) {
        TPipe pipe;
        TBuf<TPosition::VECCALC> unstable_buffer;
        pipe.InitBuffer(unstable_buffer, 2 * capacity * sizeof(uint32_t));
        auto unstable = unstable_buffer.Get<uint32_t>();
        for (uint32_t request = 0; request < requests; request += 1U) {
            FsaA3Control::Fence();
            ResidentLifecycle::Complete(
                (__gm__ const bool *)lease_active, (__gm__ const int64_t *)lease_generation,
                (__gm__ const int64_t *)lease_epoch, (__gm__ const int64_t *)lease_version,
                (__gm__ const int64_t *)lease_serial, (__gm__ bool *)terminal,
                (__gm__ const int64_t *)lease_owners, (__gm__ const int64_t *)lease_keys,
                (__gm__ const int64_t *)lease_slots, (__gm__ const bool *)lease_cacheable,
                (__gm__ int64_t *)bank_identity, (__gm__ bool *)bank_allocated,
                (__gm__ bool *)bank_payload, (__gm__ bool *)bank_reusable,
                (__gm__ const int64_t *)generation, (__gm__ const int64_t *)epoch,
                (__gm__ const int64_t *)planner_version, (__gm__ int8_t *)release,
                (__gm__ const bool *)blocked, (__gm__ int32_t *)layer_inflight,
                (__gm__ const int64_t *)layer_serial, (__gm__ int32_t *)aggregate_inflight,
                (__gm__ const bool *)success, (__gm__ const int64_t *)current_epoch,
                (__gm__ int32_t *)lifecycle_error, (__ubuf__ uint32_t *)unstable.GetPhyAddr(),
                request, rows, topk, requests, capacity, layers, layer, check_epoch,
                (__gm__ const int32_t *)counts, unique_union,
                (__gm__ int32_t *)directory_entries, (__gm__ int64_t *)directory_control, directory_width);
            FsaA3Control::Fence();
        }
    }
#endif
}

extern "C" __global__ __aicore__ void resident_complete(
    GM_ADDR active, GM_ADDR generation, GM_ADDR epoch, GM_ADDR version, GM_ADDR serial,
    GM_ADDR terminal, GM_ADDR owners, GM_ADDR keys, GM_ADDR slots, GM_ADDR cacheable,
    GM_ADDR identity, GM_ADDR allocated, GM_ADDR payload, GM_ADDR reusable,
    GM_ADDR currentGeneration, GM_ADDR currentEpoch, GM_ADDR currentVersion, GM_ADDR release,
    GM_ADDR blocked, GM_ADDR inflight, GM_ADDR currentSerial, GM_ADDR aggregate,
    GM_ADDR success, GM_ADDR checkedEpoch, GM_ADDR error, GM_ADDR counts,
    uint32_t rows, uint32_t topk, uint32_t requests, uint32_t capacity,
    uint32_t layers, uint32_t layer, uint32_t checkEpoch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FsaA3Control::Invocation a3Invocation(active);
    LaunchResidentComplete(active, generation, epoch, version, serial, terminal, owners,
        keys, slots, cacheable, identity, allocated, payload, reusable, currentGeneration,
        currentEpoch, currentVersion, release, blocked, inflight, currentSerial, aggregate,
        success, checkedEpoch, error, counts, rows, topk, requests, capacity, layers, layer,
        checkEpoch, false);
}

#include "shared_execution_adapter_entry.h"
#include "resident_union_entry.h"
#endif
