#include "control_runtime.h"
#pragma once
#include "resident_lifecycle_device.h"

using namespace AscendC;

namespace ResidentPublication {
// Caller owns pipe lifetime and all inter-stage drains, barriers, and resets.
__aicore__ inline void Run(TPipe &pipe,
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
    FsaA3Control::Invocation a3Invocation(lifecycle_error);
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
    if (FsaA3Control::IsExecutor()) {
        TBuf<TPosition::VECCALC> unstable_buffer, publication_buffer;
        pipe.InitBuffer(unstable_buffer, 2 * capacity * sizeof(uint32_t));
        auto unstable = unstable_buffer.Get<uint32_t>();
        pipe.InitBuffer(publication_buffer, ResidentLifecycle::kPublicationTileBytes);
        ResidentLifecycle::PublicationTile publication(publication_buffer.Get<uint8_t>());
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
                (__gm__ int32_t *)directory_entries, (__gm__ int64_t *)directory_control,
                directory_width, &publication);
            FsaA3Control::Fence();
        }
    }
#endif
}
} // namespace ResidentPublication
