#pragma once

#if __CCE_AICORE__ == 310
namespace {
namespace FsaPlannerFused {
__simt_vf__ __launch_bounds__(256) void GatherVersions(__gm__ const int64_t *preparedOwners,
                                                       __gm__ const int64_t *ownerVersions,
                                                       __gm__ int64_t *batchVersions, uint32_t B, uint32_t Q,
                                                       uint32_t first, uint32_t stride,
                                                       __gm__ bool *leaseActive = nullptr,
                                                       __gm__ bool *leaseTerminal = nullptr)
{
    // These are this invocation's lease snapshots, never resident lifecycle
    // flags. Acquire writes only accepted owners, so reset all Q entries here,
    // including owner zero/idle owners. The existing common barrier precedes
    // every Acquire; no late clear can erase a newly acquired lease.
    if (leaseActive != nullptr && leaseTerminal != nullptr) {
        for (uint32_t owner = first + threadIdx.x; owner < Q; owner += stride) {
            leaseActive[owner] = false;
            leaseTerminal[owner] = false;
        }
    }
    for (uint32_t batch = first + threadIdx.x; batch < B; batch += stride) {
        // Unlike Prepare/Acquire, this consumer may run on a different AIV
        // from the request's Generate. SyncAll orders producers but does not
        // invalidate a SIMT L1 line populated during this AIV's own Generate.
        // Read both cross-core inputs through the public non-cacheable load.
        const int64_t owner = asc_ldcg(const_cast<__gm__ int64_t *>(preparedOwners + batch));
        const uint32_t safe = owner < 0 ? 0 : (owner >= Q ? Q - 1 : static_cast<uint32_t>(owner));
        batchVersions[batch] = asc_ldcg(const_cast<__gm__ int64_t *>(ownerVersions + safe));
    }
    asc_threadfence();
    asc_syncthreads();
    if (leaseActive != nullptr && leaseTerminal != nullptr) {
        // Acquire runs on the request's AIV, which need not be the AIV that
        // cleared its owner byte. Publish and discard the reset cache lines
        // before the common barrier: a later dirty-line eviction must not
        // overwrite another AIV's newly acquired active bit.
        asc_dcci_entire(static_cast<__gm__ void *>(leaseActive));
    }
    asc_syncthreads();
}
}  // namespace FsaPlannerFused
}  // namespace
#endif

// Independent entry: the legacy execution entry's arguments retain their
// order, followed by raw-input geometry, two [B] int64 outputs, and the
// independent unfiltered int32 rawSelection[T,K] output at the end.
// Host must qualify the mixed-core SyncAll launch (1..min(8, platform AICs)),
// validate all geometry/spans/aliases, and keep source/length/output addresses
// stable through capture. realRows is a capture-fixed scalar in this ABI.
extern "C" __global__ __aicore__ void external_plan_prepare_fused(
    GM_ADDR keys, GM_ADDR ends, GM_ADDR owners, GM_ADDR stable, GM_ADDR logical, GM_ADDR lengths, GM_ADDR identity,
    GM_ADDR allocated, GM_ADDR payload, GM_ADDR reusable, GM_ADDR inflight, GM_ADDR blocked, GM_ADDR release,
    GM_ADDR error, GM_ADDR rowSlots, GM_ADDR rowMiss, GM_ADDR rowWriter, GM_ADDR rowCache, GM_ADDR rowOwners,
    GM_ADDR rowRequests, GM_ADDR rowUnion, GM_ADDR unionKeys, GM_ADDR unionSlots, GM_ADDR unionOwners,
    GM_ADDR unionMiss, GM_ADDR unionCache, GM_ADDR counts, GM_ADDR overflow, GM_ADDR victims, GM_ADDR ready,
    GM_ADDR status, GM_ADDR completion, GM_ADDR counters, GM_ADDR safe, GM_ADDR membership, GM_ADDR selectionTable,
    GM_ADDR selectionStatus, uint32_t B, uint32_t T, uint32_t K, uint32_t W, uint32_t C, uint32_t Q, uint32_t R,
    uint32_t S, int64_t hostTokens, GM_ADDR generation, GM_ADDR mappingEpoch, GM_ADDR plannerVersion,
    GM_ADDR physicalSnapshot, GM_ADDR rowUnionCache, GM_ADDR unionKeysCache, GM_ADDR unionOwnersCache,
    GM_ADDR unionCountCache, GM_ADDR header, GM_ADDR stats, int64_t namespaceTag, GM_ADDR table, uint32_t columns,
    GM_ADDR leaseGenerationInput, GM_ADDR leaseEpochInput, GM_ADDR leaseVersionInput, GM_ADDR leaseReleaseInput,
    GM_ADDR leaseBlockedInput, GM_ADDR leaseInflightInput, GM_ADDR leaseSerialInput, GM_ADDR leaseAggregateInput,
    GM_ADDR leaseActive, GM_ADDR leaseGeneration, GM_ADDR leaseEpoch, GM_ADDR leaseVersion, GM_ADDR leaseSerial,
    GM_ADDR leaseTerminal, GM_ADDR leaseOwners, GM_ADDR leaseKeys, GM_ADDR leaseSlots, GM_ADDR leaseCacheable,
    GM_ADDR leaseCounts, GM_ADDR expected, GM_ADDR nativeOwners, GM_ADDR nativeRows, GM_ADDR nativeLogical,
    GM_ADDR nativeUnion, int64_t layerId, GM_ADDR directoryEntries, GM_ADDR directoryControl, uint32_t directoryWidth,
    GM_ADDR sourceTopk, GM_ADDR sourceTable, GM_ADDR sourcePositions, GM_ADDR sourceGenerations, GM_ADDR sourceEpoch,
    GM_ADDR fullIdentity, GM_ADDR fullAllocated, GM_ADDR fullPayload, GM_ADDR fullReusable, uint32_t positionBytes,
    uint32_t mutableTail, uint32_t layers, int64_t tableStride, int64_t columnStride, GM_ADDR sourceQueryLengths,
    GM_ADDR preparedOwners, GM_ADDR gatheredVersions, uint32_t inputFormat, uint32_t poolSize, uint32_t sourceColumns,
    uint32_t realRows, int64_t sourceRowStride, int64_t sourceColumnStride, int64_t queryLengthStride,
    uint32_t shortSequenceThreshold, GM_ADDR rawSelection)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    ProducerLeaseArguments lease{leaseGenerationInput,
                                 leaseEpochInput,
                                 leaseVersionInput,
                                 leaseReleaseInput,
                                 leaseBlockedInput,
                                 leaseInflightInput,
                                 leaseSerialInput,
                                 leaseAggregateInput,
                                 leaseActive,
                                 leaseGeneration,
                                 leaseEpoch,
                                 leaseVersion,
                                 leaseSerial,
                                 leaseTerminal,
                                 leaseOwners,
                                 leaseKeys,
                                 leaseSlots,
                                 leaseCacheable,
                                 leaseCounts,
                                 expected,
                                 nativeOwners,
                                 nativeRows,
                                 nativeLogical,
                                 nativeUnion,
                                 layerId};

    const bool closed = lease.nativeLogical == nullptr && lease.nativeUnion == nullptr;

    // Metadata owns only 1 KiB UB; the VF finishes before Reset releases it.
    // Each metadata executor expands its source once, writes the unfiltered
    // selection, and reuses that value for metadata. Identity adoption runs once.
    if ASCEND_IS_AIV {
        TPipe pipe;
        TBuf<TPosition::VECCALC> scratchBuffer;
        pipe.InitBuffer(scratchBuffer, 256 * 4);
        auto scratch = scratchBuffer.Get<int64_t>();
        for (uint32_t b = GetBlockIdx(); b < B; b += GetBlockNum() * 2) {
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<FsaBuiltinMetadata::Generate>(
                dim3(256), (__gm__ const int32_t *)sourceTopk, (__gm__ const int32_t *)sourceTable, tableStride,
                columnStride, (__gm__ const void *)sourcePositions, positionBytes,
                (__gm__ const int64_t *)sourceGenerations, (__gm__ const int64_t *)sourceEpoch,
                (__gm__ const int32_t *)ends, (__gm__ const int64_t *)owners, (__gm__ const int32_t *)lengths,
                (__gm__ int32_t *)logical, (__gm__ int64_t *)keys, (__gm__ bool *)stable, (__gm__ int32_t *)table,
                (__gm__ int64_t *)fullIdentity, (__gm__ bool *)fullAllocated, (__gm__ bool *)fullPayload,
                (__gm__ bool *)fullReusable, (__gm__ int64_t *)leaseGenerationInput, (__gm__ int64_t *)leaseEpochInput,
                (__gm__ int64_t *)leaseVersionInput, (__gm__ int8_t *)leaseReleaseInput,
                (__gm__ bool *)leaseBlockedInput, (__gm__ const int32_t *)leaseAggregateInput, (__gm__ int32_t *)error,
                (__ubuf__ int64_t *)scratch.GetPhyAddr(), b, B, T, K, Q, C, layers, columns, R, hostTokens, mutableTail,
                true, (__gm__ const int32_t *)sourceQueryLengths, inputFormat, poolSize, sourceColumns, realRows,
                sourceRowStride, sourceColumnStride, queryLengthStride, shortSequenceThreshold,
                (__gm__ int64_t *)preparedOwners, (__gm__ int32_t *)rawSelection);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
        }
        pipe.Reset();
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();

    // This [B] snapshot preserves the old prepare result. The planner and
    // lease below still consume the original owner-indexed [Q] version array.
    if ASCEND_IS_AIV {
        SetFlag<HardEvent::S_V>(EVENT_ID7);
        WaitFlag<HardEvent::S_V>(EVENT_ID7);
        asc_vf_call<FsaPlannerFused::GatherVersions>(
            dim3(256), (__gm__ const int64_t *)preparedOwners, (__gm__ const int64_t *)leaseVersionInput,
            (__gm__ int64_t *)gatheredVersions, B, Q, GetBlockIdx() * 256, GetBlockNum() * 2 * 256,
            (__gm__ bool *)leaseActive, (__gm__ bool *)leaseTerminal);
        SetFlag<HardEvent::V_S>(EVENT_ID7);
        WaitFlag<HardEvent::V_S>(EVENT_ID7);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();

    // The phase loop has exactly two iterations on every AIC/AIV, including
    // those with no request. The common barrier is outside request loops.
    // Each LaunchPlannerPrepare invocation has its own TPipe lifetime; peak
    // scratch is the original 2*W*4 + protectedWords*4 + 256*4, not their sum.
    for (uint32_t phase = 1; phase <= 2; ++phase) {
        if (closed) {
            LaunchPlannerPrepare<false>(
                keys, ends, owners, stable, logical, lengths, identity, allocated, payload, reusable, inflight, blocked,
                release, error, rowSlots, rowMiss, rowWriter, rowCache, rowOwners, rowRequests, rowUnion, unionKeys,
                unionSlots, unionOwners, unionMiss, unionCache, counts, overflow, victims, ready, status, completion,
                counters, safe, membership, selectionTable, selectionStatus, B, T, K, W, C, Q, R, S, hostTokens,
                generation, mappingEpoch, plannerVersion, physicalSnapshot, rowUnionCache, unionKeysCache,
                unionOwnersCache, unionCountCache, header, stats, namespaceTag, table, columns, &lease,
                directoryEntries, directoryControl, directoryWidth, nullptr, nullptr, true, phase,
                inputFormat == static_cast<uint32_t>(FsaPlannerInput::Format::Pooled) && poolSize == 4 &&
                    sourceColumns == 512);
        } else {
            LaunchPlannerPrepare<true>(
                keys, ends, owners, stable, logical, lengths, identity, allocated, payload, reusable, inflight, blocked,
                release, error, rowSlots, rowMiss, rowWriter, rowCache, rowOwners, rowRequests, rowUnion, unionKeys,
                unionSlots, unionOwners, unionMiss, unionCache, counts, overflow, victims, ready, status, completion,
                counters, safe, membership, selectionTable, selectionStatus, B, T, K, W, C, Q, R, S, hostTokens,
                generation, mappingEpoch, plannerVersion, physicalSnapshot, rowUnionCache, unionKeysCache,
                unionOwnersCache, unionCountCache, header, stats, namespaceTag, table, columns, &lease,
                directoryEntries, directoryControl, directoryWidth, nullptr, nullptr, true, phase,
                inputFormat == static_cast<uint32_t>(FsaPlannerInput::Format::Pooled) && poolSize == 4 &&
                    sourceColumns == 512);
        }
        PipeBarrier<PIPE_ALL>();
        if (phase == 1) {
            SyncAll<false>();
        }
    }
#endif
}
