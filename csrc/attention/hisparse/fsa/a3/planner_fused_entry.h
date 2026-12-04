#include "control_runtime.h"
#pragma once
#include "metadata_dma.h"
#include "directory_dma.h"
#include "lease_data.h"

#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
namespace {
namespace FsaPlannerFused {
__aicore__ inline void GatherVersions(
    __gm__ const int64_t *preparedOwners, __gm__ const int64_t *ownerVersions,
    __gm__ int64_t *batchVersions, uint32_t B, uint32_t Q,
    uint32_t first, uint32_t stride,
    __gm__ bool *leaseActive = nullptr, __gm__ bool *leaseTerminal = nullptr) {
    // These are this invocation's lease snapshots, never resident lifecycle
    // flags. Acquire writes only accepted owners, so reset all Q entries here,
    // including owner zero/idle owners. The existing common barrier precedes
    // every Acquire; no late clear can erase a newly acquired lease.
    if (leaseActive != nullptr && leaseTerminal != nullptr) {
        for (uint32_t owner = first + 0U; owner < Q; owner += stride) {
            leaseActive[owner] = false;
            leaseTerminal[owner] = false;
        }
    }
    for (uint32_t batch = first + 0U; batch < B; batch += stride) {
        const int64_t owner = preparedOwners[batch];
        const uint32_t safe = owner < 0 ? 0 :
            (owner >= Q ? Q - 1 : static_cast<uint32_t>(owner));
        batchVersions[batch] = ownerVersions[safe];
    }
    FsaA3Control::Fence();
    FsaA3Control::Fence();
    if (leaseActive != nullptr && leaseTerminal != nullptr) {
        FsaA3Control::Flush(static_cast<__gm__ void *>(leaseActive));
    }
    FsaA3Control::Fence();
}
}
}
#endif

extern "C" __global__ __aicore__ void external_plan_prepare_fused(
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
    GM_ADDR stats, int64_t namespaceTag, GM_ADDR table, uint32_t columns,
    GM_ADDR leaseGenerationInput, GM_ADDR leaseEpochInput, GM_ADDR leaseVersionInput,
    GM_ADDR leaseReleaseInput, GM_ADDR leaseBlockedInput, GM_ADDR leaseInflightInput,
    GM_ADDR leaseSerialInput, GM_ADDR leaseAggregateInput,
    GM_ADDR leaseActive, GM_ADDR leaseGeneration, GM_ADDR leaseEpoch, GM_ADDR leaseVersion,
    GM_ADDR leaseSerial, GM_ADDR leaseTerminal, GM_ADDR leaseOwners, GM_ADDR leaseKeys,
    GM_ADDR leaseSlots, GM_ADDR leaseCacheable, GM_ADDR leaseCounts,
    GM_ADDR expected, GM_ADDR nativeOwners, GM_ADDR nativeRows,
    GM_ADDR nativeLogical, GM_ADDR nativeUnion, int64_t layerId,
    GM_ADDR directoryEntries, GM_ADDR directoryControl, uint32_t directoryWidth,
    GM_ADDR sourceTopk, GM_ADDR sourceTable, GM_ADDR sourcePositions,
    GM_ADDR sourceGenerations, GM_ADDR sourceEpoch,
    GM_ADDR fullIdentity, GM_ADDR fullAllocated, GM_ADDR fullPayload, GM_ADDR fullReusable,
    uint32_t positionBytes, uint32_t mutableTail, uint32_t layers,
    int64_t tableStride, int64_t columnStride,
    GM_ADDR sourceQueryLengths, GM_ADDR preparedOwners, GM_ADDR gatheredVersions,
    uint32_t inputFormat, uint32_t poolSize, uint32_t sourceColumns, uint32_t realRows,
    int64_t sourceRowStride, int64_t sourceColumnStride, int64_t queryLengthStride,
    uint32_t shortSequenceThreshold, GM_ADDR rawSelection) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FsaA3Control::Invocation a3Invocation(keys);
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
    ProducerLeaseArguments lease{leaseGenerationInput, leaseEpochInput, leaseVersionInput,
        leaseReleaseInput, leaseBlockedInput, leaseInflightInput, leaseSerialInput, leaseAggregateInput,
        leaseActive, leaseGeneration, leaseEpoch, leaseVersion, leaseSerial,
        leaseTerminal, leaseOwners, leaseKeys, leaseSlots, leaseCacheable, leaseCounts,
        expected, nativeOwners, nativeRows, nativeLogical, nativeUnion, layerId};

    auto prepared = reinterpret_cast<__gm__ int32_t *>(membership) + 3072;
    const bool groupedKPool4 = K == 2051 &&
        (inputFormat == static_cast<uint32_t>(FsaPlannerInput::Format::Token) ||
            (inputFormat == static_cast<uint32_t>(FsaPlannerInput::Format::Pooled) &&
                poolSize == 4 && sourceColumns == 512));

    // Each metadata executor expands its source once, writes the unfiltered
    // selection, and reuses that value for metadata. Identity adoption runs once.
    if (FsaA3Control::IsExecutor()) {
        TPipe pipe;
        TBuf<TPosition::VECCALC> scratchBuffer, tableBuffer, rowBuffer;
        pipe.InitBuffer(scratchBuffer, 256 * 4);
        pipe.InitBuffer(tableBuffer, FsaA3Metadata::Transfer::kTableColumns * sizeof(int32_t));
        pipe.InitBuffer(rowBuffer, FsaA3Metadata::Transfer::kColumns * 25);
        auto scratch = scratchBuffer.Get<int64_t>();
        const auto row = rowBuffer.Get<uint8_t>();
        constexpr auto rowColumns = FsaA3Metadata::Transfer::kColumns;
        FsaA3Metadata::Transfer transfer{tableBuffer.Get<int32_t>(),
            row.ReinterpretCast<int32_t>(), row.ReinterpretCast<int32_t>()[rowColumns],
            row.ReinterpretCast<int32_t>()[2 * rowColumns], row.ReinterpretCast<int64_t>()[2 * rowColumns],
            row[24 * rowColumns]};
        transfer.deferred = (__gm__ int64_t *)gatheredVersions;
        transfer.defer = true;
        transfer.deferNormalization = B > 1;
        for (uint32_t b = 0; b < B; b += 1U) {
            transfer.deferred[b] = 0;
            FsaA3Control::Fence();
            FsaBuiltinMetadata::Generate(
                (__gm__ const int32_t *)sourceTopk, (__gm__ const int32_t *)sourceTable,
                tableStride, columnStride, (__gm__ const void *)sourcePositions, positionBytes,
                (__gm__ const int64_t *)sourceGenerations, (__gm__ const int64_t *)sourceEpoch,
                (__gm__ const int32_t *)ends, (__gm__ const int64_t *)owners,
                (__gm__ const int32_t *)lengths, (__gm__ int32_t *)logical,
                (__gm__ int64_t *)keys, (__gm__ bool *)stable, (__gm__ int32_t *)table,
                (__gm__ int64_t *)fullIdentity, (__gm__ bool *)fullAllocated,
                (__gm__ bool *)fullPayload, (__gm__ bool *)fullReusable,
                (__gm__ int64_t *)leaseGenerationInput, (__gm__ int64_t *)leaseEpochInput,
                (__gm__ int64_t *)leaseVersionInput, (__gm__ int8_t *)leaseReleaseInput,
                (__gm__ bool *)leaseBlockedInput, (__gm__ const int32_t *)leaseAggregateInput,
                (__gm__ int32_t *)error, (__ubuf__ int64_t *)scratch.GetPhyAddr(),
                b, B, T, K, Q, C, layers, columns, R, hostTokens, mutableTail,
                true, (__gm__ const int32_t *)sourceQueryLengths, inputFormat, poolSize,
                sourceColumns, realRows, sourceRowStride, sourceColumnStride,
                queryLengthStride, shortSequenceThreshold, (__gm__ int64_t *)preparedOwners,
                (__gm__ int32_t *)rawSelection, &transfer);
            FsaA3Control::Fence();
        }
        pipe.Reset();
        FsaA3Control::Flush(gatheredVersions);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
    if ASCEND_IS_AIV {
        if (!FsaA3Control::IsExecutor()) FsaA3Control::Flush(keys);
        TPipe pipe;
        TBuf<TPosition::VECCALC> tableBuffer, rowBuffer;
        pipe.InitBuffer(tableBuffer, FsaA3Metadata::Transfer::kTableColumns * sizeof(int32_t));
        pipe.InitBuffer(rowBuffer, FsaA3Metadata::Transfer::kColumns * 25);
        const auto row = rowBuffer.Get<uint8_t>();
        constexpr auto rowColumns = FsaA3Metadata::Transfer::kColumns;
        FsaA3Metadata::Transfer transfer{tableBuffer.Get<int32_t>(),
            row.ReinterpretCast<int32_t>(), row.ReinterpretCast<int32_t>()[rowColumns],
            row.ReinterpretCast<int32_t>()[2 * rowColumns], row.ReinterpretCast<int64_t>()[2 * rowColumns],
            row[24 * rowColumns]};
        const FsaPlannerInput::Geometry input{
            static_cast<FsaPlannerInput::Format>(inputFormat), poolSize,
            sourceColumns, realRows, T, sourceRowStride, sourceColumnStride, queryLengthStride};
        const auto deferred = (__gm__ const int64_t *)gatheredVersions;
        const auto requestEnds = (__gm__ const int32_t *)ends;
        const auto requestOwners = (__gm__ const int64_t *)owners;
        const auto requestLengths = (__gm__ const int32_t *)lengths;
        const uint32_t worker = GetBlockIdx(), workers = GetBlockNum() * 2;
        for (uint32_t batch = 0; batch < B; ++batch) {
            if (deferred[batch] == 0) continue;
            const bool ownsTable = B > 1 && worker == batch % workers;
            if (ownsTable)
                transfer.NormalizeTable((__gm__ const int32_t *)sourceTable,
                    (__gm__ int32_t *)table, batch, columns, tableStride);
            const uint32_t begin = batch == 0 ? 0 : requestEnds[batch - 1];
            const uint32_t end = requestEnds[batch];
            const uint32_t clearEnd = batch + 1 == B ? T : end;
            transfer.rowBegin = begin + (worker + workers - begin % workers) % workers;
            transfer.rowStride = workers;
            if (transfer.rowBegin >= clearEnd) continue;
            transfer.Rows((__gm__ const int32_t *)sourceTopk, (__gm__ const int32_t *)sourceTable,
                tableStride, columnStride, (__gm__ const void *)sourcePositions, positionBytes,
                input, (__gm__ const int32_t *)sourceQueryLengths, shortSequenceThreshold,
                (__gm__ int32_t *)logical, (__gm__ int64_t *)keys, (__gm__ bool *)stable,
                (__gm__ int32_t *)rawSelection, batch, begin, end, clearEnd,
                K, Q, requestOwners[batch], requestLengths[batch], columns, hostTokens,
                mutableTail, true, ownsTable);
        }
        pipe.Reset();
        FsaA3Control::Flush(keys);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
    if (FsaA3Control::IsExecutor()) FsaA3Control::Flush(keys);

    constexpr uint32_t partitions = FsaA3ParallelLookup::kWorkers;
    const bool parallel = groupedKPool4 && B <= 4 && R == FsaA3ParallelLookup::kQueryRows &&
        T == R * B && W >= FsaA3ParallelLookup::kWorkspaceWords && GetBlockNum() * 2 >= B * partitions;
    const uint32_t passCount = parallel ? 5U : 1U;
    for (uint32_t pass = 0; pass < passCount; ++pass) {
        if ASCEND_IS_AIV {
            const uint32_t worker = GetBlockIdx();
            const bool probe = pass == 1;
            const bool encode = pass == 3;
            const bool sharded = probe || encode;
            const int32_t pendingState = pass >= 3 ? FsaA3ClosedPlan::kRowsPending : FsaA3ParallelLookup::kPending;
            const bool participating = sharded ? worker < B * partitions &&
                prepared[worker / partitions] == pendingState :
                worker < B && (pass == 0 || prepared[worker] == pendingState);
            if (participating) {
                TPipe pipe;
                TBuf<TPosition::VECCALC> hashBuffer, scratchBuffer;
                const uint32_t hashWords = FsaA3CompactDirectory::LookupScratchWords(W, C, directoryWidth);
                pipe.InitBuffer(hashBuffer, hashWords * sizeof(uint32_t));
                pipe.InitBuffer(scratchBuffer, FsaA3ClosedPlan::kWorkspaceBytes);
                FsaA3ClosedPlan::Scratch scratch{hashBuffer.Get<uint32_t>(), scratchBuffer.Get<uint8_t>()};
                FsaA3ClosedPlan::Inputs inputs{
                    (__gm__ const int64_t *)keys, (__gm__ const int32_t *)ends,
                    (__gm__ const int64_t *)owners, (__gm__ const bool *)stable,
                    (__gm__ const int32_t *)logical, (__gm__ const int32_t *)lengths,
                    (__gm__ const int64_t *)identity, (__gm__ const bool *)allocated,
                    (__gm__ const bool *)payload, (__gm__ const bool *)reusable,
                    (__gm__ const int32_t *)inflight, (__gm__ const bool *)blocked,
                    (__gm__ const int8_t *)release, (__gm__ const int64_t *)generation,
                    (__gm__ const int64_t *)mappingEpoch, (__gm__ const int64_t *)plannerVersion,
                    (__gm__ const int64_t *)leaseSerialInput, (__gm__ const int32_t *)directoryEntries,
                    (__gm__ const int64_t *)directoryControl};
                FsaA3ClosedPlan::Outputs outputs{
                    (__gm__ int64_t *)unionKeys, (__gm__ int32_t *)unionSlots,
                    (__gm__ int32_t *)unionOwners, (__gm__ bool *)unionMiss, (__gm__ bool *)unionCache,
                    (__gm__ int32_t *)counts, (__gm__ bool *)overflow, (__gm__ int64_t *)victims,
                    (__gm__ int32_t *)ready, (__gm__ int32_t *)status, (__gm__ int64_t *)completion,
                    (__gm__ int64_t *)counters, (__gm__ int32_t *)rowUnion, (__gm__ int32_t *)safe,
                    (__gm__ int16_t *)membership, (__gm__ int32_t *)selectionTable,
                    (__gm__ int32_t *)selectionStatus, (__gm__ int32_t *)rowRequests};
                const FsaA3ClosedPlan::Geometry geometry{B, T, K, W, C, Q, R, S, directoryWidth, hostTokens};
                if (probe) {
                    FsaA3ParallelLookup::Probe(inputs, outputs, geometry, worker / partitions,
                        worker % partitions, scratch);
                } else if (encode) {
                    FsaA3ClosedPlan::EncodeParallelRow(inputs, outputs, geometry, worker / partitions,
                        worker % partitions, scratch);
                } else {
                    for (uint32_t batch = worker; batch < B; batch += GetBlockNum() * 2) {
                        const auto requestEnds = reinterpret_cast<__gm__ const int32_t *>(ends);
                        const int32_t requestStart = batch == 0 ? 0 : requestEnds[batch - 1];
                        const int64_t queryCount = int64_t(requestEnds[batch]) - requestStart;
                        const bool smallRequest = B <= 4 && requestStart >= 0 && queryCount > 0 &&
                            ((T == B && queryCount == 1) || (groupedKPool4 && T <= 16 && queryCount <= 4));
                        bool pending = false;
                        bool success = false;
                        bool rowsPending = false;
                        if (pass == 4) {
                            FsaA3ClosedPlan::PublishParallelRows(inputs, outputs, geometry, batch, scratch);
                            success = true;
                        } else if (pass == 2) {
                            success = FsaA3ClosedPlan::FinishParallelClosedPlan(
                                inputs, outputs, geometry, batch, scratch, groupedKPool4, rowsPending);
                        } else if ((header == nullptr || smallRequest) &&
                                   FsaA3DirectoryDma::Ensure(inputs, geometry, batch, scratch)) {
                            success = FsaA3ClosedPlan::TryPrepare(inputs, outputs, geometry, batch, scratch,
                                true, groupedKPool4, parallel ? &pending : nullptr);
                        }
                        if (pending) {
                            FsaA3ParallelLookup::Record(prepared + batch, scratch, FsaA3ParallelLookup::kPending);
                            continue;
                        }
                        if (rowsPending) {
                            FsaA3ParallelLookup::Record(prepared + batch, scratch, FsaA3ClosedPlan::kRowsPending);
                            continue;
                        }
                        if (success && mutableTail != 0)
                            success = FsaA3ClosedPlan::InvalidateMutable(inputs, outputs, geometry, batch, scratch);
                        if (success && header != nullptr)
                            reinterpret_cast<__gm__ int64_t *>(header)[uint64_t(batch) * 9] = 0;
                        int32_t preparation = success;
                        bool prepareData = B > 1;
                        if (success && B == 1) {
                            auto mode = scratch.Small().ReinterpretCast<int32_t>();
                            FsaA3Dma::Load(mode, reinterpret_cast<__gm__ const int32_t *>(membership) +
                                2 * B + batch, 1);
                            prepareData = FsaA3ClosedPlan::Pointer(mode)[0] !=
                                (FsaPreparedPlan::kPreparedMagic | FsaPreparedPlan::kReadOnly);
                        }
                        if (success && prepareData &&
                            FsaA3LeaseData::Prepare((__gm__ const int64_t *)unionKeys,
                                (__gm__ const int32_t *)unionSlots, (__gm__ const bool *)unionCache,
                                (__gm__ const bool *)unionMiss, (__gm__ const int32_t *)counts,
                                (__gm__ int64_t *)leaseKeys, (__gm__ int64_t *)leaseSlots,
                                (__gm__ bool *)leaseCacheable, (__gm__ int32_t *)leaseCounts,
                                batch, W, C, scratch.memory)) preparation = 2;
                        reinterpret_cast<__ubuf__ int32_t *>(scratch.Small().GetPhyAddr())[0] = preparation;
                        FsaA3Dma::Store(prepared + batch, scratch.Small().ReinterpretCast<int32_t>(), 1);
                    }
                }
                pipe.Reset();
            }
            FsaA3Control::Flush(keys);
        }
        if (pass + 1 < passCount) {
            PipeBarrier<PIPE_ALL>();
            SyncAll<false>();
            if ASCEND_IS_AIV FsaA3Control::Flush(keys);
        }
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
    if (FsaA3Control::IsExecutor()) FsaA3Control::Flush(keys);

    // This [B] snapshot preserves the old prepare result. The planner and
    // lease below still consume the original owner-indexed [Q] version array.
    if (FsaA3Control::IsExecutor()) {
        FsaA3Control::Fence();
        FsaPlannerFused::GatherVersions(
            (__gm__ const int64_t *)preparedOwners, (__gm__ const int64_t *)leaseVersionInput,
            (__gm__ int64_t *)gatheredVersions, B, Q,
            0U, 1U,
            (__gm__ bool *)leaseActive, (__gm__ bool *)leaseTerminal);
        FsaA3Control::Fence();
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
    if (FsaA3Control::IsExecutor()) FsaA3Control::Flush(keys);

    // The phase loop has exactly two iterations on every AIC/AIV, including
    // those with no request. The common barrier is outside request loops.
    // Each LaunchPlannerPrepare invocation has its own TPipe lifetime; peak
    // scratch is the original 2*W*4 + protectedWords*4 + 256*4, not their sum.
    for (uint32_t phase = 1; phase <= 2; ++phase) {
        LaunchPlannerPrepare(keys, ends, owners, stable, logical, lengths,
            identity, allocated, payload, reusable, inflight, blocked, release, error,
            rowSlots, rowMiss, rowWriter, rowCache, rowOwners, rowRequests, rowUnion,
            unionKeys, unionSlots, unionOwners, unionMiss, unionCache, counts, overflow,
            victims, ready, status, completion, counters, safe, membership, selectionTable,
            selectionStatus, B, T, K, W, C, Q, R, S, hostTokens,
            generation, mappingEpoch, plannerVersion, physicalSnapshot, rowUnionCache,
            unionKeysCache, unionOwnersCache, unionCountCache, header, stats, namespaceTag,
            table, columns, &lease, directoryEntries, directoryControl, directoryWidth,
            phase, groupedKPool4, prepared);
        PipeBarrier<PIPE_ALL>();
        if (phase == 1) {
            SyncAll<false>();
            if (FsaA3Control::IsExecutor()) FsaA3Control::Flush(keys);
        }
    }
    if (B > 1) {
        PipeBarrier<PIPE_ALL>();
        if (FsaA3Control::IsExecutor()) FsaA3Control::Flush(keys);
        SyncAll<false>();
        if ASCEND_IS_AIV {
            FsaA3Control::Flush(keys);
            TPipe pipe;
            TBuf<TPosition::VECCALC> dataBuffer;
            pipe.InitBuffer(dataBuffer, 11 * C + 16 * FsaA3LeaseData::kTileEntries);
            for (uint32_t batch = GetBlockIdx(); batch < B; batch += GetBlockNum() * 2) {
                if (prepared[batch] != 2) continue;
                FsaA3LeaseData::Apply((__gm__ const int64_t *)nativeOwners,
                    (__gm__ const int64_t *)leaseKeys, (__gm__ const int64_t *)leaseSlots,
                    (__gm__ const int32_t *)leaseCounts, (__gm__ const int64_t *)identity,
                    (__gm__ bool *)allocated, (__gm__ bool *)payload, (__gm__ bool *)reusable,
                    batch, W, C, dataBuffer.Get<uint8_t>());
            }
        }
    }
#endif
}
