#include "control_runtime.h"
#pragma once

extern "C" __global__ __aicore__ void external_plan_prepare_execution(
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
    GM_ADDR hostKv, GM_ADDR selectionKv, int64_t hostPages,
    uint32_t elementBytes, uint32_t headSize) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FsaA3Control::Invocation a3Invocation(keys);
    ProducerLeaseArguments lease{leaseGenerationInput, leaseEpochInput, leaseVersionInput,
        leaseReleaseInput, leaseBlockedInput, leaseInflightInput, leaseSerialInput, leaseAggregateInput,
        leaseActive, leaseGeneration, leaseEpoch, leaseVersion, leaseSerial, leaseTerminal,
        leaseOwners, leaseKeys, leaseSlots, leaseCacheable, leaseCounts,
        expected, nativeOwners, nativeRows, nativeLogical, nativeUnion, layerId};
    BuiltinMetadataArguments metadata{sourceTopk, sourceTable, sourcePositions, sourceGenerations,
        sourceEpoch, fullIdentity, fullAllocated, fullPayload, fullReusable, positionBytes,
        mutableTail, layers, tableStride, columnStride};
    ConsumerPayloadArguments consumer{hostKv, selectionKv, hostPages, elementBytes, headSize};
    LaunchPlannerPrepare(keys, ends, owners, stable, logical, lengths,
        identity, allocated, payload, reusable, inflight, blocked, release, error,
        rowSlots, rowMiss, rowWriter, rowCache, rowOwners, rowRequests, rowUnion,
        unionKeys, unionSlots, unionOwners, unionMiss, unionCache, counts, overflow,
        victims, ready, status, completion, counters, safe, membership, selectionTable,
        selectionStatus, B, T, K, W, C, Q, R, S, hostTokens,
        generation, mappingEpoch, plannerVersion, physicalSnapshot, rowUnionCache,
        unionKeysCache, unionOwnersCache, unionCountCache, header, stats, namespaceTag,
        table, columns, &lease, directoryEntries, directoryControl, directoryWidth,
        sourceTopk != nullptr ? &metadata : nullptr, &consumer);
}
