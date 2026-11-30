#include "control_runtime.h"
#pragma once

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

extern "C" __global__ __aicore__ void resident_union_publish(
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
        checkEpoch, true);
}

extern "C" __global__ __aicore__ void resident_union_publish_directory(
    GM_ADDR active, GM_ADDR generation, GM_ADDR epoch, GM_ADDR version, GM_ADDR serial,
    GM_ADDR terminal, GM_ADDR owners, GM_ADDR keys, GM_ADDR slots, GM_ADDR cacheable,
    GM_ADDR identity, GM_ADDR allocated, GM_ADDR payload, GM_ADDR reusable,
    GM_ADDR currentGeneration, GM_ADDR currentEpoch, GM_ADDR currentVersion, GM_ADDR release,
    GM_ADDR blocked, GM_ADDR inflight, GM_ADDR currentSerial, GM_ADDR aggregate,
    GM_ADDR success, GM_ADDR checkedEpoch, GM_ADDR error, GM_ADDR counts,
    uint32_t rows, uint32_t topk, uint32_t requests, uint32_t capacity,
    uint32_t layers, uint32_t layer, uint32_t checkEpoch,
    GM_ADDR directoryEntries, GM_ADDR directoryControl, uint32_t directoryWidth) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FsaA3Control::Invocation a3Invocation(active);
    LaunchResidentComplete(active, generation, epoch, version, serial, terminal, owners,
        keys, slots, cacheable, identity, allocated, payload, reusable, currentGeneration,
        currentEpoch, currentVersion, release, blocked, inflight, currentSerial, aggregate,
        success, checkedEpoch, error, counts, rows, topk, requests, capacity, layers, layer,
        checkEpoch, true, directoryEntries, directoryControl, directoryWidth);
}
