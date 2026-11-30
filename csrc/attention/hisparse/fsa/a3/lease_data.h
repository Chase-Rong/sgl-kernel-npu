#pragma once

#include "dma.h"

namespace FsaA3LeaseData {
using namespace AscendC;

constexpr uint32_t kTileEntries = 512;
constexpr uint32_t kPrepareBytes = 32 * kTileEntries + 32;

__aicore__ inline bool Prepare(
    __gm__ const int64_t *keys, __gm__ const int32_t *slots,
    __gm__ const bool *cacheable, __gm__ const bool *misses,
    __gm__ const int32_t *counts, __gm__ int64_t *leaseKeys,
    __gm__ int64_t *leaseSlots, __gm__ bool *leaseCacheable,
    __gm__ int32_t *leaseCounts, uint32_t batch, uint32_t width,
    uint32_t capacity, LocalTensor<uint8_t> memory) {
    const int32_t selected = counts[batch];
    if (selected < 0 || uint32_t(selected) > width || uint32_t(selected) > capacity) return false;
    auto keyBuffer = memory.ReinterpretCast<int64_t>();
    auto slotBuffer = memory[8 * kTileEntries].ReinterpretCast<int32_t>();
    auto targetBuffer = memory[12 * kTileEntries].ReinterpretCast<int64_t>();
    auto missBuffer = memory[20 * kTileEntries];
    auto cacheBuffer = memory[21 * kTileEntries];
    uint32_t destinations = 0;
    const uint64_t base = uint64_t(batch) * width;
    for (uint32_t offset = 0; offset < uint32_t(selected); offset += kTileEntries) {
        const uint32_t remaining = uint32_t(selected) - offset;
        const uint32_t count = remaining < kTileEntries ? remaining : kTileEntries;
        FsaA3Dma::Load(missBuffer, (__gm__ const uint8_t *)misses + base + offset, count);
        auto missing = (__ubuf__ uint8_t *)missBuffer.GetPhyAddr();
        const auto words = reinterpret_cast<__ubuf__ const uint64_t *>(missing);
        bool hasMissing = false;
        for (uint32_t word = 0; !hasMissing && word < count / 8; ++word)
            hasMissing = words[word] != 0;
        for (uint32_t entry = count / 8 * 8; !hasMissing && entry < count; ++entry)
            hasMissing = missing[entry] != 0;
        if (!hasMissing) continue;
        FsaA3Dma::Load(keyBuffer, keys + base + offset, count);
        FsaA3Dma::Load(slotBuffer, slots + base + offset, count);
        FsaA3Dma::Load(cacheBuffer, (__gm__ const uint8_t *)cacheable + base + offset, count);
        auto localKeys = (__ubuf__ int64_t *)keyBuffer.GetPhyAddr();
        const auto localSlots = (__ubuf__ int32_t *)slotBuffer.GetPhyAddr();
        auto targets = (__ubuf__ int64_t *)targetBuffer.GetPhyAddr();
        auto localCache = (__ubuf__ uint8_t *)cacheBuffer.GetPhyAddr();
        uint32_t output = 0;
        for (uint32_t block = 0; block < count; block += 8) {
            const uint32_t length = count - block < 8 ? count - block : 8;
            if (length == 8 && words[block / 8] == 0) continue;
            for (uint32_t lane = 0; lane < length; ++lane) {
                const uint32_t entry = block + lane;
                if (!missing[entry]) continue;
                const int64_t key = localKeys[entry];
                const int32_t slot = localSlots[entry];
                if (key < 0 || key == INT64_MAX || slot < 0 || uint32_t(slot) >= capacity) return false;
                localKeys[output] = key;
                targets[output] = slot;
                localCache[output] = localCache[entry];
                ++output;
            }
        }
        FsaA3Dma::Store(leaseKeys + base + destinations, keyBuffer, output);
        FsaA3Dma::Store(leaseSlots + base + destinations, targetBuffer, output);
        FsaA3Dma::Store((__gm__ uint8_t *)leaseCacheable + base + destinations, cacheBuffer, output);
        destinations += output;
    }
    slotBuffer.SetValue(0, int32_t(destinations));
    FsaA3Dma::Store(leaseCounts + batch, slotBuffer, 1);
    return true;
}

__aicore__ inline void Apply(
    __gm__ const int64_t *nativeOwners, __gm__ const int64_t *keys,
    __gm__ const int64_t *slots, __gm__ const int32_t *counts,
    __gm__ const int64_t *identity, __gm__ bool *allocated,
    __gm__ bool *payload, __gm__ bool *reusable,
    uint32_t batch, uint32_t width, uint32_t capacity, LocalTensor<uint8_t> memory) {
    const int64_t owner = nativeOwners[batch];
    const int32_t selected = counts[batch];
    if (owner <= 0 || selected <= 0) return;
    const uint64_t bankBase = uint64_t(owner) * capacity;
    auto identities = memory.ReinterpretCast<int64_t>();
    auto localAllocated = memory[8 * capacity];
    auto localPayload = memory[9 * capacity];
    auto localReusable = memory[10 * capacity];
    auto keyBuffer = memory[11 * capacity].ReinterpretCast<int64_t>();
    auto slotBuffer = memory[11 * capacity + 8 * kTileEntries].ReinterpretCast<int64_t>();
    FsaA3Dma::Load(identities, identity + bankBase, capacity);
    FsaA3Dma::Load(localAllocated, (__gm__ const uint8_t *)allocated + bankBase, capacity);
    FsaA3Dma::Load(localPayload, (__gm__ const uint8_t *)payload + bankBase, capacity);
    FsaA3Dma::Load(localReusable, (__gm__ const uint8_t *)reusable + bankBase, capacity);
    const auto bankIdentity = (__ubuf__ const int64_t *)identities.GetPhyAddr();
    auto bankAllocated = (__ubuf__ uint8_t *)localAllocated.GetPhyAddr();
    auto bankPayload = (__ubuf__ uint8_t *)localPayload.GetPhyAddr();
    auto bankReusable = (__ubuf__ uint8_t *)localReusable.GetPhyAddr();
    const uint64_t base = uint64_t(batch) * width;
    for (uint32_t offset = 0; offset < uint32_t(selected); offset += kTileEntries) {
        const uint32_t remaining = uint32_t(selected) - offset;
        const uint32_t count = remaining < kTileEntries ? remaining : kTileEntries;
        FsaA3Dma::Load(keyBuffer, keys + base + offset, count);
        FsaA3Dma::Load(slotBuffer, slots + base + offset, count);
        const auto localKeys = (__ubuf__ const int64_t *)keyBuffer.GetPhyAddr();
        const auto localSlots = (__ubuf__ const int64_t *)slotBuffer.GetPhyAddr();
        for (uint32_t entry = 0; entry < count; ++entry) {
            const uint32_t slot = uint32_t(localSlots[entry]);
            const bool hit = bankIdentity[slot] == localKeys[entry] && bankPayload[slot] && bankReusable[slot];
            bankAllocated[slot] = 1;
            bankPayload[slot] = hit;
            bankReusable[slot] = hit;
        }
    }
    FsaA3Dma::Store((__gm__ uint8_t *)allocated + bankBase, localAllocated, capacity);
    FsaA3Dma::Store((__gm__ uint8_t *)payload + bankBase, localPayload, capacity);
    FsaA3Dma::Store((__gm__ uint8_t *)reusable + bankBase, localReusable, capacity);
}
}
