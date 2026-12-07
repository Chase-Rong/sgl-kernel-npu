#pragma once

#include "dma.h"
#include "resident_directory_kernel.h"
#include "../../fsa_attention/op_kernel/arch35/fsa_prepared_plan.h"

namespace FsaA3PlanDma {
using namespace AscendC;

struct Transfer {
    static constexpr bool kEnabled = true;
    LocalTensor<uint8_t> memory;

    __aicore__ inline uint32_t Classify(
        __gm__ const int64_t *keys, __gm__ const bool *stable,
        __gm__ const int64_t *identity, __gm__ const bool *allocated,
        __gm__ const bool *payload, __gm__ bool *reusable,
        __gm__ const int32_t *directory, __gm__ int16_t *membership,
        __ubuf__ uint32_t *protect, uint32_t begin, uint32_t end,
        uint32_t K, uint32_t C, uint32_t directoryWidth, int64_t owner,
        int64_t hostTokens, bool indexed) {
        auto first = memory.ReinterpretCast<int64_t>();
        auto current = memory[32768].ReinterpretCast<int64_t>();
        auto stability = memory[65536];
        auto plans = memory[69632].ReinterpretCast<int16_t>();
        FsaA3Dma::Load(first, keys + uint64_t(begin) * K, K);
        auto reference = reinterpret_cast<__ubuf__ int64_t *>(first.GetPhyAddr());
        auto values = reinterpret_cast<__ubuf__ int64_t *>(current.GetPhyAddr());
        auto flags = reinterpret_cast<__ubuf__ uint8_t *>(stability.GetPhyAddr());
        auto selection = reinterpret_cast<__ubuf__ int16_t *>(plans.GetPhyAddr());
        uint32_t result = 0;
        for (uint32_t row = begin; row < end; ++row) {
            FsaA3Dma::Load(current, keys + uint64_t(row) * K, K);
            FsaA3Dma::Load(stability, reinterpret_cast<__gm__ const uint8_t *>(stable) + uint64_t(row) * K, K);
            for (uint32_t column = 0; column < K; ++column) {
                const int64_t key = values[column];
                result |= key == -1 ? 4U : 0U;
                result |= key >= 0 && !flags[column] ? 8U : 0U;
                result |= key != reference[column] ? 2U : 0U;
            }
        }
        if (indexed) {
            for (uint32_t column = 0; column < K; ++column) {
                const int64_t key = reference[column];
                const int32_t slot = key >= 0 && key < hostTokens ? ResidentDirectory::Lookup(
                    directory + uint64_t(owner) * directoryWidth, directoryWidth,
                    identity + uint64_t(owner) * C, allocated + uint64_t(owner) * C,
                    payload + uint64_t(owner) * C, reusable + uint64_t(owner) * C,
                    C, key, true) : int32_t(C);
                if (slot < 0) result |= slot == -1 ? 64U : 128U;
                else if (slot == C) result |= 16U;
                else {
                    result |= protect[slot] != uint32_t(INT32_MAX) ? 32U : 0U;
                    protect[slot] = column;
                }
                selection[column] = slot >= 0 && slot < C ? int16_t(slot + 1) : 0;
            }
            FsaA3Dma::Store(membership + uint64_t(begin) * 16400 + 16384 - K, plans, K);
        }
        return result;
    }

    __aicore__ inline void Zeros(__gm__ int32_t *destination, uint32_t count, uint32_t bytes) {
        auto local = memory.ReinterpretCast<int32_t>();
        auto values = reinterpret_cast<__ubuf__ int32_t *>(local.GetPhyAddr());
        const uint32_t capacity = bytes / sizeof(int32_t);
        const uint32_t limit = count < capacity ? count : capacity;
        if (limit == 0) return;
        for (uint32_t index = 0; index < limit; ++index) values[index] = 0;
        for (uint32_t offset = 0; offset < count;) {
            const uint32_t chunk = count - offset < limit ? count - offset : limit;
            FsaA3Dma::Store(destination + offset, local, chunk);
            offset += chunk;
        }
    }

    __aicore__ inline void ClearEmptyUnion(
        __gm__ int64_t *keys, __gm__ int32_t *slots, __gm__ int32_t *owners,
        __gm__ bool *miss, __gm__ bool *cacheable, __gm__ int32_t *ready, uint32_t width) {
        auto words = memory.ReinterpretCast<uint32_t>();
        FsaA3Dma::Fill32(words, 2 * width, UINT32_MAX);
        FsaA3Dma::Store(keys, words.ReinterpretCast<int64_t>(), width);
        FsaA3Dma::Store(slots, words.ReinterpretCast<int32_t>(), width);
        FsaA3Dma::Store(owners, words.ReinterpretCast<int32_t>(), width);
        FsaA3Dma::Fill32(words, width, 0);
        FsaA3Dma::Store(ready, words.ReinterpretCast<int32_t>(), width);
        FsaA3Dma::Store(reinterpret_cast<__gm__ uint8_t *>(miss), memory, width);
        FsaA3Dma::Store(reinterpret_cast<__gm__ uint8_t *>(cacheable), memory, width);
    }

    __aicore__ inline void ClearPaddingRows(
        __gm__ int64_t *rowSlots, __gm__ int32_t *rowUnion, __gm__ int32_t *safe,
        __gm__ int16_t *membership, uint32_t firstRow, uint32_t lastRow, uint32_t columns) {
        if (firstRow == lastRow) return;
        constexpr uint32_t maxTileEntries = 8192;
        const uint64_t base = uint64_t(firstRow) * columns;
        const uint32_t entries = (lastRow - firstRow) * columns;
        const uint32_t tileEntries = entries < maxTileEntries ? entries : maxTileEntries;
        auto words = memory.ReinterpretCast<uint32_t>();
        FsaA3Dma::Fill32(words, 2 * tileEntries, UINT32_MAX);
        for (uint32_t offset = 0; offset < entries; offset += tileEntries) {
            const uint32_t remaining = entries - offset;
            const uint32_t count = remaining < tileEntries ? remaining : tileEntries;
            FsaA3Dma::Store(rowSlots + base + offset, words.ReinterpretCast<int64_t>(), count);
            FsaA3Dma::Store(rowUnion + base + offset, words.ReinterpretCast<int32_t>(), count);
            FsaA3Dma::Store(safe + base + offset, words.ReinterpretCast<int32_t>(), count);
        }
        FsaA3Dma::Fill32(words, (columns + 1) / 2, 0);
        for (uint32_t row = firstRow; row < lastRow; ++row) {
            const uint64_t offset = uint64_t(row) * FsaPreparedPlan::kMembershipInt16Stride +
                FsaPreparedPlan::kControlInt16Offset - columns;
            FsaA3Dma::Store(membership + offset, words.ReinterpretCast<int16_t>(), columns);
        }
    }

    __aicore__ inline void Direct(
        __gm__ const int64_t *keys, __gm__ const int32_t *logical,
        __gm__ int64_t *unionKeys, __gm__ int32_t *unionSlots,
        __gm__ int32_t *unionOwners, __gm__ bool *unionMiss, __gm__ bool *unionCache,
        __gm__ int32_t *ready, __gm__ int32_t *rowUnion, __gm__ int32_t *safe,
        __gm__ int16_t *membership, __ubuf__ int32_t *columnMap,
        uint32_t batch, uint32_t begin, uint32_t end, uint32_t K, uint32_t W) {
        auto plans = memory.ReinterpretCast<int16_t>();
        auto keyBuffer = memory[8192].ReinterpretCast<int64_t>();
        auto integers = memory[32768].ReinterpretCast<int32_t>();
        auto flags = memory[49152];
        FsaA3Dma::Load(plans, membership + uint64_t(begin) * 16400 + 16384 - K, K);
        FsaA3Dma::Load(keyBuffer, keys + uint64_t(begin) * K, K);
        FsaA3Dma::Store(unionKeys + uint64_t(batch) * W, keyBuffer, K);
        auto encoded = reinterpret_cast<__ubuf__ int16_t *>(plans.GetPhyAddr());
        auto values = reinterpret_cast<__ubuf__ int32_t *>(integers.GetPhyAddr());
        auto boolean = reinterpret_cast<__ubuf__ uint8_t *>(flags.GetPhyAddr());
        for (uint32_t column = 0; column < K; ++column) values[column] = encoded[column] - 1;
        FsaA3Dma::Store(unionSlots + uint64_t(batch) * W, integers, K);
        for (uint32_t column = 0; column < K; ++column) values[column] = begin * K + column;
        FsaA3Dma::Store(unionOwners + uint64_t(batch) * W, integers, K);
        for (uint32_t column = 0; column < K; ++column) values[column] = 2;
        FsaA3Dma::Store(ready + uint64_t(batch) * W, integers, K);
        for (uint32_t column = 0; column < K; ++column) boolean[column] = 0;
        FsaA3Dma::Store(reinterpret_cast<__gm__ uint8_t *>(unionMiss) + uint64_t(batch) * W, flags, K);
        for (uint32_t column = 0; column < K; ++column) boolean[column] = 1;
        FsaA3Dma::Store(reinterpret_cast<__gm__ uint8_t *>(unionCache) + uint64_t(batch) * W, flags, K);
        for (uint32_t column = 0; column < K; ++column) {
            values[column] = column;
            columnMap[column] = column;
        }
        for (uint32_t row = begin; row < end; ++row) {
            FsaA3Dma::Store(rowUnion + uint64_t(row) * K, integers, K);
            FsaA3Dma::Load(keyBuffer.ReinterpretCast<int32_t>(), logical + uint64_t(row) * K, K);
            FsaA3Dma::Store(safe + uint64_t(row) * K, keyBuffer.ReinterpretCast<int32_t>(), K);
            FsaA3Dma::Store(membership + uint64_t(row) * 16400 + 16384 - K, plans, K);
        }
    }

    __aicore__ inline uint32_t PublishShared(
        __gm__ const int32_t *logical, __gm__ int32_t *rowUnion, __gm__ int32_t *safe,
        __gm__ int16_t *membership, __ubuf__ const int32_t *columnMap,
        __ubuf__ const uint32_t *packed, uint32_t begin, uint32_t end, uint32_t K) {
        auto plans = memory.ReinterpretCast<int16_t>();
        auto mapping = memory[8192].ReinterpretCast<int32_t>();
        auto selected = memory[24576].ReinterpretCast<int32_t>();
        auto encoded = reinterpret_cast<__ubuf__ int16_t *>(plans.GetPhyAddr());
        auto entries = reinterpret_cast<__ubuf__ int32_t *>(mapping.GetPhyAddr());
        uint32_t misses = 0;
        for (uint32_t column = 0; column < K; ++column) {
            const int32_t entry = columnMap[column];
            entries[column] = entry;
            const uint32_t value = entry >= 0 ? packed[entry] : 0;
            const bool missing = (value & (1U << 14)) != 0;
            const int32_t slot = value & 16383U;
            encoded[column] = entry < 0 ? 0 : missing ? int16_t(-slot - 1) : int16_t(slot + 1);
            misses += entry >= 0 && missing;
        }
        for (uint32_t row = begin; row < end; ++row) {
            FsaA3Dma::Store(rowUnion + uint64_t(row) * K, mapping, K);
            FsaA3Dma::Load(selected, logical + uint64_t(row) * K, K);
            FsaA3Dma::Store(safe + uint64_t(row) * K, selected, K);
            FsaA3Dma::Store(membership + uint64_t(row) * 16400 + 16384 - K, plans, K);
        }
        return misses * (end - begin);
    }
};
}
