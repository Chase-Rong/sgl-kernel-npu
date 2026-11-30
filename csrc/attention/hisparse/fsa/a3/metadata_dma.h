#pragma once

#include "dma.h"
#include "fsa_planner_input.h"

namespace FsaA3Metadata {
using namespace AscendC;

struct Transfer {
    static constexpr bool kEnabled = true;
    static constexpr uint32_t kColumns = 2080;
    static constexpr uint32_t kTableColumns = 8192;
    LocalTensor<int32_t> table;
    LocalTensor<int32_t> source;
    LocalTensor<int32_t> raw;
    LocalTensor<int32_t> tokens;
    LocalTensor<int64_t> keys;
    LocalTensor<uint8_t> stable;
    __gm__ int64_t *deferred = nullptr;
    bool defer = false;
    uint32_t rowBegin = UINT32_MAX;
    uint32_t rowStride = 1;
    bool deferNormalization = false;

    __aicore__ static inline bool SupportsRows(
        const FsaPlannerInput::Geometry &input, bool rawInput, int64_t columnStride,
        uint32_t columns, uint32_t topk) {
        return rawInput && input.sourceColumnStride == 1 && columnStride == 1 &&
            columns <= kTableColumns && topk <= kColumns && input.sourceColumns <= kColumns;
    }

    __aicore__ inline void PooledBody(bool active, int64_t limit, int64_t stableLimit,
        uint32_t columns, int64_t hostTokens) {
        const auto pages = reinterpret_cast<__ubuf__ const int32_t *>(table.GetPhyAddr());
        const auto candidates = reinterpret_cast<__ubuf__ const int32_t *>(source.GetPhyAddr());
        auto expanded = reinterpret_cast<__ubuf__ int32_t *>(raw.GetPhyAddr());
        auto selected = reinterpret_cast<__ubuf__ int32_t *>(tokens.GetPhyAddr());
        auto mapped = reinterpret_cast<__ubuf__ int64_t *>(keys.GetPhyAddr());
        auto reusable = reinterpret_cast<__ubuf__ uint8_t *>(stable.GetPhyAddr());
        auto expandedPairs = reinterpret_cast<__ubuf__ uint64_t *>(raw.ReinterpretCast<uint64_t>().GetPhyAddr());
        auto selectedPairs = reinterpret_cast<__ubuf__ uint64_t *>(tokens.ReinterpretCast<uint64_t>().GetPhyAddr());
        auto reusableWords = reinterpret_cast<__ubuf__ uint32_t *>(stable.ReinterpretCast<uint32_t>().GetPhyAddr());
        for (uint32_t pool = 0; pool < 512; ++pool) {
            const uint32_t bits = uint32_t(candidates[pool]) << 2;
            const int32_t candidate = bits <= uint32_t(INT32_MAX) ? int32_t(bits) :
                -1 - int32_t(UINT32_MAX - bits);
            int64_t physical = -1;
            if (active && candidate >= 0 && candidate < limit) {
                const uint32_t page = uint32_t(candidate) >> 7;
                if (page < columns && pages[page] >= 0)
                    physical = int64_t(pages[page]) * 128 + (uint32_t(candidate) & 127);
            }
            const bool fullyInvalid = physical < 0 || physical >= hostTokens;
            const bool completeValid = !fullyInvalid && int64_t(candidate) + 3 < limit &&
                physical + 3 < hostTokens;
            const bool uniformStable = int64_t(candidate) + 3 < stableLimit;
            const bool uniformMutable = int64_t(candidate) >= stableLimit;
            if (fullyInvalid || (completeValid && (uniformStable || uniformMutable))) {
                const uint64_t firstPair = uint64_t(bits) | (uint64_t(bits + 1) << 32);
                const uint64_t secondPair = uint64_t(bits + 2) | (uint64_t(bits + 3) << 32);
                expandedPairs[pool * 2] = firstPair;
                expandedPairs[pool * 2 + 1] = secondPair;
                const uint32_t column = pool * 4;
                if (fullyInvalid) {
                    selectedPairs[pool * 2] = UINT64_MAX;
                    selectedPairs[pool * 2 + 1] = UINT64_MAX;
                    mapped[column] = -1;
                    mapped[column + 1] = -1;
                    mapped[column + 2] = -1;
                    mapped[column + 3] = -1;
                    reusableWords[pool] = 0;
                } else {
                    selectedPairs[pool * 2] = firstPair;
                    selectedPairs[pool * 2 + 1] = secondPair;
                    mapped[column] = physical;
                    mapped[column + 1] = physical + 1;
                    mapped[column + 2] = physical + 2;
                    mapped[column + 3] = physical + 3;
                    reusableWords[pool] = uniformStable ? uint32_t{0x01010101} : uint32_t{0};
                }
                continue;
            }
            for (uint32_t offset = 0; offset < 4; ++offset) {
                const uint32_t column = pool * 4 + offset;
                const int32_t token = candidate + int32_t(offset);
                const int64_t key = physical >= 0 && token < limit && physical + offset < hostTokens ?
                    physical + offset : -1;
                expanded[column] = token;
                selected[column] = key >= 0 ? token : -1;
                mapped[column] = key;
                reusable[column] = key >= 0 && int64_t(token) < stableLimit;
            }
        }
    }

    __aicore__ inline void NormalizeTable(__gm__ const int32_t *sourceTable,
        __gm__ int32_t *normalizedTable, uint32_t batch, uint32_t columns, int64_t tableStride) {
        FsaA3Dma::Load(table, sourceTable + int64_t(batch) * tableStride, columns);
        auto pages = reinterpret_cast<__ubuf__ int32_t *>(table.GetPhyAddr());
        for (uint32_t column = 0; column < columns; ++column) {
            if (pages[column] < -1) pages[column] = -1;
        }
        FsaA3Dma::Store(normalizedTable + uint64_t(batch) * columns, table, columns);
    }

    __aicore__ inline bool Normalize(__gm__ const int32_t *sourceTable,
        __gm__ int32_t *normalizedTable,
        uint32_t batch, uint32_t columns, int64_t tableStride, int64_t columnStride) {
        if (columnStride != 1 || columns > kTableColumns) return false;
        NormalizeTable(sourceTable, normalizedTable, batch, columns, tableStride);
        return true;
    }

    __aicore__ inline bool Rows(
        __gm__ const int32_t *topk, __gm__ const int32_t *sourceTable,
        int64_t tableStride, int64_t columnStride, __gm__ const void *positions,
        uint32_t positionBytes, const FsaPlannerInput::Geometry &input,
        __gm__ const int32_t *queryLengths, uint32_t threshold,
        __gm__ int32_t *logical, __gm__ int64_t *physical, __gm__ bool *stability,
        __gm__ int32_t *rawSelection, uint32_t batch, uint32_t begin, uint32_t end,
        uint32_t clearEnd, uint32_t K, uint32_t Q, int64_t owner, int64_t length,
        uint32_t columns, int64_t hostTokens, uint32_t mutableTail, bool rawInput,
        bool tableLoaded = false) {
        if (!SupportsRows(input, rawInput, columnStride, columns, K)) return false;
        if (defer) {
            deferred[batch] = 1;
            return true;
        }
        if (!tableLoaded) FsaA3Dma::Load(table, sourceTable + int64_t(batch) * tableStride, columns);
        auto pages = reinterpret_cast<__ubuf__ int32_t *>(table.GetPhyAddr());
        auto candidates = reinterpret_cast<__ubuf__ int32_t *>(source.GetPhyAddr());
        auto expanded = reinterpret_cast<__ubuf__ int32_t *>(raw.GetPhyAddr());
        auto selected = reinterpret_cast<__ubuf__ int32_t *>(tokens.GetPhyAddr());
        auto mapped = reinterpret_cast<__ubuf__ int64_t *>(keys.GetPhyAddr());
        auto reusable = reinterpret_cast<__ubuf__ uint8_t *>(stable.GetPhyAddr());
        for (uint32_t row = rowBegin == UINT32_MAX ? begin : rowBegin; row < clearEnd; row += rowStride) {
            const bool present = row < input.realRows && row < input.paddedRows;
            if (present)
                FsaA3Dma::Load(source, topk + int64_t(row) * input.sourceRowStride, input.sourceColumns);
            const int32_t queryLength = present && input.format == FsaPlannerInput::Format::Pooled ?
                queryLengths[int64_t(row) * input.queryLengthStride] : 0;
            const bool shortRow = threshold != 0 && input.format == FsaPlannerInput::Format::Pooled &&
                int64_t(queryLength) < threshold;
            const bool active = row < end && owner > 0 && owner < Q && length > 0;
            const int64_t stableLimit = length - mutableTail;
            const int64_t causal = length - (end - begin) + (row - begin) + 1;
            const int64_t position = positions == nullptr ? INT64_MAX : positionBytes == 4 ?
                int64_t(static_cast<__gm__ const int32_t *>(positions)[row]) :
                static_cast<__gm__ const int64_t *>(positions)[row];
            const int64_t positionLimit = position == INT64_MAX ? INT64_MAX : position + 1;
            const int64_t causalLimit = length < causal ? length : causal;
            const int64_t limit = causalLimit < positionLimit ? causalLimit : positionLimit;
            const uint64_t expandedColumns = uint64_t(input.sourceColumns) * input.poolSize;
            const bool pooledBody = present && !shortRow && K >= 2048 &&
                input.format == FsaPlannerInput::Format::Pooled &&
                input.poolSize == 4 && input.sourceColumns == 512;
            if (pooledBody) PooledBody(active, limit, stableLimit, columns, hostTokens);
            for (uint32_t column = pooledBody ? 2048 : 0; column < K; ++column) {
                int32_t candidate = -1;
                if (present) {
                    if (input.format == FsaPlannerInput::Format::Token) {
                        if (column < input.sourceColumns) candidate = candidates[column];
                    } else if (shortRow) {
                        if (int64_t(column) < queryLength) candidate = int32_t(column);
                    } else if (column < expandedColumns) {
                        const uint32_t bits = uint32_t(candidates[column / input.poolSize]) *
                            input.poolSize + column % input.poolSize;
                        candidate = bits <= uint32_t(INT32_MAX) ? int32_t(bits) :
                            -1 - int32_t(UINT32_MAX - bits);
                    } else {
                        const uint64_t tail = uint64_t(column) - expandedColumns;
                        const int32_t start = queryLength / int32_t(input.poolSize) * int32_t(input.poolSize);
                        const int32_t count = queryLength - start;
                        if (tail < input.poolSize - 1 && count > 0 && tail < uint32_t(count))
                            candidate = start + int32_t(tail);
                    }
                }
                expanded[column] = candidate;
                int32_t token = -1;
                int64_t key = -1;
                if (active && candidate >= 0 && candidate < limit) {
                    const uint32_t page = uint32_t(candidate) / 128;
                    if (page < columns && pages[page] >= 0) {
                        const int64_t physicalToken = int64_t(pages[page]) * 128 + candidate % 128;
                        if (physicalToken >= 0 && physicalToken < hostTokens) {
                            token = candidate;
                            key = physicalToken;
                        }
                    }
                }
                selected[column] = token;
                mapped[column] = key;
                reusable[column] = token >= 0 && int64_t(token) < stableLimit;
            }
            const uint64_t offset = uint64_t(row) * K;
            if (rawSelection != nullptr) FsaA3Dma::Store(rawSelection + offset, raw, K);
            FsaA3Dma::Store(logical + offset, tokens, K);
            FsaA3Dma::Store(physical + offset, keys, K);
            FsaA3Dma::Store(reinterpret_cast<__gm__ uint8_t *>(stability) + offset, stable, K);
        }
        return true;
    }
};
}
