#pragma once

#include <cstdint>
#include "fsa_planner_input.h"

namespace FsaBuiltinMetadata {

__simt_callee__ inline int32_t RawCandidate(__gm__ const int32_t *topk, __gm__ const int32_t *queryLengths,
                                            const FsaPlannerInput::Geometry &input, uint32_t row, uint32_t column,
                                            uint32_t shortSequenceThreshold)
{
    int32_t candidate = FsaPlannerInput::ReadToken(topk, queryLengths, input, row, column);
    if (input.format == FsaPlannerInput::Format::Pooled && shortSequenceThreshold != 0 && row < input.realRows &&
        row < input.paddedRows) {
        const int32_t causalLength = queryLengths[static_cast<int64_t>(row) * input.queryLengthStride];
        if (static_cast<int64_t>(causalLength) < shortSequenceThreshold)
            candidate = static_cast<int64_t>(column) < causalLength ? static_cast<int32_t>(column) : -1;
    }
    return candidate;
}

__simt_vf__ __launch_bounds__(256) void Generate(
    __gm__ const int32_t *topk, __gm__ const int32_t *sourceTable, int64_t tableStride, int64_t columnStride,
    __gm__ const void *positions, uint32_t positionBytes, __gm__ const int64_t *inputGenerations,
    __gm__ const int64_t *inputEpoch, __gm__ const int32_t *ends, __gm__ const int64_t *owners,
    __gm__ const int32_t *lengths, __gm__ int32_t *logical, __gm__ int64_t *physical, __gm__ bool *stable,
    __gm__ int32_t *normalizedTable, __gm__ int64_t *bankIdentity, __gm__ bool *bankAllocated, __gm__ bool *bankPayload,
    __gm__ bool *bankReusable, __gm__ int64_t *generation, __gm__ int64_t *epoch, __gm__ int64_t *version,
    __gm__ int8_t *release, __gm__ bool *blocked, __gm__ const int32_t *aggregate, __gm__ int32_t *error,
    __ubuf__ int64_t *scratch, uint32_t batch, uint32_t B, uint32_t T, uint32_t K, uint32_t Q, uint32_t C, uint32_t L,
    uint32_t columns, uint32_t maxRoutes, int64_t hostTokens, uint32_t mutableTail, bool rawInput = false,
    __gm__ const int32_t *sourceQueryLengths = nullptr, uint32_t inputFormat = 1, uint32_t poolSize = 1,
    uint32_t sourceColumns = 0, uint32_t realRows = 0, int64_t sourceRowStride = 0, int64_t sourceColumnStride = 1,
    int64_t queryLengthStride = 1, uint32_t shortSequenceThreshold = 0, __gm__ int64_t *preparedOwners = nullptr,
    __gm__ int32_t *rawSelection = nullptr)
{
    const uint32_t lane = threadIdx.x;
    if (batch >= B) return;
    const FsaPlannerInput::Geometry input{static_cast<FsaPlannerInput::Format>(inputFormat),
                                          poolSize,
                                          sourceColumns,
                                          realRows,
                                          T,
                                          sourceRowStride,
                                          sourceColumnStride,
                                          queryLengthStride};
    if (lane == 0) {
        if (preparedOwners != nullptr) preparedOwners[batch] = 0;
        bool malformed = false;
        int32_t preceding = 0;
        for (uint32_t request = 0; request < B; ++request) {
            const int32_t end = ends[request];
            malformed |= end < preceding || end < 0 || static_cast<int64_t>(end) > T;
            preceding = end;
        }
        const bool positionValid = (positions == nullptr && positionBytes == 0) ||
                                   (positions != nullptr && (positionBytes == 4 || positionBytes == 8));
        bool tableValid = tableStride >= 0 && columnStride >= 0 && columns > 0;
        if (tableValid) {
            const uint64_t rowOffset = static_cast<uint64_t>(B - 1) * tableStride;
            const uint64_t columnOffset = static_cast<uint64_t>(columns - 1) * columnStride;
            tableValid = tableStride <= INT64_MAX / static_cast<int64_t>(B) &&
                         columnStride <= INT64_MAX / static_cast<int64_t>(columns) &&
                         rowOffset <= static_cast<uint64_t>(INT64_MAX) / sizeof(int32_t) &&
                         columnOffset <= static_cast<uint64_t>(INT64_MAX) / sizeof(int32_t) - rowOffset;
        }
        const bool geometryValid = B <= 1024 && T <= 6144 && K > 0 && K <= 2051 && Q > 0 && Q <= 32767 && C > 0 &&
                                   C <= 16384 && L > 0 && maxRoutes > 0 && maxRoutes <= 6 && hostTokens > 0;
        scratch[0] = 0;
        scratch[1] = 0;
        scratch[2] = 0;
        scratch[3] = malformed || !positionValid || !geometryValid || !tableValid;
        scratch[4] = tableValid;
        if (scratch[3] != 0 || preceding != static_cast<int64_t>(T)) asc_atomic_max(error, int32_t{2});
        if (scratch[3] == 0) {
            const int32_t begin = batch == 0 ? 0 : ends[batch - 1];
            const int32_t end = ends[batch];
            const int64_t owner = owners[batch];
            bool invalid = owner < 0 || owner >= Q || static_cast<uint32_t>(end - begin) > maxRoutes;
            if (owner > 0 && owner < Q && end > begin) {
                int32_t previous = 0;
                for (uint32_t other = 0; other < B; ++other) {
                    const int32_t otherEnd = ends[other];
                    invalid |= other != batch && otherEnd > previous && owners[other] == owner;
                    previous = otherEnd;
                }
                if (!invalid) {
                    // Match metadata PREFLIGHT's selected slot, before the
                    // resident identity stage checks the incoming generation.
                    // Physical IDs below are normalized to -1 or a bounded
                    // token, and orphan rows to -1; the adapter's additional
                    // physical-key/orphan checks therefore cannot reject them.
                    if (preparedOwners != nullptr) preparedOwners[batch] = owner;
                    const int64_t incomingGeneration = inputGenerations[owner];
                    invalid |= incomingGeneration < 0;
                    if (!invalid) {
                        const int64_t incomingEpoch = inputEpoch[0];
                        const bool changedGeneration = generation[owner] != incomingGeneration;
                        const bool changedEpoch = epoch[owner] != incomingEpoch;
                        const bool busy = changedGeneration && aggregate[owner] > 0;
                        blocked[owner] = busy;
                        if (busy)
                            asc_atomic_max(error, int32_t{1});
                        else {
                            scratch[0] =
                                static_cast<uint32_t>(changedGeneration) | (static_cast<uint32_t>(changedEpoch) << 1);
                            scratch[1] = incomingGeneration;
                            scratch[2] = incomingEpoch;
                        }
                    }
                }
            }
            if (invalid) asc_atomic_max(error, int32_t{2});
        }
    }
    asc_syncthreads();
    if (scratch[4] != 0) {
        for (uint64_t column = lane; column < columns; column += blockDim.x) {
            const int32_t value =
                sourceTable[static_cast<int64_t>(batch) * tableStride + static_cast<int64_t>(column) * columnStride];
            normalizedTable[static_cast<uint64_t>(batch) * columns + column] = value < -1 ? -1 : value;
            if (value < -1) asc_atomic_max(error, int32_t{2});
        }
    }
    if (scratch[3] != 0) {
        if (batch == 0) {
            for (uint64_t index = lane; index < static_cast<uint64_t>(T) * K; index += blockDim.x) {
                // Malformed metadata still publishes the independent selection.
                // Only batch0 writes this complete range, independent of ends.
                if (rawInput && rawSelection != nullptr)
                    rawSelection[index] =
                        RawCandidate(topk, sourceQueryLengths, input, static_cast<uint32_t>(index / K),
                                     static_cast<uint32_t>(index % K), shortSequenceThreshold);
                logical[index] = -1;
                physical[index] = -1;
                stable[index] = false;
            }
        }
        asc_threadfence();
        return;
    }
    const uint32_t begin = batch == 0 ? 0 : static_cast<uint32_t>(ends[batch - 1]);
    const uint32_t end = static_cast<uint32_t>(ends[batch]);
    const uint32_t clearEnd = batch + 1 == B ? T : end;
    const int64_t owner = owners[batch];
    const int64_t length = lengths[batch];
    for (uint64_t offset = lane; offset < static_cast<uint64_t>(clearEnd - begin) * K; offset += blockDim.x) {
        const uint64_t index = static_cast<uint64_t>(begin) * K + offset;
        const uint32_t row = static_cast<uint32_t>(index / K);
        int32_t token = -1;
        int64_t key = -1;
        int32_t candidate = -1;
        if (rawInput) {
            // Keep this selection before any owner/causal/physical filtering.
            // The same executor reuses candidate for metadata; no cross-core
            // read of rawSelection or second expansion pass is introduced.
            candidate = RawCandidate(topk, sourceQueryLengths, input, row, static_cast<uint32_t>(index % K),
                                     shortSequenceThreshold);
            if (rawSelection != nullptr) rawSelection[index] = candidate;
        }
        if (row < end && owner > 0 && owner < Q && length > 0) {
            if (!rawInput) candidate = topk[index];
            const int64_t causal = length - (end - begin) + (row - begin) + 1;
            bool valid = candidate >= 0 && candidate < length && candidate < causal;
            if (positions != nullptr) {
                const int64_t position = positionBytes == 4
                                             ? static_cast<int64_t>(static_cast<__gm__ const int32_t *>(positions)[row])
                                             : static_cast<__gm__ const int64_t *>(positions)[row];
                valid &= static_cast<int64_t>(candidate) <= position;
            }
            const uint32_t page = candidate >= 0 ? static_cast<uint32_t>(candidate) / 128 : 0;
            if (valid && page < columns) {
                const int64_t mapped =
                    sourceTable[static_cast<int64_t>(batch) * tableStride + static_cast<int64_t>(page) * columnStride];
                if (mapped >= 0) {
                    const int64_t physicalToken = mapped * int64_t{128} + candidate % 128;
                    if (physicalToken >= 0 && physicalToken < hostTokens) {
                        token = candidate;
                        key = physicalToken;
                    }
                }
            }
        }
        logical[index] = token;
        physical[index] = key;
        stable[index] = token >= 0 && static_cast<int64_t>(token) < length - mutableTail;
    }
    const uint32_t flags = static_cast<uint32_t>(scratch[0]);
    for (uint64_t position = lane; flags != 0 && position < static_cast<uint64_t>(L) * C; position += blockDim.x) {
        const uint64_t bank =
            (position / C) * (static_cast<uint64_t>(Q) * C + 1) + static_cast<uint64_t>(owner) * C + position % C;
        if ((flags & 1U) != 0) {
            bankIdentity[bank] = -1;
            bankAllocated[bank] = false;
            bankPayload[bank] = false;
        }
        bankReusable[bank] = false;
    }
    asc_threadfence();
    asc_syncthreads();
    if (lane == 0 && flags != 0) {
        generation[owner] = scratch[1];
        epoch[owner] = scratch[2];
        version[owner] =
            static_cast<int64_t>(static_cast<uint64_t>(version[owner]) + static_cast<uint64_t>((flags & 1U) != 0) +
                                 static_cast<uint64_t>((flags & 2U) != 0));
        if ((flags & 1U) != 0) release[owner] = 0;
    }
    asc_threadfence();
}

}  // namespace FsaBuiltinMetadata
