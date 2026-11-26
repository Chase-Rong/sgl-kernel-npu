#pragma once
#include "simt_stage_cache.h"

namespace SharedExecutionAdapter {

__simt_callee__ inline uint32_t Sum(__ubuf__ uint32_t *scratch, uint32_t value)
{
    uint32_t lane = threadIdx.x;
    scratch[lane] = value;
    asc_syncthreads();
    for (uint32_t step = 128; step > 0; step >>= 1) {
        if (lane < step) scratch[lane] += scratch[lane + step];
        asc_syncthreads();
    }
    uint32_t result = scratch[0];
    asc_syncthreads();
    return result;
}

__simt_vf__ __launch_bounds__(256) void Preflight(__gm__ const int64_t *keys, __gm__ const int32_t *ends,
                                                  __gm__ const int64_t *owners, __gm__ const int64_t *generations,
                                                  __gm__ int32_t *error, __gm__ int64_t *prepared,
                                                  __gm__ int64_t *selectedGenerations, __ubuf__ uint32_t *scratch,
                                                  uint32_t batch, uint32_t batches, uint32_t rows, uint32_t topk,
                                                  uint32_t requests, uint32_t routes)
{
    uint32_t lane = threadIdx.x;
    int32_t previous = 0, begin = 0, end = 0;
    bool malformed = false;
    for (uint32_t index = 0; index < batches; ++index) {
        int32_t value = ends[index];
        malformed |= value < 0 || value > rows || value < previous;
        int32_t clamped = value < 0 ? 0 : (value > rows ? rows : value);
        int32_t next = clamped > previous ? clamped : previous;
        if (index == batch) {
            begin = previous;
            end = next;
        }
        previous = next;
    }
    int64_t owner = owners[batch];
    bool validOwner = owner > 0 && owner < requests;
    uint32_t occurrences = 0;
    int32_t prior = 0;
    for (uint32_t index = 0; index < batches; ++index) {
        int32_t value = ends[index];
        int32_t clamped = value < 0 ? 0 : (value > rows ? rows : value);
        int32_t next = clamped > prior ? clamped : prior;
        occurrences += owners[index] == owner && next > prior;
        prior = next;
    }
    uint32_t bad =
        malformed || end - begin > routes || owner < 0 || owner >= requests || (validOwner && occurrences > 1);
    for (uint32_t position = previous * topk + lane; position < rows * topk; position += blockDim.x)
        bad |= keys[position] != -1;
    if (validOwner)
        for (uint32_t position = begin * topk + lane; position < end * topk; position += blockDim.x)
            bad |= keys[position] < -1 || keys[position] == INT64_MAX;
    bool invalid = Sum(scratch, bad) != 0;
    if (lane == 0) {
        int64_t selected = validOwner && end > begin && !invalid ? owner : 0;
        prepared[batch] = selected;
        selectedGenerations[batch] = generations[selected];
        if (invalid) asc_atomic_max(error, int32_t{2});
    }
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(256) void Inputs(__gm__ const int64_t *owners, __gm__ const int32_t *rowBatch,
                                               __gm__ const int32_t *logical, __gm__ const int32_t *rowUnion,
                                               __gm__ const bool *active, __gm__ const int64_t *generation,
                                               __gm__ const int64_t *epoch, __gm__ const int64_t *version,
                                               __gm__ const int64_t *serial, __gm__ int64_t *identity,
                                               __gm__ int64_t *nativeOwners, __gm__ int32_t *nativeRows,
                                               __gm__ int32_t *nativeLogical, __gm__ int32_t *nativeUnion,
                                               uint32_t batches, uint32_t rows, uint32_t topk, uint32_t requests,
                                               int64_t instance, int64_t layer, uint32_t start, uint32_t stride)
{
    for (uint32_t batch = start + threadIdx.x; batch < batches; batch += stride) {
        int64_t owner = owners[batch];
        bool valid = owner > 0 && owner < requests && active[owner];
        nativeOwners[batch] = valid ? owner : 0;
        for (uint32_t field = 0; field < 9; ++field) {
            int64_t value = -1;
            if (valid) {
                if (field == 0)
                    value = 0x485350335631LL;
                else if (field == 1)
                    value = instance;
                else if (field == 2)
                    value = layer;
                else if (field == 3)
                    value = owner;
                else if (field == 4)
                    value = generation[owner];
                else if (field == 5)
                    value = epoch[owner];
                else if (field == 8)
                    value = version[owner];
                else
                    value = serial[owner];
            }
            identity[batch * 9 + field] = value;
        }
    }
    for (uint32_t position = start + threadIdx.x; position < rows * topk; position += stride) {
        uint32_t row = position / topk;
        int32_t original = rowBatch[row];
        uint32_t batch = original < 0 ? 0 : (original >= batches ? batches - 1 : original);
        int64_t owner = owners[batch];
        bool valid = original >= 0 && owner > 0 && owner < requests && active[owner];
        nativeLogical[position] = valid ? logical[position] : -1;
        nativeUnion[position] = valid ? rowUnion[position] : -1;
        if (position % topk == 0) nativeRows[row] = valid ? original : -1;
    }
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(256) void Complete(__gm__ const int64_t *owners, __gm__ const int64_t *identity,
                                                 __gm__ const int64_t *completion, __gm__ const int32_t *status,
                                                 __gm__ const int32_t *ready, __gm__ const int32_t *counts,
                                                 __gm__ const bool *active, __gm__ const bool *terminal,
                                                 __gm__ const int64_t *serial, __gm__ const int64_t *currentSerial,
                                                 __gm__ const int32_t *inflight, __gm__ bool *payload,
                                                 __gm__ bool *reusable, __gm__ int32_t *error, __gm__ bool *success,
                                                 __ubuf__ uint32_t *scratch, uint32_t request, uint32_t batches,
                                                 uint32_t requests, uint32_t width, uint32_t capacity)
{
#if defined(FSA_V4_SIMT_CACHE) && FSA_V4_SIMT_CACHE
    FsaSimtStageCache::Begin(error);
#endif
    uint32_t lane = threadIdx.x;
    uint32_t occurrences = 0, selectedBatch = 0;
    bool statusError = false;
    for (uint32_t batch = 0; batch < batches; ++batch) {
        statusError |= status[batch] != 0;
        bool matches = request > 0 && owners[batch] == request && active[request];
        occurrences += matches;
        if (matches) selectedBatch = batch;
    }
    uint32_t bad = occurrences != 1;
    if (occurrences == 1) {
        bad |= status[selectedBatch] != 0;
        for (uint32_t field = lane; field < 9; field += blockDim.x)
            bad |= identity[selectedBatch * 9 + field] != completion[selectedBatch * 9 + field];
        int32_t count = counts[selectedBatch];
        for (uint32_t entry = lane; entry < width; entry += blockDim.x)
            if (static_cast<int64_t>(entry) < count) bad |= ready[selectedBatch * width + entry] != 2;
    }
    bool successful = Sum(scratch, bad) == 0;
    bool executing =
        active[request] && !terminal[request] && serial[request] == currentSerial[request] && inflight[request] > 0;
    bool failed = executing && !successful;
    for (uint32_t slot = lane; failed && slot < capacity; slot += blockDim.x) {
        payload[request * capacity + slot] = false;
        reusable[request * capacity + slot] = false;
    }
    if (lane == 0) {
        success[request] = successful;
        if (statusError || failed) asc_atomic_max(error, int32_t{8});
    }
    asc_threadfence();
}
}  // namespace SharedExecutionAdapter
