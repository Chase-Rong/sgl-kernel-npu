#include "control_runtime.h"
#pragma once
#include "stage_cache.h"

namespace SharedExecutionAdapter {

constexpr uint32_t kReadyTileEntries = 2048;
constexpr uint32_t kReadyTileBytes = 3 * kReadyTileEntries * sizeof(int32_t) + 32;

struct ReadyTile {
#ifdef RESIDENT_LIFECYCLE_CPU_TEST
    int32_t values[kReadyTileEntries];
#else
    AscendC::LocalTensor<int32_t> storage;
    __ubuf__ int32_t *values;
    __aicore__ explicit ReadyTile(AscendC::LocalTensor<int32_t> buffer) :
        storage(buffer), values((__ubuf__ int32_t *)buffer.GetPhyAddr()) {}
#endif

    __aicore__ inline void Load(__gm__ const int32_t *source, uint32_t count) {
#ifdef RESIDENT_LIFECYCLE_CPU_TEST
        for (uint32_t entry = 0; entry < count; ++entry) values[entry] = source[entry];
#else
        using namespace AscendC;
        AscendC::GlobalTensor<int32_t> global;
        global.SetGlobalBuffer(const_cast<__gm__ int32_t *>(source));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID7);
        AscendC::DataCopyPad(storage, global,
            AscendC::DataCopyExtParams{1, count * 4, 0, 0, 0},
            AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID7);
#endif
    }

    __aicore__ inline bool AllReady(uint32_t count) {
        if (count == 0) return true;
#if defined(RESIDENT_LIFECYCLE_CPU_TEST) || defined(FSA_A3_CONTROL_CPU_TEST)
        bool ready = true;
        for (uint32_t entry = 0; entry < count; ++entry) ready &= values[entry] == 2;
        return ready;
#else
        using namespace AscendC;
        auto converted = storage[kReadyTileEntries].ReinterpretCast<float>();
        auto temporary = storage[2 * kReadyTileEntries].ReinterpretCast<float>();
        auto result = storage[3 * kReadyTileEntries].ReinterpretCast<float>();
        SetFlag<HardEvent::S_V>(EVENT_ID7);
        WaitFlag<HardEvent::S_V>(EVENT_ID7);
        Cast(converted, storage, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Adds(converted, converted, -2.0f, count);
        PipeBarrier<PIPE_V>();
        Abs(converted, converted, count);
        PipeBarrier<PIPE_V>();
        ReduceMax(result, converted, temporary, static_cast<int32_t>(count), false);
        SetFlag<HardEvent::V_S>(EVENT_ID7);
        WaitFlag<HardEvent::V_S>(EVENT_ID7);
        return result.GetValue(0) == 0.0f;
#endif
    }
};

__aicore__ inline uint32_t Sum(__ubuf__ uint32_t *scratch, uint32_t value) {
    scratch[0] = value;
    return value;
}

__aicore__ inline void Preflight(
    __gm__ const int64_t *keys, __gm__ const int32_t *ends,
    __gm__ const int64_t *owners, __gm__ const int64_t *generations,
    __gm__ int32_t *error, __gm__ int64_t *prepared,
    __gm__ int64_t *selectedGenerations, __ubuf__ uint32_t *scratch,
    uint32_t batch, uint32_t batches, uint32_t rows, uint32_t topk,
    uint32_t requests, uint32_t routes) {
    uint32_t lane = 0U;
    int32_t previous = 0, begin = 0, end = 0;
    bool malformed = false;
    for (uint32_t index = 0; index < batches; ++index) {
        int32_t value = ends[index];
        malformed |= value < 0 || value > rows || value < previous;
        int32_t clamped = value < 0 ? 0 : (value > rows ? rows : value);
        int32_t next = clamped > previous ? clamped : previous;
        if (index == batch) { begin = previous; end = next; }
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
    uint32_t bad = malformed || end - begin > routes || owner < 0 || owner >= requests ||
        (validOwner && occurrences > 1);
    for (uint32_t position = previous * topk + lane; position < rows * topk; position += 1U)
        bad |= keys[position] != -1;
    if (validOwner)
        for (uint32_t position = begin * topk + lane; position < end * topk; position += 1U)
            bad |= keys[position] < -1 || keys[position] == INT64_MAX;
    bool invalid = Sum(scratch, bad) != 0;
    if (lane == 0) {
        int64_t selected = validOwner && end > begin && !invalid ? owner : 0;
        prepared[batch] = selected;
        selectedGenerations[batch] = generations[selected];
        if (invalid) FsaA3Control::ExclusiveMax(error, int32_t{2});
    }
    FsaA3Control::Fence();
}

__aicore__ inline void Inputs(
    __gm__ const int64_t *owners, __gm__ const int32_t *rowBatch,
    __gm__ const int32_t *logical, __gm__ const int32_t *rowUnion,
    __gm__ const bool *active, __gm__ const int64_t *generation,
    __gm__ const int64_t *epoch, __gm__ const int64_t *version,
    __gm__ const int64_t *serial, __gm__ int64_t *identity,
    __gm__ int64_t *nativeOwners, __gm__ int32_t *nativeRows,
    __gm__ int32_t *nativeLogical, __gm__ int32_t *nativeUnion,
    uint32_t batches, uint32_t rows, uint32_t topk, uint32_t requests,
    int64_t instance, int64_t layer, uint32_t start, uint32_t stride) {
    for (uint32_t batch = start + 0U; batch < batches; batch += stride) {
        int64_t owner = owners[batch];
        bool valid = owner > 0 && owner < requests && active[owner];
        nativeOwners[batch] = valid ? owner : 0;
        for (uint32_t field = 0; field < 9; ++field) {
            int64_t value = -1;
            if (valid) {
                if (field == 0) value = 0x485350335631LL;
                else if (field == 1) value = instance;
                else if (field == 2) value = layer;
                else if (field == 3) value = owner;
                else if (field == 4) value = generation[owner];
                else if (field == 5) value = epoch[owner];
                else if (field == 8) value = version[owner];
                else value = serial[owner];
            }
            identity[batch * 9 + field] = value;
        }
    }
    for (uint32_t position = start + 0U; position < rows * topk; position += stride) {
        uint32_t row = position / topk;
        int32_t original = rowBatch[row];
        uint32_t batch = original < 0 ? 0 : (original >= batches ? batches - 1 : original);
        int64_t owner = owners[batch];
        bool valid = original >= 0 && owner > 0 && owner < requests && active[owner];
        nativeLogical[position] = valid ? logical[position] : -1;
        nativeUnion[position] = valid ? rowUnion[position] : -1;
        if (position % topk == 0) nativeRows[row] = valid ? original : -1;
    }
    FsaA3Control::Fence();
}

struct CompletionInspection {
    bool successful;
    bool executing;
};

__aicore__ inline CompletionInspection InspectCompletion(
    __gm__ const int64_t *owners, __gm__ const int64_t *identity,
    __gm__ const int64_t *completion, __gm__ const int32_t *status,
    __gm__ const int32_t *ready, __gm__ const int32_t *counts,
    __gm__ const bool *active, __gm__ const bool *terminal,
    __gm__ const int64_t *serial, __gm__ const int64_t *currentSerial,
    __gm__ const int32_t *inflight,
    __ubuf__ uint32_t *scratch, uint32_t request, uint32_t batches,
    uint32_t requests, uint32_t width, uint32_t capacity, ReadyTile *readyTile = nullptr,
    uint32_t localReceipt = UINT32_MAX, bool readyChecked = false) {
    uint32_t lane = 0U;
    uint32_t occurrences = 0, selectedBatch = 0;
    for (uint32_t batch = 0; batch < batches; ++batch) {
        bool matches = request > 0 && owners[batch] == request && active[request];
        occurrences += matches;
        if (matches) selectedBatch = batch;
    }
    const bool inspect = occurrences == 1 && (localReceipt == UINT32_MAX || selectedBatch == localReceipt);
    uint32_t bad = !inspect;
    if (inspect) {
        bad |= status[selectedBatch] != 0;
        for (uint32_t field = lane; field < 9; field += 1U)
            bad |= identity[selectedBatch * 9 + field] != completion[selectedBatch * 9 + field];
        int32_t count = counts[selectedBatch];
        bad |= count < 0 || count > static_cast<int64_t>(width) ||
            count > static_cast<int64_t>(capacity);
        const uint32_t selected = count > 0 ?
            (static_cast<uint64_t>(count) < width ? static_cast<uint32_t>(count) : width) : 0U;
        if (!readyChecked) {
            if (readyTile != nullptr) {
                for (uint32_t begin = 0; begin < selected; begin += kReadyTileEntries) {
                    const uint32_t count = selected - begin < kReadyTileEntries ?
                        selected - begin : kReadyTileEntries;
                    readyTile->Load(ready + selectedBatch * width + begin, count);
                    bad |= !readyTile->AllReady(count);
                }
            } else {
                for (uint32_t entry = lane; entry < selected; entry += 1U)
                    bad |= ready[selectedBatch * width + entry] != 2;
            }
        }
    }
    const bool successful = Sum(scratch, bad) == 0;
    bool executing = active[request] && !terminal[request] &&
        serial[request] == currentSerial[request] && inflight[request] > 0;
    return {successful, executing};
}

__aicore__ inline void Complete(
    __gm__ const int64_t *owners, __gm__ const int64_t *identity,
    __gm__ const int64_t *completion, __gm__ const int32_t *status,
    __gm__ const int32_t *ready, __gm__ const int32_t *counts,
    __gm__ const bool *active, __gm__ const bool *terminal,
    __gm__ const int64_t *serial, __gm__ const int64_t *currentSerial,
    __gm__ const int32_t *inflight, __gm__ bool *payload,
    __gm__ bool *reusable, __gm__ int32_t *error, __gm__ bool *success,
    __ubuf__ uint32_t *scratch, uint32_t request, uint32_t batches,
    uint32_t requests, uint32_t width, uint32_t capacity, ReadyTile *readyTile = nullptr) {
    FsaA3StageCache::Begin(error);
    const uint32_t lane = 0U;
    const auto inspection = InspectCompletion(owners, identity, completion, status, ready, counts,
        active, terminal, serial, currentSerial, inflight, scratch,
        request, batches, requests, width, capacity, readyTile);
    const bool executing = inspection.executing, successful = inspection.successful;
    bool failed = executing && !successful;
    for (uint32_t slot = lane; failed && slot < capacity; slot += 1U) {
        payload[request * capacity + slot] = false;
        reusable[request * capacity + slot] = false;
    }
    if (lane == 0) {
        success[request] = successful;
        if (failed) FsaA3Control::ExclusiveMax(error, int32_t{8});
    }
    FsaA3Control::Fence();
}
}
