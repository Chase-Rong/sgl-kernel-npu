#include "control_runtime.h"
#pragma once
#include "shared_execution_stages.h"
#include "resident_lifecycle_device.h"
#include "../../fsa_attention/op_kernel/arch35/fsa_prepared_plan.h"
#ifndef FSA_A3_CONTROL_CPU_TEST
#include "fsa_consumer_prepare_device.h"
#include "fsa_finish_kernel.h"
#endif

namespace CheckedResidentCompleteStages {
struct PendingPublication;
struct OwnerTail;
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
constexpr uint32_t kParallelReportOffset = 2048;
constexpr uint32_t kParallelReportWords = 16;
constexpr uint32_t kParallelReportMagic = 0x50554239;
constexpr uint32_t kPublicationTile = SharedExecutionAdapter::kReadyTileBytes >
    ResidentLifecycle::kPublicationTileBytes ? SharedExecutionAdapter::kReadyTileBytes :
    ResidentLifecycle::kPublicationTileBytes;
#ifndef FSA_A3_CONTROL_CPU_TEST
static_assert(FsaConsumerDma::PostWriter::kScratchBytes <= kPublicationTile);
#endif

__aicore__ inline uint64_t PublicationAlign32(uint64_t bytes) {
    return (bytes + 31) / 32 * 32;
}

__aicore__ inline uint64_t PublicationUbBytes(uint32_t selected, uint32_t capacity,
    uint32_t directoryWidth, uint32_t tileBytes, bool localDirectory, bool localIdentity) {
    return PublicationAlign32((uint64_t(localDirectory ? selected : capacity) + 8) * 4) +
        PublicationAlign32(tileBytes) + PublicationAlign32(3 * uint64_t(capacity) + 96) +
        PublicationAlign32(kParallelReportWords * 4) +
        (localDirectory ? PublicationAlign32(uint64_t(directoryWidth) * 4) : 0) +
        (localIdentity ? PublicationAlign32(uint64_t(capacity) * 8) : 0);
}

__aicore__ inline __gm__ uint32_t *PublicationReport(GM_ADDR membership, uint32_t batch) {
    return reinterpret_cast<__gm__ uint32_t *>(membership +
        int64_t(batch) * FsaPreparedPlan::kMembershipInt16Stride * sizeof(int16_t) + kParallelReportOffset);
}

__aicore__ inline void CollectPublishedOwners(GM_ADDR membership, GM_ADDR owners,
    uint32_t batches, uint32_t requests, LocalTensor<uint32_t> reports,
    LocalTensor<uint32_t> published) {
    constexpr uint32_t reportBytes = kParallelReportWords * sizeof(uint32_t);
    constexpr uint32_t maxBatches = kParallelReportOffset / (3 * sizeof(int32_t));
    static_assert(maxBatches * reportBytes <= kPublicationTile);
    FsaA3Dma::Fill32(published, (requests + 31) / 32, 0);
    auto values = reinterpret_cast<__ubuf__ uint32_t *>(reports.GetPhyAddr());
#ifdef FSA_A3_CONTROL_CPU_TEST
    for (uint32_t batch = 0; batch < batches; ++batch) {
        const auto source = PublicationReport(membership, batch);
        for (uint32_t field = 0; field < kParallelReportWords; ++field)
            values[batch * kParallelReportWords + field] = source[field];
    }
#else
    constexpr uint32_t rowBytes = FsaPreparedPlan::kMembershipInt16Stride * sizeof(int16_t);
    GlobalTensor<uint32_t> source;
    source.SetGlobalBuffer(PublicationReport(membership, 0));
    SetFlag<HardEvent::S_MTE2>(EVENT_ID6);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID6);
    DataCopyPad(reports, source,
        DataCopyExtParams{static_cast<uint16_t>(batches), reportBytes, rowBytes - reportBytes, 0, 0},
        DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
#endif
    const auto ownerList = reinterpret_cast<__gm__ const int64_t *>(owners);
    const auto publishedBits = reinterpret_cast<__ubuf__ uint32_t *>(published.GetPhyAddr());
    for (uint32_t batch = 0; batch < batches; ++batch) {
        const auto report = values + batch * kParallelReportWords;
        const uint32_t owner = report[1];
        if (report[0] == kParallelReportMagic && report[2] == 1 &&
            owner > 0 && owner < requests && ownerList[batch] == owner)
            publishedBits[owner / 32] |= 1U << (owner % 32);
    }
}

struct PublicationScratch {
    TBuf<TPosition::VECCALC> indices, tile, bank, report, directory, identity;

    __aicore__ inline void Init(TPipe &pipe, uint32_t selected, uint32_t capacity,
        uint32_t directoryWidth, bool localDirectory, bool localIdentity) {
        pipe.InitBuffer(indices, ((localDirectory ? selected : capacity) + 8) * sizeof(uint32_t));
        pipe.InitBuffer(tile, kPublicationTile);
        pipe.InitBuffer(bank, 3 * capacity + 96);
        pipe.InitBuffer(report, kParallelReportWords * sizeof(uint32_t));
        if (localDirectory) pipe.InitBuffer(directory, directoryWidth * sizeof(int32_t));
        if (localIdentity) pipe.InitBuffer(identity, capacity * sizeof(int64_t));
    }
};

struct PendingPublication {
    PublicationScratch storage;
    ResidentLifecycle::OwnerPublicationResult edits{};
    bool ready = false;
};

struct OwnerTail {
    GM_ADDR ends;
    GM_ADDR misses;
    GM_ADDR counters;
    GM_ADDR requests;
    GM_ADDR attentionRows;
    GM_ADDR output;
    uint32_t queryRows, heads;
};

__aicore__ inline bool ParallelEligible(GM_ADDR membership, uint32_t rows, uint32_t capacity,
    GM_ADDR directoryEntries, GM_ADDR directoryControl, uint32_t directoryWidth) {
    if (membership == nullptr || rows == 0 ||
        3 * uint64_t(rows) * sizeof(int32_t) > kParallelReportOffset || capacity % 32 != 0 ||
        directoryEntries == nullptr || directoryControl == nullptr ||
        !ResidentDirectory::ValidShape(capacity, directoryWidth)) return false;
    if (rows > 1) return true;
    const int32_t mode = reinterpret_cast<__gm__ const int32_t *>(membership)[2];
    return mode == (FsaPreparedPlan::kPreparedMagic | FsaPreparedPlan::kInlineUnique) ||
        mode == (FsaPreparedPlan::kPreparedMagic | FsaPreparedPlan::kPreloadShared);
}

#ifndef RESIDENT_LIFECYCLE_CPU_TEST
__aicore__ inline void PreparePending(TPipe &pipe, PendingPublication &pending, uint32_t batch,
    GM_ADDR owners, GM_ADDR keys, GM_ADDR slots, GM_ADDR cacheable, GM_ADDR counts,
    GM_ADDR identity, GM_ADDR allocated, GM_ADDR payload, GM_ADDR reusable, GM_ADDR blocked,
    GM_ADDR serial, GM_ADDR currentGeneration, GM_ADDR currentEpoch, GM_ADDR currentVersion,
    GM_ADDR directoryEntries, GM_ADDR directoryControl, GM_ADDR membership,
    uint32_t rows, uint32_t topk, uint32_t requests, uint32_t capacity, uint32_t layer,
    uint32_t directoryWidth) {
    if (!ParallelEligible(membership, rows, capacity, directoryEntries, directoryControl, directoryWidth)) return;
    const int64_t owner = ((__gm__ const int64_t *)owners)[batch];
    const int32_t selected = ((__gm__ const int32_t *)counts)[batch];
    if (owner <= 0 || owner >= requests || selected < 0 || selected > topk || selected > capacity ||
        uint32_t(selected) < ResidentLifecycle::IdentityMissThreshold(capacity) ||
        ((__gm__ const bool *)blocked)[owner] ||
        PublicationUbBytes(selected, capacity, directoryWidth, kPublicationTile, true, true) > 192 * 1024) return;
    uint32_t matches = 0;
    for (uint32_t index = 0; index < rows; ++index)
        matches += ((__gm__ const int64_t *)owners)[index] == owner;
    if (matches != 1) return;
    auto control = (__gm__ int64_t *)directoryControl + owner * ResidentDirectory::kControlWidth;
    if (!ResidentDirectory::Match(control,
        ((__gm__ const int64_t *)currentGeneration)[owner], ((__gm__ const int64_t *)currentEpoch)[owner],
        ((__gm__ const int64_t *)currentVersion)[owner],
        static_cast<int64_t>(static_cast<uint64_t>(((__gm__ const int64_t *)serial)[owner]) - 1))) return;
    PipeBarrier<PIPE_ALL>();
    pipe.Reset();
    auto &storage = pending.storage;
    storage.Init(pipe, selected, capacity, directoryWidth, true, true);
    const uint64_t offset = ResidentLifecycle::BankOffset(layer, owner, 0, requests, capacity);
    ResidentLifecycle::ParallelPublication bank(storage.bank.Get<uint8_t>(), capacity);
    ResidentLifecycle::OwnerIdentity ownerIdentity(storage.identity.Get<int64_t>());
    ResidentLifecycle::PublicationTile tile(storage.tile.Get<uint8_t>());
    bank.Load((__gm__ const bool *)allocated + offset, (__gm__ const bool *)payload + offset,
        (__gm__ const bool *)reusable + offset, control, true);
    ownerIdentity.Load((__gm__ const int64_t *)identity + offset, capacity);
    const auto directory = storage.directory.Get<int32_t>();
    FsaA3LocalDirectory::Load(directory, (__gm__ const int32_t *)directoryEntries + owner * directoryWidth,
        directoryWidth, capacity);
    pending.edits = ResidentLifecycle::EditOwnerLocal((__gm__ const int64_t *)keys, (__gm__ const int64_t *)slots,
        (__gm__ const bool *)cacheable, (__ubuf__ uint32_t *)storage.indices.Get<uint32_t>().GetPhyAddr(),
        batch * topk, selected, owner, requests, capacity, directoryWidth, tile, bank,
        (__ubuf__ int32_t *)directory.GetPhyAddr(), ownerIdentity.values);
    pending.ready = true;
}
#endif

#ifndef FSA_A3_CONTROL_CPU_TEST
__aicore__ inline bool OwnerPostAndFinish(const OwnerTail &tail,
    LocalTensor<uint8_t> storage, GM_ADDR expected, GM_ADDR completion, GM_ADDR status,
    GM_ADDR ready, GM_ADDR selectedCounts, GM_ADDR membership, uint32_t batch,
    uint32_t rows, uint32_t topk, uint32_t capacity) {
    const FsaConsumerDma::PostWriter writer{storage, true};
    const auto mode = ((__gm__ const int32_t *)membership)[2 * rows + batch];
    bool readyChecked = false;
    if (mode == (FsaPreparedPlan::kPreparedMagic | FsaPreparedPlan::kPreloadShared)) {
        FsaConsumer::PreparedSharedPost((__gm__ const int32_t *)selectedCounts,
            (__gm__ int32_t *)status, (__gm__ const int64_t *)tail.counters, batch, topk, capacity, writer);
    } else {
        readyChecked = FsaConsumer::Post((__gm__ const int32_t *)tail.ends,
            (__gm__ const int32_t *)selectedCounts, (__gm__ const bool *)tail.misses,
            (__gm__ int32_t *)ready, (__gm__ int32_t *)status, (__gm__ int64_t *)tail.counters,
            (__gm__ const int16_t *)membership,
            (__ubuf__ uint32_t *)storage.ReinterpretCast<uint32_t>().GetPhyAddr(), batch, rows,
            tail.queryRows, topk, capacity, writer);
    }
    FsaA3Control::Flush(status);
    if (((__gm__ const int64_t *)tail.requests)[batch] > 0 && ((__gm__ const int32_t *)status)[batch] == 0) {
        auto receipt = storage.ReinterpretCast<int64_t>();
        FsaA3Dma::Load(receipt, (__gm__ const int64_t *)expected + uint64_t(batch) * 9, 9);
        FsaA3Dma::Store((__gm__ int64_t *)completion + uint64_t(batch) * 9, receipt, 9);
    }
    return readyChecked;
}
#endif

__aicore__ inline void ParallelSuccess(TPipe &pipe,
    GM_ADDR active, GM_ADDR generation, GM_ADDR epoch, GM_ADDR version, GM_ADDR serial,
    GM_ADDR terminal, GM_ADDR owners, GM_ADDR keys, GM_ADDR slots, GM_ADDR cacheable,
    GM_ADDR identity, GM_ADDR allocated, GM_ADDR payload, GM_ADDR reusable,
    GM_ADDR currentGeneration, GM_ADDR currentEpoch, GM_ADDR currentVersion,
    GM_ADDR release, GM_ADDR blocked, GM_ADDR inflight, GM_ADDR currentSerial,
    GM_ADDR checkedEpoch, GM_ADDR counts, uint32_t rows, uint32_t topk,
    uint32_t requests, uint32_t capacity, uint32_t layer, uint32_t checkEpoch,
    GM_ADDR directoryEntries, GM_ADDR directoryControl, uint32_t directoryWidth,
    GM_ADDR adapterOwners, GM_ADDR expected, GM_ADDR completion, GM_ADDR status,
    GM_ADDR ready, GM_ADDR selectedCounts, GM_ADDR reportMembership,
    uint32_t firstWorker, PendingPublication *pending, const OwnerTail *tail) {
#ifndef RESIDENT_LIFECYCLE_CPU_TEST
    if ASCEND_IS_AIC { return; }
    if (GetBlockIdx() < firstWorker) return;
    const uint32_t worker = GetBlockIdx() - firstWorker, workers = 2 * GetBlockNum();
    if (worker >= rows) return;
    FsaA3Control::Flush(identity);
    uint32_t maximumSelected = 0;
    for (uint32_t batch = worker; batch < rows; batch += workers) {
        const int32_t selected = reinterpret_cast<__gm__ const int32_t *>(counts)[batch];
        const uint32_t safe = selected < 0 || uint32_t(selected) > capacity ? capacity : uint32_t(selected);
        if (safe > maximumSelected) maximumSelected = safe;
    }
    const bool localDirectory = maximumSelected != 0 &&
        uint64_t(directoryWidth) * 4 + uint64_t(maximumSelected + 8) * 4 +
            kPublicationTile + 3 * uint64_t(capacity) + 160 <= 192 * 1024;
    const bool localIdentity = localDirectory && maximumSelected >= ResidentLifecycle::IdentityMissThreshold(capacity) &&
        PublicationUbBytes(maximumSelected, capacity, directoryWidth, kPublicationTile, true, true) <= 192 * 1024;
    const bool precomputed = pending != nullptr && pending->ready;
    PublicationScratch regularStorage;
    auto &storage = precomputed ? pending->storage : regularStorage;
    if (!precomputed) storage.Init(pipe, maximumSelected, capacity, directoryWidth, localDirectory, localIdentity);
    auto scratch = storage.indices.Get<uint32_t>();
    auto report = storage.report.Get<uint32_t>();
    SharedExecutionAdapter::ReadyTile readyTile(storage.tile.Get<int32_t>());
    ResidentLifecycle::PublicationTile tile(storage.tile.Get<uint8_t>());
    ResidentLifecycle::ParallelPublication bank(storage.bank.Get<uint8_t>(), capacity);
    for (uint32_t batch = worker; batch < rows; batch += workers) {
        uint32_t localReceipt = UINT32_MAX;
        bool readyChecked = false;
#ifndef FSA_A3_CONTROL_CPU_TEST
        if (tail != nullptr) {
            localReceipt = batch;
            readyChecked = OwnerPostAndFinish(*tail, storage.tile.Get<uint8_t>(), expected, completion,
                status, ready, selectedCounts, reportMembership, batch, rows, topk, capacity);
            FsaA3Control::Flush(completion);
        }
#endif
        for (uint32_t field = 0; field < kParallelReportWords; ++field) report.SetValue(field, 0);
        report.SetValue(0, kParallelReportMagic);
        const int64_t owner = reinterpret_cast<__gm__ const int64_t *>(owners)[batch];
        report.SetValue(1, owner > 0 && owner < requests ? static_cast<uint32_t>(owner) : 0);
        if (owner > 0 && owner < requests) {
            const auto inspection = SharedExecutionAdapter::InspectCompletion(
                (__gm__ const int64_t *)adapterOwners, (__gm__ const int64_t *)expected,
                (__gm__ const int64_t *)completion, (__gm__ const int32_t *)status,
                (__gm__ const int32_t *)ready, (__gm__ const int32_t *)selectedCounts,
                (__gm__ const bool *)active, (__gm__ const bool *)terminal,
                (__gm__ const int64_t *)serial, (__gm__ const int64_t *)currentSerial,
                (__gm__ const int32_t *)inflight, (__ubuf__ uint32_t *)scratch.GetPhyAddr(),
                owner, rows, requests, topk, capacity, &readyTile, localReceipt, readyChecked);
            uint32_t matches = precomputed ? 1 : 0;
            if (!precomputed)
                for (uint32_t other = 0; other < rows; ++other)
                    matches += reinterpret_cast<__gm__ const int64_t *>(owners)[other] == owner;
            const int32_t count = reinterpret_cast<__gm__ const int32_t *>(counts)[batch];
            const bool eligible = inspection.successful && matches == 1 && count >= 0 &&
                count <= topk && count <= capacity && ResidentLifecycle::Publish(
                    inspection.executing, true, ((__gm__ const int64_t *)generation)[owner],
                    ((__gm__ const int64_t *)currentGeneration)[owner], ((__gm__ const int64_t *)epoch)[owner],
                    ((__gm__ const int64_t *)currentEpoch)[owner], ((__gm__ const int64_t *)version)[owner],
                    ((__gm__ const int64_t *)currentVersion)[owner], ((__gm__ const int8_t *)release)[owner],
                    checkEpoch != 0, checkEpoch ? ((__gm__ const int64_t *)checkedEpoch)[0] : 0);
            auto control = (__gm__ int64_t *)directoryControl + owner * ResidentDirectory::kControlWidth;
            const bool indexed = eligible && ResidentDirectory::Match(control,
                ((__gm__ const int64_t *)currentGeneration)[owner], ((__gm__ const int64_t *)currentEpoch)[owner],
                ((__gm__ const int64_t *)currentVersion)[owner],
                static_cast<int64_t>(static_cast<uint64_t>(((__gm__ const int64_t *)serial)[owner]) - 1));
            if (indexed) {
                const uint64_t offset = ResidentLifecycle::BankOffset(layer, owner, 0, requests, capacity);
                auto ownerIdentity = (__gm__ int64_t *)identity + offset;
                auto ownerAllocated = (__gm__ bool *)allocated + offset;
                auto ownerPayload = (__gm__ bool *)payload + offset;
                auto ownerReusable = (__gm__ bool *)reusable + offset;
                if (!precomputed) bank.Load(ownerAllocated, ownerPayload, ownerReusable, control, count != 0);
                auto ownerDirectory = (__gm__ int32_t *)directoryEntries + owner * directoryWidth;
                __ubuf__ int32_t *directory = nullptr;
                if (localDirectory && count != 0) {
                    auto local = storage.directory.Get<int32_t>();
                    if (!precomputed) FsaA3LocalDirectory::Load(local, ownerDirectory, directoryWidth, capacity);
                    directory = (__ubuf__ int32_t *)local.GetPhyAddr();
                }
                ResidentLifecycle::OwnerIdentity ownerLocal(localIdentity ?
                    storage.identity.Get<int64_t>() : storage.tile.Get<int64_t>());
                const bool identityWork = localIdentity &&
                    static_cast<uint32_t>(count) >= ResidentLifecycle::IdentityMissThreshold(capacity) &&
                    !((__gm__ const bool *)blocked)[owner];
                if (identityWork && !precomputed) ownerLocal.Load(ownerIdentity, capacity);
                if (precomputed) {
                    if (pending->edits.changed != 0) ownerLocal.Store(ownerIdentity, capacity);
                    ResidentLifecycle::PublishDirectoryControl(bank.control, count, capacity,
                        directoryWidth, ((__gm__ const int64_t *)serial)[owner], pending->edits);
                } else {
                    ResidentLifecycle::PublishUnique(
                    (__gm__ const int64_t *)keys, (__gm__ const int64_t *)slots,
                    (__gm__ const bool *)cacheable, ownerIdentity, ownerAllocated, ownerPayload,
                    ownerReusable, ownerDirectory,
                    bank.control, (__ubuf__ uint32_t *)scratch.GetPhyAddr(), batch,
                    topk, static_cast<uint32_t>(count), owner, requests, capacity, directoryWidth,
                    ((__gm__ const bool *)blocked)[owner], true, ((__gm__ const int64_t *)serial)[owner], tile, &bank, directory, identityWork ? &ownerLocal : nullptr);
                }
                if (directory != nullptr)
                    FsaA3LocalDirectory::Store(ownerDirectory, storage.directory.Get<int32_t>(), directoryWidth, capacity);
                bank.Store(ownerAllocated, ownerPayload, ownerReusable, control, count != 0);
                report.SetValue(2, 1);
            }
        }
        FsaA3Dma::Store(PublicationReport(reportMembership, batch), report, kParallelReportWords);
    }
    FsaA3Control::Flush(identity);
#endif
}

#endif

__aicore__ inline void CompleteAndPublish(TPipe &pipe,
    GM_ADDR active, GM_ADDR generation, GM_ADDR epoch, GM_ADDR version, GM_ADDR serial,
    GM_ADDR terminal, GM_ADDR owners, GM_ADDR keys, GM_ADDR slots, GM_ADDR cacheable,
    GM_ADDR identity, GM_ADDR allocated, GM_ADDR payload, GM_ADDR reusable,
    GM_ADDR currentGeneration, GM_ADDR currentEpoch, GM_ADDR currentVersion, GM_ADDR release,
    GM_ADDR blocked, GM_ADDR inflight, GM_ADDR currentSerial, GM_ADDR aggregate,
    GM_ADDR success, GM_ADDR checkedEpoch, GM_ADDR error, GM_ADDR counts,
    uint32_t rows, uint32_t topk, uint32_t requests, uint32_t capacity,
    uint32_t layers, uint32_t layer, uint32_t checkEpoch,
    GM_ADDR directoryEntries, GM_ADDR directoryControl, uint32_t directoryWidth,
    GM_ADDR adapterOwners, GM_ADDR expected, GM_ADDR completion, GM_ADDR status,
    GM_ADDR ready, GM_ADDR selectedCounts, GM_ADDR reportMembership = nullptr,
    uint32_t firstWorker = 0, PendingPublication *pending = nullptr, const OwnerTail *tail = nullptr) {
    FsaA3Control::Invocation a3Invocation(error);
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
    const bool parallel = ParallelEligible(reportMembership, rows, capacity,
        directoryEntries, directoryControl, directoryWidth);
    if (parallel) {
        ParallelSuccess(pipe, active, generation, epoch, version, serial, terminal,
            owners, keys, slots, cacheable, identity, allocated, payload, reusable,
            currentGeneration, currentEpoch, currentVersion, release, blocked, inflight,
            currentSerial, checkedEpoch, counts, rows, topk, requests, capacity, layer,
            checkEpoch, directoryEntries, directoryControl, directoryWidth, adapterOwners,
            expected, completion, status, ready, selectedCounts, reportMembership, firstWorker, pending, tail);
        PipeBarrier<PIPE_ALL>();
        FsaA3Control::Flush(error);
        SyncAll<false>();
        if ASCEND_IS_AIV { pipe.Reset(); }
        if (FsaA3Control::IsExecutor()) FsaA3Control::Flush(error);
    }
    if (FsaA3Control::IsExecutor()) {
#ifndef FSA_A3_CONTROL_CPU_TEST
        if (tail != nullptr)
            FsaFinish::FillSelected(tail->output, tail->requests, tail->attentionRows,
                status, rows, tail->queryRows, tail->heads);
#endif
        TBuf<TPosition::VECCALC> scratchBuffer, publicationBuffer, publishedBuffer;
        pipe.InitBuffer(scratchBuffer, (capacity < 128 ? 256 : 2 * capacity) * sizeof(uint32_t));
        auto scratch = scratchBuffer.Get<uint32_t>();
        const uint64_t bankOffset = static_cast<uint64_t>(layer) *
            (static_cast<uint64_t>(requests) * capacity + 1);
        constexpr uint32_t readyBytes = SharedExecutionAdapter::kReadyTileBytes;
        pipe.InitBuffer(publicationBuffer, readyBytes > ResidentLifecycle::kPublicationTileBytes ?
            readyBytes : ResidentLifecycle::kPublicationTileBytes);
        const __ubuf__ uint32_t *publishedOwners = nullptr;
        if (parallel) {
            pipe.InitBuffer(publishedBuffer, PublicationAlign32(((requests + 31) / 32) * sizeof(uint32_t)));
            auto published = publishedBuffer.Get<uint32_t>();
            CollectPublishedOwners(reportMembership, owners, rows, requests,
                publicationBuffer.Get<uint32_t>(), published);
            publishedOwners = reinterpret_cast<__ubuf__ const uint32_t *>(published.GetPhyAddr());
        }
        ResidentLifecycle::PublicationTile publication(publicationBuffer.Get<uint8_t>());
        SharedExecutionAdapter::ReadyTile readyTile(publicationBuffer.Get<int32_t>());
        FsaA3Control::Fence();
        for (uint32_t request = 0; request < requests; ++request) {
            if (!((__gm__ const bool *)active)[request] &&
                ((__gm__ const int8_t *)release)[request] != ResidentLifecycle::kPending) {
                ((__gm__ bool *)success)[request] = false;
                continue;
            }
            const bool published = publishedOwners != nullptr &&
                (publishedOwners[request / 32] & (1U << (request % 32))) != 0;
            if (published) {
                ((__gm__ bool *)success)[request] = true;
            } else {
                FsaA3Control::Fence();
                SharedExecutionAdapter::Complete(
                    (__gm__ const int64_t *)adapterOwners, (__gm__ const int64_t *)expected,
                    (__gm__ const int64_t *)completion, (__gm__ const int32_t *)status,
                    (__gm__ const int32_t *)ready, (__gm__ const int32_t *)selectedCounts,
                    (__gm__ const bool *)active, (__gm__ const bool *)terminal,
                    (__gm__ const int64_t *)serial, (__gm__ const int64_t *)currentSerial,
                    (__gm__ const int32_t *)inflight, (__gm__ bool *)payload + bankOffset,
                    (__gm__ bool *)reusable + bankOffset, (__gm__ int32_t *)error,
                    (__gm__ bool *)success, (__ubuf__ uint32_t *)scratch.GetPhyAddr(),
                    request, rows, requests, topk, capacity, &readyTile);
                FsaA3Control::Fence();
            }
            ResidentLifecycle::Complete(
                (__gm__ const bool *)active, (__gm__ const int64_t *)generation,
                (__gm__ const int64_t *)epoch, (__gm__ const int64_t *)version,
                (__gm__ const int64_t *)serial, (__gm__ bool *)terminal,
                (__gm__ const int64_t *)owners, (__gm__ const int64_t *)keys,
                (__gm__ const int64_t *)slots, (__gm__ const bool *)cacheable,
                (__gm__ int64_t *)identity, (__gm__ bool *)allocated,
                (__gm__ bool *)payload, (__gm__ bool *)reusable,
                (__gm__ const int64_t *)currentGeneration, (__gm__ const int64_t *)currentEpoch,
                (__gm__ const int64_t *)currentVersion, (__gm__ int8_t *)release,
                (__gm__ const bool *)blocked, (__gm__ int32_t *)inflight,
                (__gm__ const int64_t *)currentSerial, (__gm__ int32_t *)aggregate,
                (__gm__ const bool *)success, (__gm__ const int64_t *)checkedEpoch,
                (__gm__ int32_t *)error, (__ubuf__ uint32_t *)scratch.GetPhyAddr(),
                request, rows, topk, requests, capacity, layers, layer, checkEpoch,
                (__gm__ const int32_t *)counts, true, (__gm__ int32_t *)directoryEntries,
                (__gm__ int64_t *)directoryControl, directoryWidth, &publication, published);
        }
        FsaA3Control::Fence();
    }
#endif
}
}
