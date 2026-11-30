#include "control_runtime.h"
#pragma once
#include "fsa_consumer_prepare_device.h"

using namespace AscendC;

namespace FsaConsumerStages {
// Caller owns pipe lifetime and all inter-stage drains, barriers, and resets.
__aicore__ inline void RunPrepare(TPipe &pipe,
    GM_ADDR hostKv, GM_ADDR selectionKv,
    GM_ADDR table, GM_ADDR lengths, GM_ADDR ends, GM_ADDR logical, GM_ADDR requests,
    GM_ADDR rows, GM_ADDR rowUnion, GM_ADDR keys, GM_ADDR slots, GM_ADDR counts,
    GM_ADDR misses, GM_ADDR first, GM_ADDR ready, GM_ADDR status, GM_ADDR completion,
    GM_ADDR counters, GM_ADDR safe, GM_ADDR membership, GM_ADDR selectionTable, GM_ADDR selectionStatus,
    uint32_t B, uint32_t T, uint32_t K, uint32_t W, uint32_t C, uint32_t Q,
    int64_t N, int64_t S, int64_t hostPages, uint32_t elementBytes, uint32_t headSize,
    uint32_t phase) {
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
    if ASCEND_IS_AIC { return; }
    const uint32_t workers = 2 * GetBlockNum();
    const uint32_t worker = GetBlockIdx();
    const bool sharded = FsaConsumerDma::ShardedLayout(B, T, K, workers);
    const bool payloadValid = hostKv != nullptr && selectionKv != nullptr && elementBytes == 2 && headSize == 512;
    if (phase == 0) {
        if (!sharded || worker >= workers) return;
        FsaA3Control::Flush(keys);
        TBuf<TPosition::VECCALC> metadataBuffer, transferBuffer;
        pipe.InitBuffer(metadataBuffer, 4096);
        pipe.InitBuffer(transferBuffer, 16 * 512 * sizeof(uint16_t));
        if (B > 1 && worker == 0)
            FsaConsumerDma::StoreParallelLayout(membership, ends, metadataBuffer.Get<uint32_t>(), B, T);
        const auto sequence = reinterpret_cast<__gm__ const int32_t *>(membership);
        const auto statuses = reinterpret_cast<__gm__ const int32_t *>(status);
        for (uint32_t batch = worker % B; batch < B; batch += workers) {
            if (sequence[2 * B + batch] != (FsaPreparedPlan::kPreparedMagic | FsaPreparedPlan::kPreloadShared) ||
                statuses[batch] != 0) continue;
            const uint32_t count = reinterpret_cast<__gm__ const int32_t *>(counts)[batch];
            const uint32_t shard = worker / B;
            const auto report = FsaConsumerDma::PrepareAliasShard(hostKv, selectionKv,
                ends, requests, keys, slots, misses, ready, counters, membership,
                metadataBuffer.Get<uint8_t>(), transferBuffer.Get<uint16_t>(),
                batch, B, T, K, W, C, Q, count, hostPages, shard,
                FsaConsumerDma::ShardsFor(batch, B, workers), payloadValid);
            FsaConsumerDma::StoreShardReport(membership, metadataBuffer.Get<uint8_t>(), batch, shard, report);
        }
        return;
    }
    FsaA3Control::Invocation a3Invocation(keys);
    const bool parallel = phase == 1 && sharded && B > 1 &&
        *FsaConsumerDma::ParallelLayout(membership) != 0;
    if (parallel || FsaA3Control::IsExecutor()) {
        TBuf<TPosition::VECCALC> metadataBuffer, transferBuffer, readyBuffer;
        pipe.InitBuffer(metadataBuffer, 4096);
        pipe.InitBuffer(transferBuffer, 16 * 512 * sizeof(uint16_t));
        auto metadata = metadataBuffer.Get<uint8_t>();
        auto transfer = transferBuffer.Get<uint16_t>();
        bool readyInitialized = false;
        for (uint32_t b = parallel ? worker : 0; b < B; b += parallel ? workers : 1) {
            const uint32_t mode = FsaConsumer::InspectPrepared(
                (__gm__ const int32_t *)ends, (__gm__ const int64_t *)requests,
                (__gm__ const int32_t *)counts, (__gm__ int32_t *)status,
                (__gm__ int32_t *)safe, (__gm__ int16_t *)membership,
                b, B, T, K, W, C, Q, payloadValid, !parallel);
            if (parallel && mode == FsaPreparedPlan::kInvalid)
                FsaConsumerDma::RejectPrepared(ends, status, safe, membership,
                    transfer, b, B, T, K, C, W, parallel);
            if (mode != FsaPreparedPlan::kPreloadShared) continue;
            uint32_t missing = 0;
            const uint32_t count = reinterpret_cast<__gm__ const int32_t *>(counts)[b];
            if (phase == 1 && sharded) {
                const auto boundaries = reinterpret_cast<__gm__ const int32_t *>(ends);
                const uint32_t begin = b == 0 ? 0 : boundaries[b - 1], end = boundaries[b];
                FsaConsumerDma::PreloadShardReport total;
                if (FsaConsumerDma::GatherShardReports(membership, metadata, b,
                        FsaConsumerDma::ShardsFor(b, B, workers), count, end - begin, K, total)) {
                    if (!readyInitialized) {
                        pipe.InitBuffer(readyBuffer, 1024 * sizeof(int32_t));
                        FsaA3Dma::Fill32(readyBuffer.Get<uint32_t>(), 1024, 2);
                        readyInitialized = true;
                    }
                    FsaConsumerDma::PublishShardedAlias(ends, ready, counters, membership,
                        transfer, readyBuffer.Get<int32_t>(), b, K, W, count, total);
                } else {
                    FsaConsumerDma::RejectPrepared(ends, status, safe, membership,
                        transfer, b, B, T, K, C, W, parallel);
                }
                continue;
            }
            if (!FsaConsumerDma::InspectPreparedAlias(keys, slots, misses, ready, counters,
                    metadata, transfer, b, W, C, count, hostPages, missing)) {
                FsaConsumer::RejectPrepared((__gm__ const int32_t *)ends,
                    (__gm__ int32_t *)status, (__gm__ int32_t *)safe,
                    (__gm__ int16_t *)membership, b, B, T, K, C, W);
                continue;
            }
            const uint32_t owner = reinterpret_cast<__gm__ const int64_t *>(requests)[b];
            const auto copied = FsaConsumerDma::PreloadAlias(hostKv, selectionKv, keys, slots, misses,
                metadataBuffer.Get<int64_t>(), metadataBuffer.Get<int32_t>()[128], metadata[768],
                transfer, owner, count, b, W, C);
            if (copied.loads != missing || copied.writes != missing ||
                !FsaConsumerDma::PublishPreparedAlias(ends, ready, counters, membership,
                    transfer, b, K, W, C, count, copied))
                FsaConsumer::RejectPrepared((__gm__ const int32_t *)ends,
                    (__gm__ int32_t *)status, (__gm__ int32_t *)safe,
                    (__gm__ int16_t *)membership, b, B, T, K, C, W);
        }
    }
#endif
}

__aicore__ inline void RunPost(TPipe &pipe,
    GM_ADDR ends, GM_ADDR counts, GM_ADDR misses, GM_ADDR ready, GM_ADDR status,
    GM_ADDR counters, GM_ADDR membership, uint32_t B, uint32_t T, uint32_t W, uint32_t C) {
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
    if ASCEND_IS_AIC { return; }
    FsaA3Control::Invocation a3Invocation(status);
    const bool parallel = B > 1;
    if ((parallel && GetBlockIdx() < B) || FsaA3Control::IsExecutor()) {
        TBuf<TPosition::VECCALC> scratchBuffer;
        pipe.InitBuffer(scratchBuffer, FsaConsumerDma::PostWriter::kScratchBytes);
        auto scratch = scratchBuffer.Get<uint32_t>();
        const uint32_t stride = parallel ? 2 * GetBlockNum() : 1;
        for (uint32_t b = parallel ? GetBlockIdx() : 0; b < B; b += stride) {
            if (!parallel) FsaA3Control::Fence();
            const auto sequence = reinterpret_cast<__gm__ const int32_t *>(membership);
            const int32_t mode = sequence[2 * B + b];
            const FsaConsumerDma::PostWriter writer{scratchBuffer.Get<uint8_t>(), parallel ||
                mode == (FsaPreparedPlan::kPreparedMagic | FsaPreparedPlan::kInlineUnique)};
            if (mode == (FsaPreparedPlan::kPreparedMagic | FsaPreparedPlan::kPreloadShared)) {
                FsaConsumer::PreparedSharedPost((__gm__ const int32_t *)counts,
                    (__gm__ int32_t *)status, (__gm__ const int64_t *)counters, b, W, C, writer);
                continue;
            }
            FsaConsumer::Post(
                (__gm__ const int32_t *)ends, (__gm__ const int32_t *)counts,
                (__gm__ const bool *)misses, (__gm__ int32_t *)ready, (__gm__ int32_t *)status,
                (__gm__ int64_t *)counters, (__gm__ const int16_t *)membership,
                (__ubuf__ uint32_t *)scratch.GetPhyAddr(), b, B, T, W, C, writer);
            if (!parallel) FsaA3Control::Fence();
        }
    }
#endif
}

} // namespace FsaConsumerStages
