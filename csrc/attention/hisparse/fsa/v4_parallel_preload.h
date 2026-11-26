#pragma once

#if defined(FSA_V4_PARALLEL_PRELOAD) && FSA_V4_PARALLEL_PRELOAD && __CCE_AICORE__ == 310
namespace FsaV4ParallelPreload {
using namespace AscendC;
using namespace FsaPreparedPlan;

struct Assignment {
    uint32_t first, stride, shard, shards;
};

__aicore__ inline Assignment Assign(uint32_t worker, uint32_t workers, uint32_t batches)
{
    return {worker % batches, workers, worker / batches,
            batches > workers ? 1 : (workers - worker % batches + batches - 1) / batches};
}

__simt_vf__ __launch_bounds__(256) void Inspect(__gm__ const int32_t *ends, __gm__ const int64_t *owners,
                                                __gm__ const int32_t *counts, __gm__ int32_t *status,
                                                __gm__ int32_t *safe, __gm__ int16_t *membership,
                                                __ubuf__ uint32_t *scratch, uint32_t b, uint32_t B, uint32_t T,
                                                uint32_t K, uint32_t W, uint32_t C, uint32_t Q, uint32_t payloadValid,
                                                uint32_t shard)
{
    FsaSimtStageCache::Begin(status);
    const uint32_t lane = threadIdx.x;
    auto seq = reinterpret_cast<__gm__ int32_t *>(membership);
    const int32_t begin = b == 0 ? 0 : ends[b - 1], end = ends[b];
    const bool partition = begin >= 0 && end >= begin && end <= T;
    const int64_t owner = owners[b];
    const int32_t count = counts[b], flag = seq[2 * B + b];
    const int32_t mode = flag & ~kPreparedMask;
    uint32_t bad = !partition || status[b] != 0 || owner < 0 || owner >= Q ||
                   (flag & kPreparedMask) != kPreparedMagic || mode > kPreloadShared;
    bad |= count < 0 || count > W || count > C;
    if (mode == kPreloadShared) {
        bad |= payloadValid == 0 || owner <= 0 || !partition || end <= begin || count <= 0 || count > W || count > C ||
               (partition && int64_t(count) > int64_t(end - begin) * K);
    }
    const bool invalid = bad != 0;
    if (invalid && shard == 0) {
        if (partition) FsaConsumer::SafeRows(safe, membership, begin, end, K, C, W);
        if (lane == 0) {
            asc_atomic_max(status + b, int32_t{4});
            asc_atomic_cas(seq + B + b, seq[B + b], int32_t{0});
            asc_atomic_cas(seq + 2 * B + b, flag, kPreparedMagic | kInvalid);
        }
    }
    if (lane == 0) {
        scratch[253] = static_cast<uint32_t>(owner);
        scratch[254] = count >= 0 ? static_cast<uint32_t>(count) : 0;
        scratch[255] = invalid ? kInvalid : mode;
    }
    asc_threadfence();
    asc_syncthreads();
    asc_dcci_entire(status);
    asc_syncthreads();
}

__simt_vf__ __launch_bounds__(256) void Accumulate(__gm__ int64_t *counters, uint32_t b, uint32_t loads,
                                                   uint32_t writes)
{
    FsaSimtStageCache::Begin(counters);
    if (threadIdx.x == 0) {
        asc_atomic_add(counters + b * 8, static_cast<int64_t>(loads));
        asc_atomic_add(counters + b * 8 + 1, static_cast<int64_t>(writes));
    }
    asc_threadfence();
    asc_syncthreads();
    asc_dcci_entire(counters);
    asc_syncthreads();
}

__aicore__ inline void RunPrepare(TPipe &pipe, GM_ADDR (&input)[FsaV4::kInputCount], const FsaV4::StageTiling &p)
{
    if ASCEND_IS_AIV {
        TBuf<TPosition::VECCALC> metadataBuffer, scratchBuffer, transferBuffer;
        pipe.InitBuffer(metadataBuffer, 1024);
        pipe.InitBuffer(scratchBuffer, 256 * sizeof(uint32_t));
        pipe.InitBuffer(transferBuffer, 16 * 512 * sizeof(uint16_t));
        auto scratch = scratchBuffer.Get<uint32_t>();
        const auto assignment = Assign(GetBlockIdx(), GetBlockNum() * 2, p.batches);
        GlobalTensor<int32_t> prepared, status;
        prepared.SetGlobalBuffer((__gm__ int32_t *)input[13]);
        status.SetGlobalBuffer((__gm__ int32_t *)input[28]);
        for (uint32_t b = assignment.first; b < p.batches; b += assignment.stride) {
            const int32_t mode = prepared.GetValue(2 * p.batches + b);
            if ((mode == (kPreparedMagic | kReadOnly) || mode == (kPreparedMagic | kInlineUnique)) &&
                status.GetValue(b) == 0)
                continue;
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<Inspect>(
                dim3(256), (__gm__ const int32_t *)input[21], (__gm__ const int64_t *)input[19],
                (__gm__ const int32_t *)input[16], (__gm__ int32_t *)input[28], (__gm__ int32_t *)input[3],
                (__gm__ int16_t *)input[13], (__ubuf__ uint32_t *)scratch.GetPhyAddr(), b,
                static_cast<uint32_t>(p.batches), static_cast<uint32_t>(p.rows), static_cast<uint32_t>(p.topk),
                static_cast<uint32_t>(p.width), static_cast<uint32_t>(p.capacity), static_cast<uint32_t>(p.requests),
                uint32_t(input[1] != nullptr && input[10] != nullptr), assignment.shard);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
            if (scratch.GetValue(255) != kPreloadShared) continue;
            SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
            const auto copied = FsaConsumerDma::PreloadAliasSharded(
                input[1], input[10], input[15], input[20], input[25], metadataBuffer.Get<int64_t>(),
                metadataBuffer.Get<int32_t>()[128], metadataBuffer.Get<uint8_t>()[768], transferBuffer.Get<uint16_t>(),
                scratch.GetValue(253), scratch.GetValue(254), b, p.width, p.capacity, assignment.shard,
                assignment.shards);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<Accumulate>(dim3(256), (__gm__ int64_t *)input[18], b, copied.loads, copied.writes);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
        }
    }
}

__aicore__ inline void RunPost(TPipe &pipe, GM_ADDR (&input)[FsaV4::kInputCount], const FsaV4::StageTiling &p)
{
    if ASCEND_IS_AIV {
        TBuf<TPosition::VECCALC> scratchBuffer;
        pipe.InitBuffer(scratchBuffer, 256 * sizeof(uint32_t));
        auto scratch = scratchBuffer.Get<uint32_t>();
        GlobalTensor<int32_t> prepared;
        prepared.SetGlobalBuffer((__gm__ int32_t *)input[13]);
        for (uint32_t b = GetBlockIdx(); b < p.batches; b += GetBlockNum() * 2) {
            if (prepared.GetValue(2 * p.batches + b) == (kPreparedMagic | kPreloadShared)) {
                SetFlag<HardEvent::S_V>(EVENT_ID7);
                WaitFlag<HardEvent::S_V>(EVENT_ID7);
                asc_vf_call<FsaConsumer::PublishAlias>(
                    dim3(256), (__gm__ const int32_t *)input[21], (__gm__ const int32_t *)input[14],
                    (__gm__ const int32_t *)input[20], (__gm__ const int32_t *)input[16],
                    (__gm__ const bool *)input[25], (__gm__ int32_t *)input[17], (__gm__ int32_t *)input[28],
                    (__gm__ int64_t *)input[18], (__gm__ int32_t *)input[3], (__gm__ int16_t *)input[13],
                    (__ubuf__ uint32_t *)scratch.GetPhyAddr(), b, static_cast<uint32_t>(p.batches),
                    static_cast<uint32_t>(p.rows), static_cast<uint32_t>(p.topk), static_cast<uint32_t>(p.width),
                    static_cast<uint32_t>(p.capacity), uint32_t{0}, uint32_t{0});
                SetFlag<HardEvent::V_S>(EVENT_ID7);
                WaitFlag<HardEvent::V_S>(EVENT_ID7);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            asc_vf_call<FsaConsumer::Post>(
                dim3(256), (__gm__ const int32_t *)input[21], (__gm__ const int32_t *)input[16],
                (__gm__ const bool *)input[25], (__gm__ int32_t *)input[17], (__gm__ int32_t *)input[28],
                (__gm__ int64_t *)input[18], (__gm__ const int16_t *)input[13],
                (__ubuf__ uint32_t *)scratch.GetPhyAddr(), b, static_cast<uint32_t>(p.batches),
                static_cast<uint32_t>(p.rows), static_cast<uint32_t>(p.width), static_cast<uint32_t>(p.capacity));
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
        }
    }
}
}  // namespace FsaV4ParallelPreload
#endif
