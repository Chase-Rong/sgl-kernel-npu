#pragma once

namespace FsaV4 {
struct A3Pipeline {
    GM_ADDR (&input)[kInputCount];
    GM_ADDR output;
    GM_ADDR workspace;
    GM_ADDR attentionTiling;
    const StageTiling &p;
    CheckedResidentCompleteStages::PendingPublication pending;
    TPipe *attentionPipe = nullptr;
    uint32_t firstPublicationWorker = 0;

    __aicore__ inline void FlushScalarCache() {
        FsaA3Control::Flush(input[28]);
    }

    __aicore__ inline void PreparePhase(TPipe &pipe, uint32_t phase) {
        FsaConsumerStages::RunPrepare(pipe, input[1], input[10],
            input[4], input[22], input[21], input[23], input[19],
            input[24], input[14], input[15], input[20], input[16],
            input[25], input[26], input[17], input[28], input[29],
            input[18], input[3], input[13], input[11], input[12],
            p.batches, p.rows, p.topk, p.width, p.capacity, p.requests,
            p.columns, p.statusStride, p.hostPages, 2, 512, phase);
    }

    __aicore__ inline void Prepare(TPipe &pipe) {
        PreparePhase(pipe, 0);
        PipeBarrier<PIPE_ALL>();
        FlushScalarCache();
        SyncAll<false>();
        if ASCEND_IS_AIV { pipe.Reset(); }
        PreparePhase(pipe, 1);
    }

    __aicore__ inline void Attention(TPipe &pipe) {
        attentionPipe = &pipe;
        FsaA3::Attention(input, output, workspace, attentionTiling, p, pipe, *this);
    }

    __aicore__ inline void AssignPublicationWorkers(uint32_t active) {
        const uint32_t workers = 2 * GetBlockNum();
        if (p.rows == p.batches && 2 * p.batches <= workers && active <= workers - p.batches)
            firstPublicationWorker = workers - p.batches;
    }

    __aicore__ inline void RunIdlePublication() {
        const uint32_t worker = GetBlockIdx();
        if (firstPublicationWorker == 0 || worker < firstPublicationWorker) return;
        CheckedResidentCompleteStages::PreparePending(*attentionPipe, pending, worker - firstPublicationWorker,
            input[37], input[38], input[39], input[40], input[41],
            input[42], input[43], input[44], input[45], input[50], input[35],
            input[46], input[47], input[48], input[55], input[56], input[13],
            p.batches, p.width, p.requests, p.capacity, p.layerIndex, p.directoryWidth);
    }

    __aicore__ inline bool RetainPublicationUb() const {
        return pending.ready;
    }

    __aicore__ inline bool HasPostStores() const {
        if (p.rows != p.batches) return true;
        const auto modes = reinterpret_cast<__gm__ const int32_t *>(input[13]);
        for (uint32_t batch = 0; batch < p.batches; ++batch)
            if (modes[2 * p.batches + batch] != (FsaPreparedPlan::kPreparedMagic | FsaPreparedPlan::kReadOnly)) return true;
        return false;
    }

    __aicore__ inline bool CanFuseOwnerTail() const {
        if (firstPublicationWorker == 0 || !CheckedResidentCompleteStages::ParallelEligible(
            input[13], p.batches, p.capacity, input[55], input[56], p.directoryWidth)) return false;
        const auto modes = reinterpret_cast<__gm__ const int32_t *>(input[13]);
        for (uint32_t batch = 0; batch < p.batches; ++batch) {
            const int32_t mode = modes[2 * p.batches + batch];
            if (mode == (FsaPreparedPlan::kPreparedMagic | FsaPreparedPlan::kInlineUnique) ||
                mode == (FsaPreparedPlan::kPreparedMagic | FsaPreparedPlan::kPreloadShared)) return true;
        }
        return false;
    }

    __aicore__ inline void Post(TPipe &pipe) {
        FsaConsumerStages::RunPost(pipe, input[21], input[16], input[25],
            input[17], input[28], input[18], input[13],
            p.batches, p.rows, p.width, p.capacity);
    }

    __aicore__ inline void Finish(TPipe &) {
        FsaFinish::RunSelected(output, input[19], input[24], input[27],
            input[28], input[29], p.batches, p.rows, p.heads);
    }

    __aicore__ inline void CompleteAndPublish(TPipe &pipe, bool fuseOwnerTail = false) {
        const CheckedResidentCompleteStages::OwnerTail tail{input[21], input[25], input[18],
            input[19], input[24], output, uint32_t(p.rows), uint32_t(p.heads)};
        CheckedResidentCompleteStages::CompleteAndPublish(pipe,
            input[31], input[32], input[33], input[34], input[35], input[36],
            input[37], input[38], input[39], input[40],
            input[42], input[43], input[44], input[45], input[46], input[47], input[48],
            input[49], input[50], input[51], input[52], input[53],
            input[57], input[33], input[54], input[41],
            p.batches, p.width, p.requests, p.capacity, p.layers, p.layerIndex, 0,
            input[55], input[56], p.directoryWidth,
            input[30], input[27], input[29], input[28], input[17], input[16], input[13],
            firstPublicationWorker, &pending, fuseOwnerTail ? &tail : nullptr);
    }
};
}
