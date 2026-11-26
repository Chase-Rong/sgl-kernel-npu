#pragma once

namespace FsaV4 {
// Input order is the public V4 OpDef order, never an inferred pointer table in GM.
template <class CubeBlockType, class VecBlockType>
struct Pipeline {
    GM_ADDR (&input)[kInputCount];
    GM_ADDR output;
    GM_ADDR workspace;
    GM_ADDR attentionTiling;
    const StageTiling &p;

    __aicore__ inline void FlushScalarCache()
    {
        // Publish this phase's scalar dirty lines before invalidation. Every
        // preceding phase performs this before later SIMT writes may occur.
        GlobalTensor<int8_t> cacheAnchor;
        cacheAnchor.SetGlobalBuffer((__gm__ int8_t *)input[28]);
        DataCacheCleanAndInvalid<int8_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(cacheAnchor);
    }

    __aicore__ inline void Prepare(TPipe &pipe)
    {
        FsaV4ParallelPreload::RunPrepare(pipe, input, p);
    }
    __aicore__ inline void Attention(TPipe &pipe)
    {
        GET_TILING_DATA_WITH_STRUCT(FusedSparseAttentionOverlapTilingDataMla, data, attentionTiling);
#if defined(__DAV_C310_CUBE__)
        const FusedSparseAttentionOverlapTilingDataMla *payload = nullptr;
#else
        const FusedSparseAttentionOverlapTilingDataMla *payload = &data;
#endif
        BaseApi::FusedSparseAttentionOverlapKernelMla<CubeBlockType, VecBlockType> op;
        op.Init(input[0], input[1], input[2], input[3], input[5], input[6], input[4], input[7], input[8], input[9],
                input[10], input[11], input[12], input[13], output, input[12] + p.topk * sizeof(int32_t), workspace,
                payload, attentionTiling, &pipe, static_cast<int64_t>(p.statusStride));
        op.Process();
        PipeBarrier<PIPE_ALL>();
        // op and its queue/buffer objects die before the outer drain and Reset.
    }
    __aicore__ inline void Post(TPipe &pipe)
    {
        FsaV4ParallelPreload::RunPost(pipe, input, p);
    }
    __aicore__ inline void Finish(TPipe &)
    {
        FsaFinish::RunSelected(output, input[19], input[24], input[27], input[28], input[29], p.batches, p.rows,
                               p.heads);
    }
    __aicore__ inline void CompleteAndPublish(TPipe &pipe)
    {
        CheckedResidentCompleteStages::CompleteAndPublish(
            pipe, input[31], input[32], input[33], input[34], input[35], input[36], input[37], input[38], input[39],
            input[40], input[42], input[43], input[44], input[45], input[46], input[47], input[48], input[49],
            input[50], input[51], input[52], input[53], input[57], input[33], input[54], input[41], p.batches, p.width,
            p.requests, p.capacity, p.layers, p.layerIndex, 0, input[55], input[56], p.directoryWidth, input[30],
            input[27], input[29], input[28], input[17], input[16]);
    }
};
}  // namespace FsaV4
