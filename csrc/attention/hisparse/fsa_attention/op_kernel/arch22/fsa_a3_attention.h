#pragma once
#include "../../common/fused_sparse_attention_overlap_v4_contract.h"
#include "fused_sparse_attention_overlap_kernel_mla.h"

namespace FsaA3 {
template<class Publication>
__aicore__ inline void Attention(GM_ADDR (&inputs)[FsaV4::kInputCount],
    GM_ADDR output, GM_ADDR userWorkspace, GM_ADDR attentionTiling,
    const FsaV4::StageTiling &stage, AscendC::TPipe &pipe, Publication &publication) {
    GET_TILING_DATA_WITH_STRUCT(FusedSparseAttentionOverlapTilingDataMla, data, attentionTiling);
    data.baseParams.selectionStatusStride = static_cast<uint32_t>(stage.statusStride);
    using Traits = FusedSparseAttentionOverlapType<bfloat16_t, bfloat16_t, bfloat16_t,
        false, FusedSparseAttentionOverlapLayout::TND,
        FusedSparseAttentionOverlapLayout::PA_BSND, V_TEMPLATE>;
    FusedSparseAttentionOverlapMla<Traits> attention;
    attention.Init(inputs[0], inputs[1], inputs[2], inputs[3], inputs[5], inputs[6],
        inputs[4], nullptr, nullptr, output, userWorkspace, &data, attentionTiling, &pipe);
    attention.InitSelectionUpdateGlobalTensor(nullptr, inputs[10], inputs[11],
        inputs[12], inputs[13], inputs[12] + stage.topk * sizeof(int32_t), true);
    publication.AssignPublicationWorkers(attention.ActiveVectorWorkers());
    attention.Process(publication);
    AscendC::PipeBarrier<PIPE_ALL>();
}
}
