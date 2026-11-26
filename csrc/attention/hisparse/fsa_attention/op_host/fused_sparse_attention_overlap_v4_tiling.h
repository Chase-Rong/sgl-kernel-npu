#pragma once
#include "fused_sparse_attention_overlap_tiling.h"
namespace optiling {
// CANN get_struct_tiling_info resolves user nested types by <StructName>Op.
// ABI3 registers this payload under its operator name; V4 also needs its
// nested-type registration without changing the ABI3 serialized definition.
REGISTER_TILING_DATA_CLASS(FusedSparseAttentionOverlapTilingDataMlaOp, FusedSparseAttentionOverlapTilingDataMla)
// Reserve the full prefixed payload in the generated CANN tiling metadata.
BEGIN_TILING_DATA_DEF(FusedSparseAttentionOverlapV4TilingData)
TILING_DATA_FIELD_DEF(uint64_t, contractRevision);
TILING_DATA_FIELD_DEF(uint64_t, plannerRevision);
TILING_DATA_FIELD_DEF(uint64_t, layerIndex);
TILING_DATA_FIELD_DEF(uint64_t, batches);
TILING_DATA_FIELD_DEF(uint64_t, rows);
TILING_DATA_FIELD_DEF(uint64_t, heads);
TILING_DATA_FIELD_DEF(uint64_t, topk);
TILING_DATA_FIELD_DEF(uint64_t, width);
TILING_DATA_FIELD_DEF(uint64_t, capacity);
TILING_DATA_FIELD_DEF(uint64_t, requests);
TILING_DATA_FIELD_DEF(uint64_t, columns);
TILING_DATA_FIELD_DEF(uint64_t, statusStride);
TILING_DATA_FIELD_DEF(uint64_t, layers);
TILING_DATA_FIELD_DEF(uint64_t, directoryWidth);
TILING_DATA_FIELD_DEF(uint64_t, hostPages);
TILING_DATA_FIELD_DEF(uint64_t, attentionWorkspaceBytes);
TILING_DATA_FIELD_DEF(uint64_t, workspaceBytes);
TILING_DATA_FIELD_DEF(uint64_t, legacyTilingBytes);
TILING_DATA_FIELD_DEF_STRUCT(FusedSparseAttentionOverlapTilingDataMla, attention);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FusedSparseAttentionOverlapV4, FusedSparseAttentionOverlapV4TilingData)
}  // namespace optiling
