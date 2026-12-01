#include "fused_sparse_attention_overlap_v4_tiling.h"
#include "../common/fused_sparse_attention_overlap_v4_contract.h"
#include <register/op_impl_registry.h>
#include "tiling/platform/platform_ascendc.h"
#include <cstring>
#include <initializer_list>
#include <limits>

namespace optiling {
ge::graphStatus BuildFsaV4AttentionTiling(gert::TilingContext *context);
ge::graphStatus TilingPrepareForFusedSparseAttentionOverlapV4(gert::TilingParseContext *context);

namespace {
bool Shape(gert::TilingContext *context, uint32_t index, ge::DataType type, std::initializer_list<int64_t> dims)
{
    const auto *shape = context->GetInputShape(index);
    const auto *desc = context->GetInputDesc(index);
    if (!shape || !desc || desc->GetDataType() != type || shape->GetStorageShape().GetDimNum() != dims.size())
        return false;
    uint32_t axis = 0;
    for (const auto dim : dims)
        if (shape->GetStorageShape().GetDim(axis++) != dim) return false;
    return true;
}
int64_t Dim(gert::TilingContext *context, uint32_t index, uint32_t axis)
{
    const auto *shape = context->GetInputShape(index);
    if (!shape || shape->GetStorageShape().GetDimNum() <= axis) return -1;
    return shape->GetStorageShape().GetDim(axis);
}
bool Geometry(gert::TilingContext *context, bool isA5, FsaV4::StageTiling &p)
{
    const auto *attrs = context->GetAttrs();
    if (!attrs) return false;
    const auto *layer = attrs->GetAttrPointer<int64_t>(5);
    const auto *contract = attrs->GetAttrPointer<int64_t>(6);
    const auto *planner = attrs->GetAttrPointer<int64_t>(7);
    if (!layer || !contract || !planner || *contract != FsaV4::kContractRevision || *planner != FsaV4::kPlannerRevision)
        return false;
    const int64_t B = Dim(context, 19, 0), T = Dim(context, 0, 0), H = Dim(context, 0, 1);
    const int64_t K = Dim(context, 3, 2), W = Dim(context, 17, 1);
    const int64_t blocks = Dim(context, 11, 1), pages = Dim(context, 10, 0);
    const int64_t N = Dim(context, 4, 1), S = Dim(context, 12, 2);
    const int64_t L = Dim(context, 42, 0), P = Dim(context, 1, 0);
    if (B <= 0 || B > 1024 || T < B || !FsaV4::SupportsQueryHeads(H, isA5) || K <= 0 || K > 2051 ||
        T > INT32_MAX / K || W < K || W > 16384 || W % 16 || blocks <= 0 || blocks > 128 || pages <= 0 ||
        pages % blocks || N <= 0 || N > UINT32_MAX || S <= K || S > UINT32_MAX || L <= 0 || L > UINT32_MAX ||
        *layer < 0 || *layer >= L || P <= 0 || P > INT64_MAX / (128 * 512 * 2))
        return false;
    const int64_t C = blocks * 128, Q = pages / blocks;
    if (Q <= 1 || Q > 32767 || L > INT64_MAX / (Q * C + 1) / 8) return false;
    int64_t D = 2;
    while (D < 2 * C)
        D <<= 1;
    const auto *qdesc = context->GetInputDesc(0);
    if (!qdesc) return false;
    const auto dtype = qdesc->GetDataType();
    if (dtype != ge::DT_BF16 && dtype != ge::DT_FLOAT16) return false;
    // This fused consumer uses the existing registered NoPE512 Host payload.
    if (context->GetOptionalInputDesc(7) != nullptr || context->GetOptionalInputDesc(8) != nullptr) return false;
    if (!Shape(context, 0, dtype, {T, H, 512}) || !Shape(context, 1, dtype, {P, 128, 1, 512}) ||
        !Shape(context, 2, dtype, {P, 128, 1, 512}) || !Shape(context, 3, ge::DT_INT32, {T, 1, K}) ||
        !Shape(context, 4, ge::DT_INT32, {B, N}) || !Shape(context, 5, ge::DT_INT32, {B}) ||
        !Shape(context, 6, ge::DT_INT32, {B}) || !Shape(context, 9, dtype, {pages, 128, 0}) ||
        !Shape(context, 10, dtype, {pages, 128, 512}) || !Shape(context, 11, ge::DT_INT32, {T, blocks}) ||
        !Shape(context, 12, ge::DT_INT32, {T, 1, S}) || !Shape(context, 13, ge::DT_INT16, {T, 16400}) ||
        !Shape(context, 14, ge::DT_INT32, {T, K}) || !Shape(context, 15, ge::DT_INT64, {B, W}) ||
        !Shape(context, 16, ge::DT_INT32, {B}) || !Shape(context, 17, ge::DT_INT32, {B, W}) ||
        !Shape(context, 18, ge::DT_INT64, {B, 8}) || !Shape(context, 19, ge::DT_INT64, {B}) ||
        !Shape(context, 20, ge::DT_INT32, {B, W}) || !Shape(context, 21, ge::DT_INT32, {B}) ||
        !Shape(context, 22, ge::DT_INT32, {B}) || !Shape(context, 23, ge::DT_INT32, {T, 1, K}) ||
        !Shape(context, 24, ge::DT_INT32, {T}) || !Shape(context, 25, ge::DT_BOOL, {B, W}) ||
        !Shape(context, 26, ge::DT_INT32, {B, W}) || !Shape(context, 27, ge::DT_INT64, {B, 9}) ||
        !Shape(context, 28, ge::DT_INT32, {B}) || !Shape(context, 29, ge::DT_INT64, {B, 9}) ||
        !Shape(context, 30, ge::DT_INT64, {B}) || !Shape(context, 31, ge::DT_BOOL, {Q}) ||
        !Shape(context, 36, ge::DT_BOOL, {Q}) || !Shape(context, 37, ge::DT_INT64, {B}) ||
        !Shape(context, 38, ge::DT_INT64, {B, W}) || !Shape(context, 39, ge::DT_INT64, {B, W}) ||
        !Shape(context, 40, ge::DT_BOOL, {B, W}) || !Shape(context, 41, ge::DT_INT32, {B}) ||
        !Shape(context, 42, ge::DT_INT64, {L, Q * C + 1}) || !Shape(context, 49, ge::DT_INT8, {Q}) ||
        !Shape(context, 50, ge::DT_BOOL, {Q}) || !Shape(context, 51, ge::DT_INT32, {Q}) ||
        !Shape(context, 52, ge::DT_INT64, {Q}) || !Shape(context, 53, ge::DT_INT32, {Q}) ||
        !Shape(context, 54, ge::DT_INT32, {}) || !Shape(context, 55, ge::DT_INT32, {Q, D}) ||
        !Shape(context, 56, ge::DT_INT64, {Q, 8}) || !Shape(context, 57, ge::DT_BOOL, {Q}))
        return false;
    for (uint32_t i = 32; i <= 35; ++i)
        if (!Shape(context, i, ge::DT_INT64, {Q})) return false;
    for (uint32_t i = 43; i <= 45; ++i)
        if (!Shape(context, i, ge::DT_BOOL, {L, Q * C + 1})) return false;
    for (uint32_t i = 46; i <= 48; ++i)
        if (!Shape(context, i, ge::DT_INT64, {Q})) return false;
    p = {FsaV4::kContractRevision,
         FsaV4::kPlannerRevision,
         static_cast<uint64_t>(*layer),
         static_cast<uint64_t>(B),
         static_cast<uint64_t>(T),
         static_cast<uint64_t>(H),
         static_cast<uint64_t>(K),
         static_cast<uint64_t>(W),
         static_cast<uint64_t>(C),
         static_cast<uint64_t>(Q),
         static_cast<uint64_t>(N),
         static_cast<uint64_t>(S),
         static_cast<uint64_t>(L),
         static_cast<uint64_t>(D),
         static_cast<uint64_t>(P),
         0,
         0,
         0};
    return true;
}
}  // namespace

ge::graphStatus TilingFusedSparseAttentionOverlapV4(gert::TilingContext *context)
{
    if (!context) return ge::GRAPH_FAILED;
    auto *platformInfo = context->GetPlatformInfo();
    if (!platformInfo) return ge::GRAPH_FAILED;
    const auto architecture = platform_ascendc::PlatformAscendC(platformInfo).GetCurNpuArch();
    const bool isA5 = architecture == NpuArch::DAV_3510;
    if (!isA5 && architecture != NpuArch::DAV_2201) return ge::GRAPH_FAILED;
    FsaV4::StageTiling stage{};
    if (!Geometry(context, isA5, stage)) return ge::GRAPH_FAILED;
    // Compute the Attention payload, launch geometry and workspace verbatim.
    if (BuildFsaV4AttentionTiling(context) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!raw || !workspace) return ge::GRAPH_FAILED;
    FusedSparseAttentionOverlapV4TilingData registered;
    const auto legacyBytes = raw->GetDataSize();
    if (registered.GetDataSize() != sizeof(stage) + legacyBytes || raw->GetCapacity() < registered.GetDataSize())
        return ge::GRAPH_FAILED;
    // Ascend950: 256 KiB physical - 8 KiB system/VF reserve - 32 KiB SIMT DCache.
    // V4 uses 14-row KV transport batches: Attention peaks at 218144 bytes;
    // Prepare/publication use at most 134144/131072 bytes in separate phases.
    // TPipe::Reset reuses that storage; these phase budgets must not be added.
    if (isA5) {
        constexpr uint32_t dynamicUbBytes = 216U * 1024U;
        if (context->SetDynUBufSize(dynamicUbBytes) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    } else if (context->GetInputDesc(0)->GetDataType() != ge::DT_BF16) {
        return ge::GRAPH_FAILED;
    }
    stage.legacyTilingBytes = legacyBytes;
    stage.attentionWorkspaceBytes = workspace[0];
    // All added stage scratch is UB and is reset before Attention/post reuse.
    stage.workspaceBytes = workspace[0];
    auto *buffer = static_cast<uint8_t *>(raw->GetData());
    std::memmove(buffer + sizeof(stage), buffer, legacyBytes);
    std::memcpy(buffer, &stage, sizeof(stage));
    raw->SetDataSize(registered.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedSparseAttentionOverlapV4)
    .Tiling(TilingFusedSparseAttentionOverlapV4)
    .TilingParse<FusedSparseAttentionOverlapCompileInfo>(TilingPrepareForFusedSparseAttentionOverlapV4);
}  // namespace optiling
