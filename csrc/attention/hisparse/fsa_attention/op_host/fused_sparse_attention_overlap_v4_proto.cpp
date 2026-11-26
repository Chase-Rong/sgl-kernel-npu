#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
namespace ops {
ge::graphStatus InferShapeFusedSparseAttentionOverlapV4(gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr)
        return ge::GRAPH_FAILED;
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferDataTypeFusedSparseAttentionOverlapV4(gert::InferDataTypeContext *context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
IMPL_OP(FusedSparseAttentionOverlapV4)
    .InferShape(InferShapeFusedSparseAttentionOverlapV4)
    .InferDataType(InferDataTypeFusedSparseAttentionOverlapV4);
}  // namespace ops
