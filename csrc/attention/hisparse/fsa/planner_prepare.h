#pragma once
#include <ATen/ATen.h>
#include <vector>

namespace sglang::npu_kernel {
struct PlannerRawInput {
    at::Tensor query_lengths;
    int64_t input_format;
    int64_t pool_size;
    int64_t real_rows;
    int64_t short_sequence_threshold;
};
void PlannerPrepareFusedRows(at::TensorList inputs, at::TensorList outputs, at::TensorList context,
                             at::TensorList cache, const at::Tensor &table, int64_t capacity, int64_t routes,
                             int64_t host_tokens, int64_t namespace_tag, at::TensorList lifecycle, at::TensorList lease,
                             at::TensorList adapters, int64_t layer_id, at::TensorList directory,
                             at::TensorList metadata, int64_t mutableTail, const PlannerRawInput &raw,
                             const at::Tensor &preparedOwners, const at::Tensor &gatheredVersions,
                             const at::Tensor &rawSelection, const at::Tensor &submissionToken);
}  // namespace sglang::npu_kernel
