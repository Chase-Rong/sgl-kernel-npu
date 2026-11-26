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
// Fixed slot order is documented in PLANNER_PREPARE_ABI.md. No allocation or
// Torch tensor computation is performed by this entry point.
void PlannerPrepare(at::TensorList inputs, at::TensorList outputs, int64_t capacity, int64_t max_routes,
                    int64_t host_tokens, int64_t abi_version);
void PlannerPrepareCached(at::TensorList inputs, at::TensorList outputs, at::TensorList context, at::TensorList cache,
                          int64_t capacity, int64_t max_routes, int64_t host_tokens, int64_t namespace_tag,
                          int64_t abi_version = 1);
void PlannerPrepareExecution(at::TensorList inputs, at::TensorList outputs, at::TensorList context,
                             at::TensorList cache, const at::Tensor &table, int64_t capacity, int64_t routes,
                             int64_t host_tokens, int64_t namespace_tag, at::TensorList lifecycle, at::TensorList lease,
                             at::TensorList adapters, int64_t layer_id, at::TensorList directory,
                             const at::Tensor &hostKv, int64_t hostKvAddress, at::Tensor &selectionKv,
                             at::TensorList metadata = {}, int64_t mutableTail = 0);
void PlannerPrepareFused(at::TensorList inputs, at::TensorList outputs, at::TensorList context, at::TensorList cache,
                         const at::Tensor &table, int64_t capacity, int64_t routes, int64_t host_tokens,
                         int64_t namespace_tag, at::TensorList lifecycle, at::TensorList lease, at::TensorList adapters,
                         int64_t layer_id, at::TensorList directory, at::TensorList metadata, int64_t mutableTail,
                         const PlannerRawInput &raw, const at::Tensor &preparedOwners,
                         const at::Tensor &gatheredVersions, const at::Tensor &rawSelection,
                         const at::Tensor &submissionToken = {});
void PlannerPrepareFusedRows(at::TensorList inputs, at::TensorList outputs, at::TensorList context,
                             at::TensorList cache, const at::Tensor &table, int64_t capacity, int64_t routes,
                             int64_t host_tokens, int64_t namespace_tag, at::TensorList lifecycle, at::TensorList lease,
                             at::TensorList adapters, int64_t layer_id, at::TensorList directory,
                             at::TensorList metadata, int64_t mutableTail, const PlannerRawInput &raw,
                             const at::Tensor &preparedOwners, const at::Tensor &gatheredVersions,
                             const at::Tensor &rawSelection, const at::Tensor &submissionToken = {});
}  // namespace sglang::npu_kernel
