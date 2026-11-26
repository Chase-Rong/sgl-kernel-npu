#pragma once
#include <ATen/ATen.h>
namespace sglang::npu_kernel {
at::Tensor HiSparseFusedAttentionThreeStage(
    at::TensorList inputs, at::TensorList outputs, at::TensorList context, at::TensorList cache,
    at::TensorList resident, at::TensorList lease, at::TensorList adapters, const at::Tensor &query,
    at::Tensor &shared_kv, const at::Tensor &full_kv, int64_t address, const at::Tensor &table, at::Tensor &workspace,
    int64_t capacity, int64_t routes, int64_t layer_index, int64_t layer_id, int64_t instance, double scale,
    int64_t abi, at::TensorList metadata, int64_t mutableTail, const at::Tensor &query_lengths,
    const at::Tensor &prepared_owners, const at::Tensor &gathered_versions, int64_t input_format, int64_t pool_size,
    int64_t real_rows, int64_t short_sequence_threshold, const at::Tensor &raw_selection,
    const at::Tensor &submission_token, int64_t current_kv_ready_event);
}
