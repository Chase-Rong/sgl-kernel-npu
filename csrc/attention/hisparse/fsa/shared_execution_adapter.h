#pragma once

#include <ATen/ATen.h>
#include <vector>

namespace sglang::npu_kernel {
void SharedAdapterPreflight(at::TensorList inputs, at::TensorList outputs, int64_t max_routes, int64_t abi = 1);
void SharedAdapterInputs(at::TensorList inputs, at::TensorList outputs, int64_t instance, int64_t layer,
                         int64_t abi = 1);
void ValidateSharedAdapterComplete(at::TensorList inputs, const at::Tensor &success, int64_t abi = 1);
void SharedAdapterComplete(at::TensorList inputs, const at::Tensor &success, int64_t abi = 1);
}  // namespace sglang::npu_kernel
