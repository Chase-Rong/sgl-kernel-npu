#pragma once

#include <ATen/ATen.h>
#include <vector>

namespace sglang::npu_kernel {
void SharedAdapterComplete(at::TensorList inputs, const at::Tensor &success, int64_t abi = 1);
}  // namespace sglang::npu_kernel
