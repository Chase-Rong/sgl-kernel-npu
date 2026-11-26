#pragma once

#include <ATen/ATen.h>
#include <vector>

namespace sglang::npu_kernel {

void ResidentUnionPublish(at::TensorList inputs, int64_t capacity, int64_t layer_index);
void ResidentUnionPublishDirectory(at::TensorList inputs, at::TensorList directory, int64_t capacity,
                                   int64_t layer_index);
void ResidentUnionPublishDirectoryChecked(at::TensorList inputs, at::TensorList directory,
                                          at::TensorList checked_inputs, int64_t capacity, int64_t layer_index,
                                          at::TensorList finish = {});
void ResidentPrepare(at::TensorList inputs, const at::Tensor &output, int64_t capacity, int64_t abi = 1);
void ResidentAcquire(at::TensorList inputs, at::TensorList outputs, int64_t capacity, int64_t layer_index,
                     int64_t abi = 1);
void ResidentComplete(at::TensorList inputs, int64_t capacity, int64_t layer_index, bool check_epoch, int64_t abi = 1);
void ResidentUnionAcquire(at::TensorList inputs, at::TensorList outputs, int64_t capacity, int64_t layer_index,
                          int64_t abi = 1);
void ResidentUnionComplete(at::TensorList inputs, int64_t capacity, int64_t layer_index, bool check_epoch,
                           int64_t abi = 1);

}  // namespace sglang::npu_kernel
