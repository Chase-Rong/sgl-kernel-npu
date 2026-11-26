// Single adapter translation unit: op_api_common.h has non-inline helpers.
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include "op_api_common.h"
#include "shared_runtime.cpp"
#include "fused_sparse_attention_overlap_impl.cpp"
#include "external_plan_warmup.cpp"
