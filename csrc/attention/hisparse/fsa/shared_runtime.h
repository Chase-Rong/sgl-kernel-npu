#pragma once
#include <cstdint>
namespace sglang::npu_kernel {
int64_t SharedLastWorkspaceBytes();
int64_t SharedWorkspaceBytes();
}  // namespace sglang::npu_kernel
