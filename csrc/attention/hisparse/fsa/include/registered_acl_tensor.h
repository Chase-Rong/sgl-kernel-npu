#ifndef SGLANG_FSA_REGISTERED_ACL_TENSOR_H
#define SGLANG_FSA_REGISTERED_ACL_TENSOR_H

#include "op_api_common.h"

namespace sglang {
namespace npu_kernel {

struct RegisteredAclTensor {
    at::Tensor metadata;
    c10::optional<int64_t> device_address;
};

inline aclTensor *ConvertType(const RegisteredAclTensor &input)
{
    if (!input.device_address.has_value()) {
        return ::ConvertType(input.metadata);
    }
    const auto &tensor = input.metadata;
    TORCH_CHECK(tensor.defined() && tensor.device().is_cpu() && tensor.is_contiguous(),
                "registered FSA source requires contiguous CPU metadata");
    TORCH_CHECK(tensor.storage_offset() == 0 && *input.device_address > 0,
                "registered FSA source must be base-aligned with a valid device address");
    static const auto createTensor = GET_OP_API_FUNC(aclCreateTensor);
    TORCH_CHECK(createTensor != nullptr, "aclCreateTensor is unavailable");
    const auto dataType = kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(tensor.scalar_type())];
    TORCH_CHECK(dataType != ACL_DT_UNDEFINED, "unsupported registered FSA source dtype");
    const int64_t storageSize = tensor.numel();
    auto *result =
        createTensor(tensor.sizes().data(), tensor.dim(), dataType, tensor.strides().data(), 0, ACL_FORMAT_ND,
                     &storageSize, 1, reinterpret_cast<void *>(static_cast<uintptr_t>(*input.device_address)));
    TORCH_CHECK(result != nullptr, "failed to create registered FSA source descriptor");
    return result;
}

}  // namespace npu_kernel
}  // namespace sglang

#endif
