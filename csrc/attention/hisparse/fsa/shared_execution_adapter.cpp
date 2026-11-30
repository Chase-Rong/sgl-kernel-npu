#include "shared_execution_adapter.h"
#include "configured_resident.h"
#include "fsa_platform.h"

#include <ATen/DeviceGuard.h>
#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <cstring>

namespace sglang::npu_kernel {
namespace {
void Check(const at::Tensor &tensor, const at::Tensor &reference, at::ScalarType dtype, at::IntArrayRef shape)
{
    TORCH_CHECK(tensor.defined() && tensor.device() == reference.device() && tensor.is_contiguous() &&
                    tensor.scalar_type() == dtype && tensor.sizes().equals(shape),
                "HiSparse shared adapter tensor contract mismatch");
}

void CheckInput(const at::Tensor &reference, int64_t abi)
{
    TORCH_CHECK(abi == 1 && reference.defined() && reference.device().type() == at::DeviceType::PrivateUse1 &&
                    reference.is_contiguous(),
                "HiSparse shared adapter requires ABI1 NPU tensors");
    const char *soc = aclrtGetSocName();
    TORCH_CHECK(FsaPlatform::Supports(FsaPlatform::Resolve(soc)), "HiSparse shared adapter build does not support SoC ",
                soc ? soc : "<null>");
}

bool Overlaps(const at::Tensor &first, const at::Tensor &second)
{
    auto firstAddress = reinterpret_cast<uintptr_t>(first.data_ptr());
    auto secondAddress = reinterpret_cast<uintptr_t>(second.data_ptr());
    return firstAddress <= secondAddress ? secondAddress - firstAddress < first.nbytes()
                                         : firstAddress - secondAddress < second.nbytes();
}

void CheckAliases(at::TensorList inputs, at::TensorList outputs, std::initializer_list<size_t> mutableInputs)
{
    for (size_t output = 0; output < outputs.size(); ++output) {
        for (const auto &input : inputs)
            TORCH_CHECK(!Overlaps(outputs[output], input), "HiSparse adapter output/input overlap");
        for (size_t previous = 0; previous < output; ++previous)
            TORCH_CHECK(!Overlaps(outputs[output], outputs[previous]), "HiSparse adapter output overlap");
    }
    for (size_t changed : mutableInputs)
        for (size_t other = 0; other < inputs.size(); ++other)
            if (changed != other)
                TORCH_CHECK(!Overlaps(inputs[changed], inputs[other]), "HiSparse adapter mutable input overlap");
}

template <size_t Count>
std::array<void *, Count> Record(at::TensorList tensors, const c10_npu::NPUStream &stream)
{
    std::array<void *, Count> pointers{};
    for (size_t index = 0; index < Count; ++index) {
        pointers[index] = tensors[index].data_ptr();
        c10_npu::NPUCachingAllocator::recordStream(tensors[index].storage().data_ptr(), stream);
    }
    return pointers;
}

void CheckGeometry(int64_t batches, int64_t rows, int64_t topk, int64_t requests)
{
    TORCH_CHECK(batches > 0 && batches <= 1024 && rows >= batches && rows <= 6144 && topk > 0 && topk <= 2051 &&
                    requests > 0 && requests <= 32767,
                "HiSparse shared adapter geometry outside supported limits");
}
}  // namespace

void SharedAdapterPreflight(at::TensorList inputs, at::TensorList outputs, int64_t max_routes, int64_t abi)
{
    TORCH_CHECK(inputs.size() == 5 && outputs.size() == 2, "HiSparse preflight expects 5 inputs/2 outputs");
    const auto &keys = inputs[0];
    CheckInput(keys, abi);
    TORCH_CHECK(keys.dim() == 2 && inputs[1].dim() == 1 && inputs[3].dim() == 1,
                "HiSparse preflight requires keys[T,K], ends[B], generation[Q]");
    const auto rows = keys.size(0), topk = keys.size(1), batches = inputs[1].numel(), requests = inputs[3].numel();
    CheckGeometry(batches, rows, topk, requests);
    TORCH_CHECK(max_routes > 0 && max_routes <= 6, "HiSparse preflight routes outside supported limits");
    Check(keys, keys, at::kLong, {rows, topk});
    Check(inputs[1], keys, at::kInt, {batches});
    Check(inputs[2], keys, at::kLong, {batches});
    Check(inputs[3], keys, at::kLong, {requests});
    Check(inputs[4], keys, at::kInt, {});
    for (const auto &output : outputs)
        Check(output, keys, at::kLong, {batches});
    CheckAliases(inputs, outputs, {4});
    c10::DeviceGuard guard(keys.device());
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto source = Record<5>(inputs, stream);
    const auto destination = Record<2>(outputs, stream);
    void *rawStream = stream.stream(false);
    uint32_t blocks = std::min<int64_t>(8, (batches + 1) / 2);
    auto launch = [=]() -> int {
        auto result = shared_adapter_preflight_configured(blocks, rawStream, source[0], source[1], source[2], source[3],
                                                          source[4], destination[0], destination[1], batches, rows,
                                                          topk, requests, max_routes);
        TORCH_CHECK(result == 0, "HiSparse preflight enqueue failed: ", result);
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("shared_adapter_preflight", launch);
}

void SharedAdapterInputs(at::TensorList inputs, at::TensorList outputs, int64_t instance, int64_t layer, int64_t abi)
{
    TORCH_CHECK(inputs.size() == 9 && outputs.size() == 5, "HiSparse inputs adapter expects 9 inputs/5 outputs");
    const auto &owners = inputs[0];
    CheckInput(owners, abi);
    TORCH_CHECK(owners.dim() == 1 && inputs[2].dim() == 3 && inputs[2].size(1) == 1 && inputs[4].dim() == 1,
                "HiSparse inputs adapter requires owners[B], logical[T,1,K], active[Q]");
    const auto batches = owners.numel(), rows = inputs[2].size(0), topk = inputs[2].size(2),
               requests = inputs[4].numel();
    CheckGeometry(batches, rows, topk, requests);
    Check(owners, owners, at::kLong, {batches});
    Check(inputs[1], owners, at::kInt, {rows});
    Check(inputs[2], owners, at::kInt, {rows, 1, topk});
    Check(inputs[3], owners, at::kInt, {rows, topk});
    Check(inputs[4], owners, at::kBool, {requests});
    for (size_t index = 5; index < 9; ++index)
        Check(inputs[index], owners, at::kLong, {requests});
    Check(outputs[0], owners, at::kLong, {batches, 9});
    Check(outputs[1], owners, at::kLong, {batches});
    Check(outputs[2], owners, at::kInt, {rows});
    Check(outputs[3], owners, at::kInt, {rows, 1, topk});
    Check(outputs[4], owners, at::kInt, {rows, topk});
    CheckAliases(inputs, outputs, {});
    c10::DeviceGuard guard(owners.device());
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto source = Record<9>(inputs, stream);
    const auto destination = Record<5>(outputs, stream);
    void *rawStream = stream.stream(false);
    uint32_t blocks = std::min<int64_t>(8, (rows * topk + 511) / 512);
    auto launch = [=]() -> int {
        auto result = shared_adapter_inputs_configured(blocks, rawStream, source[0], source[1], source[2], source[3],
                                                       source[4], source[5], source[6], source[7], source[8],
                                                       destination[0], destination[1], destination[2], destination[3],
                                                       destination[4], batches, rows, topk, requests, instance, layer);
        TORCH_CHECK(result == 0, "HiSparse inputs adapter enqueue failed: ", result);
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("shared_adapter_inputs", launch);
}

void ValidateSharedAdapterComplete(at::TensorList inputs, const at::Tensor &success, int64_t abi)
{
    TORCH_CHECK(inputs.size() == 14, "HiSparse completion adapter expects 14 inputs");
    const auto &owners = inputs[0];
    CheckInput(owners, abi);
    TORCH_CHECK(owners.dim() == 1 && inputs[4].dim() == 2 && inputs[6].dim() == 1 && inputs[11].dim() == 2,
                "HiSparse completion adapter requires owners[B], ready[B,W], active[Q], payload[Q,C]");
    const auto batches = owners.numel(), requests = inputs[6].numel(), width = inputs[4].size(1),
               capacity = inputs[11].size(1);
    TORCH_CHECK(batches > 0 && batches <= 1024 && requests > 0 && requests <= 32767 && width > 0 && width <= 16384 &&
                    capacity > 0 && capacity <= 16384,
                "HiSparse completion adapter geometry outside supported limits");
    Check(owners, owners, at::kLong, {batches});
    for (size_t index = 1; index < 3; ++index)
        Check(inputs[index], owners, at::kLong, {batches, 9});
    Check(inputs[3], owners, at::kInt, {batches});
    Check(inputs[4], owners, at::kInt, {batches, width});
    Check(inputs[5], owners, at::kInt, {batches});
    for (size_t index = 6; index < 8; ++index)
        Check(inputs[index], owners, at::kBool, {requests});
    for (size_t index = 8; index < 10; ++index)
        Check(inputs[index], owners, at::kLong, {requests});
    Check(inputs[10], owners, at::kInt, {requests});
    for (size_t index = 11; index < 13; ++index)
        Check(inputs[index], owners, at::kBool, {requests, capacity});
    Check(inputs[13], owners, at::kInt, {});
    Check(success, owners, at::kBool, {requests});
    std::array<at::Tensor, 1> outputs{success};
    CheckAliases(inputs, outputs, {11, 12, 13});
}

void SharedAdapterComplete(at::TensorList inputs, const at::Tensor &success, int64_t abi)
{
    ValidateSharedAdapterComplete(inputs, success, abi);
    const auto &owners = inputs[0];
    const auto batches = owners.numel(), requests = inputs[6].numel();
    const auto width = inputs[4].size(1), capacity = inputs[11].size(1);
    std::array<at::Tensor, 1> outputs{success};
    c10::DeviceGuard guard(owners.device());
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto source = Record<14>(inputs, stream);
    const auto destination = Record<1>(outputs, stream);
    void *rawStream = stream.stream(false);
    uint32_t blocks = std::min<int64_t>(8, (requests + 1) / 2);
    auto launch = [=]() -> int {
        auto result = shared_adapter_complete_configured(blocks, rawStream, source[0], source[1], source[2], source[3],
                                                         source[4], source[5], source[6], source[7], source[8],
                                                         source[9], source[10], source[11], source[12], source[13],
                                                         destination[0], batches, requests, width, capacity);
        TORCH_CHECK(result == 0, "HiSparse completion adapter enqueue failed: ", result);
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("shared_adapter_complete", launch);
}
}  // namespace sglang::npu_kernel
