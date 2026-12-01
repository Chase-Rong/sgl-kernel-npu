#include "resident_lifecycle.h"
#include "resident_lifecycle_contract.h"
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
#include <initializer_list>
#include <utility>

namespace sglang::npu_kernel {
namespace {

struct Geometry {
    uint32_t rows;
    uint32_t topk;
    uint32_t requests;
    uint32_t layers;
    uint32_t capacity;
    uint32_t layer;
};

void Check(const at::Tensor &tensor, const at::Tensor &reference, at::ScalarType dtype, at::IntArrayRef shape,
           const char *name)
{
    TORCH_CHECK(tensor.defined() && tensor.device() == reference.device() && tensor.is_contiguous() &&
                    tensor.scalar_type() == dtype && tensor.sizes().equals(shape),
                "resident lifecycle invalid ", name);
}

bool Overlaps(const at::Tensor &left, const at::Tensor &right)
{
    const auto left_address = reinterpret_cast<uintptr_t>(left.data_ptr());
    const auto right_address = reinterpret_cast<uintptr_t>(right.data_ptr());
    return left.nbytes() != 0 && right.nbytes() != 0 &&
           (left_address <= right_address ? right_address - left_address < left.nbytes()
                                          : left_address - right_address < right.nbytes());
}

bool Aliases(const at::Tensor &left, const at::Tensor &right)
{
    return left.storage().unsafeGetStorageImpl() == right.storage().unsafeGetStorageImpl() || Overlaps(left, right);
}

void CheckMutableAliases(at::TensorList inputs, std::initializer_list<size_t> mutable_indices)
{
    for (const auto mutable_index : mutable_indices)
        for (size_t index = 0; index < inputs.size(); ++index)
            if (index != mutable_index)
                TORCH_CHECK(!Overlaps(inputs[mutable_index], inputs[index]),
                            "resident lifecycle mutable/readonly alias");
}

Geometry CheckState(at::TensorList inputs, size_t bank_index, size_t state_index, const at::Tensor &keys,
                    int64_t capacity, int64_t layer_index, bool union_plan = false)
{
    using namespace ResidentLifecycle;
    TORCH_CHECK(keys.defined() && keys.device().type() == at::DeviceType::PrivateUse1 && keys.dim() == 2 &&
                    keys.size(0) >= 0 && keys.size(0) <= (union_plan ? 1024 : kMaxRows) && keys.size(1) > 0 &&
                    keys.size(1) <= (union_plan ? 16384 : kMaxTopk),
                "resident lifecycle requires NPU keys [T,K]");
    TORCH_CHECK(capacity > 0 && capacity <= kMaxCapacity && inputs[state_index].defined() &&
                    inputs[state_index].dim() == 1 && inputs[bank_index].defined() && inputs[bank_index].dim() == 2,
                "resident lifecycle invalid fixed-bank geometry");
    const auto requests = inputs[state_index].size(0);
    const auto layers = inputs[bank_index].size(0);
    TORCH_CHECK(requests > 0 && requests <= kMaxRequests && layers > 0 && layers <= UINT32_MAX && layer_index >= 0 &&
                    layer_index < layers,
                "resident lifecycle invalid request/layer geometry");
    const auto bank_width = requests * capacity + 1;
    TORCH_CHECK(layers <= INT64_MAX / bank_width / sizeof(int64_t), "resident lifecycle bank byte size overflow");
    Check(keys, keys, at::kLong, {keys.size(0), keys.size(1)}, "keys");
    Check(inputs[bank_index], keys, at::kLong, {layers, bank_width}, "bankIdentity");
    for (size_t index = bank_index + 1; index < bank_index + 4; ++index)
        Check(inputs[index], keys, at::kBool, {layers, bank_width}, "bank flags");
    for (size_t index = state_index; index < state_index + 3; ++index)
        Check(inputs[index], keys, at::kLong, {requests}, "owner snapshots");
    Check(inputs[state_index + 3], keys, at::kChar, {requests}, "release");
    Check(inputs[state_index + 4], keys, at::kBool, {requests}, "blocked");
    Check(inputs[state_index + 5], keys, at::kInt, {requests}, "layerInflight");
    Check(inputs[state_index + 6], keys, at::kLong, {requests}, "layerSerial");
    Check(inputs[state_index + 7], keys, at::kInt, {requests}, "aggregateInflight");
    return {static_cast<uint32_t>(keys.size(0)), static_cast<uint32_t>(keys.size(1)),
            static_cast<uint32_t>(requests),     static_cast<uint32_t>(layers),
            static_cast<uint32_t>(capacity),     static_cast<uint32_t>(layer_index)};
}

void CheckLease(at::TensorList lease, const at::Tensor &reference, const Geometry &geometry, bool independent_storage)
{
    const int64_t requests = geometry.requests;
    Check(lease[0], reference, at::kBool, {requests}, "leaseActive");
    for (size_t index = 1; index < 5; ++index)
        Check(lease[index], reference, at::kLong, {requests}, "lease snapshot");
    Check(lease[5], reference, at::kBool, {requests}, "terminal");
    Check(lease[6], reference, at::kLong, {geometry.rows}, "leaseOwners");
    Check(lease[7], reference, at::kLong, {geometry.rows, geometry.topk}, "leaseKeys");
    Check(lease[8], reference, at::kLong, {geometry.rows, geometry.topk}, "leaseSlots");
    Check(lease[9], reference, at::kBool, {geometry.rows, geometry.topk}, "leaseCacheable");
    if (independent_storage)
        for (size_t index = 0; index < 10; ++index)
            for (size_t previous = 0; previous < index; ++previous)
                TORCH_CHECK(!Aliases(lease[index], lease[previous]),
                            "resident lifecycle lease storages must be independent");
}

void CheckPlatform()
{
    const auto *soc = aclrtGetSocName();
    TORCH_CHECK(FsaPlatform::Supports(FsaPlatform::Resolve(soc)), "resident lifecycle build does not support SoC ",
                soc ? soc : "<null>");
}

template <size_t Count>
std::array<void *, Count> Record(at::TensorList inputs, const c10_npu::NPUStream &stream)
{
    std::array<void *, Count> pointers{};
    TORCH_CHECK(inputs.size() <= Count, "resident record pointer capacity exceeded");
    for (size_t index = 0; index < inputs.size(); ++index) {
        pointers[index] = inputs[index].data_ptr();
        c10_npu::NPUCachingAllocator::recordStream(inputs[index].storage().data_ptr(), stream);
    }
    return pointers;
}

}  // namespace

void ResidentPrepare(at::TensorList inputs, const at::Tensor &output, int64_t capacity, int64_t abi)
{
    using namespace ResidentLifecycle;
    TORCH_CHECK(abi == kAbi && inputs.size() == 14, "resident prepare ABI1 requires 14 inputs");
    const auto &slots = inputs[0];
    TORCH_CHECK(slots.defined() && slots.device().type() == at::DeviceType::PrivateUse1 && slots.dim() == 1 &&
                    slots.size(0) <= kMaxRows,
                "resident prepare requires NPU slots [N] within the ABI row limit");
    TORCH_CHECK(capacity > 0 && capacity <= kMaxCapacity && inputs[3].defined() && inputs[3].dim() == 2 &&
                    inputs[7].defined() && inputs[7].dim() == 1,
                "resident prepare invalid fixed-bank geometry");
    const int64_t rows = slots.size(0);
    const int64_t requests = inputs[7].size(0);
    const int64_t layers = inputs[3].size(0);
    TORCH_CHECK(requests > 0 && requests <= kMaxRequests && layers > 0 && layers <= UINT32_MAX,
                "resident prepare invalid request/layer geometry");
    const int64_t bank_width = requests * capacity + 1;
    TORCH_CHECK(layers <= INT64_MAX / bank_width / sizeof(int64_t), "resident prepare bank byte size overflow");
    Check(slots, slots, at::kLong, {rows}, "prepare slots");
    Check(inputs[1], slots, at::kLong, {rows}, "prepare generations");
    Check(inputs[2], slots, at::kLong, {}, "prepare epoch");
    Check(inputs[3], slots, at::kLong, {layers, bank_width}, "prepare identity");
    for (size_t index = 4; index < 7; ++index)
        Check(inputs[index], slots, at::kBool, {layers, bank_width}, "prepare bank flags");
    for (size_t index = 7; index < 10; ++index)
        Check(inputs[index], slots, at::kLong, {requests}, "prepare owner snapshots");
    Check(inputs[10], slots, at::kChar, {requests}, "prepare release");
    Check(inputs[11], slots, at::kBool, {requests}, "prepare blocked");
    Check(inputs[12], slots, at::kInt, {requests}, "prepare aggregate inflight");
    Check(inputs[13], slots, at::kInt, {}, "prepare error");
    Check(output, slots, at::kLong, {rows}, "prepare output");
    CheckMutableAliases(inputs, {3, 4, 5, 6, 7, 8, 9, 10, 11, 13});
    for (const auto &input : inputs)
        TORCH_CHECK(!Overlaps(output, input), "resident prepare output/input overlap");
    c10::DeviceGuard guard(slots.device());
    CheckPlatform();
    const auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(stream.device_index() == slots.device().index(), "resident prepare device mismatch");
    const auto source = Record<14>(inputs, stream);
    c10_npu::NPUCachingAllocator::recordStream(output.storage().data_ptr(), stream);
    void *destination = output.data_ptr();
    void *raw_stream = stream.stream(false);
    const uint32_t blocks = std::min<uint32_t>(8, (requests + 1) / 2);
    const uint32_t gather_blocks =
        std::max<uint32_t>(1, std::min<uint32_t>(8, (rows + 2 * kThreads - 1) / (2 * kThreads)));
    auto launch = [=]() -> int {
        const auto status = resident_prepare_configured(
            blocks, raw_stream, source[0], source[1], source[2], source[3], source[4], source[5], source[6], source[7],
            source[8], source[9], source[10], source[11], source[12], source[13], static_cast<uint32_t>(rows),
            static_cast<uint32_t>(requests), static_cast<uint32_t>(capacity), static_cast<uint32_t>(layers));
        TORCH_CHECK(status == 0, "resident prepare enqueue failed: ", status);
        const auto gather_status =
            resident_prepare_gather_configured(gather_blocks, raw_stream, source[0], source[9], destination,
                                               static_cast<uint32_t>(rows), static_cast<uint32_t>(requests));
        TORCH_CHECK(gather_status == 0, "resident prepare gather enqueue failed: ", gather_status);
        return gather_status;
    };
    at_npu::native::OpCommand::RunOpApi("resident_prepare", launch);
}

namespace {
void AcquireCommon(at::TensorList inputs, at::TensorList outputs, int64_t capacity, int64_t layer_index, int64_t abi,
                   bool union_plan)
{
    TORCH_CHECK(abi == ResidentLifecycle::kAbi && inputs.size() == (union_plan ? 18 : 17) &&
                    outputs.size() == (union_plan ? 11 : 10),
                "resident acquire ABI1 requires ", union_plan ? 18 : 17, " inputs and ", union_plan ? 11 : 10,
                " preallocated outputs");
    const auto geometry = CheckState(inputs, 4, 8, inputs[1], capacity, layer_index, union_plan);
    const auto &keys = inputs[1];
    Check(inputs[0], keys, at::kLong, {geometry.rows}, "rowOwners");
    Check(inputs[2], keys, union_plan ? at::kInt : at::kLong, {geometry.rows, geometry.topk}, "slots");
    Check(inputs[3], keys, at::kBool, {geometry.rows, geometry.topk}, "cacheable");
    Check(inputs[16], keys, at::kInt, {}, "lifecycleError");
    CheckLease(outputs, keys, geometry, true);
    if (union_plan) {
        TORCH_CHECK(geometry.rows > 0, "union lifecycle requires a nonempty batch");
        Check(inputs[17], keys, at::kInt, {geometry.rows}, "union counts");
        Check(outputs[10], keys, at::kInt, {geometry.rows}, "lease union counts");
        for (size_t index = 0; index < 10; ++index)
            TORCH_CHECK(!Aliases(outputs[10], outputs[index]), "union count/lease alias");
    }
    CheckMutableAliases(inputs, {4, 5, 6, 7, 13, 14, 15, 16});
    for (const auto &output : outputs)
        for (const auto &input : inputs)
            TORCH_CHECK(!Aliases(output, input), "resident acquire snapshot/input alias");
    c10::DeviceGuard guard(keys.device());
    CheckPlatform();
    const auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(stream.device_index() == keys.device().index(), "resident acquire device mismatch");
    const auto source = Record<18>(inputs, stream);
    const auto lease = Record<11>(outputs, stream);
    void *raw_stream = stream.stream(false);
    const uint32_t snapshot_blocks = std::max<uint32_t>(1, std::min<uint32_t>(32, (geometry.rows + 1) / 2));
    const uint32_t request_blocks = std::min<uint32_t>(8, (geometry.requests + 1) / 2);
    auto launch = [=]() -> int {
        const auto snapshot_status =
            union_plan
                ? resident_union_snapshot_configured(snapshot_blocks, raw_stream, source[0], source[1], source[2],
                                                     source[3], source[17], source[16], lease[6], lease[7], lease[8],
                                                     lease[9], lease[10], geometry.rows, geometry.topk,
                                                     geometry.requests, geometry.capacity)
                : resident_snapshot_configured(snapshot_blocks, raw_stream, source[0], source[1], source[2], source[3],
                                               source[12], lease[6], lease[7], lease[8], lease[9], geometry.rows,
                                               geometry.topk, geometry.requests, geometry.capacity);
        TORCH_CHECK(snapshot_status == 0, "resident snapshot enqueue failed: ", snapshot_status);
        const auto status = resident_acquire_configured(
            request_blocks, raw_stream, union_plan ? lease[6] : source[0], source[4], source[5], source[6], source[7],
            source[8], source[9], source[10], source[11], source[12], source[13], source[14], source[15], source[16],
            lease[0], lease[1], lease[2], lease[3], lease[4], lease[5], lease[6], lease[7], lease[8],
            union_plan ? lease[10] : nullptr, geometry.rows, geometry.topk, geometry.requests, geometry.capacity,
            geometry.layer);
        TORCH_CHECK(status == 0, "resident acquire enqueue failed: ", status);
        return status;
    };
    at_npu::native::OpCommand::RunOpApi(union_plan ? "resident_union_acquire" : "resident_acquire", launch);
}

void CompleteCommon(at::TensorList inputs, int64_t capacity, int64_t layer_index, bool check_epoch, int64_t abi,
                    bool union_plan, bool unique_union = false, at::TensorList directory = {},
                    at::TensorList checked_inputs = {}, at::TensorList finish = {})
{
    TORCH_CHECK(abi == ResidentLifecycle::kAbi && inputs.size() == (union_plan ? 26 : 25),
                "resident complete ABI1 requires ", union_plan ? 26 : 25, " inputs");
    const auto geometry = CheckState(inputs, 10, 14, inputs[7], capacity, layer_index, union_plan);
    const auto &keys = inputs[7];
    CheckLease(inputs, keys, geometry, false);
    if (union_plan) Check(inputs[25], keys, at::kInt, {geometry.rows}, "lease union counts");
    Check(inputs[22], keys, at::kBool, {geometry.requests}, "successMask");
    TORCH_CHECK(inputs[23].defined() && inputs[23].device() == keys.device() && inputs[23].is_contiguous() &&
                    inputs[23].scalar_type() == at::kLong && inputs[23].numel() == 1 && inputs[23].dim() <= 1,
                "resident lifecycle invalid currentEpoch scalar or [1]");
    Check(inputs[24], keys, at::kInt, {}, "lifecycleError");
    CheckMutableAliases(inputs, {5, 10, 11, 12, 13, 17, 19, 21, 24});
    uint32_t directory_width = 2;
    while (directory_width < 2 * geometry.capacity)
        directory_width <<= 1;
    std::array<void *, 2> directory_pointers{};
    const bool with_directory = !directory.empty();
    if (with_directory) {
        TORCH_CHECK(unique_union && directory.size() == 2, "invalid private publication directory");
        Check(directory[0], keys, at::kInt, {geometry.requests, directory_width}, "directory entries");
        Check(directory[1], keys, at::kLong, {geometry.requests, 8}, "directory control");
        TORCH_CHECK(!Aliases(directory[0], directory[1]), "directory self alias");
        for (const auto &tensor : directory)
            for (const auto &input : inputs)
                TORCH_CHECK(!Aliases(tensor, input), "directory/publication state alias");
    }
    if (!checked_inputs.empty()) {
        TORCH_CHECK(with_directory && unique_union, "checked completion requires a private union directory");
        ValidateSharedAdapterComplete(checked_inputs, inputs[22]);
        TORCH_CHECK(checked_inputs[0].numel() == geometry.rows && checked_inputs[4].size(1) == geometry.topk &&
                        checked_inputs[6].numel() == geometry.requests &&
                        checked_inputs[11].size(1) == geometry.capacity,
                    "checked completion/publication geometry differs");
        for (const auto pair : {std::pair<size_t, size_t>{6, 0}, {7, 5}, {8, 4}, {9, 20}, {10, 19}, {13, 24}})
            TORCH_CHECK(checked_inputs[pair.first].data_ptr() == inputs[pair.second].data_ptr(),
                        "checked completion differs from the resident lease owner");
        const int64_t bank_offset = geometry.layer * (int64_t(geometry.requests) * geometry.capacity + 1);
        for (size_t field = 0; field < 2; ++field)
            TORCH_CHECK(checked_inputs[11 + field].data_ptr() ==
                            static_cast<const bool *>(inputs[12 + field].data_ptr()) + bank_offset,
                        "checked completion differs from the resident payload bank");
        for (size_t field = 0; field < 6; ++field) {
            for (size_t changed : {size_t(5), size_t(10), size_t(11), size_t(12), size_t(13), size_t(17), size_t(19),
                                   size_t(21), size_t(24)})
                TORCH_CHECK(!Overlaps(checked_inputs[field], inputs[changed]),
                            "checked completion input/publication mutation alias");
            for (const auto &tensor : directory)
                TORCH_CHECK(!Overlaps(checked_inputs[field], tensor), "checked completion input/directory alias");
        }
        for (size_t field = 0; field < inputs.size(); ++field)
            if (field != 22)
                TORCH_CHECK(!Overlaps(inputs[22], inputs[field]), "checked success/publication input alias");
    }
    c10::DeviceGuard guard(keys.device());
    CheckPlatform();
    const auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(stream.device_index() == keys.device().index(), "resident complete device mismatch");
    const auto source = Record<26>(inputs, stream);
    std::array<void *, 3> finish_pointers{};
    uint32_t finish_tokens = 0, finish_heads = 0;
    if (!finish.empty()) {
        TORCH_CHECK(finish.size() == 3 && !checked_inputs.empty(),
                    "private finish requires output, row mapping and native owners");
        const auto &output = finish[0];
        TORCH_CHECK(output.device() == keys.device() && output.is_contiguous() && output.dim() == 3 &&
                        output.size(0) > 0 && output.size(0) <= 6144 &&
                        output.size(1) > 0 && output.size(1) <= UINT32_MAX / 512 && output.size(2) == 512 &&
                        (output.scalar_type() == at::kHalf || output.scalar_type() == at::kBFloat16),
                    "private finish requires contiguous NoPE512 output and a uint32 row width");
        Check(finish[1], keys, at::kInt, {output.size(0)}, "private finish row mapping");
        Check(finish[2], keys, at::kLong, {geometry.rows}, "private finish native owners");
        for (const auto &tensor : inputs)
            TORCH_CHECK(!Overlaps(output, tensor), "private finish output/state alias");
        for (const auto &tensor : checked_inputs)
            TORCH_CHECK(!Overlaps(output, tensor), "private finish output/adapter alias");
        for (const auto &tensor : directory)
            TORCH_CHECK(!Overlaps(output, tensor), "private finish output/directory alias");
        TORCH_CHECK(!Overlaps(output, finish[1]), "private finish output/row alias");
        TORCH_CHECK(!Overlaps(output, finish[2]), "private finish output/owner alias");
        finish_pointers = Record<3>(finish, stream);
        finish_tokens = output.size(0);
        finish_heads = output.size(1);
    }
    std::array<void *, 14> checked_pointers{};
    if (!checked_inputs.empty()) checked_pointers = Record<14>(checked_inputs, stream);
    if (with_directory) directory_pointers = Record<2>(directory, stream);
    void *raw_stream = stream.stream(false);
    const uint32_t blocks = std::min<uint32_t>(8, (geometry.requests + 1) / 2);
    auto launch = [=]() -> int {
        auto dispatch = [&](auto configured, auto... directory_arguments) {
            return configured(blocks, raw_stream, source[0], source[1], source[2], source[3], source[4], source[5],
                              source[6], source[7], source[8], source[9], source[10], source[11], source[12],
                              source[13], source[14], source[15], source[16], source[17], source[18], source[19],
                              source[20], source[21], source[22], source[23], source[24],
                              union_plan ? source[25] : nullptr, geometry.rows, geometry.topk, geometry.requests,
                              geometry.capacity, geometry.layers, geometry.layer, static_cast<uint32_t>(check_epoch),
                              directory_arguments...);
        };
        const auto status =
            !checked_inputs.empty()
                ? dispatch(shared_checked_resident_complete_configured, directory_pointers[0], directory_pointers[1],
                           directory_width, checked_pointers[0], checked_pointers[1], checked_pointers[2],
                           checked_pointers[3], checked_pointers[4], checked_pointers[5], finish_pointers[0],
                           finish_pointers[1], finish_pointers[2], finish_tokens, finish_heads)
            : with_directory ? dispatch(resident_union_publish_directory_configured, directory_pointers[0],
                                        directory_pointers[1], directory_width)
            : unique_union   ? dispatch(resident_union_publish_configured)
                             : dispatch(resident_complete_configured);
        TORCH_CHECK(status == 0, "resident complete enqueue failed: ", status);
        return status;
    };
    at_npu::native::OpCommand::RunOpApi(!checked_inputs.empty() ? "hisparse_checked_finalize"
                                        : unique_union          ? "hisparse_union_publish"
                                                       : (union_plan ? "resident_union_complete" : "resident_complete"),
                                        launch);
}
}  // namespace

void ResidentAcquire(at::TensorList inputs, at::TensorList outputs, int64_t capacity, int64_t layer_index, int64_t abi)
{
    AcquireCommon(inputs, outputs, capacity, layer_index, abi, false);
}

void ResidentUnionAcquire(at::TensorList inputs, at::TensorList outputs, int64_t capacity, int64_t layer_index,
                          int64_t abi)
{
    AcquireCommon(inputs, outputs, capacity, layer_index, abi, true);
}

void ResidentComplete(at::TensorList inputs, int64_t capacity, int64_t layer_index, bool check_epoch, int64_t abi)
{
    CompleteCommon(inputs, capacity, layer_index, check_epoch, abi, false);
}

void ResidentUnionComplete(at::TensorList inputs, int64_t capacity, int64_t layer_index, bool check_epoch, int64_t abi)
{
    CompleteCommon(inputs, capacity, layer_index, check_epoch, abi, true);
}

void ResidentUnionPublish(at::TensorList inputs, int64_t capacity, int64_t layer_index)
{
    CompleteCommon(inputs, capacity, layer_index, false, ResidentLifecycle::kAbi, true, true);
}

void ResidentUnionPublishDirectory(at::TensorList inputs, at::TensorList directory, int64_t capacity,
                                   int64_t layer_index)
{
    CompleteCommon(inputs, capacity, layer_index, false, ResidentLifecycle::kAbi, true, true, directory);
}

void ResidentUnionPublishDirectoryChecked(at::TensorList inputs, at::TensorList directory,
                                          at::TensorList checked_inputs, int64_t capacity, int64_t layer_index,
                                          at::TensorList finish)
{
    TORCH_CHECK(checked_inputs.size() == 14, "checked publication requires fourteen adapter inputs");
    CompleteCommon(inputs, capacity, layer_index, false, ResidentLifecycle::kAbi, true, true, directory, checked_inputs,
                   finish);
}

}  // namespace sglang::npu_kernel
