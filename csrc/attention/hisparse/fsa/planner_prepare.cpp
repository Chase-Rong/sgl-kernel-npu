#include "planner_prepare.h"
#include "configured_planner.h"
#include "planner_fused_contract.h"
#include "fsa_platform.h"
#include <ATen/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <limits>
#include <acl/acl_rt.h>
#include "tiling/platform/platform_ascendc.h"

namespace sglang::npu_kernel {
namespace {
void Check(const at::Tensor &t, const at::Tensor &reference, at::ScalarType dtype, at::IntArrayRef shape,
           const char *name)
{
    TORCH_CHECK(
        t.device() == reference.device() && t.is_contiguous() && t.scalar_type() == dtype && t.sizes().equals(shape),
        "external_plan_prepare invalid ", name);
}
bool Overlap(const at::Tensor &a, const at::Tensor &b)
{
    auto x = reinterpret_cast<uintptr_t>(a.data_ptr());
    auto y = reinterpret_cast<uintptr_t>(b.data_ptr());
    return x < y + b.nbytes() && y < x + a.nbytes();
}
uint64_t CheckedSpan(const at::Tensor &tensor)
{
    uint64_t bytes = 0;
    TORCH_CHECK(tensor.defined() && FsaPlannerHost::ByteSpan(tensor.sizes().data(), tensor.strides().data(),
                                                             tensor.dim(), tensor.element_size(), bytes),
                "fused Planner invalid tensor span");
    const auto offset = tensor.storage_offset();
    const uint64_t storageBytes = tensor.storage().nbytes();
    TORCH_CHECK(offset >= 0 && static_cast<uint64_t>(offset) <= storageBytes / tensor.element_size(),
                "fused Planner storage offset overflow");
    const uint64_t offsetBytes = static_cast<uint64_t>(offset) * tensor.element_size();
    TORCH_CHECK(bytes <= storageBytes - offsetBytes &&
                    FsaPlannerHost::AddressFits(reinterpret_cast<uintptr_t>(tensor.data_ptr()), bytes),
                "fused Planner tensor span exceeds storage");
    return bytes;
}

bool SpanOverlap(const at::Tensor &left, const at::Tensor &right)
{
    const auto leftBytes = CheckedSpan(left), rightBytes = CheckedSpan(right);
    return left.device() == right.device() &&
           FsaPlannerHost::SpansOverlap(reinterpret_cast<uintptr_t>(left.data_ptr()), leftBytes,
                                        reinterpret_cast<uintptr_t>(right.data_ptr()), rightBytes);
}

void CheckFusedInputs(at::TensorList i, at::TensorList o, at::TensorList context, at::TensorList cache,
                      const at::Tensor &table, at::TensorList lifecycle, at::TensorList lease, at::TensorList adapters,
                      at::TensorList directory, at::TensorList metadata, int64_t mutableTail, int64_t layerId,
                      const PlannerRawInput &raw, const at::Tensor &preparedOwners, const at::Tensor &gatheredVersions,
                      const at::Tensor &rawSelection, int64_t B, int64_t T, int64_t K, int64_t Q, int64_t C, int64_t W)
{
    const auto &keys = i[0];
    TORCH_CHECK(metadata.size() == 5 && context.size() == 3 && lifecycle.size() == 13 && lease.size() == 11 &&
                    adapters.size() == 5 && layerId >= 0 && mutableTail >= 0 && mutableTail <= UINT32_MAX,
                "fused Planner requires metadata5/context3/lifecycle13/lease11/adapters5");
    const auto &source = metadata[0];
    TORCH_CHECK(
        source.defined() && source.device() == keys.device() && source.scalar_type() == at::kInt && source.dim() == 2,
        "fused Planner raw TopK must be device int32 [rows,columns]");
    const auto &queryLengths = raw.query_lengths;
    TORCH_CHECK(raw.input_format != 0 || queryLengths.defined(), "fused Planner pooled source requires query lengths");
    if (queryLengths.defined()) {
        TORCH_CHECK(
            queryLengths.device() == keys.device() && queryLengths.scalar_type() == at::kInt && queryLengths.dim() == 1,
            "fused Planner query lengths must be device int32 [rows]");
        CheckedSpan(queryLengths);
    }
    const FsaPlannerHost::RawGeometry geometry{raw.input_format,
                                               raw.pool_size,
                                               raw.real_rows,
                                               T,
                                               source.size(0),
                                               source.size(1),
                                               source.stride(0),
                                               source.stride(1),
                                               queryLengths.defined() ? queryLengths.numel() : 0,
                                               queryLengths.defined() ? queryLengths.stride(0) : 0,
                                               K,
                                               raw.short_sequence_threshold};
    uint64_t sourceBytes = 0, lengthBytes = 0;
    const char *failure = FsaPlannerHost::ValidateRaw(geometry, sourceBytes, lengthBytes);
    TORCH_CHECK(failure == nullptr, "fused Planner raw input: ", failure ? failure : "");
    TORCH_CHECK(
        sourceBytes <= CheckedSpan(source) && (!queryLengths.defined() || lengthBytes <= CheckedSpan(queryLengths)),
        "fused Planner raw read exceeds tensor span");
    TORCH_CHECK(metadata[1].device() == keys.device() && metadata[1].scalar_type() == at::kInt &&
                    metadata[1].dim() == 2 && metadata[1].sizes().equals(table.sizes()) && metadata[1].stride(0) >= 0 &&
                    metadata[1].stride(1) > 0,
                "fused Planner source table must match the Host KV page table geometry");
    TORCH_CHECK(metadata[2].device() == keys.device() && metadata[2].is_contiguous() && metadata[2].dim() == 1 &&
                    (metadata[2].numel() == 0 || metadata[2].numel() == T) &&
                    (metadata[2].scalar_type() == at::kInt || metadata[2].scalar_type() == at::kLong),
                "fused Planner positions must be int32/int64 [0] or [T]");
    Check(metadata[3], keys, at::kLong, {Q}, "fused source generations");
    TORCH_CHECK(metadata[4].device() == keys.device() && metadata[4].scalar_type() == at::kLong &&
                    metadata[4].numel() == 1 && metadata[4].is_contiguous(),
                "fused Planner source epoch must be int64 scalar");
    Check(preparedOwners, keys, at::kLong, {B}, "fused prepared owners");
    Check(gatheredVersions, keys, at::kLong, {B}, "fused gathered versions");
    Check(rawSelection, keys, at::kInt, {T, K}, "fused raw selection");
    TORCH_CHECK(lifecycle[0].dim() == 2 && lifecycle[0].size(0) > 0 && lifecycle[0].size(0) <= UINT32_MAX,
                "fused Planner invalid layer banks");
    const int64_t layers = lifecycle[0].size(0), bankWidth = Q * C + 1;
    int64_t selectedLayer = -1;
    for (size_t bank = 0; bank < 4; ++bank) {
        Check(lifecycle[bank], keys, bank == 0 ? at::kLong : at::kBool, {layers, bankWidth}, "fused resident banks");
        CheckedSpan(lifecycle[bank]);
        const auto base = reinterpret_cast<uintptr_t>(lifecycle[bank].data_ptr());
        const auto selected = reinterpret_cast<uintptr_t>(i[6 + bank].data_ptr());
        const uint64_t rowBytes = bankWidth * lifecycle[bank].element_size();
        TORCH_CHECK(selected >= base && (selected - base) % rowBytes == 0 &&
                        (selected - base) / rowBytes < static_cast<uint64_t>(layers),
                    "fused Planner input bank must be an exact resident layer view");
        const int64_t index = (selected - base) / rowBytes;
        TORCH_CHECK(selectedLayer == -1 || selectedLayer == index, "fused Planner bank layers differ");
        selectedLayer = index;
    }
    for (size_t field = 0; field < 3; ++field) {
        Check(context[field], keys, at::kLong, {Q}, "fused owner context");
        Check(lifecycle[4 + field], keys, at::kLong, {Q}, "fused resident identity");
        TORCH_CHECK(context[field].data_ptr() == lifecycle[4 + field].data_ptr(),
                    "fused Planner context must use owner-indexed resident identity");
    }
    Check(lifecycle[7], keys, at::kChar, {Q}, "fused release");
    Check(lifecycle[8], keys, at::kBool, {Q}, "fused blocked");
    Check(lifecycle[9], keys, at::kInt, {Q}, "fused inflight");
    Check(lifecycle[10], keys, at::kLong, {Q}, "fused serial");
    Check(lifecycle[11], keys, at::kInt, {Q}, "fused aggregate");
    Check(lifecycle[12], keys, at::kInt, {}, "fused lifecycle error");
    for (const auto &pair : {std::pair<size_t, size_t>{10, 9}, {11, 8}, {12, 7}, {13, 12}})
        TORCH_CHECK(i[pair.first].data_ptr() == lifecycle[pair.second].data_ptr(),
                    "fused Planner lifecycle differs from owner state");
    Check(lease[0], keys, at::kBool, {Q}, "fused lease active");
    for (size_t field = 1; field < 5; ++field)
        Check(lease[field], keys, at::kLong, {Q}, "fused lease identity");
    Check(lease[5], keys, at::kBool, {Q}, "fused lease terminal");
    Check(lease[6], keys, at::kLong, {B}, "fused lease owners");
    for (size_t field = 7; field < 9; ++field)
        Check(lease[field], keys, at::kLong, {B, W}, "fused lease plan");
    Check(lease[9], keys, at::kBool, {B, W}, "fused lease cacheability");
    Check(lease[10], keys, at::kInt, {B}, "fused lease counts");
    Check(adapters[0], keys, at::kLong, {B, 9}, "fused execution identity");
    Check(adapters[1], keys, at::kLong, {B}, "fused native owners");
    Check(adapters[2], keys, at::kInt, {T}, "fused native rows");
    Check(adapters[3], keys, at::kInt, {T, 1, K}, "fused native logical");
    Check(adapters[4], keys, at::kInt, {T, K}, "fused native union");
    // Metadata inputs are immutable; all generated metadata and state are writable.
    std::vector<at::Tensor> sources(metadata.begin(), metadata.end());
    if (queryLengths.defined()) sources.push_back(queryLengths);
    for (const auto &sourceTensor : sources) {
        CheckedSpan(sourceTensor);
        for (const auto &group : {o, lifecycle, context, cache, lease, adapters, directory})
            for (const auto &target : group)
                TORCH_CHECK(!SpanOverlap(sourceTensor, target), "fused Planner source/state alias");
        for (const auto &target : {i[0], i[3], i[4], table})
            TORCH_CHECK(!SpanOverlap(sourceTensor, target), "fused Planner source/generated metadata alias");
    }
    for (size_t generated : {size_t(0), size_t(3), size_t(4)}) {
        for (size_t other = 0; other < i.size(); ++other)
            if (other != generated)
                TORCH_CHECK(!SpanOverlap(i[generated], i[other]), "fused generated metadata/input alias");
        for (const auto &group : {o, lifecycle, context, cache, lease, adapters, directory})
            for (const auto &target : group)
                TORCH_CHECK(!SpanOverlap(i[generated], target), "fused generated metadata/state alias");
        TORCH_CHECK(!SpanOverlap(i[generated], table), "fused generated metadata/table alias");
    }
    for (const auto &extra : {preparedOwners, gatheredVersions, rawSelection}) {
        for (const auto &group : {i, o, context, cache, lifecycle, lease, adapters, metadata, directory})
            for (const auto &target : group)
                TORCH_CHECK(!SpanOverlap(extra, target), "fused Planner extra output alias");
        TORCH_CHECK(!SpanOverlap(extra, table) && (!queryLengths.defined() || !SpanOverlap(extra, queryLengths)),
                    "fused Planner extra output/source alias");
    }
    TORCH_CHECK(!SpanOverlap(preparedOwners, gatheredVersions), "fused Planner extra outputs overlap");
    TORCH_CHECK(!SpanOverlap(rawSelection, preparedOwners) && !SpanOverlap(rawSelection, gatheredVersions),
                "fused Planner raw selection/extra output alias");
}

uint32_t FusedPlannerCores(FsaPlatform::Architecture architecture, const char *soc, int64_t batches, int64_t rows)
{
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance(soc);
    TORCH_CHECK(platform && platform->GetCoreNumAic() > 0, "fused Planner requires a valid mixed-core platform");
    const int64_t work = architecture == FsaPlatform::Architecture::A3 ? rows : batches;
    return static_cast<uint32_t>(std::min<int64_t>({8, (work + 1) / 2, platform->GetCoreNumAic()}));
}
}  // namespace
namespace {
void PlannerPrepareCommon(at::TensorList i, at::TensorList o, at::TensorList context, at::TensorList cache, int64_t C,
                          int64_t R, int64_t hostTokens, int64_t namespaceTag, const at::Tensor &executionTable = {},
                          at::TensorList lifecycle = {}, at::TensorList lease = {}, at::TensorList adapters = {},
                          int64_t layerId = 0, at::TensorList directory = {}, at::TensorList metadata = {},
                          int64_t mutableTail = 0, const at::Tensor &hostKv = {}, int64_t hostKvAddress = 0,
                          const at::Tensor &selectionKv = {}, const PlannerRawInput *raw = nullptr,
                          const at::Tensor &preparedOwners = {}, const at::Tensor &gatheredVersions = {},
                          const at::Tensor &rawSelection = {}, const at::Tensor &submissionToken = {},
                          bool rowOnly = false)
{
    TORCH_CHECK(!rowOnly || raw != nullptr, "row-only Planner requires the fused entry");
    TORCH_CHECK(i.size() == 14 && o.size() == 23, "external_plan_prepare ABI3 requires 14 inputs and 23 outputs");
    const auto &keys = i[0];
    TORCH_CHECK(keys.device().type() == at::DeviceType::PrivateUse1 && keys.dim() == 2 && keys.size(0) > 0 &&
                    keys.size(1) > 0 && keys.size(1) <= 2051,
                "external_plan_prepare requires NPU physical keys [T,K]");
    c10::DeviceGuard guard(keys.device());
    auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(stream.device_index() == keys.device().index(), "planner current device mismatch");
    TORCH_CHECK(i[2].dim() == 1 && o[7].dim() == 2 && i[6].dim() == 2 && o[22].dim() == 3,
                "external_plan_prepare invalid ranks");
    int64_t T = keys.size(0), K = keys.size(1), B = i[2].numel(), W = o[7].size(1), Q = i[6].size(0), S = o[22].size(2);
    TORCH_CHECK(B > 0 && B <= 1024 && B <= T && R > 0 && R <= 6 && C > 0 && C <= 16384 && C % 128 == 0 && C >= R * K &&
                    W >= std::max<int64_t>(16, R * K) && W <= 16384 && !(W & (W - 1)) && Q > 1 && Q <= 32767 && S > K &&
                    S % 8 == 0 && T <= 6144 && T <= INT32_MAX / K && hostTokens > 0 && hostTokens < INT64_MAX,
                "external_plan_prepare unsupported geometry (C/W<=16384, routes<=6)");
    const char *soc = aclrtGetSocName();
    const auto architecture = FsaPlatform::Resolve(soc);
    TORCH_CHECK(FsaPlatform::Supports(architecture), "external_plan Planner build does not support SoC ",
                soc ? soc : "<null>");
    TORCH_CHECK(architecture != FsaPlatform::Architecture::A3 || FsaPlatform::A3PlannerScratchFits(W, C, K),
                "A3 Planner geometry exceeds 192 KiB UB");
    Check(keys, keys, at::kLong, {T, K}, "keys");
    Check(i[1], keys, at::kInt, {B}, "query ends");
    Check(i[2], keys, at::kLong, {B}, "request slots");
    Check(i[3], keys, at::kBool, {T, K}, "cacheability");
    Check(i[4], keys, at::kInt, {T, 1, K}, "logical topk");
    Check(i[5], keys, at::kInt, {B}, "KV lengths");
    Check(i[6], keys, at::kLong, {Q, C}, "identity");
    Check(i[7], keys, at::kBool, {Q, C}, "allocated");
    Check(i[8], keys, at::kBool, {Q, C}, "payload valid");
    Check(i[9], keys, at::kBool, {Q, C}, "reusable");
    Check(i[10], keys, at::kInt, {Q}, "inflight");
    Check(i[11], keys, at::kBool, {Q}, "blocked");
    Check(i[12], keys, at::kChar, {Q}, "release");
    TORCH_CHECK(i[13].numel() == 1 && i[13].scalar_type() == at::kInt && i[13].device() == keys.device() &&
                    i[13].is_contiguous(),
                "invalid lifecycle error");
    Check(o[0], keys, at::kLong, {T, K}, "row slots");
    for (int n : {1, 2, 3})
        Check(o[n], keys, at::kBool, {T, K}, "row flags");
    Check(o[4], keys, at::kLong, {T}, "row owners");
    Check(o[5], keys, at::kInt, {T}, "row requests");
    Check(o[6], keys, at::kInt, {T, K}, "row union");
    Check(o[7], keys, at::kLong, {B, W}, "union keys");
    for (int n : {8, 9})
        Check(o[n], keys, at::kInt, {B, W}, "union slots/owners");
    for (int n : {10, 11})
        Check(o[n], keys, at::kBool, {B, W}, "union flags");
    Check(o[12], keys, at::kInt, {B}, "union count");
    Check(o[13], keys, at::kBool, {B}, "overflow");
    Check(o[14], keys, at::kLong, {B, C}, "victims");
    Check(o[15], keys, at::kInt, {B, W}, "ready");
    Check(o[16], keys, at::kInt, {B}, "status");
    Check(o[17], keys, at::kLong, {B, 9}, "completion");
    Check(o[18], keys, at::kLong, {B, 8}, "counters");
    Check(o[19], keys, at::kInt, {T, 1, K}, "safe topk");
    Check(o[20], keys, at::kShort, {T, 16400}, "membership");
    Check(o[21], keys, at::kInt, {T, C / 128}, "selection table");
    Check(o[22], keys, at::kInt, {T, 1, S}, "selection status");
    bool cached = !cache.empty();
    bool execution = executionTable.defined();
    uint32_t directoryWidth = 2;
    while (directoryWidth < static_cast<uint32_t>(2 * C))
        directoryWidth <<= 1;
    if (execution) {
        if (raw == nullptr) {
            TORCH_CHECK(hostKvAddress > 0 && hostTokens % 128 == 0 && hostKv.defined() && hostKv.device().is_cpu() &&
                            hostKv.is_contiguous() && hostKv.storage_offset() == 0 && hostKv.dim() == 3 &&
                            hostKv.size(0) == hostTokens / 128 && hostKv.size(1) == 128 && hostKv.size(2) == 512 &&
                            hostKv.element_size() == 2 &&
                            (hostKv.scalar_type() == at::kBFloat16 || hostKv.scalar_type() == at::kHalf),
                        "HiSparse producer requires a registered Host KV [pages,128,512]");
            Check(selectionKv, keys, hostKv.scalar_type(), {Q * C / 128, 128, 512}, "producer selection KV");
            for (const auto &output : o)
                TORCH_CHECK(!Overlap(selectionKv, output), "HiSparse producer payload/output alias");
            for (const auto &input : i)
                TORCH_CHECK(!Overlap(selectionKv, input), "HiSparse producer payload/input alias");
        }
        TORCH_CHECK(directory.size() == 2, "HiSparse producer requires its resident directory");
        Check(directory[0], keys, at::kInt, {Q, directoryWidth}, "directory entries");
        Check(directory[1], keys, at::kLong, {Q, 8}, "directory control");
        TORCH_CHECK(
            executionTable.dim() == 2 && executionTable.size(1) > 0 && executionTable.size(1) <= INT32_MAX / 128,
            "HiSparse producer invalid page table");
        Check(executionTable, keys, at::kInt, {B, executionTable.size(1)}, "execution table");
        for (const auto &output : o)
            TORCH_CHECK(!Overlap(executionTable, output), "HiSparse producer table/output alias");
        for (int index : {9, 13})
            TORCH_CHECK(!Overlap(executionTable, i[index]), "HiSparse producer table/state alias");
        for (const auto &tensor : cache)
            TORCH_CHECK(!Overlap(executionTable, tensor), "HiSparse producer table/cache alias");
    }
    if (cached) {
        TORCH_CHECK(context.size() == 3 && cache.size() == 7,
                    "external_plan_prepare_cached requires context3 and cache7");
        for (const auto &tensor : context)
            Check(tensor, keys, at::kLong, {Q}, "topology context");
        TORCH_CHECK(cache[0].dim() == 2 && cache[2].dim() == 2 && cache[0].size(0) >= T && cache[2].size(0) >= B,
                    "external_plan_prepare_cached insufficient workspace capacity");
        int64_t tokenCapacity = cache[0].size(0);
        int64_t requestCapacity = cache[2].size(0);
        Check(cache[0], keys, at::kLong, {tokenCapacity, K}, "physical snapshot");
        Check(cache[1], keys, at::kInt, {tokenCapacity, K}, "cached row union");
        Check(cache[2], keys, at::kLong, {requestCapacity, W}, "cached union keys");
        Check(cache[3], keys, at::kInt, {requestCapacity, W}, "cached union owners");
        Check(cache[4], keys, at::kInt, {requestCapacity}, "cached union count");
        Check(cache[5], keys, at::kLong, {requestCapacity, 9}, "topology header");
        Check(cache[6], keys, at::kLong, {requestCapacity, 2}, "topology stats");
        for (size_t index = 0; index < cache.size(); ++index) {
            for (const auto &input : i)
                TORCH_CHECK(!Overlap(cache[index], input), "planner cache/input alias");
            for (const auto &output : o)
                TORCH_CHECK(!Overlap(cache[index], output), "planner cache/output alias");
            for (const auto &tensor : context)
                TORCH_CHECK(!Overlap(cache[index], tensor), "planner cache/context alias");
            for (size_t earlier = 0; earlier < index; ++earlier)
                TORCH_CHECK(!Overlap(cache[index], cache[earlier]), "planner cache alias");
        }
        for (const auto &tensor : context) {
            for (int mutableInput : {9, 13})
                TORCH_CHECK(!Overlap(tensor, i[mutableInput]), "planner context/mutable input alias");
            for (const auto &output : o)
                TORCH_CHECK(!Overlap(tensor, output), "planner context/output alias");
        }
    }
    for (int mutableInput : {9, 13})
        for (size_t n = 0; n < i.size(); ++n)
            if (n != mutableInput) TORCH_CHECK(!Overlap(i[mutableInput], i[n]), "planner mutable input alias");
    for (size_t n = 0; n < o.size(); ++n) {
        for (auto &input : i)
            TORCH_CHECK(!Overlap(o[n], input), "planner input/output alias");
        for (size_t p = 0; p < n; ++p)
            TORCH_CHECK(!Overlap(o[n], o[p]), "planner output alias");
    }
    if (raw) {
        TORCH_CHECK(execution, "fused Planner requires the execution table");
        CheckFusedInputs(i, o, context, cache, executionTable, lifecycle, lease, adapters, directory, metadata,
                         mutableTail, layerId, *raw, preparedOwners, gatheredVersions, rawSelection, B, T, K, Q, C, W);
    }
    // Capture only raw addresses and scalar geometry. Python/Graph owns every
    // reservation; allocator stream records cover an immediate eager caller.
    std::array<void *, 86> p{};
    for (size_t n = 0; n < i.size(); ++n) {
        p[n] = i[n].data_ptr();
        c10_npu::NPUCachingAllocator::recordStream(i[n].storage().data_ptr(), stream);
    }
    for (size_t n = 0; n < o.size(); ++n) {
        p[14 + n] = o[n].data_ptr();
        c10_npu::NPUCachingAllocator::recordStream(o[n].storage().data_ptr(), stream);
    }
    if (cached || execution) {
        for (size_t index = 0; index < context.size(); ++index) {
            p[37 + index] = context[index].data_ptr();
            c10_npu::NPUCachingAllocator::recordStream(context[index].storage().data_ptr(), stream);
        }
        for (size_t index = 0; index < cache.size(); ++index) {
            p[40 + index] = cache[index].data_ptr();
            c10_npu::NPUCachingAllocator::recordStream(cache[index].storage().data_ptr(), stream);
        }
    }
    if (execution) {
        TORCH_CHECK(lifecycle.size() == 13 && lease.size() == 11 && adapters.size() == 5,
                    "HiSparse producer requires validated lifecycle13, lease11, adapters5");
        for (size_t index = 0; index < 8; ++index) {
            p[47 + index] = lifecycle[4 + index].data_ptr();
            c10_npu::NPUCachingAllocator::recordStream(lifecycle[4 + index].storage().data_ptr(), stream);
        }
        for (size_t index = 0; index < lease.size(); ++index) {
            p[55 + index] = lease[index].data_ptr();
            c10_npu::NPUCachingAllocator::recordStream(lease[index].storage().data_ptr(), stream);
        }
        for (size_t index = 0; index < adapters.size(); ++index) {
            p[66 + index] = adapters[index].data_ptr();
            c10_npu::NPUCachingAllocator::recordStream(adapters[index].storage().data_ptr(), stream);
        }
        if (rowOnly) p[69] = p[70] = nullptr;
        for (size_t index = 0; index < directory.size(); ++index) {
            p[71 + index] = directory[index].data_ptr();
            c10_npu::NPUCachingAllocator::recordStream(directory[index].storage().data_ptr(), stream);
        }
        if (!metadata.empty()) {
            for (size_t index = 0; index < metadata.size(); ++index) {
                p[73 + index] = metadata[index].data_ptr();
                c10_npu::NPUCachingAllocator::recordStream(metadata[index].storage().data_ptr(), stream);
            }
            for (size_t bank = 0; bank < 4; ++bank) {
                p[78 + bank] = lifecycle[bank].data_ptr();
                if (raw) c10_npu::NPUCachingAllocator::recordStream(lifecycle[bank].storage().data_ptr(), stream);
            }
        }
    }
    if (raw) {
        if (raw->query_lengths.defined()) {
            p[82] = raw->input_format == 0 ? raw->query_lengths.data_ptr() : nullptr;
            c10_npu::NPUCachingAllocator::recordStream(raw->query_lengths.storage().data_ptr(), stream);
        }
        p[83] = preparedOwners.data_ptr();
        p[84] = gatheredVersions.data_ptr();
        p[85] = rawSelection.data_ptr();
        c10_npu::NPUCachingAllocator::recordStream(preparedOwners.storage().data_ptr(), stream);
        c10_npu::NPUCachingAllocator::recordStream(gatheredVersions.storage().data_ptr(), stream);
        c10_npu::NPUCachingAllocator::recordStream(rawSelection.storage().data_ptr(), stream);
    }
    void *rawStream = stream.stream(false);
    void *tableAddress = execution ? executionTable.data_ptr() : nullptr;
    uint32_t tableColumns = execution ? executionTable.size(1) : 0;
    const bool builtin = !metadata.empty();
    uint32_t positionBytes = builtin && metadata[2].numel() != 0 ? metadata[2].element_size() : 0;
    uint32_t layers = builtin ? lifecycle[0].size(0) : 0;
    int64_t tableStride = builtin ? metadata[1].stride(0) : 0;
    int64_t columnStride = builtin ? metadata[1].stride(1) : 0;
    if (execution) c10_npu::NPUCachingAllocator::recordStream(executionTable.storage().data_ptr(), stream);
    void *hostAddress =
        execution && raw == nullptr ? reinterpret_cast<void *>(static_cast<uintptr_t>(hostKvAddress)) : nullptr;
    void *selectionAddress = execution && raw == nullptr ? selectionKv.data_ptr() : nullptr;
    uint32_t elementBytes = execution && raw == nullptr ? hostKv.element_size() : 0;
    uint32_t headSize = execution && raw == nullptr ? hostKv.size(2) : 0;
    if (execution && raw == nullptr)
        c10_npu::NPUCachingAllocator::recordStream(selectionKv.storage().data_ptr(), stream);
    const bool fused = raw != nullptr;
    const uint32_t inputFormat = fused ? raw->input_format : 0;
    const uint32_t poolSize = fused ? raw->pool_size : 0;
    const uint32_t sourceColumns = fused ? metadata[0].size(1) : 0;
    const uint32_t realRows = fused ? raw->real_rows : 0;
    const int64_t sourceRowStride = fused ? metadata[0].stride(0) : 0;
    const int64_t sourceColumnStride = fused ? metadata[0].stride(1) : 0;
    const int64_t queryLengthStride = fused && raw->query_lengths.defined() ? raw->query_lengths.stride(0) : 0;
    const uint32_t shortSequenceThreshold = fused ? raw->short_sequence_threshold : 0;
    uint32_t cores = fused ? FusedPlannerCores(architecture, soc, B, T) : std::min<int64_t>(8, (B + 1) / 2);
    auto launch = [=]() -> int {
        int32_t *submitted = submissionToken.defined() ? submissionToken.data_ptr<int32_t>() : nullptr;
        auto dispatch = [&](auto configured, auto... topology) {
            return configured(cores, rawStream, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10],
                              p[11], p[12], p[13], p[14], p[15], p[16], p[17], p[18], p[19], p[20], p[21], p[22], p[23],
                              p[24], p[25], p[26], p[27], p[28], p[29], p[30], p[31], p[32], p[33], p[34], p[35], p[36],
                              static_cast<uint32_t>(B), static_cast<uint32_t>(T), static_cast<uint32_t>(K),
                              static_cast<uint32_t>(W), static_cast<uint32_t>(C), static_cast<uint32_t>(Q),
                              static_cast<uint32_t>(R), static_cast<uint32_t>(S), hostTokens, topology...);
        };
        auto execute = [&](auto configured, auto... rawArguments) {
            return dispatch(configured, p[37], p[38], p[39], p[40], p[41], p[42], p[43], p[44], p[45], p[46],
                            namespaceTag, tableAddress, tableColumns, p[47], p[48], p[49], p[50], p[51], p[52], p[53],
                            p[54], p[55], p[56], p[57], p[58], p[59], p[60], p[61], p[62], p[63], p[64], p[65], p[66],
                            p[67], p[68], p[69], p[70], layerId, p[71], p[72], directoryWidth, p[73], p[74],
                            positionBytes ? p[75] : nullptr, p[76], p[77], p[78], p[79], p[80], p[81], positionBytes,
                            static_cast<uint32_t>(mutableTail), layers, tableStride, columnStride, rawArguments...);
        };
        auto status =
            fused ? execute(external_plan_fused_configured, p[82], p[83], p[84], inputFormat, poolSize, sourceColumns,
                            realRows, sourceRowStride, sourceColumnStride, queryLengthStride, shortSequenceThreshold,
                            p[85])
            : execution
                ? dispatch(external_plan_execution_configured, p[37], p[38], p[39], p[40], p[41], p[42], p[43], p[44],
                           p[45], p[46], namespaceTag, tableAddress, tableColumns, p[47], p[48], p[49], p[50], p[51],
                           p[52], p[53], p[54], p[55], p[56], p[57], p[58], p[59], p[60], p[61], p[62], p[63], p[64],
                           p[65], p[66], p[67], p[68], p[69], p[70], layerId, p[71], p[72], directoryWidth, p[73],
                           p[74], positionBytes ? p[75] : nullptr, p[76], p[77], p[78], p[79], p[80], p[81],
                           positionBytes, static_cast<uint32_t>(mutableTail), layers, tableStride, columnStride,
                           hostAddress, selectionAddress, hostTokens / 128, elementBytes, headSize)
            : cached ? dispatch(external_plan_cached_configured, p[37], p[38], p[39], p[40], p[41], p[42], p[43], p[44],
                                p[45], p[46], namespaceTag)
                     : dispatch(external_plan_configured);
        TORCH_CHECK(status == 0, "external_plan_prepare enqueue failed: ", status);
        if (submitted != nullptr) *submitted = 1;
        return status;
    };
    at_npu::native::OpCommand::RunOpApi(fused ? "hisparse_plan_prepare_fused"
                                        : execution
                                            ? "hisparse_plan_prepare_execution"
                                            : (cached ? "external_plan_prepare_cached" : "external_plan_prepare"),
                                        launch);
}
}  // namespace
void PlannerPrepare(at::TensorList inputs, at::TensorList outputs, int64_t capacity, int64_t maxRoutes,
                    int64_t hostTokens, int64_t abi)
{
    TORCH_CHECK(abi == 3, "external_plan_prepare requires ABI3");
    PlannerPrepareCommon(inputs, outputs, {}, {}, capacity, maxRoutes, hostTokens, 0);
}
void PlannerPrepareCached(at::TensorList inputs, at::TensorList outputs, at::TensorList context, at::TensorList cache,
                          int64_t capacity, int64_t maxRoutes, int64_t hostTokens, int64_t namespaceTag, int64_t abi)
{
    TORCH_CHECK(abi == 1 && context.size() == 3 && cache.size() == 7 && namespaceTag > 0,
                "external_plan_prepare_cached ABI1 requires context3, cache7 and a positive namespace");
    PlannerPrepareCommon(inputs, outputs, context, cache, capacity, maxRoutes, hostTokens, namespaceTag);
}
void PlannerPrepareExecution(at::TensorList inputs, at::TensorList outputs, at::TensorList context,
                             at::TensorList cache, const at::Tensor &table, int64_t capacity, int64_t routes,
                             int64_t hostTokens, int64_t namespaceTag, at::TensorList lifecycle, at::TensorList lease,
                             at::TensorList adapters, int64_t layerId, at::TensorList directory,
                             const at::Tensor &hostKv, int64_t hostKvAddress, at::Tensor &selectionKv,
                             at::TensorList metadata, int64_t mutableTail)
{
    TORCH_CHECK(context.size() == 3 && (cache.empty() || cache.size() == 7) && namespaceTag > 0,
                "HiSparse producer requires context3, optional cache7 and positive namespace");
    PlannerPrepareCommon(inputs, outputs, context, cache, capacity, routes, hostTokens, namespaceTag, table, lifecycle,
                         lease, adapters, layerId, directory, metadata, mutableTail, hostKv, hostKvAddress,
                         selectionKv);
}
namespace {
void PlannerPrepareFusedCommon(at::TensorList inputs, at::TensorList outputs, at::TensorList context,
                               at::TensorList cache, const at::Tensor &table, int64_t capacity, int64_t routes,
                               int64_t hostTokens, int64_t namespaceTag, at::TensorList lifecycle, at::TensorList lease,
                               at::TensorList adapters, int64_t layerId, at::TensorList directory,
                               at::TensorList metadata, int64_t mutableTail, const PlannerRawInput &raw,
                               const at::Tensor &preparedOwners, const at::Tensor &gatheredVersions,
                               const at::Tensor &rawSelection, const at::Tensor &submissionToken, bool rowOnly)
{
    if (submissionToken.defined()) {
        TORCH_CHECK(submissionToken.device().is_cpu() && submissionToken.scalar_type() == at::kInt &&
                        submissionToken.dim() == 1 && submissionToken.numel() == 1 && submissionToken.is_contiguous() &&
                        submissionToken.data_ptr<int32_t>()[0] == 0,
                    "fused Planner submission token must be zero CPU int32[1]");
    }
    TORCH_CHECK(context.size() == 3 && (cache.empty() || cache.size() == 7) && namespaceTag > 0,
                "fused Planner requires context3, optional cache7 and positive namespace");
    PlannerPrepareCommon(inputs, outputs, context, cache, capacity, routes, hostTokens, namespaceTag, table, lifecycle,
                         lease, adapters, layerId, directory, metadata, mutableTail, {}, 0, {}, &raw, preparedOwners,
                         gatheredVersions, rawSelection, submissionToken, rowOnly);
}
}  // namespace

void PlannerPrepareFused(at::TensorList inputs, at::TensorList outputs, at::TensorList context, at::TensorList cache,
                         const at::Tensor &table, int64_t capacity, int64_t routes, int64_t hostTokens,
                         int64_t namespaceTag, at::TensorList lifecycle, at::TensorList lease, at::TensorList adapters,
                         int64_t layerId, at::TensorList directory, at::TensorList metadata, int64_t mutableTail,
                         const PlannerRawInput &raw, const at::Tensor &preparedOwners,
                         const at::Tensor &gatheredVersions, const at::Tensor &rawSelection,
                         const at::Tensor &submissionToken)
{
    PlannerPrepareFusedCommon(inputs, outputs, context, cache, table, capacity, routes, hostTokens, namespaceTag,
                              lifecycle, lease, adapters, layerId, directory, metadata, mutableTail, raw,
                              preparedOwners, gatheredVersions, rawSelection, submissionToken, false);
}

void PlannerPrepareFusedRows(at::TensorList inputs, at::TensorList outputs, at::TensorList context,
                             at::TensorList cache, const at::Tensor &table, int64_t capacity, int64_t routes,
                             int64_t hostTokens, int64_t namespaceTag, at::TensorList lifecycle, at::TensorList lease,
                             at::TensorList adapters, int64_t layerId, at::TensorList directory,
                             at::TensorList metadata, int64_t mutableTail, const PlannerRawInput &raw,
                             const at::Tensor &preparedOwners, const at::Tensor &gatheredVersions,
                             const at::Tensor &rawSelection, const at::Tensor &submissionToken)
{
    PlannerPrepareFusedCommon(inputs, outputs, context, cache, table, capacity, routes, hostTokens, namespaceTag,
                              lifecycle, lease, adapters, layerId, directory, metadata, mutableTail, raw,
                              preparedOwners, gatheredVersions, rawSelection, submissionToken, true);
}
}  // namespace sglang::npu_kernel
