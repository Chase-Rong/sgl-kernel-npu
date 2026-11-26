#pragma once
#include "planner_fused_contract.h"

static void WaitForCurrentKvWrite(int64_t event)
{
    if (event == 0) return;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto wait = [stream, event]() -> int {
        auto result = aclrtStreamWaitEvent(stream, reinterpret_cast<aclrtEvent>(event));
        TORCH_CHECK(result == ACL_SUCCESS, "current KV readiness wait failed: ", result);
        return static_cast<int>(result);
    };
    at_npu::native::OpCommand::RunOpApiV2("fsa_current_kv_wait", wait);
}

static at::Tensor HiSparseFusedAttentionCommon(
    at::TensorList planner_inputs, at::TensorList planner_outputs, at::TensorList context, at::TensorList cache,
    at::TensorList resident_inputs, at::TensorList lease_outputs, at::TensorList adapter_outputs,
    const at::Tensor &query, at::Tensor &shared_kv, const at::Tensor &full_kv, int64_t full_kv_address,
    const at::Tensor &table, at::Tensor &workspace, int64_t capacity, int64_t routes, int64_t layer_index,
    int64_t layer_id, int64_t instance, double scale, at::TensorList metadata, int64_t mutableTail,
    const PlannerRawInput &raw_input, const at::Tensor &prepared_owners, const at::Tensor &gathered_versions,
    const at::Tensor &raw_selection, const at::Tensor &submission_token, int64_t current_kv_ready_event = 0)
{
    TORCH_CHECK(current_kv_ready_event >= 0, "current KV overlap requires a metadata-only three-stage Planner");
    TORCH_CHECK(planner_inputs.size() == 14 && planner_outputs.size() == 23 && context.size() == 3 &&
                    (cache.empty() || cache.size() == 7) && resident_inputs.size() == 15 &&
                    lease_outputs.size() == 11 && adapter_outputs.size() == 6 && instance > 0 && layer_id >= 0,
                "HiSparse execution requires raw inputs14, outputs23, state15, lease11, adapter6");
    const auto &i = planner_inputs;
    const auto &o = planner_outputs;
    const auto &r = resident_inputs;
    if (!metadata.empty()) {
        TORCH_CHECK(metadata.size() == 5 && mutableTail >= 0 && mutableTail <= UINT32_MAX,
                    "builtin metadata requires five source tensors and a bounded tail");
        TORCH_CHECK(
            metadata[0].device() == query.device() && metadata[0].scalar_type() == at::kInt && metadata[0].dim() == 2,
            "three-stage source TopK must be a device int32 matrix");
        TORCH_CHECK(metadata[1].device() == query.device() && metadata[1].scalar_type() == at::kInt &&
                        metadata[1].dim() == 2 && metadata[1].sizes().equals(table.sizes()) &&
                        metadata[1].stride(0) >= 0 && metadata[1].stride(1) > 0,
                    "invalid builtin source table");
        TORCH_CHECK(metadata[2].device() == query.device() && metadata[2].is_contiguous() && metadata[2].dim() == 1 &&
                        (metadata[2].numel() == 0 || metadata[2].numel() == i[0].size(0)) &&
                        (metadata[2].scalar_type() == at::kInt || metadata[2].scalar_type() == at::kLong),
                    "invalid builtin query positions");
        CheckTensor(metadata[3], query, at::kLong, {r[4].numel()}, "source generations");
        TORCH_CHECK(metadata[4].device() == query.device() && metadata[4].scalar_type() == at::kLong &&
                        metadata[4].numel() == 1 && metadata[4].is_contiguous(),
                    "invalid builtin source epoch");
        auto span = [](const at::Tensor &tensor) -> uintptr_t {
            if (tensor.numel() == 0) return 0;
            constexpr auto limit = std::numeric_limits<uintptr_t>::max();
            uintptr_t last = 0;
            for (int64_t dimension = 0; dimension < tensor.dim(); ++dimension) {
                TORCH_CHECK(tensor.stride(dimension) >= 0, "builtin alias span requires nonnegative strides");
                auto count = static_cast<uintptr_t>(tensor.size(dimension) - 1);
                auto stride = static_cast<uintptr_t>(tensor.stride(dimension));
                TORCH_CHECK(count == 0 || stride <= (limit - last) / count, "builtin alias span overflow");
                last += count * stride;
            }
            auto element = static_cast<uintptr_t>(tensor.element_size());
            TORCH_CHECK(last < limit / element, "builtin alias span overflow");
            auto bytes = (last + 1) * element;
            TORCH_CHECK(reinterpret_cast<uintptr_t>(tensor.data_ptr()) <= limit - bytes,
                        "builtin alias address span overflow");
            return bytes;
        };
        auto overlaps = [&](const at::Tensor &left, const at::Tensor &right) {
            auto left_bytes = span(left), right_bytes = span(right);
            if (left.device() != right.device() || left_bytes == 0 || right_bytes == 0) return false;
            auto left_address = reinterpret_cast<uintptr_t>(left.data_ptr());
            auto right_address = reinterpret_cast<uintptr_t>(right.data_ptr());
            return left_address <= right_address ? right_address - left_address < left_bytes
                                                 : left_address - right_address < right_bytes;
        };
        for (const auto &source : metadata) {
            for (const auto &output : o)
                TORCH_CHECK(!overlaps(source, output), "builtin metadata source/output alias");
            for (const auto &target : r)
                TORCH_CHECK(!overlaps(source, target), "builtin metadata source/resident alias");
            for (const auto &target : cache)
                TORCH_CHECK(!overlaps(source, target), "builtin metadata source/cache alias");
            for (const auto &target : {i[0], i[3], i[4], query, shared_kv, full_kv, table, workspace})
                TORCH_CHECK(!overlaps(source, target), "builtin metadata source/target alias");
        }
        for (size_t raw : {size_t(0), size_t(3), size_t(4)}) {
            for (size_t other = 0; other < i.size(); ++other)
                if (raw != other) TORCH_CHECK(!overlaps(i[raw], i[other]), "builtin generated raw/input alias");
            for (const auto &group : {o, r, context, cache, lease_outputs, adapter_outputs})
                for (const auto &target : group)
                    TORCH_CHECK(!overlaps(i[raw], target), "builtin generated raw/state or output alias");
            for (const auto &target : {query, shared_kv, full_kv, table, workspace})
                TORCH_CHECK(!overlaps(i[raw], target), "builtin generated raw/attention alias");
        }
    }
    TORCH_CHECK(r[0].defined() && r[0].dim() == 2 && layer_index >= 0 && layer_index < r[0].size(0) &&
                    r[4].dim() == 1 && capacity > 0 && r[4].size(0) <= 32767 && capacity <= 16384,
                "HiSparse execution invalid resident bank");
    const int64_t requests = r[4].size(0);
    int64_t directory_width = 2;
    while (directory_width < 2 * capacity)
        directory_width <<= 1;
    CheckTensor(r[13], query, at::kInt, {r[0].size(0), requests, directory_width}, "resident directory entries");
    CheckTensor(r[14], query, at::kLong, {r[0].size(0), requests, 8}, "resident directory control");
    TORCH_CHECK(shared_kv.dim() == 3 && capacity % 128 == 0 && shared_kv.size(0) == requests * (capacity / 128),
                "HiSparse execution payload request capacity differs from resident");
    const int64_t bank_width = requests * capacity + 1;
    for (size_t bank = 0; bank < 4; ++bank) {
        TORCH_CHECK(r[bank].device() == query.device() && r[bank].is_contiguous() &&
                        r[bank].sizes().equals({r[0].size(0), bank_width}) &&
                        r[bank].scalar_type() == (bank == 0 ? at::kLong : at::kBool) &&
                        i[6 + bank].data_ptr() == static_cast<const char *>(r[bank].data_ptr()) +
                                                      layer_index * bank_width * r[bank].element_size(),
                    "HiSparse execution planner bank differs from resident owner");
    }
    auto same = [](const at::Tensor &left, const at::Tensor &right) {
        return left.device() == right.device() && left.scalar_type() == right.scalar_type() &&
               left.sizes().equals(right.sizes()) && left.strides().equals(right.strides()) &&
               left.data_ptr() == right.data_ptr();
    };
    for (size_t field = 0; field < 3; ++field)
        TORCH_CHECK(same(context[field], r[4 + field]), "HiSparse execution context differs from resident");
    for (size_t field = 4; field < 7; ++field)
        CheckTensor(r[field], query, at::kLong, {requests}, "producer owner identity");
    CheckTensor(r[7], query, at::kChar, {requests}, "producer release");
    CheckTensor(r[8], query, at::kBool, {requests}, "producer blocked");
    CheckTensor(r[9], query, at::kInt, {requests}, "producer layer references");
    CheckTensor(r[10], query, at::kLong, {requests}, "producer layer serial");
    CheckTensor(r[11], query, at::kInt, {requests}, "producer aggregate references");
    CheckTensor(r[12], query, at::kInt, {}, "producer lifecycle error");
    CheckTensor(lease_outputs[0], query, at::kBool, {requests}, "producer lease active");
    for (size_t field = 1; field < 5; ++field)
        CheckTensor(lease_outputs[field], query, at::kLong, {requests}, "producer lease identity");
    CheckTensor(lease_outputs[5], query, at::kBool, {requests}, "producer lease terminal");
    CheckTensor(lease_outputs[6], query, at::kLong, {i[2].numel()}, "producer lease owners");
    for (size_t field = 7; field < 9; ++field)
        CheckTensor(lease_outputs[field], query, at::kLong, {o[7].size(0), o[7].size(1)}, "producer lease plan");
    CheckTensor(lease_outputs[9], query, at::kBool, {o[7].size(0), o[7].size(1)}, "producer lease cacheability");
    CheckTensor(lease_outputs[10], query, at::kInt, {i[2].numel()}, "producer lease counts");
    CheckTensor(adapter_outputs[5], query, at::kBool, {requests}, "producer completion result");
    TORCH_CHECK(same(i[10], r[9]) && same(i[11], r[8]) && same(i[12], r[7]) && same(i[13], r[12]),
                "HiSparse execution lifecycle differs from planner owner");
    for (size_t index = 0; index < r.size(); ++index) {
        for (size_t previous = 0; previous < index; ++previous)
            TORCH_CHECK(!Overlaps(r[index], r[previous]), "HiSparse execution state alias");
        for (const auto &tensor : {query, shared_kv, full_kv, table, workspace})
            TORCH_CHECK(!Overlaps(r[index], tensor), "HiSparse execution state/attention alias");
        for (size_t raw = 0; raw < 6; ++raw)
            TORCH_CHECK(!Overlaps(r[index], i[raw]), "HiSparse execution state/raw input alias");
        for (const auto &tensor : cache)
            TORCH_CHECK(!Overlaps(r[index], tensor), "HiSparse execution state/cache alias");
    }
    for (const auto &entry : cache)
        for (const auto &tensor : {query, shared_kv, full_kv, table, workspace})
            TORCH_CHECK(!Overlaps(entry, tensor), "HiSparse execution cache/attention alias");
    std::vector<at::Tensor> protected_inputs{i.begin(), i.end()};
    protected_inputs.insert(protected_inputs.end(), metadata.begin(), metadata.end());
    protected_inputs.insert(protected_inputs.end(), o.begin(), o.end());
    protected_inputs.insert(protected_inputs.end(), r.begin(), r.end());
    protected_inputs.insert(protected_inputs.end(), context.begin(), context.end());
    protected_inputs.insert(protected_inputs.end(), cache.begin(), cache.end());
    protected_inputs.insert(protected_inputs.end(), {query, shared_kv, full_kv, table, workspace});
    std::vector<at::Tensor> independent{lease_outputs.begin(), lease_outputs.end()};
    independent.insert(independent.end(), adapter_outputs.begin(), adapter_outputs.end());
    for (size_t index = 0; index < independent.size(); ++index) {
        for (const auto &input : protected_inputs)
            TORCH_CHECK(independent[index].storage().unsafeGetStorageImpl() != input.storage().unsafeGetStorageImpl() &&
                            !Overlaps(independent[index], input),
                        "HiSparse execution snapshot/input alias");
        for (size_t previous = 0; previous < index; ++previous)
            TORCH_CHECK(independent[index].storage().unsafeGetStorageImpl() !=
                                independent[previous].storage().unsafeGetStorageImpl() &&
                            !Overlaps(independent[index], independent[previous]),
                        "HiSparse execution snapshot alias");
    }
    for (const auto &output : o) {
        for (const auto &tensor : {query, shared_kv, full_kv, table, workspace})
            TORCH_CHECK(!Overlaps(output, tensor), "HiSparse execution planner/attention alias");
        for (const auto &state : r)
            TORCH_CHECK(!Overlaps(output, state), "HiSparse execution planner/resident alias");
    }
    auto producer = [&]() {
        std::vector<at::Tensor> directory{r[13][layer_index], r[14][layer_index]};
        PlannerPrepareFusedRows(i, o, context, cache, table, capacity, routes, full_kv.size(0) * 128, instance,
                                r.slice(0, 13), lease_outputs, adapter_outputs.slice(0, 5), layer_id, directory,
                                metadata, mutableTail, raw_input, prepared_owners, gathered_versions, raw_selection,
                                submission_token);
        WaitForCurrentKvWrite(current_kv_ready_event);
    };
    auto ready = o[15], status = o[16], completion = o[17], counters = o[18];
    auto safe = o[19], membership = o[20], selection_table = o[21], selection_status = o[22];
    auto native_logical = i[4].view({i[0].size(0), 1, i[0].size(1)});
    std::vector<at::Tensor> fused_state;
    // Extra outputs must also be independent of Attention buffers. The
    // planner validates every planner/state/source alias before enqueue.
    auto checked_span = [](const at::Tensor &tensor) {
        uint64_t bytes = 0;
        TORCH_CHECK(FsaPlannerHost::ByteSpan(tensor.sizes().data(), tensor.strides().data(), tensor.dim(),
                                             tensor.element_size(), bytes) &&
                        FsaPlannerHost::AddressFits(reinterpret_cast<uintptr_t>(tensor.data_ptr()), bytes),
                    "three-stage tensor span overflow");
        return bytes;
    };
    for (const auto &extra : {prepared_owners, gathered_versions, raw_selection, raw_input.query_lengths}) {
        if (!extra.defined() || extra.numel() == 0) continue;
        for (const auto &target : {query, shared_kv, full_kv, workspace, adapter_outputs[5]})
            TORCH_CHECK(
                extra.device() != target.device() ||
                    !FsaPlannerHost::SpansOverlap(reinterpret_cast<uintptr_t>(extra.data_ptr()), checked_span(extra),
                                                  reinterpret_cast<uintptr_t>(target.data_ptr()), checked_span(target)),
                "three-stage input/attention or success alias");
    }
    fused_state = {i[1], i[5], native_logical, adapter_outputs[2], o[10], o[9], adapter_outputs[0], o[16], o[17], i[2]};
    fused_state.insert(fused_state.end(), lease_outputs.begin(), lease_outputs.end());
    fused_state.insert(fused_state.end(), r.begin(), r.begin() + 13);
    fused_state.insert(fused_state.end(), {r[13][layer_index], r[14][layer_index], adapter_outputs[5]});

    auto result = FusedSparseAttentionOverlapImpl(
        query, shared_kv, full_kv, full_kv_address, table, i[5], i[1], i[4].view({i[0].size(0), 1, i[0].size(1)}),
        adapter_outputs[1], adapter_outputs[2], o[6], o[7], o[8], o[12], o[10], o[9], o[11], adapter_outputs[0], ready,
        status, completion, counters, safe, membership, selection_table, selection_status, workspace, capacity, scale,
        producer, fused_state, layer_index);
    return result;
}

at::Tensor HiSparseFusedAttentionThreeStage(
    at::TensorList inputs, at::TensorList outputs, at::TensorList context, at::TensorList cache,
    at::TensorList resident, at::TensorList lease, at::TensorList adapters, const at::Tensor &query,
    at::Tensor &shared_kv, const at::Tensor &full_kv, int64_t address, const at::Tensor &table, at::Tensor &workspace,
    int64_t capacity, int64_t routes, int64_t layer_index, int64_t layer_id, int64_t instance, double scale,
    int64_t abi, at::TensorList metadata, int64_t mutableTail, const at::Tensor &query_lengths,
    const at::Tensor &prepared_owners, const at::Tensor &gathered_versions, int64_t input_format, int64_t pool_size,
    int64_t real_rows, int64_t short_sequence_threshold, const at::Tensor &raw_selection,
    const at::Tensor &submission_token, int64_t current_kv_ready_event)
{
    (void)abi;
    TORCH_CHECK(submission_token.defined() && submission_token.device().is_cpu() &&
                    submission_token.scalar_type() == at::kInt && submission_token.dim() == 1 &&
                    submission_token.numel() == 1 && submission_token.is_contiguous() &&
                    submission_token.data_ptr<int32_t>()[0] == 0,
                "three-stage submission token must be zero CPU int32[1]");
    TORCH_CHECK(!full_kv.device().is_cpu() || !Overlaps(submission_token, full_kv),
                "three-stage CPU submission token must not alias Host KV");
    TORCH_CHECK(metadata.size() == 5, "three-stage metadata sources are required");
    PlannerRawInput raw{query_lengths, input_format, pool_size, real_rows, short_sequence_threshold};
    return HiSparseFusedAttentionCommon(inputs, outputs, context, cache, resident, lease, adapters, query, shared_kv,
                                        full_kv, address, table, workspace, capacity, routes, layer_index, layer_id,
                                        instance, scale, metadata, mutableTail, raw, prepared_owners, gathered_versions,
                                        raw_selection, submission_token, current_kv_ready_event);
}
