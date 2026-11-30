#include <torch/library.h>
#include "fused_sparse_attention_overlap.h"
#include "shared_runtime.h"
#include "external_plan_warmup.h"
#include "planner_prepare.h"
#include "resident_lifecycle.h"
#include "shared_execution_adapter.h"

namespace {
void LegacyOrderedResidentReplay() {}
}

TORCH_LIBRARY(sgl_fsa, module)
{
    module.def("ordered_resident_replay_begin() -> ()", TORCH_FN(LegacyOrderedResidentReplay));
    module.def("ordered_resident_replay_end() -> ()", TORCH_FN(LegacyOrderedResidentReplay));
    module.def(
        "external_plan_prepare(Tensor(a!)[] inputs, Tensor(b!)[] outputs, int capacity, int max_routes, int "
        "host_tokens, int abi_version=3) -> ()");
    module.def(
        "external_plan_prepare_cached(Tensor(a!)[] inputs, Tensor(b!)[] outputs, Tensor[] context, Tensor(c!)[] cache, "
        "int capacity, int max_routes, int host_tokens, int namespace_tag, int abi_version=1) -> ()");
    module.def(
        "external_resident_union_acquire(Tensor(a!)[] inputs, Tensor(b!)[] outputs, int capacity, int layer_index, int "
        "abi_version=1) -> ()");
    module.def(
        "external_resident_union_complete(Tensor(a!)[] inputs, int capacity, int layer_index, bool check_epoch, int "
        "abi_version=1) -> ()");
    module.def(
        "shared_adapter_preflight(Tensor(a!)[] inputs, Tensor(b!)[] outputs, int max_routes, int abi_version=1) -> ()");
    module.def(
        "shared_adapter_inputs(Tensor[] inputs, Tensor(a!)[] outputs, int instance, int layer, int abi_version=1) -> "
        "()");
    module.def("shared_adapter_complete(Tensor(a!)[] inputs, Tensor(b!) success, int abi_version=1) -> ()");
    module.def("external_resident_prepare(Tensor(a!)[] inputs, Tensor(b!) output, int capacity, int abi=1) -> ()");
    module.def(
        "external_resident_acquire(Tensor(a!)[] inputs, Tensor(b!)[] outputs, int capacity, int layer_index, int "
        "abi_version=1) -> ()");
    module.def(
        "external_resident_complete(Tensor(a!)[] inputs, int capacity, int layer_index, bool check_epoch, int "
        "abi_version=1) -> ()");
    module.def(
        "hisparse_fused_attention_three_stage(Tensor(a!)[] planner_inputs, Tensor(b!)[] planner_outputs, Tensor(c!)[] "
        "context, Tensor(d!)[] cache, Tensor(e!)[] resident_inputs, Tensor(f!)[] lease_outputs, Tensor(g!)[] "
        "adapter_outputs, Tensor query, Tensor(h!) shared_kv, Tensor full_kv, int full_kv_address, Tensor(i!) table, "
        "Tensor(j!) workspace, int capacity, int routes, int layer_index, int layer_id, int instance, float scale, int "
        "abi_version, Tensor[] metadata_sources, int mutable_tail, Tensor query_lengths, Tensor(k!) prepared_owners, "
        "Tensor(l!) gathered_versions, int input_format, int pool_size, int real_rows, int short_sequence_threshold, "
        "Tensor(m!) raw_selection, Tensor(n!) submission_token, int current_kv_ready_event=0) -> Tensor");
    module.def("shared_workspace_bytes() -> int", TORCH_FN(sglang::npu_kernel::SharedWorkspaceBytes));
    module.def(
        "external_plan_fill_only(Tensor(a!) shared_kv, Tensor full_kv, int full_kv_address, Tensor full_block_table, "
        "Tensor committed_lengths, Tensor request_slots, Tensor union_keys, Tensor union_slots, Tensor union_count, "
        "Tensor union_miss, Tensor union_owner, Tensor union_cacheable, Tensor identity, Tensor(b!) ready, Tensor(c!) "
        "status, Tensor(d!) completion_identity, Tensor(e!) counters, int resident_capacity, int delay_cycles=0, int "
        "fail_request=-1, int abi_version=1) -> ()");
    module.def("shared_last_workspace_bytes() -> int", TORCH_FN(sglang::npu_kernel::SharedLastWorkspaceBytes));
}

TORCH_LIBRARY_IMPL(sgl_fsa, PrivateUse1, module)
{
    module.impl("external_plan_prepare", TORCH_FN(sglang::npu_kernel::PlannerPrepare));
    module.impl("external_plan_prepare_cached", TORCH_FN(sglang::npu_kernel::PlannerPrepareCached));
    module.impl("external_resident_acquire", TORCH_FN(sglang::npu_kernel::ResidentAcquire));
    module.impl("external_resident_union_acquire", TORCH_FN(sglang::npu_kernel::ResidentUnionAcquire));
    module.impl("external_resident_union_complete", TORCH_FN(sglang::npu_kernel::ResidentUnionComplete));
    module.impl("shared_adapter_preflight", TORCH_FN(sglang::npu_kernel::SharedAdapterPreflight));
    module.impl("shared_adapter_inputs", TORCH_FN(sglang::npu_kernel::SharedAdapterInputs));
    module.impl("shared_adapter_complete", TORCH_FN(sglang::npu_kernel::SharedAdapterComplete));
    module.impl("external_resident_prepare", TORCH_FN(sglang::npu_kernel::ResidentPrepare));
    module.impl("external_resident_complete", TORCH_FN(sglang::npu_kernel::ResidentComplete));
    module.impl("external_plan_fill_only", TORCH_FN(sglang::npu_kernel::ExternalPlanFillOnly));
    module.impl("hisparse_fused_attention_three_stage", TORCH_FN(sglang::npu_kernel::HiSparseFusedAttentionThreeStage));
}
