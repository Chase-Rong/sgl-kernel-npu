"""Registered A3 and A5 HiSparse attention and residency operators."""

from ...hisparse import load_fsa
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_GENERATIONS = {Generation.ARCH22, Generation.ARCH35}


@register_impl(
    "attention.hisparse_fused_attention_three_stage",
    "auto",
    supported_generations=_GENERATIONS,
)
@register_impl(
    "attention.hisparse_fused_attention_three_stage",
    "ascendc",
    supported_generations=_GENERATIONS,
)
def _hisparse_fused_attention_three_stage(*args):
    return load_fsa().hisparse_fused_attention_three_stage(*args)


@register_operator("attention.hisparse_fused_attention_three_stage")
def hisparse_fused_attention_three_stage(
    planner_inputs,
    planner_outputs,
    context,
    cache,
    resident_inputs,
    lease_outputs,
    adapter_outputs,
    query,
    shared_kv,
    full_kv,
    full_kv_address,
    table,
    workspace,
    capacity,
    routes,
    layer_index,
    layer_id,
    instance,
    scale,
    abi_version,
    metadata_sources,
    mutable_tail,
    query_lengths,
    prepared_owners,
    gathered_versions,
    input_format,
    pool_size,
    real_rows,
    short_sequence_threshold,
    raw_selection,
    submission_token,
    current_kv_ready_event=0,
    *,
    impl="auto",
):
    """Compute sparse TND attention and publish the checked resident KV state."""
    return get_impl_by_name("attention.hisparse_fused_attention_three_stage", impl)(
        planner_inputs,
        planner_outputs,
        context,
        cache,
        resident_inputs,
        lease_outputs,
        adapter_outputs,
        query,
        shared_kv,
        full_kv,
        full_kv_address,
        table,
        workspace,
        capacity,
        routes,
        layer_index,
        layer_id,
        instance,
        scale,
        abi_version,
        metadata_sources,
        mutable_tail,
        query_lengths,
        prepared_owners,
        gathered_versions,
        input_format,
        pool_size,
        real_rows,
        short_sequence_threshold,
        raw_selection,
        submission_token,
        current_kv_ready_event,
    )
