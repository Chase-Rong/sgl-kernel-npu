"""Native external_plan correctness and graph replay on A3 and A5."""

import ctypes
from uuid import uuid4

import pytest

from .hisparse_attention_inputs import (
    attention_host,
    device,
    profile_checked_graph,
    require_extension,
    torch,
)

# Register the wheel's V4 vendor before configure_npu initializes CANN.
pytest.importorskip("sgl_kernel_npu")


@pytest.fixture(autouse=True)
def hisparse_extension():
    require_extension("libsgl_fsa_extension.so", "SGLANG_NPU_FSA_EXTENSION")


@pytest.mark.parametrize("committed", [1, 127, 128])
def test_fsa_registered_prefix_fill(device, committed):
    from sgl_kernel_npu.hisparse import load_fsa, load_host

    ops = load_host()
    name = f"test-hisparse-{uuid4().hex}"
    nbytes = 128 * 512 * 2
    addr, dev_addr = ops.shm_allocator_create_and_register(nbytes, device.index, name)
    try:
        host = torch.frombuffer(
            (ctypes.c_byte * nbytes).from_address(addr), dtype=torch.bfloat16
        ).view(1, 128, 512)
        host.copy_(torch.arange(128, device="cpu").view(1, 128, 1))
        resident = torch.zeros((2, 128, 512), dtype=torch.bfloat16, device=device)
        logical = torch.arange(128, dtype=torch.int32, device=device).view(1, 128)
        slots = logical.flip(1)
        length = torch.tensor([committed], dtype=torch.int32, device=device)
        requests = torch.ones(1, dtype=torch.int64, device=device)
        mask = logical < committed
        slots.masked_fill_(~mask, -1)
        logical.masked_fill_(~mask, -1)
        keys = logical.long()
        table = torch.zeros((1, 1), dtype=torch.int32, device=device)
        identity = torch.tensor(
            [[0x485350335631, 1, 0, 1, 0, 0, 1, 1, 0]], dtype=torch.int64, device=device
        )
        ready = torch.empty_like(slots)
        status = torch.empty_like(length)
        completion = torch.empty_like(identity)
        counts = torch.empty((1, 2), dtype=torch.int64, device=device)
        load_fsa().external_plan_fill_only(
            resident,
            host,
            dev_addr,
            table,
            length,
            requests,
            keys,
            slots,
            length,
            mask,
            logical,
            mask,
            identity,
            ready,
            status,
            completion,
            counts,
            128,
        )
        assert status.item() == 0
        assert counts.tolist() == [[committed, committed]]
        assert (ready[0, :committed] == 2).all().item()
        torch.testing.assert_close(completion, identity)
        torch.testing.assert_close(
            resident[1].cpu().flip(0)[:committed], host[0, :committed]
        )
    finally:
        torch.npu.synchronize()
        ops.shm_allocator_free_by_name(name, device.index)


@pytest.mark.parametrize("heads", [1, 3, 4, 8, 16, 17, 32, 64, 128])
def test_hisparse_v4_attention(device, attention_host, heads):
    from sgl_kernel_npu.hisparse import load_fsa
    from sgl_kernel_npu.operators.attention import hisparse_fused_attention_three_stage

    from .external_plan_inputs import v4_inputs
    from .hisparse_attention_inputs import (
        CAPACITY,
        DIM,
        TOPK,
        attention_data,
        reference_attention,
        selected_tokens,
    )

    host, address = attention_host
    query, pages = attention_data(host, device, heads)
    ops = load_fsa()
    inputs = v4_inputs(query, host, address, pages, ops.shared_workspace_bytes())
    graph = torch.npu.NPUGraph()

    def check(result, offset, misses):
        logical = selected_tokens(offset)
        expected, physical = reference_attention(query, host, pages, logical)
        torch.testing.assert_close(
            result.cpu().float(), expected, rtol=0.025, atol=0.002
        )
        torch.testing.assert_close(inputs["raw_selection"].cpu(), logical)
        plan = inputs["planner_outputs"]
        assert plan[12].item() == TOPK and plan[16].item() == 0
        assert plan[18][0, :4].tolist() == [misses, misses, 0, 0]
        assert plan[15][0, :TOPK].eq(2).all().item()
        resident = inputs["resident_inputs"]
        assert resident[12].item() == 0
        assert resident[9][1].item() == resident[11][1].item() == 0
        keys = plan[7][0, :TOPK].cpu()
        slots = plan[8][0, :TOPK].cpu().long()
        assert slots.unique().numel() == TOPK
        assert (slots >= 0).all() and (slots < CAPACITY).all()
        torch.testing.assert_close(keys.sort().values, physical.sort().values)
        # Inspect the owner-1 bank, including the published identity and valid bit.
        torch.testing.assert_close(resident[0][0].cpu()[CAPACITY + slots], keys)
        assert resident[2][0].cpu()[CAPACITY + slots].all()
        expected_kv = host.view(-1, DIM)[keys]
        payload = inputs["shared_kv"].reshape(2, CAPACITY, DIM)[1].cpu()
        torch.testing.assert_close(payload[slots], expected_kv, rtol=0, atol=0)

    try:
        result = hisparse_fused_attention_three_stage(**inputs)
        check(result, 0, TOPK)
        inputs["submission_token"].zero_()
        with torch.npu.graph(graph):
            result = hisparse_fused_attention_three_stage(**inputs)
        graph.replay()
        check(result, 0, 0)
        # Keep graph addresses fixed and change both the query and selected KV.
        inputs["metadata_sources"][0].copy_(selected_tokens(512))
        query.neg_()
        graph.replay()
        check(result, 512, 512)
        graph.replay()
        check(result, 512, 0)
        profile_checked_graph(graph.replay, hisparse_fused_attention_three_stage, heads)
    finally:
        torch.npu.synchronize(device)
        graph.reset()


@pytest.mark.parametrize("batch", [17, 36])
def test_hisparse_v4_kpool4_batch_graph(device, attention_host, batch):
    from sgl_kernel_npu.hisparse import load_fsa
    from sgl_kernel_npu.operators.attention import hisparse_fused_attention_three_stage

    from .external_plan_inputs import v4_inputs
    from .hisparse_attention_inputs import CAPACITY, VISIBLE, attention_data, reference_attention

    host, address = attention_host
    query, pages = attention_data(host, device, heads=4)
    query = query.repeat(batch, 1, 1)
    pages = pages.repeat(batch, 1)
    inputs = v4_inputs(query, host, address, pages, load_fsa().shared_workspace_bytes())
    starts = 4 * torch.arange(batch, dtype=torch.int32, device="cpu")[:, None]
    pools = starts + torch.arange(512, dtype=torch.int32, device="cpu")
    inputs["metadata_sources"][0] = pools.to(device)
    inputs["query_lengths"] = inputs["planner_inputs"][5].clone()
    inputs["input_format"] = 0
    inputs["pool_size"] = 4
    graph = torch.npu.NPUGraph()

    owners = torch.arange(1, batch + 1, device="cpu")

    def check(result, selected_pools, visible, misses, union_count):
        offsets = torch.arange(4, device="cpu")
        logical = (selected_pools[..., None] * 4 + offsets).flatten(1)
        tail = torch.arange(visible - visible % 4, visible, device="cpu").expand(batch, -1)
        logical = torch.cat((logical, tail), dim=1)
        raw = torch.nn.functional.pad(logical, (0, 3 - tail.shape[1]), value=-1)
        torch.testing.assert_close(inputs["raw_selection"].cpu().long(), raw)
        query_cpu, pages_cpu = query.cpu(), pages.cpu()
        references = [
            reference_attention(q[None], host, p[None], row)
            for q, p, row in zip(query_cpu, pages_cpu, logical)
        ]
        outputs, keys = zip(*references)
        torch.testing.assert_close(
            result.cpu().float(), torch.cat(outputs), rtol=0.025, atol=0.002
        )
        plan = inputs["planner_outputs"]
        assert plan[12].tolist() == [union_count] * batch
        assert plan[16].count_nonzero().item() == 0
        assert plan[18][:, :4].tolist() == [[misses, misses, 0, 0]] * batch
        assert plan[15][:, :union_count].eq(2).all().item()
        selected = plan[7][:, :union_count].cpu()
        torch.testing.assert_close(
            selected.sort(dim=1).values, torch.stack([row.unique() for row in keys])
        )
        slots = plan[8][:, :union_count].cpu().long()
        assert ((0 <= slots) & (slots < CAPACITY)).all().item()
        assert (slots.sort(dim=1).values.diff(dim=1) > 0).all().item()
        indices = owners[:, None] * CAPACITY + slots
        resident = inputs["resident_inputs"]
        torch.testing.assert_close(resident[0][0].cpu()[indices], selected)
        assert resident[2][0].cpu()[indices].all().item()
        assert resident[9].count_nonzero().item() == resident[11].count_nonzero().item() == 0
        assert resident[12].item() == 0

    try:
        result = hisparse_fused_attention_three_stage(**inputs)
        check(result, pools, VISIBLE, 2051, 2051)
        inputs["submission_token"].zero_()
        with torch.npu.graph(graph):
            result = hisparse_fused_attention_three_stage(**inputs)
        graph.replay()
        check(result, pools, VISIBLE, 0, 2051)
        shifted = pools + 128
        inputs["metadata_sources"][0].copy_(shifted)
        inputs["metadata_sources"][2].fill_(VISIBLE)
        inputs["query_lengths"].fill_(VISIBLE + 1)
        inputs["planner_inputs"][5].fill_(VISIBLE + 1)
        graph.replay()
        check(result, shifted, VISIBLE + 1, 512, 2048)
        graph.replay()
        check(result, shifted, VISIBLE + 1, 0, 2048)
        shifted[:, 1] = shifted[:, 0]
        inputs["metadata_sources"][0].copy_(shifted)
        graph.replay()
        check(result, shifted, VISIBLE + 1, 0, 2044)
        row_union = inputs["planner_outputs"][6]
        torch.testing.assert_close(row_union[:, :4], row_union[:, 4:8])
    finally:
        torch.npu.synchronize(device)
        graph.reset()


def test_hisparse_v4_verify_replay_with_expanded_pool_and_mixed_tokens(
    device, attention_host
):
    from sgl_kernel_npu.hisparse import load_fsa
    from sgl_kernel_npu.operators.attention import hisparse_fused_attention_three_stage

    from .external_plan_inputs import v4_inputs
    from .hisparse_attention_inputs import (
        VISIBLE,
        attention_data,
        reference_attention,
        selected_tokens,
    )

    routes = 4
    host, address = attention_host
    query, pages = attention_data(host, device, heads=16)
    query = query.repeat(routes, 1, 1)
    inputs = v4_inputs(
        query, host, address, pages, load_fsa().shared_workspace_bytes(), routes=routes
    )
    shared = selected_tokens(0).repeat(routes, 1)
    expanded = torch.cat([selected_tokens(offset) for offset in (0, 256, 512, 768)])
    mixed = expanded.clone()
    mixed[0, :4] = mixed[0, :4].roll(1)
    source = inputs["metadata_sources"][0]
    graph = torch.npu.NPUGraph()
    ends = torch.arange(VISIBLE - routes + 1, VISIBLE + 1, device="cpu")
    inputs["metadata_sources"][2].copy_(ends - 1)

    try:
        source.copy_(shared)
        hisparse_fused_attention_three_stage(**inputs)
        inputs["submission_token"].zero_()
        with torch.npu.graph(graph):
            result = hisparse_fused_attention_three_stage(**inputs)
        for selection in (shared, expanded, mixed, shared):
            source.copy_(selection)
            graph.replay()
            reference = [
                reference_attention(query[row : row + 1], host, pages, ids[ids < end])
                for row, (ids, end) in enumerate(zip(selection, ends))
            ]
            expected, physical = zip(*reference)
            torch.testing.assert_close(
                result.cpu().float(), torch.cat(expected), rtol=0.025, atol=0.002
            )
            plan = inputs["planner_outputs"]
            unique = torch.cat(physical).unique()
            assert plan[12].item() == unique.numel()
            torch.testing.assert_close(
                plan[7][0, : unique.numel()].cpu().sort().values, unique
            )
            assert plan[16].item() == 0
            resident = inputs["resident_inputs"]
            assert (
                resident[9].count_nonzero().item()
                == resident[11].count_nonzero().item()
                == 0
            )
            assert resident[12].item() == 0
    finally:
        torch.npu.synchronize(device)
        graph.reset()
