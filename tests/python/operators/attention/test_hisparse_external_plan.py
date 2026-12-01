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
