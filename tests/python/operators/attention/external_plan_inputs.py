"""Decode test inputs for external_plan."""

import torch

from .hisparse_attention_inputs import (
    CAPACITY,
    DIM,
    PAGE,
    SCALE,
    TOPK,
    VISIBLE,
    selected_tokens,
)


def v4_inputs(query, host, address, pages, workspace_bytes):
    device = query.device
    int32, int64, boolean = torch.int32, torch.int64, torch.bool
    batch = query.shape[0]

    def tensor(shape, dtype, value=0):
        return torch.full(shape, value, dtype=dtype, device=device)

    # One layer, with owner slot 0 reserved for padding.
    owners = batch + 1
    banks = [tensor((1, owners * CAPACITY + 1), int64, -1)]
    banks.extend(tensor((1, owners * CAPACITY + 1), boolean) for _ in range(3))
    context = [
        tensor((owners,), int64, -1),
        tensor((owners,), int64, -1),
        tensor((owners,), int64),
    ]
    release, blocked = tensor((owners,), torch.int8), tensor((owners,), boolean)
    in_flight, serial = tensor((owners,), int32), tensor((owners,), int64)
    aggregate, error = tensor((owners,), int32), tensor((), int32)
    directory = tensor((1, owners, 2 * CAPACITY), int32, -1)
    directory_control = tensor((1, owners, 8), int64)
    resident = [
        *banks,
        *context,
        release,
        blocked,
        in_flight,
        serial,
        aggregate,
        error,
        directory,
        directory_control,
    ]
    raw = [
        tensor((batch, TOPK), int64),
        torch.arange(1, owners, dtype=int32, device=device),
        torch.arange(1, owners, dtype=int64, device=device),
        tensor((batch, TOPK), boolean),
        tensor((batch, 1, TOPK), int32),
        tensor((batch,), int32, VISIBLE),
        *(bank[0, :-1].view(owners, CAPACITY) for bank in banks),
        in_flight,
        blocked,
        release,
        error,
    ]
    # The row plan, request union and V4 diagnostics each need separate
    # output storage, in the order validated by PlannerPrepareCommon.
    width = 4096
    plan = [
        tensor((batch, TOPK), int64),
        *(tensor((batch, TOPK), boolean) for _ in range(3)),
        tensor((batch,), int64),
        tensor((batch,), int32),
        tensor((batch, TOPK), int32),
        tensor((batch, width), int64),
        tensor((batch, width), int32),
        tensor((batch, width), int32),
        tensor((batch, width), boolean),
        tensor((batch, width), boolean),
        tensor((batch,), int32),
        tensor((batch,), boolean),
        tensor((batch, CAPACITY), int64),
        tensor((batch, width), int32),
        tensor((batch,), int32),
        tensor((batch, 9), int64),
        tensor((batch, 8), int64),
        tensor((batch, 1, TOPK), int32),
        tensor((batch, 16400), torch.int16),
        tensor((batch, CAPACITY // PAGE), int32),
        tensor((batch, 1, (TOPK + 8) // 8 * 8), int32),
    ]
    lease = [
        tensor((owners,), boolean),
        *(tensor((owners,), int64) for _ in range(4)),
        tensor((owners,), boolean),
        tensor((batch,), int64),
        tensor((batch, width), int64),
        tensor((batch, width), int64),
        tensor((batch, width), boolean),
        tensor((batch,), int32),
    ]
    adapters = [
        tensor((batch, 9), int64),
        tensor((batch,), int64),
        tensor((batch,), int32),
        tensor((batch, 1, TOPK), int32),
        tensor((batch, TOPK), int32),
        tensor((owners,), boolean),
    ]
    return dict(
        planner_inputs=raw,
        planner_outputs=plan,
        context=context,
        cache=[],
        resident_inputs=resident,
        lease_outputs=lease,
        adapter_outputs=adapters,
        query=query,
        shared_kv=tensor((owners * CAPACITY // PAGE, PAGE, DIM), torch.bfloat16),
        full_kv=host,
        full_kv_address=address,
        table=torch.empty_like(pages),
        workspace=tensor((workspace_bytes,), torch.uint8),
        capacity=CAPACITY,
        routes=1,
        layer_index=0,
        layer_id=0,
        instance=1,
        scale=SCALE,
        metadata_sources=[
            selected_tokens(0).repeat(batch, 1).to(device),
            pages,
            tensor((batch,), int64, VISIBLE - 1),
            tensor((owners,), int64, 1),
            tensor((), int64, 1),
        ],
        mutable_tail=0,
        query_lengths=tensor((0,), int32),
        prepared_owners=tensor((batch,), int64),
        gathered_versions=tensor((batch,), int64),
        input_format=1,
        pool_size=1,
        real_rows=batch,
        short_sequence_threshold=0,
        raw_selection=tensor((batch, TOPK), int32),
        submission_token=torch.zeros((1,), dtype=int32, device="cpu"),
    )
