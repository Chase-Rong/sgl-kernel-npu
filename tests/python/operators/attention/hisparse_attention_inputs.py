"""One-request, one-route decode fixtures for the native sparse attention ABIs."""

import ctypes
import os
import re
from pathlib import Path
from uuid import uuid4

import pytest

from tests.python.utils.performance import check_performance

torch = pytest.importorskip("torch")

PAGE = 128
DIM = 512
CONTEXT = 4096
VISIBLE = CONTEXT - 1
TOPK = 2051
CAPACITY = 4096
SCALE = 1 / 16  # GLM-5.3 Flash's absorbed-query scale


def selected_tokens(offset):
    # Top512 pools of four, followed by three visible tokens in the last pool.
    return torch.cat(
        (
            torch.arange(offset, offset + 2048, dtype=torch.int32, device="cpu"),
            torch.arange(VISIBLE - 3, VISIBLE, dtype=torch.int32, device="cpu"),
        )
    ).view(1, -1)


def attention_data(host, device, heads):
    generator = torch.Generator(device="cpu").manual_seed(615)
    source = (
        torch.randn(host.shape, device="cpu", generator=generator).mul_(0.4).bfloat16()
    )
    host.copy_(source)
    query = (
        torch.randn((1, heads, DIM), device="cpu", generator=generator)
        .mul_(0.4)
        .bfloat16()
    )
    pages = torch.arange(CONTEXT // PAGE, 0, -1, dtype=torch.int32, device=device).view(
        1, -1
    )
    return query.to(device), pages


def reference_attention(query, host, pages, logical):
    logical = logical.cpu().long().flatten()
    physical = pages.cpu()[0, logical // PAGE].long() * PAGE + logical % PAGE
    selected = host.view(-1, DIM).index_select(0, physical).float()
    scores = query.cpu().float() @ selected.T
    return (scores * SCALE).softmax(-1) @ selected, physical


@pytest.fixture
def device():
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    generation = get_hardware().generation
    index = torch.npu.current_device()
    if generation == Generation.ARCH22 and not re.fullmatch(
        r"Ascend910_93[0-9]*", torch.npu.get_device_name(index)
    ):
        pytest.skip("HiSparse external plan requires an A3 or A5 target")
    return torch.device("npu", index)


def require_extension(filename, variable):
    import sgl_kernel_npu

    if (
        not os.environ.get(variable)
        and not (Path(sgl_kernel_npu.__file__).parent / "lib" / filename).exists()
    ):
        pytest.skip("Optional HiSparse extensions were not built")


@pytest.fixture
def attention_host(device, hisparse_extension):
    from sgl_kernel_npu.hisparse import load_host

    ops = load_host()
    pages = CONTEXT // PAGE + 1
    nbytes = pages * PAGE * DIM * 2
    name = f"test-hisparse-attention-{uuid4().hex}"
    pointer, device_pointer = ops.shm_allocator_create_and_register(
        nbytes, device.index, name
    )
    try:
        host = torch.frombuffer(
            (ctypes.c_byte * nbytes).from_address(pointer), dtype=torch.bfloat16
        )
        yield host.view(pages, PAGE, DIM), device_pointer
    finally:
        torch.npu.synchronize(device)
        ops.shm_allocator_free_by_name(name, device.index)


def profile_checked_graph(replay_graph, operator, heads):
    def replay():
        replay_graph()

    replay.func = operator
    replay.impl = "ascendc"
    replay.impl_ref = "torch_cpu"
    replay.accuracy_checked = True
    check_performance(replay, enable_perf=heads == 16)
