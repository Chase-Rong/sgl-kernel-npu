"""Host page translation through attention and allocator page geometries."""

import pytest

from .hisparse_attention_inputs import device, torch


@pytest.mark.parametrize("ratio", [1, 4])
def test_host_page_table(device, ratio):
    from sgl_kernel_npu.hisparse.hicache_page_table import fill_host_page_table

    mapping = torch.tensor([0, 5, 0, 2], dtype=torch.int64, device=device)
    pages = torch.tensor(
        [[-1, 0, ratio, 2 * ratio - 1, 2 * ratio, 3 * ratio, 4 * ratio]],
        dtype=torch.int32,
        device=device,
    )
    output = torch.full((2, 9), -1, dtype=torch.int32, device=device)
    fill_host_page_table(pages, mapping, output, pages_per_allocation=ratio)
    assert output.tolist() == [
        [0, 0, 5 * ratio, 6 * ratio - 1, 0, 2 * ratio, 0, 0, 0],
        [0] * 9,
    ]
