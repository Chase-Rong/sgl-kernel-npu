# HiSparse external planner and V4 attention

HiSparse stores paged KV in registered host memory and keeps a smaller resident cache on the NPU. The external planner builds per-request token selections and holds a resident lease across V4 attention.

## Installation

Source the target CANN toolkit on Linux and install matching PyTorch, torch_npu and Ascend driver headers and libraries. The wheel uses the native planner and V4 OPP for its target.

| Target | Wheel option | Native SoC | V4 compute unit | Attention dtype |
| --- | --- | --- | --- | --- |
| A3 | `--arch-version 2201` | `Ascend910_9382` | `ascend910_93` | BF16 |
| A5 | `--arch-version 3510` | `Ascend950DT_9582` | `ascend950` | BF16, FP16 |

```bash
python setup.py --arch-version 2201 --artifact wheel --without-third-party --with-hisparse
python -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
```

Import the package before NPU initialization to register the bundled V4 vendor. For a standalone build, set `SGLANG_NPU_FSA_EXTENSION` to the DSO and `ASCEND_CUSTOM_OPP_PATH` to its matching V4 vendor before starting Python. The compute operators and host KV registrations load together. Use `sgl_kernel_npu.hisparse.load_host()` for SysV and MemFabric mappings and host transfers.

## External planner and V4 attention

`sgl_kernel_npu.operators.attention.hisparse_fused_attention_three_stage` runs a metadata planner and the V4 attention consumer on the current stream. Query and result are contiguous TND tensors shaped `[rows, heads, 512]` with zero RoPE width. The MLA tiler sizes work from the local query head count. The shape checks accept 1–128 local query heads on A3 and 1–64 or 128 on A5. Only A5 with 128 heads uses split-G. KV has one head and uses 128-token pages. TopK is at most 2051, with up to six query routes per request. Both the resident capacity and the union width must cover `routes * TopK`.

The three-stage call no longer takes an `abi_version` argument. Use a matching SGLang caller and kernel wheel. The retired standalone planner and input adapter registrations are not available in this wheel.

The caller supplies planner inputs and outputs, request and layer state, lease and adapter buffers, the host tensor and its registered device address, the NPU resident tensor, the block table and a contiguous 64-byte-aligned NPU byte workspace. The call returns the attention tensor and updates the buffers declared mutable in the Torch schema. The runtime checks each tensor's shape, dtype and aliasing before enqueue. Keep payloads, buffers and registrations live until stream work and graph replays finish. With an asynchronous current-token writeback, pass its readiness event as the last argument. The default event value of zero uses stream ordering.

On A3, callers must order all accesses to shared resident state, including eager execution, graph replay and retirement, on one stream or with equivalent event dependencies.

```python
from sgl_kernel_npu.hisparse import load_fsa

fsa = load_fsa()
workspace_bytes = fsa.shared_workspace_bytes()
print(fsa.hisparse_fused_attention_three_stage.default._schema)
```

The metadata helpers in `sgl_kernel_npu.hisparse` expose the graph-buffer operations used by the serving runtime. In particular, `hicache_page_table.fill_host_page_table` accepts `pages_per_allocation`. Use 4 for 512-token allocations addressed as 128-token attention pages, or 1 for matching page sizes. Invalid pages and unmapped allocations produce zero.

## Validation on the target NPU

The graph tests cover 1, 3, 4, 8, 16, 17, 32, 64, and 128 local query heads. Each replay includes metadata planning and V4 attention. They compare cold decode, all-hit replay and a replay with 512 new misses against FP32 attention over the registered host KV. They also check the resident locations and payloads. The fixture passes the same device ID to ACL and the driver.

```bash
python -m pytest -q tests/python/operators/attention/test_hisparse_{host,external_plan}.py --npu-device 0
python -m pytest -q tests/python/operators/attention/test_hisparse_external_plan.py \
  -k 'v4_attention' --npu-device 0 --enable-perf=true \
  --prof-dir ./profilings/external_plan --csv-path ./external_plan.csv
```
