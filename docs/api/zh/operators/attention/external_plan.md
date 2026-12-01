# HiSparse 外部规划与 V4 稀疏注意力

HiSparse 在已注册的主机内存中保存分页 KV，在 NPU 上维护较小的常驻缓存。外部规划器根据请求选出 token，并在 V4 注意力执行期间持有常驻槽位租约。

## 安装

在 Linux 上加载目标设备的 CANN 工具链，安装配套的 PyTorch、torch_npu 和 Ascend 驱动头文件及库文件。Wheel 打包目标架构的原生 Planner 和 V4 OPP。

| 目标 | Wheel 选项 | 原生扩展 SoC | V4 编译目标 | Attention 数据类型 |
| --- | --- | --- | --- | --- |
| A3 | `--arch-version 2201` | `Ascend910_9382` | `ascend910_93` | BF16 |
| A5 | `--arch-version 3510` | `Ascend950DT_9582` | `ascend950` | BF16、FP16 |

```bash
python setup.py --arch-version 2201 --artifact wheel --without-third-party --with-hisparse
python -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
```

在 NPU 初始化前导入软件包，以注册 wheel 中的 V4 vendor。使用独立构建时，在进程启动前将 `SGLANG_NPU_FSA_EXTENSION` 指向原生扩展，并将 `ASCEND_CUSTOM_OPP_PATH` 指向配套的 V4 vendor。计算与主机侧算子随同一个扩展加载。通过 `sgl_kernel_npu.hisparse.load_host()` 访问 SysV、MemFabric 注册与数据传输接口。

## external planner 与 V4 注意力

`sgl_kernel_npu.operators.attention.hisparse_fused_attention_three_stage` 在当前流上执行元数据规划及 V4 注意力。输入 Query 和返回的注意力结果均为连续的 TND 张量，形状为 `[rows, heads, 512]`，RoPE 维度为 0。MLA tiling 按本地 Query 头数分块。形状校验允许 A3 的本地 Query 头数为 1–128，A5 为 1–64 或 128；仅 A5 的 128 头规格使用 split-G。KV 固定为单头，每页包含 128 个 token。TopK 最大为 2051，每个请求最多支持六条查询路由。常驻容量和请求并集的宽度均须覆盖 `routes * TopK`。

三阶段接口不再接收 `abi_version` 参数，SGLang 调用方和算子 wheel 需要配套更新。本版本不再注册旧的独立 Planner 和输入 Adapter。

调用方提供规划输入和输出、请求及层状态、租约和适配缓冲区、主机张量和已注册的设备地址、NPU 常驻张量、页表，以及起始地址按 64 字节对齐的连续 NPU 字节工作区。算子返回注意力结果，同时更新 Torch schema 标注为可变的缓冲区。提交前会检查形状、数据类型及内存重叠。主机注册和所有相关缓冲区须保留到流及图回放完成。当前 token 异步回写时，可通过最后一个参数传入就绪事件。默认值 0 使用流上的先后顺序。

A3 上调用方须将访问同一 resident 的算子执行、图回放和请求回收安排在同一流上，或通过等效的事件依赖保证顺序。

```python
from sgl_kernel_npu.hisparse import load_fsa

fsa = load_fsa()
workspace_bytes = fsa.shared_workspace_bytes()
print(fsa.hisparse_fused_attention_three_stage.default._schema)
```

`sgl_kernel_npu.hisparse` 下的元数据接口用于更新图回放所需的缓冲区。其中 `hicache_page_table.fill_host_page_table` 的参数 `pages_per_allocation` 表示一个分配页包含的注意力页数。分配页为 512 个 token、注意力页为 128 个 token 时传 4，二者相等时传 1。无效页和未映射的分配页写为 0。

## 目标 NPU 验证

图用例覆盖 1、3、4、8、16、17、32、64 和 128 个本地 Query 头，回放包含规划与 V4 注意力。用例将冷加载、全命中回放以及增加 512 个未命中 token 后的回放与 CPU FP32 注意力对照，并检查常驻位置与 KV 内容。注册夹具向 ACL 和驱动传入同一设备编号。

```bash
python -m pytest -q tests/python/operators/attention/test_hisparse_{host,external_plan}.py --npu-device 0
python -m pytest -q tests/python/operators/attention/test_hisparse_external_plan.py \
  -k 'v4_attention' --npu-device 0 --enable-perf=true \
  --prof-dir ./profilings/external_plan --csv-path ./external_plan.csv
```
