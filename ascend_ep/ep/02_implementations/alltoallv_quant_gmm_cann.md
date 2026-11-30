# CANN AllToAllV Quant GMM

记录 `torch_npu.npu_alltoallv_quant_gmm` 在 Ascend EP Benchmark 中的接入方式，重点说明 MXFP8 激活/权重量化、动态变长 AllToAllV、专家 GroupedMatMul 的数据布局与计时边界。

本文按照 `cann_mc2.md` 的章节结构组织。需要区分两层实现：

- **CANN 原生 API 能力**：`npu_alltoallv_quant_gmm` 支持量化路由专家 AllToAllV + GroupedMatMul，并提供可选 Shared Expert MatMul 输入。
- **AscendEp 当前 Adapter 实际使用的能力**：只启用 MXFP8 `quantized_fusion`，不传 Shared Expert 参数，不实现 Combine、完整 MoE forward 或 backward。

源码基线以 AscendEp `main` 分支当前文件和 README 声明的 op-plugin commit `c83e36b808c4e053c9245f95c7bc45cfaae0000d` 为准。原生 API 的硬件支持和参数约束应以部署环境中匹配版本的 `torch_npu` / CANN 文档为准。

## 1. 项目定位及源码地址

### 1.1 项目定位

`alltoallv_quant_gmm_cann` 是一个 L2 级别的原生量化通算融合 Adapter，使用 CANN 提供的：

```python
torch_npu.npu_alltoallv_quant_gmm(...)
```

其核心目标是将以下操作合并到一次原生算子调用中：

1. 根据每个目标 Rank、每个本地 Expert 的 Token 数量执行变长 AllToAllV；
2. 将接收到的 Token 按本地 Expert 重新排列；
3. 对每个 Expert 执行 GroupedMatMul（GMM）。

当前 Benchmark 测量的实际路径是：

```text
本地 Token / Top-K Expert IDs
        │
        ├── 路由索引排序、发送数量统计
        ├── 交换各 Rank 的 Expert Token counts
        ├── 激活动态 MXFP8 量化与按路由复制
        │
        ▼
torch_npu.npu_alltoallv_quant_gmm
        │
        ├── AllToAllV
        ├── 接收数据按 Expert Permute
        └── Routed Expert GroupedMatMul
        │
        ▼
本地 Expert 的 GMM 输出
```

这里的“融合”指通信与 GMM 由同一个原生算子入口承载，避免在 Python/框架层分别发起完整的 Dispatch 和 GMM。原生 API 文档描述的顺序是**先通信、再计算**，不能仅凭一个 API 调用就认定 AllToAllV 与 Routed GMM 在时间上发生了重叠。

### 1.2 源码地址

| 内容 | 地址 | 作用 |
| --- | --- | --- |
| 算子目录 | [alltoallv_quant_gmm_cann](https://github.com/Ronald1995/AscendEp/tree/main/ascend_ep/ep/04_scripts/operators/alltoallv_quant_gmm_cann) | Adapter、配置、测试入口 |
| README | [README.md](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoallv_quant_gmm_cann/README.md) | 算子契约、计时边界和能力声明 |
| Adapter | [backend.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoallv_quant_gmm_cann/backend.py) | 量化、路由准备、原生 API 调用和正确性验证 |
| Benchmark 入口 | [benchmark.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoallv_quant_gmm_cann/benchmark.py) | 调用公共 Benchmark Controller |
| 配置 | [config.yaml](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoallv_quant_gmm_cann/config.yaml) | 默认继承 EP8 BF16 配置 |
| Registry | [registry.yaml](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/registry.yaml) | 声明能力、EP 范围和数值契约 |
| L2 Case | [l2_fusion.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/l2_fusion.py) | 定义 `quantized_fusion` 的计时和验证入口 |
| MX 解量化 | [mxfp.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/mxfp.py) | 正确性参考路径中的 MXFP8 解量化 |
| 参考通信 | [collectives.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/baselines/reference/collectives.py) | Token counts 交换及正确性参考 Dispatch |
| 原生 API 文档 | [npu_alltoallv_quant_gmm](https://github.com/Ascend/op-plugin/blob/c83e36b808c4e053c9245f95c7bc45cfaae0000d/docs/zh/custom_APIs/torch_npu/torch_npu-npu_alltoallv_quant_gmm.md) | 参数、输入布局、通信模式和硬件约束 |
| 原生 API 包装实现 | [AllToAllvQuantGmmNpuOpApi.cpp](https://github.com/Ascend/op-plugin/blob/c83e36b808c4e053c9245f95c7bc45cfaae0000d/op_plugin/ops/opapi/AllToAllvQuantGmmNpuOpApi.cpp) | PyTorch API 到 ACLNN 算子的调用封装 |

### 1.3 当前能力声明

Registry 中该算子的主要声明为：

- `status`: `integrated`
- `api`: `npu_alltoallv_quant_gmm`
- `capabilities`: 仅 `quantized_fusion`
- 输出 dtype：BF16 / FP16
- EP size：2、4、8、16、32、64、128、256
- `min_tokens`: 1
- `contiguous_placement`: true
- 数值契约：MXFP8 activation + MXFP8 weight，E4M3 数据，E8M0 scale，block size 32。

这意味着它不是一个通用的 AllToAllV Backend，也不是完整 MoE Backend；它只声明了一个原生量化 Dispatch + GMM 融合入口。

## 2. 支持的硬件与网络拓扑

### 2.1 硬件支持

AscendEp README 声明需要：

- Ascend NPU 运行环境；
- 支持 `npu_dynamic_mx_quant` 的 `torch_npu`；
- 支持 `npu_alltoallv_quant_gmm` 的原生 op-plugin / CANN 组件；
- 与原生算子版本匹配的 `cann_ops_transformer` 构建环境。

Adapter 初始化时会检查：

```python
torch_npu.float8_e8m0fnu
torch_npu.npu_dynamic_mx_quant
torch_npu.npu_alltoallv_quant_gmm
```

缺少其中任一项时，会将该 Backend 标记为 `dependency_missing`，而不是继续执行一个不完整的替代实现。

AscendEp README 引用的 op-plugin commit 为 `c83e36b808c4e053c9245f95c7bc45cfaae0000d`。该 commit 对应的原生 API 文档将产品支持列为 **Ascend 950DT 系列**。因此，不能仅根据 Registry 中的 `devices: [npu]` 就推断所有 Ascend 型号、所有 CANN 版本均可运行；实际部署应核对安装版本的 API 支持列表。

### 2.2 EP 通信规模

原生 API 文档支持的 `ep_world_size` 为：

```text
2 / 4 / 8 / 16 / 32 / 64 / 128 / 256
```

每张卡通信后负责的本地路由专家数量为 `e`，约束为：

```text
0 < e <= 32
e * ep_world_size <= 256
```

因此总 Expert 数最多为 256，每个 Rank 最多持有 32 个本地 Expert。

Adapter 另外检查：

```python
hidden_size % 64 == 0
len(route.placement) <= 256
0 < len(local_experts) <= 32
```

也就是说，当前适配层明确要求 Hidden Size 能被 64 整除，并且专家放置满足原生 API 的专家规模限制。

### 2.3 通信引擎与拓扑

原生 API 的 `comm_mode` 支持：

- `None`：默认 AI CPU 通信；
- `"ai_cpu"`：AI CPU 通信；
- `"ccu"`：CCU 通信。

原生文档给出的拓扑限制：

- CCU 通信仅支持单机 UB 域内互联；
- AI CPU 通信可支持跨机 UB 域内互联。

**当前 Adapter 没有传入 `comm_mode`**，因此按 API 文档走 `None` 默认路径，即 AI CPU 通信。它并没有在当前配置中显式选择 CCU，也没有提供 AI CPU / CCU 两种模式的对照开关。

原生 API 通过 `hcom` 接收通信组名称。Adapter 从 EP ProcessGroup 的 HCCL Backend 中获取：

```python
self.hcom = context.ep_group._get_backend(
    context.device
).get_hccl_comm_name(context.rank)
```

这里传入的是 EP 通信域对应的 HCCL communicator 名称，而不是 Python ProcessGroup 对象本身。

## 3. 接口与输入输出

### 3.1 原生接口

核心接口为：

```python
torch_npu.npu_alltoallv_quant_gmm(
    gmm_x,
    gmm_weight,
    gmm_x_scale,
    gmm_weight_scale,
    hcom,
    ep_world_size,
    send_counts,
    recv_counts,
    gmm_y_dtype,
    *,
    send_counts_tensor=None,
    recv_counts_tensor=None,
    mm_x=None,
    mm_weight=None,
    mm_x_scale=None,
    mm_weight_scale=None,
    gmm_x_quant_mode=None,
    gmm_weight_quant_mode=None,
    mm_x_quant_mode=None,
    mm_weight_quant_mode=None,
    permute_out_flag=False,
    group_size=None,
    gmm_x_dtype=None,
    gmm_weight_dtype=None,
    gmm_x_scale_dtype=None,
    gmm_weight_scale_dtype=None,
    mm_x_dtype=None,
    mm_weight_dtype=None,
    mm_x_scale_dtype=None,
    mm_weight_scale_dtype=None,
    mm_y_dtype=None,
    comm_mode=None,
)
```

它返回三个 Tensor：

```python
gmm_y, mm_y, permute_out
```

### 3.2 Adapter 输入

Adapter 从公共 `Workload` 中使用以下数据：

| 输入 | 逻辑 Shape | 说明 |
| --- | --- | --- |
| `hidden_states` | `[T, H]` | 当前 Rank 的 Token 激活，dtype 为 BF16 或 FP16 |
| `topk_ids` | `[T, K]` | 每个 Token 选择的 K 个全局 Expert ID |
| `topk_weights` | `[T, K]` | 路由权重；当前 Adapter 不使用 |
| `w_gate` | `[e, I, H]` | 本地 Expert 的 Gate 权重 |
| `w_up` | `[e, I, H]` | 本地 Expert 的 Up 权重 |
| `route.placement` | `[E]` | 全局 Expert 到 Rank 的放置关系 |
| `local_experts` | `[e]` | 当前 Rank 拥有的全局 Expert ID |

其中：

- `T`：当前 Rank 的输入 Token 数；
- `K`：Top-K 路由数；
- `H`：Hidden Size；
- `I`：Intermediate Size；
- `E`：全局 Expert 数；
- `e`：当前 Rank 的本地 Expert 数；
- `P`：EP World Size。

在每个 Token 都有 K 个有效路由的前提下，本 Rank 发送的路由行数为：

\[
BSK = T \times K = \sum send\_counts
\]

### 3.3 量化后的输入布局

Adapter 将 Gate 和 Up 权重拼接：

```python
weights = torch.cat((work.w_gate, work.w_up), dim=1)
weights = weights.detach().transpose(1, 2).contiguous()
```

布局变化为：

```text
w_gate: [e, I, H]
w_up:   [e, I, H]
             │ cat(dim=1)
             ▼
          [e, 2I, H]
             │ transpose(1, 2)
             ▼
       gmm_weight: [e, H, 2I]
```

这样一次 GMM 就可以同时计算 Gate 和 Up 两个投影。

激活侧首先量化原始 Token：

```text
hidden_states: [T, H]
       │ MXFP8 dynamic quant
       ├── activation: [T, H]
       └── scale:      [T, MX scale dimensions]
```

然后根据每个路由槽位复制 Token，形成：

```text
gmm_x:       [BSK, H]
gmm_x_scale: 与 BSK 对应的 MX scale
```

原生 API 文档给出的 MX scale 逻辑布局为：

- `gmm_x_scale`：`[BSK, ceil(H / 64), 2]`
- `gmm_weight_scale`：`[e, ceil(H / 64), 2I, 2]`

最后一个维度的两个 scale 项对应 64 个元素内的两个 32-element 量化分组。

### 3.4 原生 API 输入与输出

| 参数 | 当前 Adapter 的传入值 | 作用 |
| --- | --- | --- |
| `gmm_x` | 路由复制、排序后的 FP8 activation | 通信前的 Routed Expert 输入 |
| `gmm_weight` | `[e,H,2I]` FP8 权重 | 本地 Expert 的 GMM 权重 |
| `gmm_x_scale` | E8M0 scale | 激活量化系数 |
| `gmm_weight_scale` | E8M0 scale | 权重量化系数 |
| `hcom` | EP HCCL communicator name | 通信域标识 |
| `ep_world_size` | `context.size` | EP Rank 数 |
| `send_counts` | 全局 Expert 维度的发送计数列表 | 每个目标 Rank / 本地 Expert 的发送 Token 数 |
| `recv_counts` | 交换得到的接收计数列表 | 每个来源 Rank / 本地 Expert 的接收 Token 数 |
| `gmm_y_dtype` | `hidden_states.dtype` | 输出 BF16 或 FP16 |
| `gmm_x_quant_mode` | `6` | MX 量化 |
| `gmm_weight_quant_mode` | `6` | MX 量化 |
| `gmm_x_scale_dtype` | `torch_npu.float8_e8m0fnu` | 指定 E8M0 scale 类型 |
| `gmm_weight_scale_dtype` | `torch_npu.float8_e8m0fnu` | 指定 E8M0 scale 类型 |

当前 Adapter 没有传入 `mm_x`、`mm_weight`、`mm_x_scale`、`mm_weight_scale`，也没有传入 `permute_out_flag=True`。

原生 API 输出：

- `gmm_y`：本地接收路由经过 GMM 后的输出，Shape 为 `[A, 2I]`，其中 `A = sum(recv_counts)`；
- `mm_y`：只有启用 Shared Expert MatMul 参数时才有输出；当前 Adapter 未启用；
- `permute_out`：只有设置 `permute_out_flag=True` 才要求返回；当前 Adapter 使用默认值，不返回该中间结果。

Adapter 最终只返回 `gmm_y`。

## 4. 软件架构

### 4.1 调用层次

```text
operators/alltoallv_quant_gmm_cann/
│
├── benchmark.py
│      │
│      └── single_operator("alltoallv_quant_gmm_cann")
│
├── config.yaml
│      │
│      └── extends configs/ep8_bf16.yaml
│
├── backend.py
│      │
│      ├── QuantGMMBackend.initialize()
│      ├── QuantGMMBackend.prepare()
│      ├── QuantGMMBackend.quantized_fusion()
│      └── QuantGMMBackend.validate_quantized_fusion()
│
└── tests/
       ├── test_capabilities.py
       └── test_correctness.py
```

真正的 Case Handler 位于公共目录：

```text
benchmarks/cases/l2_fusion.py
    └── HANDLERS["l2.quantized_fusion"]
            └── _quantized_fusion()
                    └── backend.quantized_fusion(work)
```

### 4.2 初始化阶段

`initialize(context)` 完成：

1. 初始化公共 EPBackend；
2. 导入 `torch_npu`；
3. 检查 E8M0 dtype；
4. 检查动态 MX 量化和原生 AllToAllV Quant GMM API；
5. 获取 EP HCCL communicator 名称。

如果 MXFP8 相关 API 不可用，则报告 `dependency_missing`。

### 4.3 Prepare 阶段

`prepare(work)` 负责权重布局与量化：

1. 检查 Hidden Size 是否能被 64 整除；
2. 检查全局 Expert 数是否超过 256；
3. 检查本地 Expert 数是否在 `[1, 32]`；
4. 拼接 Gate / Up 权重；
5. 转置为 `[e,H,2I]`；
6. 对权重执行 MXFP8 动态量化，保存量化权重和 scale。

权重准备在 Benchmark 计时之外完成，因此每次计时不会重复执行权重拼接和权重量化。

### 4.4 运行阶段

`quantized_fusion(work)` 负责：

1. 路由索引排序；
2. 发送 Token 数统计；
3. Rank 间交换接收数量；
4. 激活动态量化；
5. 根据路由索引 gather 量化后的激活和 scale；
6. 调用原生 `npu_alltoallv_quant_gmm`；
7. 返回本地 Expert GMM 输出。

### 4.5 正确性验证阶段

`validate_quantized_fusion(work, output)`：

1. 将激活和权重量化结果解量化；
2. 通过参考 `CollectiveBackend("alltoall")` 构建标准 Dispatch 结果；
3. 在 CPU FP32 上逐 Expert 计算矩阵乘；
4. 将参考结果与原生算子输出计算 relative L2。

因此，正确性验证不是对原生算子内部每个子阶段分别做断言，而是比较最终 Routed GMM 输出。

## 5. 底层通信模型

### 5.1 两级通信结构

当前实现中存在两类通信，必须区分：

**第一类：路由计数元数据交换**

在 Python Adapter 中：

```python
send = torch.bincount(ids, minlength=experts)

receive = exchange(
    send,
    [local_experts] * ctx.size,
    [local_experts] * ctx.size,
    ctx,
)
```

这里的 `exchange` 来自 `baselines.reference.collectives`，内部通过：

```python
ctx.dist.all_to_all_single(
    output,
    value.contiguous(),
    recv,
    send,
    group=ctx.ep_group,
)
```

交换的是各 Rank 对目标 Expert 的 Token 数量，不是激活数据本身。

**第二类：激活 Payload 的 AllToAllV**

真正的激活数据变长通信由：

```python
torch_npu.npu_alltoallv_quant_gmm(...)
```

在原生算子内部执行。Adapter 不会先用 Python `all_to_all_single` 发送完整激活，再调用另一个独立 GMM。

### 5.2 send_counts / recv_counts 的组织

设：

- `P`：EP World Size；
- `e`：每个 Rank 的本地 Expert 数；
- `E = P × e`：全局 Expert 数。

原生 API 要求：

```text
len(send_counts) = e * P
len(recv_counts) = e * P
```

发送计数的含义：

```text
send_counts[dst_rank * e + local_expert_id]
```

表示当前 Rank 发往 `dst_rank` 上对应本地 Expert 的 Token 数。

接收计数的含义：

```text
recv_counts[src_rank * e + local_expert_id]
```

表示当前 Rank 从 `src_rank` 接收、最终归属当前 Rank 某个本地 Expert 的 Token 数。

当前 Adapter 使用：

```python
ids = work.topk_ids.flatten()
order = ids.argsort(stable=True)
send = torch.bincount(ids, minlength=experts)
```

由于 Registry 要求 `contiguous_placement`，全局 Expert ID 按 Rank 连续放置，因此全局 Expert ID 的分段可以对应目标 Rank 的本地 Expert 区间。

随后通过按 `local_experts` 切分的计数交换，得到按来源 Rank 和本地 Expert 排列的 `receive`。

### 5.3 原生算子通信顺序

原生 API 文档给出的核心数据流为：

\[
permute\_out = Permute(AlltoAllv(gmm\_x))
\]

也就是：

1. 根据 `send_counts` / `recv_counts` 执行变长数据交换；
2. 将来自不同 Rank 的 Token 按本地 Expert 重新排列；
3. 将连续的 Expert Token 分段交给 GroupedMatMul。

原生 API 的 GMM 输入是通信后、按本地 Expert 排列的 Token，而不是原始 Rank 本地 Token 顺序。

### 5.4 通信模式选择

原生 API 文档支持 AI CPU 和 CCU 两种通信模式，但当前 Adapter 没有显式传 `comm_mode`。

op-plugin 包装层在 `comm_mode` 未提供时调用：

```text
aclnnAlltoAllvQuantGroupedMatMul
```

当显式提供 `comm_mode` 时才走：

```text
aclnnAlltoAllvQuantGroupedMatMulV2
```

结合原生 API 文档，当前 Adapter 的默认配置为 AI CPU 通信，而不是 CCU。

因此，如果需要评估 CCU 通信性能，需要增加明确的 `comm_mode` 配置与对应测试，不能把当前结果标记为 CCU AllToAllV 性能。

## 6. Dispatch 数据流

### 6.1 输入路由

输入为：

```text
hidden_states: [T, H]
topk_ids:      [T, K]
```

首先展平路由 ID：

```python
ids = work.topk_ids.flatten()
```

`ids` 中每一个元素表示一个 `(token, route_slot)` 对应的全局 Expert ID。

### 6.2 按 Expert 排序

```python
order = ids.argsort(stable=True)
```

稳定排序保证相同 Expert 的路由项连续，同时保留相同 Expert 内原有路由项的相对顺序。

排序后可以按 Expert 直接构造连续的发送数据。

### 6.3 统计每个 Expert 的发送数量

```python
send = torch.bincount(ids, minlength=experts)
```

`send` 的每个元素对应一个全局 Expert 的路由 Token 数。由于 Expert placement 连续，按全局 Expert ID 分段后即可得到发往每个 Rank 的计数。

### 6.4 交换接收计数

```python
receive = exchange(
    send,
    [local_experts] * ctx.size,
    [local_experts] * ctx.size,
    ctx,
)
```

这一步是独立的小规模元数据 AllToAll。它让当前 Rank 获得每个来源 Rank 发给本地各 Expert 的 Token 数量。

### 6.5 激活动态 MXFP8 量化

```python
activation, scale = self.quantize(
    work.hidden_states.detach(),
    -1,
)
```

量化函数：

```python
torch_npu.npu_dynamic_mx_quant(
    tensor,
    axis=axis,
    dst_type=torch.float8_e4m3fn,
    block_size=32,
)
```

当前激活按最后一个维度，即 Hidden Size 方向执行 MXFP8 量化：

- 数据：`torch.float8_e4m3fn`；
- Scale：`torch.float8_e8m0fnu`；
- 每 32 个元素一个量化分组；
- 输入 Token 先量化一次，再按路由结果复制。

### 6.6 根据路由复制激活

```python
tokens = order // work.topk_ids.shape[1]

packed = activation.view(torch.uint8)[tokens].view(
    torch.float8_e4m3fn
)
packed_scale = scale.view(torch.uint8)[tokens]
```

这里有两个关键点：

1. `order` 是展平路由 ID 的排序结果；
2. `order // K` 将每个路由槽位映射回原始 Token 行号。

因此，同一个 Token 如果被 Top-K 选择了多个 Expert，就会在发送矩阵中出现多次。

`activation[tokens]` 的逻辑结果为：

```text
[BSK, H]
```

其中 `BSK` 是本 Rank 所有路由槽位数量。

代码先将 FP8 数据和 scale 视为 `uint8` 做索引 gather，再将 activation 视图恢复成 `float8_e4m3fn`。这样做是为了在源端 gather 时保留 FP8 / E8M0 的原始字节编码，避免对量化数据执行不必要的数值转换。

### 6.7 调用原生 AllToAllV + GMM

```python
output, _, _ = self.native.npu_alltoallv_quant_gmm(
    packed,
    self.weight,
    packed_scale,
    self.weight_scale,
    self.hcom,
    ctx.size,
    send.tolist(),
    receive.tolist(),
    work.hidden_states.dtype,
    gmm_x_quant_mode=6,
    gmm_weight_quant_mode=6,
    gmm_x_scale_dtype=self.scale_dtype,
    gmm_weight_scale_dtype=self.scale_dtype,
)
```

原生算子负责 Payload AllToAllV、接收端 Expert Permute 和 GMM。

最终输出是本 Rank 接收到的路由 Token 对本地 Expert 执行 GMM 后的结果。

## 7. Combine 数据流

### 7.1 当前 Adapter 不实现 Combine

当前 Backend 的能力声明是：

```python
CAPABILITIES = ("quantized_fusion",)
```

它没有实现：

```python
dispatch(...)
combine(...)
async_dispatch(...)
async_combine(...)
```

也没有返回可供反向路由使用的 `routing_handle` 或 `CombineResult`。

因此，当前算子只覆盖：

```text
Token -> Routed Expert AllToAllV -> Expert GMM-1
```

没有覆盖：

```text
Expert GMM-2
    -> 按原路由反向发送
    -> 恢复 Token / Route Slot 顺序
    -> Top-K 权重加权求和
```

### 7.2 原生 API 的输出不是 Combine 输出

原生 API 返回的 `gmm_y` 是 Expert 维度的计算结果，其行数为：

\[
A = \sum recv\_counts
\]

它并不是恢复到原始 Token 顺序、经过 Top-K 权重归并后的输出。

另外，原生 API 的可选 `mm_y` 是 Shared Expert MatMul 输出，不是 Routed Expert Combine 结果，不能把二者混为一谈。

### 7.3 完整 MoE 还缺少的步骤

如果要把当前路径扩展成完整 MoE，需要额外实现：

1. GMM-1 输出拆分为 Gate / Up；
2. SwiGLU 激活；
3. GMM-2；
4. 根据路由元数据执行反向 AllToAllV；
5. 按原始 Token / Route Slot 恢复输出顺序；
6. 使用 `topk_weights` 做加权归并。

这些操作不在当前 `FUSE-008` 计时范围内。

## 8. 专家计算及通算融合机制

### 8.1 Gate / Up 权重合并

公共 Workload 中每个本地 Expert 的权重布局为：

```text
w_gate: [e, I, H]
w_up:   [e, I, H]
```

Adapter 在 Prepare 阶段拼接：

```python
weights = torch.cat((work.w_gate, work.w_up), dim=1)
```

得到：

```text
[e, 2I, H]
```

再转置：

```python
weights = weights.transpose(1, 2).contiguous()
```

得到原生 GMM 所需的：

```text
gmm_weight: [e, H, 2I]
```

一次 GroupedMatMul 就可以计算两个线性投影：

\[
G = X W_{gate}^{T}
\]

\[
U = X W_{up}^{T}
\]

等价地，将两个权重拼接后：

\[
Y_{gate\_up} = X [W_{gate}^{T}, W_{up}^{T}]
\]

### 8.2 权重量化

Prepare 阶段调用：

```python
self.weight, self.weight_scale = self.quantize(weights, 1)
```

量化参数为：

```text
dst_type  = float8_e4m3fn
axis      = 1
block_size = 32
```

这里的 axis=1 对应转置后权重的 K / Hidden 维度。

量化权重和 scale 会保存在 Backend 实例中，并在后续迭代中复用。它们不计入每轮 FUSE-008 的计时，但仍然占用设备显存。

### 8.3 原生 MXFP8 GroupedMatMul

原生 API 的 Routed Expert 计算公式为：

\[
gmm\_y =
gmm\_x\_scale
\times
gmm\_weight\_scale
\times
(permute\_out \ @ \ gmm\_weight)
\]

其中：

- `permute_out`：AllToAllV 后按本地 Expert 排列的激活；
- `gmm_weight`：当前 Rank 所有本地 Expert 的量化权重；
- `gmm_x_scale`：激活 MXFP8 scale；
- `gmm_weight_scale`：权重 MXFP8 scale；
- `gmm_y`：BF16 或 FP16 输出。

原生 GMM 根据通信计数和 Expert 分组信息处理每个 Expert 的 Token 区间。Adapter 不需要在 Python 层逐个 Expert 发起矩阵乘。

### 8.4 MX Scale 与量化粒度

当前 Adapter 显式设置：

```python
gmm_x_quant_mode=6
gmm_weight_quant_mode=6
gmm_x_scale_dtype=torch_npu.float8_e8m0fnu
gmm_weight_scale_dtype=torch_npu.float8_e8m0fnu
```

量化模式 `6` 表示 MX 量化。

量化格式：

| 项目 | 当前实现 |
| --- | --- |
| Activation 数据 | FP8 E4M3 |
| Weight 数据 | FP8 E4M3 |
| Activation Scale | FP8 E8M0 |
| Weight Scale | FP8 E8M0 |
| 量化分组粒度 | 32 个元素 |
| GMM 输出 | BF16 / FP16 |

`group_size` 没有由 Adapter 显式传入，最终分组解释由原生 API 根据默认值和输入 scale Shape 处理。不要把 `npu_dynamic_mx_quant(block_size=32)` 与原生 API 的 `group_size` 参数视为同一个接口字段。

### 8.5 通算融合的真实边界

当前实现中的融合边界是：

```text
Python Adapter:
    路由排序 / counts 统计 / counts 交换
    激活动态量化 / 按路由 gather
            │
            ▼
CANN 原生算子:
    AllToAllV
      -> Expert Permute
      -> Routed Expert GMM
```

因此，当前并不是所有准备工作都在 CANN Kernel 内完成：

- 激活动态量化在 Python Adapter 中调用 `npu_dynamic_mx_quant`；
- 路由排序、Token gather 和 counts 交换也在 Adapter 中；
- 真正的 Payload AllToAllV + Permute + GMM 由原生 API 执行；
- 权重布局转换和静态量化在计时前完成。

### 8.6 Shared Expert 并行能力

原生 API 还提供：

```python
mm_x
mm_weight
mm_x_scale
mm_weight_scale
mm_x_quant_mode
mm_weight_quant_mode
mm_y_dtype
```

用于可选的 Shared Expert MatMul。原生 API 文档描述该 MatMul 可与 Routed Expert AllToAllV + GMM 路径并行融合。

但当前 Adapter 不传入上述参数，Registry 也声明：

```json
"shared_expert": false
```

所以当前 Benchmark 不包含 Shared Expert MatMul，也不能据此评价 Routed Expert 与 Shared Expert 的并行收益。

## 9. 训练反向实现

### 9.1 原生 API 与 Adapter 的能力需要区分

原生 `npu_alltoallv_quant_gmm` 文档声明接口支持训练和推理场景。

但是，AscendEp 当前 Adapter 只声明：

```python
CAPABILITIES = ("quantized_fusion",)
```

它没有实现：

- 输入激活梯度；
- Expert 权重梯度；
- 反向 AllToAllV；
- 路由权重梯度；
- 完整 MoE 的反向传播。

### 9.2 当前 Benchmark 不测反向

L2 的 `_quantized_fusion` 只构建一个 forward `PreparedCase`：

```python
return PreparedCase(
    run=run,
    validate=lambda: backend.validate_quantized_fusion(work, run(None)),
    metadata={
        "operation": "quantized_fusion",
        "timing_includes": ["dispatch", "gmm1"],
        "correctness": ["fused_output"],
    },
)
```

因此，当前性能数据只代表前向量化 Dispatch + GMM-1，不代表训练 Step，也不代表原生 API 的反向性能。

如果要评估训练场景，需要额外确认原生算子是否提供匹配的 Autograd / backward 实现，并为激活、权重和路由分别建立梯度正确性检查与计时边界。

## 10. 通信量与显存消耗分析

### 10.1 符号定义

设：

- `T`：当前 Rank 的输入 Token 数；
- `K`：每个 Token 的 Top-K 路由数；
- `H`：Hidden Size；
- `I`：Intermediate Size；
- `P`：EP World Size；
- `e`：当前 Rank 的本地 Expert 数；
- `A`：当前 Rank 从所有 Rank 接收的路由 Token 数。

若每个 Token 都有 K 个有效路由：

\[
BSK = T \times K = \sum send\_counts
\]

\[
A = \sum recv\_counts
\]

整个 EP Group 内所有 Rank 的总发送路由数与总接收路由数相等。

### 10.2 激活 Payload 估算

FP8 E4M3 每个元素占 1 Byte，因此本 Rank 的激活数据逻辑 Payload 约为：

\[
Bytes_{activation} \approx BSK \times H
\]

E8M0 scale 每个量化分组约 1 Byte。按每 32 个元素一个 scale 估算：

\[
Bytes_{activation\_scale}
\approx BSK \times \lceil H/32 \rceil
\]

因此，忽略协议头、对齐和临时 Buffer 后：

\[
Bytes_{send}
\approx BSK \times (H+\lceil H/32 \rceil)
\]

这只是 Adapter 提供给原生通信算子的逻辑输入规模，不是实际链路 Trace 字节数。实际通信量还会受到内部布局、对齐、通信协议和实现临时区影响。

### 10.3 权重显存

当前 Rank 的 Routed Expert 权重为：

```text
gmm_weight: [e, H, 2I]
```

FP8 权重数据量约为：

\[
Bytes_{weight} \approx e \times H \times 2I
\]

MX Scale 逻辑 Shape 为：

```text
[e, ceil(H / 64), 2I, 2]
```

对应的 scale 数据量约为：

\[
Bytes_{weight\_scale}
\approx e \times \lceil H/32 \rceil \times 2I
\]

权重和 scale 在 Prepare 阶段生成并保留，后续 Benchmark 迭代复用。

### 10.4 输出显存

原生 API 输出：

```text
gmm_y: [A, 2I]
```

BF16 / FP16 均为 2 Bytes，因此：

\[
Bytes_{gmm\_output} = A \times 2I \times 2
\]

当前 Adapter 不要求返回 `permute_out`，也不启用 `mm_y`，因此不会在 Python 层保留这两个额外输出。

### 10.5 峰值显存的主要组成

当前实现至少涉及：

1. 原始 BF16 / FP16 Hidden States；
2. 动态量化后的 FP8 Activation；
3. E8M0 Activation Scale；
4. 按路由复制后的 FP8 Payload；
5. 按路由复制后的 Scale；
6. 本地 FP8 Expert Weights；
7. 本地 Expert Weight Scales；
8. 原生算子的 GMM 输出；
9. 原生通信和 GMM 内部 Workspace。

上述公式是逻辑 Tensor 的容量估算，不等于实际峰值显存。原生算子的内部 Workspace、通信 Buffer 和对齐开销需要通过设备侧内存统计或 Profiling 确认。

### 10.6 GMM 计算量口径

当前权重只包含 Gate 和 Up 两个投影，GMM 输出维度为 `2I`。

按一次乘加计 2 FLOPs：

\[
FLOPs_{GMM1}
= 2 \times A \times H \times 2I
= 4AHI
\]

如果统计完整 Expert MLP，还需要加上 SwiGLU 后的 Down Projection，完整计算量才是常见的：

\[
FLOPs_{MLP} \approx 6AHI
\]

因此，当前 FUSE-008 不能直接使用完整 Expert MLP 的 `6 × routes × H × I` 作为本算子的实际 GMM 计算量，否则会把未执行的 GMM-2 也计入分子。

## 11. 技术优势与限制

### 11.1 技术优势

1. **原生 AllToAllV + GMM 单入口**：避免在 Python 层将 Payload 通信和专家矩阵乘拆成两个独立执行步骤。
2. **动态变长通信**：通过 `send_counts` / `recv_counts` 描述不同 Rank、不同 Expert 的 Token 分布，不要求各 Expert Token 数相同。
3. **MXFP8 低精度数据传输**：Activation 和 Weight 使用 FP8 E4M3，scale 使用 E8M0，降低激活通信和权重存储的逻辑字节数。
4. **Expert 维度分组计算**：原生算子根据接收计数完成 Expert Permute，再执行本地 Routed Expert GMM。
5. **Gate / Up 合并**：将 Gate 和 Up 权重拼接为一个 `[e,H,2I]` 权重矩阵，一次 GMM 同时计算两个投影。
6. **权重量化复用**：静态权重准备在计时外完成，避免每轮重复量化权重。

### 11.2 当前实现限制

| 限制 | 说明 |
| --- | --- |
| 仅量化融合入口 | 只声明 `quantized_fusion`，没有独立 Dispatch / Combine |
| 不是完整 MoE | 不包含 SwiGLU、GMM-2、Combine 和 Top-K 加权归并 |
| 不测反向 | Adapter 没有 backward 能力 |
| 不含 Shared Expert | 没有传入 `mm_x` / `mm_weight` |
| 默认 AI CPU | 没有传 `comm_mode`，当前不能代表 CCU 路径 |
| 有放置约束 | Registry 要求 `contiguous_placement` |
| Shape 约束 | Hidden Size 必须能被 64 整除，本地 Expert 不超过 32，总 Expert 不超过 256 |
| MXFP8 数值契约 | 不能与 BF16 原生融合 Case 直接按数值误差或吞吐做无条件对比 |
| 依赖原生组件 | 需要匹配版本的 `torch_npu` 和 CANN 原生算子组件 |

### 11.3 运行时风险与注意事项

**1. Host 侧计数转换**

调用前执行：

```python
send.tolist()
receive.tolist()
```

这会将设备侧计数转为 Python 列表供原生 API 使用。若 `send` / `receive` 位于 NPU 上，转换可能触发设备到 Host 的同步。该开销发生在 `quantized_fusion` 调用内部，属于当前 Case 的计时路径。

**2. 计数交换仍然是独立通信**

当前 Adapter 先通过公共 `exchange` 完成 counts 交换，再调用原生 Payload AllToAllV + GMM。因此，当前 Case 不是完全没有 Python/框架层通信开销的纯原生 Kernel 测试。

**3. 全空输出 Rank 的同步约束**

原生 API 文档特别指出：如果某个 Rank 的 `gmm_y`、`mm_y`、`permute_out` 三个输出均为空 Tensor，需要显式调用 `torch.distributed.barrier()`，确保该 Rank 等待其他 Rank 完成通信和计算，否则可能导致 AllToAllV 阻塞。

当前 `backend.py` 没有显式执行该 Barrier。应结合 Workload 的路由生成规则确认是否可能出现某个 Rank 完全没有接收 Token 的情况；如果可能，需要在调用流程中补充符合原生 API 契约的同步处理。

**4. 不要把 API 融合等同于通信计算重叠**

原生 API 文档描述 Routed Expert 路径为先 AllToAllV、后 GroupedMatMul。真正明确支持并行融合的是可选 Shared Expert MatMul 路径。当前 Adapter 没有传 Shared Expert 输入，因此不能从该 Case 得出通信与 Routed GMM 已经重叠的结论。

## 12. 性能测试结果及待解决问题

### 12.1 当前测试层级

README 将该 Adapter 定义为：

```text
Level: L2
Benchmark Case: FUSE-008
Operation: quantized_fusion
```

它测量原生 MXFP8 量化通算融合路径，不是 L1 独立通信基线，也不是 L3 完整 MoE。

当前能力范围：

| 测试层级 | 当前支持情况 | 说明 |
| --- | --- | --- |
| L1 独立通信 | 不支持 | 没有独立 COMM Dispatch / Combine 入口 |
| L2 串行组合 | 不支持 | 不提供单独 Dispatch + GMM 的 Adapter 路径 |
| L2 原生融合 | 支持 FUSE-008 | MXFP8 Activation + Weight 的 AllToAllV + GMM |
| L3 完整 MoE | 不支持 | 没有 GMM-2、SwiGLU、Combine |
| L4 Router / Planner | 不支持 | 没有 Router、动态规划或去重逻辑 |

Registry 的 `capabilities` 只有 `quantized_fusion`，与上述边界一致。

### 12.2 计时边界

L2 Handler 为：

```python
def _quantized_fusion(request):
    backend, work = request.backend, request.work

    def run(_):
        with torch.profiler.record_function("ep_quantized_dispatch_gmm"):
            return backend.quantized_fusion(work)

    return PreparedCase(
        run=run,
        validate=lambda: backend.validate_quantized_fusion(work, run(None)),
        metadata={
            "operation": "quantized_fusion",
            "timing_includes": ["dispatch", "gmm1"],
            "correctness": ["fused_output"],
        },
    )
```

README 声明的计时契约：

- 计时块内执行一次原生 `npu_alltoallv_quant_gmm`；
- 激活动态量化、路由数据准备及必要布局转换属于本 Case 的运行路径；
- 权重拼接、权重布局转换和静态量化在计时外完成；
- 不包含 Top-K Router 的计算；
- 不包含 GMM-2、SwiGLU、Combine 和 Shared Expert MatMul。

因此，当前结果代表“运行时激活量化 + 路由准备 + counts 交换 + 原生 AllToAllV + Routed GMM-1”的组合开销，而不是单独的 AllToAllV Kernel latency。

### 12.3 正确性检查

正确性路径：

```text
原始 Hidden States
       │
       ├── MXFP8 量化
       │      └── CPU 解量化为 FP32
       │
       ├── 量化后的 Expert Weight
       │      └── CPU 解量化为 FP32
       │
       ▼
参考 AllToAll Dispatch
       │
       ▼
按 Expert 分段的 CPU FP32 MatMul
       │
       ▼
Expected GMM Output
       │
       └── 与原生 GMM Output 比较 Relative L2
```

`validate_quantized_fusion` 使用 `dequantize` 还原量化数据，再以参考 `CollectiveBackend("alltoall")` 构造 Expert 输入，最后逐 Expert 执行 CPU FP32 MatMul。

`common.validation.error` 计算：

\[
RelativeL2 =
\frac{\|Actual-Expected\|_2}
{\max(10^{-9},\|Expected\|_2)}
\]

当前阈值为：

```python
error(output, expected, 0.015)
```

也就是 Relative L2 不超过 1.5%。

Registry 中的数值契约为：

```text
activation_dtype = mxfp8_e4m3
weight_dtype     = mxfp8_e4m3
quantization     = blockwise
block_size       = 32
scale_format     = e8m0
reference        = fp32_dequantized_gmm
shared_expert    = false
```

这说明当前结果必须和相同 MXFP8 数值契约下的实现比较，不能直接将其与 BF16 融合 Case 的误差指标混为一谈。

### 12.4 运行方式

算子独立运行入口：

```bash
python -m operators.alltoallv_quant_gmm_cann.benchmark \
  --config operators/alltoallv_quant_gmm_cann/config.yaml
```

当前算子配置继承：

```yaml
extends: ../../configs/ep8_bf16.yaml
operators: [alltoallv_quant_gmm_cann]
```

所以默认配置是 EP8 + BF16 输出。Registry 声明的 EP 规模范围更大，但要验证 EP64 / EP128 / EP256，仍需要通过对应配置和设备环境实际执行，不能仅凭 Registry 声明视为已经完成测试。

### 12.5 当前源码能确认的测试情况

测试目录仅包含两个轻量入口：

```text
tests/
├── test_capabilities.py
└── test_correctness.py
```

它们分别调用公共的：

```python
check_capabilities("alltoallv_quant_gmm_cann")
check_correctness_entry("alltoallv_quant_gmm_cann")
```

算子 README 提供了历史结果归档链接，但当前源码页面没有给出本次运行的 P50 / P95 / P99、通信带宽或峰值显存实测数字。因此，本文不填写未经确认的性能数据。

### 12.6 待解决问题与建议

**P0：补充通信模式选择**

当前 Adapter 默认走 AI CPU 通信。建议将 `comm_mode` 暴露为 Backend 配置项，并分别测试 AI CPU 和 CCU：

- 单机 UB 域：比较 AI CPU / CCU；
- 跨机 UB 域：按原生 API 支持范围测试 AI CPU；
- 记录通信模式、拓扑和 CANN 版本，避免把不同路径混在同一结果中。

**P0：确认空输出 Rank 的同步**

检查路由生成是否可能出现某 Rank 的 `recv_counts` 全为 0。如果存在，需要按原生 API 文档增加同步保护，并补充多 Rank 边界测试。

**P0：修正或明确 FLOPs 统计口径**

README 的通用专家前向 FLOPs 公式为：

```text
6 × routes × H × I
```

但当前 FUSE-008 实际只计算 Gate + Up 的 GMM-1，没有执行 Down Projection。当前算子计算量应按：

```text
4 × received_routes × H × I
```

或直接按：

```text
2 × A × H × (2I)
```

统计。完整 MLP 的 `6 × routes × H × I` 不能直接用作当前 FUSE-008 的实际计算量。

**P1：量化前处理与原生 Kernel 分项 Profiling**

建议分别记录：

- Expert ID 排序；
- `bincount`；
- counts 元数据 AllToAll；
- 动态 MXFP8 激活量化；
- 路由 Token gather；
- Host `.tolist()`；
- 原生 AllToAllV；
- 原生 Expert Permute；
- 原生 GMM。

这样才能区分性能收益来自低精度 Payload、原生通信实现，还是 GMM Kernel。

**P1：增加同数值契约的串行基线**

建议增加 MXFP8 串行参考路径：

```text
MXFP8 Activation / Weight
    -> AllToAllV
    -> Expert Permute
    -> MXFP8 GMM
```

与原生融合路径使用完全一致的量化格式、Scale、Expert 分布和输出 dtype，比较端到端延迟，才能量化融合收益。

**P1：补充 Shared Expert 场景**

原生 API 支持 Shared Expert MatMul 输入。可增加一个独立变体，传入 `mm_x`、`mm_weight` 和对应 Scale，测试 Shared Expert MatMul 与 Routed Expert AllToAllV + GMM 的并行收益。该变体应与当前 `shared_expert=false` 的基线分开报告。

**P1：明确训练支持范围**

原生 API 文档声明支持训练和推理，但当前 Adapter 只测试 forward。后续若需要训练评估，应增加原生 Autograd / backward 能力验证、输入和权重梯度正确性，以及 backward 独立计时。

### 12.7 总结

`alltoallv_quant_gmm_cann` 的本质是一个 **MXFP8 低精度 Routed Expert 通信与 GMM-1 原生融合算子**。

它的关键实现路径为：

```text
Gate / Up 权重拼接
    -> 权重 MXFP8 量化（计时外）

Hidden States
    -> 动态 MXFP8 量化（计时内）
    -> 根据 Top-K Expert ID 复制和排序
    -> 交换 send_counts / recv_counts
    -> 原生 AllToAllV
    -> 本地 Expert Permute
    -> Routed Expert GroupedMatMul
    -> BF16 / FP16 GMM-1 输出
```

它适合回答的问题是：

> 在 MXFP8 Activation / Weight 条件下，将变长 AllToAllV、Expert Permute 和 Routed Expert GMM-1 放入 CANN 原生融合算子后，整体前向路径的性能和数值误差如何？

它不能单独回答：

- 纯 AllToAllV 通信性能；
- AllToAllV 与 GMM 的实际并行重叠率；
- 完整 MoE 前向性能；
- GMM-2 / SwiGLU / Combine 性能；
- Shared Expert 并行收益；
- 训练反向性能；
- CCU 通信性能（当前 Adapter 没有显式选择 CCU）。

因此，Benchmark 报告应将其明确标记为 L2 `FUSE-008` MXFP8 原生量化融合路径，并与 L1 通信基线、L2 串行组合基线和 L3 完整 MoE 性能分别呈现。

---

## 参考资料

1. [AscendEp 算子实现目录](https://github.com/Ronald1995/AscendEp/tree/main/ascend_ep/ep/04_scripts/operators/alltoallv_quant_gmm_cann)
2. [AscendEp Adapter backend.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoallv_quant_gmm_cann/backend.py)
3. [AscendEp 算子 README](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoallv_quant_gmm_cann/README.md)
4. [AscendEp L2 Fusion Handler](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/l2_fusion.py)
5. [Ascend op-plugin API 文档（固定 commit）](https://github.com/Ascend/op-plugin/blob/c83e36b808c4e053c9245f95c7bc45cfaae0000d/docs/zh/custom_APIs/torch_npu/torch_npu-npu_alltoallv_quant_gmm.md)
6. [Ascend op-plugin API 包装实现（固定 commit）](https://github.com/Ascend/op-plugin/blob/c83e36b808c4e053c9245f95c7bc45cfaae0000d/op_plugin/ops/opapi/AllToAllvQuantGmmNpuOpApi.cpp)
