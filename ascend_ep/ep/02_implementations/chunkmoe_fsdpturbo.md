# ChunkMoE FSDP-Turbo

本文按照 [`cann_mc2.md`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/02_implementations/cann_mc2.md) 的章节结构，梳理 AscendEp 中 `chunkmoe_fsdpturbo` 的接入方式、Chunk 调度、Dispatch / Combine、专家计算、反向传播和 Benchmark 边界。

> **核心结论**
>
> ChunkMoE 不是一个把 All-to-All 与 GMM 融合成单个硬件算子的实现。它是在 FSDP-Turbo 的 EP 路径上，将 Token 沿第 0 维切成多个 Chunk，以两个 Chunk 为一组提前异步发起 Dispatch，再逐块执行本地专家计算并异步发起 Combine。它通过 **分块控制临时工作集 + 异步 All-to-All 提供通信/计算重叠机会**，同时保留完整 MoE forward 的自动微分路径。

## 1. 项目定位及源码地址

### 1.1 项目定位

`chunkmoe_fsdpturbo` 是 AscendEp 中基于 FSDP-Turbo 的 ChunkMoE 完整专家前向实现。它测量的不是独立通信原语，而是包含以下阶段的 Chunk Pipeline：

1. 按 Token 切分输入；
2. 按路由结果对 Token 排序；
3. EP Rank 间 All-to-All Dispatch；
4. 本 Rank 专家分组计算；
5. 反向 All-to-All Combine；
6. 恢复原 Token 顺序，并按 Top-K 路由权重聚合。

因此它属于 **L2 原生融合（FUSE-005）** 和 **L3 完整 MoE** 能力，不属于 L1 独立通信测试。

### 1.2 AscendEp 侧源码

| 文件 | 作用 |
|---|---|
| `operators/vendor/ascendep/ep/chunkmoe_fsdpturbo/demo.py` | 最小适配入口，直接调用 FSDP-Turbo 的 `chunkmoe_experts_forward_fn` |
| `operators/chunkmoe_fsdpturbo/backend.py` | AscendEp Benchmark Backend；提供可配置 Chunk 数的 `chunk_forward` |
| `operators/chunkmoe_fsdpturbo/benchmark.py` | 通过共享 Benchmark Controller 启动单算子测试 |
| `operators/chunkmoe_fsdpturbo/config.yaml` | 继承 `ep8_bf16.yaml`，选择 `chunkmoe_fsdpturbo` |
| `operators/chunkmoe_fsdpturbo/README.md` | 能力、约束、计时边界和验证状态说明 |
| `operators/registry.yaml` | 算子能力和约束声明 |
| `benchmarks/cases/l2_fusion.py` | FUSE-005 的 Chunk Pipeline 测试入口 |
| `benchmarks/cases/l3_moe.py`、`benchmarks/cases/common.py` | 完整 MoE 前向、反向和梯度校验 |

### 1.3 依赖版本与源码核对范围

AscendEp 当前 `third_party/sources.yaml` 中的依赖声明为：

- FSDP-Turbo 仓库：`https://gitcode.com/Ascend/FSDPTurbo`
- 固定提交：`474a39a4f367fd740723238ebd3e4695f8c3f26c`
- 安装方式：`pip install -e .`
- Python 模块：`fsdp_turbo`

AscendEp vendored 的适配代码来自 `penn513/ascendep`，记录的提交为 `24ff84d3ab8c01e1e2071802465173e624e1f89d`。

**源码版本说明：** 本次能够直接逐行检查的 FSDP-Turbo 实现参考来自公开 GitHub 镜像 [`yeyeyeping/FSDPTurbo@be2cf66`](https://github.com/yeyeyeping/FSDPTurbo/tree/be2cf66a2dfe94287fc129a5cf6e1bdbe04408c7)。该镜像提交与 AscendEp manifest 固定的 GitCode 提交 `474a39a4` 不同。因此，下文对 ChunkMoE 内部算法的描述以该可检查镜像中的 `dispatcher_chunkmoe.py` 等实现为依据；不能将其表述为已经逐行核验了 `474a39a4`。正式复现实验时应再对固定提交做一次源码差异核对。

关键实现参考：

- [dispatcher_chunkmoe.py（GitHub 镜像参考）](https://github.com/yeyeyeping/FSDPTurbo/blob/be2cf66a2dfe94287fc129a5cf6e1bdbe04408c7/fsdp_turbo/distributed/expert_parallel/dispatcher_chunkmoe.py)
- [dispatcher.py](https://github.com/yeyeyeping/FSDPTurbo/blob/be2cf66a2dfe94287fc129a5cf6e1bdbe04408c7/fsdp_turbo/distributed/expert_parallel/dispatcher.py)
- [expert_parallel.py](https://github.com/yeyeyeping/FSDPTurbo/blob/be2cf66a2dfe94287fc129a5cf6e1bdbe04408c7/fsdp_turbo/distributed/expert_parallel/expert_parallel.py)
- [ops/moe.py](https://github.com/yeyeyeping/FSDPTurbo/blob/be2cf66a2dfe94287fc129a5cf6e1bdbe04408c7/fsdp_turbo/ops/moe.py)
- [fsdp_turbo_config.py](https://github.com/yeyeyeping/FSDPTurbo/blob/be2cf66a2dfe94287fc129a5cf6e1bdbe04408c7/fsdp_turbo/fsdp_turbo_config.py)

## 2. 支持的硬件与网络拓扑

### 2.1 Benchmark 声明的适用范围

AscendEp `operators/registry.yaml` 对该适配器声明的约束为：

| 项目 | 当前声明 |
|---|---|
| 设备 | NPU |
| 数据类型 | BF16 |
| EP Size | 2、8 |
| 全局专家数 | 24 |
| Top-K | 6 |
| Token 数 | 每个 Rank 等长 |
| 专家放置 | 连续（contiguous placement） |
| SwiGLU limit | 10 |
| 动态 Shape | 原生 resized workspace 生命周期尚未适配 |

这些是 **当前 Benchmark Adapter 的验证/调度约束**，不能据此推断 FSDP-Turbo 算法本身只能运行在 EP2/EP8 或只能处理 24 个专家。

### 2.2 通信拓扑

每个 EP Rank 持有一部分专家参数。输入 Token 根据 `top_k_index` 路由到对应专家所在 Rank：

```text
                 EP Group
       ┌────────────┬────────────┬────────────┐
       │   Rank 0   │   Rank 1   │   ...      │
       │ Local EPs  │ Local EPs  │ Local EPs  │
       └────────────┴────────────┴────────────┘
              ▲           ▲
              └── All-to-All ──┘
```

每个 Rank 先将自己的 Token 按全局专家 ID 排序，再通过 EP Group 的 All-to-All 把 Token 发送到目标专家所在 Rank。目标 Rank 完成本地专家计算后，通过反向 All-to-All 将结果返回原始 Token 所在 Rank。

在 AscendEp 的 Benchmark Backend 中，通信组使用 `ctx.ep_group`；vendored `demo.py` 的独立入口使用 `dist.group.WORLD`。两者都是 EP 通信组，但使用场景不同。

## 3. 接口与输入输出

### 3.1 FSDP-Turbo 原生入口

核心 API：

```python
chunkmoe_experts_forward_fn(
    hidden_states,
    top_k_index,
    top_k_weights,
    weights,
    num_global_experts,
    expert_ids_per_ep_rank,
    ep_group,
    fused=True,
    act_limit=...,
    ep_plan=EPPlanConfig(...),
)
```

主要参数含义：

| 参数 | 含义 |
|---|---|
| `hidden_states` | 当前 Rank 输入 Token，形状 `[T, H]` |
| `top_k_index` | 每个 Token 的 Top-K 全局专家 ID，形状 `[T, K]` |
| `top_k_weights` | Top-K 路由权重，形状 `[T, K]` |
| `weights` | 本 Rank 专家权重 `(gate_up_weights, down_weights)` |
| `num_global_experts` | 全局专家总数 |
| `expert_ids_per_ep_rank` | 全局专家 ID 到本 Rank Local Expert ID 的映射 |
| `ep_group` | Expert Parallel Process Group |
| `fused` | 是否优先使用设备侧融合算子 |
| `act_limit` | SwiGLU/clipped activation 的限制参数 |
| `ep_plan` | Chunk 数量、Chunk 大小、重计算等配置 |

### 3.2 权重布局

当前 AscendEp Backend 将 Gate 和 Up 权重沿输出维拼接：

```python
packed = torch.cat((work.w_gate, work.w_up), dim=1)
weights = (packed, work.w_down)
```

典型本地专家权重布局：

- `gate_up_weights`：`[E_local, 2I, H]`
- `down_weights`：`[E_local, H, I]`

其中：

- `E_local = num_global_experts / EP_size`
- `H` 为 hidden size
- `I` 为 FFN intermediate size

### 3.3 输出

最终输出：

```text
output: [T, H]
```

每个 Token 的 K 条专家分支结果已经乘以对应的 `top_k_weights`，并聚合回原 Token 位置。

### 3.4 Chunk 配置

`EPPlanConfig` 提供三个相关字段：

| 字段 | 作用 |
|---|---|
| `moe_num_chunks` | 固定 Chunk 数量；优先级高于 `moe_chunk_size` |
| `moe_chunk_size` | 按固定 Token 数量切 Chunk |
| `chunk_moe_recompute` | 是否对 Chunk Pipeline 使用 Gradient Checkpointing |

切分规则：

- `moe_num_chunks > 0`：`chunk_size = ceil(T / moe_num_chunks)`，固定 Chunk 数量。
- 否则若 `moe_chunk_size > 0`：根据 Chunk 大小计算 Chunk 数量；多 Rank 时通过 EP Group `all_reduce(MAX)` 对齐所有 Rank 的 Chunk 数量。
- 两者都为 0：退化为一个 Chunk。
- 两者同时大于 0：配置实现会告警，`moe_num_chunks` 生效，`moe_chunk_size` 被忽略。

固定 Chunk 数量模式要求所有 Rank 使用一致的配置；Token 数量不一致时，尾部可以产生空 Chunk，但每个 Rank 仍需按相同的 Chunk 序列参与通信。

## 4. 软件架构

### 4.1 AscendEp Benchmark 接入链路

```text
operators/chunkmoe_fsdpturbo/benchmark.py
                 │
                 ▼
       single_operator(...)
                 │
                 ▼
       ChunkBackend (backend.py)
          ├── initialize()
          │      └── 导入 vendored demo.py
          ├── prepare(work)
          │      └── 构造专家元数据和映射
          ├── chunk_forward(work, chunks)
          │      └── 构造 EPPlanConfig
          └── moe_forward(work) [继承]
                 └── demo.forward(...)
                           │
                           ▼
              chunkmoe_experts_forward_fn
                           │
                           ▼
               FSDP-Turbo ChunkMoE
```

### 4.2 两条调用路径的区别

**L2 FUSE-005 路径**

`ChunkBackend.chunk_forward(work, chunks)` 直接调用 `chunkmoe_experts_forward_fn`，并把 Benchmark variant 中的 Chunk 数量传入 `EPPlanConfig`。因此可以测试 2、4、8 个 Chunk。

**L3 完整 MoE 路径**

`AscendEPBackend.moe_forward(work)` 是继承的实现：每次拼接 Gate/Up 权重后调用 `demo.forward(...)`。当前 vendored `demo.py` 在 `forward()` 中固定设置 `moe_num_chunks=2`。因此，L3 路径使用的是固定 2-Chunk 配置，而不是 L2 的 2/4/8 参数扫描。

### 4.3 FSDP-Turbo 框架中的 Dispatcher 选择

FSDP-Turbo 的常规模块接入路径由 `expert_parallel.py` 中的 `get_experts_forward_fn()` 负责：

```text
EPPlanConfig(dispatcher="chunkmoe")
                 │
                 ▼
       get_experts_forward_fn()
                 │
                 ▼
       chunkmoe_experts_forward_fn
```

框架会把专家模块的 `forward` 替换为所选 Dispatcher 对应的 EP forward。

但 AscendEp 的 vendored `demo.py` 是直接 import 并调用 `chunkmoe_experts_forward_fn`，不是通过 `expert_parallelize_modules()` 安装专家模块 Hook 后再间接进入。因此，分析 Benchmark 的真实调用链时，应以 `backend.py -> demo.py -> chunkmoe_experts_forward_fn` 为准。

## 5. 底层通信模型

### 5.1 通信原语

ChunkMoE 使用 PyTorch Distributed 的：

```python
dist.all_to_all_single(
    output,
    inputs,
    output_split_sizes=...,
    input_split_sizes=...,
    group=ep_group,
    async_op=True,
)
```

这是一条基于 EP Process Group 的变长 All-to-All 路径：

- 每个 Rank 可以向不同目标 Rank 发送不同数量的 Token；
- 接收端也可以从不同源 Rank 接收不同数量的 Token；
- `input_split_sizes` 描述本 Rank 发往各 Rank 的行数；
- `output_split_sizes` 描述本 Rank 从各 Rank 接收的行数。

它不是 CANN MC2 的 AllToAllV + GMM 单算子融合，也不是一个独立的 DeepEP/SHMEM transport。通信仍通过 `torch.distributed.all_to_all_single` 发起，专家 GEMM 在通信后单独执行。

### 5.2 Chunk 通信元数据

函数 `batched_pre_dispatch_metadata()` 在正式 Dispatch 前，为所有 Chunk 一次性计算通信切分信息。

设：

- `C`：Chunk 数量；
- `P`：EP Size；
- `E`：全局专家数；
- `E_local = E / P`。

每个 Chunk 先计算本 Rank 发往各全局专家的 Token 数量：

```text
counts: [C, E]
```

然后在 EP Group 内执行一次 `all_gather_into_tensor`，获得所有 Rank 的路由计数：

```text
gathered: [P, C, E]
```

对当前 Rank 持有的专家范围进行切片，得到：

```text
local_counts: [C, P, E_local]
```

进一步计算：

- `input_splits`：当前 Rank 发往每个目标 Rank 的 Token 数；
- `output_splits`：当前 Rank 从每个源 Rank 接收的 Token 数；
- `tokens_per_rank`：各源 Rank 发来的本地专家 Token 数；
- `tokens_per_expert`：本 Rank 每个 Local Expert 最终收到的 Token 数。

实现把所有 Chunk 的发送/接收 split 组合后统一执行 `.cpu().tolist()`，而不是每个 Chunk 单独进行一次 Host 同步。源码注释明确指出该步骤使用一次 All-Gather 和一次阻塞 Host Transfer 处理所有 Chunk 的 splits。

### 5.3 异步 All-to-All 包装

`dispatcher_chunkmoe.py` 定义了两个自定义 Autograd Function：

- `_A2AStart`：启动异步 All-to-All，返回 Work Handle 和输出 Buffer。
- `_A2AEnd`：等待对应 Work 完成，并将通信输出交给后续计算。

其核心语义：

```text
_A2AStart.forward:
    发起 all_to_all_single(async_op=True)
    返回 work handle + output

_A2AEnd.forward:
    work.wait()
    返回 output
```

反向传播时：

```text
_A2AEnd.backward:
    对 grad_output 发起反向 All-to-All
    交换 input/output split sizes
    返回反向通信结果

_A2AStart.backward:
    等待仍未完成的异步通信
```

因此，通信的反向路径不是简单地把梯度原样传回，而是执行 split 方向相反的 All-to-All，把梯度送回原始 Token 所在 Rank。

当 `ep_group is None` 或 EP Group Size 为 1 时，通信包装会直接返回输入，不执行跨 Rank Collective。

## 6. Dispatch 数据流

### 6.1 输入切分

首先对 `hidden_states`、`top_k_index`、`top_k_weights` 沿 Token 维使用相同边界切分：

```text
hidden_states: [T, H]  -> C 个 Chunk
top_k_index:   [T, K]  -> C 个 Chunk
top_k_weights: [T, K]  -> C 个 Chunk
```

三类 Tensor 必须保持相同的 Token 切分边界，以保证每个 Chunk 的输入、路由 ID 和路由权重对应。

### 6.2 Dispatch 前排序

每个 Chunk 执行：

```python
local, inverse = permute(hs, indices.to(torch.int32), use_eager=not mode)
```

`permute` 根据专家 ID 对 Token 路由记录进行重排，使发往同一专家/Rank 的数据连续排列。

同时保存 `inverse`，供 Combine 阶段恢复原始 Token/Top-K 路由顺序。

### 6.3 按 Chunk 对异步发起 Dispatch

实现并不是对所有 Chunk 一次性串行执行，而是每两个 Chunk 进入一次 `forward_pair()`。

对一个 Chunk Pair，先循环启动两个 Chunk 的 Dispatch：

```text
Chunk 0: permute -> async All-to-All Dispatch
Chunk 1: permute -> async All-to-All Dispatch
```

两个 Dispatch 都已经提交后，才进入后续等待和专家计算阶段。

这一步是 Chunk Pipeline 的关键：后一个 Chunk 的 Dispatch 可以在前一个 Chunk 等待/计算期间继续推进。

### 6.4 接收端映射到 Local Expert

每个 Chunk 的 Dispatch 完成后，接收端根据 `tokens_per_rank` 构造 Local Expert ID：

```python
local_ids = torch.repeat_interleave(
    expert_ids_per_ep_rank,
    meta.tokens_per_rank.reshape(-1),
)
```

再执行：

```python
local, inverse = permute(received, local_ids, use_eager=not mode)
```

此时接收数据按本 Rank 的 Local Expert 重新排列，`tokens_per_expert` 提供每个专家对应的分组长度，供 Grouped MatMul 使用。

## 7. Combine 数据流

### 7.1 本地专家结果恢复到源 Rank 顺序

专家计算完成后，先使用本地 `inverse` 执行 `unpermute`：

```text
按 Local Expert 排列的结果
           │
           ▼
       unpermute
           │
           ▼
按源 Rank / 原 Dispatch 接收顺序排列
```

### 7.2 异步反向 All-to-All

然后对本地专家结果发起第二次异步 All-to-All：

```python
_A2AStart.apply(
    local,
    ep_group,
    meta.input_splits,
    meta.output_splits,
)
```

这里的 split 方向与 Dispatch 相反：

- Dispatch：发送端 `input_splits`，接收端 `output_splits`；
- Combine：发送端使用原来的 `output_splits`，接收端使用原来的 `input_splits`。

这样每个专家结果就会返回最初拥有对应 Token 的 Rank。

### 7.3 恢复 Token 顺序并聚合 Top-K

Combine 完成后，使用 Dispatch 阶段保存的 `inverse_indices` 恢复原始路由顺序：

```python
unpermute(
    returned,
    inverse_indices,
    top_k_weights,
    use_eager=not modes[offset],
)
```

这里传入 `top_k_weights`，将专家输出与对应路由权重结合，并聚合回原 Token 的输出布局。

最终每个 Chunk 产生 `[T_chunk, H]` 输出，所有 Chunk 按顺序拼接：

```python
result = torch.cat(outputs, dim=0)
```

因此，最终输出恢复为 `[T, H]`。

## 8. 专家计算及通算融合机制

### 8.1 专家计算流程

FSDP-Turbo 的 `experts_computation()` 对每个 Chunk 接收到的 Local Expert Token 执行两次 Grouped MatMul：

```text
Dispatch 后的 Token
        │
        ▼
按 Local Expert 分组
        │
        ▼
Grouped MatMul #1
    Gate + Up
        │
        ▼
SwiGLU / Clipped SwiGLU
        │
        ▼
Grouped MatMul #2
       Down
        │
        ▼
Local Expert 输出
```

可写为：

\[
G_e = X_e W_{gate,e}^{T}
\]

\[
U_e = X_e W_{up,e}^{T}
\]

\[
A_e = \operatorname{SwiGLU}(G_e,U_e)
\]

\[
Y_e = A_e W_{down,e}^{T}
\]

当前 AscendEp 适配器设置 `act_limit=10`，未传入自定义 `act_fn`，因此走 FSDP-Turbo 默认 SwiGLU/clipped SwiGLU 逻辑。

### 8.2 `fused=True` 的含义

`fused=True` 并不意味着通信和 GMM 已经融合成一个 AllToAllV-GMM 算子。

它表示 `permute`、`unpermute`、`grouped_matmul` 等操作优先选择当前设备的融合实现，而不是 eager 实现。

从调用关系看：

- 通信：`dist.all_to_all_single(async_op=True)`；
- 专家计算：`grouped_matmul()`；
- 激活：`apply_activation()`；
- Token 排序/恢复：`permute()` / `unpermute()`。

这些操作由 Chunk Pipeline 组织和调度，但仍是不同的执行步骤。

### 8.3 空 Chunk / 空接收数据的回退

源码中对融合模式增加了条件：

```python
mode = fused and hs.shape[0] > 0 and sum(meta.output_splits) > 0
```

如果当前 Chunk 为空，或者当前 Rank 没有收到该 Chunk 的 Token，就不使用融合模式，而走 eager 路径。

`experts_computation()` 也单独处理 `hidden_states.shape[0] == 0` 的情况，避免空 Tensor 进入不支持空输入的 Grouped MatMul 路径，并保留专家权重相关的零梯度计算图。

## 9. 训练反向实现

### 9.1 反向传播路径

ChunkMoE 是完整的 PyTorch Autograd 前向，而不是只有推理前向。

主要梯度路径：

| 对象 | 梯度路径 |
|---|---|
| `hidden_states` | 经过专家计算、反向 All-to-All、Dispatch 前后的排列恢复回传 |
| `top_k_weights` | 通过最终 `unpermute(..., probs=top_k_weights)` 路径回传 |
| `gate_up_weights` | 通过第一层 Grouped MatMul 和激活函数回传 |
| `down_weights` | 通过第二层 Grouped MatMul 回传 |
| `top_k_index` | 整数路由索引，不参与连续梯度计算 |

需要区分：这里的 `top_k_weights` 梯度是对已给定路由权重的梯度；该 Benchmark Adapter 并没有在 `demo.forward()` 内执行 Router 网络本身。因此不能把它理解成已经覆盖完整 Router Gate 参数的前向和反向。

### 9.2 通信反向

`_A2AEnd.backward()` 会针对梯度 Tensor 再发起一次 All-to-All，并交换原通信的输入/输出 split sizes。

这保证：

- 前向 Dispatch 把 Token 发到专家所在 Rank；
- 反向传播把对应梯度送回原始 Token Rank；
- 前向 Combine 把专家结果送回原始 Rank；
- 反向传播沿相反方向把梯度送回专家 Rank。

### 9.3 Chunk Recompute

当 `ep_plan.chunk_moe_recompute=True` 时，`forward_pair()` 会被包在：

```python
with set_checkpoint_early_stop(False):
    outputs.extend(
        checkpoint(
            forward_pair,
            *args,
            first,
            use_reentrant=False,
        )
    )
```

作用是用反向阶段重新执行前向计算，减少前向阶段需要保存的激活。

这里有一个重要的分布式约束：**所有 Rank 必须以一致的顺序重放相同的通信操作。**

源码注释说明，某些 Rank 上的空 Chunk 可能保存更少的 Tensor；如果 checkpoint 提前停止重放，可能导致不同 Rank 执行的 Collective 数量不一致。因此这里关闭 checkpoint 的 early-stop，要求完整重放整个 Pair。

当前 AscendEp 的 `demo.py` 和 `ChunkBackend.chunk_forward()` 都没有显式打开 `chunk_moe_recompute`，所以 Benchmark 默认测量的是不启用该重计算开关的路径。

## 10. 通信量与显存消耗分析

### 10.1 通信量

设一个 Chunk 中：

- `S_c`：当前 Rank 发往其他 Rank 的路由 Token 数；
- `R_c`：当前 Rank 从其他 Rank 接收的路由 Token 数；
- `H`：hidden size；
- `B`：每个元素字节数。

Dispatch 的本地发送量近似为：

\[
V_{dispatch,send}(c) = S_c \times H \times B
\]

Dispatch 接收量：

\[
V_{dispatch,recv}(c) = R_c \times H \times B
\]

Combine 的输入/输出行数与 Dispatch 方向相反，通信 Tensor 的 hidden 维度仍为 `H`。因此一个 Chunk 的主要数据面通信由一次 Dispatch 和一次 Combine 构成。

这里的 `S_c`、`R_c` 由实际路由计数决定，不能仅根据 EP Size 假设每个 Rank 完全均匀。

此外，每轮 Chunk Pipeline 还需要路由计数元数据 All-Gather。该元数据量远小于 hidden-state 数据面，但会带来 Collective 和 Host 同步开销。

### 10.2 显存工作集

普通整批 EP 的专家中间激活规模通常随本 Rank 接收的路由 Token 数增长。ChunkMoE 将这部分工作拆成多个 Chunk。

如果总输入 Token 数为 `T`、Chunk 数为 `C`：

\[
T_c \approx \lceil T/C \rceil
\]

由于实现每次处理两个 Chunk，单个 Pair 的工作集大致由两个 Chunk 的接收数据构成，而不是一次性处理整个 `T`。

专家计算中间激活主要包括：

- Gate/Up 的中间输出：约 `R_c × 2I`；
- 激活结果：约 `R_c × I`；
- Down 输出：约 `R_c × H`。

因此，增大 Chunk 数通常可以减小单次专家计算的临时工作集，但不会让所有显存占用按 `1/C` 等比例下降：模型权重、原始输入/输出、通信 Buffer、Autograd 保存的 Tensor 和分配器缓存仍然存在。

### 10.3 Chunk 数量与性能的权衡

- Chunk 较少：单块计算量大，调度开销较低，但临时激活工作集较大，通信/计算重叠窗口也较少。
- Chunk 较多：单块工作集变小，流水粒度更细；但元数据处理、Collective 提交、Python 调度和同步开销占比可能上升。
- 当前实现按两个 Chunk 一组调度，所以 Chunk 数增加不代表同时存在同样数量的在途 Chunk。

## 11. 技术优势与限制

### 11.1 技术优势

1. **控制专家激活工作集**：把整批 Token 的专家计算拆成小块，降低单次专家计算的临时激活规模。
2. **异步 Dispatch 提前提交**：同一 Pair 中先提交两个 Chunk 的 Dispatch，为后续通信与计算重叠创造条件。
3. **通信切分元数据批处理**：所有 Chunk 的专家计数一次 All-Gather，再统一转换成 Host split 列表，避免每块单独同步。
4. **支持变长 All-to-All**：每个 Chunk 使用独立的 send/recv split sizes，适应不同 Rank、不同专家的路由分布。
5. **保持 Autograd**：通过自定义通信 Autograd Function 实现反向 All-to-All，专家权重和路由权重均可参与梯度计算。
6. **可选重计算**：`chunk_moe_recompute` 可以进一步以计算换激活显存。

### 11.2 需要避免的误解

- `fused=True` 不等于通信与 GMM 被融合成一个底层算子。
- Chunk Pipeline 的异步提交为重叠创造机会，但源码没有显式创建独立通信 Stream 或 Event；实际硬件重叠程度仍需通过 NPU Profiler 验证。
- 每两个 Chunk 为一组，不是任意数量 Chunk 全部并发。
- `chunk_moe_recompute` 是可选配置；当前 AscendEp Benchmark 默认没有开启。
- 该路径不是独立 Dispatch/Combine API，不能直接替代 L1 的 All-to-All 基线测试。

### 11.3 当前适配限制

依据当前 AscendEp README、registry 和 Backend：

- 适配约束为 BF16、EP2/EP8、24 Experts、Top-6、等长 Token 和连续专家放置。
- 动态 Shape 对应的原生 resized workspace 生命周期尚未完成适配。
- 当前适配没有启用 `ep_balance_strategy`，不能把动态专家负载均衡能力算入本测试。
- 当前路径没有声明独立量化 Dispatch 能力。
- 没有独立的 L1 Dispatch/Combine 接口，也没有 L4 Router/Planner/Dedup 能力。
- 实际可用硬件范围还取决于 FSDP-Turbo 与 CANN / torch_npu 的版本组合；不能只根据 Python API 能导入就认定设备算子兼容。

### 11.4 重叠机制的验证重点

建议通过 Profiler 重点检查：

1. Chunk 0、Chunk 1 的 Dispatch 是否都在专家计算前提交；
2. Chunk 0 的专家计算期间，Chunk 1 的 Dispatch 是否仍在执行；
3. Chunk 0 的 Combine 是否能与 Chunk 1 的 Dispatch / 专家计算形成重叠；
4. `work.wait()` 是否形成明显同步气泡；
5. 不同 Chunk 数下，通信时间、GMM 时间和空闲时间如何变化；
6. NPU 融合 `permute` / `grouped_matmul` 与 eager fallback 是否混用；
7. Chunk 数增加后，元数据 All-Gather 和 Host split 转换的占比是否上升。

## 12. 性能测试结果及待解决问题

### 12.1 AscendEp Benchmark 覆盖

当前 `operators/chunkmoe_fsdpturbo/README.md` 声明：

- L2 原生融合：FUSE-005（Chunk Pipeline）；
- L3 完整 MoE：MOE-001..003、MOE-005、MOE-006、MOE-008；
- 不支持 L1 独立通信用例；
- 不支持动态 Shape、独立 Router/Planner/Dedup 等能力。

`common/case_spec.py` 中 FUSE-005 的 variants 为：

```text
chunks_2
chunks_4
chunks_8
```

`benchmarks/cases/l2_fusion.py::_chunk_pipeline()` 从 variant 中解析 Chunk 数量，并在计时区间内调用一次：

```python
backend.chunk_forward(work, chunks)
```

正确性校验通过 `validate_moe()` 在计时区间之外执行。因此 FUSE-005 测量的是完整 Chunk MoE **前向**，包含切分、路由排序、Dispatch、专家计算、Combine 和输出恢复，不包含 backward。

### 12.2 默认 Smoke Profile 与能力声明的区别

当前 `operators/smoke_profiles.yaml` 对 `chunkmoe_fsdpturbo` 选择的是：

```yaml
family: fsdpturbo
level: L2
case: FUSE-005
```

这表示默认 Smoke Profile 选择 L2 Chunk Pipeline；不代表默认 Smoke 一定同时运行所有 README 声明可执行的 L3 用例。

L3 的三个核心计时语义不同：

- MOE-001：只测前向；
- MOE-002：前向图在 setup 阶段构建，只测 backward；
- MOE-003：前向和 backward 在同一个计时区间内执行。

当前 L3 通过继承的 `AscendEPBackend.moe_forward()` 调用 vendored `demo.forward()`，而该入口固定 `moe_num_chunks=2`。因此 L3 不是 2/4/8 Chunk 扫描。

### 12.3 独立 Demo 的验证逻辑

vendored `demo.py` 的 `__main__` 分支会调用 `ep.runner.run()`。该独立 Runner 的设计包括：

- EP World Size：2 或 8；
- 全局专家：24；
- Top-K：6；
- dtype：BF16；
- 小规模用例：`(tokens, hidden, ffn) = (64, 512, 256)`；
- 大规模用例：`(4096, 7168, 3072)`；
- 小规模结果与独立 FP32 CPU Oracle 比较；
- 大规模结果与 HCCL All-to-All 基线比较；
- 校验输出、输入梯度、路由权重梯度和两组专家权重梯度；
- 相对 L2 误差阈值为 `0.035`。

需要注意：这是 vendored demo 自带的独立 Runner 路径；AscendEp 的 `benchmark.py` 使用共享 Benchmark Controller，不是简单执行 `demo.py` 的 `__main__`。

### 12.4 当前性能数据状态

算子 README 将其状态标记为 `historical_verified`，并记录了历史参考实现和 EP8 历史测试背景。该标记不等价于当前 AscendEp `main` 分支在当前机器上的重新验证结果。

本次检查的 `ep_benchmark_ep8.md` 没有找到 `chunkmoe_fsdpturbo` 对应的可引用性能数值，因此本文不填入未经确认的 p50/p95 或显存数据。应通过当前配置重新运行 FUSE-005 的 `chunks_2/4/8`，再根据实际 JSON 结果比较。

### 12.5 后续建议

1. **核对固定依赖提交**：对 `sources.yaml` 中的 FSDP-Turbo `474a39a4` 与本文检查的公开镜像实现做 diff，确认 `dispatcher_chunkmoe.py` 的核心调度逻辑一致。
2. **补充 Profiler 时间线**：明确 Dispatch、GMM、Combine 是否真正重叠，不仅依赖异步 API 的存在推断性能收益。
3. **补充 Chunk 显存曲线**：对比 2/4/8 Chunk 的峰值 allocated/reserved memory，区分激活、通信 Buffer 和缓存占用。
4. **补充不均衡路由测试**：当前 Benchmark 声明等长 Token、连续放置；应单独验证各 Rank Token 数不一致、专家负载偏斜、空 Chunk 和空接收 Rank。
5. **验证重计算开关**：增加 `chunk_moe_recompute=True` 的 forward/backward 数值、耗时和峰值显存对比，并确认多 Rank 重放 Collective 的顺序一致。
6. **明确动态 Shape 边界**：补齐 workspace 生命周期后，再决定是否开放动态 Token 数测试。
7. **区分 L2 与 L3 参数**：如果希望 L3 也扫描 2/4/8 Chunk，需要让 Backend 的 `moe_forward` 接受显式 Chunk 参数，而不是继续依赖 vendored `demo.forward()` 中固定的 2。

---

## 附录：一次 Chunk Pair 的执行时序

下面以两个 Chunk 为例。`A2A-D` 表示 Dispatch，`A2A-C` 表示 Combine。此图表示源码中的提交/等待顺序；通信与计算是否在设备上真实并行，仍需 Profiler 确认。

```text
Pair 内的实际提交/等待顺序：

阶段 1：准备并提交 Dispatch
  Chunk 0: permute -> async All-to-All Dispatch ───────────────┐
  Chunk 1: permute -> async All-to-All Dispatch ───────────┐   │
                                                          │   │
阶段 2：处理第一个 Chunk                                  │   │
  wait Dispatch(0) -> local permute -> GMM1 -> SwiGLU -> GMM2
                                                       -> async Combine(0)
                                                          │
阶段 3：处理第二个 Chunk                                  │
  wait Dispatch(1) -> local permute -> GMM1 -> SwiGLU -> GMM2
                                                       -> async Combine(1)
                                                          │
阶段 4：统一收尾                                         ▼
  wait Combine(0) + wait Combine(1)
          -> unpermute(0) + unpermute(1)
          -> 按 Chunk 顺序拼接输出

可能形成的重叠窗口：
  - Dispatch(1) 与 Chunk 0 的专家计算；
  - Combine(0) 与 Chunk 1 的 Dispatch 等待/专家计算。
实际重叠程度取决于 Process Group 后端和设备执行情况，需由 Profiler 确认。
```

**一句话总结：** ChunkMoE 的核心不是改变 MoE 的数学计算，而是改变 Dispatch → Expert Compute → Combine 的执行粒度和提交顺序；它以两块为一组推进异步 All-to-All 和专家计算，从而争取用后续 Chunk 的通信隐藏前一 Chunk 的计算等待，并降低单次专家计算的临时工作集。
