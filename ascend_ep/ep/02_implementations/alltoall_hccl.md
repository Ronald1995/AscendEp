# AllToAll HCCL

本文按照 [`cann_mc2.md`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/02_implementations/cann_mc2.md) 的章节结构，梳理 `alltoall_hccl` 在 Ascend EP Benchmark 中的实现原理。

> **核心结论**
>
> 当前 `alltoall_hccl` 并不是一个独立实现的 HCCL MoE Kernel，而是将 PyTorch `torch.distributed.all_to_all_single` 作为变长 All-to-All 通信原语，在 NPU 环境中通过 HCCL Process Group 执行。仓库中的算子 Adapter 很薄，核心 dispatch/combine 逻辑复用 `baselines/reference/collectives.py` 中的 `CollectiveBackend`；专家计算则复用 `baselines/reference/experts.py`。
>
> 因此，它更准确的定位是：**基于 PyTorch Distributed + HCCL 的通用 All-to-All EP 参考实现和 Benchmark Adapter**，而不是一个带有自定义通信 Kernel、HCCL 算法调优或通算融合能力的专用实现。

本文结论基于仓库 `main` 分支当前可见源码。注册表中 `alltoall_hccl.commit` 为 `null`，README 也说明使用运行环境中实际安装的 PyTorch/Ascend PyTorch 源码或二进制版本，因此具体运行时行为还取决于被测环境中的软件版本。

## 1. 项目定位及源码地址

### 1.1 项目定位

`alltoall_hccl` 是 Ascend EP Benchmark 中基于 PyTorch Distributed 的 All-to-All 实现，主要用于建立一个通用 EP Dispatch/Combine 基线，并进一步测试完整 MoE 前向、反向和并发执行。

它的实现分成三层：

1. **算子 Adapter**：声明 `alltoall_hccl` 的能力，并选择 `alltoall` 模式。
2. **通信与路由实现**：通过 `CollectiveBackend` 完成路由整理、变长 All-to-All、Expert 排序和反向路由。
3. **专家计算实现**：通过 `experts.py` 中的 Grouped Linear、SwiGLU 和 Grouped Linear 完成专家 FFN。

当前目录下没有单独实现 HCCL 通信 Kernel。真正的通信调用在共享参考实现中完成。

### 1.2 关键源码

| 文件 | 作用 |
|---|---|
| [`operators/alltoall_hccl/README.md`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoall_hccl/README.md) | 算子定位、能力矩阵、Benchmark contract |
| [`operators/alltoall_hccl/backend.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoall_hccl/backend.py) | `AllToAllHCCLBackend` Adapter，继承共享 `CollectiveBackend` |
| [`operators/alltoall_hccl/benchmark.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoall_hccl/benchmark.py) | 调用共享控制器 `single_operator("alltoall_hccl")` |
| [`operators/alltoall_hccl/config.yaml`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoall_hccl/config.yaml) | 继承 `ep8_bf16.yaml`，选择本算子 |
| [`baselines/reference/collectives.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/baselines/reference/collectives.py) | **核心实现**：All-to-All、路由打包、Dispatch、Combine、自定义通信 Autograd |
| [`baselines/reference/experts.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/baselines/reference/experts.py) | 专家 Grouped MatMul、SwiGLU 和专家计算反向 |
| [`common/distributed.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/common/distributed.py) | NPU/HCCL、CPU/Gloo Process Group 初始化 |
| [`common/workload.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/common/workload.py) | 构造 Hidden States、Top-K 路由、专家权重和梯度输入 |
| [`common/routing.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/common/routing.py) | 构造路由及专家归属 |
| [`common/validation.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/common/validation.py) | Dispatch 布局、MoE 输出和梯度正确性校验 |
| [`benchmarks/cases/l1_communication.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/l1_communication.py) | L1 Dispatch/Combine/Async 用例及计时边界 |
| [`benchmarks/cases/l2_fusion.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/l2_fusion.py) | L2 通信与 GMM 串行组合用例 |
| [`benchmarks/cases/l3_moe.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/l3_moe.py) | L3 完整 MoE 前向、反向和并发用例 |
| [`benchmarks/cases/l4_router_planner.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/l4_router_planner.py) | L4 Router、Planner 和训练级用例 |

### 1.3 Adapter 入口

`backend.py` 的核心逻辑只有：

```python
class AllToAllHCCLBackend(CollectiveBackend):
    CAPABILITIES = (
        "moe_forward", "moe_backward", "router_weight_grad",
        "expert_weight_grad", "dispatch", "combine", "router_layer",
        "recompute", "cached_dispatch", "async_dispatch", "async_combine",
        "dynamic_shapes", "concurrent",
    )

def create(spec):
    return AllToAllHCCLBackend(spec, "alltoall")
```

这里的 `"alltoall"` 决定 `CollectiveBackend.dispatch()` 走 `alltoall()` 分支，而不是同一个共享类中实现的 `allgather()` 分支。

## 2. 支持的硬件与网络拓扑

### 2.1 硬件和通信后端

| 运行设备 | Distributed Backend | 定位 |
|---|---|---|
| Ascend NPU | HCCL | 真实目标路径 |
| CPU | Gloo | 公共逻辑功能验证，不代表 Ascend/HCCL 性能 |

NPU 初始化路径位于 `common/distributed.py`：

1. 导入 `torch`、`torch.distributed` 和 `torch_npu`。
2. 检查 NPU 是否可用，并根据 `LOCAL_RANK` 设置当前 NPU。
3. 使用 `dist.init_process_group("hccl", ...)` 初始化进程组。
4. 将 `dist.group.WORLD` 作为当前 EP Group。

CPU 路径则使用 Gloo。Benchmark Runner 会检查实际 Process Group Backend：如果算子运行在 CPU/Gloo 上，会将其记录为 functional stand-in；如果 NPU 上的 Process Group 不是 HCCL，也会记录 fallback 原因，避免把非 HCCL 结果标记为 HCCL 性能。

### 2.2 EP/TP 约束

`open_context()` 明确要求：

- `WORLD_SIZE == EP_SIZE × TP_SIZE`。
- 当前实现要求 `TP_SIZE == 1`，否则返回 `not_implemented`。
- 因此当前通信组就是完整 EP World Group，不包含 TP 分片语义。

这意味着当前实现验证的是 **EP ranks 之间的 All-to-All**，而不是 EP×TP 混合分组、专家张量并行或多维并行通信。

### 2.3 默认配置

当前 `alltoall_hccl/config.yaml` 继承 `ep8_bf16.yaml`，默认配置来自 `base_benchmark.yaml`：

| 参数 | 默认值 |
|---|---:|
| Device | NPU |
| EP Size | 8 |
| TP Size | 1 |
| Expert 数量 | 24 |
| Top-K | 6 |
| Hidden Size | 7168 |
| Intermediate Size | 3072 |
| Dtype | BF16 |
| 每 Rank Token 数 | 4096 |
| SwiGLU Clamp Limit | 10.0 |

默认 Expert Placement 为连续均匀分布：EP8、24 个 Expert 时，每个 Rank 持有 3 个 Expert。实际路由时，代码并不硬编码这一分配，而是读取 `work.route.placement`，将 Expert ID 映射到目标 Rank。

### 2.4 网络拓扑边界

代码将 EP Group 交给 HCCL，由 PyTorch/HCCL 负责实际集合通信。`alltoall_hccl` 本身没有实现：

- 按机内/跨机拆分的分层 All-to-All；
- 显式 HCCS、RoCE、UB 或 URMA 选择；
- 自定义 Ring、Pairwise 或分层通信算法；
- 针对不同拓扑的通信调度。

因此，不能仅凭算子名称推断它采用了哪种 HCCL 算法或具体链路。实际通信算法在当前 Adapter 中被显式标记为 unknown。

## 3. 接口与输入输出

### 3.1 实际调用接口

注册表中声明的 API 为：

```python
torch.distributed.all_to_all_single
```

核心调用：

```python
ctx.dist.all_to_all_single(
    output,
    value.contiguous(),
    recv,
    send,
    group=ctx.ep_group,
)
```

PyTorch API 的参数顺序是：

```python
all_to_all_single(
    output,
    input,
    output_split_sizes,
    input_split_sizes,
    group,
    async_op,
)
```

所以这里：

- `send` 对应 `input_split_sizes`：当前 Rank 向每个目标 Rank 发送多少行。
- `recv` 对应 `output_split_sizes`：当前 Rank 从每个源 Rank 接收多少行。
- `output` 的第 0 维大小为 `sum(recv)`。
- `value` 按 Rank 顺序拼接，经过 All-to-All 后，接收数据也按源 Rank 拼接。

这是一个支持不等长 split 的 All-to-All 调用，不要求每个 Rank 向每个 Peer 发送相同数量的数据。API 语义参见 [PyTorch Distributed 文档](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.all_to_all_single)。

### 3.2 Workload 输入

`common/workload.py` 中的 `Workload` 包含：

| 字段 | 典型形状 | 含义 |
|---|---|---|
| `hidden_states` | `[T, H]` | 当前 Rank 的 Token Hidden States |
| `topk_ids` | `[T, K]` | 每个 Token 选择的 Expert ID |
| `topk_weights` | `[T, K]` | Top-K 路由权重 |
| `w_gate` | `[E_local, I, H]` | 本地 Expert 的 Gate 权重 |
| `w_up` | `[E_local, I, H]` | 本地 Expert 的 Up 权重 |
| `w_down` | `[E_local, H, I]` | 本地 Expert 的 Down 权重 |
| `grad_output` | `[T, H]` | 反向传播输入梯度 |
| `local_experts` | 长度为 `E_local` 的 ID 列表 | 当前 Rank 持有的全局 Expert ID |
| `route` | 路由描述对象 | Expert Placement、各 Rank Token 数量等 |

其中：

- `T`：当前 Rank Token 数量。
- `H`：Hidden Size。
- `I`：Intermediate Size。
- `K`：Top-K。
- `E_local`：当前 Rank 本地 Expert 数量。

### 3.3 Dispatch 输出

`dispatch()` 返回 `DispatchResult`：

| 字段 | 含义 |
|---|---|
| `expert_input` | 已发送到本 Rank、并按本地 Expert 排列的 Token Hidden States |
| `expert_token_counts` | 每个本地 Expert 对应的 Token 行数 |
| `routing_handle` | 后续 Combine 所需的逆路由信息 |
| `layout` | `local_expert_contiguous` |
| `expert_ids` | 每一行对应的全局 Expert ID |
| `route_slots` | 每一行对应的原始全局 Top-K 路由位置 |

`expert_input` 的形状为 `[sum(expert_token_counts), H]`。相同 Expert 的 Token 行连续排列，以便后续 Grouped MatMul 使用 `group_list`。

### 3.4 路由 Handle

`AllToAllHandle` 保存：

```python
@dataclass
class AllToAllHandle:
    send: list[int]
    recv: list[int]
    source_order: object
    expert_order: object
    expert_ids: object
    route_slots: object
    counts: tuple[int, ...]
```

Handle 的作用是把 Dispatch 的正向路由信息保留下来，供 Combine 反向恢复：

- `send` / `recv`：正向 All-to-All 的 split sizes。
- `source_order`：按目标 Rank 打包之前的原始路由顺序。
- `expert_order`：接收端按 Expert ID 排序所使用的索引。
- `expert_ids`：路由对应的 Expert ID。
- `route_slots`：原始 Token/Top-K 槽位。
- `counts`：每个本地 Expert 的 Token 数量。

## 4. 软件架构

### 4.1 调用链

```text
alltoall_hccl/benchmark.py
        |
        v
run_benchmark.single_operator("alltoall_hccl")
        |
        v
Operator Registry / Scheduler
        |
        v
AllToAllHCCLBackend.create(spec)
        |
        v
AllToAllHCCLBackend(spec, mode="alltoall")
        |
        v
baselines/reference/collectives.py
        |
        +-- dispatch / pack_routes / exchange
        |
        +-- expert_forward
        |       |
        |       +-- GMM-1
        |       +-- SwiGLU
        |       +-- GMM-2
        |
        +-- combine / exchange
```

### 4.2 职责拆分

- `AllToAllHCCLBackend`：声明能力、选择 All-to-All 模式。
- `CollectiveBackend`：实现路由打包、集合通信、Dispatch、Combine、完整 MoE 前向和并发执行。
- `experts.py`：实现专家 FFN 的计算和计算梯度。
- `common/distributed.py`：初始化 NPU/HCCL 或 CPU/Gloo。
- `benchmarks/cases`：决定每个 L1-L4 用例的输入准备、计时边界和正确性校验。
- `common/runner.py`：执行任务、收集时延、记录真实 API/Transport/Fallback 和流量模型。

### 4.3 能力声明的含义

Adapter 声明了 `dispatch`、`combine`、`cached_dispatch`、`async_dispatch`、`async_combine`、`moe_forward`、`concurrent` 等能力。

其中部分训练能力不是单独的自定义 Kernel：

- `moe_backward`、`router_weight_grad`、`expert_weight_grad` 由 `moe_forward` 构造的 Autograd Graph 提供。
- `cached_dispatch` 由 `dispatch(work, cached=...)` 复用路由 Handle。
- `async_dispatch` 和 `async_combine` 分别由 `issue_dispatch()` 和 `issue_combine()` 提供。
- `router_layer` 由公共 Workload/Case Handler 在调用 `moe_forward()` 前执行 Router 计算。
- `recompute` 由 L3 Case Handler 使用 PyTorch Checkpoint 构造，而不是一个独立 HCCL 算子。

## 5. 底层通信模型

### 5.1 变长 All-to-All

该实现采用经典的 EP Dispatch/Combine 通信模型：

```text
Source Rank
    |
    |  Top-K routes
    v
按目标 Expert Owner 分组
    |
    |  All-to-All
    v
Destination Rank
    |
    |  按本地 Expert 分组
    v
Expert FFN
    |
    |  Reverse All-to-All
    v
Source Rank
    |
    v
Top-K Weighted Sum
```

底层数据面使用 PyTorch Distributed 的 `all_to_all_single`。通过 `input_split_sizes` 和 `output_split_sizes` 描述各 Rank 之间不等长的数据量。NPU 进程组为 HCCL，CPU 验证进程组为 Gloo。

### 5.2 Dispatch 的三类交换

Dispatch 不只是一次 Hidden States All-to-All，而是分成三类数据交换：

1. **发送数量交换**：每个 Rank 先统计自己需要向各目标 Rank 发送多少条路由，然后交换计数，得到接收 split sizes。
2. **路由元数据交换**：交换每条路由对应的 Expert ID 和原始全局路由槽位。
3. **Hidden States 交换**：根据相同的 `send` / `recv`，将 Token Hidden States 发送到目标 Expert Rank。

因此，实际 Dispatch 包含路由准备、计数交换、元数据交换、数据交换和本地 Expert 排序。

### 5.3 HCCL 算法不可见

`CollectiveBackend` 明确设置：

```python
ACTUAL_ALGORITHM = None
```

原因是 PyTorch Distributed 接口没有向当前 Adapter 暴露 HCCL 实际选择的通信算法。Runner 可以记录：

- 实际调用 API：`torch.distributed.all_to_all_single`；
- 实际 Process Group Backend：例如 `hccl` 或 `gloo`；
- 是否发生 CPU/Gloo 或其他 Transport fallback。

但不能仅凭 `alltoall_hccl` 的名称就认定底层是 Ring、Pairwise、Direct 或某种分层 All-to-All。

### 5.4 同步与异步调用

同步路径：

```python
ctx.dist.all_to_all_single(
    output, value.contiguous(), recv, send, group=ctx.ep_group
)
```

异步路径：

```python
request = ctx.dist.all_to_all_single(
    output, source, recv, send,
    group=ctx.ep_group,
    async_op=True,
)
```

异步调用返回 Work Handle，完成时调用 `request.wait()`。PyTorch API 文档说明 `async_op=True` 会返回异步 Work Handle；当前实现通过 `wait()` 保证输出可用。

需要特别注意：**当前 async Dispatch 并不是所有路由阶段都异步**。`issue_dispatch()` 在返回前仍然同步执行 `pack_routes()`，其中包括计数交换和路由元数据交换；只有 Hidden States 数据交换使用 `async_op=True`。`issue_combine()` 也只将反向数据交换提交为异步操作，等待回调中再完成本地恢复和加权。

## 6. Dispatch 数据流

Dispatch 的核心入口为：

```python
def dispatch(self, workload, cached=None):
    return self.alltoall(workload, cached)
```

### 6.1 Step 1：展开 Top-K 路由

输入：

- `hidden_states`: `[T, H]`
- `topk_ids`: `[T, K]`

首先将 Top-K Expert ID 展开：

```python
ids = work.topk_ids.flatten()
k = work.topk_ids.shape[1]
```

展开后总路由数为 `T × K`。一个 Token 如果命中 K 个 Expert，就会产生 K 条路由记录。

### 6.2 Step 2：确定目标 Rank

```python
owner = torch.tensor(work.route.placement, device=ids.device)[ids]
order = owner.argsort(stable=True)
send_tensor = torch.bincount(owner, minlength=ctx.size)
```

`work.route.placement[expert_id]` 表示该 Expert 所属 Rank。

随后：

- `owner`：每条路由的目标 Rank。
- `order`：按目标 Rank 稳定排序后的路由索引。
- `send_tensor[d]`：当前 Rank 需要发往目标 Rank `d` 的路由条数。

这一步将原始的 Token/Top-K 路由转换成按目标 Rank 连续排列的发送布局。

### 6.3 Step 3：交换接收数量

```python
recv_tensor = exchange(
    send_tensor,
    [1] * ctx.size,
    [1] * ctx.size,
    ctx,
)
send, recv = send_tensor.tolist(), recv_tensor.tolist()
```

这里每个 Rank 向每个 Rank 发送一个计数值，因此计数交换本身使用等长 split。

交换完成后：

- `send[d]`：当前 Rank 发往 Rank `d` 的行数。
- `recv[s]`：当前 Rank 将从 Rank `s` 收到的行数。

后续数据交换使用这两个 split sizes。这样即使各 Rank Token 数不相同，或不同 Rank 路由到各目标 Expert 的数量不相同，也可以使用变长 All-to-All。

### 6.4 Step 4：构造并交换路由元数据

```python
global_slots = order + sum(work.route.tokens[:ctx.rank]) * k
metadata = torch.stack((ids[order], global_slots), dim=-1)
metadata = exchange(metadata, send, recv, ctx)
```

每条路由携带两个字段：

| 字段 | 含义 |
|---|---|
| `expert_id` | 该路由要执行的全局 Expert |
| `global_slot` | 原始 EP 全局 Token/Top-K 槽位 |

`global_slots` 将 Rank-local 路由索引转换为 EP 全局路由索引。其用途是让 Combine 能够把 Expert 输出准确放回原始 Token 的 Top-K 槽位。

### 6.5 Step 5：接收端按 Expert 排序

```python
expert_order = metadata[:, 0].argsort(stable=True)
expert_ids, slots = metadata[expert_order].unbind(1)
histogram = torch.bincount(
    expert_ids,
    minlength=len(work.route.placement),
).tolist()
counts = tuple(histogram[e] for e in work.local_experts)
```

接收端将路由按 Expert ID 稳定排序，得到：

- `expert_ids`：接收的每条路由属于哪个 Expert。
- `slots`：每条路由对应的原始全局槽位。
- `counts`：本 Rank 每个本地 Expert 收到多少条 Token。

这保证 Dispatch 输出是 `local_expert_contiguous` 布局，即同一个 Expert 的输入行连续存放。

### 6.6 Step 6：交换 Hidden States

```python
rows = Exchange.apply(
    work.hidden_states[cached.source_order // k],
    cached.send,
    cached.recv,
    ctx,
)
```

`source_order` 是展开后的路由索引。除以 K 得到对应的 Token 行号，因此一个 Token 的 Hidden States 会按照其 Top-K 路由被复制到相应 Expert 的目标 Rank。

`Exchange.apply()` 完成变长 All-to-All 后，调用：

```python
return DispatchResult(
    rows[handle.expert_order],
    handle.counts,
    handle,
    "local_expert_contiguous",
    handle.expert_ids,
    handle.route_slots,
)
```

接收端再按 `expert_order` 排列数据，最终得到每个本地 Expert 连续的输入 Token。

### 6.7 Dispatch 流程图

```text
topk_ids [T, K]
      |
      v
flatten -> [T*K]
      |
      v
expert_id -> owner_rank
      |
      v
按 owner_rank stable argsort
      |
      +----------------------------+
      |                            |
      v                            v
统计 send counts             构造 [expert_id, global_slot]
      |                            |
      v                            v
All-to-All 交换 counts       按 send/recv 交换 metadata
      |                            |
      +-------------+--------------+
                    |
                    v
            接收端按 expert_id 排序
                    |
                    v
              生成 local counts
                    |
                    v
          Hidden States 变长 All-to-All
                    |
                    v
         按 expert_order 整理输入行
                    |
                    v
      DispatchResult: [local routes, H]
```

### 6.8 Cached Dispatch

当 `dispatch(work, cached=handle)` 收到已有 Handle 时，代码不会再次调用 `pack_routes()`，因此跳过：

- Expert Owner 计算和路由排序；
- Send/Recv Count 交换；
- 路由元数据交换；
- Expert 排序和 counts 重建。

它直接复用已有 `send`、`recv`、`source_order` 和 `expert_order`，重新执行 Hidden States All-to-All。

这适合路由结构不变、只需要重新发送新的 Hidden States 的场景。它并不是无条件适用于任意新路由；调用方必须保证缓存 Handle 与当前 Workload 的路由布局匹配。

## 7. Combine 数据流

Combine 的目标是将各 Expert 的输出返回到原始 Token 所在 Rank，并按照 Top-K 权重完成加权求和。

输入：

- `rows`：本 Rank Expert 计算后的输出，按 Expert 分组。
- `routing_handle`：Dispatch 阶段保存的逆路由元数据。
- `topk_weights`：原始 Rank 上的 Top-K 路由权重。

### 7.1 Step 1：恢复接收端原始路由顺序

```python
ordered = rows[handle.expert_order.argsort()]
```

Dispatch 接收端为了计算 Expert FFN，将数据按 Expert ID 排序。Combine 之前需要使用 `expert_order.argsort()` 还原成 All-to-All 接收时的路由顺序。

### 7.2 Step 2：反向 All-to-All

```python
packed = Exchange.apply(
    ordered,
    handle.recv,
    handle.send,
    ctx,
)
```

这里交换 `recv` 和 `send`：

- Dispatch：发送 `send` 行，接收 `recv` 行。
- Combine：发送 `recv` 行，接收 `send` 行。

因此 Combine 复用了 Dispatch 的路由信息，不需要重新计算 Expert Owner，也不需要重新交换路由元数据。

### 7.3 Step 3：恢复源 Rank 的原始路由顺序

```python
returned = packed[handle.source_order.argsort()]
```

反向 All-to-All 返回的数据仍然按照目标 Rank/发送布局排列。通过 `source_order.argsort()`，恢复到原始展平 Top-K 路由顺序。

### 7.4 Step 4：Top-K 加权合并

```python
output = (
    returned.reshape(
        len(work.hidden_states),
        k,
        returned.shape[-1],
    )
    * work.topk_weights.unsqueeze(-1)
).sum(1)
```

数据被恢复为 `[T, K, H]`，与 `[T, K, 1]` 的 Top-K 权重相乘，再沿 Top-K 维度求和，得到 `[T, H]`。

### 7.5 Combine 流程图

```text
Expert Output Rows
        |
        v
按 expert_order.argsort() 恢复路由顺序
        |
        v
Reverse All-to-All
(output_split=send, input_split=recv)
        |
        v
按 source_order.argsort() 恢复原始 Top-K 顺序
        |
        v
reshape [T, K, H]
        |
        v
乘以 topk_weights [T, K, 1]
        |
        v
沿 K 维度 sum
        |
        v
最终输出 [T, H]
```

## 8. 专家计算及通算融合机制

### 8.1 专家计算流程

完整专家 FFN 在 `baselines/reference/experts.py` 中实现：

```text
Dispatch Output
      |
      v
GMM-1: Gate / Up
      |
      v
SwiGLU
      |
      v
GMM-2: Down
      |
      v
Expert Output
```

### 8.2 GMM-1

```python
weights = torch.cat((work.w_gate, work.w_up), dim=1)
return grouped_linear(rows, weights, counts, context)
```

将 Gate 和 Up 权重沿输出维拼接，在一次 Grouped Linear 中计算。输出形状为：

```text
[total_local_routes, 2 * intermediate_size]
```

NPU 路径调用：

```python
torch_npu.npu_grouped_matmul(
    [rows],
    [weights],
    group_list=counts,
    group_list_type=1,
    split_item=3,
    group_type=0,
)[0]
```

其中 `counts` 表示每个 Expert 对应的连续行数。

### 8.3 SwiGLU

```python
gate, up = gate_up.chunk(2, dim=-1)
output = silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)
```

将 GMM-1 输出切分成 Gate 和 Up 两部分，执行 Clamp、SiLU 和逐元素乘法。

### 8.4 GMM-2

```python
return grouped_linear(rows, work.w_down, counts, context)
```

使用每个本地 Expert 的 Down 权重，将 Intermediate Size 映射回 Hidden Size，输出形状为：

```text
[total_local_routes, hidden_size]
```

### 8.5 NPU 和 CPU 计算路径

| 设备 | 专家计算实现 |
|---|---|
| NPU | `torch_npu.npu_grouped_matmul` |
| CPU | 按 `counts` 切分行，再逐 Expert 调用 `torch.nn.functional.linear` |

CPU 路径用于功能验证，不代表 NPU Grouped MatMul 性能。

### 8.6 是否实现通算融合

当前实现的 `moe_forward()` 是：

```python
dispatched = self.dispatch(work)
rows = expert_forward(work, dispatched, self.context)
return self.combine(work, dispatched, rows).output
```

因此完整执行顺序是：

1. Dispatch；
2. GMM-1；
3. SwiGLU；
4. GMM-2；
5. Combine。

这些阶段在逻辑上组成一个 MoE 前向，但没有证据表明通信和 GMM 被融合到同一个自定义 Kernel 中。

L2 仅支持两个串行组合用例：

- `FUSE-001 serial_dispatch_gmm`：计时区间包含 Dispatch + GMM-1。
- `FUSE-003 serial_gmm_combine`：计时区间包含 GMM-2 + Combine。

它们用于衡量串行组合的性能，不是 Adapter 自己实现的原生融合入口。Adapter 没有声明 `dispatch_gmm`、`gmm_combine`、`chunk_pipeline`、`tile_schedule` 或 `comm_resources` 能力。

## 9. 训练反向实现

训练反向主要依赖 PyTorch Autograd 和两个自定义 Autograd Function：

1. `Exchange`：通信反向。
2. `NativeGroupedLinear`：专家 Grouped MatMul 反向。

### 9.1 Exchange 的反向通信

```python
class Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, send, recv, context):
        ctx.send, ctx.recv, ctx.context = send, recv, context
        return exchange(value, send, recv, context)

    @staticmethod
    def backward(ctx, gradient):
        return exchange(
            gradient,
            ctx.recv,
            ctx.send,
            ctx.context,
        ), None, None, None
```

正向 Dispatch 使用：

```text
send = source -> destination 的行数
recv = source 从其他 Rank 接收的行数
```

反向传播时，梯度需要返回原始数据所在 Rank，因此交换 `send` 和 `recv`：

```text
Forward:  source -> expert owner
Backward: expert owner -> source
```

这使得 Hidden States 的梯度能够沿着 Dispatch 的逆路由返回。

Combine 同样使用 `Exchange.apply()`，其反向会自动恢复到对应的正向通信方向。

### 9.2 Grouped Linear 的反向

NPU 路径通过 `NativeGroupedLinear.backward()` 分别计算：

- Dgrad：输入 Hidden States 的梯度。
- Wgrad：专家权重梯度。

核心调用仍然是 `npu_grouped_matmul`：

```python
dx = _native_matmul(
    gradient,
    weights,
    counts,
    group_type=0,
)

dw = _native_matmul(
    gradient.T,
    rows,
    counts,
    group_type=2,
)
```

两个梯度均按照每个 Expert 的 `counts` 进行分组计算。

CPU 路径则将输入和梯度按 Expert 行数切分，使用普通矩阵乘法完成对应梯度。

### 9.3 Router 梯度

普通 L3 MoE 路径使用预先生成的 `topk_ids` 和 `topk_weights`，主要验证专家计算和通信链路。

L4 Router Case 会先执行公共 Router：

```python
logits = hidden_states @ router_weight.T
values, ids = logits.topk(top_k)
weights = values.softmax(-1)
```

随后再进入 `moe_forward()`。这样可以将 Router Weight 的梯度纳入 Autograd Graph。

### 9.4 Recompute

`MOE-004` 使用 `torch.utils.checkpoint.checkpoint` 重新执行前向计算，测量带重计算的训练路径。它不是通信层额外提供的 Recompute Kernel。

## 10. 通信量与显存消耗分析

### 10.1 通信量模型

仓库将该算子的流量模型声明为：

```yaml
traffic_model: collective_alltoallv
```

设：

- `E`：EP Rank 数。
- `T_r`：Rank `r` 的 Token 数量。
- `K`：Top-K。
- `H`：Hidden Size。
- `b`：每个元素字节数。
- `C[r,d]`：Rank `r` 发往 Rank `d` 的路由条数。

总路由数：

\[
R_{\mathrm{logical}} = K \sum_{r=0}^{E-1} T_r
\]

逻辑数据量：

\[
B_{\mathrm{logical}} =
K \left(\sum_r T_r\right) H b
\]

远端路由条数：

\[
R_{\mathrm{remote}} =
\sum_r \sum_{d \ne r} C[r,d]
\]

单向远端 Payload：

\[
B_{\mathrm{remote}} =
R_{\mathrm{remote}} H b
\]

对于 Dispatch + Combine Round Trip，模型将两个方向计入：

\[
B_{\mathrm{roundtrip}} =
2 R_{\mathrm{remote}} H b
\]

这里的 `remote` 排除了本 Rank 本地 Expert 路由。它比单纯按 `T × K × H × b` 计算的逻辑数据量更接近跨 Rank 传输规模。

### 10.2 路由元数据

每条远端路由的元数据由两个 int64 字段组成：

- Expert ID；
- Global Route Slot。

因此每条远端路由对应约 16 Bytes 的路由元数据。另有每个有向 Rank Pair 的计数交换开销。

当前 Runner 对 `collective_alltoallv` 的元数据估算为：

\[
B_{\mathrm{metadata}}
\approx
16 R_{\mathrm{remote}} + 8 E(E-1)
\]

该值是 Benchmark 的路由 Trace 模型，不是 HCCL Profiler 实测的线缆字节数。

在当前模型中：

- `combine` 不重复交换路由元数据；
- `cached_dispatch` 不重复执行路由元数据准备；
- 普通 Dispatch 和 Dispatch+Combine 会计入 Dispatch 所需的路由元数据模型。

### 10.3 显存分配

Dispatch 至少涉及以下数据：

| Tensor/数据结构 | 规模 | 用途 |
|---|---|---|
| `ids` | `[T × K]` | 展平路由 |
| `owner` / `order` | `[T × K]` | 目标 Rank 和排序索引 |
| `metadata` | `[T × K, 2]` | Expert ID + Global Slot |
| `source` | `[T × K, H]` | 按路由复制后的 Hidden States |
| `output` | `[sum(recv), H]` | All-to-All 接收缓冲区 |
| `expert_order` | `[received_routes]` | 接收端 Expert 排序 |
| `route_slots` | `[received_routes]` | Combine 逆路由 |
| `counts` | `[E_local]` | 每个 Expert 的输入行数 |

其中 `source` 和 `output` 是主要数据 Payload 缓冲区；`metadata`、排序索引和 Handle 则是额外路由开销。

由于每个 Token 最多展开成 K 条路由，路由元数据和 Hidden States 临时缓冲区都随 `T × K` 增长。

专家计算还会分配 GMM-1 输出、SwiGLU 激活和 GMM-2 输出等中间 Tensor，但这些属于计算侧显存，不应与通信 Payload 混为一谈。

### 10.4 带宽统计口径

当前 Benchmark 将以下量分开记录：

- `logical_payload_bytes`：模型逻辑上需要处理的 Payload。
- `remote_payload_bytes`：按路由 Trace 估算的跨 Rank Payload。
- `measured_wire_bytes`：Profiler 或链路计数器测量的真实线缆字节。
- `local_copy_bytes`：本地重排、复制等数据移动。

当前 `alltoall_hccl` 的流量来自 `routing_trace_model`，没有采集 HCCL Link Counter，因此：

- 可以报告逻辑带宽和模型 Payload 带宽；
- 不能把模型 Payload 带宽称为 HCCL 物理链路带宽；
- `physical_bandwidth_GBps`、硬件带宽利用率和基于物理链路的效率保持 unavailable/null。

## 11. 技术优势与限制

### 11.1 技术优势

1. **实现简单、接口标准**：使用 PyTorch Distributed 标准集合通信 API，不需要额外实现 HCCL Kernel。
2. **支持变长路由**：通过 Send/Recv split sizes 支持不均匀 Token 数量和不均匀 Expert 路由。
3. **Dispatch/Combine 对称**：Handle 保存正向路由信息，Combine 通过交换 split sizes 和恢复排序实现逆向路由。
4. **支持 Autograd**：通信和专家计算分别提供自定义反向，能够覆盖完整 MoE 训练路径。
5. **支持 Cached Dispatch**：同一路由布局可以复用 Handle，减少重复路由准备。
6. **支持有限异步提交**：数据 Payload 交换支持 `async_op=True`，由 Work Handle 等待完成。
7. **支持双请求并发测试**：通过独立 HCCL Process Group 和 NPU Stream 执行两个 MoE 请求。

### 11.2 主要限制

| 限制 | 代码表现 | 影响 |
|---|---|---|
| 不是专用 HCCL Kernel | 复用 `CollectiveBackend`，调用 PyTorch Distributed | 不能代表经过深度优化的 HCCL EP 算子 |
| HCCL 算法不可见 | `ACTUAL_ALGORITHM = None` | 无法仅凭当前结果分析 Ring/Pairwise/分层算法 |
| 未固定上游版本 | Registry 中 `commit: null` | 结果依赖实际安装的 PyTorch/torch_npu/CANN/HCCL |
| TP 未适配 | `tp_size != 1` 时不支持 | 不能覆盖 EP+TP 混合并行 |
| Async 范围有限 | 路由打包和元数据交换仍同步 | 不能视为完整 Dispatch Pipeline 异步化 |
| 没有 Chunk Pipeline | 未实现 `chunk_forward` / `chunk_pipeline` | 无法测量分块 Dispatch/GMM/Combine 重叠 |
| 没有原生通算融合 | 未实现 `dispatch_gmm` / `gmm_combine` | L2 只能测串行组合 |
| 没有量化 Dispatch | 未实现 `quantized_dispatch` / `quantized_fusion` | 不覆盖量化通信 |
| 没有 Dedup/Planner | 未实现 `deduplicated_dispatch` / `planned_dispatch` | 不覆盖真实去重和动态专家规划 |
| 物理链路数据缺失 | 未采集 Link Counter | 不能计算真实 HCCL 物理带宽利用率 |

### 11.3 L4 Fixed Owner 的特别说明

README 将 `LAYER-003`、`LAYER-005` 和 `LAYER-006` 声明为该 Adapter 的 Fixed Owner Case。但这**不代表该 Adapter 实现了 Dynamic Planner 或 Rank/Server Dedup**。

这些 Case 会为 `alltoall_hccl` 生成 `fixed_owner` 变体，并使用较宽松的普通 MoE 正反向正确性契约。`l4_router_planner.py` 在 `fixed_owner` 分支会回退到普通 Router + MoE 路径，不会执行 Planner 的 `prepare_route()` / `run_training_step()`，也不会验证 Planner Stage。

因此，报告中不能将这些 Fixed Owner 结果解读为该实现具备真实 Planner 或 Dedup 能力。

### 11.4 正确性验证的边界

`validate_dispatch()` 会检查：

- 每个 Expert 的 Token 数量；
- Expert ID；
- Routing Handle；
- Route Slot；
- Dispatch 后的 Token 数据。

MoE 正确性会检查输出、输入梯度、Router 梯度和专家权重梯度，并按 dtype 选择误差阈值。

需要注意：大规模 Shape 的 `validate_moe()` 使用同一个 `CollectiveBackend("alltoall")` 构造目标 Shape 参考结果；小规模 Shape 才走独立 CPU FP32 Oracle。因此，大规模测试的数值校验并不是与另一个独立 HCCL EP 实现进行交叉验证。Dispatch 参考路径同样复用共享的 `CollectiveBackend`。这适合验证路由布局和计算链路一致性，但不能单独证明与第三方独立实现完全等价。

## 12. 性能测试结果及待解决问题

### 12.1 Benchmark 入口

```bash
python -m operators.alltoall_hccl.benchmark \
  --config operators/alltoall_hccl/config.yaml
```

`benchmark.py` 仅调用：

```python
single_operator("alltoall_hccl")
```

具体 Case 选择、准备、计时、校验和报告都由共享 Benchmark Controller 负责。

目录下的两个测试文件也只是公共测试入口：

- `tests/test_capabilities.py`：调用 `check_capabilities("alltoall_hccl")`。
- `tests/test_correctness.py`：调用 `check_correctness_entry("alltoall_hccl")`。

### 12.2 当前可运行的 Case

| 层级 | Case | 测量内容 | 说明 |
|---|---|---|---|
| L1 | COMM-001 | Dispatch | 路由准备、元数据和 Payload 通信 |
| L1 | COMM-002 | Cached Dispatch | 复用 Handle 后重新发送 Hidden States |
| L1 | COMM-003 | Combine | 预置 Expert 输出后的反向通信和加权 |
| L1 | COMM-004 | Dispatch + Combine | 完整通信往返，不包含 Expert GMM |
| L1 | COMM-005 | Async Dispatch | 路由准备后异步提交 Payload 并等待完成 |
| L1 | COMM-006 | Async Combine | 异步提交反向 Payload 并等待完成 |
| L1 | COMM-007 | Training Tail Dispatch | 使用训练尾部场景的 Dispatch |
| L1 | COMM-008 | High Throughput Dispatch | 大吞吐 Dispatch 场景 |
| L2 | FUSE-001 | Serial Dispatch + GMM-1 | Dispatch 和 GMM-1 串行组合 |
| L2 | FUSE-003 | Serial GMM-2 + Combine | GMM-2 和 Combine 串行组合 |
| L3 | MOE-001 | Forward | 完整 MoE 前向 |
| L3 | MOE-002 | Backward | 前向图在 Setup 阶段构造，只计时反向 |
| L3 | MOE-003 | Forward + Backward | 前向和反向在同一个计时区间 |
| L3 | MOE-004 | Recompute | 使用 Checkpoint 重计算 |
| L3 | MOE-005 | Imbalanced | 不均衡路由前向 |
| L3 | MOE-006 | Dtype | 配置 dtype 下的前向 |
| L3 | MOE-007 | Concurrent | 两个独立 MoE 请求并发 |
| L3 | MOE-008 | Multilayer | 两层 MoE 串联 |
| L3 | MOE-009 | Dynamic Tokens | 多种每 Rank Token 数量 |
| L4 | LAYER-001 | Router Forward | Router + MoE 前向 |
| L4 | LAYER-002 | Router Training | Router + MoE 前向和反向 |
| L4 | LAYER-009 | Router Large Training | 大 Batch Router 训练路径 |

条件用例：

| Case | 条件 | 实际含义 |
|---|---|---|
| LAYER-007 | `workload.routing=real_trace_replay` | 使用真实路由 Trace，按 L3 完整 MoE 边界测量 |
| LAYER-003 | `load_balance.enabled=true` | 本 Adapter 运行 Fixed Owner 普通 MoE 变体，不执行 Planner |
| LAYER-005 | `dedup.mode=rank` | 本 Adapter 运行 Fixed Owner 普通 MoE 变体，不执行 Rank Dedup |
| LAYER-006 | `dedup.mode=server` | 本 Adapter 运行 Fixed Owner 普通 MoE 变体，不执行 Server Dedup |

### 12.3 当前不能运行的 Case

- **L1**：COMM-009（Quantized Dispatch）、COMM-010（Deduplicated Dispatch）、COMM-011（Combine + Add + RMSNorm）、COMM-012（Planned Dispatch）。
- **L2**：FUSE-002（Native Dispatch-GMM）、FUSE-004（Native GMM-Combine）、FUSE-005（Chunk Pipeline）、FUSE-006（Tile Schedule）、FUSE-007（Communication Resources）、FUSE-008（Quantized Fusion）、FUSE-009（Fused Backward）。
- **L4**：LAYER-004（Redundant Experts）和 LAYER-008（Planner Training Steps）。

### 12.4 计时边界

共享 Timer 的基本边界是：

```text
Setup / Input Preparation
        |
Barrier + Device Synchronize
        |
        v
      START
        |
      run()
        |
      wait()
        |
      Device Synchronize
        |
      STOP
```

Setup、Barrier、同步准备和正确性校验不计入性能样本；实际操作及等待完成计入。

对 L1 Case，需要特别理解：

- `COMM-001` Dispatch 包含路由打包、Count/Metadata 交换和 Hidden States 交换。
- `COMM-002` Cached Dispatch 复用路由 Handle，不重复构造路由元数据。
- `COMM-003` Combine 的初始 Dispatch 和 Expert 输出准备在计时区间外，计时区间主要覆盖 Combine。
- `COMM-004` 计时区间包含新 Dispatch + Combine，但 Expert 输出是预先构造的，不包含 GMM。
- `COMM-005` Async Dispatch 仍在提交阶段同步完成路由打包和 Metadata 交换，只有 Payload 交换异步提交。
- `COMM-006` Async Combine 对反向 Payload 交换异步提交，并在 wait callback 中等待完成。

所以 L1 测量的是 EP Dispatch/Combine 的端到端操作边界，不是单独测量一个裸 `all_to_all_single` 调用的纯通信 Kernel 时间。

### 12.5 性能数据解读

当前实现的 L1 带宽数据由路由 Trace 模型生成：

- `logical_bytes`：所有逻辑路由对应的数据量。
- `remote_expanded_bytes`：排除本地路由后的远端 Payload 模型。
- `payload_bytes`：`collective_alltoallv` 对应的远端 Payload 模型。
- `metadata_bytes`：根据远端路由数和 Rank Pair 数估算的元数据开销。

当前没有真实 HCCL Link Counter，因此报告中的 Payload Bandwidth 不能直接等同于 HCCL 物理链路带宽。仓库源码也没有提供本次任务对应的实际运行 P50/P95/P99 数值，不能从实现代码推断具体性能结论。

### 12.6 后续值得补充的方向

1. **固定软件版本**：为 PyTorch、torch_npu、CANN/HCCL 记录明确版本或 Commit，提升复现性。
2. **补充真实通信证据**：采集 HCCL Profiler/Link Counter，区分模型 Payload Bandwidth 与物理链路带宽。
3. **拆分路由准备和数据通信**：单独测量 Count Exchange、Metadata Exchange、Payload All-to-All，分析路由准备开销。
4. **完善异步流水**：评估 Count/Metadata 阶段是否能异步提交或与其他计算重叠，而不只是 Payload 异步。
5. **增加 Chunk Pipeline**：支持分块 Dispatch、GMM 和 Combine，测量真实通算重叠。
6. **补充原生融合对照**：增加可验证的 Dispatch-GMM、GMM-Combine 融合实现，与当前串行组合基线对比。
7. **增强正确性独立性**：大 Shape 增加独立实现或独立参考结果，避免仅与同一 `CollectiveBackend` 比较。
8. **扩展并行语义**：在明确分组和数据布局后，再支持 TP>1 的 EP/TP 混合场景。

---

## 总结

`alltoall_hccl` 的本质是一个基于 PyTorch Distributed 的变长 All-to-All EP 参考实现：

- **通信**：使用 `torch.distributed.all_to_all_single`，由 NPU HCCL Process Group 执行。
- **Dispatch**：按 Expert Owner 分组，先交换 Count 和路由 Metadata，再交换 Hidden States，并在接收端按 Expert 排序。
- **Combine**：复用 Dispatch Handle，交换 Send/Recv Split Size，恢复原始 Token/Top-K 顺序并加权求和。
- **专家计算**：NPU 使用 `torch_npu.npu_grouped_matmul`，CPU 使用 PyTorch Linear 参考路径。
- **训练**：通过自定义 Exchange Autograd 和 Grouped Linear Autograd 支持通信梯度、输入梯度和专家权重梯度。
- **融合能力**：当前 L2 只提供串行 Dispatch/GMM/Combine 组合，不是原生通算融合。
- **性能证据**：当前带宽为 Routing Trace 模型，尚不能据此推导真实 HCCL 物理链路带宽或底层通信算法。

对于 EP 算子横向比较，它适合作为一个通用的 HCCL All-to-All 参考基线；若要评价 HCCL 通信算法本身或更高性能的融合 EP Kernel，还需要补充裸通信、异步流水、通算融合和真实链路计数器等独立测试。
