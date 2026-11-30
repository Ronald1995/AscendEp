# AllGather HCCL

记录基于 `torch.distributed` 的 HCCL AllGather/ReduceScatter EP 实现，重点说明 Token 分发、专家输出回收、自动微分以及 Benchmark 测量边界。

源码入口：

- [算子目录 README](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/allgather_hccl/README.md)
- [Backend Adapter](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/allgather_hccl/backend.py)
- [Benchmark 入口](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/allgather_hccl/benchmark.py)
- [公共 Collective 实现](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/baselines/reference/collectives.py)
- [公共 Expert 实现](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/baselines/reference/experts.py)

## 1. 项目定位及源码地址

`allgather_hccl` 是一个基于 PyTorch Distributed 原生集合通信 API 的 EP 参考实现。它没有自行实现 HCCL 通信 Kernel，而是将 EP Dispatch/Combine 映射到：

- `torch.distributed.all_gather`
- `torch.distributed.reduce_scatter_tensor`

在 NPU 环境下，Process Group 使用 HCCL；CPU 环境下使用 Gloo 作为公共逻辑的功能性替代路径。

| 属性 | 当前实现 |
|---|---|
| Registry ID | `allgather_hccl` |
| 状态 | `integrated` |
| 上游来源 | [Ascend/pytorch](https://github.com/Ascend/pytorch) |
| Registry API | `torch.distributed.all_gather / reduce_scatter_tensor` |
| Traffic Model | `collective_allgather` |
| 主要实现 | `baselines/reference/collectives.py::CollectiveBackend` |
| Adapter | `operators/allgather_hccl/backend.py::AllGatherHCCLBackend` |

Adapter 本身非常薄：

```python
class AllGatherHCCLBackend(CollectiveBackend):
    CAPABILITIES = (
        "moe_forward", "moe_backward", "router_weight_grad",
        "expert_weight_grad", "dispatch", "combine", "router_layer",
        "recompute", "dynamic_shapes", "concurrent",
    )

def create(spec):
    return AllGatherHCCLBackend(spec, "allgather")
```

真正的算法位于公共 `CollectiveBackend` 中。`create()` 将模式指定为 `"allgather"`，从而使 `dispatch()` 和 `combine()` 走 AllGather 路径，而不是同一文件中提供的 AllToAll 路径。

## 2. 支持的硬件与网络拓扑

### 2.1 硬件与通信后端

Registry 声明支持 `npu` 和 `cpu`：

| 运行设备 | Process Group Backend | 用途 |
|---|---|---|
| Ascend NPU | HCCL | 实际目标通信路径 |
| CPU | Gloo | 公共逻辑和正确性验证的功能性替代 |

NPU 初始化路径在 `common/distributed.py::open_context()` 中：

1. 导入 `torch`、`torch.distributed` 和 `torch_npu`。
2. 检查 NPU 是否可用，并设置当前 Local Rank 对应的 NPU。
3. 调用 `dist.init_process_group("hccl", ...)`。
4. 将 `dist.group.WORLD` 作为 EP Process Group。

CPU 路径则使用 `dist.init_process_group("gloo", ...)`。Runner 会识别 CPU/Gloo 执行，并将其记录为功能性 fallback，不能把它的结果当作昇腾 HCCL 性能。

### 2.2 EP/TP 约束

当前公共执行上下文要求：

- `WORLD_SIZE = EP × TP`。
- 当前实现只适配 `TP=1`；`TP != 1` 会被明确标记为 `not_implemented`。
- 因此当前 HCCL Process Group 的所有成员构成 EP 通信组。
- 并发测试要求 NPU 且 `EP size >= 2`。

代码没有把 EP size 固定写死为 8；但算子自带的默认配置目前继承 EP8 配置。EP64/EP128 是否可运行、性能是否合理，仍需使用对应配置和实际硬件验证。

### 2.3 HCCL 算法与底层链路

当前 Adapter 只能确定调用了 PyTorch Distributed 的 AllGather/ReduceScatter API，以及运行时 Process Group 的 Backend 是 HCCL。

它没有显式指定或暴露 HCCL 内部选择的 Ring、Tree 或其他算法，也没有在 Adapter 中指定 UB、HCCS、RoCE、URMA 等具体传输机制。`CollectiveBackend.ACTUAL_ALGORITHM = None` 是有意保留的未知值，不能仅凭 `allgather_hccl` 这个名称推断底层通信算法或链路。

若要确定实际算法、链路和通信量，需要结合对应版本的 `torch_npu`/HCCL 实现、运行日志或设备 Profiling。

## 3. 接口与输入输出

### 3.1 Workload 输入

公共 `Workload` 的主要字段如下：

| 字段 | Shape | 含义 |
|---|---|---|
| `hidden_states` | `[T_r, H]` | 当前 Rank 的 Token Hidden States |
| `topk_ids` | `[T_r, K]` | 每个 Token 路由到的 Top-K Expert ID |
| `topk_weights` | `[T_r, K]` | 对应的 Router 权重 |
| `w_gate` | `[E_r, I, H]` | 当前 Rank 本地专家的 Gate 权重 |
| `w_up` | `[E_r, I, H]` | 当前 Rank 本地专家的 Up 权重 |
| `w_down` | `[E_r, H, I]` | 当前 Rank 本地专家的 Down 权重 |
| `local_experts` | `[E_r]` | 当前 Rank 持有的全局 Expert ID |
| `route` | 元数据 | Token 数、专家归属和路由信息 |

其中：

- `T_r`：Rank `r` 的 Token 数。
- `H`：Hidden Size。
- `I`：Expert Intermediate Size。
- `K`：Top-K。
- `E_r`：当前 Rank 持有的专家数量。

`route.placement[e]` 表示全局专家 `e` 由哪个 Rank 执行。各 Rank 根据该映射确定自己的 `local_experts`。

### 3.2 Dispatch 输出

`dispatch()` 返回 `DispatchResult`：

| 字段 | 含义 |
|---|---|
| `expert_input` | 按本地专家排列的输入 Token，Shape 为 `[R_r, H]` |
| `expert_token_counts` | 每个本地专家接收的 Token/Route 数量 |
| `routing_handle` | Combine 需要的反向路由元数据 |
| `layout` | 当前为 `local_expert_contiguous` |
| `expert_ids` | 每行输入对应的全局 Expert ID |
| `route_slots` | 每行输入对应的原始 Token/Top-K 位置 |

`R_r` 是当前 Rank 所有本地专家接收的 Route 总数。同一个 Token 如果路由到当前 Rank 上的多个专家，会在 `expert_input` 中出现多行。

### 3.3 Combine 输出

`combine()` 返回 `CombineResult`：

- `output`：当前 Rank 原始 Token 顺序下的 MoE 输出，Shape 为 `[T_r, H]`。
- `completion`：可选完成句柄；当前同步集合通信路径不依赖额外异步句柄。

完整 `moe_forward()` 返回的也是当前 Rank 的 `[T_r, H]` 输出。

## 4. 软件架构

### 4.1 调用关系

```text
operators/allgather_hccl/
├── README.md
├── backend.py
├── benchmark.py
├── config.yaml
└── tests/
    ├── test_capabilities.py
    └── test_correctness.py

benchmark.py
    │
    └── run_benchmark.single_operator("allgather_hccl")
            │
            ├── operators/registry.yaml
            │       └── create(spec)
            │             └── AllGatherHCCLBackend(spec, "allgather")
            │
            └── benchmarks/cases/
                    ├── l1_communication.py
                    ├── l2_fusion.py
                    ├── l3_moe.py
                    └── l4_router_planner.py
                            │
                            └── baselines/reference/collectives.py
                                    ├── allgather()
                                    ├── combine()
                                    └── moe_forward()
                                            │
                                            └── baselines/reference/experts.py
                                                    ├── gmm1()
                                                    ├── activate()
                                                    └── gmm2()
```

### 4.2 Adapter 与公共实现的职责

- `backend.py`：声明 Adapter 能力，并将通信模式设为 `allgather`。
- `collectives.py`：实现 AllGather Dispatch、ReduceScatter Combine、路由元数据和自定义 Autograd。
- `experts.py`：实现本地专家的 Grouped MatMul 和 SwiGLU。
- `benchmarks/cases/`：定义 L1-L4 每个 Case 的准备、计时和正确性检查。
- `common/runner.py`、`common/timer.py`：负责分布式运行、同步、计时和结果采集。

因此，算子目录中的 `benchmark.py` 只是统一 Benchmark Controller 的入口，不包含独立的性能测试循环。

### 4.3 测试入口

- `tests/test_capabilities.py` 调用公共 `check_capabilities("allgather_hccl")`。
- `tests/test_correctness.py` 调用公共 `check_correctness_entry("allgather_hccl")`。

这两个测试复用公共检查逻辑，不是另外实现一套 AllGather Kernel 测试。

## 5. 底层通信模型

### 5.1 Dispatch：AllGather 全量复制

假设 EP Group 有 `P` 个 Rank。每个 Rank 都将自己的 Token Hidden States 和 Routing IDs 发送给整个 EP Group：

```text
Rank 0: X0, IDs0 ─────┐
Rank 1: X1, IDs1 ─────┤
Rank 2: X2, IDs2 ─────┼── AllGather
...                   │
Rank P-1: XP, IDSP ───┘

每个 Rank 最终都获得：
    X_all   : [P, C, H]
    IDs_all : [P, C, K]
```

这与 AllToAllV 的本质区别是：

- AllToAllV：根据路由，只向目标专家所在 Rank 发送对应 Token。
- AllGather：所有 Rank 都取得所有 Rank 的 Token 数据，再由接收 Rank 本地筛选自己负责的专家。

因此，AllGather 并没有在通信层面直接把 Token 定向发送给目标专家，而是先全量复制，再做本地过滤。

### 5.2 Combine：ReduceScatter 聚合

每个 Rank 只计算自己负责的专家。专家输出被放回全局 Token/Route 槽位，形成一个包含所有源 Rank 位置的张量：

```text
Rank 0 的专家输出 ─┐
Rank 1 的专家输出 ─┤
Rank 2 的专家输出 ─┼── ReduceScatter(SUM)
...                │
Rank P-1 的专家输出┘

Rank r 获得属于自身 Token 的聚合结果。
```

ReduceScatter 同时完成：

1. 对所有 Rank 在相同槽位上的贡献执行 SUM。
2. 将聚合后的结果按源 Rank 切分。
3. 每个 Rank 只保留自己的 Token 输出区间。

### 5.3 API 与完成语义

代码中的实际调用为：

```python
dist.all_gather(buffers, value.contiguous(), group=ctx.ep_group)

dist.reduce_scatter_tensor(
    output,
    value.flatten(0, 1).contiguous(),
    group=ctx.ep_group,
)
```

NPU 上使用 HCCL Process Group。CPU/Gloo 路径由于 Gloo 不支持这里使用的 ReduceScatter List 形式，公共代码采用 `all_reduce` 后按 Rank 取切片进行功能性模拟。

当前 `CollectiveBackend.COMPLETION` 声明为 `remote_visible`：集合通信返回时，本 Rank 的输出 Buffer 已完成对应操作并可使用。这是本地完成语义，不代表已经测得底层链路上的实际 Wire Bytes。

## 6. Dispatch 数据流

Dispatch 的实现位于 `CollectiveBackend.allgather()`。

### 6.1 统一 Token 长度

不同 Rank 可以有不同的 Token 数量。代码先取：

\[
C = \max_{r \in [0,P)} T_r
\]

然后把每个 Rank 的输入补齐到相同长度：

- Hidden States 补零，得到 `[C, H]`。
- Routing IDs 补 `-1`，得到 `[C, K]`。

这样可以满足普通 AllGather 对各 Rank 输入 Tensor Shape 一致的要求。后续通过 `ID >= 0` 排除 Padding 行。

### 6.2 Gather Hidden States

```python
x = Gather.apply(
    functional.pad(work.hidden_states, (0, 0, 0, pad)),
    ctx,
)
```

`Gather.forward()` 最终调用 `gather_rows()`：

1. 为每个 Rank 创建一个接收 Buffer。
2. 调用 `dist.all_gather()`。
3. 将接收结果 `torch.stack()`。

得到：

\[
X_{\text{all}} \in \mathbb{R}^{P \times C \times H}
\]

这里使用 `Gather.apply()` 而不是直接调用 `gather_rows()`，是为了在 Autograd 中注册与 AllGather 对应的反向通信，具体见第 9 节。

### 6.3 Gather Routing IDs

Routing IDs 使用相同的 Padding 策略：

```python
ids = gather_rows(
    functional.pad(work.topk_ids, (0, 0, 0, pad), value=-1),
    ctx,
)
```

得到：

\[
IDs_{\text{all}} \in \mathbb{Z}^{P \times C \times K}
\]

ID 是离散路由元数据，不参与梯度计算，因此这里直接调用 `gather_rows()`，不需要 Autograd 包装。

### 6.4 筛选本 Rank 负责的专家

```python
ranks, tokens, routes = torch.where(ids >= 0)
experts = ids[ranks, tokens, routes]

owners = torch.tensor(work.route.placement, device=ids.device)[experts]
keep = owners == ctx.rank
```

其中：

- `ranks`：Token 的源 Rank。
- `tokens`：Token 在源 Rank 内的行号。
- `routes`：Token 的 Top-K 路由位置。
- `experts`：该 Route 对应的全局 Expert ID。
- `owners`：对应专家的目标 Rank。

每个 Rank 只保留 `owners == ctx.rank` 的 Route。也就是说，每个 Rank 虽然已经拿到所有 Rank 的 Hidden States 和 Routing IDs，但只处理自己持有的专家对应的输入。

### 6.5 按专家排序并构造计数

```python
order = experts.argsort(stable=True)
experts, ranks, tokens, routes = (
    v[order] for v in (experts, ranks, tokens, routes)
)

histogram = torch.bincount(
    experts, minlength=len(work.route.placement)
).tolist()

counts = tuple(histogram[e] for e in work.local_experts)
```

排序后，同一专家的输入连续排列，形成 `local_expert_contiguous` 布局。

`counts` 记录每个本地专家拥有多少 Route，后续 Grouped MatMul 依靠该信息区分不同专家的输入区间。

### 6.6 保存反向路由位置

```python
offsets = torch.tensor(
    [sum(work.route.tokens[:r]) for r in range(ctx.size)],
    device=ids.device,
)
slots = (offsets[ranks] + tokens) * k + routes
```

`slots` 将每个本地专家输入行映射回全局 Token/Top-K 位置。其计算过程是：

\[
slot = (offset_r + token_r) \times K + route
\]

其中：

\[
offset_r = \sum_{j < r} T_j
\]

随后保存：

```python
handle = (ranks, tokens, routes, capacity)
```

并返回：

```python
DispatchResult(
    x[ranks, tokens],
    counts,
    handle,
    "local_expert_contiguous",
    experts,
    slots,
)
```

Dispatch 最终完成了从全局 AllGather 布局到本地专家连续布局的转换。这里的排序、过滤和索引操作均属于 Dispatch 实现的一部分。

## 7. Combine 数据流

Combine 的实现位于 `CollectiveBackend.combine()`。

### 7.1 根据路由位置恢复输出槽位

每个 Rank 完成自己负责的专家计算，得到 `rows`，Shape 为 `[R_r, H]`。

代码根据 Dispatch 保存的 `(ranks, tokens, routes, capacity)` 重建槽位：

```python
slots = (ranks * capacity + tokens) * k + routes
```

随后创建全局输出暂存区：

```python
output = rows.new_zeros(
    (ctx.size * capacity * k, rows.shape[-1])
)
output = output.index_add(0, slots, rows)
```

`index_add()` 把本地专家输出放回各个源 Rank 的 Token/Route 位置。由于每个 Route 对应一个确定的全局专家，正常路由下该 Route 的专家输出由其 Owner Rank 提供。

### 7.2 ReduceScatter 聚合

将暂存区恢复为：

\[
[P, C \times K, H]
\]

然后执行：

```python
returned = Scatter.apply(
    output.reshape(ctx.size, capacity * k, -1),
    ctx,
)
```

`Scatter.forward()` 调用 `scatter_sum()`：

- NPU：使用 `dist.reduce_scatter_tensor(..., SUM)`。
- CPU：先 `all_reduce`，再取当前 Rank 对应的切片。

ReduceScatter 完成后，Rank `r` 获得属于自己 Token 区间的聚合结果，Shape 为 `[C × K, H]`。

### 7.3 去除 Padding 并应用 Router 权重

```python
returned = returned[:work.topk_ids.numel()]
```

截掉 Padding 对应的 Route 行，再通过 `finish_combine()`：

```python
output = (
    returned.reshape(len(work.hidden_states), k, returned.shape[-1])
    * work.topk_weights.unsqueeze(-1)
).sum(1)
```

数学形式为：

\[
y_t = \sum_{j=1}^{K} w_{t,j} \cdot o_{t,j}
\]

其中 `o_{t,j}` 是第 `t` 个 Token 的第 `j` 个专家输出，`w_{t,j}` 是对应的 Top-K Router Weight。

最终输出：

\[
Y_r \in \mathbb{R}^{T_r \times H}
\]

### 7.4 Combine 的关键特点

Combine 并不是简单地将专家输出拼接起来，而是：

1. 根据 Dispatch 保存的路由元数据恢复原始 Token/Route 位置。
2. 将各个专家 Owner Rank 的输出写入全局槽位。
3. 通过 ReduceScatter 对不同 Rank 的贡献求和。
4. 在源 Rank 上恢复 Token 顺序。
5. 应用 Top-K 权重，完成专家输出加权归并。

## 8. 专家计算及通算融合机制

### 8.1 专家计算结构

`moe_forward()` 的执行顺序为：

```text
Dispatch
   │
   ▼
GMM-1: Gate / Up
   │
   ▼
SwiGLU Activation
   │
   ▼
GMM-2: Down
   │
   ▼
Combine
```

公共实现位于 `baselines/reference/experts.py`。

### 8.2 GMM-1：Gate/Up

```python
weights = torch.cat((work.w_gate, work.w_up), dim=1)
gate_up = grouped_linear(
    rows, weights, counts, context
)
```

将 Gate 和 Up 权重拼接后，使用 Grouped Linear 对多个专家分组计算。

在 NPU 上，`grouped_linear()` 调用：

```python
torch_npu.npu_grouped_matmul(
    [rows],
    [weights],
    group_list=counts,
    group_list_type=1,
    split_item=3,
    group_type=group_type,
)[0]
```

这里的 `counts` 描述每个专家对应的连续 Token 数量。

CPU 路径则按 `counts` 将输入切分，再逐专家调用 `torch.nn.functional.linear()`。

### 8.3 SwiGLU

GMM-1 输出沿最后一维拆分为 Gate 和 Up：

```python
gate, up = gate_up.chunk(2, dim=-1)
output = torch.nn.functional.silu(
    gate.clamp(max=limit)
) * up.clamp(-limit, limit)
```

即：

\[
SwiGLU(x) = SiLU(Clamp(gate)) \times Clamp(up)
\]

### 8.4 GMM-2：Down Projection

```python
output = grouped_linear(
    activated,
    work.w_down,
    counts,
    context,
)
```

使用各专家的 Down 权重将 Intermediate Size 投影回 Hidden Size。

### 8.5 是否包含通算融合

当前 `allgather_hccl` 没有实现原生的 Dispatch+GMM 融合 Kernel，也没有实现 GMM+Combine 融合 Kernel。

L2 通过公共 Handler 构造串行组合基线：

- `FUSE-001`：Serial Dispatch + GMM-1。
- `FUSE-003`：Serial GMM-2 + Combine。

它们可以用来测量通信与专家计算组合后的耗时，但不代表该 Backend 实现了 Kernel 级融合。

此外，L3 的 `moe_forward()` 顺序执行 Dispatch、专家计算和 Combine，没有实现单请求内部的分块通信计算流水。

需要区分的是，代码支持 `concurrent`：通过独立 HCCL Process Group 和 NPU Stream 并发执行两个独立 MoE 请求。这是请求间并发，不等同于单个请求中的通信与计算重叠。

## 9. 训练反向实现

当前实现使用自定义 `torch.autograd.Function`，显式建立集合通信的反向路径。

### 9.1 Gather 的反向：ReduceScatter

```python
class Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, context):
        ctx.context = context
        return gather_rows(value, context)

    @staticmethod
    def backward(ctx, grad):
        return scatter_sum(grad, ctx.context), None
```

前向：

\[
X_r \xrightarrow{AllGather} [X_0, X_1, ..., X_{P-1}]
\]

反向：

\[
\frac{\partial L}{\partial X_r}
=
ReduceScatter\left(
\frac{\partial L}{\partial X_{\text{all}}}
\right)
\]

所有 Rank 对同一源 Rank 输入产生的梯度贡献通过 SUM 聚合，再返回源 Rank。

### 9.2 Scatter 的反向：AllGather

```python
class Scatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, context):
        ctx.context = context
        return scatter_sum(value, context)

    @staticmethod
    def backward(ctx, grad):
        return gather_rows(grad, ctx.context), None
```

前向 ReduceScatter 的伴随操作是 AllGather：

\[
ReduceScatter^{*} = AllGather
\]

因此 Combine 的反向会将源 Rank 的输出梯度重新分发给参与专家计算的 Rank。

### 9.3 专家计算反向

`NativeGroupedLinear.backward()` 显式计算：

- Dgrad：输入梯度。
- Wgrad：专家权重梯度。

NPU 路径仍然调用 `npu_grouped_matmul`，通过不同 `group_type` 分别执行输入梯度和权重梯度计算。

CPU 路径则按专家切分，使用普通矩阵乘法计算 Dgrad/Wgrad。

### 9.4 Router 与重计算

当前 Adapter 声明了：

- `moe_backward`
- `router_weight_grad`
- `expert_weight_grad`
- `router_layer`
- `recompute`

其中：

- L3 直接使用预先生成的 Routing Trace，训练反向覆盖输入、Top-K 权重以及专家权重梯度。
- L4 Router Case 会在 MoE 前执行公共 Router：线性投影、Top-K 选择和 Softmax，再验证 Router Weight Gradient。
- Recompute Case 使用 `torch.utils.checkpoint.checkpoint()` 重计算前向图。

## 10. 通信量与显存消耗分析

定义：

| 符号 | 含义 |
|---|---|
| `P` | EP Rank 数 |
| `C` | 所有 Rank 中最大的 Token 数 |
| `T_r` | Rank `r` 的真实 Token 数 |
| `H` | Hidden Size |
| `K` | Top-K |
| `b` | Hidden State 单元素字节数 |

### 10.1 Dispatch 的逻辑数据规模

Hidden States AllGather 后，每个 Rank 持有：

\[
P \times C \times H \times b
\]

Routing IDs AllGather 后，每个 Rank 持有：

\[
P \times C \times K \times sizeof(ID)
\]

其中 Routing IDs 也是真实通信内容，但当前 AllGather `payload_bytes` 模型主要按 Hidden Size 估算，没有把 ID 元数据字节计入该 Payload 数值。

### 10.2 AllGather 的通信量模型

`metrics/summary.py::traffic()` 对 `collective_allgather` 使用逻辑 Peer Copy 模型：

\[
PayloadBytes = P(P-1) \times C \times H \times b
\]

Padding 对应的额外逻辑数据量为：

\[
PaddingBytes =
(P \times C - \sum_r T_r)
\times (P-1) \times H \times b
\]

这里统计的是全 EP Group 的逻辑 Peer Copy 数量，不是 HCCL 实际 Wire Bytes。

另外，指标中的：

\[
LogicalBytes = \sum_r T_r \times K \times H \times b
\]

属于路由 Trace 口径的逻辑 Route 数据量，不应与 AllGather 的实际通信 Payload 混为一谈。

### 10.3 Combine 的暂存区规模

Combine 为所有源 Rank 的 Token/Route 创建暂存区：

\[
[P \times C \times K, H]
\]

每个 Rank 都需要构造该逻辑输出空间，再通过 ReduceScatter 取回本 Rank 对应的结果。

因此，Combine 的主要临时数据规模随：

\[
O(P \times C \times K \times H)
\]

增长。

### 10.4 显存与扩展性影响

AllGather 的主要代价是数据全量复制：

- 每个 Rank 都需要保存所有 Rank 的 Padding 后 Hidden States。
- 每个 Rank 都需要保存所有 Rank 的 Routing IDs。
- Combine 需要为所有源 Rank 的 Route 建立输出暂存区。
- Token 数不均衡时，所有 Rank 都按最大 Token 数 `C` 对齐，额外引入 Padding。

因此，EP 规模扩大时，单 Rank 的 Gather 数据规模和 Combine 暂存区都会随 `P` 增长。该设计实现简单，但在大 EP 场景下可能比按专家 Owner 定向传输的 AllToAllV 消耗更多通信和显存资源。

### 10.5 指标解释边界

当前 Benchmark 明确区分：

- `logical_payload_bytes`：逻辑数据模型。
- `remote_payload_bytes`：基于 Routing Trace 的远端 Route 扩展模型。
- `measured_wire_bytes`：实际链路计数器或 Profiling 采集的 Wire Bytes。
- `local_copy_bytes`：本地数据搬运量。

对于当前 Adapter，实际 Wire Bytes 没有被测量，不能用模型 Payload 直接声称达到了某个物理链路带宽。当前 AllGather 的 ID 元数据和 HCCL 协议开销也没有完整纳入上述 Hidden State Payload 公式。

## 11. 技术优势与限制

### 11.1 优势

1. **实现简单**：直接使用 PyTorch Distributed 标准集合通信接口，不需要额外维护自定义通信 Kernel。
2. **语义清晰**：AllGather 完成全量复制，ReduceScatter 完成聚合和结果分发，容易建立正确性参考。
3. **支持不等长 Token**：通过 Padding 和 `capacity` 统一输入 Shape，并通过 Routing ID 的 `-1` 标记去除无效行。
4. **支持动态 Shape**：公共实现根据运行时 Token 数和 EP Group 大小计算 Buffer Shape。
5. **支持完整 Autograd**：通过 Gather/Scatter 自定义 Function 实现反向集合通信。
6. **适合作为基线**：可以为其他 Dispatch/Combine Backend 提供相同 Workload 下的参考结果。

### 11.2 限制

1. **全量复制的扩展性代价**：每个 Rank 接收所有 Rank 的 Token 数据，通信量和显存占用随 EP 规模增长。
2. **Padding 开销**：所有 Rank 按最大 Token 数 `C` 补齐，Token 分布越不均衡，浪费越明显。
3. **额外本地处理**：需要执行 Routing ID 过滤、Expert ID 排序、Histogram、`index_add` 和输出重排。
4. **不支持原生异步 Dispatch/Combine**：当前 Adapter 未声明 `async_dispatch`/`async_combine`，也未提供该模式下的专用异步入口。
5. **不支持 Cached Dispatch**：没有声明 `cached_dispatch`。
6. **不支持量化、去重和动态规划路径**：没有相应 Adapter 能力。
7. **没有原生通算融合**：L2 只覆盖串行 Dispatch/GMM 和 GMM/Combine 基线。
8. **TP 尚未适配**：公共执行上下文明确限制 `TP=1`。
9. **底层算法不可见**：当前 Adapter 无法从 `torch.distributed` 调用结果确定 HCCL 实际算法和链路。
10. **版本没有固定 Commit**：Registry 中 `commit` 为 `null`，实际执行依赖环境中安装的 PyTorch/torch_npu/HCCL 版本。
11. **CPU 结果不能代表 NPU 性能**：Gloo 仅用于功能性验证，必须在结果中识别 fallback。

## 12. 性能测试结果及待解决问题

### 12.1 当前配置

算子配置：

从 `ascend_ep/ep/04_scripts/` 目录运行：

```bash
python -m operators.allgather_hccl.benchmark --config operators/allgather_hccl/config.yaml
```

[operators/allgather_hccl/config.yaml](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/allgather_hccl/config.yaml)

```yaml
extends: ../../configs/ep8_bf16.yaml
operators: [allgather_hccl]
```

当前默认继承 EP8 BF16 配置，主要参数为：

| 参数 | 默认值 |
|---|---:|
| EP Size | 8 |
| TP Size | 1 |
| Hidden Size | 7168 |
| Intermediate Size | 3072 |
| Expert 数量 | 24 |
| Top-K | 6 |
| dtype | BF16 |
| Tokens per Rank | 4096 |
| Routing | balanced |
| SwiGLU Limit | 10.0 |

这些是当前默认配置，不代表所有 EP 规模和 Token Shape 都已完成实机验证。

### 12.2 支持的测试用例

根据算子 README 和 Registry 能力声明，当前覆盖如下：

| 层级 | Case | 测试内容 | 说明 |
|---|---|---|---|
| L1 | COMM-001 | Dispatch | AllGather + 本地路由过滤 |
| L1 | COMM-003 | Combine | 输出恢复 + ReduceScatter |
| L1 | COMM-004 | Dispatch + Combine | 完整通信往返，不包含 GMM |
| L1 | COMM-007 | Training Tail Dispatch | 使用训练尾块 Workload 的 Dispatch |
| L1 | COMM-008 | High Throughput Dispatch | 大吞吐 Workload 的 Dispatch |
| L2 | FUSE-001 | Serial Dispatch + GMM-1 | 串行通信与计算组合 |
| L2 | FUSE-003 | Serial GMM-2 + Combine | 串行计算与通信组合 |
| L3 | MOE-001～009 | 完整 MoE | 前向、反向、重计算、负载不均衡、dtype、并发、多层和动态 Token |
| L4 | LAYER-001 | Router Forward | Router + MoE 前向 |
| L4 | LAYER-002 | Router Training | Router + MoE 前向反向 |
| L4 | LAYER-009 | Router Large Training | 大 Batch Router 训练 |
| 条件用例 | LAYER-007 | Real Trace Replay | 只有 `routing=real_trace_replay` 时适用；Case ID 为 LAYER-007，但归属层级被定义为 L3 |

L3 的主要用例含义：

- `MOE-001`：只测前向。
- `MOE-002`：只测反向，前向图在计时前构建。
- `MOE-003`：前向和反向放在同一个计时区间。
- `MOE-004`：Checkpoint/Recompute。
- `MOE-005`：不均衡路由。
- `MOE-006`：不同 dtype。
- `MOE-007`：两个独立 MoE 请求并发。
- `MOE-008`：两层 MoE。
- `MOE-009`：动态 Token 数。

### 12.3 当前不支持的测试用例

| 层级 | 不支持 Case | 原因 |
|---|---|---|
| L1 | COMM-002 | 未实现 Cached Dispatch |
| L1 | COMM-005/006 | 未实现 Async Dispatch/Combine |
| L1 | COMM-009 | 未实现 Quantized Dispatch |
| L1 | COMM-010 | 未实现 Deduplicated Dispatch |
| L1 | COMM-011 | 未实现 Combine + Add + RMSNorm |
| L1 | COMM-012 | 未实现 Planned Dispatch |
| L2 | FUSE-002/004 | 未实现原生 Dispatch-GMM/GMM-Combine 融合入口 |
| L2 | FUSE-005/006/007 | 未实现 Chunk Pipeline、Tile Schedule、Comm Resources 调优入口 |
| L2 | FUSE-008/009 | 未实现 Quantized Fusion 和 Fused Backward |
| L4 | LAYER-003～006、LAYER-008 | 未实现对应 Planner、冗余专家和训练去重能力 |

### 12.4 正确性验证

正确性检查复用公共 `common/validation.py`：

**Dispatch：**

- 检查本地专家 Token 数量。
- 检查 `expert_ids`。
- 检查 `route_slots` 是否与参考路由一致。
- 对照公共 AllToAll Reference，检查每个专家收到的输入行。

**Combine：**

- 使用预先构造的专家输出，检查恢复顺序、ReduceScatter 和 Top-K 加权结果。
- L1 Combine 的专家输出是测试构造值，不包含实际 GMM 计算。

**完整 MoE：**

- 检查前向输出。
- 检查输入梯度。
- 检查 Gate、Up、Down 专家权重梯度。
- Router Case 额外检查 Router Weight Gradient。

相对 L2 误差阈值由公共验证逻辑控制：

| dtype | 默认阈值 |
|---|---:|
| BF16 | 0.04 |
| FP16 | 0.012 |
| FP32/其他 | 2e-5 |

小规模用例使用 CPU FP32 Oracle；较大 Shape 使用公共 Collective Reference。性能结果应以正确性通过为前提。

### 12.5 计时边界

当前统一 Runner 的执行顺序为：

```text
Setup / Workload 构造
        │
        ▼
Correctness Validation
        │
        ▼
Barrier + Device Synchronize
        │
        ▼
Start Timer
        │
        ├── Backend Operation
        ├── Wait / Completion
        └── Device Synchronize
        │
        ▼
Stop Timer
```

对于同步 AllGather/ReduceScatter，集合通信本身会阻塞到本 Rank 操作完成。L1 Handler 的 `dispatch()`/`combine()` 也会调用 `wait_until_ready()`，因此测量的是结果可用时间，而不是单纯 Host 提交时间。

L1 的计时边界：

- COMM-001：计入 AllGather、路由过滤和本地布局整理。
- COMM-003：Dispatch 在 Setup 中完成；计时只包含 Combine。
- COMM-004：计入一次新的 Dispatch 和一次 Combine；不包含 GMM。
- COMM-007/008：复用 Dispatch 路径，但使用不同 Workload 条件。

### 12.6 当前性能结果的证据边界

当前 `allgather_hccl/README.md` 描述了测试能力和计时契约，但没有给出一组可直接作为该算子性能结论的最新实测数值。因此这里不填入未经确认的延迟、带宽或 EP 扩展效率。

结果解释时应重点区分：

- Rank Max Latency 与 Rank Avg Latency。
- P50/P95/P99 延迟。
- AllGather/ReduceScatter 的模型 Payload。
- 基于 Routing Trace 估算的远端数据量。
- 实际测得的 Wire Bytes。

当前 `measured_wire_bytes` 不可用，`physical_bandwidth_GBps` 和硬件带宽利用率也不能据此推算。模型带宽不能替代 HCCL 链路实测带宽。

### 12.7 后续建议

1. **补齐 EP64/EP128 实测**：分别使用对应 EP 配置，验证 AllGather 的通信和显存扩展趋势。
2. **对比 AllToAll HCCL**：在同一 Routing Trace、相同 Token 数、Hidden Size 和 Top-K 下比较 AllGather 与 AllToAllV。
3. **完善通信量统计**：将 Routing ID AllGather 的元数据字节纳入模型，并明确区分逻辑 Payload、远端 Route 模型和实际 Wire Bytes。
4. **补充 HCCL Profiling**：采集真实 HCCL 算法、链路和通信时间线，避免仅凭 API 名称推断底层行为。
5. **分析 Padding 与负载不均衡**：重点记录 `max(T_r)`、`sum(T_r)` 和 Padding Ratio。
6. **拆解本地开销**：单独观察 ID 过滤、Expert 排序、Histogram、`index_add` 和输出重排。
7. **验证并发收益**：将两个请求并发与两个请求串行进行对照，确认独立 HCCL Group 和 Stream 的收益。
8. **固定软件版本**：在结果中记录 PyTorch、torch_npu、CANN 和驱动版本；如需可复现对比，应进一步固定 Ascend/pytorch 对应 Commit。

---

## 总结

`allgather_hccl` 的核心实现可以概括为：

```text
Dispatch:
    Pad Hidden States / Routing IDs
        → AllGather Hidden States
        → AllGather Routing IDs
        → 按 Expert Owner 过滤
        → 按 Expert 排序
        → 生成本地 Expert Layout

Expert Compute:
    Grouped GMM-1
        → SwiGLU
        → Grouped GMM-2

Combine:
    根据 route_slots 恢复全局槽位
        → index_add
        → ReduceScatter(SUM)
        → 恢复本地 Token 顺序
        → Top-K 加权求和
```

它的优势是实现简单、支持动态 Token Shape、容易建立正确性参考，并且具备完整的前向和反向通信语义；主要代价是 AllGather 全量复制导致的通信和显存扩展开销。

从 Benchmark 角度看，它更适合作为标准集合通信的 EP Baseline，而不是高扩展性或通算融合实现。评价它时必须同时观察 AllGather/ReduceScatter 延迟、Padding 开销、EP 规模增长以及本地路由整理成本，不能只看单次集合通信 API 的耗时。
