# DeepEP LueeLu

本文按照 [`cann_mc2.md`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/02_implementations/cann_mc2.md) 的章节结构，梳理 `deepep_lueelu` 的代码组织、ElasticBuffer 调用、Dispatch / Combine 数据流、训练反向以及 Benchmark 覆盖范围。

> **先给结论**：`deepep_lueelu` 不是一套独立实现的 Ascend C 通信 Kernel，也不是通信与 GMM 融合的 MoE Kernel。当前仓库中的 vendor adapter 只有一个很薄的 `demo.py`：它从 `deep_ep` 导入 `ElasticBuffer`，再复用 `deepep_ascend.demo.expanded_forward()` 完成 expanded-layout 的 MoE 执行。真正的通信实现位于独立安装的 `deep_ep` 原生扩展中；专家 FFN 则由复用的 Python/PyTorch 代码逐个 Expert 执行。

## 1. 项目定位及源码地址

### 1.1 项目定位

`deepep_lueelu` 是 Ascend EP Benchmark 中的一个 DeepEP 通信后端适配项，注册的原生 API 为：

```python
deep_ep.ElasticBuffer  # Mesh+Clos
```

它的主要目标是测试基于 DeepEP `ElasticBuffer` 的 EP Dispatch / Combine 能力，并将这套通信能力接入完整的 MoE Expert FFN 前向和反向。

与 `deepep_ascend` 的主要区别在于 Buffer 类型：

| 算子 | Buffer API | 作用 |
|---|---|---|
| `deepep_ascend` | `deep_ep.EPBuffer` | 通过 EPBuffer 执行 expanded dispatch / combine |
| `deepep_lueelu` | `deep_ep.ElasticBuffer` | 通过 ElasticBuffer 执行相同的 expanded dispatch / combine |
| `deepep_direct_lueelu` | `deep_ep.backends.direct.api.ElasticBuffer` | 使用 direct backend，并要求显式选择 MTE 或 UDMA transport |

因此，`deepep_lueelu` 与 `deepep_ascend` 共用上层计算和 autograd 逻辑，主要比较不同 Buffer / 通信后端的执行表现。

### 1.2 关键源码

需要区分两组独立的版本 pin：

| 代码 | 来源 / 版本 | 作用 |
|---|---|---|
| AscendEP adapter | `penn513/ascendep`，commit `24ff84d3ab8c01e1e2071802465173e624e1f89d` | 提供 `ep/deepep_lueelu/demo.py`、`ep/deepep_ascend/demo.py` 和共享 runner |
| DeepEP 原生依赖 | `Ronald1995/DeepEP`，GitCode commit `83252a54d2363734a706a7dd8368bebc3094af5a` | 提供 `deep_ep` / `deep_ep_experimental` Python 模块及原生扩展 |

关键文件：

- [deepep_lueelu/demo.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/deepep_lueelu/demo.py)
- [deepep_ascend/demo.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/deepep_ascend/demo.py)
- [ep/runner.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/runner.py)
- [operators/deepep_lueelu/backend.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/deepep_lueelu/backend.py)
- [operators/expanded_deepep.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/expanded_deepep.py)
- [operators/registry.yaml](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/registry.yaml)
- [dependencies/manifest.yaml](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/third_party/sources.yaml)

**源码边界说明**：`vendor/ascendep/ep/deepep_lueelu/` 当前只有 `demo.py`，没有 Buffer 的 C++、Ascend C Kernel 或 transport 实现。因此，本文对 ElasticBuffer 内部通信算法只描述仓库能够证明的接口行为；Mesh+Clos 的具体建链、数据面 Kernel、通知协议和资源布局，需要继续检查上述 DeepEP 依赖 commit，不能仅凭 adapter 推断。

## 2. 支持的硬件与网络拓扑

### 2.1 硬件与数据类型

当前 `registry.yaml` 对 `deepep_lueelu` 声明的约束：

| 项目 | 声明 |
|---|---|
| Device | NPU |
| Dtype | BF16 |
| EP Size | 2、4、8、16、32、64、128、256、512 |
| 最大 Token 约束 | `max_tokens=16384` |
| Token 分布 | `equal_tokens` |
| Expert 放置 | `contiguous_placement` |
| SwiGLU 限幅 | 10 |
| Dynamic Shapes | 未适配，原生 resized workspace lifecycle 待完成 |

这些是 Benchmark 注册表中的能力和约束声明，不应直接等价为所有 EP Size 都已在当前机器上实测通过。

### 2.2 网络拓扑

算子 README 将该实现标记为：

```text
Mesh+Clos ElasticBuffer HT
```

这里可以确认的是：该 adapter 使用 DeepEP 原生 `ElasticBuffer`，并将其归类为 Mesh+Clos 的 HT 路径。

当前 adapter 没有暴露 Mesh 内部和 Clos 跨域之间的具体路由选择，也没有在 Python 层实现通信拓扑算法。拓扑建链和实际传输由 `deep_ep.ElasticBuffer` 原生实现负责。

### 2.3 Process Group

独立 demo 中：

```python
dist.init_process_group("hccl")
buffer = ElasticBuffer(
    dist.group.WORLD,
    ...
)
```

统一 Benchmark 中则使用：

```python
self.context.ep_group
```

将 EP ProcessGroup 传给 ElasticBuffer。

因此，HCCL ProcessGroup 在这里首先承担 EP rank / group 的组织和初始化入口。**不能仅凭 `dist.init_process_group("hccl")` 就认定 ElasticBuffer 的实际 payload 一定通过 HCCL AllToAll 实现**；payload transport 被封装在原生 ElasticBuffer 内部。

### 2.4 独立 Demo 的实际规模限制

vendor 中的 `ep/runner.py` 有显式限制：

```python
assert world in (2, 8) and torch.npu.device_count() == world
```

因此要区分：

- Registry 声明的 EP Size 范围：2～512。
- 当前独立 `ep.runner` 测试入口的 world size：仅 2、8。

两者属于不同层次的声明，不能把 runner 的 2/8 限制误写成整个 ElasticBuffer API 的硬件上限，也不能把 Registry 的 2～512 当作 runner 已经验证过的范围。

## 3. 接口与输入输出

### 3.1 Buffer 初始化

统一 Benchmark 的 `ExpandedDeepEPBackend.prepare()` 创建 Buffer：

```python
from deep_ep import ElasticBuffer

buffer = ElasticBuffer(
    ep_group,
    num_max_tokens_per_rank=len(work.hidden_states),
    hidden=work.hidden_states.shape[1],
    num_topk=work.topk_ids.shape[1],
    explicitly_destroy=True,
    use_1g_huge_pages=False,
)
```

核心参数：

| 参数 | 含义 |
|---|---|
| `ep_group` | 当前 EP 通信组 |
| `num_max_tokens_per_rank` | 单 Rank 最大输入 Token 容量 |
| `hidden` | Token hidden dimension |
| `num_topk` | 每个 Token 的路由 Top-K |
| `explicitly_destroy` | 显式控制 Buffer 销毁 |
| `use_1g_huge_pages=False` | 不启用 1G huge pages 选项 |

Buffer 在 `prepare()` 阶段创建并挂到 `layer.buffer`，`layer.release_buffer` 绑定到 `buffer.destroy`，供 Benchmark 生命周期结束时释放。

独立 demo 则在 `expanded_forward()` 检测到 `layer.buffer` 不存在时创建 Buffer，使用 `dist.group.WORLD`，并固定 `num_topk=6`。

### 3.2 输入数据

核心输入：

| Tensor | 形状 | 含义 |
|---|---|---|
| `x` / `hidden_states` | `[T, H]` | 本 Rank 输入 Token |
| `ids` / `topk_ids` | `[T, K]` | 每个 Token 选中的全局 Expert ID |
| `weights` / `topk_weights` | `[T, K]` | Router 对应的 Top-K 权重 |
| `gate_up_proj` | `[E_local, 2I, H]` | 本 Rank Expert 的 Gate / Up 权重 |
| `down_proj` | `[E_local, H, I]` | 本 Rank Expert 的 Down 权重 |

其中：

- `T`：当前 Rank 的输入 Token 数。
- `H`：Hidden Size。
- `K`：Top-K。
- `I`：Expert Intermediate Size。
- `E_local`：当前 Rank 持有的 Expert 数量。

### 3.3 Dispatch 输入输出

在共享的 `deepep_ascend.demo.Dispatch.forward()` 中，调用形式为：

```python
rows, _, probs, handle, _ = buffer.dispatch(
    x.detach().contiguous(),
    topk_idx=ids.long(),
    topk_weights=p.detach().float(),
    num_experts=24,
    expert_alignment=1,
    do_expand=True,
    do_cpu_sync=True,
)
```

可以从调用方确认：

- 输入为源 Token、Top-K Expert ID 和路由权重。
- `do_expand=True` 要求返回 expanded layout。
- `expert_alignment=1` 表示这里没有额外指定大于 1 的 Expert Token 对齐粒度。
- `do_cpu_sync=True` 用于同步获得后续 Expert 分段所需的接收计数。
- `handle` 保存本次 Dispatch 的路由上下文，供 Combine 和反向通信复用。

返回值中的 `rows` 是按本地 Expert 排列的 expanded Token；`probs` 是与 expanded route 对应的权重；`handle` 用于后续逆向映射。

### 3.4 Combine 输入输出

```python
y, _, _ = buffer.combine(rows.detach().contiguous(), handle)
```

Combine 将 Expert 计算后的 expanded rows 按 `handle` 中的路由关系归并回源 Token 布局：

```text
Expert rows: [R, H]
      |
      | ElasticBuffer.combine
      v
Output: [T, H]
```

其中 `R` 是当前 Rank 接收到的 Expert route 总数，通常不等于源 Token 数 `T`。

### 3.5 Handle 中可见的布局元数据

代码直接使用：

```python
handle.psum_num_recv_tokens_per_expert
```

该字段提供按 Expert 排列的接收 Token 前缀和。假设当前 Rank 有 3 个 Expert，接收计数分别为：

```text
Expert 0: 4
Expert 1: 2
Expert 2: 3

prefix = [4, 6, 9]
```

则 expanded rows 可以按如下区间切分：

```text
rows[0:4]  -> Expert 0
rows[4:6]  -> Expert 1
rows[6:9]  -> Expert 2
```

代码依赖这个连续 Expert 布局完成后续 grouped-by-expert 计算。这里的 `psum` 是前缀和布局元数据，不应将其误认为一次额外的 AllReduce 结果。

## 4. 软件架构

### 4.1 分层结构

```text
Benchmark Controller
    |
    v
operators/deepep_lueelu/backend.py
    |
    | DeepEPLueELUBackend
    v
operators/expanded_deepep.py
    |
    | ExpandedDeepEPBackend
    |  - 创建 ElasticBuffer
    |  - Dispatch / Combine
    |  - Cached Dispatch
    |  - Async Dispatch / Combine
    |  - 路由标签和 slots
    v
vendor/ascendep/ep/deepep_lueelu/demo.py
    |
    | ElasticBuffer 类型选择
    | 复用 expanded_forward
    v
vendor/ascendep/ep/deepep_ascend/demo.py
    |
    | Dispatch autograd.Function
    | Combine autograd.Function
    | 逐 Expert FFN
    v
deep_ep.ElasticBuffer
    |
    v
DeepEP 原生扩展
    - 通信资源与 Buffer 生命周期
    - Mesh+Clos 通信实现
    - 原生设备算子 / transport
```

### 4.2 `deepep_lueelu/demo.py` 是薄适配层

文件的核心逻辑只有：

```python
from deep_ep import ElasticBuffer
from ep.deepep_ascend.demo import expanded_forward

def forward(layer, x, ids, weights):
    return expanded_forward(
        layer, x, ids, weights,
        ElasticBuffer,
        use_1g_huge_pages=False,
    )
```

因此，`deepep_lueelu` 并没有重新实现一套 FFN 或 autograd。它把 `ElasticBuffer` 类型作为参数传给公共的 `expanded_forward()`。

### 4.3 统一 Benchmark 的适配层

`operators/deepep_lueelu/backend.py` 继承：

```python
class DeepEPLueELUBackend(ExpandedDeepEPBackend):
    ...
```

并声明自身支持的能力：

```python
CAPABILITIES = (
    "moe_forward",
    "moe_backward",
    "router_weight_grad",
    "expert_weight_grad",
    "dispatch",
    "combine",
    "cached_dispatch",
    "async_dispatch",
    "async_combine",
)
```

真正的 Buffer 选择、Dispatch、Combine 和异步提交逻辑位于 `operators/expanded_deepep.py`。这层适配器通过 `self.spec.id` 选择 `deep_ep.ElasticBuffer`。

### 4.4 两种运行入口

需要区分：

1. **统一 Benchmark 入口**

   ```bash
   python -m operators.deepep_lueelu.benchmark \
     --config operators/deepep_lueelu/config.yaml
   ```

   `benchmark.py` 调用共享的 `single_operator("deepep_lueelu")`，使用统一 Workload、Case Catalog、正确性校验和计时机制。

2. **vendor 独立 Demo 入口**

   `ep/deepep_lueelu/demo.py` 调用 `ep.runner.run()`，使用独立的 torchrun / HCCL 测试流程。

两者复用同一套 expanded forward 逻辑，但测试控制器、工作负载和统计方式不同，不能混为同一份测试结果。

## 5. 底层通信模型

### 5.1 ElasticBuffer 负责通信数据面

上层 adapter 只调用：

```python
buffer.dispatch(...)
buffer.combine(...)
```

并管理返回的 `handle` 和 `event`。

因此通信层的职责边界是：

| 层次 | 责任 |
|---|---|
| MoE Router / Workload | 提供 `topk_ids`、`topk_weights` |
| ExpandedDeepEPBackend | 组织输入、Buffer 调用、路由元数据和结果布局 |
| ElasticBuffer | 完成 Expert 路由对应的 Dispatch / Combine |
| DeepEP 原生实现 | 负责具体通信资源、设备执行和底层 transport |

### 5.2 Dispatch / Combine 的数学关系

Dispatch 将源 Token 按 Top-K 路由复制到对应 Expert：

\[
X \in \mathbb{R}^{T\times H}
\quad\longrightarrow\quad
X_{\mathrm{expanded}}\in\mathbb{R}^{R\times H}
\]

其中：

\[
R = \sum_{t=0}^{T-1}\sum_{k=0}^{K-1}1 = T K
\]

这里的 \(TK\) 是单 Rank 发出的逻辑 route 数；实际本 Rank 收到的行数由全局路由分布决定。

Combine 执行逆向归并，将各 Expert 输出映射回原始 Token：

\[
Y_t = \sum_{k=0}^{K-1}
p_{t,k}\,F_{e_{t,k}}(X_t)
\]

其中 \(e_{t,k}\) 是路由到的 Expert，\(p_{t,k}\) 是对应 Router 权重。

### 5.3 Cached Handle

在普通 Dispatch 中，Buffer 根据 `topk_idx` 建立路由布局并返回 `handle`。

在 Cached Dispatch 中：

```python
options = dict(
    handle=cached.native,
    do_cpu_sync=False,
)
```

不再重新传入 `topk_idx` 和 `topk_weights`，而是使用已有 handle 重放对应路由布局。

这要求缓存 handle 与当前输入使用的路由布局相匹配。不能因为输入 Token 数相同，就认为旧 handle 一定可以用于新的 Router 结果。

### 5.4 异步通信

异步 Dispatch / Combine 通过：

```python
async_with_compute_stream=True
```

请求异步执行，并在后续通过：

```python
event.current_stream_wait()
```

等待结果在当前计算流上可用。

异步接口的核心是将“提交通信”和“等待结果”分开，而不是简单地把同步 API 包一层 Python Future。

**实现可见性限制**：当前 vendored adapter 没有包含 ElasticBuffer 内部的 Mesh/Clos 建链代码、具体 transport、notify 协议或设备 Kernel。不能仅凭类名断言其底层一定使用 HCCL AllToAll、URMA 或 UDMA。需要查看 DeepEP 依赖 commit 的原生源码才能把这些细节补实。

## 6. Dispatch 数据流

### 6.1 完整数据流

```text
Source Tokens [T, H]
       |
       | topk_ids [T, K]
       | topk_weights [T, K]
       v
ElasticBuffer.dispatch()
       |
       | 根据 Expert 路由组织跨 Rank 数据交换
       v
Expanded Rows [R, H]
       |
       | handle.psum_num_recv_tokens_per_expert
       v
按 Expert 连续切分
       |
       +--> Expert 0 rows
       +--> Expert 1 rows
       +--> ...
       +--> Expert N rows
```

### 6.2 普通 Dispatch

`Dispatch.forward()` 执行：

1. 将输入 Token 转为 contiguous。
2. 将 `topk_idx` 转成 long。
3. 将 `topk_weights` 转为 float。
4. 调用 `buffer.dispatch()`，指定 `do_expand=True`。
5. 保存返回的 handle 到 autograd context。
6. 返回 expanded rows 和 expanded probabilities。

`expanded_forward()` 再读取：

```python
counts = handles[0].psum_num_recv_tokens_per_expert.tolist()
```

用每个 Expert 的接收计数计算分段边界。

### 6.3 Benchmark 的路由标签验证

统一 Benchmark 的 L1 Dispatch 测试还增加了一层路由正确性检查。

`prepare_communication()` 先收集所有 Rank 的真实 Router 权重：

```python
self.weights = gather_rows(
    work.topk_weights.detach(), ctx
).flatten()
```

随后为每个原始 Token-route 生成唯一的 FP32 标量标签：

```python
first = sum(work.route.tokens[:ctx.rank]) * K
labels = torch.arange(
    first,
    first + work.topk_ids.numel(),
    dtype=torch.float32,
    device=ctx.device,
).reshape_as(work.topk_ids)
```

这里的标签表示原始全局 route slot，而不是 Router 权重。

之后 Dispatch 使用标签作为 `topk_weights` 输入：

```python
rows, _, labels, handle, event = buffer.dispatch(
    x,
    topk_idx=...,
    topk_weights=self.labels,
    num_experts=...,
    expert_alignment=1,
    do_cpu_sync=True,
    do_expand=True,
)
```

这样可以利用 Buffer 返回的 route label 验证：

- Token-route 是否被正确分发；
- Expert 分组后是否保留原始 route 的身份；
- Cached Dispatch 是否正确复用旧路由；
- Combine 是否能映射回正确的源 route。

代码在总 route 数达到 \(2^{24}\) 时拒绝该验证路径，因为 FP32 不能再保证所有整数标签都精确表示。

### 6.4 Expert 布局构造

`ExpandedDeepEPBackend` 读取 handle 的前缀和，构造每个 Expert 的接收计数：

```python
prefix = [0, *handle.psum_num_recv_tokens_per_expert.tolist()]
counts = tuple(
    stop - start
    for start, stop in zip(prefix, prefix[1:])
)
```

再通过 `repeat_interleave` 构造每行对应的本地 Expert ID：

```python
ids = torch.repeat_interleave(
    torch.tensor(work.local_experts, device=rows.device),
    torch.tensor(counts, device=rows.device),
    output_size=len(rows),
)
```

最终得到：

```python
DispatchResult(
    rows,
    counts,
    route,
    "local_expert_contiguous",
    ids,
    labels.long(),
)
```

这里的 `local_expert_contiguous` 表示 expanded rows 按本地 Expert 连续排列。

## 7. Combine 数据流

### 7.1 完整数据流

```text
Expert Outputs [R, H]
       |
       | 乘对应 Router Weight
       v
Weighted Expert Rows [R, H]
       |
       | ElasticBuffer.combine(handle)
       v
Source Token Output [T, H]
```

### 7.2 MoE Forward 中的 Combine

在 `expanded_forward()` 中，逐 Expert 计算后已经乘过对应的 `probs`：

```python
outputs.append(
    (v * probs[start:end, None]).to(x.dtype)
)
```

然后：

```python
return Combine.apply(
    torch.cat(outputs),
    layer.buffer,
    handles[0],
)
```

因此这里调用 Combine 时不再额外乘一次 Router 权重，避免重复加权。

### 7.3 L1 Combine 中的权重恢复

L1 通信测试使用的是人工生成的 route label，而不是实际 Router 权重。

因此在 Combine 前，需要通过返回的 `route.slots` 找回真实 Router 权重：

```python
payload = (
    rows * self.weights[route.slots, None]
).to(rows.dtype).detach().contiguous()
```

然后：

```python
output, _, event = self.layer.buffer.combine(
    payload,
    route.native,
    **options,
)
```

这里体现了两个不同概念：

- `route.slots`：原始 Token-route 的索引，用于验证路由逆映射。
- `self.weights[route.slots]`：对应 route 的真实 Router 权重。

人工标签用于验证，真实权重用于恢复 MoE 的数学计算。

### 7.4 Combine 的结果

Combine 将分布在各 Rank 本地 Expert 上的结果归并到源 Token 所在 Rank，得到 `[T, H]` 的输出。

从上层视角看，Combine 是 Dispatch 的逆向数据布局操作；它不是简单的本地 `index_add`，跨 Rank 的结果交换由 ElasticBuffer 内部处理。

## 8. 专家计算及通算融合机制

### 8.1 Expert FFN 的实际实现

当前 `expanded_forward()` 没有调用原生 grouped GEMM，而是使用 PyTorch `F.linear` 逐个 Expert 计算：

```python
for e, end in enumerate(counts):
    g, u = F.linear(
        rows[start:end],
        layer.gate_up_proj[e],
    ).chunk(2, -1)

    v = F.linear(
        F.silu(g.clamp(max=10))
        * u.clamp(-10, 10),
        layer.down_proj[e],
    )

    outputs.append(
        (v * probs[start:end, None]).to(x.dtype)
    )
    start = end
```

对应数学流程：

\[
[G_e,U_e] = X_e W^{gate\_up}_e
\]

\[
A_e =
\operatorname{SiLU}(\operatorname{clip}(G_e,-\infty,10))
\odot
\operatorname{clip}(U_e,-10,10)
\]

\[
O_e = A_e W^{down}_e
\]

\[
\widetilde{O}_e = p_e O_e
\]

然后将各 Expert 输出拼接并送入 Combine。

### 8.2 是否使用了 GMM？

**没有使用原生 GMM 融合算子。**

代码中的专家计算是：

- Python 循环遍历本地 Expert；
- 每个 Expert 单独执行 `F.linear`；
- Gate / Up 通过一次 Linear 后 `chunk(2, -1)` 拆分；
- SiLU 与逐元素乘法完成 SwiGLU；
- Down Projection 再执行一次 Linear。

因此，它不是以下这种原生融合路径：

```text
Dispatch + Grouped GEMM
        |
        v
Fused SwiGLU
        |
        v
Grouped GEMM + Combine
```

更准确的执行方式是：

```text
ElasticBuffer Dispatch
        |
        v
Expanded Rows
        |
        v
Python loop over local experts
        |
        +--> F.linear(Gate + Up)
        +--> SwiGLU
        +--> F.linear(Down)
        +--> Apply Router Weight
        |
        v
ElasticBuffer Combine
```

这意味着该测试主要比较 ElasticBuffer 的通信能力和 expanded-layout MoE 执行性能，不能将它的结果直接解释为“DeepEP 原生 GMM 性能”。

### 8.3 通信计算重叠

当前实现存在两种执行方式：

| 场景 | 执行方式 |
|---|---|
| L3 `moe_forward` | `expanded_forward()` 使用同步 Dispatch，随后执行 Expert FFN，再执行 Combine |
| L1 `async_dispatch` / `async_combine` | 通过 `async_with_compute_stream=True` 提交，后续由 `event.current_stream_wait()` 等待 |

因此，异步通信能力确实被适配和测试，但不能由此得出 L3 完整 MoE 前向已经实现了通信与 Expert GMM 的流水重叠。

要证明实际 overlap，需要结合对应异步 Case 的设备时间线，确认通信和独立计算 Kernel 在设备侧有真实并发区间。

## 9. 训练反向实现

### 9.1 自定义 Autograd Function

公共实现中有两个自定义 autograd 节点：

```python
class Dispatch(torch.autograd.Function):
    ...

class Combine(torch.autograd.Function):
    ...
```

Forward 和 Backward 的通信操作如下：

| Autograd 节点 | Forward | Backward |
|---|---|---|
| `Dispatch` | `buffer.dispatch()` | `buffer.combine()` |
| `Combine` | `buffer.combine()` | `buffer.dispatch()` |

也就是说，Dispatch 的反向是 Combine，Combine 的反向是 Dispatch。

### 9.2 Dispatch 的反向

Forward：

```python
rows, _, probs, handle, _ = buffer.dispatch(...)
```

Backward：

```python
dx, dp, _ = ctx.buffer.combine(
    drows.contiguous(),
    ctx.handle,
    topk_weights=dp.contiguous(),
)
return dx, dp, None, None, None
```

这里的 `combine()` 将 Expert rows 的梯度映射回源 Token，并将路由权重对应的梯度 `dp` 一起处理。

因此，Router Weight Gradient 由 Dispatch 的反向通信路径传回，而不是通过重新执行 Router 网络计算得到。

### 9.3 Combine 的反向

Forward：

```python
y, _, _ = buffer.combine(rows, handle)
```

Backward：

```python
rows, _, _, _, _ = ctx.buffer.dispatch(
    dy.contiguous(),
    handle=ctx.handle,
    do_expand=True,
    do_cpu_sync=False,
)
return rows, None, None
```

这里复用 Forward 时保存的 handle，并设置 `do_cpu_sync=False`，避免反向阶段重新进行接收计数的 Host 同步。

### 9.4 Expert Weight Gradient

Expert FFN 使用标准 PyTorch `F.linear`、激活和逐元素运算，因此 Expert 权重梯度由 PyTorch autograd 根据正常计算图生成：

- `gate_up_proj.grad`
- `down_proj.grad`

没有额外的自定义原生 GMM backward Kernel。

### 9.5 完整反向路径

```text
Forward:
  x, topk_ids, topk_weights
           |
           v
       Dispatch
           |
           v
   Expert FFN (PyTorch)
           |
           v
        Combine
           |
           v
       output

Backward:
       grad_output
           |
           v
   Combine.backward
           |
           | buffer.dispatch(handle=...)
           v
    Expert FFN backward
           |
           | PyTorch Linear / activation backward
           v
    Dispatch.backward
           |
           | buffer.combine(handle, topk_weights=dp)
           v
    grad_hidden / grad_router_weights
```

所以该实现覆盖了完整的训练前反向，但通信反向是利用 Dispatch / Combine 的逆操作实现，而不是一个独立的融合训练 Kernel。

## 10. 通信量与显存消耗分析

### 10.1 Dispatch 的逻辑数据量

设：

- \(T\)：每 Rank 源 Token 数；
- \(K\)：Top-K；
- \(H\)：Hidden Size；
- \(P\)：EP Size；
- \(s\)：每个元素的字节数。

每个 Rank 产生的逻辑 route 数：

\[
R_{send}=T K
\]

BF16 下：

\[
s=2
\]

因此单 Rank Dispatch 的逻辑 Token Payload 大小为：

\[
B_{dispatch,logical}=T K H \times 2
\]

这表示 expanded route 的逻辑数据规模，不等于真实跨 Rank 网络字节数。

在目标 Rank 均匀分布、Expert 均匀放置、每个 Rank 拥有相同数量 Expert 的理想情况下，本地路由比例约为 \(1/P\)，远端 Payload 的粗略估计为：

\[
B_{dispatch,remote}
\approx
T K H \times 2 \times (1-\frac{1}{P})
\]

该公式只用于建立简单的理论估计。实际流量需要结合真实路由矩阵、网络拓扑、传输粒度和通信 Trace 统计。

### 10.2 Combine 的通信量

Combine 将 Expert 输出按原始 route 关系返回源 Token。

在不考虑压缩、去重及特殊聚合路径的情况下，其主要 Payload 与 Dispatch 对称：

\[
B_{combine,logical}
\approx
T K H \times 2
\]

因此完整 Dispatch + Combine 的逻辑 Payload 约为：

\[
B_{roundtrip,logical}
\approx
2 T K H \times 2
\]

这里第二个系数 2 表示 BF16 的字节数，前一个系数 2 表示 Dispatch 和 Combine 两个方向。

### 10.3 Expanded Layout 的显存消耗

每 Rank 的 expanded rows 大小由实际接收 route 数决定：

\[
M_{rows}=R_{recv} H \times 2
\]

Expert 计算还会产生中间结果：

- Gate / Up Projection；
- SwiGLU 激活；
- Down Projection 输出；
- Combine 输入。

因此峰值显存不仅取决于原始 `[T,H]`，还取决于 expanded rows 的实际接收规模和计算中间张量的生命周期。

### 10.4 Buffer 与路由元数据

Buffer 的容量参数：

```python
num_max_tokens_per_rank
hidden
num_topk
```

路由 handle 至少需要支撑后续 Combine / backward 使用的路由上下文。代码可见的 `psum_num_recv_tokens_per_expert` 和 route slots 也会带来额外元数据存储。

当前仓库没有暴露 ElasticBuffer 的内部 workspace 字节计算公式，因此不能从 adapter 准确推导其预分配显存大小。应以 DeepEP 原生实现的容量计算和运行时显存统计为准。

### 10.5 Benchmark 标签的额外开销

L1 路由正确性测试使用 FP32 route label，单个标签为 4 Bytes：

\[
M_{labels}=T K \times 4
\]

这些标签主要用于验证 route slot 和逆映射，不应当成正常模型推理所必需的 Router 权重数据。

## 11. 技术优势与限制

### 11.1 技术优势

1. **统一 Buffer API**：通过 ElasticBuffer 组织 Dispatch / Combine，减少上层 MoE 代码对通信实现的依赖。
2. **复用 expanded-layout 执行路径**：与 `deepep_ascend` 共用 Expert FFN 和 autograd 逻辑，便于隔离比较 Buffer 后端差异。
3. **完整训练前反向**：Dispatch / Combine 的逆向通信由 autograd Function 自动组织。
4. **Cached Handle**：可以复用前向路由信息，避免重新构造完整路由布局。
5. **异步接口**：支持单独提交异步 Dispatch / Combine，并通过 Event 在后续阶段等待。
6. **路由映射可验证**：L1 使用唯一 route label 检查分发、缓存和逆向映射，不只比较输出数值。

### 11.2 当前限制

| 限制 | 代码依据 | 影响 |
|---|---|---|
| 原生 GMM 未融合 | `expanded_forward()` 使用逐 Expert `F.linear` | 无法单独评价原生融合 GMM 的性能 |
| 通信与计算没有在 L3 显式流水重叠 | `expanded_forward()` 使用同步 Dispatch / Combine | L1 async 能力不能代表完整 MoE overlap |
| 不支持量化 Dispatch | Capability Matrix 中 `COMM-009` 不支持 | 当前注册能力主要覆盖 BF16 |
| 不支持 Rank / Server Dedup | 没有 `deduplicated_dispatch` 路径 | 无法评价去重通信收益 |
| 不支持动态专家规划 | 没有 `planned_dispatch` | 无法评价 Planner |
| 不支持 Combine + RMSNorm | 没有 `combine_add_rmsnorm` | 不能覆盖对应融合 Case |
| 不支持 Chunk Pipeline / Tile 调优 | 没有 `chunk_pipeline`、`tile_schedule` | 无法评价这些融合策略 |
| 不支持原生 fused backward | 没有 `fused_backward` | 反向依赖 autograd 和逆向通信 |
| Dynamic Shapes 未适配 | Registry `unadapted.dynamic_shapes` | 原生 workspace resize 生命周期仍待完成 |
| Expert / Top-K 存在硬编码 | 公共 `expanded_forward()` 中 `num_experts=24`，Buffer 初始化 fallback 中 `num_topk=6` | 完整 MoE 路径不能仅凭 Registry 的动态声明认为支持任意 Expert 数和 Top-K |

最后一项尤其值得注意：统一 Benchmark 的 L1 通信路径会从 Workload 读取 Expert 数和 Top-K，但复用的 L3 `expanded_forward()` 中仍有 `num_experts=24` 的硬编码；当公共 forward 自己创建 Buffer 时，`num_topk` 也固定为 6。两条路径的参数泛化程度并不完全相同。

## 12. 性能测试结果及待解决问题

### 12.1 统一 Benchmark 覆盖范围

当前 `deepep_lueelu/README.md` 和 Capability Matrix 声明的覆盖范围：

| 层级 | Case | 测试内容 |
|---|---|---|
| L1 | `COMM-001..008` | Dispatch、Combine、Cached Dispatch、Async Dispatch、Async Combine 等 |
| L2 | `FUSE-001`、`FUSE-003` | 串行 Dispatch / Combine 组合 |
| L3 | `MOE-001..003`、`MOE-005`、`MOE-006`、`MOE-008` | 完整 Expert FFN 前向、反向及相关变体 |
| L3 条件项 | `LAYER-007` | 仅当 `workload.routing=real_trace_replay` 时执行 |

明确不支持的代表性 Case：

| Case | 不支持原因 |
|---|---|
| `COMM-009` | 需要 `quantized_dispatch` |
| `COMM-010` | 没有 Rank / Server dedup 路径 |
| `COMM-011` | 需要 `combine_add_rmsnorm` |
| `COMM-012` | 需要 `planned_dispatch` |
| `FUSE-002` | 需要 `dispatch_gmm` |
| `FUSE-004` | 需要 `gmm_combine` |
| `FUSE-005` | 需要 `chunk_pipeline` |
| `FUSE-006` | 需要 `tile_schedule` |
| `FUSE-007` | 需要 `comm_resources` |
| `FUSE-008` | 需要 `quantized_fusion` |
| `FUSE-009` | 需要 `fused_backward` |
| `MOE-004` | 需要 recompute |
| `MOE-007` | 需要 concurrent |

这些 Case 应保留为 `unsupported / not_applicable`，不能因为该算子没有实现就从整个 Benchmark Catalog 删除。

### 12.2 统一 Benchmark 的执行方式

算子配置：

```yaml
extends: ../../configs/ep8_bf16.yaml
operators: [deepep_lueelu]
```

运行命令：

```bash
python -m operators.deepep_lueelu.benchmark \
  --config operators/deepep_lueelu/config.yaml
```

该入口使用共享 Benchmark Controller，依据统一的 Workload、Case Catalog 和 Backend 能力执行测试。

README 中的计时约定：

- L1 handler 在计时区间内提交并等待通信完成，记录 `local_complete`；
- Cached Dispatch 的路由 handle 在计时区间外产生，计时区间内只测缓存路径；
- 必需的布局转换和通信需要计入对应 Case 的耗时；
- 正确性通过 Dispatch layout 校验、Combine 相对误差及 L3 MoE 校验完成。

### 12.3 独立 vendor runner 的测试流程

`ep/runner.py` 还提供独立的前反向验证和性能测试流程。

默认参数：

```text
warmup = 20
samples = 50
world_size = 2 or 8
dtype = BF16
num_experts = 24
top_k = 6
```

测试形状：

| 类型 | Tokens / Rank | Hidden | Intermediate |
|---|---:|---:|---:|
| Small | 64 | 512 | 256 |
| Large | 4096 | 7168 | 3072 |

正确性验证：

1. Small 场景使用独立 FP32 CPU Oracle。
2. Large 场景使用 `alltoall_hccl.demo.forward` 作为参考实现。
3. 对输出、输入梯度、Router Weight Gradient、Gate/Up Weight Gradient 和 Down Weight Gradient 计算相对 L2 误差。
4. 相对 L2 必须小于 `0.035`。
5. Small 场景还会检查一次 SGD 参数更新结果。

性能统计：

- `fwd_ms`：前向耗时；
- `bwd_ms`：反向耗时；
- `fwd_bwd_ms`：完整前反向耗时；
- `p50`、`p95`：跨 Rank 最大耗时的分位数；
- `source_tokens_per_second`：按完整前反向耗时计算的源 Token 吞吐；
- `allocated`、`reserved`：NPU 峰值分配和预留显存；
- `--profile`：通过 torch_npu profiler 采集设备侧前向和反向 Trace。

**注意**：这是 vendor 的独立 runner，不是统一 Benchmark Controller 的同一套 Case 测试。runner 的 2/8 卡限制和上述测试形状也不能替代统一 Benchmark 中 EP Size 2～512 的能力声明。

### 12.4 当前性能结果的可见性

当前可访问的 `05_results/ep_benchmark_ep8.md` 中没有找到 `deepep_lueelu` 的专项数值结果。因此本文不虚构吞吐、带宽或加速比，也不据此判断它相对 HCCL、`deepep_ascend` 或 `deepep_direct_lueelu` 的性能排名。

算子 README 虽然关联了历史 EP8 报告，但要形成可靠的性能结论，还需要确认对应原始结果、运行硬件、CANN / torch_npu 版本、DeepEP 依赖 commit 和实际 Trace。

### 12.5 后续需要补充的源码与实验

建议优先完成以下工作：

1. **检查 DeepEP 原生实现**：在 `Ronald1995/DeepEP@83252a54...` 中追踪 `ElasticBuffer` Python API、C++ binding、Buffer 初始化、Mesh+Clos 建链和实际设备通信 Kernel，补齐当前 adapter 无法证明的 transport 细节。
2. **核实 Mesh+Clos 的通信阶段**：明确 Mesh 内通信、Clos 跨域通信分别使用什么资源、通知机制和数据路径，不要将其他 DeepEP 版本的 URMA / UDMA 实现直接套用到该 commit。
3. **消除或显式约束 24 / 6 硬编码**：将全局 Expert 数和 Top-K 从 Workload 传入 `expanded_forward()`，或者在 capability / registry 中明确限制。
4. **补齐动态 Shape 生命周期**：验证 Buffer resize、容量复用和销毁后的重建行为。
5. **区分异步能力与真实 overlap**：通过设备 Trace 验证 async Dispatch / Combine 是否与独立计算发生并发；单纯 API 返回 Event 不足以证明通信被隐藏。
6. **补齐 EP8 / EP64 / EP128 实测**：使用相同 Workload、Routing Trace 和计时边界，与 HCCL、`deepep_ascend` 和 `deepep_direct_lueelu` 对照。
7. **补齐性能归因**：分开记录 Dispatch、Combine、Expert FFN、前向、反向、峰值显存和跨 Rank 长尾；当前逐 Expert `F.linear` 路径不应被当成原生融合 GMM 的性能。

---

## 参考源码

1. [CANN MC2 章节模板](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/02_implementations/cann_mc2.md)
2. [deepep_lueelu vendor demo](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/deepep_lueelu/demo.py)
3. [deepep_ascend expanded forward / autograd](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/deepep_ascend/demo.py)
4. [DeepEP LueeLu Benchmark Backend](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/deepep_lueelu/backend.py)
5. [Expanded DeepEP Backend](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/expanded_deepep.py)
6. [DeepEP LueeLu README](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/deepep_lueelu/README.md)
7. [Operator Registry](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/registry.yaml)
8. [Vendor runner](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/runner.py)
9. [DeepEP dependency manifest](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/third_party/sources.yaml)
10. [EP Benchmark Methodology](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/03_benchmark/ep_benchmark_methodology.md)
