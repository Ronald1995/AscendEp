# DeepEP SGLang

本文按照 [`cann_mc2.md`](./cann_mc2.md) 的章节结构，分析 `deepep_sglang` 的实现。分析范围包括 vendored demo、HCCL Gather autograd helper、公共 runner、benchmark adapter、operator registry，以及仓库声明的 DeepEP 依赖版本。

> **核心结论**
>
> `deepep_sglang` 是一个基于 DeepEP `Buffer` 的完整 MoE 训练前向/反向示例。通信由 `Buffer.get_dispatch_layout / dispatch / combine` 完成；专家 MLP 使用 PyTorch `F.linear + SiLU`；路由权重通过独立的可微分 HCCL AllGather 获取。它属于 L3 完整 MoE 路径，不是独立通信算子，也不是 dispatch + GMM + combine 的原生融合 kernel。

## 1. 项目定位及源码地址

### 1.1 项目定位

该实现模拟一个 SGLang 风格的 Expert Parallelism MoE 层，覆盖：

1. 根据 `topk_idx` 生成 EP 路由布局；
2. 将 Token Dispatch 到持有目标 Expert 的 rank；
3. 按本地 Expert 分组执行两层 MLP 和 SwiGLU；
4. 将 Expert 输出按路由权重加权；
5. Combine 回原始 Token 所在 rank；
6. 通过自定义 autograd Function 和 HCCL Gather/Scatter 补齐训练反向。

它与 `allgather_hccl` 的主要区别是：`allgather_hccl` 将各 rank 的输入整体 Gather 到每个 rank，再由本地 Expert 计算；`deepep_sglang` 则由 DeepEP 根据路由布局执行真正的 Expert Dispatch/Combine。

### 1.2 关键源码

| 文件 | 作用 |
|---|---|
| [`ep/deepep_sglang/demo.py`](../04_scripts/operators/vendor/ascendep/ep/deepep_sglang/demo.py) | 核心实现：Route、Dispatch、Combine、MoE forward |
| [`ep/allgather_hccl/demo.py`](../04_scripts/operators/vendor/ascendep/ep/allgather_hccl/demo.py) | 提供可微分 Gather/Scatter |
| [`ep/runner.py`](../04_scripts/operators/vendor/ascendep/ep/runner.py) | 分布式启动、输入构造、正确性、梯度、性能和显存统计 |
| [`operators/deepep_sglang/backend.py`](../04_scripts/operators/deepep_sglang/backend.py) | benchmark 框架适配器 |
| [`operators/deepep_sglang/README.md`](../04_scripts/operators/deepep_sglang/README.md) | 算子能力、约束和测试契约 |
| [`operators/registry.yaml`](../04_scripts/operators/registry.yaml) | L3 能力、EP size、dtype 和未适配能力声明 |
| [`operators/ascendep.py`](../04_scripts/operators/ascendep.py) | vendored adapter 的加载、版本校验和生命周期管理 |

Vendored 源码来自 [`penn513/ascendep`](https://github.com/penn513/ascendep)，仓库 `VENDOR.json` 固定在 commit `24ff84d3ab8c01e1e2071802465173e624e1f89d`。`deepep_sglang/demo.py` 依赖同一 vendored 树下的 `ep.runner` 和 `ep.allgather_hccl.demo.Gather`。

### 1.3 在 benchmark 框架中的位置

`operators/deepep_sglang/backend.py` 定义 `DeepEPSGLangBackend`，继承 `AscendEPBackend`。它声明的能力为：

- `moe_forward`
- `moe_backward`
- `router_weight_grad`
- `expert_weight_grad`

其中只有 `moe_forward` 是显式入口；后三项来自 PyTorch autograd 对整张 forward graph 的求导，并非三个独立的手写 backend 方法。

`AscendEPBackend` 根据 registry 中的 `upstream: deepep_sglang` 导入 `ep.deepep_sglang.demo`，默认使用仓库内 vendored 源码。只有显式设置 `EP_ASCENDEP_ROOT` 时才使用外部 checkout，而且要求其 commit 与固定版本一致。

## 2. 支持的硬件与网络拓扑

### 2.1 硬件和 EP 规模

根据 `runner.py` 和 registry：

| 项目 | 当前实现 |
|---|---|
| 设备 | Ascend NPU |
| 分布式后端 | HCCL |
| EP size | 2、8 |
| Global Experts | 24 |
| 每 rank 本地 Expert 数 | `24 / EP` |
| Top-K | 6 |
| 数据类型 | BF16 |
| Token 布局 | 各 rank 等长 |
| Expert 放置 | 连续放置（contiguous placement） |
| 激活 | SwiGLU，`limit=10` |

`runner.run()` 要求 `world_size` 为 2 或 8，并要求 `torch.npu.device_count() == world_size`。因此当前 demo 验证的是单机多 NPU EP 组，不包含多机 EP 场景。

算子 README 标记的历史参考结果覆盖 950DT EP8；这属于历史验证信息，不代表当前机器、当前 DeepEP 依赖和当前 benchmark 配置已经重新完成真机验证。

### 2.2 通信组

Runner 首先执行：

```python
dist.init_process_group("hccl")
```

DeepEP demo 随后单独创建：

```python
layer.sgl_group = dist.new_group(backend="hccl")
layer.buffer = Buffer(layer.sgl_group, int(2e9), num_qps_per_rank=1)
```

因此存在两个用途不同的 ProcessGroup：

- 默认 WORLD group：runner 的 barrier、rank 间校验，以及 `Gather` 中的 HCCL AllGather/ReduceScatter；
- `sgl_group`：传给 DeepEP Buffer，作为 DeepEP 通信资源所属的 group。

源码注释指出，DeepEP native kernels 使用该 group 的 communication window 作为 scratch。`int(2e9)` 是 Buffer 初始化时传入的容量参数；不能仅凭该参数将其等同于每次调用的实际显存占用。

### 2.3 网络和传输边界

Demo 只显式指定 HCCL ProcessGroup 和 DeepEP Buffer，没有在 `demo.py` 中直接选择 URMA、UDMA、MTE、CCU 或某种具体链路算法。实际通信引擎和 kernel 由运行时加载的 DeepEP 实现决定。

因此，不能仅根据这个 Python demo 推断底层一定使用某一种传输引擎，也不能将其描述成 CANN MC2 或 HCCL AllToAll 的实现。

## 3. 接口与输入输出

### 3.1 MoE forward 输入

| 输入 | 形状 | 含义 |
|---|---|---|
| `x` | `[T, H]` | 当前 rank 的 Token hidden states |
| `ids` | `[T, K]` | 每个 Token 的 Top-K global expert ID |
| `weights` | `[T, K]` | 每个 Token 对应的路由权重 |
| `gate_up_proj` | `[E_local, 2I, H]` | 本 rank 各 Expert 的 gate/up 权重 |
| `down_proj` | `[E_local, H, I]` | 本 rank 各 Expert 的 down 权重 |

其中 `T` 是每 rank Token 数，`H` 是 hidden size，`I` 是 intermediate size，`K=6`，`E_local=24/EP`。

### 3.2 Dispatch layout 接口

`Route.__init__()` 调用：

```python
rank_counts, _, expert_counts, in_rank, _ = \
    buffer.get_dispatch_layout(ids, experts)
```

随后构造：

```python
kwargs = dict(
    topk_idx=ids,
    topk_weights=torch.ones_like(ids, dtype=torch.float32),
    num_tokens_per_rank=rank_counts,
    num_tokens_per_expert=expert_counts,
    is_token_in_rank=in_rank,
)
```

这几个字段分别描述：

- `rank_counts`：当前 rank 的 Token 路由到各 EP rank 的布局计数；
- `expert_counts`：各 global expert 对应的 Token 数；
- `in_rank`：Token 是否需要进入对应 rank 的布局标记；
- `topk_idx`：每个 Token 的 Top-K Expert ID。

这里传入的 `topk_weights` 是全 1 占位值，不是模型真实的 router probability。真实权重由后续独立的 Gather 路径获取并应用。

### 3.3 Dispatch / Combine 接口

Dispatch：

```python
rows, _, _, counts, handle, _ = buffer.dispatch(
    x=x.contiguous(), **kwargs
)
```

返回的关键内容：

- `rows`：接收侧按 Expert 排列的 Token hidden states；
- `counts`：各本地 Expert 接收的 Token 数；
- `handle`：后续 Combine 及路由映射所需的元数据。

Combine：

```python
out, _, _ = buffer.combine(
    x=expert_rows.contiguous(),
    handle=handle,
)
```

输入是 Expert 计算后的行数据，输出恢复到原始 Token 的布局。

### 3.4 输出

最终输出形状为 `[T, H]`，与输入 `x` 的 Token 布局一致。其值是各 Top-K Expert 输出经过 router weight 加权后的聚合结果。

## 4. 软件架构

### 4.1 模块划分

```text
deepep_sglang/demo.py
│
├── Route
│   ├── Buffer.get_dispatch_layout()
│   └── 保存 dispatch kwargs
│
├── Dispatch(torch.autograd.Function)
│   ├── forward: Buffer.dispatch()
│   └── backward: Buffer.combine()
│
├── Combine(torch.autograd.Function)
│   ├── forward: Buffer.combine()
│   └── backward: Buffer.dispatch()
│
└── forward(layer, x, ids, weights)
    ├── 创建 HCCL subgroup 和 DeepEP Buffer
    ├── Dispatch.apply()
    ├── Gather.apply(weights)，恢复每条 route 的权重
    ├── 按 Expert 分组执行 gate/up + SwiGLU + down
    └── Combine.apply()
```

### 4.2 完整数据流

```text
每个 EP rank 的输入
  x[T, H]、ids[T, K]、weights[T, K]
                 │
                 ▼
       Buffer.get_dispatch_layout
                 │
       rank_counts / expert_counts
                 │
                 ▼
          Dispatch.apply(x)
                 │
       DeepEP Buffer.dispatch
                 │
                 ▼
     按本地 Expert 排序的 rows
                 │
                 ├──────────────────────────────┐
                 │                              │
                 ▼                              ▼
       Gather.apply(weights)            handle 中的来源映射
                 │                              │
          HCCL AllGather                        │
                 └──────────────┬───────────────┘
                                ▼
                    对齐每条 route 的权重 p
                                │
                                ▼
                 按 Expert counts 切分 rows
                                │
                                ▼
                   gate/up 两个线性投影
                                │
                                ▼
                         SwiGLU
                                │
                                ▼
                      down 线性投影
                                │
                                ▼
                      乘以 route weight
                                │
                                ▼
                       Combine.apply
                                │
                       DeepEP Buffer.combine
                                │
                                ▼
                      原始 Token 输出 [T, H]
```

### 4.3 Buffer 生命周期

Buffer 在 `forward()` 中按需创建：

1. 如果 `layer` 尚无 `buffer`，创建 HCCL subgroup；
2. 创建 DeepEP `Buffer`；
3. 将 `release_buffer` 回调挂到 `layer`；
4. 后续 forward/backward 复用该 Buffer 和 handle；
5. `runner` 在小规模验证结束后释放一次，再进入大规模验证；最终结束时再次确保释放。

`release_buffer()` 删除 Python Buffer 引用并销毁对应 ProcessGroup。这里的资源释放依赖所有 rank 按一致的生命周期执行。

## 5. 底层通信模型

### 5.1 DeepEP Buffer 负责 Token 数据面

本实现没有自行拼装 HCCL AllToAll，也没有在 Python 中执行 Token 的 rank 间复制。它将路由布局交给 DeepEP：

- `get_dispatch_layout()` 预先生成 rank/expert 维度的布局信息；
- `dispatch()` 根据布局将 Token hidden states 发送到目标 rank；
- 返回的 `counts` 用于将接收缓冲区切分成各本地 Expert 的输入；
- `handle` 保存 Combine 所需的路由元数据；
- `combine()` 根据 handle 将 Expert 输出还原并聚合到源 Token。

Demo 对 DeepEP 的具体 native kernel、通知协议和链路调度没有展开；这些属于 `deep_ep` 依赖内部实现。

### 5.2 HCCL Gather 只负责真实 router weight

`allgather_hccl/demo.py` 中定义了两个自定义 autograd Function：

```python
class Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        result = x.new_empty((len(x) * dist.get_world_size(), *x.shape[1:]))
        dist.all_gather_into_tensor(result, x.contiguous())
        return result

    @staticmethod
    def backward(ctx, grad):
        return Scatter.apply(grad)


class Scatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        result = x.new_empty((len(x) // dist.get_world_size(), *x.shape[1:]))
        dist.reduce_scatter_tensor(result, x.contiguous())
        return result

    @staticmethod
    def backward(ctx, grad):
        return Gather.apply(grad)
```

在 `deepep_sglang` 中，`Gather.apply(weights)` 将所有 EP rank 的 router weights 拼接起来。随后通过 handle 中的来源 rank、Token index 和 Top-K slot 找到当前接收 Expert 对应的真实权重。

因此，HCCL Gather 不是这条路径的 Token Dispatch 实现；它是为了让真实 router weights 及其梯度能够跨 rank 传递。

### 5.3 Handle 的作用

`Dispatch.forward()` 保存 DeepEP 返回的 `handle`。前向 Combine 直接复用它，不需要重新构造一份来源映射。

Demo 还读取：

```python
rank, token, slot = route.handle[3].reshape(-1, 3).long().unbind(1)
```

再通过：

```python
probabilities = Gather.apply(weights)[rank * len(x) + token, slot]
```

将每条接收侧 route 对齐回源 rank 的 router weight。

这表明当前 demo 不只是把 handle 当作不透明对象传给 Combine，还依赖 `handle[3]` 的内部 tuple 布局。该索引和三列语义属于版本敏感的实现细节，升级 DeepEP 时需要专门验证，不能假设所有版本都保持不变。

## 6. Dispatch 数据流

### 6.1 生成路由布局

`Route` 初始化时根据 `ids` 和 global expert 数量调用 `get_dispatch_layout()`。其目的不是计算 Router Top-K，而是将已经计算好的 Top-K ID 转换成通信所需的布局：

- 每个 Token 需要发往哪些 EP rank；
- 每个 Expert 预计接收多少 Token；
- 哪些 Token 属于当前 rank 的接收范围。

因此，Router 本身不在这个算子中测试，`ids` 是外部传入的输入。

### 6.2 执行 Dispatch

`Dispatch.forward()` 的核心逻辑：

```python
rows, _, _, counts, handle, _ = route.dispatch(x)
route.handle, route.counts = handle, counts
ctx.route = route
return rows
```

`route.dispatch()` 最终调用 `buffer.dispatch(x=x.contiguous(), **kwargs)`。

Dispatch 完成后，接收侧得到按本地 Expert 排列的 `rows`。`counts` 描述每个 Expert 对应的行数，因此可通过：

```python
rows.split(route.counts)
```

切成多个 Expert 的输入 chunk。

### 6.3 对齐 router weight

由于传给 DeepEP 的 `topk_weights` 是全 1，真实权重必须单独取回。

`handle[3]` 被解释为每条接收 route 的 `(source_rank, source_token, topk_slot)`。通过对全体 rank 的 `weights` 执行 AllGather，可以在每个 rank 上建立全局权重视图，然后用这三个索引定位真实权重。

该设计把两类数据路径拆开：

- 大体量 hidden states：DeepEP Dispatch；
- 小体量 router weights：HCCL AllGather。

其代价是额外的 AllGather，以及对 handle 内部结构的依赖。

## 7. Combine 数据流

### 7.1 Expert 输出准备

每个本地 Expert 完成计算后，将输出乘以对应的真实 router weight：

```python
outputs.append(F.linear(activation, layer.down_proj[e]) * p[:, None])
```

所有本地 Expert 输出按 Expert 顺序拼接：

```python
torch.cat(outputs)
```

这个顺序必须与 Dispatch 返回的 `rows` 和 `counts` 顺序一致，否则权重、Expert 参数和 Token 行会错位。

### 7.2 执行 Combine

`Combine.forward()` 调用：

```python
out, _, _ = route.buffer.combine(
    x=rows.contiguous(),
    handle=route.handle,
)
```

由于 router weight 已在 Expert 侧乘入，Combine 不再单独传 `topk_weights`。它根据 handle 将多条 Expert route 的结果还原到源 Token，并完成对应聚合。

因此，完整前向可以抽象为：

\[
y_t = \sum_{k=0}^{K-1}
p_{t,k}\, f_{e_{t,k}}(x_t)
\]

其中 \(e_{t,k}\) 是第 \(k\) 个 Top-K Expert，\(p_{t,k}\) 是对应 router weight，\(f_e\) 是 Expert MLP。

## 8. 专家计算及通算融合机制

### 8.1 Expert MLP

每个 Expert 的 gate/up 权重合并在 `gate_up_proj[e]` 中：

```python
gate, up = F.linear(chunk, layer.gate_up_proj[e]).chunk(2, -1)
```

然后执行带 clipping 的 SwiGLU：

```python
activation = (
    F.silu(gate.clamp(max=layer.limit))
    * up.clamp(-layer.limit, layer.limit)
)
```

最后执行 down projection：

```python
expert_output = F.linear(activation, layer.down_proj[e])
```

其中 `limit=10`。代码只显式设置了 `gate` 的上界和 `up` 的上下界；没有显式设置 gate 的下界。

### 8.2 是否使用融合 GMM

**当前 demo 没有显式调用 Grouped GEMM 或 fused GMM API。**

它使用 Python 循环逐个本地 Expert 处理：

1. `rows.split(counts)` 得到各 Expert 输入；
2. 每个 Expert 调用一次 `F.linear` 计算 gate/up；
3. 执行 SiLU 和逐元素乘；
4. 每个 Expert 调用一次 `F.linear` 计算 down；
5. 乘以对应 router weight；
6. 拼接所有 Expert 输出。

因此它测试的是 DeepEP Dispatch/Combine 与 PyTorch Expert MLP 的完整组合，而不是 CANN `npu_grouped_matmul`、DeepGEMM 或通信计算融合 kernel。

### 8.3 计算量

设全局 route 数为 \(R\)，每条 route 的 Expert MLP 包含：

- gate/up 投影：输出宽度为 `2I`，约 \(4HI\) FLOPs；
- down 投影：约 \(2HI\) FLOPs。

所以 Expert forward 的主要计算量约为：

\[
F_{\mathrm{forward}} \approx 6RHI
\]

完整 forward + backward 的主要计算量约为 forward 的 3 倍 FLOPs 量级中的 backward 部分约为 forward 的 2 倍，即：

\[
F_{\mathrm{backward}} \approx 2F_{\mathrm{forward}}
\]

该估算与算子 README 中声明的有效 Expert forward FLOPs 口径一致；不包括通信、路由布局、激活函数和权重 Gather 的额外开销。

## 9. 训练反向实现

该实现的关键是：Dispatch 和 Combine 在反向传播中互换。

### 9.1 Dispatch 的反向是 Combine

```python
class Dispatch(torch.autograd.Function):
    @staticmethod
    def backward(ctx, grad):
        dx, _, _ = ctx.route.buffer.combine(
            x=grad.contiguous(),
            handle=ctx.route.handle,
        )
        return dx, None
```

前向 Dispatch 把源 Token 发送到目标 Expert rank；反向时，需要把 Expert 输入梯度沿原路返回到源 Token，因此调用 Combine。

### 9.2 Combine 的反向是 Dispatch

```python
class Combine(torch.autograd.Function):
    @staticmethod
    def backward(ctx, grad):
        rows, *_ = ctx.route.dispatch(grad)
        return rows, None
```

前向 Combine 将 Expert 输出归并回源 Token；反向时，源 Token 的梯度需要重新分发到对应 Expert route，因此调用 Dispatch。

### 9.3 Router weight 梯度

真实 router weight 经过 `Gather.apply(weights)`：

- forward：HCCL AllGather，把各 rank 的权重拼接成全局视图；
- backward：`Gather.backward()` 调用 `Scatter.apply()`；
- Scatter forward：HCCL ReduceScatter，将各 rank 对全局权重的梯度贡献归约回对应源 rank；
- Scatter backward：再次调用 Gather。

这样，router weight 的梯度能够从分布在各 EP rank 的 Expert 计算路径汇总回原始 router 所在 rank。

### 9.4 Expert 参数梯度

`F.linear`、`F.silu`、乘法和 clipping 均使用 PyTorch autograd。因而：

- `gate_up_proj` 梯度由 gate/up 两路计算图自动产生；
- `down_proj` 梯度由 down projection 自动产生；
- 输入 `x` 梯度穿过 Expert 计算后，再通过 Dispatch 的 backward（Combine）返回源 rank；
- router `weights` 梯度通过 Gather/Scatter 返回源 rank。

这条路径没有为 Expert GEMM 单独实现自定义 backward kernel。

## 10. 通信量与显存消耗分析

### 10.1 Token Dispatch 数据量

令：

- \(P\)：EP size；
- \(T\)：每 rank Token 数；
- \(H\)：hidden size；
- \(K\)：Top-K；
- \(b\)：每个 hidden 元素字节数，BF16 时 \(b=2\)。

原始 route assignment 数为：

\[
R_{\mathrm{raw}} = P \times T \times K
\]

实际 hidden-state 通信量应根据 `rank_counts` 的布局结果计算，而不是简单将每条 Top-K route 都当作一次独立 hidden-state 发送。对单个源 rank，按 layout 统计的发送 Token 数为：

\[
N_{\mathrm{send}} = \sum_{r=0}^{P-1} \text{rank\_counts}[r]
\]

相应的 hidden payload 量级为：

\[
V_{\mathrm{dispatch}} \approx N_{\mathrm{send}} \times H \times b
\]

该公式不包括通信协议头、状态通知、padding、临时缓冲区以及接收侧布局转换。

### 10.2 Router weight Gather 数据量

每 rank 的 router weights 形状为 `[T, K]`，dtype 为 BF16。Gather 后每 rank 持有 `[P*T, K]` 的全局视图，其输出张量大小为：

\[
M_{\mathrm{gathered\_weights}} = P \times T \times K \times 2 \text{ bytes}
\]

AllGather 的真实网络流量取决于 HCCL 算法和拓扑，不能直接将输出张量大小当作链路流量。

反向 ReduceScatter 也需要处理对应规模的全局权重梯度。

### 10.3 Buffer 和临时张量

主要资源包括：

- DeepEP Buffer 初始化时传入的 `2e9` 容量参数；
- Dispatch 接收侧的 Token buffer；
- `handle` 路由元数据；
- Gather 后的全局 router weight 张量；
- 每个本地 Expert 的 MLP 中间激活；
- Combine 输出及反向梯度。

Runner 会记录 `torch.npu.max_memory_allocated()` 和 `max_memory_reserved()`。这两个值是实测峰值，不应从 Buffer 构造参数推算。

## 11. 技术优势与限制

### 11.1 优势

1. **使用真实 EP Dispatch/Combine API**：不是把所有 rank 的输入复制到每个 rank 的 AllGather 参考实现。
2. **保留完整训练计算图**：通信、Expert MLP、router weight 都有对应的反向路径。
3. **复用 DeepEP handle**：Combine 使用 Dispatch 返回的 handle，保持前向路由关系。
4. **Router weight 梯度可回传**：通过 HCCL Gather/ReduceScatter 补齐权重梯度。
5. **适合 L3 端到端验证**：可以同时检查输出、输入梯度、router weight 梯度和 Expert 参数梯度。

### 11.2 当前限制

| 维度 | 限制 |
|---|---|
| EP size | 当前 registry 仅声明 EP2/EP8 |
| Expert 数 | 固定 24 |
| Top-K | 固定 6 |
| dtype | 仅 BF16 |
| Token 分布 | 要求各 rank 等长 |
| Expert placement | 要求连续放置 |
| 激活 | 固定 SwiGLU clipping limit=10 |
| Router | 不测试 Top-K 选择逻辑，直接输入 `ids` 和 `weights` |
| Expert kernel | PyTorch `F.linear`，不是独立 GMM benchmark |
| 通信 overlap | demo 未显式使用 async event / wait 与计算重叠 |
| 单算子验证 | registry 将 dispatch/combine 标记为 unadapted，独立 layout validation 尚未完成 |
| 动态 shape | native resized workspace 生命周期尚未适配 |
| 多机 | 当前 runner 仅验证单机 EP group |

### 11.3 与 SGLang 原生接口命名的边界

`deepep_sglang/README.md` 和 registry 将其 API 标注为 `CamMoeDispatchNormal / CamMoeCombineNormal`。但 vendored `demo.py` 中直接可见的调用是：

```python
Buffer.get_dispatch_layout(...)
Buffer.dispatch(...)
Buffer.combine(...)
```

因此，`CamMoeDispatchNormal / CamMoeCombineNormal` 是 registry 对底层实现路径的标注；demo 本身没有直接 import 或调用这两个符号。要确认它们与当前加载的 `deep_ep.Buffer` 之间的准确映射，需要继续检查实际安装的 DeepEP native extension 和运行时导入路径。

### 11.4 依赖版本契约需要重点核对

仓库 `dependencies/manifest.yaml` 将 DeepEP 固定为：

- Source：`https://gitcode.com/Ronald1995/DeepEP`
- Commit：`83252a54d2363734a706a7dd8368bebc3094af5a`
- Environment：`deep_ep_lueelu`

但对公开可读取的同 SHA [`lueelu/DeepEP`](https://github.com/lueelu/DeepEP/tree/83252a54d2363734a706a7dd8368bebc3094af5a) 源码进行静态核对时，发现明显的 API 契约冲突：

1. `deep_ep/backends/mesh_clos/buffer.py` 中 `Buffer.__init__()` 要求 `num_qps_per_rank == 24`，且要求 `explicitly_destroy=True`；
2. demo 创建 Buffer 时传入 `num_qps_per_rank=1`，没有传 `explicitly_destroy=True`；
3. 同一文件中的 `get_dispatch_layout()`、`dispatch()`、`combine()` 当前实现为 `_unavailable(...)` 占位路径。

如果 benchmark 实际加载的 DeepEP 确实是 manifest 固定的这一版本，并且选择的是该 Mesh+Clos Buffer 实现，那么 demo 的构造参数和调用路径无法与该版本契约匹配。应在目标 NPU 环境检查：

```python
import deep_ep
print(deep_ep.__file__)
print(deep_ep.Buffer)
```

并确认实际安装源码、native extension 和机器选择后的 Buffer backend。`historical_verified` 只表示存在历史参考验证记录，不能替代当前依赖版本的运行时验证。

## 12. 性能测试结果及待解决问题

### 12.1 正确性测试

`runner.py` 运行两组 workload。

| 类型 | Shape `(T, H, I)` | 参考实现 |
|---|---:|---|
| Small | `(64, 1024, 256)` | 独立 FP32 CPU oracle |
| Large | `(4096, 7168, 3072)` | `allgather_hccl` forward baseline |

两组都使用 24 个 global experts、Top-K=6、BF16。每个 rank 使用固定 seed 生成输入，方便复现。

比较的结果包括：

1. forward output；
2. 输入 `x` 梯度；
3. router `weights` 梯度；
4. `gate_up_proj` 梯度；
5. `down_proj` 梯度。

每项使用 relative L2 error 检查，阈值为 `< 0.035`。Small case 还会检查一次学习率为 `0.01` 的 Expert 参数更新是否与参考梯度一致。

### 12.2 性能统计

Runner 默认参数：

- warmup：20；
- samples：50；
- 每个 sample 前后执行 barrier 和 NPU synchronize；
- 分别记录 forward、backward、forward+backward；
- 以各 rank 中最慢的耗时作为该次分布式 sample 的耗时；
- 汇总 p50 和 p95；
- 记录峰值 allocated/reserved memory；
- 可选启用 `torch_npu.profiler`。

输出 JSON 中还包含设备可见信息、PyTorch/torch_npu 版本、输入 trace hash、relative L2 和 source tokens/s。

需要注意：该 runner 的时间统计在调用后执行 NPU synchronize，且 demo 没有显式的异步通信与计算 overlap，因此测得的是当前实现路径的同步端到端时间，不应解释为通信计算重叠后的最佳性能。

### 12.3 当前测试声明

算子 README 当前声明：

- L3 完整 MoE：可运行 MOE-001..003、MOE-005、MOE-006、MOE-008；
- `LAYER-007` 仅在 `routing=real_trace_replay` 时条件运行；
- 不支持独立 L1 COMM 测试；
- 不支持 L2 串行组合或原生融合测试；
- dispatch/combine 的 standalone layout validation 尚未完成；
- dynamic shape 的 native resized workspace lifecycle 尚未完成。

`config.yaml` 继承 `ep8_bf16.yaml`，因此该算子的独立配置默认运行 EP8 BF16；registry 声明的 EP2 能力仍需通过对应配置单独验证。

### 12.4 待解决问题

建议按以下优先级处理：

1. **P0：确认 DeepEP 依赖版本与 demo API 是否匹配。** 检查运行时 `deep_ep.__file__`、Buffer backend、native extension 和 manifest commit；解决构造参数及 `_unavailable` API 的冲突。
2. **P1：消除对 `handle[3]` 的硬编码依赖。** 优先通过公开 API 暴露 source rank/token/top-k slot 映射，或在版本锁定和测试中明确 handle schema。
3. **P1：补充 EP2 当前版本真机验证。** registry 声明 EP2/EP8，但当前 config 默认 EP8。
4. **P2：补充独立 Dispatch/Combine layout correctness。** 当前只能通过 L3 完整 MoE 输出和梯度间接验证。
5. **P2：验证动态 Token shape 和 workspace resize 生命周期。** 当前 registry 已将该能力标记为未适配。
6. **P3：如果目标是评估生产级 SGLang 路径，增加 async event/overlap、长序列、更多 EP size 和更真实的 routing trace。**

---

## 参考资料

- [`cann_mc2.md`](./cann_mc2.md)
- [`deepep_sglang/demo.py`](../04_scripts/operators/vendor/ascendep/ep/deepep_sglang/demo.py)
- [`allgather_hccl/demo.py`](../04_scripts/operators/vendor/ascendep/ep/allgather_hccl/demo.py)
- [`runner.py`](../04_scripts/operators/vendor/ascendep/ep/runner.py)
- [`deepep_sglang/README.md`](../04_scripts/operators/deepep_sglang/README.md)
- [`deepep_sglang/backend.py`](../04_scripts/operators/deepep_sglang/backend.py)
- [`ascendep.py`](../04_scripts/operators/ascendep.py)
- [`registry.yaml`](../04_scripts/operators/registry.yaml)
- [`dependencies/manifest.yaml`](../04_scripts/dependencies/manifest.yaml)
- [DeepEP pinned source: `deep_ep/backends/mesh_clos/buffer.py`](https://github.com/lueelu/DeepEP/blob/83252a54d2363734a706a7dd8368bebc3094af5a/deep_ep/backends/mesh_clos/buffer.py)
- [DeepEP-Ascend API and training usage](https://github.com/deepseek-ai/DeepEP-Ascend)
- [SGLang Expert Parallelism architecture](https://github.com/sgl-project/sglang/blob/main/docs/advanced_features/expert_parallelism.md)
