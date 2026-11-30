# FSDPTurbo AllGather EP

记录 FSDPTurbo `all_gather_experts_forward_fn` 的专家并行数据流、HCCL 通信、GroupedMatmul、前反向和 Benchmark 接入方式。

本文沿用 `cann_mc2.md` 的 12 节结构。重点区分三层实现：

1. **FSDPTurbo 原生 EP 实现**：负责 AllGather、专家筛选、Token 重排、专家计算、Unpermute 和 ReduceScatter。
2. **Ascend NPU 算子实现**：负责 MoE Token Permute/Unpermute 和 GroupedMatmul 的设备算子。
3. **infra Benchmark 适配层**：负责把统一 Benchmark 的输入、权重和测试配置接入 FSDPTurbo 原生入口。

> **核心结论**：`all_gather_experts_forward_fn` 是一个完整的 routed-MoE Expert 前向函数，不是单独的 AllGather 通信算子。每个 EP Rank 收集 EP 组内全部 Token 和路由信息，只计算自己持有的专家，再通过 `Unpermute + ReduceScatter(SUM)` 合并所有 Rank 的专家贡献。它采用的是 **AllGather + 本地专家计算 + ReduceScatter**，不是 AllToAll，也不是 MC2 的通信与 GMM 融合算子。

---

## 1. 项目定位及源码地址

### 1.1 项目定位

`allgather_fsdpturbo` 是 FSDPTurbo Expert Parallelism（EP）中的一种 Dispatcher 实现。其设计思路是：

- 每个 Rank 只持有一部分专家权重；
- 每个 Rank 将 EP 组内所有 Rank 的 Token、Top-K Expert ID 和 Router Weight 收集到本地；
- 每个 Rank 从全局路由结果中筛选出属于本地专家的 Token；
- 使用本地专家权重完成 Gate/Up、激活和 Down；
- 将本地专家计算结果恢复到全局 Token 顺序；
- 通过 ReduceScatter(SUM) 把各 Rank 计算的局部专家贡献合并，并返回原始 Token 所属 Rank。

它与以下实现需要区分：

| 实现 | 通信方式 | 专家计算 | 主要特点 |
| --- | --- | --- | --- |
| `allgather_fsdpturbo` | AllGather + ReduceScatter | FSDPTurbo GroupedMatmul | 每个 Rank 都持有完整 Token Batch，只计算本地专家 |
| `allgather_hccl` | AllGather + ReduceScatter | Python 循环 + Linear + index_add | 便于作为参考实现，专家计算较为展开 |
| `alltoall_fsdpturbo` | AllToAll | FSDPTurbo GroupedMatmul | Token 按目标专家 Rank 分发 |
| `mc2_fsdpturbo` | MC2 AllToAllV/GMM 融合路径 | CANN 融合算子 | 通信和专家计算通过专用融合接口执行 |

**注意：这里的 AllGather 是激活和路由信息的 AllGather，不是 FSDP 参数 AllGather。** 专家权重仍然由对应 Rank 持有，不会在这个函数里 AllGather 到所有 Rank。

### 1.2 源码地址与版本

| 内容 | 路径 / 版本 | 说明 |
| --- | --- | --- |
| FSDPTurbo 原生入口 | `fsdp_turbo/distributed/expert_parallel/dispatcher_all_gather.py` | `all_gather_experts_forward_fn` 主流程 |
| 通信与 Autograd | `fsdp_turbo/distributed/expert_parallel/comm.py` | AllGather、ReduceScatter 及其反向 |
| 专家计算公共逻辑 | `fsdp_turbo/distributed/expert_parallel/dispatcher.py` | `experts_computation`、GroupedMatmul 和激活 |
| EP 初始化与 Dispatcher 注册 | `fsdp_turbo/distributed/expert_parallel/expert_parallel.py` | 专家权重分片、Forward 替换和 Dispatcher 选择 |
| NPU Permute/Unpermute | `fsdp_turbo/ops/npu/permute.py` | `torch_npu.npu_moe_token_permute/unpermute` |
| NPU GroupedMatmul | `fsdp_turbo/ops/npu/grouped_matmul.py` | `torch_npu.npu_grouped_matmul` 及显式 Autograd |
| 上游适配器 | `penn513/ascendep/ep/allgather_fsdpturbo/demo.py` | 将测试层输入适配到 FSDPTurbo 原生函数 |
| infra 当前适配器 | `ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/allgather_fsdpturbo/demo.py` | 已 vendoring 的适配器副本 |
| infra Benchmark Backend | `ascend_ep/ep/04_scripts/operators/allgather_fsdpturbo/backend.py`、`operators/ascendep.py` | 接入统一 Benchmark |

版本需要区分两个不同仓库的 Pin：

- **FSDPTurbo**：上游 `ascendep` 的 EP8/EP2 实测 README 指定 `474a39a4f367fd740723238ebd3e4695f8c3f26c`。
- **ascendep 适配器**：当前 infra 的 vendored 来源为 `penn513/ascendep` commit `24ff84d3ab8c01e1e2071802465173e624e1f89d`。

前者是 FSDPTurbo 核心依赖版本，后者是适配器代码版本，不应混为一个 Commit。

源码链接：

- [FSDPTurbo dispatcher_all_gather.py（指定 Commit）](https://gitcode.com/Ascend/FSDPTurbo/blob/474a39a4f367fd740723238ebd3e4695f8c3f26c/fsdp_turbo/distributed/expert_parallel/dispatcher_all_gather.py)
- [FSDPTurbo comm.py](https://gitcode.com/Ascend/FSDPTurbo/blob/474a39a4f367fd740723238ebd3e4695f8c3f26c/fsdp_turbo/distributed/expert_parallel/comm.py)
- [FSDPTurbo dispatcher.py](https://gitcode.com/Ascend/FSDPTurbo/blob/474a39a4f367fd740723238ebd3e4695f8c3f26c/fsdp_turbo/distributed/expert_parallel/dispatcher.py)
- [FSDPTurbo expert_parallel.py](https://gitcode.com/Ascend/FSDPTurbo/blob/474a39a4f367fd740723238ebd3e4695f8c3f26c/fsdp_turbo/distributed/expert_parallel/expert_parallel.py)
- [infra allgather_fsdpturbo README](../04_scripts/operators/allgather_fsdpturbo/README.md)
- [infra vendored demo.py](../04_scripts/operators/vendor/ascendep/ep/allgather_fsdpturbo/demo.py)

---

## 2. 支持的硬件与网络拓扑

### 2.1 硬件与通信后端

该实现面向 Ascend NPU 环境：

- 使用 `torch_npu` 提供 NPU Tensor 和设备算子；
- 使用 `torch.distributed` 建立 EP ProcessGroup；
- 在 Ascend 环境中通过 HCCL ProcessGroup 执行 AllGather、ReduceScatter；
- 使用 FSDPTurbo NPU MoE 算子执行 Token Permute、Unpermute 和 GroupedMatmul。

需要特别注意：`dispatcher_all_gather.py` 中没有直接调用 `HcclAllGather`、`HcclReduceScatter` 一类 C++/ACL 接口，而是调用 `torch.distributed`。HCCL 是 Ascend 环境下承载这些 Distributed Collective 的通信后端。

### 2.2 EP 拓扑

上游 `ascendep` 的测试入口使用：

```bash
torchrun --standalone --nproc-per-node=8 \
  ep/allgather_fsdpturbo/demo.py --output results/manual
```

测试进程通过：

```python
dist.init_process_group("hccl")
```

初始化 HCCL ProcessGroup。Demo 将 `dist.group.WORLD` 作为 EP Group，因此示例中每个进程对应一个 NPU，所有进程共同构成 EP Group。

当前 infra 的算子约束为：

| 参数 | 当前支持范围 |
| --- | --- |
| EP Size | 2、8 |
| Global Experts | 24 |
| Top-K | 6 |
| Dtype | BF16 |
| Token 分布 | 各 Rank 等长 |
| Expert Placement | 连续专家 ID 分片 |
| 激活 | SwiGLU，limit=10 |
| Benchmark 层次 | 主要为 L3 |

EP8 时：

- 全局专家数：24；
- 每个 Rank 持有：`24 / 8 = 3` 个专家；
- 每个 Rank 的本地 Token 数：4096；
- 每个 Rank Gather 后看到的全局 Token 数：`4096 × 8 = 32768`。

EP2 时，每个 Rank 持有 12 个专家。

### 2.3 当前验证范围与通用代码能力的区别

`comm.py` 实现了变长 Token 的 AllGather/ReduceScatter 分支，但当前 infra Benchmark Registry 对 `allgather_fsdpturbo` 的约束是 `equal_tokens`，EP2/EP8，BF16，24 Experts，Top-6 和 contiguous placement。

因此：

- **代码层面**：通信 helper 具备处理不同 Rank Token 数的逻辑；
- **当前 Benchmark 层面**：不代表变长 Token、EP16/32/64/128 已完成该 Backend 的验证；
- **当前实测证据**：不能把 EP8 历史结果外推成任意 EP 规模或多机场景结论。

---

## 3. 接口与输入输出

### 3.1 原生函数签名

入口位于 `dispatcher_all_gather.py`：

```python
all_gather_experts_forward_fn(
    hidden_states,
    top_k_index,
    top_k_weights,
    weights,
    num_global_experts,
    expert_ids_per_ep_rank,
    ep_group,
    fused,
    act_fn=None,
    act_limit=None,
    act_alpha=None,
    ep_balance_strategy=None,
    quant_config=None,
    expert_module=None,
    **kwargs,
)
```

### 3.2 输入参数

| 参数 | 典型形状 | 含义 |
| --- | --- | --- |
| `hidden_states` | `[T_local, H]` | 当前 Rank 的 Token Hidden States |
| `top_k_index` | `[T_local, K]` | 每个 Token 选择的全局 Expert ID |
| `top_k_weights` | `[T_local, K]` | 每个 Token 对应的 Top-K Router Weight |
| `weights[0]` | `[E_local, 2F, H]` | 本地专家 Gate/Up 权重 |
| `weights[1]` | `[E_local, H, F]` | 本地专家 Down 权重 |
| `num_global_experts` | 标量 | 全局专家数 |
| `expert_ids_per_ep_rank` | `[E]` | 通用 Dispatcher 接口中的专家映射参数 |
| `ep_group` | ProcessGroup | 专家并行通信组 |
| `fused` | bool | 是否走设备融合算子路径 |
| `act_limit` | 标量或 None | SwiGLU 限幅参数 |
| `ep_balance_strategy` | 对象或 None | 可选的专家负载均衡策略 |

这里的 `T_local` 是当前 Rank 的 Token 数，`E_local = E / EP` 是每个 Rank 持有的本地专家数。

### 3.3 Demo 的实际调用

上游和 infra vendored 的 `demo.py` 都使用相同的核心适配逻辑：

```python
def forward(layer, x, ids, weights):
    return all_gather_experts_forward_fn(
        x,
        ids.int(),
        weights,
        (layer.gate_up_proj, layer.down_proj),
        layer.num_global_experts,
        layer.expert_ids_per_ep_rank,
        dist.group.WORLD,
        fused=True,
        act_limit=layer.limit,
        ep_balance_strategy=None,
    )
```

由此可以确认当前适配路径的关键配置：

- `top_k_index` 转成 int32；
- `fused=True`；
- 激活限幅使用 `layer.limit`，测试值为 10；
- `ep_balance_strategy=None`，即当前测试没有启用动态专家复制/负载均衡；
- `quant_config` 未传入，走普通 BF16 专家计算路径。

`expert_ids_per_ep_rank` 虽然作为公共 Dispatcher 参数传入，但在当前 `all_gather_experts_forward_fn` 主体中没有被读取。该函数直接通过 `ep_rank` 和 `num_experts_local` 计算连续本地专家范围。

### 3.4 输出

函数返回：

```text
hidden_states: [T_local, H]
```

输出：

- 与输入 Token 的 Rank 归属一致；
- Token 顺序恢复为当前 Rank 原始顺序；
- 已完成 Top-K Expert 贡献的加权求和；
- 不需要调用者再做一次额外的专家 Combine。

该入口不负责 Router 本身的计算。它接收 Router 已经计算好的 `top_k_index` 和 `top_k_weights`，负责 Router 之后的 EP 专家计算和结果归并。

---

## 4. 软件架构

### 4.1 FSDPTurbo 原生模型接入

FSDPTurbo 的常规模型接入链路如下：

```text
expert_parallelize_modules(...)
        │
        ├── 找到需要启用 EP 的 Expert Module
        │
        ├── 计算 num_global_experts / num_local_experts
        │
        ├── 将专家权重按 EP 维度 Shard(0)
        │
        ├── distribute_experts_module(...)
        │
        └── get_experts_forward_fn(dispatcher="allgather")
                    │
                    ▼
           all_gather_experts_forward_fn
                    │
                    ▼
           替换 Expert Module.forward
```

`expert_parallel.py` 中的关键逻辑：

1. 读取全局专家数；
2. 要求专家数能够被 EP Size 整除；
3. 计算每个 Rank 的本地专家数；
4. 按 `Shard(0)` 将专家权重分布到 EP Mesh；
5. 当 `dispatcher == "allgather"` 时，选择 `all_gather_experts_forward_fn`；
6. 将包装后的 EP Forward 绑定到专家 Module。

这意味着专家权重本身是按专家维度分片的，AllGather 只负责收集输入 Token 和路由信息。

### 4.2 当前 Benchmark 的适配链路

当前 infra 不直接在 Benchmark 层重写 FSDPTurbo 的算法，而是复用 vendored adapter：

```text
run_benchmark.py
      │
      ▼
operators/allgather_fsdpturbo/benchmark.py
      │
      ▼
single_operator("allgather_fsdpturbo")
      │
      ▼
operators/allgather_fsdpturbo/backend.py
      │
      ▼
AscendEPBackend
      │
      ├── source_info() 校验 vendored 来源和 Commit
      ├── 导入 ep.allgather_fsdpturbo.demo
      ├── prepare() 构造 layer 适配对象
      └── moe_forward()
              │
              ├── cat(w_gate, w_up)
              └── demo.forward(...)
                        │
                        ▼
              all_gather_experts_forward_fn
```

其中：

- `operators/ascendep.py` 负责选择 vendored adapter；
- 默认使用 `operators/vendor/ascendep/`，不需要运行时 Clone 外部 ascendep；
- `EP_ASCENDEP_ROOT` 是可选开发覆盖入口，覆盖目录必须与固定 Commit 一致且 `ep/` 下没有未提交修改；
- FSDPTurbo 本身仍然是独立运行依赖，vendored 的只是 ascendep 适配器，不是整个 FSDPTurbo 核心库。

### 4.3 当前适配器的权重拼接

`AscendEPBackend.moe_forward()` 中会执行：

```python
self.layer.gate_up_proj = torch.cat(
    (work.w_gate, work.w_up), dim=1
)
```

这是为了把统一 Benchmark 中分开的 Gate 和 Up 权重拼成 FSDPTurbo 入口需要的 `[E_local, 2F, H]` 布局。

该拼接在每次调用时执行，使拼接结果保留当前权重的 Autograd Graph，避免把一次性缓存的拼接结果错误地复用于后续梯度计算。

---

## 5. 底层通信模型

### 5.1 通信原语

FSDPTurbo 的 `comm.py` 封装了两个可微通信原语：

| 原语 | Forward | Backward |
| --- | --- | --- |
| `_GatherTokens` | AllGather | ReduceScatter(SUM) |
| `_ReduceScatterTokens` | ReduceScatter(SUM) | AllGather |

公共接口：

```python
allgather_tokens_in_ep(input_, ep_group)
reduce_scatter_tokens_in_ep(input_, ep_group)
```

因此通信不是简单地调用一次 `dist.all_gather` 就结束，而是通过 `torch.autograd.Function` 将前向通信和反向通信配对。

### 5.2 Rank Token 长度同步

代码通过 `set_ep_rank_seq_lens()` 收集每个 EP Rank 的本地 Token 数：

```text
Rank 0: T0
Rank 1: T1
...
Rank P-1: TP-1
       │
       ▼
AllGather(length)
       │
       ▼
[T0, T1, ..., TP-1]
```

收集后的长度列表保存在进程内的 `EP_RANK_SEQ_LENS`，后续三个输入 AllGather 和最终 ReduceScatter 共用该长度信息。

### 5.3 等长 Token 路径

当所有 Rank 的 Token 数相同时：

```python
dist.all_gather_into_tensor(...)
```

将每个 Rank 的输入沿第 0 维拼接：

```text
Rank 0: [T, H]
Rank 1: [T, H]
Rank 2: [T, H]
...
        │
        ▼
AllGather
        │
        ▼
[EP × T, H]
```

三个被收集的主要输入是：

1. `top_k_index`
2. `top_k_weights`
3. `hidden_states`

其中 `top_k_index` 在普通路径下放在 `torch.no_grad()` 中收集，因为整数路由索引不需要梯度。

### 5.4 变长 Token 路径

如果各 Rank Token 数不同：

- AllGather 为每个 Rank 按其真实 Token 数分配接收 Tensor；
- 使用 list-based `dist.all_gather`；
- 再沿第 0 维 `torch.cat`；
- ReduceScatter 时按 `EP_RANK_SEQ_LENS` 对完整输出切分；
- 使用 list-based `dist.reduce_scatter`。

因此从通信 helper 的代码设计看，它不要求所有 Rank 的 Token 数必须相同。但当前 infra Benchmark Registry 仍将该算子的验证约束设为 `equal_tokens`，二者不能混为一谈。

### 5.5 ReduceScatter 的语义

各 Rank 计算出的都是全局 Token 的局部专家贡献：

```text
Rank 0: 所有 Token 的 Expert 0..2 贡献
Rank 1: 所有 Token 的 Expert 3..5 贡献
...
Rank 7: 所有 Token 的 Expert 21..23 贡献
```

ReduceScatter 对这些结果做 SUM，并按原始 Token 所属 Rank 切分：

```text
Global Contributions
       │
       ▼
ReduceScatter(SUM)
       │
       ├── Rank 0: 原始 T0 个 Token 的完整 MoE 输出
       ├── Rank 1: 原始 T1 个 Token 的完整 MoE 输出
       └── ...
```

因此 ReduceScatter 同时完成了两个工作：

- 跨 Rank 汇总不同专家产生的部分结果；
- 将结果分发回原始 Token 所属 Rank。

---

## 6. Dispatch 数据流

### 6.1 输入数据

每个 Rank 起始时拥有：

```text
hidden_states: [T_local, H]
top_k_index:   [T_local, K]
top_k_weights: [T_local, K]
```

例如 EP8：

```text
Rank 0: 4096 个 Token
Rank 1: 4096 个 Token
...
Rank 7: 4096 个 Token
```

### 6.2 AllGather 全局输入

每个 Rank 收集 EP 组所有 Rank 的输入：

```text
hidden_states:
    [4096 × 8, 7168] = [32768, 7168]

top_k_index:
    [32768, 6]

top_k_weights:
    [32768, 6]
```

此时每个 Rank 都可以看到整个 EP Batch 的 Token 和路由结果。

注意：这并不意味着每个 Rank 都计算所有专家。每个 Rank 仍然只计算自己的本地专家。

### 6.3 计算本地 Expert 范围

代码使用：

```python
ep_rank = dist.get_rank(ep_group)

start_expert_id = num_experts_local * ep_rank
end_expert_id = num_experts_local * (ep_rank + 1)
```

EP8、24 个专家时：

| Rank | 本地 Expert ID |
| --- | --- |
| 0 | 0、1、2 |
| 1 | 3、4、5 |
| 2 | 6、7、8 |
| 3 | 9、10、11 |
| 4 | 12、13、14 |
| 5 | 15、16、17 |
| 6 | 18、19、20 |
| 7 | 21、22、23 |

### 6.4 筛选本地路由

对 Gather 后的全局 `top_k_index`，当前 Rank 判断每个路由是否属于本地专家：

```python
mask = (
    (top_k_index >= start_expert_id)
    & (top_k_index < end_expert_id)
)
```

本地 Expert ID 减去 `start_expert_id`，转成从 0 开始的本地 ID。

不属于本地专家的路由统一改成 Dummy Expert ID：

```python
top_k_index = torch.where(
    mask,
    top_k_index - start_expert_id,
    num_experts_local,
)
```

例如 Rank 0 的本地专家是 0、1、2：

```text
原始全局 Expert ID:  [0, 4, 1, 18, 2, 7]
Rank 0 remap 后:     [0, 3, 1, 3, 2, 3]
                         ▲
                    Dummy Expert
```

Dummy Expert 的作用是将不属于当前 Rank 的路由排到排列结果的末尾，后续不参与 GroupedMatmul。

### 6.5 统计每个本地专家的 Token 数

代码通过：

```python
tokens_per_expert = (
    get_num_global_tokens_per_local_expert(
        top_k_index, num_global_experts
    )[:num_experts_local]
)
```

统计当前 Rank 每个本地专家收到的路由数。

默认实现使用 `torch.histc`；设置 `EP_BINCOUNT_DISPATCH=1` 时使用 `torch.bincount`。

这里统计的是 **Token-Expert Route 数量**，不是去重后的 Token 数。同一个 Token 如果 Top-K 中有多个专家属于当前 Rank，就会在当前 Rank 被复制成多条专家输入。

### 6.6 Permute：按 Expert 排列 Token

调用：

```python
permuted_local_hidden_states, inverse_map = permute(
    hidden_states,
    top_k_index.to(torch.int32),
    use_eager=not fused,
)
```

Permute 会根据 Expert ID 对 Token 路由进行排列：

```text
输入 Token × TopK Route
        │
        ▼
按 Expert ID 排序
        │
        ▼
Expert 0 的 Token
Expert 1 的 Token
Expert 2 的 Token
Dummy Expert 的 Token
```

因为 Dummy Expert ID 大于所有本地真实专家 ID，所以 Dummy 路由被排在末尾。

接下来：

```python
num_local_tokens = int(tokens_per_expert.sum().item())
permuted_local_hidden_states = (
    permuted_local_hidden_states[:num_local_tokens]
)
```

只保留真实本地专家对应的 Token 行，跳过 Dummy 路由。

EP8 均衡场景中：

- 全局 Token 数：32768；
- Top-K：6；
- 全部路由行数：196608；
- 每个全局专家的路由数：8192；
- 每个 Rank 有 3 个专家；
- 每个 Rank 实际计算行数：`8192 × 3 = 24576`。

这一步是 AllGather 算法的关键：每个 Rank 收集全部 Token，但只对本地专家对应的路由执行专家计算。

---

## 7. Combine 数据流

### 7.1 本地专家只产生部分贡献

每个 Rank 计算完成后，输出只包含本地专家对应的有效路由结果。

例如 Rank 0 只计算 Expert 0、1、2，其他专家的贡献在 Rank 0 上不存在。

此时输出还是按 Expert 排列后的 Token-Expert 顺序，不能直接作为最终 MoE 输出。

### 7.2 恢复 Dummy 路由对应的零结果

由于前面只保留了真实本地专家的 Token 行，但 `inverse_map` 仍对应完整路由集合，因此需要恢复缺失的 Dummy 路由行：

```python
num_dropped_tokens = (
    inverse_map.numel() - hidden_states.shape[0]
)

if num_dropped_tokens:
    hidden_states = torch.cat(
        [
            hidden_states,
            hidden_states.new_zeros(
                (num_dropped_tokens, hidden_states.shape[-1])
            ),
        ],
        dim=0,
    )
```

这里补的是零贡献，不会改变 MoE 数学结果。

同时，保持完整的逆映射结构，使 Unpermute 和其 Autograd 反向能够继续使用完整路由映射。

### 7.3 Unpermute：恢复 Token 顺序并应用 Router Weight

调用：

```python
unpermuted_local_hidden_states = unpermute(
    hidden_states,
    inverse_map,
    probs=top_k_weights,
    use_eager=not fused,
)
```

这一步完成：

1. 根据逆映射恢复原始 Token-TopK 顺序；
2. 将每个 Expert 的输出乘以对应 Router Weight；
3. 将同一个 Token 的 Top-K 专家贡献求和。

数学上，对 Rank \(r\) 的本地专家集合 \(E_r\)，其局部贡献为：

\[
y_t^{(r)}
=
\sum_{k:\,e_{t,k}\in E_r}
p_{t,k}\cdot f_{e_{t,k}}(x_t)
\]

其中：

- \(x_t\)：Token Hidden；
- \(e_{t,k}\)：第 \(k\) 个路由专家；
- \(p_{t,k}\)：对应 Router Weight；
- \(f_e\)：Expert MLP；
- \(E_r\)：当前 Rank 持有的专家集合。

Unpermute 输出形状恢复为：

```text
[EP × T_local, H]
```

其中非本地专家的贡献为零。

### 7.4 ReduceScatter：汇总所有 Rank 的专家结果

最后：

```python
hidden_states = reduce_scatter_tokens_in_ep(
    unpermuted_local_hidden_states,
    ep_group=ep_group,
)
```

每个 Rank 的 Unpermute 结果在相同全局 Token 位置上对齐。ReduceScatter 对所有 Rank 的贡献做 SUM：

\[
y_t = \sum_{r=0}^{EP-1} y_t^{(r)}
\]

得到：

\[
y_t =
\sum_{k=1}^{K}
p_{t,k}\cdot f_{e_{t,k}}(x_t)
\]

最终每个 Rank 只拿回属于自己原始 Token 的输出：

```text
[EP × T_local, H]
        │
        ▼
ReduceScatter(SUM)
        │
        ▼
[T_local, H]
```

**所以这里的 Combine 并不是 AllToAll Combine，而是 Unpermute 加权归并后，通过 ReduceScatter 完成跨 Rank 汇总。**

---

## 8. 专家计算及通算融合机制

### 8.1 完整专家 MLP

`all_gather_experts_forward_fn` 调用：

```python
hidden_states = experts_computation(
    permuted_local_hidden_states,
    tokens_per_expert,
    gate_up_weights,
    down_weights,
    fused,
    act_fn=act_fn,
    act_limit=act_limit,
    act_alpha=act_alpha,
    ...
)
```

因此该函数包含完整的本地专家计算，不只是通信。

`experts_computation` 的普通 BF16 路径为：

```text
Permuted Hidden
      │
      ▼
GroupedMatmul(Gate + Up)
      │
      ▼
SwiGLU / Clipped SwiGLU
      │
      ▼
GroupedMatmul(Down)
      │
      ▼
Local Expert Output
```

### 8.2 GroupedMatmul 的输入布局

Gate/Up 权重：

```text
[E_local, 2F, H]
```

Down 权重：

```text
[E_local, H, F]
```

GroupedMatmul 输入：

```text
permuted_tokens: [sum(tokens_per_expert), H]
tokens_per_expert: [E_local]
weights: [E_local, output_dim, input_dim]
```

`tokens_per_expert` 告诉 GMM 每个专家对应多少行 Token。

例如：

```text
tokens_per_expert = [8192, 8192, 8192]
```

GMM 会将输入的连续 Token 区间分别与三个专家权重做矩阵乘法，不需要 Python 逐专家循环。

### 8.3 激活函数

当前 Demo 设置：

```python
fused=True
act_limit=10.0
```

没有传入 `act_alpha` 和自定义 `act_fn`，因此默认走限幅 SwiGLU。

其语义为：

\[
g' = \min(g, 10)
\]

\[
u' = \operatorname{clamp}(u,-10,10)
\]

\[
\operatorname{SwiGLU}(g,u)=\operatorname{SiLU}(g')\cdot u'
\]

然后执行 Down Projection。

### 8.4 Ascend NPU 设备算子

当 `fused=True` 时，`use_eager=not fused` 为 False，FSDPTurbo 的 MoE 算子包装层会选择当前设备对应的 NPU 实现。

| 操作 | NPU 实现 | 作用 |
| --- | --- | --- |
| Permute | `torch_npu.npu_moe_token_permute` | 按专家路由重排 Token |
| Unpermute | `torch_npu.npu_moe_token_unpermute` | 恢复路由顺序、加权和归并 |
| GroupedMatmul | `torch_npu.npu_grouped_matmul` | 多专家分组矩阵乘 |

其中 GroupedMatmul 在 FSDPTurbo 中封装了自定义 `torch.autograd.Function`：

- Forward：调用 `npu_grouped_matmul`；
- Input Gradient：通过 GroupedMatmul 计算输入梯度；
- Weight Gradient：通过转置后的矩阵乘计算专家权重梯度。

### 8.5 是否属于通信与计算融合？

需要准确区分两种“融合”：

- **算子级融合/加速**：`fused=True` 让 Permute、Unpermute、GroupedMatmul 选择 NPU 设备算子；
- **通信与计算融合**：AllGather/ReduceScatter 与 GMM 是否由同一个专用算子或流水机制融合执行。

当前 `allgather_fsdpturbo` 属于前者，不属于后者。

它的通信仍然是独立的 `torch.distributed` Collective，专家计算是独立的 NPU MoE 算子调用。当前 Demo 没有像 MC2 那样把 AllToAllV 与 GMM 合并为一个 CANN 融合接口，也没有在该入口中实现显式的通信/计算流水重叠。

---

## 9. 训练反向实现

### 9.1 AllGather 的反向

前向：

\[
X_{\mathrm{global}} = \operatorname{AllGather}(X_{\mathrm{local}})
\]

反向：

\[
dX_{\mathrm{local}}
=
\operatorname{ReduceScatterSUM}(dX_{\mathrm{global}})
\]

FSDPTurbo 的 `_GatherTokens.backward()` 正是调用 ReduceScatter。

原因是每个 Rank 都基于同一份 Gather 后的输入计算本地专家贡献，因此原始 Token 的梯度需要汇总所有 Rank 的贡献。

### 9.2 ReduceScatter 的反向

前向：

\[
Y_{\mathrm{local}}
=
\operatorname{ReduceScatterSUM}(Y_{\mathrm{global}})
\]

反向：

\[
dY_{\mathrm{global}}
=
\operatorname{AllGather}(dY_{\mathrm{local}})
\]

FSDPTurbo 的 `_ReduceScatterTokens.backward()` 调用 AllGather。

这样每个专家 Rank 在反向计算时都能得到对应全局 Token 的输出梯度。

### 9.3 专家计算反向

GroupedMatmul 的自定义 Autograd 实现两类梯度：

输入梯度：

\[
dX = dY \cdot W
\]

权重梯度：

\[
dW = X^T \cdot dY
\]

Gate/Up 和 Down 两次 GMM 分别计算其输入和权重梯度。激活函数通过 PyTorch Autograd 传递梯度。

### 9.4 Router Weight 梯度

Router Weight 在 Unpermute 中参与：

\[
y_t = \sum_k p_{t,k} \cdot h_{t,k}
\]

因此反向会计算：

\[
\frac{\partial L}{\partial p_{t,k}}
=
\left\langle
\frac{\partial L}{\partial y_t}, h_{t,k}
\right\rangle
\]

`top_k_index` 是整数索引，不参与梯度；`top_k_weights` 是可微输入。

### 9.5 完整反向通信顺序

从整体 Autograd 依赖看：

```text
ReduceScatter Forward
        │
        ▼
ReduceScatter Backward = AllGather
        │
        ▼
Unpermute Backward
        │
        ▼
Down GMM Backward
        │
        ▼
Activation Backward
        │
        ▼
Gate/Up GMM Backward
        │
        ▼
Permute Backward
        │
        ▼
Input/Router Weight AllGather Backward
        │
        ▼
ReduceScatter
```

其中 `top_k_index` 在普通路径下通过 `torch.no_grad()` 收集，不需要对路由 ID 反传。

### 9.6 正确性覆盖

上游独立 Demo 的小规模校验会比较：

- MoE 输出；
- Input Gradient；
- Router Weight Gradient；
- Gate/Up Weight Gradient；
- Down Weight Gradient；
- 一步 SGD 更新结果。

当前 infra 的 `common.validation.validate_moe()` 也会按实际输入规模选择 CPU FP32 Oracle 或 Collective Reference，并比较输出、输入梯度、路由权重梯度以及 Gate/Up/Down 梯度。

---

## 10. 通信量与显存消耗分析

### 10.1 示例参数

使用上游 EP8 目标场景：

| 参数 | 数值 |
| --- | --- |
| EP | 8 |
| 每 Rank Token | 4096 |
| Global Token | 32768 |
| Hidden Size | 7168 |
| Intermediate Size | 3072 |
| Global Experts | 24 |
| Top-K | 6 |
| Local Experts | 3 |
| Dtype | BF16 |

以下估算只计算 Tensor 原始数据大小，不包括 NPU Workspace、Autograd 保存张量、通信临时缓冲和分配器碎片。

### 10.2 Gather 后的主要 Tensor

BF16 每个元素 2 Bytes，int32 每个元素 4 Bytes。

| Tensor | 形状 | 单 Rank 大小 |
| --- | --- | ---: |
| 本地 Hidden | `[4096, 7168]` | 56 MiB |
| Gather Hidden | `[32768, 7168]` | 448 MiB |
| Gather Expert ID | `[32768, 6]`，int32 | 0.75 MiB |
| Gather Router Weight | `[32768, 6]`，BF16 | 0.375 MiB |

主要通信负载是 Hidden States，路由 ID 和 Router Weight 的数据量相对较小。

EP8 时，每个 Rank 的 Gather Hidden 输出为 448 MiB，其中本地数据为 56 MiB，来自其他 7 个 Rank 的远端数据合计为 392 MiB。实际链路传输量和算法细节由 HCCL Collective 实现决定。

### 10.3 Permute 的 Token 扩展

Gather 后共有：

\[
32768 \times 6 = 196608
\]

条 Token-Expert 路由。

如果按照 `num_out_tokens=None` 的完整路由展开形式分配 Permute 输出，其形状上界为：

```text
[196608, 7168]
```

BF16 数据大小约为：

\[
196608 \times 7168 \times 2
= 2.625\ \text{GiB}
\]

而当前 Rank 实际只计算 3 个本地专家：

\[
8192 \times 3 = 24576
\]

对应的有效计算行大小为：

```text
[24576, 7168] = 336 MiB
```

源码通过普通 Tensor Slice 保留有效行，而不是重新创建一个紧凑 Tensor。由于 Slice 可能仍引用完整 Permute 底层存储，因此不能简单地认为实际显存只占 336 MiB。精确的物理分配应通过 NPU Profiler 或分配器统计确认。

### 10.4 GMM 中间 Tensor

Gate/Up 输出形状：

```text
[24576, 6144]
```

BF16 大小约 288 MiB。

Down Projection 输出：

```text
[24576, 7168]
```

BF16 大小约 336 MiB。

### 10.5 Unpermute 和输出

| Tensor | 形状 | 单 Rank 大小 |
| --- | --- | ---: |
| Unpermute 全局输出 | `[32768, 7168]` | 448 MiB |
| ReduceScatter 本地输出 | `[4096, 7168]` | 56 MiB |

因此 AllGather 路径的主要显存开销不仅是 Gather 后的全局 Hidden，还包括 Top-K 扩展后的 Permute Buffer、GMM 中间结果、Unpermute 输出及其反向需要保存的张量。

### 10.6 专家权重

EP8 时每个 Rank 有 3 个专家：

Gate/Up：

```text
[3, 6144, 7168] BF16 ≈ 252 MiB
```

Down：

```text
[3, 7168, 3072] BF16 ≈ 126 MiB
```

每 Rank 本地专家权重约 378 MiB。这些权重是本地持有的，不属于 AllGather 激活通信数据。

### 10.7 复杂度趋势

忽略路由元数据，单 Rank Gather Hidden 的逻辑大小为：

\[
EP \times T_{\mathrm{local}} \times H \times sizeof(dtype)
\]

因此每个 Rank 的 Gather Tensor 会随着 EP Size 近似线性增长。

此外，Top-K Permute 路由展开规模为：

\[
EP \times T_{\mathrm{local}} \times K
\]

对应的完整 Token 行数再乘 Hidden Size。

这意味着 AllGather 方案的主要风险是：

- EP 增大后，每 Rank 都需要持有更大的全局 Token Tensor；
- Top-K 越大，Permute 的路由展开规模越大；
- 全局 Token 数和 Hidden Size 越大，Gather/Permute/Unpermute 的显存开销越突出。

---

## 11. 技术优势与限制

### 11.1 技术优势

1. **实现简单**：不需要构造复杂的 AllToAll send/recv split。
2. **路由处理直观**：所有 Rank 都能看到完整路由信息，只需筛选本地专家。
3. **专家计算本地化**：专家权重保持分片，不需要在 Rank 间复制全部专家权重。
4. **Combine 路径统一**：每个 Rank 计算局部贡献，再通过 ReduceScatter(SUM) 完成全局合并。
5. **反向通信自动化**：通过自定义 Autograd Function 把 AllGather 与 ReduceScatter 配对。
6. **计算算子优化**：使用 NPU Token Permute/Unpermute 和 GroupedMatmul，避免 Python 逐专家循环。

### 11.2 主要限制

#### 限制一：AllGather 会在每个 Rank 复制完整 Token Batch

每个 Rank 都需要持有 EP 组的全量 Hidden 和路由信息。

EP Size 越大，单 Rank 的 Gather Tensor 越大。相较于 AllToAll 只把路由 Token 发往目标专家 Rank，AllGather 存在明显的数据冗余。

#### 限制二：通信没有与 GMM 融合

当前流程是：

```text
AllGather
  -> Permute
  -> GMM
  -> Activation
  -> GMM
  -> Unpermute
  -> ReduceScatter
```

通信与专家计算通过多个独立调用完成，不等同于 MC2 的 AllToAllV/GMM 融合路径，也没有从当前入口中看到显式通信/计算重叠机制。

#### 限制三：Top-K 扩展带来额外显存压力

每个 Token 会按 Top-K 展开成多条路由。当前实现还会保留完整逆映射，并对有效本地路由做 Slice，因此需要重点观察 Permute 的底层分配和反向临时显存。

#### 限制四：存在 Host 同步点

当前实现中可见：

- `set_ep_rank_seq_lens()` 将设备长度 Tensor 转为 Python List；
- `tokens_per_expert.sum().item()` 将设备侧计数取回 Host。

这些操作可能形成同步点。对于较小的 EP Batch 或短序列场景，Host 同步和 Collective 调度延迟可能成为不可忽略的开销。

#### 限制五：专家负载均衡在当前 Demo 中关闭

FSDPTurbo 函数有 `ep_balance_strategy` 分支，可通过 `prepare_allgather` 和 `EPBalanceWeights` 接入专家负载均衡逻辑。

但当前 `allgather_fsdpturbo/demo.py` 明确传入：

```python
ep_balance_strategy=None
```

因此当前 Benchmark 主要验证固定专家归属下的 AllGather EP 路径，不应据此宣称已经验证动态热点专家复制或负载均衡能力。

#### 限制六：专家分片要求

FSDPTurbo EP 初始化要求：

```text
num_global_experts % ep_size == 0
```

当前 AllGather 函数还按 Rank 连续区间计算本地专家范围。因此当前路径依赖连续专家 ID 分片，不能把任意非连续专家放置直接套入此实现。

#### 限制七：Benchmark 适用范围有限

当前 infra Registry 约束为：

- EP2/EP8；
- BF16；
- 24 个专家；
- Top-6；
- 等长 Token；
- 连续专家放置；
- SwiGLU limit=10。

当前不覆盖动态 Token Shape、Concurrent、Recompute 等场景，也不提供通用的异步 Dispatch/Combine、量化 Dispatch 或独立 Fused 通信算子接口。

### 11.3 与 AllToAll 的取舍

| 对比项 | AllGather FSDPTurbo | AllToAll FSDPTurbo |
| --- | --- | --- |
| 输入通信 | 全量 Token 广播到每个 EP Rank | 按目标专家 Rank 分发路由 Token |
| 本地计算 | 只计算本地专家 | 只计算接收的本地专家 |
| Combine | Unpermute + ReduceScatter | 逆向 AllToAll + Unpermute |
| 数据冗余 | 每 Rank 持有全局 Token | 只接收路由到本 Rank 的 Token |
| 路由与 Split | 不需要 AllToAll split 元数据 | 需要计算发送/接收数量和排列 |
| 主要风险 | 全局激活复制、显存和通信随 EP 扩大 | 路由重排、变长交换、通信调度开销 |

不能只根据 AllGather 的调用数量少就判断其性能更好。需要在相同 EP、Token 数、Top-K、Hidden Size、dtype、权重布局和正确性阈值下对比 E2E 前反向。

---

## 12. 性能测试结果及待解决问题

### 12.1 上游独立 Demo 的测试方式

上游 `ep/allgather_fsdpturbo/README.md` 使用 FSDPTurbo 固定 Commit，并通过：

```bash
torchrun --standalone --nproc-per-node=8 \
  ep/allgather_fsdpturbo/demo.py --output results/manual
```

测试入口调用 `ep.runner.run()`。

Runner 主要执行：

1. EP2/EP8 多 Rank 初始化；
2. 构造每 Rank Token、Top-K 路由、Router Weight 和本地专家权重；
3. 小形状对比独立 CPU FP32 Oracle；
4. 大形状对比 `allgather_hccl` 参考实现；
5. 比较输出和梯度；
6. 校验一步 SGD 更新；
7. 预热后分别统计 Forward、Backward 和 Forward+Backward；
8. 可选采集 NPU Profiler Trace。

原始 Runner 默认：

| 参数 | 数值 |
| --- | --- |
| Warmup | 20 |
| Samples | 50 |
| Small Shape | `[64, 512, 256]` |
| Target Shape | `[4096, 7168, 3072]` |
| Global Experts | 24 |
| Top-K | 6 |
| Dtype | BF16 |
| Relative L2 阈值 | 0.035 |

Runner 汇总各 Rank 的最大耗时，再统计 P50/P95，避免只看 Rank 0 而忽略慢 Rank。

### 12.2 当前 infra Benchmark 接入

当前 infra 中：

- `operators/allgather_fsdpturbo/config.yaml` 继承 `ep8_bf16.yaml`；
- `backend.py` 使用 `AscendEPBackend`；
- `benchmark.py` 通过 `single_operator("allgather_fsdpturbo")` 接入统一 Controller；
- Adapter 代码来自 vendored `operators/vendor/ascendep/`；
- FSDPTurbo 本身通过依赖环境安装，不需要在运行时 Clone ascendep 仓库。

当前 README 将该算子标记为 `historical_verified`，历史报告覆盖 950DT EP8。当前框架运行仍应重新执行正确性和性能测试，不能把历史验证状态当作当前代码的自动通过结果。

### 12.3 当前 Benchmark 能力范围

当前算子 README 声明：

- 支持 L1 `COMM-010`；
- 支持 L3 `LAYER-007`、`MOE-001`、`MOE-002`、`MOE-003`、`MOE-005`、`MOE-006`、`MOE-008`；
- 不支持通用 `dispatch/combine/async_dispatch/async_combine`、量化 Dispatch、MC2 Fused 等独立接口；
- 不支持 `MOE-004` Recompute、`MOE-007` Concurrent、`MOE-009` Dynamic Shapes。

这说明该 Backend 的核心定位是 **完整 routed-MoE Layer 前反向**，而不是独立的通信原语库。

### 12.4 当前正确性验证

当前 infra 的 `common.validation.validate_moe()`：

- 当验证规模不超过 2M elements 时，使用 CPU FP32 Oracle；
- 大形状使用 Collective Reference；
- BF16 的相对 L2 阈值为 0.04；
- 比较输出、输入梯度、路由权重梯度、Gate 梯度、Up 梯度和 Down 梯度。

因此当前框架的校验覆盖不止输出和输入梯度，还包括 Router Weight 与专家权重梯度。

### 12.5 需要继续验证的问题

建议下一轮重点补充以下证据：

| 优先级 | 问题 | 验证方式 |
| --- | --- | --- |
| P0 | EP2/EP8 下 AllGather 和 ReduceScatter 的实际通信时间 | NPU Profiler 标记各 Collective，按 Rank 汇总 P50/P95 |
| P0 | Permute 全量路由展开的真实峰值显存 | 记录 Permute 前后 allocated/reserved 和 NPU Trace |
| P0 | AllGather 相比 AllToAll 的 E2E 收益 | 相同输入、权重、拓扑和正确性阈值对比 |
| P1 | `set_ep_rank_seq_lens` 是否在每个 MoE Layer 重复同步 | 追踪模型调用层级，核实是否可以将长度同步提升到模型级 |
| P1 | `.tolist()`、`.item()` 对 Host/Device 同步的影响 | 对比同步点移除或缓存前后的 Trace |
| P1 | 热点专家与极端路由分布 | 比较均衡路由、偏斜路由、空专家和负载均衡开启路径 |
| P1 | 变长 Token | 不同 Rank 使用不同 Token 数，验证 list AllGather/ReduceScatter |
| P2 | EP16/32/64/128 扩展 | 先检查专家分片和 Benchmark Registry 约束，再进行真实 NPU 验证 |
| P2 | Recompute/Concurrent | 单独验证缓存、通信重放及并发安全性 |

特别需要关注源码中的长度同步注释：长度信息应尽量在模型级建立并复用，避免每个 MoE Layer 都额外执行一次长度 AllGather。当前 `all_gather_experts_forward_fn` 的函数体包含 `set_ep_rank_seq_lens()` 调用，实际模型调用频率需要通过完整调用链确认。

### 12.6 结论

`allgather_fsdpturbo` 的主要价值是以相对直接的 AllGather/ReduceScatter 通信模式完成完整 EP MoE 前向和反向，并使用 FSDPTurbo 的 NPU Permute/Unpermute 与 GroupedMatmul 提高本地专家计算效率。

它的主要性能代价也很明确：

1. 每个 Rank 都要接收全局 Token；
2. Top-K 路由扩展会放大 Permute 的中间数据；
3. 通信与 GMM 没有在该入口中融合；
4. 长度收集和 Token 数统计存在潜在 Host 同步点。

因此它适合作为 AllGather 型 EP Layer 的实现和对比基线，但不能只凭单次 AllGather Collective 的带宽来评价其 E2E 性能。最终结论必须基于完整前向、反向、峰值显存、Rank Max 延迟以及与 AllToAll/MC2 在相同条件下的比较。

---

## 附录：关键源码阅读顺序

建议按以下顺序阅读源码：

1. `operators/vendor/ascendep/ep/allgather_fsdpturbo/demo.py`：先看 Benchmark 如何调用原生函数。
2. `fsdp_turbo/distributed/expert_parallel/dispatcher_all_gather.py`：理解完整 EP 前向流程。
3. `fsdp_turbo/distributed/expert_parallel/comm.py`：理解 AllGather/ReduceScatter 及 Autograd。
4. `fsdp_turbo/distributed/expert_parallel/dispatcher.py`：理解 `experts_computation` 和 GroupedMatmul 调用。
5. `fsdp_turbo/ops/npu/permute.py`：确认 NPU Token 重排算子。
6. `fsdp_turbo/ops/npu/grouped_matmul.py`：确认 GMM 前向和反向。
7. `fsdp_turbo/distributed/expert_parallel/expert_parallel.py`：理解模型 EP 初始化和 Dispatcher 注册。
8. `operators/ascendep.py`、`operators/allgather_fsdpturbo/backend.py`：理解当前 infra 如何接入和固定源码来源。

## 参考链接

- [infra：AllGather FSDPTurbo 算子说明](../04_scripts/operators/allgather_fsdpturbo/README.md)
- [infra：AllGather FSDPTurbo Demo](../04_scripts/operators/vendor/ascendep/ep/allgather_fsdpturbo/demo.py)
- [infra：AscendEP Backend Adapter](../04_scripts/operators/ascendep.py)
- [infra：统一 EP 算子接入矩阵](../04_scripts/operators/README.md)
- [上游 ascendep：AllGather FSDPTurbo README](https://github.com/penn513/ascendep/blob/24ff84d3ab8c01e1e2071802465173e624e1f89d/ep/allgather_fsdpturbo/README.md)
- [上游 ascendep：AllGather FSDPTurbo Demo](https://github.com/penn513/ascendep/blob/24ff84d3ab8c01e1e2071802465173e624e1f89d/ep/allgather_fsdpturbo/demo.py)
- [上游 ascendep：AllGather HCCL 对照实现](https://github.com/penn513/ascendep/blob/24ff84d3ab8c01e1e2071802465173e624e1f89d/ep/allgather_hccl/demo.py)
- [FSDPTurbo：EP Dispatcher 配置文档](https://gitcode.com/Ascend/FSDPTurbo/blob/474a39a4f367fd740723238ebd3e4695f8c3f26c/docs/zh/features/expert_parallel.md)
