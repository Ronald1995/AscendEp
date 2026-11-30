# AllGather Megatron（`allgather_megatron`）实现原理

> 本文按照 `cann_mc2.md` 的章节结构组织，分析对象是 `Ronald1995/infra`
> 中的 `allgather_megatron` benchmark adapter，以及它调用的
> Megatron-Core `MoEAllGatherTokenDispatcher`。
>
> **核心结论：** 这是一个基于 **AllGather + 本地专家筛选/排列 +
> 专家计算 + ReduceScatter** 的 L3 完整 MoE 前向/反向实现。它不是独立的
> HCCL AllGather 微基准，也不是 AlltoAll 路由实现。

------------------------------------------------------------------------

## 1. 项目定位及源码地址

### 1.1 项目定位

`allgather_megatron` 复用了 Megatron-Core 的
`MoEAllGatherTokenDispatcher`，采用 AllGather 型 MoE Token Dispatch：

1.  每个 EP rank 将本 rank 的 Token、路由概率和路由映射 AllGather 到整个
    TP×EP 通信组。
2.  每个 rank 从全局 Token 集合中筛选出分配给本 rank 本地专家的 Token。
3.  将筛选出的 Token 按本地专家分组，执行本地专家 MLP。
4.  将专家输出按原始 Token 顺序还原，并通过 ReduceScatter 汇总各 rank
    的局部专家贡献，返回原始 Token 所属 rank。

它的关键特点是：**每个 rank 都获得所有 rank 的输入
Token，但只计算自己持有的专家。**

因此，AllGather 方案避免了按目标专家进行稀疏 AlltoAll
路由的复杂性，但会复制全局 Token 数据，通信量和显存占用随 EP 规模增长。

### 1.2 在当前 benchmark 中的定位

  项目             当前定义
  ---------------- -----------------------------------------
  Benchmark 层级   L3：完整 MoE 执行
  Dispatcher       `MoEAllGatherTokenDispatcher`
  通信模式         AllGather + ReduceScatter
  设备通信后端     Ascend NPU 上的 HCCL ProcessGroup
  专家计算         本地逐专家 `torch.nn.functional.linear`
  数据类型         BF16
  专家数           24
  Top-K            6
  支持 EP          EP2、EP8
  路由             预生成的均衡路由
  反向             支持输入、路由权重和专家权重梯度

需要区分两个概念：

-   **Megatron 原生 Dispatcher**：负责 Token
    AllGather、专家筛选、排列、还原和 ReduceScatter。
-   **当前 benchmark adapter**：直接构造
    Dispatcher，并自行执行本地专家计算；它没有调用完整 Megatron
    `MoELayer.forward()` 和标准 `GroupedMLP`。

所以它是"复用 Megatron 原生 Dispatcher 的完整 MoE 算子适配"，而不是完整
Megatron 训练模型的端到端性能测试。

### 1.3 关键源码

  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  文件                                                                                                                                                                             作用
  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- ----------------------------------------
  [allgather_megatron/README.md](https://github.com/Ronald1995/infra/blob/main/ascend_ep/ep/04_scripts/operators/allgather_megatron/README.md)                                     算子定位、能力边界、测试约束

  [allgather_megatron/backend.py](https://github.com/Ronald1995/infra/blob/main/ascend_ep/ep/04_scripts/operators/allgather_megatron/backend.py)                                   注册 `AscendEPBackend`

  [allgather_megatron/benchmark.py](https://github.com/Ronald1995/infra/blob/main/ascend_ep/ep/04_scripts/operators/allgather_megatron/benchmark.py)                               调用统一 benchmark controller

  [allgather_megatron/config.yaml](https://github.com/Ronald1995/infra/blob/main/ascend_ep/ep/04_scripts/operators/allgather_megatron/config.yaml)                                 选择 EP8 BF16 配置

  [vendor/ascendep/ep/allgather_megatron/demo.py](https://github.com/Ronald1995/infra/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/allgather_megatron/demo.py)   Dispatcher 的 forward 入口

  [vendor/ascendep/ep/megatron.py](https://github.com/Ronald1995/infra/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/megatron.py)                                 初始化
                                                                                                                                                                                   Dispatcher、构造路由矩阵、执行专家计算

  [operators/ascendep.py](https://github.com/Ronald1995/infra/blob/main/ascend_ep/ep/04_scripts/operators/ascendep.py)                                                             通用适配层，负责加载 vendored adapter
                                                                                                                                                                                   和执行 forward

  [operators/registry.yaml](https://github.com/Ronald1995/infra/blob/main/ascend_ep/ep/04_scripts/operators/registry.yaml)                                                         声明能力和输入约束

  [configs/ep8_bf16.yaml](https://github.com/Ronald1995/infra/blob/main/ascend_ep/ep/04_scripts/configs/ep8_bf16.yaml)                                                             EP8、TP1、BF16、Token 数等配置
  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

上游适配代码固定在 `penn513/ascendep` commit：

`24ff84d3ab8c01e1e2071802465173e624e1f89d`

-   [上游 allgather_megatron
    目录](https://github.com/penn513/ascendep/tree/24ff84d3ab8c01e1e2071802465173e624e1f89d/ep/allgather_megatron)
-   [上游
    megatron.py](https://github.com/penn513/ascendep/blob/24ff84d3ab8c01e1e2071802465173e624e1f89d/ep/megatron.py)
-   [上游历史验证说明](https://github.com/penn513/ascendep/blob/24ff84d3ab8c01e1e2071802465173e624e1f89d/ep/allgather_megatron/README.md)

### 1.4 两条执行入口

**上游独立执行入口：**

``` bash
torchrun --standalone --nproc-per-node=8 \
  ep/allgather_megatron/demo.py --output results/manual
```

该入口通过 `ep.runner.run()` 完成数据生成、正确性验证、前向/反向计时和
profiling。

**当前 infra 统一 benchmark 入口：**

``` bash
python -m operators.allgather_megatron.benchmark \
  --config operators/allgather_megatron/config.yaml
```

当前框架通过 `AscendEPBackend.initialize()` 导入 vendored 的
`ep.allgather_megatron.demo`，再由 `AscendEPBackend.moe_forward()` 调用
`demo.forward()`。

因此，当前框架使用统一的 `common/` 和 `run_benchmark.py`
进行调度与计时；不会因为 adapter 导入了 `ep.runner.run`
就自动执行上游独立 runner 的全部逻辑。

------------------------------------------------------------------------

## 2. 支持的硬件与网络拓扑

### 2.1 硬件环境

该实现面向 Ascend NPU：

-   通过 `torch_npu` 将 PyTorch 运行环境适配到 NPU。
-   使用 `torch.distributed` ProcessGroup 进行分布式通信。
-   上游独立 runner 使用 `dist.init_process_group("hccl")` 初始化 HCCL。
-   每个 rank 对应一张 NPU。

上游历史报告验证环境为 **Ascend 950DT、EP8**。当前 infra 的依赖清单将
Megatron 依赖支持范围记录为 Ascend910B、Ascend910_93 和
Ascend950，但这不等于每种硬件和拓扑都已经完成当前版本的实测。

### 2.2 EP 与专家分布

全局配置：

``` text
num_experts = 24
top_k       = 6
```

每个 rank 持有连续的本地专家：

\[ E\_{`\text{local}`{=tex}} = `\frac{E}{EP}`{=tex} \]

    EP   每 rank 本地专家数 Rank 0 持有的专家   Rank 1 持有的专家
  ---- -------------------- ------------------- -------------------
     2                   12 0--11               12--23
     8                    3 0--2                3--5

EP8 时，rank 0--7 分别持有 8 组连续的 3 个专家。

代码中通过：

``` python
world = torch.distributed.get_world_size()
local = 24 // world
rank = ps.get_expert_model_parallel_rank()

local_expert_indices = list(
    range(rank * local, (rank + 1) * local)
)
```

构造专家分片。

### 2.3 通信组

Megatron-Core 的 AllGather Dispatcher 使用 `tp_ep_group`，即 Expert
Tensor Parallel 与 Expert Model Parallel 组合形成的通信组。

本 benchmark 的配置为：

``` text
TP = 1
EP = world_size
```

因此：

\[ \|TP `\times `{=tex}EP\| = EP \]

在当前 EP8 测试中，AllGather 和 ReduceScatter 都发生在 8 个 EP rank
构成的通信组中。

需要注意：Megatron 原生实现的通信域是 TP×EP，而不应笼统地认为该
Dispatcher 永远只使用 EP Group。当前 benchmark 的
TP=1，才使两者在本用例中相同。

### 2.4 Token 分布约束

当前 registry 声明：

-   EP 仅支持 2、8。
-   每个 rank Token 数必须相同。
-   使用默认连续专家布局。
-   BF16。
-   24 个专家、Top-6。
-   Token 数至少为 1。
-   动态形状能力尚未适配。

AllGather 要求各 rank
的输入形状能够一致地参与集合通信。当前测试不支持不同 rank 提供不同 Token
数的动态输入。

------------------------------------------------------------------------

## 3. 接口与输入输出

### 3.1 Forward 接口

`demo.py`：

``` python
from megatron.core.transformer.moe.token_dispatcher import (
    MoEAllGatherTokenDispatcher,
)
from ep.megatron import dispatch

def forward(layer, x, ids, weights):
    return dispatch(
        layer, x, ids, weights,
        MoEAllGatherTokenDispatcher
    )
```

输入含义：

  输入             Shape                含义
  ---------------- -------------------- ------------------------------------
  `x`              `[T, H]`             当前 rank 的输入 Token
  `ids`            `[T, K]`             每个 Token 选中的 K 个专家 ID
  `weights`        `[T, K]`             每个 Token 对应 K 个专家的路由权重
  `gate_up_proj`   `[E_local, 2I, H]`   本地专家 Gate/Up 权重
  `down_proj`      `[E_local, H, I]`    本地专家 Down 权重

输出：

``` text
output: [T, H]
```

输出顺序与本 rank 输入 Token 顺序一致。

### 3.2 路由矩阵构造

`ep.megatron.dispatch()` 将稀疏 Top-K 输入转换为两个稠密矩阵。

概率矩阵：

``` python
probs = weights.new_zeros((len(x), 24)).scatter(
    1, ids.long(), weights
)
```

形状：

``` text
probs: [T, 24]
```

路由映射：

``` python
mask = torch.zeros_like(
    probs, dtype=torch.bool
).scatter_(1, ids.long(), True)
```

形状：

``` text
mask: [T, 24]
```

其中：

-   `probs[t, e]` 表示 Token `t` 分配给专家 `e` 的概率。
-   `mask[t, e]` 表示 Token `t` 是否被路由到专家 `e`。
-   未命中的专家位置分别为 0 和 False。

这两个矩阵的列维度都是全局专家数 24。

### 3.3 Dispatcher 初始化

当前 adapter 使用：

``` python
TransformerConfig(
    num_layers=1,
    hidden_size=x.shape[-1],
    num_attention_heads=1,
    expert_model_parallel_size=world,
    num_moe_experts=24,
    moe_router_topk=6,
    add_bias_linear=False,
    moe_permute_fusion=False,
    bf16=True,
)
```

主要含义：

-   仅构造一个最小 Transformer 配置，用于初始化 Dispatcher。
-   TP=1。
-   EP=world。
-   全局专家数为 24。
-   Top-K=6。
-   不使用 Linear Bias。
-   不使用 Megatron 的 Permute Fusion。

注意：这不是完整 Transformer 模型的配置，只是为了让原生 Dispatcher
按照指定 EP 结构工作。

### 3.4 专家权重布局

当前 `AscendEPBackend.moe_forward()` 中：

``` python
self.layer.gate_up_proj = torch.cat(
    (work.w_gate, work.w_up), dim=1
)
```

因此 Gate 和 Up 权重被拼接成：

``` text
[E_local, 2I, H]
```

专家计算的权重布局为：

``` text
gate_up_proj[e]: [2I, H]
down_proj[e]:    [H, I]
```

与 `torch.nn.functional.linear()` 的输入/权重布局相匹配。

------------------------------------------------------------------------

## 4. 软件架构

### 4.1 总体架构

``` text
                 Benchmark Controller
                         |
                         v
             AscendEPBackend.initialize()
                         |
                         v
             import ep.allgather_megatron.demo
                         |
                         v
                AscendEPBackend.prepare()
                         |
                         v
              AscendEPBackend.moe_forward()
                         |
                         v
                  demo.forward()
                         |
                         v
                 ep.megatron.dispatch()
                         |
             +-----------+-----------+
             |                       |
             v                       v
       构造 probs/mask          初始化 Megatron
       [T, 24]                  EP Process Group
             |                       |
             +-----------+-----------+
                         |
                         v
       MoEAllGatherTokenDispatcher.token_permutation()
                         |
                         v
                AllGather Token 数据
                         |
                         v
             筛选本 rank 的本地专家
                         |
                         v
                 本地 Token Permute
                         |
                         v
                 本地专家 MLP
                         |
                         v
            路由权重乘法 + Token Unpermute
                         |
                         v
                    ReduceScatter
                         |
                         v
                  [T, H] 输出
```

### 4.2 当前框架适配层

`operators/allgather_megatron/backend.py` 只有：

``` python
from operators.ascendep import AscendEPBackend

def create(spec):
    return AscendEPBackend(spec)
```

说明该算子并没有自己实现一套独立的 Backend，而是复用通用
`AscendEPBackend`。

`AscendEPBackend.initialize()` 负责：

1.  解析 vendored 或显式 override 的 ascendep 源码目录。
2.  校验 adapter 来源和 commit。
3.  将源码目录加入 `sys.path`。
4.  导入 `ep.allgather_megatron.demo`。
5.  检查实际导入路径，避免被其他 `ep` 包覆盖。

### 4.3 当前框架中的专家计算

`AscendEPBackend.moe_forward()`：

``` python
self.layer.gate_up_proj = torch.cat(
    (work.w_gate, work.w_up), dim=1
)

return self.demo.forward(
    self.layer,
    work.hidden_states,
    work.topk_ids,
    work.topk_weights,
)
```

因此当前 adapter 的执行范围包含：

-   Megatron AllGather Dispatcher。
-   本地 Token 筛选和排列。
-   本地专家计算。
-   Token 还原和 ReduceScatter。

它不包含真实模型的 Router 网络计算。`topk_ids` 和 `topk_weights` 是
benchmark 提前生成的输入。

### 4.4 不是 Megatron 完整 MoELayer

标准 Megatron MoE Layer 通常包含：

``` text
TopKRouter
   |
   v
MoEAllGatherTokenDispatcher
   |
   v
GroupedMLP / SequentialMLP
   |
   v
MoEAllGatherTokenDispatcher
```

而本 adapter 直接初始化 Dispatcher，并用自己的 Python 代码执行专家
MLP。因此：

-   不执行真实 Router 网络。
-   不使用 Megatron `GroupedMLP`。
-   不代表完整模型的 Router + MoE Layer 执行时间。
-   可以测量 Dispatcher 与专家前向/反向组合的性能。

------------------------------------------------------------------------

## 5. 底层通信模型

### 5.1 AllGather 模式

该实现的通信方式不是 AlltoAll，而是：

``` text
AllGather → Local Expert Compute → ReduceScatter
```

对于 EP=P、每 rank 输入 T 个 Token：

``` text
Rank 0: X0
Rank 1: X1
Rank 2: X2
...
Rank P-1: XP-1
```

执行 AllGather 后，每个 rank 都获得：

``` text
X_global = concat(X0, X1, ..., XP-1)
```

形状：

\[ X\_{`\text{global}`{=tex}} `\in `{=tex}`\mathbb{R}`{=tex}\^{P T
`\times `{=tex}H} \]

每个 rank 都持有同样的全局 Token 数据。

随后 rank 根据本地专家 ID 过滤出需要处理的 Token。

### 5.2 AllGather 的具体调用

Megatron-Core
历史适配版本中，`MoEAllGatherTokenDispatcher.token_permutation()`
对三个输入分别调用：

``` python
routing_map = gather_from_sequence_parallel_region(
    routing_map, group=self.tp_ep_group
)

probs = gather_from_sequence_parallel_region(
    probs, group=self.tp_ep_group
)

hidden_states = gather_from_sequence_parallel_region(
    hidden_states,
    group=self.tp_ep_group,
    use_global_buffer=True,
)
```

对应三个 AllGather：

  数据              原始 Shape   Gather 后 Shape   是否需要梯度
  ----------------- ------------ ----------------- ----------------------------
  `routing_map`     `[T, E]`     `[P*T, E]`        否，处于 `torch.no_grad()`
  `probs`           `[T, E]`     `[P*T, E]`        是
  `hidden_states`   `[T, H]`     `[P*T, H]`        是

其中 Hidden States 使用 Megatron 的 Global Memory Buffer 分配 Gather
输出。

### 5.3 底层集合通信

Megatron 的 `gather_from_sequence_parallel_region()` 是带 Autograd
的通信封装：

-   Forward：沿第 0 维 AllGather。
-   Backward：沿第 0 维 ReduceScatter。

对应的底层实现根据 PyTorch 版本使用：

``` python
torch.distributed.all_gather_into_tensor
```

或：

``` python
torch.distributed._all_gather_base
```

ReduceScatter 对应：

``` python
torch.distributed.reduce_scatter_tensor
```

或：

``` python
torch.distributed._reduce_scatter_base
```

在 Ascend NPU 上，集合通信通过 HCCL ProcessGroup 执行。

### 5.4 为什么不使用 AlltoAll

AlltoAll 的思路是：

``` text
Token → 目标专家所在 Rank
```

每个 Token 只发送给真正需要处理它的专家所在 rank。

AllGather 的思路是：

``` text
Token → 所有 EP Rank
```

每个 rank 都收到完整 Token 集合，再筛选属于自己的专家输入。

因此：

  对比         AllGather Megatron            AlltoAll
  ------------ ----------------------------- --------------------------
  Token 传输   全量复制到每个 rank           只发送给目标 rank
  路由处理     本地根据 routing_map 筛选     根据发送/接收 split 路由
  通信量       与全局 Token 数和 EP 成正比   与实际路由量相关
  本地筛选     必须                          通常通过接收结果排列
  结果还原     ReduceScatter                 反向 AlltoAll
  适用方向     小 EP、较大 Top-K             一般 EP 路由场景

Megatron 的 MoE 文档也将 AllGather 定位为更适合小 EP、较大 Top-K
的场景。

------------------------------------------------------------------------

## 6. Dispatch 数据流

### 6.1 Step 1：构造全局路由矩阵

每个 rank 的输入：

``` text
x       : [T, H]
ids     : [T, K]
weights : [T, K]
```

转换为：

``` text
probs       : [T, E]
routing_map : [T, E]
```

以 E=24、K=6 为例：

``` text
Token 0:
  ids     = [1, 3, 7, 9, 12, 18]
  weights = [0.1, 0.2, 0.15, 0.2, 0.15, 0.2]

routing_map[0]:
  [0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0,
   1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
```

只有被选中的专家列为 True。

### 6.2 Step 2：AllGather 全部 Token

假设 EP=8，每 rank 有 T 个 Token：

``` text
Rank 0: X0 [T, H]
Rank 1: X1 [T, H]
Rank 2: X2 [T, H]
...
Rank 7: X7 [T, H]
```

AllGather 后，每个 rank 得到：

``` text
X_global: [8*T, H]
```

同样得到：

``` text
probs_global:       [8*T, 24]
routing_map_global: [8*T, 24]
```

注意：这里没有根据专家 ID 进行稀疏发送。所有 rank 都先拿到全部 Token。

### 6.3 Step 3：选择本 rank 的本地专家

以 EP8 为例：

``` text
Rank 0: local experts = [0, 1, 2]
Rank 1: local experts = [3, 4, 5]
...
Rank 7: local experts = [21, 22, 23]
```

rank 0 的筛选逻辑：

``` python
local_map = routing_map_global[:, 0:3].contiguous()
local_probs = probs_global[:, 0:3].contiguous()
```

得到：

``` text
local_map:   [8*T, 3]
local_probs: [8*T, 3]
```

`local_map` 标记全局 Token 中哪些 Token 被路由到了当前 rank 的三个专家。

### 6.4 Step 4：统计每个专家的 Token 数

``` python
tokens_per_expert = local_map.sum(dim=0).long().cpu()
```

例如：

``` text
tokens_per_expert = [8192, 8192, 8192]
```

在均衡路由下，每个专家获得相同数量的 Token。

实际数量由路由结果决定，并不要求每次都相等。

这里存在一次 GPU 到 CPU 的计数同步，因为后续需要依据每个专家的 Token
数切分输入。

### 6.5 Step 5：按专家排列 Token

调用：

``` python
permuted_local_hidden_states, _, reverse_map = permute(
    hidden_states,
    local_map,
    num_out_tokens=tokens_per_expert.sum(),
    fused=self.config.moe_permute_fusion,
)
```

由于 `moe_permute_fusion=False`，使用普通排列路径。

排列过程：

1.  根据 `local_map` 找到被本地专家选中的 Token。
2.  按专家维度进行分组。
3.  将 Token 排列为专家连续存储的布局。

最终得到：

``` text
packed: [R_local, H]
```

其中：

\[ R\_{`\text{local}`{=tex}} = `\sum`{=tex}*{e
`\in `{=tex}E*{`\text{local}`{=tex}}} tokens_per_expert\[e\] \]

同时，将路由权重按照相同专家顺序排列：

``` python
self.local_probs = local_probs.T.contiguous().masked_select(
    local_map.T.contiguous()
)
```

返回：

``` text
packed
tokens_per_expert
permuted_probs
```

其中：

``` text
permuted_probs: [R_local]
```

它与 `packed` 中每一行一一对应。

### 6.6 Dispatch 数据流总结

``` text
本 rank 输入
  x       [T, H]
  ids     [T, K]
  weights [T, K]
      |
      v
构造稠密路由矩阵
  probs       [T, 24]
  routing_map [T, 24]
      |
      v
AllGather (TP×EP)
      |
      v
全局 Token
  X_global [EP*T, H]
      |
      v
切出本 rank 的专家列
  local_map   [EP*T, E_local]
  local_probs [EP*T, E_local]
      |
      v
根据 local_map 筛选 Token
      |
      v
按专家排列
      |
      +-----------------------------+
      |                             |
      v                             v
packed [R_local, H]        counts [E_local]
      |
      v
送入本地专家计算
```

------------------------------------------------------------------------

## 7. Combine 数据流

### 7.1 本地专家计算完成

每个 rank 的专家输出仍然是按专家排列的：

``` text
expert_output: [R_local, H]
```

每一行对应一个 Token-Expert 路由，而不是唯一的原始 Token。

### 7.2 乘路由权重

当前 adapter：

``` python
result, _ = layer.dispatcher.token_unpermutation(
    torch.cat(outputs) * p.reshape(-1, 1)
)
```

其中 `p` 是 Dispatcher 返回的排列后路由概率。

计算：

\[ y\_{t,e} = p\_{t,e} `\cdot `{=tex}Expert_e(x_t) \]

每个专家的输出先乘对应路由概率，再进行还原。

### 7.3 本地 Unpermute

调用 Megatron 的：

``` python
unpermute(
    hidden_states,
    reversed_local_input_permutation_mapping,
    restore_shape=self.hidden_shape_before_permute,
    routing_map=self.local_map,
)
```

它把专家排列后的结果还原到 AllGather 之后的全局 Token 顺序。

由于同一个 Token 可能命中当前 rank 上的多个专家，Unpermute 使用
Scatter-Add，将这些专家输出累加到同一个 Token 行。

输出形状：

``` text
unpermuted_local_hidden: [EP*T, H]
```

注意：此时只是当前 rank 所持有的本地专家贡献，不是完整 MoE 输出。

### 7.4 ReduceScatter 汇总专家贡献

调用：

``` python
output_total = reduce_scatter_to_sequence_parallel_region(
    output_total.to(self.local_probs.dtype),
    group=self.tp_ep_group,
).to(output_total.dtype)
```

ReduceScatter 同时完成：

1.  对所有 EP rank 的相同全局 Token 位置进行求和。
2.  沿第 0 维切分。
3.  每个 rank 只保留自己原本负责的 Token。

``` text
Rank 0: [EP*T, H] partial output
Rank 1: [EP*T, H] partial output
...
Rank 7: [EP*T, H] partial output
             |
             v
       ReduceScatter
             |
             v
Rank 0: [T, H]
Rank 1: [T, H]
...
Rank 7: [T, H]
```

因此，ReduceScatter 是 AllGather Dispatcher 的反向数据汇总机制。

### 7.5 为什么 ReduceScatter 可以完成 Top-K Combine

一个 Token 的 K 个专家可能分布在多个 rank。

例如：

``` text
Token 0:
  Expert 1  -> Rank 0
  Expert 3  -> Rank 1
  Expert 7  -> Rank 2
  Expert 9  -> Rank 3
  Expert 12 -> Rank 4
  Expert 18 -> Rank 6
```

每个 rank 只计算自己负责的专家，得到部分结果：

\[ Y_r(t) = `\sum`{=tex}*{e `\in `{=tex}E_r} p*{t,e} Expert_e(x_t) \]

ReduceScatter 执行：

\[ Y(t) = `\sum`{=tex}\_{r=0}\^{EP-1} Y_r(t) \]

然后把完整的 Token 输出分发回原始 Token 所属 rank。

这就是 AllGather + ReduceScatter 能够完成完整 MoE 路由和归并的原因。

------------------------------------------------------------------------

## 8. 专家计算及通算融合机制

### 8.1 本地专家计算

`ep.megatron.dispatch()` 中的计算逻辑：

``` python
outputs = []

for i, chunk in enumerate(packed.split(counts.tolist())):
    g, u = F.linear(
        chunk, layer.gate_up_proj[i]
    ).chunk(2, -1)

    outputs.append(
        F.linear(
            F.silu(g.clamp(max=10)) * u.clamp(-10, 10),
            layer.down_proj[i],
        )
    )
```

每个专家依次执行：

``` text
Token Chunk
    |
    v
Gate + Up Linear
    |
    v
Split Gate / Up
    |
    v
Clamp
    |
    v
SiLU(Gate) * Up
    |
    v
Down Linear
    |
    v
Expert Output
```

数学形式：

\[ G_e = X_e W\_{gate,e}\^{T} \]

\[ U_e = X_e W\_{up,e}\^{T} \]

\[ A_e = SiLU(Clamp(G_e)) `\odot `{=tex}Clamp(U_e) \]

\[ Y_e = A_e W\_{down,e}\^{T} \]

最后乘以路由权重。

### 8.2 是否使用 Grouped GEMM

**当前 adapter 没有使用 Megatron 的 GroupedMLP/Grouped GEMM。**

它采用 Python 循环：

``` python
for i, chunk in enumerate(packed.split(counts.tolist())):
    ...
```

每个专家分别调用 `F.linear()`。

因此 EP8 时，每个 rank 有三个本地专家，会分别执行：

-   3 次 Gate/Up Linear。
-   3 次 Down Linear。
-   3 组激活函数和逐元素操作。

这与标准 Megatron `GroupedMLP` 将多个专家组合为 Grouped GEMM
的实现不同。

### 8.3 是否有通信计算重叠

当前 adapter 没有显式实现通信与专家计算重叠：

-   三个 AllGather 顺序执行。
-   AllGather 完成后才进行本地 Token 筛选和排列。
-   本地专家计算完成后才执行 ReduceScatter。
-   `moe_permute_fusion=False`。

因此，这个实现更接近 Megatron 原生 AllGather Dispatcher
的串行基线，而不是 MindSpeed 的 AllGather 异步通信优化版本。

MindSpeed 提供了针对 AllGather Dispatcher 的异步通信和 Gather/Scatter
优化：

[MindSpeed AllGather Dispatcher
优化说明](https://github.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-allgather-dispatcher.md)

不能把这些 MindSpeed 优化能力直接算作当前 `allgather_megatron`
已实现的能力。

------------------------------------------------------------------------

## 9. 训练反向实现

### 9.1 Autograd 通信反向

Megatron 的集合通信被封装成 Autograd Function。

  前向            反向
  --------------- ---------------
  AllGather       ReduceScatter
  ReduceScatter   AllGather

因此：

``` text
Forward:
  AllGather
      |
  Expert Compute
      |
  ReduceScatter

Backward:
  AllGather (ReduceScatter 的反向)
      |
  Expert Backward
      |
  ReduceScatter (AllGather 的反向)
```

这里的反向不是重新实现一套单独的通信协议，而是通过 Autograd Function
对集合通信的数学反向进行定义。

### 9.2 专家权重梯度

每个 rank 只计算本地专家，所以：

-   `gate_up_proj` 梯度由本地专家计算产生。
-   `down_proj` 梯度由本地专家计算产生。
-   不需要对其他 rank 的专家权重执行本地 MLP。
-   权重梯度由 benchmark 框架按对应专家分片统计。

### 9.3 输入梯度

输入 `x` 通过 AllGather 复制到所有 rank。

每个 rank 的本地专家都可能产生对应 Token 的梯度贡献。AllGather 的反向
ReduceScatter 将这些贡献归并并分配回原始输入 rank。

### 9.4 路由权重梯度

`weights` 通过 `scatter` 构造 `probs`，随后参与：

-   AllGather。
-   本地专家列筛选。
-   路由概率排列。
-   专家输出乘法。

因此梯度能够沿着这条路径回传到输入的 `weights`。

但需要明确：

**当前 adapter 验证的是输入 Top-K 路由权重的梯度，不是完整 Router logits
或 Top-K 离散选择过程的梯度。**

路由 ID 是预先生成的离散输入，当前实现不包含实际 Router 网络的反向。

### 9.5 正确性验证

上游独立 runner 的验证方式：

-   小规模场景：独立 CPU FP32 oracle。
-   大规模场景：与 HCCL baseline 逐张量比较。
-   验证输出、输入梯度、路由权重梯度和专家权重梯度。
-   相对 L2 误差阈值为 0.035。
-   小规模场景还执行一次 SGD 更新检查。

当前 infra 框架的 README 则定义 `validate_moe` 正确性契约：验证 forward
输出以及训练场景中的输入/专家权重梯度；小于 2M 元素时使用 CPU FP32
oracle。

------------------------------------------------------------------------

## 10. 通信量与显存消耗分析

### 10.1 AllGather 通信量

定义：

-   (P)：EP size。
-   (T)：每个 rank 的 Token 数。
-   (H)：Hidden Size。
-   (b)：每个元素字节数。

每个 rank 的 Hidden States 输入大小：

\[ M\_{local} = T `\times `{=tex}H `\times `{=tex}b \]

AllGather 后：

\[ M\_{global} = P `\times `{=tex}T `\times `{=tex}H `\times `{=tex}b \]

每个 rank 需要接收的其他 rank 数据：

\[ M\_{recv} = (P-1) `\times `{=tex}T `\times `{=tex}H `\times `{=tex}b
\]

因此 AllGather 的显存和通信成本随 EP 规模线性增加。

### 10.2 EP8 实际例子

当前典型配置：

``` text
EP          = 8
T           = 4096
H           = 7168
num_experts = 24
top_k       = 6
dtype       = BF16
bytes       = 2
```

每 rank 输入：

\[ 4096 `\times 7168`{=tex} `\times 2`{=tex} = 56 MiB \]

AllGather 后每 rank 的全局 Hidden States：

\[ 8 `\times 56`{=tex} = 448 MiB \]

每 rank 接收其他 7 个 rank 的数据：

\[ 7 `\times 56`{=tex} = 392 MiB \]

  数据                          每 rank 原始输入   AllGather 后
  --------------------------- ------------------ --------------
  Hidden States BF16                      56 MiB        448 MiB
  Probs BF16 `[T,24]`                    192 KiB        1.5 MiB
  Routing Map Bool `[T,24]`               96 KiB        768 KiB

可见，Hidden States 是 AllGather 通信量的绝对主体。

### 10.3 本地专家计算量

EP8 时每个 rank 有 3 个专家。

全局 Token 数：

\[ T\_{global}=8 `\times 4096`{=tex}=32768 \]

总路由数：

\[ 32768 `\times 6`{=tex}=196608 \]

均衡路由时，每个专家接收：

\[ 196608/24=8192 \]

每个 rank 负责三个专家：

\[ R\_{local}=3 `\times 8192`{=tex}=24576 \]

所以本地排列后的 Token 数约为：

``` text
packed: [24576, 7168]
```

BF16 下约为 336 MiB。

### 10.4 Combine 显存成本

Unpermute 会还原到 AllGather 后的全局 Token 形状：

``` text
[32768, 7168]
```

单个 BF16 全局输出张量大小：

\[ 32768 `\times 7168`{=tex} `\times 2`{=tex}=448 MiB \]

之后通过 ReduceScatter 得到：

``` text
[4096, 7168]
```

也就是每 rank 的原始 Token 输出。

这意味着每 rank 在计算过程中可能同时涉及：

-   AllGather 后的全局 Hidden States。
-   本地专家排列后的 Token。
-   专家中间激活。
-   Unpermute 后的全局输出张量。
-   ReduceScatter 输出。

这些逻辑张量的生命周期和 Autograd
保存情况会影响实际峰值显存。不能简单把单个张量大小等同于实际峰值显存。

### 10.5 通信量分析结论

AllGather 方案的核心代价是：

1.  每个 rank 接收完整的全局 Token。
2.  即使某个 Token 不会被当前 rank 的任何专家处理，该 Token 的 Hidden
    States 仍然已经被传输过来。
3.  每个 rank 需要构造全局输出张量，再通过 ReduceScatter 汇总。
4.  EP 越大，复制的 Token 数据和全局中间张量越大。

因此，对大 Hidden Size、大 Token 数和大 EP 的场景，AllGather
的通信与显存成本会迅速增加。

上面的数值是逻辑张量大小，不等于实际链路流量。真实 HCCL
算法的链路流量、拓扑转发和带宽利用率仍需结合 NPU profiling trace 判断。

------------------------------------------------------------------------

## 11. 技术优势与限制

### 11.1 技术优势

**实现简单**

所有 rank 获取完整 Token 集合，不需要根据目标专家构造复杂的 AlltoAll
split。

**专家分配直观**

每个 rank 根据本地专家 ID 筛选 Token，天然得到专家输入。

**训练反向完整**

AllGather 和 ReduceScatter 使用 Autograd
封装，可以自然地得到对应的反向通信。

**适合小 EP 场景**

当 EP 较小、Top-K 较大时，AllGather
的简单性可能比稀疏路由带来的复杂性更有优势。

### 11.2 主要限制

  限制                   影响
  ---------------------- ----------------------------------------------------
  全量 Token AllGather   所有 rank 都需要接收全部 Token
  全局中间张量           AllGather 和 Unpermute 会产生大规模中间张量
  等长 Token             不支持当前 adapter 所声明范围之外的非均匀 Token 数
  固定专家数             当前固定 24 个专家
  固定 Top-K             当前固定 Top-6
  固定 dtype             当前只声明 BF16
  固定 EP 范围           只支持 EP2、EP8
  连续专家布局           不支持任意专家 placement
  逐专家计算             未使用 Grouped GEMM
  无通信计算重叠         三个 AllGather 串行，专家计算在通信完成后进行
  无独立通信接口         不能作为纯 AllGather/ReduceScatter L1 微基准
  无真实 Router          不能代表 Router logits 到 Top-K 路由的完整训练过程

### 11.3 关键兼容性风险：Megatron 版本不一致

这是当前代码最值得优先确认的问题。

上游 `allgather_megatron/README.md` 明确说明，历史验证使用的 Megatron
checkout 为：

``` text
a845aa7e12b3a117e24c2352b9e3e60bad2e3a17
```

而当前 infra 的 `dependencies/manifest.yaml` 中，纯 Megatron 算子固定为 Megatron Core
0.20.0（`core_v0.20.0`）：

``` text
685fb8bd970185e9ac3283fe32a5d6667bf4b268
```

MindSpeed 算子配套的是另一个依赖 `megatron-mindspeed`（Megatron Core 0.12.1，
`core_v0.12.1` = `a845aa7e12b3a117e24c2352b9e3e60bad2e3a17`），两者不共用解释器。

两个版本的 `MoEAllGatherTokenDispatcher` API 不一致。

  --------------------------------------------------------------------------------------------------
  项目                    历史验证版本 a845                     当前依赖版本 baf
  ----------------------- ------------------------------------- ------------------------------------
  `token_permutation`     `hidden_states, probs, routing_map`   `hidden_states, max_prob, max_ind`
  输入                                                          

  路由输入语义            dense routing map                     Top-K expert indices

  返回值                  3 个                                  2 个

  路由权重应用            返回排列后的 probs，由调用方处理      Dispatcher 内部维护并应用
                                                                local_probs

  `token_unpermutation`   调用方可提前乘概率                    内部使用 local_probs
  --------------------------------------------------------------------------------------------------

当前 vendored `ep.megatron.dispatch()` 仍然使用历史接口：

``` python
packed, counts, p = layer.dispatcher.token_permutation(
    x[:, None], probs, mask
)
```

并且在 Unpermute 前显式执行：

``` python
torch.cat(outputs) * p.reshape(-1, 1)
```

这与历史 a845 的实现相匹配，但与当前 bafa 版本的原生接口不匹配。

如果当前运行环境实际使用 bafa
版本、且没有其他兼容补丁，那么返回值解包和路由输入语义都会存在问题，不能认为该
adapter 与当前依赖天然兼容。

建议二选一：

1.  为 `allgather_megatron` 单独固定经过验证的 Megatron 版本 a845。
2.  将 adapter 改造为当前 bafa 版本接口：传入 `[T,K]` 的 Top-K weights
    和 expert IDs，使用两个返回值，并去掉调用方重复乘路由权重的操作。

完成修改后，必须重新运行 EP2/EP8 forward、backward、router weight
gradient 和 expert weight gradient 正确性验证。

### 11.4 Megatron Model Parallel 状态生命周期

`ep.megatron.dispatch()` 在 Megatron Model Parallel 尚未初始化时会调用：

``` python
ps.initialize_model_parallel(
    tensor_model_parallel_size=1,
    expert_model_parallel_size=world,
)
```

当前 adapter 的 `finalize()` 主要负责释放可选 buffer，没有显式调用
`destroy_model_parallel()`。

Megatron Model Parallel 状态属于进程级状态。如果多个 EP 配置或多个
operator 在同一进程中顺序执行，应确认初始化状态不会污染后续测试。

------------------------------------------------------------------------

## 12. 性能测试结果及待解决问题

### 12.1 上游历史 EP8 性能结果

上游报告为 Ascend 950DT、EP8、BF16、E24、Top-6、每 rank 4096 Tokens。

  指标                        P50        P95
  -------------------- ---------- ----------
  Forward                12.56 ms   13.13 ms
  Backward               22.65 ms   22.76 ms
  Forward + Backward     34.81 ms   35.26 ms

报告中的完整前反向吞吐：

``` text
941,409 source tokens/s
```

吞吐以 8 个 rank 的源 Token 总数计算。

来源：[EP8 benchmark
report](https://github.com/penn513/ascendep/blob/24ff84d3ab8c01e1e2071802465173e624e1f89d/reports/ep8-profile/benchmark.md)

### 12.2 Profiling 观察

历史 trace 对 `allgather_megatron` 的观察：

  指标                                               结果
  ---------------- --------------------------------------
  主要算子类型       MatMulV3、HcclLaunchAicpuKernel、Mul
  可见未重叠通信                                  7.75 ms
  可见重叠通信                                       0 ms
  设备空闲范围                              1.38--1.50 ms

这说明历史版本的 AllGather Megatron
路径中，通信仍然是比较明显的执行成本，而且没有观察到可见的通信计算重叠。

### 12.3 当前 infra 的能力边界

当前 operator README 将它定义为 L3 完整 MoE：

**可运行能力：**

-   MOE-001、MOE-002、MOE-003。
-   MOE-005、MOE-006、MOE-008。
-   LAYER-007 仅在 `routing=real_trace_replay` 时满足条件。

**不能运行的能力：**

-   L1 COMM-001～COMM-012：独立通信算子。
-   L2 FUSE 系列：独立融合算子。
-   MOE-004、MOE-007、MOE-009。
-   L4 LAYER-001～LAYER-006、LAYER-008、LAYER-009。

所以它的测试目标是完整 MoE 路径，不是单独评价 AllGather 通信性能。

### 12.4 建议后续验证项

  优先级   验证项                                  目的
  -------- --------------------------------------- ---------------------------------
  P0       Megatron a845/bafa 版本兼容性           确认当前 adapter 是否能正确执行
  P0       EP2、EP8 forward/backward 数值正确性    确认完整计算链路
  P0       路由权重梯度                            确认 Top-K 权重的梯度正确
  P0       专家 Gate/Up/Down 梯度                  确认专家计算的训练正确性
  P1       AllGather 与 ReduceScatter 独立 trace   区分通信和计算开销
  P1       全局 Hidden States 峰值显存             评估 AllGather 的显存放大
  P1       不同 Token 数、Hidden Size              观察通信与计算扩展性
  P1       EP2 与 EP8 对比                         分析 EP 扩展后的通信成本
  P2       与 `allgather_hccl` L1 基线对比         分离纯通信与完整 MoE 的成本
  P2       与 `allgather_overlap_mindspeed` 对比   评估异步通信优化的收益

### 12.5 与其他 AllGather 算子的关系

这几个算子应该分别理解：

  -----------------------------------------------------------------------
  算子                                测试目标
  ----------------------------------- -----------------------------------
  `allgather_hccl`                    原生 HCCL AllGather / ReduceScatter
                                      通信基线

  `allgather_megatron`                Megatron AllGather Dispatcher +
                                      本地专家计算 + ReduceScatter

  `allgather_fsdpturbo`               FSDPTurbo AllGather 专家执行路径

  `allgather_overlap_mindspeed`       MindSpeed AllGather
                                      路径及通信计算重叠优化
  -----------------------------------------------------------------------

因此：

-   要测 HCCL 原始 AllGather 带宽，应使用 L1。
-   要测 Megatron AllGather 型 MoE 的完整前反向性能，应使用
    `allgather_megatron`。
-   要研究异步通信和计算重叠，应单独分析 `allgather_overlap_mindspeed`。
-   不应把 L3 的完整 MoE 延迟直接当作 L1 AllGather 通信延迟。

------------------------------------------------------------------------

## 总结

`allgather_megatron` 的核心执行路径是：

``` text
Top-K 路由结果
    |
    v
构造 dense probs / routing_map
    |
    v
AllGather(Token + Routing)
    |
    v
每个 rank 选择本地专家 Token
    |
    v
按专家排列
    |
    v
本地专家 MLP
    |
    v
乘 Top-K 路由权重
    |
    v
Unpermute + Scatter-Add
    |
    v
ReduceScatter
    |
    v
恢复本 rank 原始 Token 输出
```

它的本质是通过全量 Token 复制，换取简单的本地专家筛选和输出归并。

主要性能成本来自：

1.  全局 Hidden States 的 AllGather。
2.  全局 Token 的排列和筛选。
3.  每个 rank 的专家计算。
4.  全局输出 Unpermute 和 ReduceScatter。
5.  全局中间张量带来的 HBM 压力。

当前最需要优先解决的不是继续分析性能数字，而是确认 **vendored adapter
使用的 Megatron API 与当前依赖清单中的 Megatron commit
是否匹配**。只有完成版本对齐并重新验证 forward/backward
后，当前框架的性能数据才具备可靠的可比性。

------------------------------------------------------------------------

## 参考源码与文档

1.  [infra allgather_megatron
    operator](https://github.com/Ronald1995/infra/tree/main/ascend_ep/ep/04_scripts/operators/allgather_megatron)
2.  [infra vendored adapter:
    demo.py](https://github.com/Ronald1995/infra/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/allgather_megatron/demo.py)
3.  [infra vendored adapter:
    megatron.py](https://github.com/Ronald1995/infra/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/megatron.py)
4.  [infra
    AscendEPBackend](https://github.com/Ronald1995/infra/blob/main/ascend_ep/ep/04_scripts/operators/ascendep.py)
5.  [infra operator
    registry](https://github.com/Ronald1995/infra/blob/main/ascend_ep/ep/04_scripts/operators/registry.yaml)
6.  [Megatron historical token_dispatcher.py at
    a845](https://github.com/NVIDIA/Megatron-LM/blob/a845aa7e12b3a117e24c2352b9e3e60bad2e3a17/megatron/core/transformer/moe/token_dispatcher.py)
7.  [Megatron historical tensor_parallel mappings.py at
    a845](https://github.com/NVIDIA/Megatron-LM/blob/a845aa7e12b3a117e24c2352b9e3e60bad2e3a17/megatron/core/tensor_parallel/mappings.py)
8.  [Megatron token dispatcher
    documentation](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.transformer.moe.token_dispatcher.html)
9.  [Megatron MoE
    documentation](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/README.md)
10. [MindSpeed AllGather Dispatcher
    optimization](https://github.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-allgather-dispatcher.md)
11. [Upstream EP8 benchmark
    report](https://github.com/penn513/ascendep/blob/24ff84d3ab8c01e1e2071802465173e624e1f89d/reports/ep8-profile/benchmark.md)
