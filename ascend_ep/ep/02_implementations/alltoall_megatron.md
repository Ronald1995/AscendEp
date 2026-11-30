# Megatron All-to-All（alltoall_megatron）

本文按照
[`cann_mc2.md`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/02_implementations/cann_mc2.md)
的章节结构，梳理 `alltoall_megatron`
的实现原理、通信路径、专家计算、训练反向及 Benchmark 边界。

> **核心结论**：`alltoall_megatron` 不是一个独立的 AllToAll
> Kernel，也不是 CANN MC2 / DeepEP 的实现。它通过 Megatron 的
> `MoEAlltoAllTokenDispatcher` 完成 Token 分发与回收，在本地使用 PyTorch
> Linear + SwiGLU 执行专家计算，最终构成一个完整的 routed MoE
> 前向/反向路径。当前 Benchmark 因而属于 **L3 完整 MoE
> 测试**，不能将测得的端到端耗时解释为纯通信耗时。

## 1. 项目定位及源码地址

### 1.1 项目定位

`alltoall_megatron` 使用 Megatron 原生 MoE All-to-All Token
Dispatcher，测量 EP 场景下的完整 routed MoE 专家子层。

它的主要工作包括：

1.  根据 `topk_ids` 和 `topk_weights` 构造路由矩阵。
2.  调用 Megatron Dispatcher，将 Token 按目标专家所在 EP Rank
    重新排列并交换。
3.  在本地执行每个 Expert 的 Gate / Up / Down 投影及 SwiGLU。
4.  将专家输出乘以对应的 Top-K 路由权重。
5.  通过 Dispatcher 的逆向路径将结果送回源 Rank，并恢复原 Token 顺序。
6.  依赖 PyTorch Autograd 计算输入、路由权重和专家权重梯度。

与 `alltoall_hccl` 的区别：

  ----------------------------------------------------------------------------------------------
  对比项                  alltoall_hccl                           alltoall_megatron
  ----------------------- --------------------------------------- ------------------------------
  实现入口                `torch.distributed.all_to_all_single`   Megatron
                          的直接适配                              `MoEAlltoAllTokenDispatcher`

  测试层级                可单独测试 Dispatch / Combine，也可组合 以完整 MoE 前反向为主
                          MoE                                     

  专家计算                由 Benchmark 公共 MoE 路径组合          由 vendored
                                                                  `ep.megatron.dispatch` 执行

  通信封装                Benchmark 自己管理通信接口              Megatron 管理 Token 分发和回收

  核心价值                HCCL AllToAll 通信基线                  Megatron 原生 EP Dispatcher
                                                                  的端到端表现
  ----------------------------------------------------------------------------------------------

### 1.2 关键源码

  ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  文件                                                                                                                                                                                          作用
  --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- -----------------------------------
  [`operators/alltoall_megatron/README.md`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoall_megatron/README.md)                                     算子定位、支持范围、Benchmark
                                                                                                                                                                                                contract

  [`operators/alltoall_megatron/backend.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoall_megatron/backend.py)                                   Benchmark Backend 适配层及能力声明

  [`operators/alltoall_megatron/benchmark.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoall_megatron/benchmark.py)                               单算子 Benchmark 入口

  [`operators/alltoall_megatron/config.yaml`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoall_megatron/config.yaml)                                 测试配置，继承 `ep8_bf16.yaml`

  [`operators/vendor/ascendep/ep/alltoall_megatron/demo.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/alltoall_megatron/demo.py)   原生前向入口，实例化 Megatron
                                                                                                                                                                                                Dispatcher

  [`operators/vendor/ascendep/ep/megatron.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/megatron.py)                               Megatron Dispatcher
                                                                                                                                                                                                的实际调用封装及专家计算

  [`operators/ascendep.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/ascendep.py)                                                                     通用 AscendEPBackend，负责加载
                                                                                                                                                                                                vendored adapter 并调用 `forward`

  [`benchmarks/cases/l3_moe.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/l3_moe.py)                                                           L3 前向、反向及前反向测试

  [`benchmarks/cases/common.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/common.py)                                                           完整 MoE case 的计时与执行边界

  [`common/validation.py`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/common/validation.py)                                                                       MoE 输出和梯度正确性校验

  [`dependencies/manifest.yaml`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/dependencies/manifest.yaml)                                                           Megatron、torch_npu 等依赖声明
  ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Vendored AscendEP 源码固定在
`24ff84d3ab8c01e1e2071802465173e624e1f89d`。当前仓库通过
`AscendEPBackend` 导入
`ep.alltoall_megatron.demo`，不需要在运行时依赖另一个 AscendEP
checkout。

## 2. 支持的硬件与网络拓扑

### 2.1 支持范围

根据当前 `operators/alltoall_megatron/README.md` 和 Registry：

  参数               支持范围
  ------------------ ------------------------------------------
  Device             Ascend NPU
  Dtype              BF16
  EP Size            EP2、EP8
  Tensor Parallel    当前 Benchmark 配置 TP1
  全局专家数         24
  Top-K              6
  每 Rank 专家数     EP2：12；EP8：3
  Expert Placement   连续专家 ID 分片
  Token 分布         各 Rank 等长
  激活函数           SwiGLU，限幅值 10
  动态 Shape         当前未适配原生 workspace resize 生命周期
  EP64 / EP128       Registry 标记为 unsupported

当前默认配置是 EP8，EP2 是 Registry 声明的支持点；不能因为默认
`config.yaml` 继承 EP8 配置，就认为它会自动同时运行 EP2。

### 2.2 默认模型配置

`alltoall_megatron/config.yaml` 继承 `configs/ep8_bf16.yaml`，后者继承
`base_benchmark.yaml`。默认关键参数如下：

  参数                    默认值
  ------------------- ----------
  EP Size                      8
  TP Size                      1
  Tokens / Rank             4096
  Hidden Size               7168
  Intermediate Size         3072
  Experts                     24
  Top-K                        6
  Dtype                     BF16
  SwiGLU Limit                10
  Routing               balanced

### 2.3 拓扑和 Rank 映射

`ep.megatron.dispatch()` 根据 `torch.distributed.get_world_size()` 获取
EP World Size，并设置：

``` python
tensor_model_parallel_size = 1
expert_model_parallel_size = world
```

每个 Rank 持有连续的一段专家 ID：

``` python
local_experts = 24 // world
local_expert_ids = range(
    rank * local_experts,
    (rank + 1) * local_experts,
)
```

因此：

-   EP8：每 Rank 3 个 Expert。
-   EP2：每 Rank 12 个 Expert。

这是一种连续专家放置方式，不涉及动态专家规划、Rank/Server
去重或专家迁移。

### 2.4 通信拓扑

在 Ascend NPU 环境中，独立 vendored runner 使用：

``` python
dist.init_process_group("hccl")
```

Megatron Dispatcher 通过 EP Process Group 发起 All-to-All。其标准
PyTorch 映射最终调用 `torch.distributed.all_to_all_single`，由当前分布式
Backend 执行通信。

因此，这条路径应理解为：

``` text
Megatron MoE Dispatcher
        |
        v
Megatron tensor_parallel.all_to_all
        |
        v
torch.distributed.all_to_all_single
        |
        v
Ascend NPU HCCL Process Group
```

它不是直接调用 CANN MC2 的
`npu_moe_distribute_dispatch`，也没有在当前适配代码中直接调用
DeepEP、SHMEM URMA 或 UDMA。

> 注意：具体通信实现由仓库依赖的 Megatron-LM Fork 决定。当前仓库
> vendored 的是 AscendEP 适配代码，并没有 vendoring 整个 Megatron
> Dispatcher 实现。

## 3. 接口与输入输出

### 3.1 前向入口

原生入口：

``` python
def forward(layer, x, ids, weights):
    return dispatch(
        layer,
        x,
        ids,
        weights,
        MoEAlltoAllTokenDispatcher,
    )
```

`demo.py` 将实际工作委托给 `ep.megatron.dispatch()`，并指定
`MoEAlltoAllTokenDispatcher` 作为 Dispatcher 类型。

### 3.2 输入数据

  --------------------------------------------------------------------------
  输入                    Shape                   含义
  ----------------------- ----------------------- --------------------------
  `x`                     `[T, H]`                当前 Rank 的输入 Token

  `ids`                   `[T, K]`                每个 Token 选择的全局
                                                  Expert ID

  `weights`               `[T, K]`                对应的 Top-K 路由权重

  `gate_up_proj`          `[E_local, 2I, H]`      Gate 和 Up
                                                  权重拼接后的本地专家权重

  `down_proj`             `[E_local, H, I]`       本地专家 Down 权重
  --------------------------------------------------------------------------

其中：

-   `T`：每 Rank 输入 Token 数。
-   `H`：Hidden Size。
-   `I`：Expert Intermediate Size。
-   `K`：Top-K。
-   `E_local`：当前 Rank 持有的专家数量。

### 3.3 Dispatcher 输入构造

`ep.megatron.dispatch()` 将稀疏 Top-K 路由转换为 Megatron Dispatcher
所需的稠密矩阵：

``` python
probs = weights.new_zeros((len(x), 24)).scatter(
    1, ids.long(), weights
)

mask = torch.zeros_like(
    probs, dtype=torch.bool
).scatter_(1, ids.long(), True)
```

得到：

``` text
probs: [T, 24]
mask:  [T, 24]
```

其中 `mask[t, e]` 表示 Token `t` 是否被路由到 Expert `e`；`probs[t, e]`
是对应的路由权重。

### 3.4 Dispatcher 输出

``` python
packed, counts, p = dispatcher.token_permutation(
    x[:, None],
    probs,
    mask,
)
```

逻辑含义：

  输出       含义
  ---------- -----------------------------------------------
  `packed`   已按目标 Expert 排列的 Token Hidden States
  `counts`   当前 Rank 每个本地 Expert 需要处理的 Token 数
  `p`        与 packed Token 对齐的路由权重

专家输出经加权和逆向 Dispatcher 处理后，恢复为：

``` text
result: [T, H]
```

最终输出顺序与输入 Token 顺序一致。

## 4. 软件架构

### 4.1 调用链

当前 Benchmark 的调用关系：

``` text
python -m operators.alltoall_megatron.benchmark
                |
                v
single_operator("alltoall_megatron")
                |
                v
Shared Benchmark Controller
                |
                v
MegatronAllToAllBackend
                |
                v
AscendEPBackend.initialize()
                |
                v
import ep.alltoall_megatron.demo
                |
                v
AscendEPBackend.moe_forward(work)
                |
                +--> concat(w_gate, w_up)
                |
                v
demo.forward(layer, hidden_states, topk_ids, topk_weights)
                |
                v
ep.megatron.dispatch()
                |
                +--> build probs / mask
                |
                +--> MoEAlltoAllTokenDispatcher.token_permutation()
                |
                +--> local Expert FFN
                |
                +--> MoEAlltoAllTokenDispatcher.token_unpermutation()
                |
                v
MoE Output
```

### 4.2 Backend 适配层

`backend.py`：

``` python
class MegatronAllToAllBackend(AscendEPBackend):
    CAPABILITIES = (
        "moe_forward",
        "moe_backward",
        "router_weight_grad",
        "expert_weight_grad",
    )
```

它没有重新实现 AllToAll 通信，也没有自行实现专家计算，而是复用通用
`AscendEPBackend` 的加载和执行逻辑。

### 4.3 权重适配

`AscendEPBackend.prepare()` 创建一个轻量 `layer`
对象，设置本地专家权重及必要属性。

每次调用 `moe_forward()` 时：

``` python
self.layer.gate_up_proj = torch.cat(
    (work.w_gate, work.w_up),
    dim=1,
)

return self.demo.forward(
    self.layer,
    work.hidden_states,
    work.topk_ids,
    work.topk_weights,
)
```

这里有一个重要细节：Gate 和 Up 权重在每次 `moe_forward()`
中拼接，而不是只在初始化时拼接。代码注释明确说明，这是为了让权重梯度保留在当前计算图中。

因此，Benchmark 的 MoE 前向计时不仅包含通信和 Expert
FFN，也包含该权重布局拼接及 Dispatcher 的 Python 调度开销。

### 4.4 两种执行入口的区别

vendored `demo.py` 中保留了：

``` python
if __name__ == "__main__":
    run(forward, "alltoall_megatron")
```

这是原始 AscendEP 的独立 torchrun 入口。

当前仓库的 `benchmark.py` 则调用统一的 `single_operator()`，使用公共
Benchmark Controller 运行、校验和计时。不能将原始 `ep.runner.run()`
的计时逻辑直接当成当前公共 Benchmark 的计时实现。

## 5. 底层通信模型

### 5.1 All-to-All 的基本语义

EP 中每个 Rank 持有部分专家。一个源 Rank 的 Token 可能被路由到多个不同
Rank 上的专家。

例如 EP8，每个 Rank 有 3 个专家：

``` text
Rank 0: Expert 0, 1, 2
Rank 1: Expert 3, 4, 5
Rank 2: Expert 6, 7, 8
...
Rank 7: Expert 21, 22, 23
```

一个 Token 的 Top-6 结果可能分别落在多个 Rank 上，因此需要把 Token
Hidden States 发送给对应的专家所有者。

All-to-All 的目标是：

``` text
Source Rank
    |
    | 根据 Expert ID 将 Token 分组
    v
EP All-to-All
    |
    v
Destination Rank
    |
    | 根据本地 Expert ID 再分组
    v
Local Experts
```

相比 AllGather，它不需要将所有 Rank 的所有 Token 都复制到每个
Rank，而是将路由 Token 发送给真正拥有目标专家的 Rank。

### 5.2 变长 Split

Megatron Dispatcher 需要根据路由分布计算发送和接收数量。

标准 All-to-All Dispatcher 的元数据包括：

-   `input_splits`：当前 Rank 向各 EP Rank 发送的 Token 数。
-   `output_splits`：当前 Rank 从各 EP Rank 接收的 Token 数。
-   `num_tokens_per_local_expert`：当前 Rank 每个本地专家实际处理的
    Token 数。

这些数据来自路由矩阵的统计和 EP Rank 间的数量交换。

因此，尽管各 Rank 的源 Token 数可以相等，不同目标 Rank 接收的 Token
数仍可能不同。通信在语义上属于带 split sizes 的变长
All-to-All，而不是固定等分的简单交换。

### 5.3 All-to-All 的 PyTorch 映射

Megatron 的标准通信映射使用：

``` python
torch.distributed.all_to_all_single(
    output,
    input,
    output_split_sizes=output_split_sizes,
    input_split_sizes=input_split_sizes,
    group=group,
)
```

其含义是：

1.  将输入按照目标 Rank 的 `input_split_sizes` 切分。
2.  每个 Rank 发送对应数据块。
3.  按接收端的 `output_split_sizes` 分配输出。
4.  接收完成后得到按源 Rank 排列的数据块。

Megatron 的标准 `_AllToAll` Autograd Function 在反向中交换输入和输出
split sizes，再执行反向 All-to-All。

> 上述 split 和 Autograd 语义用于解释 Megatron 标准实现。当前 AscendEp
> 仓库没有 vendoring 整个 Megatron
> `token_dispatcher.py`，实际运行细节应以当前固定的 Megatron-LM Fork
> 为准。

### 5.4 当前测试中的通信特点

当前配置：

-   TP=1，TP 维度的额外 Gather / ReduceScatter 路径不构成主要通信。
-   EP=2 或 EP=8。
-   每 Rank 持有多个连续专家。
-   `moe_permute_fusion=False`，不启用 Megatron 的融合 Token Permutation
    路径。
-   适配层没有设置 Shared Expert，也没有额外启用 Shared Expert Overlap。

因此，这条路径主要测量普通 Megatron EP All-to-All Dispatcher 的 Token
分发、回收及其与本地专家计算的组合效果。

## 6. Dispatch 数据流

### 6.1 输入路由准备

输入：

``` text
hidden_states: [T, H]
topk_ids:      [T, K]
topk_weights:  [T, K]
```

构造：

``` text
routing_map: [T, E]
probs:       [T, E]
```

其中 `E=24`，每行最多有 K 个有效 Expert。

### 6.2 Token 统计与通信元数据

Dispatcher 根据 `routing_map` 统计每个 Expert 的 Token 数，再根据 Expert
所属 Rank 汇总成每个目标 Rank 的发送数量。

``` text
routing_map
    |
    v
num_tokens_per_expert
    |
    v
aggregate by destination EP rank
    |
    +--> input_splits
    |
    +--> output_splits
    |
    v
communication metadata
```

路由分布决定每个 Rank 的发送和接收量。该步骤属于完整 MoE
路径中的必要准备开销。

### 6.3 第一次 Token Permutation

将输入 Token 按目标专家所在 Rank 排列：

``` text
[T, H]
   |
   v
permute by destination rank
   |
   v
packed input tokens
```

同时，路由权重也按照同样的 Token/Expert
顺序排列，确保通信完成后每个专家输入仍能找到正确的 Top-K 权重。

### 6.4 EP All-to-All

将打包后的 Token 和路由权重发送给目标 Rank。

标准 Megatron All-to-All 路径中，Hidden States 和路由概率分别进行通信：

``` text
packed hidden states ---- AllToAll ----> received hidden states
packed routing probs ---- AllToAll ----> received routing probs
```

接收端得到其他 Rank 发往本地专家的 Token。

### 6.5 第二次本地排列

一个 Rank 通常持有多个专家，因此从不同源 Rank 接收的 Token 还需要按本地
Expert 分组：

``` text
received tokens
      |
      v
sort by local expert
      |
      +--> Expert 0 input
      +--> Expert 1 input
      +--> ...
      +--> Expert N input
```

`counts` 描述各本地专家的输入 Token 数，后续专家计算使用：

``` python
for i, chunk in enumerate(packed.split(counts.tolist())):
    ...
```

这保证第 `i` 个 Token Chunk 对应第 `i` 个本地专家权重。

## 7. Combine 数据流

### 7.1 本地专家输出

每个本地专家计算结束后，将输出按原来的 Expert 分组拼接：

``` python
torch.cat(outputs)
```

由于前向分发阶段对 Token 做了排列，专家输出此时还不是原始源 Rank 的
Token 顺序。

### 7.2 路由权重加权

每个 Token 被 Top-K 个专家处理，必须乘以相应路由权重：

``` python
weighted_outputs = torch.cat(outputs) * p.reshape(-1, 1)
```

其中 `p` 与分发后的 Token 行顺序对齐。

这一步使每个专家输出具有正确的路由权重。

### 7.3 逆向 All-to-All

Combine 将专家输出从专家所在 Rank 发送回原始 Token 所属 Rank。

逻辑上使用 Dispatch 阶段 split 的反向关系：

``` text
Expert outputs
      |
      v
reverse local permutation
      |
      v
reverse EP All-to-All
      |
      v
return to source Rank
```

### 7.4 Token Unpermutation

回到源 Rank 后，需要根据 Dispatch 保存的逆排列映射，将来自不同 Expert
的输出恢复到原始 Token 对应位置，并对同一 Token 的 Top-K Expert
结果进行合并。

最终输出：

``` text
[T, H]
```

与输入 `x` 的 Token 顺序一致。

### 7.5 与 MC2 Combine 的区别

当前实现不是单独调用一个 CANN Combine 算子，而是由 Megatron Dispatcher
的逆向 Token 路径完成回收、排列恢复和结果合并。

因此：

-   不应把它描述成 `npu_moe_distribute_combine`。
-   不应将它描述成 MC2 Dispatch / Combine V2 或 V3。
-   Combine 的实际开销包含逆向通信、排列恢复及 Top-K 结果归并。

## 8. 专家计算及通算融合机制

### 8.1 Gate / Up 权重

`AscendEPBackend.moe_forward()` 将 `w_gate` 和 `w_up` 拼接：

``` python
gate_up_proj = torch.cat((w_gate, w_up), dim=1)
```

每个专家使用自己的权重行执行一次拼接投影：

``` python
g, u = F.linear(
    chunk,
    layer.gate_up_proj[i],
).chunk(2, -1)
```

其中：

``` text
Gate: [tokens_for_expert, I]
Up:   [tokens_for_expert, I]
```

### 8.2 SwiGLU

实际计算：

``` python
F.silu(g.clamp(max=10)) * u.clamp(-10, 10)
```

即：

\[ h\_{`\mathrm{expert}`{=tex}} =
`\operatorname{SiLU}`{=tex}(`\operatorname{clamp}`{=tex}(g,`\leq 10`{=tex}))
`\odot`{=tex} `\operatorname{clamp}`{=tex}(u,-10,10) \]

这里使用的不是独立的融合 SwiGLU Kernel，而是 PyTorch 张量操作。

### 8.3 Down Projection

每个专家再执行：

``` python
out = F.linear(
    F.silu(g.clamp(max=10)) * u.clamp(-10, 10),
    layer.down_proj[i],
)
```

将 Intermediate Size 映射回 Hidden Size。

### 8.4 完整 Expert FFN

``` text
Packed Token
     |
     v
Gate / Up Linear
     |
     +------> Gate
     |
     +------> Up
               |
               v
       Clamp + SiLU + Multiply
               |
               v
          Down Linear
               |
               v
        Multiply Top-K Weight
               |
               v
        Token Unpermutation
```

### 8.5 是否存在通算融合

当前实现属于 **通信与专家计算串行组合的完整 MoE 路径**，不能将它视为原生
Dispatch+GMM 融合算子。

它的计时包含：

-   路由矩阵构造。
-   Token 排列和通信元数据准备。
-   EP All-to-All。
-   本地 Expert FFN。
-   路由权重乘法。
-   逆向 All-to-All。
-   Token Unpermutation。

当前适配没有实现独立 `dispatch_gmm`、`gmm_combine`、`chunk_pipeline`
或显式通信资源调度能力。也没有在这条路径中设置 Shared Expert，因此不能将
Shared Expert Overlap 收益归因于该实现。

### 8.6 计算量

根据算子 README 的 FLOPs 约定，设：

-   `routes = T × K`
-   `H` 为 Hidden Size
-   `I` 为 Intermediate Size

完整 Gate、Up、Down 三个线性投影的前向有效 FLOPs 约为：

\[ F\_{`\mathrm{forward}`{=tex}} = 6 `\times `{=tex}routes
`\times `{=tex}H `\times `{=tex}I \]

完整反向的有效 FLOPs 约为前向的两倍。

## 9. 训练反向实现

### 9.1 Autograd 路径

`alltoall_megatron` 没有单独实现一个完整的自定义 `moe_backward()`
Kernel。

它的反向来自前向计算图：

``` text
Forward
  |
  +--> Token Permutation
  |
  +--> All-to-All
  |
  +--> Gate / Up Linear
  |
  +--> SwiGLU
  |
  +--> Down Linear
  |
  +--> Top-K Weight
  |
  +--> Token Unpermutation
  |
  v
Output
  |
  v
Autograd Backward
```

### 9.2 专家权重梯度

Autograd 对 Gate、Up 和 Down Linear 计算梯度：

-   `w_gate.grad`
-   `w_up.grad`
-   `w_down.grad`

Gate/Up 的拼接操作保留了梯度关系，因此梯度能够回传到原始的 `w_gate` 和
`w_up` 参数。

### 9.3 输入梯度

反向需要经过专家计算、Combine 和 Dispatch 的计算图，最终得到：

``` text
hidden_states.grad
```

All-to-All 的反向需要采用与前向相反的通信关系。Megatron 标准 `_AllToAll`
Autograd Function 在 backward 中交换 split sizes 并再次执行 All-to-All。

### 9.4 路由权重梯度

当前 L3 路径没有实际执行 Router Linear 和 Top-K 选择。

`common.validation.operation_gradients()` 在不启用 Router Gate
时，对以下输入求梯度：

``` python
(
    work.hidden_states,
    work.topk_weights,
    work.w_gate,
    work.w_up,
    work.w_down,
)
```

所以这里的 `router_weight_grad` 能力应准确理解为：**对输入 Top-K
路由权重的梯度传播能力**，而不是 Router Projection Matrix 的梯度。

只有 L4 Router 路径才会使用 `work.router_weight` 并验证 Router
矩阵梯度；当前 `alltoall_megatron` 并未声明 `router_layer` 能力。

### 9.5 前向与反向测试边界

当前 L3 case 分开定义：

  Case      测试内容             计时范围
  --------- -------------------- -------------------------------------------
  MOE-001   Forward              一次完整 MoE 前向
  MOE-002   Backward             前向计算图在 setup 中构造，计时只覆盖反向
  MOE-003   Forward + Backward   前向和反向在同一个 timed call 内

特别注意：`MOE-003` 不是把 `MOE-001` 和 `MOE-002`
的结果相加。它需要在同一次计时中执行前向和反向。

## 10. 通信量与显存消耗分析

### 10.1 路由 Token 数

每 Rank 的输入 Token 数为 `T`，每个 Token 选择 `K` 个专家：

\[ N\_{`\mathrm{routes}`{=tex}} = T `\times `{=tex}K \]

默认：

\[ N\_{`\mathrm{routes}`{=tex}} = 4096 `\times 6`{=tex} = 24576 \]

即每 Rank 产生 24576 条 Token-Expert 路由记录。

### 10.2 通信 Payload 估算

设：

-   `H=7168`
-   `K=6`
-   `T=4096`
-   BF16 每元素 2 Bytes
-   `q` 为路由到远端 Rank 的比例

在标准 Megatron All-to-All 路径中，逻辑上需要交换：

1.  Dispatch 的 Token Hidden States。
2.  Dispatch 的路由权重。
3.  Combine 的专家输出 Hidden States。

忽略元数据和自 Rank 流量，逻辑 Payload 估算：

\[ B\_{`\mathrm{dispatch}`{=tex}} `\approx `{=tex}q `\times `{=tex}T
`\times `{=tex}K `\times `{=tex}(H+1) `\times 2`{=tex} \]

\[ B\_{`\mathrm{combine}`{=tex}} `\approx `{=tex}q `\times `{=tex}T
`\times `{=tex}K `\times `{=tex}H `\times 2`{=tex} \]

\[ B\_{`\mathrm{total}`{=tex}} `\approx `{=tex}q `\times `{=tex}T
`\times `{=tex}K `\times `{=tex}(2H+1) `\times 2`{=tex} \]

若假设所有路由均发送到远端 Rank，即 `q=1`：

  Payload                                     大小
  -------------------------- ---------------------
  Dispatch Hidden States                   336 MiB
  Dispatch Routing Weights                  48 KiB
  Combine Expert Outputs                   336 MiB
  合计                         约 672 MiB + 48 KiB

这是逻辑通信量的上界估算，不是 HCCL
实际链路流量。实际网络流量取决于本地专家命中比例、路由分布、split sizes
及底层通信实现。

在 EP8、24 个专家均匀分布的理想情况下，每 Rank 拥有 3 个专家，本地专家占
3/24。若路由对所有专家均匀，远端路由比例可近似取
`q=7/8`。但实际统计应使用每个 Rank 的路由 Trace 和 split
sizes，而不是直接用这个理论比例。

### 10.3 主要显存对象

  Tensor                        Shape               默认 BF16 大小
  ----------------------------- ----------------- ----------------
  输入 Hidden States            `[4096, 7168]`              56 MiB
  Packed Routed Hidden States   `[24576, 7168]`            336 MiB
  Dense Probs                   `[4096, 24]`               192 KiB
  Routing Mask                  `[4096, 24]`                96 KiB
  Gate+Up 投影结果              `[24576, 6144]`            288 MiB
  SwiGLU Intermediate           `[24576, 3072]`            144 MiB
  专家输出                      `[24576, 7168]`            336 MiB

以上为主要张量的理论尺寸，不等于实际峰值 HBM 占用。

反向阶段还可能保留 Linear 输入、Gate/Up 中间结果、SwiGLU
激活以及通信和排列映射，因此训练峰值显存通常显著高于只执行前向的情况。

### 10.4 显存与性能瓶颈

潜在瓶颈包括：

1.  Packed Token Hidden States 的大尺寸中间 Buffer。
2.  Gate/Up 拼接权重及其梯度图。
3.  Expert FFN 的中间激活保存。
4.  Token Permutation / Unpermutation 的索引和映射。
5.  All-to-All 输入、输出 Buffer 的分配与同步。
6.  多个本地 Expert 的 Token 数不均衡，造成不同 Expert 的计算负载差异。

当前仓库没有提供该算子的独立通信字节计数，因此不能仅根据 MoE
总耗时计算准确的通信 GB/s。

## 11. 技术优势与限制

### 11.1 技术优势

1.  **使用 Megatron 原生 Dispatcher**：与 Megatron MoE 的 Token
    分发接口保持一致。
2.  **完整训练语义**：可以通过 Autograd 覆盖输入梯度、Top-K
    路由权重梯度和专家权重梯度。
3.  **All-to-All 数据交换**：只需要将 Token 发送到目标专家所在
    Rank，不需要在每个 Rank 上复制完整 Token 集合。
4.  **支持多个本地专家**：通过 `counts` 将接收的 Token 分配给本地不同
    Expert。
5.  **测试语义明确**：L3 前向、反向、前反向分别计时，适合评价完整 Expert
    FFN 性能。

### 11.2 当前限制

  -----------------------------------------------------------------------
  限制                                具体表现
  ----------------------------------- -----------------------------------
  无独立通信能力                      没有独立 `dispatch()` / `combine()`
                                      Backend Entry Point

  不支持 L1                           无法单独评价纯 All-to-All 通信

  不支持 L2                           没有独立 Dispatch+GMM 或
                                      GMM+Combine 融合接口

  无融合 Kernel                       专家计算使用 PyTorch Linear /
                                      SwiGLU

  无显式异步能力                      当前适配未声明 async
                                      dispatch/combine

  无去重                              没有 Rank / Server Dedup 路径

  无动态规划                          没有动态专家规划

  动态 Shape 未适配                   原生 resized workspace lifecycle
                                      尚未完成

  规模有限                            Registry 只支持 EP2 / EP8，EP64 /
                                      EP128 unsupported

  精度有限                            当前仅声明 BF16

  放置约束                            专家 ID 必须连续分片

  路由约束                            当前验证配置要求各 Rank Token 等长
  -----------------------------------------------------------------------

### 11.3 与其他实现的比较边界

`alltoall_megatron` 应与其他后端的 L3 完整 MoE 测试进行比较。

不应直接与以下对象横向比较：

-   L1 的 HCCL AllToAll 单算子延迟。
-   L2 的 Dispatch+GMM 或 GMM+Combine 融合算子延迟。
-   MC2 Dispatch/Combine 单算子延迟。
-   DeepEP 或 MoonEP 的纯通信 Kernel 时间。

如果要分析 Megatron All-to-All 的通信效率，需要单独采集通信
Trace、All-to-All split sizes、Rank Max 时间以及 HCCL 实际链路流量。

### 11.4 依赖版本风险

当前 `dependencies/manifest.yaml` 为纯 Megatron 算子固定了 Megatron Core 0.20.0：

``` text
685fb8bd970185e9ac3283fe32a5d6667bf4b268
```

该依赖项的 `required_by` 包含 `alltoall_megatron`。MindSpeed 算子使用另一个
依赖 `megatron-mindspeed`（Megatron Core 0.12.1 = `a845aa7e...`），不共用环境。

但 vendored AscendEP 原始 `ep/alltoall_megatron/README.md` 曾记录
Megatron 版本：

``` text
a845aa7e12b3a117e24c2352b9e3e60bad2e3a17
```

这两个版本并不相同。当前适配代码调用：

``` python
dispatcher.token_permutation(...)
dispatcher.token_unpermutation(...)
```

因此需要确认当前固定的 Megatron Fork 确实提供这两个接口，并且其
Autograd、Process Group 和 NPU All-to-All 路径与测试预期一致。不能仅以
`import megatron.core` 成功作为完整兼容性证明。

## 12. 性能测试结果及待解决问题

### 12.1 当前测试覆盖

根据算子 README：

**可运行的 L3 完整 MoE Case：**

  Case      测试内容
  --------- --------------------
  MOE-001   Forward
  MOE-002   Backward
  MOE-003   Forward + Backward
  MOE-005   Imbalanced Routing
  MOE-006   Dtype
  MOE-008   Multilayer

**条件支持：**

-   `LAYER-007`：仅在 `workload.routing=real_trace_replay` 时运行。

**当前不能运行：**

-   L1：COMM-001 至 COMM-012 全部不支持。
-   L2：FUSE-001 至 FUSE-009 全部不支持。
-   L3：MOE-004（Recompute）、MOE-007（Concurrent）、MOE-009（Dynamic
    Tokens）不支持。
-   L4：Router、Planner、Dedup 相关用例不支持。

### 12.2 正确性验证

当前公共 Benchmark 的 `validate_moe()`：

-   小规模用例使用独立 FP32 CPU Oracle。
-   大规模用例使用 HCCL All-to-All Collective Reference。
-   BF16 相对 L2 误差阈值为 0.04。
-   训练路径验证 Forward Output、Input Gradient、Routing Weight
    Gradient、Gate/Up/Down Expert Weight Gradients。

需要注意：`operators/alltoall_megatron/tests/test_correctness.py`
调用的是 `check_correctness_entry()`，主要检查 Backend
初始化、能力声明和 Case Planning，并不直接执行完整的 NPU
数值前反向。真正的数值验证发生在实际 Benchmark Case 的运行过程中。

### 12.3 计时边界

当前算子 README 定义：

-   Case 使用 `moe_case`。
-   每个样本执行一次 timed call。
-   `wait` 是 identity。
-   样本结束前执行 `ctx.synchronize()`。

因此计时包含整个 `moe_forward` 的执行，而不只是底层 HCCL All-to-All。

`MOE-002` 的 Forward Graph 在 setup 阶段构建，不计入 Backward
计时；`MOE-003` 则在同一次 timed call 内执行完整前反向。

### 12.4 当前性能结果

当前 Registry 将该实现标记为 `historical_verified`，算子 README 记录过
950DT EP8 的历史验证，并明确要求当前框架重新验证正确性和性能。

但当前仓库的
[`05_results/ep_benchmark_ep8.md`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/05_results/ep_benchmark_ep8.md)
仍是待录入执行环境、配置和分层结果的报告模板。因此目前不应引用该报告给出新的
P50/P95、Tokens/s 或 HBM 峰值数据。

### 12.5 运行方式

从 `ascend_ep/ep/04_scripts` 目录执行：

``` bash
python -m operators.alltoall_megatron.benchmark \
  --config operators/alltoall_megatron/config.yaml
```

默认配置继承 EP8 BF16，测试范围由公共 Benchmark Controller
根据算子能力进行筛选。

### 12.6 建议后续完善

1.  **确认 Megatron 版本**：核对 `685fb8bd...`（Core 0.20.0）的
    `dispatch_preprocess` / `token_dispatch` / `dispatch_postprocess` 六步接口，以及
    MindSpeed 配套 `a845aa7e...`（Core 0.12.1）的 `token_permutation` /
    `token_unpermutation`，并补充兼容性测试。
2.  **补充独立通信 Trace**：记录 Dispatch / Combine
    的实际调用次数、split sizes、通信字节数和 Rank Max 时间。
3.  **补充 HCCL 证据**：确认 NPU All-to-All 实际走的通信路径，并关联
    HCCL 日志或 Profiler Trace。
4.  **拆解端到端耗时**：分别统计 Token Permutation、Dispatch A2A、Expert
    FFN、Combine A2A、Unpermutation。
5.  **补充不均衡分析**：记录每个 Expert 的 Token 数和每个 Rank
    的发送/接收量，区分通信拥塞与 Expert 计算长尾。
6.  **补充显存分析**：采集前向和前反向的 Peak Allocated /
    Reserved，并关联中间张量尺寸。
7.  **补齐当前硬件实测报告**：在 EP8
    上完成当前框架的正确性、性能、显存及 Profiling 结果归档。

------------------------------------------------------------------------

## 参考源码

-   [CANN MC2
    文档结构](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/02_implementations/cann_mc2.md)
-   [alltoall_megatron 算子
    README](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoall_megatron/README.md)
-   [MegatronAllToAllBackend](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoall_megatron/backend.py)
-   [vendored
    demo.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/alltoall_megatron/demo.py)
-   [vendored
    ep/megatron.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/megatron.py)
-   [AscendEPBackend](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/ascendep.py)
-   [L3 MoE
    Cases](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/l3_moe.py)
-   [MoE Case
    公共计时逻辑](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/common.py)
-   [MoE
    正确性校验](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/common/validation.py)
-   [依赖版本清单](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/dependencies/manifest.yaml)
-   [Megatron-LM Token
    Dispatcher](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/token_dispatcher.py)
-   [Megatron-LM All-to-All Autograd
    Mapping](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/tensor_parallel/mappings.py)
