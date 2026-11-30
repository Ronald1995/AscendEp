# FSDP-Turbo AllToAll 实现原理

> 本文按照
> [`cann_mc2.md`](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/02_implementations/cann_mc2.md)
> 的章节结构，分析 `alltoall_fsdpturbo`。重点区分 AscendEP
> 中的适配层、FSDP-Turbo 的原生 EP dispatcher，以及 Benchmark
> 实际测量的边界。
>
> **核心结论：** `alltoall_fsdpturbo` 通过 FSDP-Turbo 的
> `all2all_experts_forward_fn(fused=False)` 执行完整的 AllToAll-based
> MoE 前向。它不是独立 AllToAll
> 通信微基准，而是包含路由数据分发、本地专家计算、结果回传和加权归并的
> L3 完整 MoE 路径。反向能力来自该前向调用建立的 Autograd Graph。

## 1. 项目定位及源码地址

### 1.1 项目定位

`alltoall_fsdpturbo` 是基于 FSDP-Turbo Expert Parallel（EP）实现的 MoE
完整前向/反向 Backend。

它的核心入口为：

``` python
all2all_experts_forward_fn(..., fused=False)
```

该入口接收本 Rank 的 Token、Top-K
专家路由结果、路由权重以及本地专家权重，完成专家并行执行，并返回与输入
Token 顺序一致的输出。

它在当前 Benchmark 中属于 **L3 完整 MoE**，主要用于评估：

-   AllToAll 路由数据分发与结果回传；
-   Expert 输入/输出所需的数据布局转换；
-   本地专家 FFN 计算；
-   Top-K 路由权重加权归并；
-   前向和反向整体性能。

它不是 L1 的独立 AllToAll 通信算子，也不是单独的 AllToAll + GMM 融合
Kernel。

### 1.2 相关源码

  ---------------------------------------------------------------------------------------------------------
  层次           文件/仓库                                                   作用
  -------------- ----------------------------------------------------------- ------------------------------
  算子适配       `operators/alltoall_fsdpturbo/backend.py`                   声明 Backend 能力

  Benchmark 入口 `operators/alltoall_fsdpturbo/benchmark.py`                 调用公共 Benchmark Controller

  算子配置       `operators/alltoall_fsdpturbo/config.yaml`                  选择 EP8 BF16 配置和算子

  算子说明       `operators/alltoall_fsdpturbo/README.md`                    记录接口、支持范围和测试契约

  Vendored 适配  `operators/vendor/ascendep/ep/alltoall_fsdpturbo/demo.py`   调用 FSDP-Turbo 原生入口

  公共适配层     `operators/ascendep.py`                                     加载 vendored 模块、构造
                                                                             layer、组织权重

  公共 Backend   `common/backend.py`                                         定义能力和执行契约

  L3 测试        `benchmarks/cases/l3_moe.py`                                定义完整 MoE 前向/反向测点

  L3 公共逻辑    `benchmarks/cases/common.py`                                构造计时边界、执行梯度计算

  正确性验证     `common/validation.py`                                      与 CPU FP32 或 AllToAll
                                                                             Reference 对比
  ---------------------------------------------------------------------------------------------------------

主要源码链接：

-   [算子目录](https://github.com/Ronald1995/AscendEp/tree/main/ascend_ep/ep/04_scripts/operators/alltoall_fsdpturbo)
-   [FSDP-Turbo 适配
    demo.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/alltoall_fsdpturbo/demo.py)
-   [AscendEP
    公共适配层](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/ascendep.py)
-   [Backend
    注册表](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/registry.yaml)

### 1.3 版本与依赖边界

当前 AscendEp 仓库 vendoring 的 AscendEP 适配代码固定在：

``` text
penn513/ascendep
commit: 24ff84d3ab8c01e1e2071802465173e624e1f89d
```

FSDP-Turbo 本身不是 vendored 进当前目录的代码，而是独立依赖。当前
`dependencies/manifest.yaml` 固定：

``` text
source: https://gitcode.com/Ascend/FSDPTurbo
commit: 474a39a4f367fd740723238ebd3e4695f8c3f26c
module: fsdp_turbo
```

因此需要区分：

1.  `demo.py` 是仓库内可追溯的适配代码；
2.  `all2all_experts_forward_fn` 的内部实现属于外部 FSDP-Turbo 依赖；
3.  仅凭当前 vendored `demo.py` 不能确认 FSDP-Turbo
    内部最终调用的是哪一个具体通信 API、通信 Kernel 或流同步原语。

当前算子 README 将其标记为 `historical_verified`，历史参考报告覆盖 950DT
EP8；当前 Benchmark 框架仍会重新执行正确性和性能验证。

## 2. 支持的硬件与网络拓扑

### 2.1 当前注册约束

  参数                当前支持范围
  ------------------- ------------------------
  Device              NPU
  EP Size             2、8
  Dtype               BF16
  Global Experts      24
  Top-K               6
  Hidden Size         7168
  Intermediate Size   3072
  Token 数            默认每 Rank 4096
  Token 分布          Equal Tokens
  Expert Placement    Contiguous Placement
  SwiGLU Limit        10
  EP64 / EP128        当前标记为 unsupported

每个 Rank 持有的本地专家数量为：

\[ E\_{`\text{local}`{=tex}} = `\frac{E_{\text{global}}}{EP}`{=tex} \]

因此：

-   EP2：每 Rank 12 个专家；
-   EP8：每 Rank 3 个专家。

### 2.2 通信组

Vendored `demo.py` 直接使用：

``` python
dist.group.WORLD
```

作为 FSDP-Turbo AllToAll dispatcher 的通信组。

这意味着当前适配代码假设启动进程组的 WORLD 就是该算子的 EP
通信域。它没有在适配层显式传入一个独立的 `ep_group` 子通信组。

在当前 EP2/EP8 测试中，通常是一张 NPU 对应一个 Rank，所有 Rank 共同构成
EP 通信组。

如果将它嵌入同时包含 DP、TP、PP 的更复杂并行拓扑，需要确认 WORLD
是否仍然等于 EP Group；不能直接假设该适配层可以无修改地复用任意 Hybrid
Parallel Mesh。

### 2.3 平台兼容性注意事项

当前 `dependencies/manifest.yaml` 中 FSDP-Turbo
依赖条目列出的平台元数据，与历史 950DT 测试记录并不完全一致：

-   依赖条目记录的支持 SoC/CANN 范围需要结合实际安装版本核对；
-   上游 `ep/README.md` 记录了 FSDP-Turbo commit `474a39a...` 在 CANN
    9.2.1、torch 2.10.0+cpu、torch_npu 2.10.0.post4 下的适配，并提到
    `group_list` 整数类型和流 API 的适配补丁；
-   `alltoall_fsdpturbo` 模块 README 记录的是历史 950DT EP8
    验证环境，并记载当时容器挂载的 `/opt/fsdpturbo` checkout 为
    `41d479374004696e21f69f9c72094b1d29941987`。这与当前 manifest 固定的
    `474a39a...` 不同；上游 `ep/README.md` 对 `474a39a...`
    的说明主要对应 EP2 测试。因此，历史 EP8
    报告不能直接视为已经在当前固定依赖 Commit 下复现。当前 manifest 的
    FSDP-Turbo 条目还列出了 Ascend910B/Ascend910_93、CANN 8.2.RC1
    的平台元数据，而上游另有 CANN 9.2.1 适配记录，需要结合实际补丁核对。

因此，历史测试通过不等于当前机器上的 FSDP-Turbo、CANN、torch_npu
组合已经自动兼容。应以实际依赖 Commit、补丁和运行时校验结果为准。

## 3. 接口与输入输出

### 3.1 原生调用接口

Vendored 适配的主要逻辑如下：

``` python
def forward(layer, x, ids, weights):
    from fsdp_turbo.distributed.expert_parallel import dispatcher as native

    if hasattr(native, "all2all_experts_forward_fn"):
        return native.all2all_experts_forward_fn(
            x,
            ids.int(),
            weights,
            (layer.gate_up_proj, layer.down_proj),
            layer.num_global_experts,
            layer.expert_ids_per_ep_rank,
            dist.group.WORLD,
            fused=False,
            act_limit=layer.limit,
        )

    from fsdp_turbo.distributed.expert_parallel.dispatcher import (
        get_experts_forward_fn
    )
    if not hasattr(layer, "native_forward"):
        layer.native_forward = get_experts_forward_fn(
            dist.group.WORLD,
            fused=False,
            fixed_router=False,
        )
    return layer.native_forward(layer, x, ids.int(), weights)
```

这里存在两条执行路径：

1.  **优先路径**：直接调用 `all2all_experts_forward_fn`；
2.  **兼容路径**：调用
    `get_experts_forward_fn(..., fused=False, fixed_router=False)`
    获取执行函数，并缓存在 `layer.native_forward`。

当前测试应优先关注第一条路径。第二条是接口兼容回退路径，不应与第一条路径的实际实现混为一谈。

### 3.2 输入张量

  ------------------------------------------------------------------------
  参数                       形状                   含义
  -------------------------- ---------------------- ----------------------
  `x`                        `[T, H]`               当前 Rank 的 Hidden
                                                    States

  `ids`                      `[T, K]`               每个 Token 对应的
                                                    Top-K Global Expert ID

  `weights`                  `[T, K]`               每个 Token 的 Top-K
                                                    路由权重

  `gate_up_proj`             `[E_local, 2I, H]`     本地专家 Gate 和 Up
                                                    权重拼接

  `down_proj`                `[E_local, H, I]`      本地专家 Down 权重

  `num_global_experts`       标量                   全局专家数量，当前为
                                                    24

  `expert_ids_per_ep_rank`   `[E_global]`           Global Expert 到 Rank
                                                    内 Local Expert
                                                    索引的映射

  `ep_group`                 ProcessGroup           当前传入
                                                    `dist.group.WORLD`

  `fused`                    Boolean                当前为 `False`

  `act_limit`                标量                   SwiGLU
                                                    激活裁剪范围，当前为
                                                    10
  ------------------------------------------------------------------------

其中：

-   (T)：每 Rank Token 数；
-   (H)：Hidden Size；
-   (I)：Intermediate Size；
-   (K)：Top-K；
-   (E\_{`\text{local}`{=tex}})：每 Rank 本地专家数。

### 3.3 专家权重布局

公共适配层将 Gate 和 Up 权重拼接：

``` python
self.layer.gate_up_proj = torch.cat(
    (work.w_gate, work.w_up),
    dim=1,
)
```

所以：

\[ W\_{`\text{gate\_up}`{=tex}} `\in`{=tex}
`\mathbb{R}`{=tex}\^{E\_{`\text{local}`{=tex}}`\times`{=tex}2I`\times`{=tex}H}
\]

\[ W\_{`\text{down}`{=tex}} `\in`{=tex}
`\mathbb{R}`{=tex}\^{E\_{`\text{local}`{=tex}}`\times`{=tex}H`\times`{=tex}I}
\]

代码注释特别说明：每次调用都要重新进行权重拼接，以保证权重梯度保留在当前计算图中。因此这不是一次性的初始化操作；在
L3 正式计时中，这个必需的拼接操作也属于完整调用路径的一部分。

### 3.4 输出

原生 forward 返回：

\[ Y `\in`{=tex}`\mathbb{R}`{=tex}\^{T`\times`{=tex}H} \]

输出与输入 Token 的顺序一致，已经完成 Top-K 专家结果的归并。

当前适配层没有分别暴露独立的 `dispatch()` 和 `combine()`
接口，而是通过一次完整 `moe_forward()` 调用完成整个 MoE 路径。

## 4. 软件架构

### 4.1 调用关系

``` text
operators/alltoall_fsdpturbo/benchmark.py
             |
             v
      single_operator()
             |
             v
      Shared Controller
             |
             v
       Backend Registry
             |
             v
 FSDPTurboAllToAllBackend
             |
             v
       AscendEPBackend
             |
       +-----+-------------------+
       |                         |
       v                         v
 initialize()                 prepare()
       |                         |
 source_info()              构造 layer
       |                         |
 import ep.alltoall...demo      |
       |                         |
       +------------+------------+
                    |
                    v
                moe_forward()
                    |
           拼接 gate_up_proj
                    |
                    v
             demo.forward()
                    |
                    v
     all2all_experts_forward_fn
              fused=False
                    |
                    v
          FSDP-Turbo EP Dispatcher
                    |
                    v
        AllToAll + Expert Compute
                    |
                    v
             Output [T, H]
```

### 4.2 Backend 适配

`backend.py` 中的实现非常薄：

``` python
class FSDPTurboAllToAllBackend(AscendEPBackend):
    CAPABILITIES = (
        "moe_forward",
        "moe_backward",
        "router_weight_grad",
        "expert_weight_grad",
    )
```

真正的适配逻辑由公共 `AscendEPBackend` 完成。

初始化阶段：

1.  调用公共 Backend 初始化；
2.  通过 `source_info()` 解析当前 vendored 源码；
3.  默认使用仓库内的 `operators/vendor/ascendep`；
4.  检查 vendored manifest 中记录的上游 Commit 和文件完整性；
5.  将源码根目录加入 `sys.path`；
6.  延迟导入 `ep.alltoall_fsdpturbo.demo`。

这样做的好处是：模块导入阶段不会立即导入 `torch_npu` 和 Native
Library，CPU-only 的静态检查仍然可以执行。

### 4.3 prepare 阶段

`AscendEPBackend.prepare()` 构造原生接口需要的 layer 对象，主要设置：

-   `down_proj`；
-   `hidden_dim`；
-   `num_global_experts`；
-   `limit`；
-   `act_fn = torch.nn.functional.silu`；
-   `expert_ids_per_ep_rank`。

对于连续专家分片，`expert_ids_per_ep_rank` 将 Global Expert ID
映射到其所属 Rank 的本地专家索引。

### 4.4 finalize 阶段

公共适配层在结束时检查：

``` python
release = getattr(self.layer, "release_buffer", None)
if release is not None:
    release()
```

如果原生实现提供 `release_buffer()`，则释放其持有的 Buffer。

这说明适配层考虑了 Native Dispatcher
可能持有跨调用的资源，但当前算子本身没有公开一个完整的 Workspace
生命周期接口。

## 5. 底层通信模型

### 5.1 AllToAll-based Expert Parallel

该实现采用 AllToAll 语义的 Expert Parallel：

-   每个 Rank 持有自己的输入 Token；
-   每个 Token 根据 Top-K 路由到多个 Global Expert；
-   每个 Global Expert 由一个 EP Rank 持有；
-   Token 数据需要发送给对应专家的 Owner Rank；
-   Owner Rank 执行本地专家计算；
-   专家计算结果再回到原始 Token 所属 Rank。

从逻辑上看，它包含两个方向的数据交换：

1.  **Dispatch AllToAll**：输入 Token 激活值从源 Rank 发送到专家 Owner
    Rank；
2.  **Return AllToAll**：专家计算结果从 Owner Rank 返回源 Rank。

``` text
Source Rank
    |
    | Token + Top-K Expert IDs
    v
按 Expert Owner Rank 组织数据
    |
    | Dispatch AllToAll
    v
Destination Rank
    |
    | 本地 Expert FFN
    v
Expert Output
    |
    | Return AllToAll
    v
Source Rank
    |
    | 恢复 Token/Route 顺序
    | Top-K Weight 加权归并
    v
Output [T, H]
```

### 5.2 通信原语的确认边界

当前 vendored 的 `demo.py` 只调用 FSDP-Turbo 的公开入口，没有直接出现：

-   `torch.distributed.all_to_all_single`；
-   `dist.all_to_all`；
-   HCCL 原生通信调用；
-   自定义 AIV/CCU/UDMA Kernel；
-   通信 Buffer 分配和复用细节。

因此不能仅凭当前适配代码断言它的底层一定是
`all_to_all_single`，也不能断言它使用了某个专门的昇腾通信 Kernel。

要确认上述细节，需要继续检查 FSDP-Turbo 固定 Commit 下的：

``` text
fsdp_turbo/distributed/expert_parallel/dispatcher.py
```

以及该文件继续调用的通信、重排和专家计算模块。

### 5.3 fused=False 的含义

当前调用明确传入：

``` python
fused=False
```

而仓库中另一个独立算子 `fused_fsdpturbo` 使用：

``` python
all2all_experts_forward_fn(fused=True)
```

因此这两个 Backend 可以用于比较 FSDP-Turbo 的不同 Dispatcher 模式。

需要注意：`fused=False`
是原生接口的执行模式选择，不能直接推导出内部所有步骤都是同步执行，也不能据此确定内部是否使用多条
Stream 或某种通信 Kernel。精确的融合和同步边界仍需检查 FSDP-Turbo 源码。

## 6. Dispatch 数据流

本节描述 AllToAll MoE 的数据语义。由于 FSDP-Turbo 原生 dispatcher
不在当前仓库中，内部的具体函数名、Buffer 布局和 Kernel
顺序不做未经源码验证的推断。

### 6.1 输入路由

输入包括：

``` text
hidden_states: [T, H]
topk_ids:      [T, K]
topk_weights:  [T, K]
```

例如：

``` text
Token 0 -> Expert 1, Expert 4, Expert 7, ...
Token 1 -> Expert 2, Expert 3, Expert 8, ...
Token 2 -> Expert 0, Expert 5, Expert 6, ...
```

每个 Token 会生成 K 条逻辑路由记录。

### 6.2 Global Expert 到 Rank 的映射

当前默认采用连续专家放置：

\[ owner(e) = `\left`{=tex}`\lfloor`{=tex}
`\frac{e}{E_{\text{global}}/EP}`{=tex} `\right`{=tex}`\rfloor`{=tex} \]

例如 EP8、24 个专家：

  Rank     持有的 Global Expert
  -------- ----------------------
  Rank 0   0、1、2
  Rank 1   3、4、5
  Rank 2   6、7、8
  Rank 3   9、10、11
  Rank 4   12、13、14
  Rank 5   15、16、17
  Rank 6   18、19、20
  Rank 7   21、22、23

原生接口同时接收：

``` python
num_global_experts
expert_ids_per_ep_rank
```

因此它能够根据 Global Expert ID 和当前 Rank 的本地专家布局确定专家归属。

### 6.3 Token 数据分发

逻辑上需要完成：

1.  根据 Top-K ID 确定每条路由的目标专家；
2.  根据 Expert Placement 确定目标 Rank；
3.  将 Token 激活值按目标 Rank 和专家重新组织；
4.  通过 AllToAll 将数据发送到对应 Rank；
5.  在接收侧形成可供本地专家执行的输入布局。

输入激活值的逻辑规模为：

\[ R = T `\times`{=tex}K \]

其中 R 是当前 Rank 产生的专家路由行数。

接收侧的专家数据量取决于所有源 Rank 的路由分布，而不是简单等于本 Rank
的原始 Token 数。

### 6.4 本地专家输入

Dispatch 之后，每个 Rank 获得属于本地专家的 Token 激活值。

这些数据随后进入本地 Gate、Up、Down 专家计算。

这里需要区分：

-   Token 数量：由实际路由决定；
-   专家顺序：由本地专家布局决定；
-   数据行顺序：由原生 Dispatcher 的内部排列决定。

当前 AscendEP 适配层没有公开该内部排列，因此不能把它假设成某一种固定的
`[expert, token, hidden]` 或 `[token, expert, hidden]` 物理布局。

## 7. Combine 数据流

Combine 是完整 MoE forward 的另一半。

### 7.1 专家输出回传

本地专家计算完成后，每条专家路由得到一个输出：

\[ Y\_{t,k} `\in`{=tex}`\mathbb{R}`{=tex}\^{H} \]

这些输出需要按照原始路由记录回到 Token 所属 Rank。

逻辑上需要再次进行跨 Rank 数据交换：

``` text
Expert Owner Rank
       |
       | Expert Output
       v
Return AllToAll
       |
       v
Source Rank
       |
       | 恢复 Token 与 Top-K Route 对应关系
       v
加权归并
```

### 7.2 Top-K 加权归并

对原始 Token (t)，最终输出为：

\[ Y_t = `\sum`{=tex}*{k=1}\^{K} w*{t,k}Y\_{t,k} \]

其中：

-   (w\_{t,k}) 是原始路由权重；
-   (Y\_{t,k}) 是对应专家的输出。

最终结果恢复成：

\[ Y `\in`{=tex}`\mathbb{R}`{=tex}\^{T`\times`{=tex}H} \]

这与原始输入的 Token 顺序和 Hidden Size 对齐。

### 7.3 当前实现的接口边界

当前 Backend 只有：

``` python
moe_forward(work)
```

没有分别实现：

``` python
dispatch(work)
combine(work, ...)
```

所以：

-   可以测试完整 MoE forward；
-   可以测试完整 MoE backward；
-   不可以把它当成独立 Dispatch 延迟；
-   不可以把它当成独立 Combine 延迟；
-   不可以直接从完整 forward 延迟中拆出 AllToAll 的真实耗时。

若要分析 Dispatch 和 Combine 的单独性能，需要 FSDP-Turbo
暴露对应的独立接口，或者直接对原生内部阶段做 Profiling。

## 8. 专家计算及通算融合机制

### 8.1 专家计算结构

当前 Benchmark 传入的专家权重是：

``` text
gate_up_proj: [E_local, 2I, H]
down_proj:    [E_local, H, I]
```

Gate 和 Up 权重被拼接到同一个张量中。

其数学语义为：

\[ G = XW_g\^T \]

\[ U = XW_u\^T \]

\[ A = `\operatorname{SiLU}`{=tex}(`\operatorname{Clamp}`{=tex}(G))
`\odot`{=tex}`\operatorname{Clamp}`{=tex}(U) \]

\[ Y = AW_d\^T \]

其中：

-   (W_g)：Gate 权重；
-   (W_u)：Up 权重；
-   (W_d)：Down 权重；
-   (`\odot`{=tex})：逐元素乘法；
-   `act_limit=10`：当前测试的激活裁剪范围。

上游 `runner.py` 的 CPU FP32 Oracle 明确使用：

``` python
gate, up = F.linear(x[rows], gu[e]).chunk(2, -1)

v = F.linear(
    F.silu(gate.clamp(max=10)) * up.clamp(-10, 10),
    down[e],
)
```

因此该算子的数值正确性需要与包含相同 SwiGLU 裁剪语义的参考实现比较。

### 8.2 通算执行范围

一次完整调用包括：

``` text
Token Routing
    |
    v
Dispatch AllToAll
    |
    v
Local Expert Gate/Up
    |
    v
SwiGLU Activation
    |
    v
Local Expert Down
    |
    v
Return AllToAll
    |
    v
Top-K Weighted Combine
```

因此 L3 测量的是整个专家并行执行过程。

### 8.3 是否属于通信与计算融合 Kernel

不能因为它属于 FSDP-Turbo 就把它归类为原生 AllToAll + GMM 融合 Kernel。

当前算子：

-   使用 `all2all_experts_forward_fn(fused=False)`；
-   没有声明 `dispatch_gmm`；
-   没有声明 `gmm_combine`；
-   没有声明 `chunk_pipeline`；
-   没有独立的通信资源调优接口。

因此它适合作为完整 AllToAll MoE
路径的性能对照，但不适合直接用于衡量原生融合 Kernel 的独立收益。

### 8.4 FLOPs 统计

当前算子 README 使用的有效专家前向 FLOPs 公式为：

\[ F\_{`\text{forward}`{=tex}} = 6 `\times`{=tex}R `\times`{=tex}H
`\times`{=tex}I \]

其中：

\[ R = `\text{routes}`{=tex} \]

完整反向的 FLOPs 估算约为前向的两倍：

\[ F\_{`\text{backward}`{=tex}}
`\approx`{=tex}2F\_{`\text{forward}`{=tex}} \]

这用于完整专家前向/反向计算量统计，不代表通信 FLOPs。

## 9. 训练反向实现

### 9.1 反向实现来源

当前 Backend 没有单独定义 `moe_backward()`、`router_weight_grad()` 或
`expert_weight_grad()` 函数。

它只实现完整前向入口：

``` python
moe_forward(work)
```

其余梯度由原生 forward 建立的 PyTorch Autograd Graph 产生。

公共能力表也明确将以下能力映射到 `moe_forward`：

-   `moe_backward`；
-   `router_weight_grad`；
-   `expert_weight_grad`。

因此这四项能力并不代表四个独立 Native
API，而是一个前向计算图支持的不同梯度验证能力。

### 9.2 主要梯度

常规 L3 训练路径会验证：

  梯度                  说明
  --------------------- -------------------------
  Input Grad            输入 Hidden States 梯度
  Routing Weight Grad   Top-K 路由权重梯度
  Gate Weight Grad      Gate 投影权重梯度
  Up Weight Grad        Up 投影权重梯度
  Down Weight Grad      Down 投影权重梯度

如果输入进一步通过 Router Matrix 计算路由，则还需要验证：

\[ `\nabla`{=tex}W\_{`\text{router}`{=tex}} \]

需要注意：当前 L3 的默认 `router_gate=False`，常规路径直接使用已经生成的
`topk_ids` 和 `topk_weights`。因此常规 L3 反向主要验证的是 Routing
Weight 梯度，不应将它与 Router Matrix 梯度混为一谈。

只有通过 Router Gate 的路径才真正验证 Router Weight Grad。

### 9.3 L3 反向测试边界

当前 L3 实现区分三种测量：

  Case      测量范围
  --------- --------------------------------------------
  MOE-001   仅 Forward
  MOE-002   仅 Backward，前向计算图在 setup 阶段建立
  MOE-003   Forward + Backward，在同一个计时调用中完成

特别注意：

**MOE-003 不等于 MOE-001 + MOE-002。**

它在同一个执行块中完成前向和反向，应该作为一个完整测量值报告。

### 9.4 正确性验证

当前框架的 `validate_moe()` 使用两种参考方式：

1.  当参与验证的整体元素数量不超过 2M 时，使用 CPU FP32 Oracle；
2.  更大规模时，使用公共 AllToAll Reference Backend。

BF16 的当前相对 L2 误差阈值为：

\[ `\text{relative L2}`{=tex} `\le 0.04`{=tex} \]

正确性覆盖：

-   Forward Output；
-   Input Gradient；
-   Routing Weight Gradient；
-   Gate/Up/Down Expert Weight Gradient；
-   Router Weight Gradient（仅 Router Gate 路径）。

## 10. 通信量与显存消耗分析

### 10.1 AllToAll 路由数据量

假设：

-   每 Rank Token 数为 (T)；
-   Top-K 为 (K)；
-   Hidden Size 为 (H)；
-   每个元素字节数为 (B)。

每个 Rank 产生的路由行数：

\[ R = T `\times`{=tex}K \]

每个方向的逻辑激活值 Payload：

\[ S = T `\times`{=tex}K `\times`{=tex}H `\times`{=tex}B \]

BF16 下：

\[ B=2 \]

因此：

\[ S = T `\times`{=tex}K `\times`{=tex}H `\times 2`{=tex} \]

这个值是所有路由的逻辑数据规模，包含本 Rank
本地专家对应的路由；不能直接把它全部解释为跨 Rank 网络流量。

### 10.2 EP8 默认配置估算

当前默认配置：

``` text
T = 4096
K = 6
H = 7168
dtype = BF16
EP = 8
```

每 Rank 每个通信方向的逻辑 Payload：

\[ 4096 `\times 6`{=tex} `\times 7168`{=tex} `\times 2`{=tex} =
352,321,536 `\text{Bytes}`{=tex} \]

约为：

\[ 336 `\text{MiB}`{=tex} \]

EP8 全组每个方向约为：

\[ 336 `\times 8`{=tex} = 2688 `\text{MiB}`{=tex} =
2.625 `\text{GiB}`{=tex} \]

Dispatch 和结果回传两个方向合计约：

\[ 5.25 `\text{GiB}`{=tex} \]

以上是逻辑路由数据量估算，不是实测网络流量。真实跨 Rank
流量还取决于本地路由比例、通信实现是否传输本地数据、Padding、Metadata
和内部 Buffer 布局。

在默认均衡路由、连续专家放置的假设下，每个 Rank 持有 3/24 个专家，因此约
12.5% 的路由落在本 Rank，其余约 87.5% 需要跨 Rank
交换。该比例只适用于此均衡路由假设，不能推广到偏斜路由。

### 10.3 本地专家权重规模估算

EP8 时每 Rank 3 个专家：

Gate/Up 权重：

\[ 3 `\times 2`{=tex} `\times 3072`{=tex} `\times 7168`{=tex}
`\times 2`{=tex} \]

约为 252 MiB。

Down 权重：

\[ 3 `\times 7168`{=tex} `\times 3072`{=tex} `\times 2`{=tex} \]

约为 126 MiB。

本地专家权重合计约：

\[ 378 `\text{MiB}`{=tex} \]

这个估算不包含梯度、优化器状态、激活值、通信
Buffer、临时布局转换和其他训练资源。

### 10.4 动态 Shape 和 Buffer

当前注册表明确记录：

``` text
dynamic_shapes:
  Native resized workspace lifecycle is pending
```

这表示当前适配尚未完成原生 Workspace 的动态尺寸调整生命周期。

因此当前正确的适用范围是固定且已验证的 Shape，不应直接假设不同 Token
数、不同路由接收量或不同 EP Size 下的 Buffer 都可以安全地动态 Resize
和复用。

## 11. 技术优势与限制

### 11.1 技术优势

1.  **复用 FSDP-Turbo 原生实现**：没有在 Benchmark 中重新手写 AllToAll
    MoE。
2.  **完整执行路径**：可以衡量通信和专家计算组合后的实际性能。
3.  **支持 Autograd**：同一前向图支持输入和专家权重梯度验证。
4.  **适配层较薄**：公共 AscendEPBackend
    负责初始化、权重组织和资源释放。
5.  **源码版本可追踪**：AscendEP 适配代码 vendored 并固定
    Commit，避免运行时依赖不受控的外部 checkout。

### 11.2 当前能力限制

  能力                               当前情况
  ---------------------------------- -----------------------------------
  完整 MoE Forward                   支持
  完整 MoE Backward                  支持
  Router Weight Grad                 声明支持，需 Router Gate 路径验证
  Expert Weight Grad                 支持
  独立 Dispatch                      不支持
  独立 Combine                       不支持
  Cached Dispatch                    不支持
  Async Dispatch                     不支持
  Async Combine                      不支持
  Dispatch + GMM 单独融合测量        不支持
  Chunk Pipeline                     不支持
  Rank/Server Dedup                  不支持
  EP64/EP128                         不支持
  Dynamic Shape Workspace 生命周期   待完善

### 11.3 主要工程限制

**限制一：原生实现不在当前仓库。**

当前只能从适配层确认接口和数据组织，不能从本仓库直接审查 FSDP-Turbo
内部的通信 Kernel、流同步和 Workspace 生命周期。

**限制二：无法作为 L1 通信基线。**

它没有独立 Dispatch/Combine API，完整输出已经包含专家计算和加权归并。

**限制三：EP 范围有限。**

当前注册只支持 EP2/EP8，不能将 EP8 的表现直接外推到 EP64/EP128。

**限制四：WORLD 通信组假设。**

当前 `demo.py` 使用 `dist.group.WORLD`，没有显式区分更复杂 Hybrid
Parallel 场景中的 EP 子通信组。

**限制五：依赖版本和历史验证环境需要对齐。**

当前 manifest 固定 FSDP-Turbo `474a39a...`，上游历史 EP8
模块说明还记录了单独的服务器 checkout
信息。做跨环境性能比较时，应同时记录实际 FSDP-Turbo
Commit、CANN、torch、torch_npu 和适配补丁。

## 12. 性能测试结果及待解决问题

### 12.1 历史验证状态

当前 README 将该算子标记为：

``` text
historical_verified
```

历史参考报告覆盖 950DT EP8。

这代表有历史测试证据，不代表当前仓库运行环境已经完成新的 NPU 验收。当前
Benchmark 仍需要执行正确性和性能验证。

### 12.2 当前 Benchmark 覆盖范围

README 的 Benchmark Contract 声明该 Backend 能力级支持：

  层次   Case      能力
  ------ --------- ---------------------
  L3     MOE-001   Forward
  L3     MOE-002   Backward
  L3     MOE-003   Forward + Backward
  L3     MOE-005   Imbalanced Workload
  L3     MOE-006   Dtype
  L3     MOE-008   Multilayer

条件支持：

-   `LAYER-007`：只有 `workload.routing=real_trace_replay` 时运行。

当前不能运行：

-   L1：COMM-001 至 COMM-012；
-   L2：FUSE-001 至 FUSE-009；
-   L3：MOE-004、MOE-007、MOE-009；
-   L4：LAYER-001 至 LAYER-006、LAYER-008、LAYER-009。

主要原因包括：

-   没有独立的 Dispatch/Combine 能力；
-   没有 Cached/Async Dispatch/Combine 接口；
-   没有 Dedup 路径；
-   没有 Chunk Pipeline；
-   Native resized workspace 生命周期尚未完成。

### 12.3 计时边界

当前计时使用 `moe_case`：

-   Forward：计入完整 `backend.moe_forward()`；
-   Backward-only：在 setup 中构建前向图，正式计时只测反向；
-   Forward + Backward：在同一个 timed call 中执行；
-   `wait` 为 identity；
-   每个 sample 在 `ctx.synchronize()` 后结束。

因此，结果包含：

-   必需的权重布局拼接；
-   原生 AllToAll 路由分发；
-   本地专家计算；
-   结果回传；
-   Top-K 加权归并；
-   对应 Case 的反向计算（如果是训练 Case）。

不要将它的总耗时直接解释成通信耗时。

### 12.4 运行命令

从 `ascend_ep/ep/04_scripts/` 目录执行：

``` bash
python -m operators.alltoall_fsdpturbo.benchmark \
  --config operators/alltoall_fsdpturbo/config.yaml
```

算子配置继承：

``` yaml
extends: ../../configs/ep8_bf16.yaml
operators: [alltoall_fsdpturbo]
```

默认 EP8 配置为：

``` text
EP Size: 8
TP Size: 1
Experts: 24
Top-K: 6
Tokens per Rank: 4096
Routing: balanced
Dtype: BF16
Hidden Size: 7168
Intermediate Size: 3072
```

### 12.5 待解决问题

后续若要深入评价 FSDP-Turbo AllToAll 的通信性能，建议优先完成以下工作：

1.  **补充 FSDP-Turbo 内部源码分析**：检查固定 Commit 下 `dispatcher.py`
    的 `all2all_experts_forward_fn`，确认具体调用链。
2.  **确认真实通信原语**：明确使用的 HCCL/AllToAll API、通信
    Buffer、Stream 和同步语义。
3.  **补充阶段级 Profiling**：区分路由整理、Dispatch、Expert FFN、Return
    AllToAll 和 Combine 的耗时。
4.  **验证动态 Shape**：完善接收数量变化时的 Workspace
    Resize、复用和释放。
5.  **补充独立通信对照**：使用 L1 HCCL AllToAll 基线作为通信参考，不要把
    L3 完整 MoE 的耗时与 L1 直接比较。
6.  **统一依赖验证矩阵**：明确 FSDP-Turbo Commit 与 CANN/torch_npu
    版本、补丁和 SoC 的对应关系。
7.  **扩展 EP 规模**：在原生实现支持并完成验证后，再开放 EP64/EP128。

------------------------------------------------------------------------

## 总结

`alltoall_fsdpturbo` 的本质是 **FSDP-Turbo 原生 AllToAll Dispatcher
驱动的完整 MoE 执行路径**。

它通过单一的 `all2all_experts_forward_fn(fused=False)`
完成专家并行前向，并依靠 Autograd Graph 提供反向梯度。

它适合回答：

-   FSDP-Turbo 非 fused AllToAll 路径下，完整 MoE 前向需要多少时间？
-   完整 MoE 前反向的综合性能如何？
-   不同路由负载下完整执行性能如何变化？
-   与其他完整 MoE Backend 相比，整体性能处于什么水平？

它不能单独回答：

-   AllToAll 通信 Kernel 本身有多快？
-   Dispatch 和 Combine 各自耗时多少？
-   通信与 GMM 的原生融合收益是多少？
-   EP64/EP128 下的扩展效率如何？

因此，在 Ascend EP Benchmark 中，它应该定位为 **L3 完整 MoE 对照
Backend**，并与 L1 HCCL AllToAll、L0 通信硬件基线以及其他 L3 完整 MoE
实现配合分析。

## 参考源码

1.  [CANN MC2
    章节模板](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/02_implementations/cann_mc2.md)
2.  [alltoall_fsdpturbo
    README](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoall_fsdpturbo/README.md)
3.  [alltoall_fsdpturbo
    backend.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoall_fsdpturbo/backend.py)
4.  [alltoall_fsdpturbo
    demo.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/alltoall_fsdpturbo/demo.py)
5.  [AscendEP
    公共适配层](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/ascendep.py)
6.  [Benchmark
    Registry](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/registry.yaml)
7.  [L3 MoE Case
    实现](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/l3_moe.py)
8.  [L3
    公共测试逻辑](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/common.py)
9.  [正确性验证](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/common/validation.py)
10. [AscendEP 上游 FSDP-Turbo
    demo](https://github.com/penn513/ascendep/blob/24ff84d3ab8c01e1e2071802465173e624e1f89d/ep/alltoall_fsdpturbo/demo.py)
11. [AscendEP 上游
    Runner](https://github.com/penn513/ascendep/blob/24ff84d3ab8c01e1e2071802465173e624e1f89d/ep/runner.py)
12. [Ascend FSDP-Turbo](https://gitcode.com/Ascend/FSDPTurbo)
