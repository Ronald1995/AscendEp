# CANN AllToAllV + GMM

本文按照 [`cann_mc2.md`](./cann_mc2.md) 的章节结构，梳理
`alltoallv_gmm_cann` 的源码实现、数据流、融合边界、反向传播和 Benchmark
口径。分析以当前仓库 `main` 分支中的 vendored adapter 和共享 Benchmark
框架为准。

## 1. 项目定位及源码地址

### 1.1 项目定位

`alltoallv_gmm_cann` 是一个基于 CANN / `torch_npu` 原生融合算子的 MoE
Expert Parallel 实现。它不是单独的 AllToAllV 通信实现，而是把路由 Token
的 AllToAllV、Permute 和
GroupedMatMul（GMM）组合成两个方向相反的融合算子：

-   **Dispatch + GMM-1**：先 AllToAllV，再按本地专家 Permute，最后执行
    Gate/Up 的 GroupedMatMul。
-   **GMM-2 + Combine**：先执行 Down Projection 的 GroupedMatMul，再
    Unpermute，最后通过 AllToAllV 将结果送回 Token 来源 Rank。

原生 API：

-   `torch_npu.npu_alltoallv_gmm`
-   `torch_npu.npu_gmm_alltoallv`

因此其核心价值是缩短 MoE Expert Parallel 中通信与专家矩阵乘之间的 Python
调度边界，并允许算子内部安排通信、数据重排和计算，而不是提供一个可独立测量的纯
AllToAllV 后端。

### 1.2 源码入口

  ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  文件                                                                                                                                 作用
  ------------------------------------------------------------------------------------------------------------------------------------ -----------------------------------
  [`operators/alltoallv_gmm_cann/README.md`](../04_scripts/operators/alltoallv_gmm_cann/README.md)                                     能力、约束、测试覆盖和计时契约

  [`operators/alltoallv_gmm_cann/backend.py`](../04_scripts/operators/alltoallv_gmm_cann/backend.py)                                   注册为 `FusedGMMBackend` 的薄适配器

  [`operators/alltoallv_gmm_cann/benchmark.py`](../04_scripts/operators/alltoallv_gmm_cann/benchmark.py)                               调用共享 Benchmark Controller

  [`operators/alltoallv_gmm_cann/config.yaml`](../04_scripts/operators/alltoallv_gmm_cann/config.yaml)                                 默认继承 EP8 BF16 配置

  [`operators/vendor/ascendep/ep/alltoallv_gmm_cann/demo.py`](../04_scripts/operators/vendor/ascendep/ep/alltoallv_gmm_cann/demo.py)   核心 forward 和自定义 Autograd 实现

  [`operators/vendor/ascendep/ep/runner.py`](../04_scripts/operators/vendor/ascendep/ep/runner.py)                                     上游 adapter
                                                                                                                                       自带的独立验证与测试入口

  [`operators/ascendep.py`](../04_scripts/operators/ascendep.py)                                                                       vendored adapter 的加载、来源校验及
                                                                                                                                       `FusedGMMBackend` 实现

  [`benchmarks/cases/l2_fusion.py`](../04_scripts/benchmarks/cases/l2_fusion.py)                                                       L2 融合测试及其正确性对照

  [`benchmarks/cases/l3_moe.py`](../04_scripts/benchmarks/cases/l3_moe.py)                                                             L3 完整 MoE 前向、反向和前反向测试
  ------------------------------------------------------------------------------------------------------------------------------------------------------------------------

### 1.3 上游来源

当前仓库 vendored 的上游代码来自：

-   上游仓库：[penn513/ascendep](https://github.com/penn513/ascendep)
-   固定 Commit：`24ff84d3ab8c01e1e2071802465173e624e1f89d`
-   vendored
    文件：`operators/vendor/ascendep/ep/alltoallv_gmm_cann/demo.py`

`operators/ascendep.py` 默认从仓库内的 vendored 目录导入 adapter，并校验
`VENDOR.json` 中记录的 commit 和文件完整性；`EP_ASCENDEP_ROOT`
仅作为显式开发覆盖入口。因此当前 Benchmark 不要求运行时再 checkout
上游仓库。

## 2. 支持的硬件与网络拓扑

### 2.1 仓库声明的验证范围

`operators/registry.yaml` 对该算子的约束为：

  维度               当前声明
  ------------------ --------------------------------------------
  Device             NPU
  dtype              BF16
  EP size            2、8
  Global experts     24
  Top-K              6
  Token 分布         各 Rank 等长
  Expert placement   连续 Rank 放置
  SwiGLU clamp       10
  动态 Shape         尚未适配 native resized workspace 生命周期

这里的 EP2/EP8 是当前 Benchmark Registry 的验证范围，不代表 API
只支持这两个 EP
size，也不代表所有文档列出的硬件规模都已经在本仓库完成测试。

### 2.2 默认 EP8 配置

`operators/alltoallv_gmm_cann/config.yaml` 继承
`configs/ep8_bf16.yaml`，后者再继承
`base_benchmark.yaml`。默认模型参数为：

  参数                     默认值
  -------------------- ----------
  EP size                       8
  TP size                       1
  Hidden size                7168
  Intermediate size          3072
  Global experts               24
  Top-K                         6
  dtype                      BF16
  Tokens per Rank            4096
  Routing                balanced
  每 Rank 本地专家数            3

连续放置时，EP8 每 Rank 持有 3 个专家；EP2 每 Rank 持有 12
个专家。全局专家数保持 24。

### 2.3 通信域要求

原生融合算子接收的是 HCCL communicator name（`hcom`），不是 Python 的
`ProcessGroup` 对象。代码通过 NPU backend 的 `get_hccl_comm_name()`
获取通信域标识，再传入原生 API。

需要区分两条调用路径：

-   `FusedGMMBackend.dispatch_gmm()` / `gmm_combine()` 使用
    `ctx.ep_group` 获取 HCCL communicator。
-   vendored `demo.forward()` 使用 `dist.group.WORLD` 获取
    communicator，并通过 `dist.get_world_size()` 取得 EP size。

当前默认配置为 `TP=1`，进程组规模就是 EP size，因此 WORLD 与 EP group
重合。若未来在一个更大的 WORLD 中建立 EP 子组，`demo.forward()` 这条 L3
路径需要改成显式使用 EP group，否则通信域和 rank 语义可能不一致。

### 2.4 通信引擎不能仅凭 API 名称推断

当前 `demo.py` 没有传入 `comm_mode`。当前 `torch_npu` API 文档对 950DT
的说明是：

-   `comm_mode=None`：默认使用 AI CPU 通信。
-   `comm_mode="ai_cpu"`：使用 AI CPU 通信。
-   `comm_mode="ccu"`：在支持的产品和 EP 配置下选择 CCU 通信。

所以这份实现是 **CANN 原生 AllToAllV+GMM 融合 API
路径**，但不能直接称为"CCU 通信实现"或"CCU MC2 路径"。如果要研究 CCU
路径，需要显式传入 `comm_mode="ccu"`，并验证 `npu_gmm_alltoallv`
对应版本和硬件的支持情况。

## 3. 接口与输入输出

### 3.1 输入张量

设：

-   (T)：当前 Rank 的原始 Token 数。
-   (K)：每个 Token 选择的专家数，当前为 6。
-   (H)：Hidden size，当前为 7168。
-   (I)：Intermediate size，当前为 3072。
-   (E)：全局专家数，当前为 24。
-   (P)：EP size。
-   (e=E/P)：每 Rank 本地专家数。
-   (R=T`\times `{=tex}K)：当前 Rank 展开的 route 行数。

主要输入：

  输入              Shape          含义
  ----------------- -------------- ---------------------------
  `hidden_states`   `[T, H]`       原始 Token 隐状态
  `topk_ids`        `[T, K]`       每个 Token 的全局专家 ID
  `topk_weights`    `[T, K]`       对应路由权重
  `gate_up_proj`    `[e, 2I, H]`   本地专家 Gate/Up 权重拼接
  `down_proj`       `[e, H, I]`    本地专家 Down 权重

`topk_ids` 和 `topk_weights` 是 Benchmark Workload
预先生成的输入；Router logits 计算和 Top-K 选择不在该算子的核心调用内。

### 3.2 send_counts / recv_counts

原生 API 的两个 count list 长度均为 `e * P`，当前等于全局专家数 24。

-   `send_counts[j]`：当前 Rank 发往第 `j` 个全局专家分片的 route 数。
-   `recv_counts[j]`：当前 Rank 从各来源 Rank 接收、最终归属本 Rank
    专家的 route 数，按来源 Rank 和本地专家组织。
-   `sum(send_counts)`：当前 Rank 发出的 route 总数，即
    (T`\times `{=tex}K)。
-   `sum(recv_counts)`：当前 Rank 收到的 route 总数，记为 (A)。

各 Rank 的全局 route 数量守恒：

\[ `\sum`{=tex}*{r=0}\^{P-1} A_r = `\sum`{=tex}*{r=0}\^{P-1} T_r K \]

注意：这里的"各 Rank 等长"是输入 Token 数相同，不是每个专家收到的 Token
数相同。AllToAllV 的意义正是允许不同专家分片收到不同数量的 Token。

### 3.3 两个融合 API

#### `npu_alltoallv_gmm`

代码调用：

``` python
y, _, permute_out = torch_npu.npu_alltoallv_gmm(
    x,
    weight,
    hcom,
    ep_world_size,
    send_counts,
    recv_counts,
    trans_gmm_weight=True,
    permute_out_flag=True,
)
```

路由专家的数据流：

\[ `\text{AllToAllV}`{=tex} `\rightarrow`{=tex} `\text{Permute}`{=tex}
`\rightarrow`{=tex} `\text{GroupedMatMul}`{=tex} \]

主要输入输出：

  ------------------------------------------------------------------------------------------
  项目                    Shape                   含义
  ----------------------- ----------------------- ------------------------------------------
  `gmm_x`                 `[R, H1]`               已按目标全局专家排序的 Token route rows

  `gmm_weight`            `[e, H1, N1]` 语义布局  本地专家 GMM 权重；由 `trans_gmm_weight`
                                                  控制转置

  `send_counts`           `[e*P]`                 发往各专家分片的 Token 数

  `recv_counts`           `[e*P]`                 从各来源接收的 Token 数

  `gmm_y`                 `[A, N1]`               本地专家 GMM 输出

  `permute_out`           `[A, H1]`               通信并按本地专家排列后的输入，可用于反向
                                                  Wgrad
  ------------------------------------------------------------------------------------------

本实现设置 `permute_out_flag=True`，因此额外保留 `permute_out`，供
Gate/Up 权重梯度计算使用。

#### `npu_gmm_alltoallv`

代码调用：

``` python
y, _ = torch_npu.npu_gmm_alltoallv(
    x,
    weight,
    hcom,
    ep_world_size,
    send_counts,
    recv_counts,
    trans_gmm_weight=True,
)
```

路由专家的数据流：

\[ `\text{GroupedMatMul}`{=tex} `\rightarrow`{=tex}
`\text{Unpermute}`{=tex} `\rightarrow`{=tex} `\text{AllToAllV}`{=tex} \]

主要输入输出：

  项目            Shape                    含义
  --------------- ------------------------ -----------------------------------------
  `gmm_x`         `[A, H1]`                本地专家分组后的输入
  `gmm_weight`    `[e, H1, N1]` 语义布局   本地专家 GMM 权重
  `send_counts`   `[e*P]`                  当前 Rank 发回各来源 Rank 的 route 数
  `recv_counts`   `[e*P]`                  当前 Rank 从各专家 Rank 收到的 route 数
  `y`             `[R, N1]`                已返回 Token 来源 Rank 的结果

### 3.4 可选共享专家分支没有被使用

两个 API 都提供 `mm_x` / `mm_weight` 参数，用于并行融合 Shared Expert
MatMul。但当前 `demo.py` 调用时没有传入这两个参数，因此：

-   当前 Benchmark 只覆盖 routed experts。
-   不包含 shared expert MatMul。
-   不能把 API 的共享专家融合能力算作该测试已经验证的能力。

## 4. 软件架构

### 4.1 适配器继承关系

``` text
AllToAllVGMMCANNBackend
        |
        v
   FusedGMMBackend
        |
        v
   AscendEPBackend
        |
        v
      EPBackend
```

`operators/alltoallv_gmm_cann/backend.py` 只声明能力并继承
`FusedGMMBackend`，不重复实现通信和计算逻辑。

### 4.2 运行时加载

`AscendEPBackend.initialize()` 的核心工作：

1.  解析默认 vendored 源码路径，或读取 `EP_ASCENDEP_ROOT` 覆盖路径。
2.  校验 vendored manifest 和固定 Commit。
3.  将 adapter 根目录加入 `sys.path`。
4.  按 Registry 中的 `upstream` 名称导入 `ep.alltoallv_gmm_cann.demo`。
5.  校验最终导入文件确实位于选定的源码根目录内。

`prepare()` 创建供 demo 使用的 `layer` 对象，其中包括本地
`down_proj`、全局专家数、SwiGLU limit 等信息。`moe_forward()` 每次将
`w_gate` 和 `w_up` 拼接成 `gate_up_proj`，再调用 `demo.forward()`。

### 4.3 两类执行入口

**完整 MoE 路径：**

``` text
L3 case
  -> backend.moe_forward(work)
  -> demo.forward(layer, hidden_states, topk_ids, topk_weights)
  -> DispatchLinear
  -> SwiGLU
  -> CombineLinear
  -> inverse route + topk weighted sum
```

**L2 单段融合路径：**

``` text
FUSE-002 -> backend.dispatch_gmm(work)
          -> DispatchLinear.apply(...)

FUSE-004 -> backend.gmm_combine(work, activation)
          -> CombineLinear.apply(...)
```

L2 直接测量适配器提供的融合半段，L3 调用完整 `demo.forward()`。

### 4.4 当前 Benchmark 入口

`operators/alltoallv_gmm_cann/benchmark.py` 调用：

``` python
single_operator("alltoallv_gmm_cann")
```

因此正式 Benchmark 使用仓库的共享 Controller、Workload、Case
Handler、正确性校验和报告流程，而不是直接调用上游 `ep.runner.run()`。

`demo.py` 的 `if __name__ == "__main__"` 仍保留上游独立 runner
入口。两种入口的计时、配置和验证流程不要混为一谈。

## 5. 底层通信模型

### 5.1 通信域与 HCCL Handle

原生算子不接收 `ProcessGroup`，而是接收字符串形式的 HCCL communicator
name：

``` python
comm = dist.group.WORLD._get_backend(x.device).get_hccl_comm_name(
    dist.get_rank()
)
```

在共享 Benchmark 的 L2 路径中，则通过 `ctx.ep_group` 获取对应的 HCCL
communicator。

### 5.2 Count Metadata 交换

在真正执行融合算子之前，需要知道每个来源 Rank 发往各全局专家的 Token
数量。

核心逻辑：

``` python
flat = topk_ids.flatten()
order = flat.argsort(stable=True)

send = torch.bincount(flat, minlength=num_global_experts)
recv = torch.empty_like(send)
dist.all_to_all_single(recv, send)

counts = recv.view(ep_world_size, -1).sum(0)
```

其含义：

1.  将 `[T,K]` 的专家 ID 展平为 `[T*K]`。
2.  按全局专家 ID 稳定排序，得到 route 顺序 `order`。
3.  统计每个全局专家的 route 数，形成 `send`。
4.  使用一次小型 `all_to_all_single` 交换各 Rank 的专家计数。
5.  将收到的计数 reshape 为 `[P,e]`，沿来源 Rank
    维求和，得到每个本地专家的 `counts`。

这个 `all_to_all_single` 是 count metadata 交换，不是激活数据的
AllToAllV。真正的激活数据交换发生在 `npu_alltoallv_gmm` /
`npu_gmm_alltoallv` 内部。

### 5.3 两层数据重排

本实现有两种不同的排列：

-   **发送端按全局专家排序**：Python 侧用 `order` 对输入 Token
    展开并排序，使每个目标专家对应的 route 连续。
-   **接收端按本地专家分组**：融合算子内部 AllToAllV 后执行
    Permute，使同一本地专家的输入连续，供 GMM 使用。

这两个步骤解决不同问题：前者组织发往不同专家分片的数据，后者组织接收数据以适配分组矩阵乘。

### 5.4 通信引擎与拓扑边界

虽然底层传入 HCCL communicator，但具体通信执行引擎由 `comm_mode` 等 API
参数和产品支持情况决定。当前代码未显式指定 `comm_mode`，所以在 950DT
上应按 API 默认 AI CPU 模式理解，不能仅凭 `hcom` 就认定使用 CCU。

如果需要对比 AI CPU 和 CCU，需要把 `comm_mode`
做成显式配置维度，并保证两个方向的融合 API 使用一致的通信模式。

## 6. Dispatch 数据流

### 6.1 Token Route 展开

输入：

-   `x`: `[T,H]`
-   `ids`: `[T,K]`
-   `weights`: `[T,K]`

首先将 Top-K route 展开并按专家排序：

``` python
flat = ids.flatten()
order = flat.argsort(stable=True)
packed = x[order // ids.shape[1]]
```

`order // K` 把展平 route 的索引映射回原始 Token 行，因此同一个 Token
会按其 Top-K 路由被复制 K 次。

`packed` 的 shape 为 `[T*K,H]`，并按全局专家 ID 排序。`send_counts`
对应每个全局专家的 route 数。

### 6.2 原生融合调用

``` python
gu, _, received = torch_npu.npu_alltoallv_gmm(
    packed,
    gate_up_proj,
    comm,
    ep_world_size,
    send_counts,
    recv_counts,
    trans_gmm_weight=True,
    permute_out_flag=True,
)
```

逻辑数据流：

``` text
Rank-local hidden_states [T,H]
        |
        | Top-K route 展开：每个 Token 复制 K 份
        v
packed [T*K,H]，按全局 Expert ID 排序
        |
        | HCCL AllToAllV（融合算子内部）
        v
接收端 route rows [A,H]
        |
        | Permute：按本地 Expert 分组
        v
本地专家连续输入 [A,H]
        |
        | GroupedMatMul（Gate + Up）
        v
gate_up [A,2I]
```

这里的 `gate_up_proj` 是 `torch.cat((w_gate, w_up), dim=1)`
的结果，shape 为 `[e,2I,H]`。`trans_gmm_weight=True` 表示 GMM
按转置后的权重语义执行，从而完成输入 `[A,H]` 到输出 `[A,2I]` 的映射。

### 6.3 接收端输出与反向辅助数据

原生 API 返回：

-   `gu`：Gate/Up GMM 结果，shape `[A,2I]`。
-   第二个返回值：Shared Expert 输出；本实现未启用。
-   `received`：Permute 后的专家输入，shape `[A,H]`。

`received` 不是多余的调试输出。它在反向传播中作为 Gate/Up
权重梯度的输入矩阵，避免反向时重新构造专家输入布局。

## 7. Combine 数据流

### 7.1 SwiGLU 激活

Dispatch 的 `gate_up` 输出按最后一维拆分：

``` python
gate, up = gu.chunk(2, dim=-1)
activation = (
    F.silu(gate.clamp(max=limit))
    * up.clamp(-limit, limit)
)
```

当前 `limit=10`。这段激活计算在 Python/PyTorch 层执行，不在
`npu_alltoallv_gmm` 的 fused kernel 中。

得到的 `activation` shape 为 `[A,I]`，行顺序仍按本地专家分组。

### 7.2 GMM-2 + AllToAllV

``` python
output, _ = torch_npu.npu_gmm_alltoallv(
    activation,
    down_proj,
    comm,
    ep_world_size,
    recv_counts,
    send_counts,
    trans_gmm_weight=True,
)
```

这里交换了 Dispatch 的 count 顺序：

-   Combine 当前 Rank 的发送计数使用原 Dispatch 的 `recv_counts`。
-   Combine 当前 Rank 的接收计数使用原 Dispatch 的 `send_counts`。

原因是 Combine 的数据方向与 Dispatch 相反：本 Rank
现在持有专家计算结果，需要按来源 Rank 将 Token 输出送回去。

逻辑数据流：

``` text
本地专家 activation [A,I]
        |
        | GroupedMatMul（Down Projection）
        v
本地专家输出 [A,H]
        |
        | Unpermute：恢复来源 Rank / route 顺序
        v
待回传 route rows
        |
        | AllToAllV（融合算子内部，反向发送）
        v
原 Token 来源 Rank 的输出 [T*K,H]
```

### 7.3 恢复 Top-K 顺序并聚合

`CombineLinear` 返回的输出仍按前面发送端的 route 顺序组织，随后执行：

``` python
output = output[order.argsort()]
output = output.reshape(T, K, H)
result = (output * topk_weights.unsqueeze(-1)).sum(1)
```

其中：

-   `order.argsort()` 是 `order` 的逆排列，恢复原始 `[T,K]` route 顺序。
-   reshape 将 route 维恢复为 `[T,K,H]`。
-   乘以路由权重后沿 K 维求和，得到 `[T,H]` 的 MoE 输出。

因此完整 Combine 不只是 GMM+AllToAllV，还包含 Python 侧 inverse
permutation、reshape 和 routing-weight aggregation。

## 8. 专家计算及通算融合机制

### 8.1 两个融合方向

  ------------------------------------------------------------------------------
  阶段              原生算子              执行顺序          计算含义
  ----------------- --------------------- ----------------- --------------------
  Dispatch + GMM-1  `npu_alltoallv_gmm`   AllToAllV →       Token
                                          Permute → GMM     发往专家后立即执行
                                                            Gate/Up

  GMM-2 + Combine   `npu_gmm_alltoallv`   GMM → Unpermute → 专家执行 Down
                                          AllToAllV         后立即回传 Token
  ------------------------------------------------------------------------------

这两种融合的顺序不同，不能将其简单理解为同一个 AllToAllV
算子的正反向封装。

### 8.2 融合边界

当前完整前向仍然存在以下独立阶段：

1.  Python 侧 Top-K route 展开、排序和 count metadata 交换。
2.  `npu_alltoallv_gmm`：Dispatch + Gate/Up GMM。
3.  PyTorch clamp、SiLU 和逐元素乘法。
4.  `npu_gmm_alltoallv`：Down GMM + Combine。
5.  Python 侧 inverse permutation、routing weight 乘法和 Top-K 求和。

所以它实现的是 **通信与 GMM 的两段融合**，不是整层 MoE 的单 Kernel
融合。SwiGLU、路由元数据准备和最终加权归并仍位于融合算子外部。

### 8.3 计算量

对每个 route，Gate/Up 合并矩阵乘的计算量约为：

\[ 2 `\times `{=tex}H `\times `{=tex}(2I) = 4HI \]

Down Projection 的计算量约为：

\[ 2 `\times `{=tex}I `\times `{=tex}H = 2HI \]

因此完整专家前向的有效 FLOPs 约为：

\[ F\_{`\text{forward}`{=tex}} = 6 `\times `{=tex}R `\times `{=tex}H
`\times `{=tex}I \]

其中 (R) 是实际参与专家计算的 route 数，不能直接用原始 Token 数 (T)
替代；Top-K=6 时，每个 Token 对应 6 个 route。

反向的 Dgrad/Wgrad 计算量还需要单独统计。README
将完整反向计算量按前向的约两倍估算；实际统计应与测试中使用的 FLOPs
口径保持一致。

### 8.4 Shared Expert 并行融合未启用

原生 API 支持通过 `mm_x` 和 `mm_weight` 额外执行 Shared Expert
MatMul，但 `demo.py` 未传入它们。因此当前测试不能用于评价 Shared Expert
与 Routed Expert 的并行重叠收益。

## 9. 训练反向实现

### 9.1 自定义 Autograd 结构

代码没有依赖这两个原生融合 API 自动生成 PyTorch 梯度，而是显式定义两个
`torch.autograd.Function`：

-   `DispatchLinear`
-   `CombineLinear`

每个 Function 在 forward 中调用一个原生融合 API，在 backward
中调用反方向原生 API，并单独计算专家权重梯度。

### 9.2 DispatchLinear.backward

Forward：

``` python
y, _, received = torch_npu.npu_alltoallv_gmm(
    x, w, comm, size, send, recv,
    trans_gmm_weight=True,
    permute_out_flag=True,
)
ctx.save_for_backward(w, received, counts)
ctx.exchange = comm, size, recv, send
```

Backward：

``` python
dx, _ = torch_npu.npu_gmm_alltoallv(
    dy.contiguous(), w, *ctx.exchange
)
dw = weight_grad(dy, received, counts)
```

含义：

1.  `npu_gmm_alltoallv` 使用 Gate/Up 权重执行反向 GMM，并通过反向
    AllToAllV 将输入梯度送回原始 Token 来源 Rank。
2.  `weight_grad()` 使用 forward 保存的 `received` 和本地专家输出梯度
    `dy`，计算 Gate/Up 权重梯度。
3.  `weight_grad()` 内部调用 `torch_npu.npu_grouped_matmul`，按 `counts`
    对各本地专家分组计算 Wgrad。

### 9.3 CombineLinear.backward

Forward：

``` python
y, _ = torch_npu.npu_gmm_alltoallv(
    x, w, comm, size, recv, send,
    trans_gmm_weight=True,
)
```

Backward：

``` python
dx, _, received = torch_npu.npu_alltoallv_gmm(
    dy.contiguous(), w, *ctx.exchange,
    permute_out_flag=True,
)
dw = weight_grad(received, x, counts)
```

含义：

1.  `npu_alltoallv_gmm` 将来源 Token 的输出梯度发往对应专家，执行
    Permute 和 Down Projection 的反向 GMM，得到 activation 梯度。
2.  `received` 保存按本地专家分组后的输出梯度。
3.  `weight_grad(received, x, counts)` 计算 Down Projection 权重梯度。

### 9.4 梯度覆盖范围

当前实现的梯度路径可概括为：

  梯度                  实现路径
  --------------------- ------------------------------------------------------
  Input Grad            通过反方向的 GMM+AllToAllV 或 AllToAllV+GMM 融合算子
  Gate/Up Wgrad         单独的 `npu_grouped_matmul`
  Down Wgrad            单独的 `npu_grouped_matmul`
  Routing Weight Grad   通过最终 Top-K 加权聚合的 Autograd 图传播

需要区分 Routing Weight Grad 和 Router Projection Weight Grad：当前 L3
的 `router_gate=False`，输入的 `topk_ids` / `topk_weights`
是预生成的，测试可以验证 `topk_weights` 梯度，但不代表验证了 Router
网络矩阵 `router_weight` 的梯度或离散 Top-K 选择的梯度。

### 9.5 训练支持的文档边界

当前公开的 `torch_npu.npu_alltoallv_gmm` 和
`torch_npu.npu_gmm_alltoallv` API
文档将接口使用场景标注为推理。仓库通过自定义 Autograd Function
拼出了反向计算路径，并在 Benchmark 中验证梯度数值；这不应自动等同于官方
API 对完整训练场景的产品支持承诺。

如果将其用于真实训练，需要针对目标 `torch_npu` / CANN
版本、目标硬件和真实模型进一步验证：

-   正反向 API 的 shape/count 对称关系。
-   多轮迭代的 Buffer 生命周期。
-   不同路由分布下的正确性。
-   梯度累积和优化器更新。
-   多 EP group / TP 混合并行。
-   动态 Token 数和动态 workspace。

## 10. 通信量与显存消耗分析

### 10.1 通信数据量

Dispatch 传输的是展开后的 route activation：

\[ B\_{`\text{dispatch,send}`{=tex}} = T `\times `{=tex}K
`\times `{=tex}H `\times `{=tex}S \]

其中 (S) 是每个元素的字节数，BF16 时 (S=2)。

Combine 将专家输出按 route 返回，输出维度仍为 H：

\[ B\_{`\text{combine,send}`{=tex}} = A `\times `{=tex}H
`\times `{=tex}S \]

对完整 EP 域而言，所有 Rank 的总 route 数守恒，因此 Dispatch 和 Combine
的全局逻辑 payload 相同。单 Rank 的发送量和接收量则由实际 `send_counts`
/ `recv_counts` 决定。

### 10.2 默认 EP8 的逻辑 Payload 示例

默认配置下：

-   (T=4096)
-   (K=6)
-   (H=7168)
-   BF16，(S=2)

每 Rank 的 Dispatch 逻辑发送数据量：

\[ 4096 `\times 6`{=tex} `\times 7168`{=tex} `\times 2`{=tex} =
352{,}321{,}536 `\text{Bytes}`{=tex} = 336 `\text{MiB}`{=tex} \]

这是按所有 route activation 计算的逻辑数据量，不等同于实际跨 Rank
物理链路字节数：本地专家路径、通信协议开销、内部 staging
和实际通信调度均可能影响真实 wire traffic。实际通信量应结合通信 Trace
统计。

完整前向还包含 Combine 的回传 payload；不能只用 Dispatch
单向数据量代表整层 MoE 通信量。

### 10.3 额外 Metadata 通信

在原生融合 API 前，代码需要交换专家 Token 计数：

-   `send` / `recv` 长度为 `e*EP`。
-   通过 `dist.all_to_all_single` 交换整数计数。
-   将收到的计数按本地专家归并为 `counts`。
-   再把 Python list 形式的 `send_counts` / `recv_counts` 传给原生 API。

该步骤的字节量相对 activation payload
很小，但它仍然是每次调用必需的调度和通信开销。L2/L3
的完整调用路径中，这部分准备逻辑不能被误认为完全免费。

### 10.4 显存组成

主要显存对象包括：

1.  原始 `hidden_states`：`[T,H]`。
2.  Top-K IDs / weights：`[T,K]`。
3.  `packed`：`[T*K,H]`，每个 Token 按 Top-K 展开。
4.  Dispatch 后的 `received`：`[A,H]`，当 `permute_out_flag=True`
    时需要保留以计算 Gate/Up Wgrad。
5.  `gate_up`：`[A,2I]`。
6.  SwiGLU activation：`[A,I]`。
7.  Down Projection 输出：`[A,H]` 及回传输出。
8.  本地专家权重：Gate、Up、Down。
9.  原生融合算子内部 workspace / 通信 staging buffer。

当前仓库没有提供足够的静态信息精确推导原生 workspace 大小；应以 NPU peak
allocated/reserved 和原生算子 Profiling 为准。尤其需要分别观察
forward-only、backward 和 forward+backward 的峰值。

## 11. 技术优势与限制

### 11.1 优势

1.  **减少 Python 调度边界**：AllToAllV、Permute 和 GMM 在原生融合 API
    内执行，避免在 Python 层显式拆成多个算子调用。
2.  **适合不规则专家负载**：通过 `send_counts` / `recv_counts`
    描述不同专家的 Token 数量，不要求各专家收到相同数量的 Token。
3.  **正反方向都有融合 API**：Dispatch 方向为通信后计算，Combine
    方向为计算后通信。
4.  **显式提供反向实现**：自定义 Autograd
    将输入梯度与专家权重梯度拆开，能够在 Benchmark 中验证训练相关梯度。
5.  **可纳入统一 L2/L3 Benchmark**：通过 `FusedGMMBackend` 复用公共
    Workload、Case Handler 和结果报告。

### 11.2 限制

  ------------------------------------------------------------------------
  限制                                影响
  ----------------------------------- ------------------------------------
  不支持独立 L1 通信测试              无法单独得到纯 AllToAllV
                                      的性能和带宽

  只支持 Registry 声明的 BF16 /       不能将结果外推到任意模型配置
  EP2、EP8 / 24 experts / Top-6       

  要求等长 Token 和连续专家放置       非均匀 Token、任意专家映射尚未适配

  动态 Shape / native resized         不能据此声称支持任意动态 Batch
  workspace 尚未适配                  

  默认不传 `comm_mode`                950DT 默认 AI CPU；不能直接代表 CCU
                                      性能

  Shared Expert 参数未传入            不覆盖 Shared Expert 并行融合

  Router 不在 L3 路径内               不覆盖 Router 网络和 Top-K 计算

  原生 API 文档标注推理场景           手写 Autograd
                                      路径仍需真实训练环境专项验证

  `demo.forward()` 使用 WORLD         当前依赖 WORLD 与 EP group
                                      重合，不适合未经适配的混合并行子组
  ------------------------------------------------------------------------

### 11.3 Benchmark 元数据需要注意的一处不一致

`l2_fusion.py::_fused_backward()` 将 `l3_moe.forward_backward()` 返回的
`PreparedCase` 标记为：

``` python
"timing_includes": ["backward"]
```

但 `l3_moe.forward_backward()` 复用 `moe_case()`，其 timed `run` 对
`fused_backward` 路径先执行 `forward(value)`，再执行
`gradients(value, output)`；README 也声明 FUSE-009 继承 MOE-003
的前向+反向计时边界。

因此实际执行逻辑是前向和反向都在一次 timed call 内，而 metadata
文本只写了 backward。建议将 metadata 改成
`["forward", "backward"]`，避免报告对计时范围产生歧义。

## 12. 性能测试结果及待解决问题

### 12.1 当前 Benchmark 覆盖

当前 README 声明的能力级覆盖如下：

  -----------------------------------------------------------------------------------------
  层级                    用例                                      测试内容
  ----------------------- ----------------------------------------- -----------------------
  L2                      FUSE-002                                  Dispatch + GMM-1 融合

  L2                      FUSE-004                                  GMM-2 + Combine 融合

  L2                      FUSE-009                                  自定义反向路径

  L3                      MOE-001..003、MOE-005、MOE-006、MOE-008   完整 routed-expert MoE
                                                                    前向/反向及相关变体

  L3 条件用例             LAYER-007                                 仅当 workload 使用
                                                                    `real_trace_replay`
                                                                    时执行
  -----------------------------------------------------------------------------------------

不支持的主要范围：

-   L1：独立 COMM-001..012 纯通信测试。
-   L2：串行组合 FUSE-001/FUSE-003，以及其他未实现的融合类型。
-   L3：MOE-004、MOE-007、MOE-009。
-   L4：Router、Planner、Dedup 等路由规划能力。

这意味着该算子应主要参与 L2 融合和 L3 完整 MoE
对比，而不应放入独立通信算子排名。

### 12.2 正确性验证口径

**L2：**

-   FUSE-002：将原生 Dispatch+GMM 输出与 Reference Collective Dispatch +
    Reference GMM-1 对比。
-   FUSE-004：将原生 GMM-2+Combine 输出与 Reference GMM-2 + Reference
    Combine 对比。
-   采用 relative L2 误差判断数值一致性。

**L3：**

`common.validation.validate_moe()` 根据测试规模选择参考路径：

-   小规模：CPU FP32 oracle。
-   目标规模：Reference HCCL AllToAll + GMM 路径。

训练路径检查输出、Input Grad、Routing Weight Grad、Gate/Up/Down Expert
Weight Grad。当前 L3 `router_gate=False`，所以这里的 Routing Weight Grad
是 Top-K 权重梯度，不是 Router Projection Weight Grad。

BF16 的共享校验阈值为 relative L2 `0.04`。

### 12.3 当前结果状态

仓库 README 将该算子标记为 `historical_verified`，说明上游参考报告覆盖过
950DT EP8；但当前仓库 `05_results/ep_benchmark_ep8.md`
仍是待填写的结果模板，标注为"待测"。

因此本文不引用未经当前运行验证的性能数字。当前框架运行时仍需要重新验证正确性、性能和
Profiling 结果。

### 12.4 建议优先补齐的问题

  ------------------------------------------------------------------------------------------------
  优先级                  问题                    建议
  ----------------------- ----------------------- ------------------------------------------------
  P0                      确认实际通信引擎        为两个融合 API 增加显式 `comm_mode`
                                                  配置，分别验证 AI CPU / CCU

  P0                      训练 API 支持边界       在目标硬件和软件版本上验证
                                                  forward/backward、多轮训练和优化器更新

  P0                      修正 FUSE-009 metadata  将 timed scope 明确标为 forward + backward

  P1                      WORLD / EP group 不一致 将 `demo.forward()` 改为显式传递 EP group / HCCL
                                                  handle / EP size

  P1                      动态 Shape              补齐原生 workspace resize / lifecycle 后再开放
                                                  dynamic_shapes

  P1                      Router 覆盖             若要测 Router Projection Grad，需新增真正经过
                                                  Router 的 L4 路径

  P1                      纯通信基线              用独立 HCCL AllToAllV L1
                                                  用例建立通信基线，不要从融合结果反推纯通信性能

  P2                      Shared Expert           评估 `mm_x` / `mm_weight` 参数，单独增加 Shared
                                                  Expert 融合正确性和性能用例

  P2                      显存与 Trace            归档 workspace、peak
                                                  memory、实际通信字节数和通信引擎事件
  ------------------------------------------------------------------------------------------------

### 12.5 运行方式

从 `ascend_ep/ep/04_scripts/` 目录执行：

``` bash
python -m operators.alltoallv_gmm_cann.benchmark \
  --config operators/alltoallv_gmm_cann/config.yaml
```

该命令走当前仓库的共享 Benchmark Controller。若修改了 EP
size、dtype、模型 shape 或通信引擎模式，应同步检查 Registry constraints
和配置是否仍然匹配。

## 参考资料

### 仓库源码

-   [cann_mc2.md
    章节模板](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/02_implementations/cann_mc2.md)
-   [alltoallv_gmm_cann
    README](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/alltoallv_gmm_cann/README.md)
-   [alltoallv_gmm_cann
    demo.py](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/vendor/ascendep/ep/alltoallv_gmm_cann/demo.py)
-   [FusedGMMBackend](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/ascendep.py)
-   [L2 fusion
    cases](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/l2_fusion.py)
-   [L3 MoE
    cases](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/benchmarks/cases/l3_moe.py)
-   [Operator
    Registry](https://github.com/Ronald1995/AscendEp/blob/main/ascend_ep/ep/04_scripts/operators/registry.yaml)

### CANN / torch_npu API

-   [torch_npu.npu_alltoallv_gmm
    API](https://gitcode.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_alltoallv_gmm.md)
-   [torch_npu.npu_gmm_alltoallv
    API](https://gitcode.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_gmm_alltoallv.md)

------------------------------------------------------------------------

**结论：** `alltoallv_gmm_cann` 的核心是用两个方向相反的 CANN
原生融合算子覆盖 MoE 的 Dispatch+Gate/Up GMM 和 Down
GMM+Combine。它的性能必须按 L2 融合、L3 完整 routed-expert
前反向两个层次评价；不能把它当作纯 AllToAllV
基线，也不能在未显式指定通信模式时将结果归因于 CCU。
