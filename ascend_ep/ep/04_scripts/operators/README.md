# EP 算子矩阵（自动生成）

此文件由 `python scripts/docgen.py --write` 生成，请勿手工编辑。
数据来源：`operators/registry.yaml` 的能力与约束声明 + `operators/smoke_profiles.yaml`
的 Backend Family + `common/case_spec.py` 的 Case 定义 + `common/scheduler.py` 的实际判定
+ `dependencies/manifest.yaml` 的 `required_by`。

`历史验证状态` 仅在没有任何本次运行证据时出现；它不是本 commit 的实测结论。

## 算子矩阵

| 算子 | Backend | 入口 API | 可执行层次 | L2 串行 / 原生 | SoC 范围 | EP Size | Dtype | 数值契约 | Python 环境 | 依赖 | 实现状态 | 证据 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [`allgather_fsdpturbo`](allgather_fsdpturbo/README.md) | fsdpturbo | `all_gather_experts_forward_fn` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | fsdp-turbo, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`allgather_hccl`](allgather_hccl/README.md) | hccl | `torch.distributed.all_gather / reduce_scatter_tensor` | L1, L2 串行, L3, L4 | 串行 FUSE-001, FUSE-003 / 原生 — | 未声明（跟随依赖支持的 SoC） | every planned EP size | bfloat16 | bf16（默认路径） | `base` | torch | `integrated` | `static` (declaration only) |
| [`allgather_megatron`](allgather_megatron/README.md) | megatron | `MoEAllGatherTokenDispatcher` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | megatron, torch-npu, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`allgather_overlap_mindspeed`](allgather_overlap_mindspeed/README.md) | mindspeed | `MoELayerOverlapAllGather.apply` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | megatron, mindspeed, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`alltoall_fsdpturbo`](alltoall_fsdpturbo/README.md) | fsdpturbo | `all2all_experts_forward_fn (fused=False)` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | fsdp-turbo, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`alltoall_hccl`](alltoall_hccl/README.md) | hccl | `torch.distributed.all_to_all_single` | L1, L2 串行, L3, L4 | 串行 FUSE-001, FUSE-003 / 原生 — | 未声明（跟随依赖支持的 SoC） | every planned EP size | bfloat16 | bf16（默认路径） | `base` | torch-npu | `integrated` | `static` (declaration only) |
| [`alltoall_megatron`](alltoall_megatron/README.md) | megatron | `MoEAlltoAllTokenDispatcher` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | megatron, torch-npu, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`alltoallv_gmm_cann`](alltoallv_gmm_cann/README.md) | cann | `npu_alltoallv_gmm / npu_gmm_alltoallv` | L2 原生, L3 | 串行 — / 原生 FUSE-002, FUSE-004, FUSE-009 | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | torch, torch-npu, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`alltoallv_quant_gmm_cann`](alltoallv_quant_gmm_cann/README.md) | cann | `npu_alltoallv_quant_gmm` | L2 原生 | 串行 — / 原生 FUSE-008 | 未声明（跟随依赖支持的 SoC） | 2, 4, 8, 16, 32, 64, 128, 256 | bfloat16, float16 | mxfp8, activation=mxfp8_e4m3, weight=mxfp8_e4m3, scale_format=e8m0 | `base` | torch-npu | `integrated` | `static` (declaration only) |
| [`chunkmoe_fsdpturbo`](chunkmoe_fsdpturbo/README.md) | fsdpturbo | `chunkmoe_experts_forward_fn` | L2 原生, L3 | 串行 — / 原生 FUSE-005 | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | fsdp-turbo, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`deepep_ascend`](deepep_ascend/README.md) | deepep | `deep_ep.EPBuffer` | L1, L2 串行, L3 | 串行 FUSE-001, FUSE-003 / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `deep_ep_lueelu` | deep-ep, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`deepep_cann`](deepep_cann/README.md) | cann | `cann_ops_transformer ElasticBuffer` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `deep_ep_lueelu` | cann-ops-transformer, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`deepep_direct_lueelu`](deepep_direct_lueelu/README.md) | deepep | `deep_ep.backends.direct.api.ElasticBuffer` | L1, L2 串行, L3 | 串行 FUSE-001, FUSE-003 / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `deep_ep_lueelu` | deep-ep, vendored-ascendep | `integrated` | `static` (declaration only) |
| [`deepep_lueelu`](deepep_lueelu/README.md) | deepep | `deep_ep.ElasticBuffer (Mesh+Clos)` | L1, L2 串行, L3 | 串行 FUSE-001, FUSE-003 / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 4, 8, 16, 32, 64, 128, 256, 512 | bfloat16 | bf16（默认路径） | `deep_ep_lueelu` | deep-ep, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`deepep_sglang`](deepep_sglang/README.md) | deepep | `CamMoeDispatchNormal / CamMoeCombineNormal` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `deep_ep_lueelu` | deep-ep, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`deepep_v2_ascend`](deepep_v2_ascend/README.md) | deepep | `deep_ep.ElasticBuffer` | L1, L2 串行, L3 | 串行 FUSE-001, FUSE-003 / 原生 — | 未声明（跟随依赖支持的 SoC） | 32, 64, 128 | bfloat16 | bf16（默认路径） | `deep_ep_v2` | deep-ep-v2, vendored-ascendep | `integrated` | `static` (declaration only) |
| [`dispatch_ffn_combine_sglang`](dispatch_ffn_combine_sglang/README.md) | sglang | `FuseMode.DISPATCH_FFN_COMBINE` | L3 | 串行 — / 原生 — | Atlas A3 | 2, 8 | bfloat16 | w8a8, activation=int8, weight=int8, scale_format=fp32 | `deep_ep_lueelu` | deep-ep, torch-npu | `integrated` | `static` (declaration only) |
| [`dispatch_ffn_combine_vllm_ascend`](dispatch_ffn_combine_vllm_ascend/README.md) | vllm | `torch.ops._C_ascend.dispatch_ffn_combine` | L3 | 串行 — / 原生 — | Atlas A3 (ascend910_93) | 2, 8 | bfloat16 | bf16（默认路径） | `base` | torch-npu, vllm-ascend | `integrated` | `static` (declaration only) |
| [`domino_fsdpturbo`](domino_fsdpturbo/README.md) | fsdpturbo | `get_domino_experts_forward_fn` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | fsdp-turbo, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`ep_gmm_fused_lueelu`](ep_gmm_fused_lueelu/README.md) | lueelu | `deep_ep_experimental.ep_gmm_fused` | L2 原生, L3 | 串行 — / 原生 FUSE-002, FUSE-004, FUSE-006, FUSE-007, FUSE-009 | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `deep_ep_lueelu` | deep-ep-experimental, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`fused_deep_moe_sglang`](fused_deep_moe_sglang/README.md) | sglang | `FuseMode.FUSED_DEEP_MOE` | L3 | 串行 — / 原生 — | Ascend 950 | 2, 8 | bfloat16 | mxfp8, activation=mxfp8_e4m3, weight=mxfp8_e4m3, scale_format=e8m0 | `deep_ep_lueelu` | deep-ep, torch-npu | `integrated` | `static` (declaration only) |
| [`fused_fsdpturbo`](fused_fsdpturbo/README.md) | fsdpturbo | `all2all_experts_forward_fn (fused=True)` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | fsdp-turbo, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`hierarchical_alltoallv_mindspeed`](hierarchical_alltoallv_mindspeed/README.md) | mindspeed | `MoELayerOverlapAll2All with TP-extend-EP hierarchical dispatcher` | L3, L4 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | every planned EP size | bfloat16 | bf16（默认路径） | `base` | megatron, mindspeed, torch, torch-npu | `integrated` | `static` (declaration only) |
| [`mc2_combine_add_rmsnorm_cann`](mc2_combine_add_rmsnorm_cann/README.md) | cann | `npu_moe_distribute_combine_add_rms_norm` | L1, L2 串行 | 串行 FUSE-001 / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | torch-npu | `integrated` | `static` (declaration only) |
| [`mc2_dispatch_cann`](mc2_dispatch_cann/README.md) | cann | `npu_moe_distribute_dispatch_v2 / npu_moe_distribute_combine_v2` | L1, L2 串行, L3 | 串行 FUSE-001, FUSE-003 / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | torch, torch-npu, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`mc2_dispatch_cann_v1`](mc2_dispatch_cann_v1/README.md) | cann | `npu_moe_distribute_dispatch / npu_moe_distribute_combine` | L1, L2 串行, L3 | 串行 FUSE-001, FUSE-003 / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 4, 8, 16, 32, 64, 128, 144, 256, 288 | bfloat16, float16 | bf16（默认路径） | `base` | torch-npu | `integrated` | `static` (declaration only) |
| [`mc2_dispatch_cann_v3`](mc2_dispatch_cann_v3/README.md) | cann | `MoeDistributeBuffer / context-based aclnnMoeDistributeDispatchV5 and CombineV5` | L1, L2 串行 | 串行 FUSE-001 / 原生 — | 按 SoC 细分：Ascend910_93, Ascend950；Ascend 950DT：仅 dispatch（V5 dispatch）+ 量化 dispatch; Atlas A3 (ascend910_93)：dispatch、combine 与完整 MoE forward；INT8 route-label 路径仅 950DT | every planned EP size | bfloat16, float16 | bf16（默认路径） | `base` | cann-ops-transformer | `integrated` | `static` (declaration only) |
| [`mc2_fsdpturbo`](mc2_fsdpturbo/README.md) | fsdpturbo | `dispatcher_mc2` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | fsdp-turbo, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`megamoe_cann`](megamoe_cann/README.md) | cann | `cann_ops_transformer.ops.mega_moe (A16W16)` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | every planned EP size | bfloat16 | bf16（默认路径） | `base` | cann-ops-transformer | `integrated` | `static` (declaration only) |
| [`megamoe_deepgemm_ascend`](megamoe_deepgemm_ascend/README.md) | deepgemm | `deep_gemm.fp8_fp4_mega_moe` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 8 | bfloat16 | mxfp8_mxfp4, activation=mxfp8_e4m3, weight=mxfp4_e2m1, scale_format=e8m0 | `base` | deepgemm-ascend, torch-npu | `integrated` | `static` (declaration only) |
| [`megamoe_fsdpturbo`](megamoe_fsdpturbo/README.md) | fsdpturbo | `get_mega_moe_forward_fn` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | fsdp-turbo, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`megamoe_lueelu`](megamoe_lueelu/README.md) | lueelu | `bf16_mega_moe` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `deep_ep_lueelu` | deep-ep-experimental, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`megamoe_td`](megamoe_td/README.md) | megamoe | `MegaMoEFunction.apply` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `base` | mega-moe, torch, triton-distributed-ascend, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`moonep`](moonep/README.md) | moonep | `npu_patch.Buffer.dispatch / combine (UDMA)` | L3 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | 2, 8 | bfloat16 | bf16（默认路径） | `moonep_npu` | npu-patch, torch, vendored-ascendep | `historical_verified` | `historical` (ascendep reference revision; not re-run here) |
| [`moonep_dynamic_planner`](moonep_dynamic_planner/README.md) | moonep | `MoonEP dev_npu planner / replica refresh` | L1, L4 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | every planned EP size | bfloat16 | bf16（默认路径） | `moonep_npu` | moonep-runtime, npu-patch, torch | `integrated` | `static` (declaration only) |
| [`moonep_server_dedup`](moonep_server_dedup/README.md) | moonep | `MoonEP dev_server_dedup Buffer.dispatch / combine / prefetch_projections / reduce_projection_grads` | L1, L4 | 串行 — / 原生 — | 未声明（跟随依赖支持的 SoC） | every planned EP size | bfloat16 | bf16（默认路径） | `moonep_dedup` | moonep-dedup-runtime, npu-patch-dedup, torch | `integrated` | `static` (declaration only) |

## 证据等级

| 证据等级 | 含义 |
|---|---|
| `none` | 没有任何证据；只在注册表里出现。 |
| `static` | 只有静态声明：YAML/Python 结构存在，计划可展开，**不含任何执行**。 |
| `historical` | 继承 ascendep 参考版本的实测结论；**不是本 commit 的证据**。 |
| `npu_smoke` | 本仓库在真实 NPU 上跑过该算子的 Smoke 用例（`05_results/smoke/*/smoke_report.json`）。 |
| `npu_benchmark` | 本仓库在真实 NPU 上跑过完整 Benchmark 矩阵（`05_results/raw/*/`）。 |

CPU/Gloo 双卡测试只证明框架接线，**不等于** NPU 算子测试通过；历史报告不能作为本次代码版本的实测证据。

## 层次总表

| Operator | L1 | L2 Serial | L2 Native | L3 | L4 |
|---|---|---|---|---|---|
| `allgather_fsdpturbo` | — | — | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `allgather_hccl` | COMM-001, COMM-003, COMM-004, COMM-007, COMM-008 | FUSE-001, FUSE-003 | — | MOE-001..009（条件：LAYER-007） | LAYER-001, LAYER-002, LAYER-009 |
| `allgather_megatron` | — | — | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `allgather_overlap_mindspeed` | — | — | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `alltoall_fsdpturbo` | — | — | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `alltoall_hccl` | COMM-001..008 | FUSE-001, FUSE-003 | — | MOE-001..009（条件：LAYER-007） | LAYER-001, LAYER-002, LAYER-009（条件：LAYER-003, LAYER-005, LAYER-006） |
| `alltoall_megatron` | — | — | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `alltoallv_gmm_cann` | — | — | FUSE-002, FUSE-004, FUSE-009 | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `alltoallv_quant_gmm_cann` | — | — | FUSE-008 | — | — |
| `chunkmoe_fsdpturbo` | — | — | FUSE-005 | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `deepep_ascend` | COMM-001..004, COMM-007, COMM-008 | FUSE-001, FUSE-003 | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `deepep_cann` | — | — | — | MOE-001..003, MOE-006, MOE-008 | — |
| `deepep_direct_lueelu` | COMM-001..008 | FUSE-001, FUSE-003 | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `deepep_lueelu` | COMM-001..008 | FUSE-001, FUSE-003 | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `deepep_sglang` | — | — | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `deepep_v2_ascend` | COMM-001..008 | FUSE-001, FUSE-003 | — | MOE-001, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `dispatch_ffn_combine_sglang` | — | — | — | MOE-001, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `dispatch_ffn_combine_vllm_ascend` | — | — | — | MOE-001, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `domino_fsdpturbo` | — | — | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `ep_gmm_fused_lueelu` | — | — | FUSE-002, FUSE-004, FUSE-006, FUSE-007, FUSE-009 | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `fused_deep_moe_sglang` | — | — | — | MOE-001, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `fused_fsdpturbo` | — | — | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `hierarchical_alltoallv_mindspeed` | — | — | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | LAYER-001, LAYER-002, LAYER-009 |
| `mc2_combine_add_rmsnorm_cann` | COMM-001, COMM-007, COMM-008, COMM-011 | FUSE-001 | — | — | — |
| `mc2_dispatch_cann` | COMM-001, COMM-003, COMM-004, COMM-007..009 | FUSE-001, FUSE-003 | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `mc2_dispatch_cann_v1` | COMM-001, COMM-003, COMM-004, COMM-007, COMM-008 | FUSE-001, FUSE-003 | — | MOE-001, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `mc2_dispatch_cann_v3` | COMM-001, COMM-007, COMM-008 | FUSE-001 | — | — | — |
| `mc2_fsdpturbo` | — | — | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `megamoe_cann` | — | — | — | MOE-001, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `megamoe_deepgemm_ascend` | — | — | — | MOE-001, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `megamoe_fsdpturbo` | — | — | — | MOE-001..003, MOE-005, MOE-006, MOE-008（条件：LAYER-007） | — |
| `megamoe_lueelu` | — | — | — | MOE-001..003, MOE-006, MOE-008 | — |
| `megamoe_td` | — | — | — | MOE-001..003, MOE-006, MOE-008 | — |
| `moonep` | — | — | — | MOE-001..003, MOE-006, MOE-008 | — |
| `moonep_dynamic_planner` | COMM-012 | — | — | — | LAYER-003, LAYER-004, LAYER-008 |
| `moonep_server_dedup` | COMM-010 | — | — | — | LAYER-006（条件：LAYER-005） |

## 不支持原因

| Operator | Case | Level | Reason |
|---|---|---|---|
| `allgather_fsdpturbo` | COMM-001 | L1 | operation requires dispatch |
| `allgather_fsdpturbo` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `allgather_fsdpturbo` | COMM-003 | L1 | operation requires combine, dispatch |
| `allgather_fsdpturbo` | COMM-004 | L1 | operation requires combine, dispatch |
| `allgather_fsdpturbo` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `allgather_fsdpturbo` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `allgather_fsdpturbo` | COMM-007 | L1 | operation requires dispatch |
| `allgather_fsdpturbo` | COMM-008 | L1 | operation requires dispatch |
| `allgather_fsdpturbo` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `allgather_fsdpturbo` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `allgather_fsdpturbo` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `allgather_fsdpturbo` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_fsdpturbo` | FUSE-001 | L2 | operation requires dispatch |
| `allgather_fsdpturbo` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `allgather_fsdpturbo` | FUSE-003 | L2 | operation requires combine, dispatch |
| `allgather_fsdpturbo` | FUSE-004 | L2 | operation requires gmm_combine |
| `allgather_fsdpturbo` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `allgather_fsdpturbo` | FUSE-006 | L2 | operation requires tile_schedule |
| `allgather_fsdpturbo` | FUSE-007 | L2 | operation requires comm_resources |
| `allgather_fsdpturbo` | FUSE-008 | L2 | operation requires quantized_fusion |
| `allgather_fsdpturbo` | FUSE-009 | L2 | operation requires fused_backward |
| `allgather_fsdpturbo` | MOE-004 | L3 | operation requires recompute |
| `allgather_fsdpturbo` | MOE-007 | L3 | operation requires concurrent |
| `allgather_fsdpturbo` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `allgather_fsdpturbo` | LAYER-001 | L4 | operation requires router_layer |
| `allgather_fsdpturbo` | LAYER-002 | L4 | operation requires router_layer |
| `allgather_fsdpturbo` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_fsdpturbo` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_fsdpturbo` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `allgather_fsdpturbo` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `allgather_fsdpturbo` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_fsdpturbo` | LAYER-009 | L4 | operation requires router_layer |
| `allgather_hccl` | COMM-002 | L1 | operation requires cached_dispatch |
| `allgather_hccl` | COMM-005 | L1 | operation requires async_dispatch |
| `allgather_hccl` | COMM-006 | L1 | operation requires async_combine |
| `allgather_hccl` | COMM-009 | L1 | operation requires quantized_dispatch |
| `allgather_hccl` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `allgather_hccl` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `allgather_hccl` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_hccl` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `allgather_hccl` | FUSE-004 | L2 | operation requires gmm_combine |
| `allgather_hccl` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `allgather_hccl` | FUSE-006 | L2 | operation requires tile_schedule |
| `allgather_hccl` | FUSE-007 | L2 | operation requires comm_resources |
| `allgather_hccl` | FUSE-008 | L2 | operation requires quantized_fusion |
| `allgather_hccl` | FUSE-009 | L2 | operation requires fused_backward |
| `allgather_hccl` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_hccl` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_hccl` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `allgather_hccl` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `allgather_hccl` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_megatron` | COMM-001 | L1 | operation requires dispatch |
| `allgather_megatron` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `allgather_megatron` | COMM-003 | L1 | operation requires combine, dispatch |
| `allgather_megatron` | COMM-004 | L1 | operation requires combine, dispatch |
| `allgather_megatron` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `allgather_megatron` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `allgather_megatron` | COMM-007 | L1 | operation requires dispatch |
| `allgather_megatron` | COMM-008 | L1 | operation requires dispatch |
| `allgather_megatron` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `allgather_megatron` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `allgather_megatron` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `allgather_megatron` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_megatron` | FUSE-001 | L2 | operation requires dispatch |
| `allgather_megatron` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `allgather_megatron` | FUSE-003 | L2 | operation requires combine, dispatch |
| `allgather_megatron` | FUSE-004 | L2 | operation requires gmm_combine |
| `allgather_megatron` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `allgather_megatron` | FUSE-006 | L2 | operation requires tile_schedule |
| `allgather_megatron` | FUSE-007 | L2 | operation requires comm_resources |
| `allgather_megatron` | FUSE-008 | L2 | operation requires quantized_fusion |
| `allgather_megatron` | FUSE-009 | L2 | operation requires fused_backward |
| `allgather_megatron` | MOE-004 | L3 | operation requires recompute |
| `allgather_megatron` | MOE-007 | L3 | operation requires concurrent |
| `allgather_megatron` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `allgather_megatron` | LAYER-001 | L4 | operation requires router_layer |
| `allgather_megatron` | LAYER-002 | L4 | operation requires router_layer |
| `allgather_megatron` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_megatron` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_megatron` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `allgather_megatron` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `allgather_megatron` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_megatron` | LAYER-009 | L4 | operation requires router_layer |
| `allgather_overlap_mindspeed` | COMM-001 | L1 | operation requires dispatch |
| `allgather_overlap_mindspeed` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `allgather_overlap_mindspeed` | COMM-003 | L1 | operation requires combine, dispatch |
| `allgather_overlap_mindspeed` | COMM-004 | L1 | operation requires combine, dispatch |
| `allgather_overlap_mindspeed` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `allgather_overlap_mindspeed` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `allgather_overlap_mindspeed` | COMM-007 | L1 | operation requires dispatch |
| `allgather_overlap_mindspeed` | COMM-008 | L1 | operation requires dispatch |
| `allgather_overlap_mindspeed` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `allgather_overlap_mindspeed` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `allgather_overlap_mindspeed` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `allgather_overlap_mindspeed` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_overlap_mindspeed` | FUSE-001 | L2 | operation requires dispatch |
| `allgather_overlap_mindspeed` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `allgather_overlap_mindspeed` | FUSE-003 | L2 | operation requires combine, dispatch |
| `allgather_overlap_mindspeed` | FUSE-004 | L2 | operation requires gmm_combine |
| `allgather_overlap_mindspeed` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `allgather_overlap_mindspeed` | FUSE-006 | L2 | operation requires tile_schedule |
| `allgather_overlap_mindspeed` | FUSE-007 | L2 | operation requires comm_resources |
| `allgather_overlap_mindspeed` | FUSE-008 | L2 | operation requires quantized_fusion |
| `allgather_overlap_mindspeed` | FUSE-009 | L2 | operation requires fused_backward |
| `allgather_overlap_mindspeed` | MOE-004 | L3 | operation requires recompute |
| `allgather_overlap_mindspeed` | MOE-007 | L3 | operation requires concurrent |
| `allgather_overlap_mindspeed` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `allgather_overlap_mindspeed` | LAYER-001 | L4 | operation requires router_layer |
| `allgather_overlap_mindspeed` | LAYER-002 | L4 | operation requires router_layer |
| `allgather_overlap_mindspeed` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_overlap_mindspeed` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_overlap_mindspeed` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `allgather_overlap_mindspeed` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `allgather_overlap_mindspeed` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `allgather_overlap_mindspeed` | LAYER-009 | L4 | operation requires router_layer |
| `alltoall_fsdpturbo` | COMM-001 | L1 | operation requires dispatch |
| `alltoall_fsdpturbo` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `alltoall_fsdpturbo` | COMM-003 | L1 | operation requires combine, dispatch |
| `alltoall_fsdpturbo` | COMM-004 | L1 | operation requires combine, dispatch |
| `alltoall_fsdpturbo` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `alltoall_fsdpturbo` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `alltoall_fsdpturbo` | COMM-007 | L1 | operation requires dispatch |
| `alltoall_fsdpturbo` | COMM-008 | L1 | operation requires dispatch |
| `alltoall_fsdpturbo` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `alltoall_fsdpturbo` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `alltoall_fsdpturbo` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `alltoall_fsdpturbo` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoall_fsdpturbo` | FUSE-001 | L2 | operation requires dispatch |
| `alltoall_fsdpturbo` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `alltoall_fsdpturbo` | FUSE-003 | L2 | operation requires combine, dispatch |
| `alltoall_fsdpturbo` | FUSE-004 | L2 | operation requires gmm_combine |
| `alltoall_fsdpturbo` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `alltoall_fsdpturbo` | FUSE-006 | L2 | operation requires tile_schedule |
| `alltoall_fsdpturbo` | FUSE-007 | L2 | operation requires comm_resources |
| `alltoall_fsdpturbo` | FUSE-008 | L2 | operation requires quantized_fusion |
| `alltoall_fsdpturbo` | FUSE-009 | L2 | operation requires fused_backward |
| `alltoall_fsdpturbo` | MOE-004 | L3 | operation requires recompute |
| `alltoall_fsdpturbo` | MOE-007 | L3 | operation requires concurrent |
| `alltoall_fsdpturbo` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `alltoall_fsdpturbo` | LAYER-001 | L4 | operation requires router_layer |
| `alltoall_fsdpturbo` | LAYER-002 | L4 | operation requires router_layer |
| `alltoall_fsdpturbo` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoall_fsdpturbo` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoall_fsdpturbo` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `alltoall_fsdpturbo` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `alltoall_fsdpturbo` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoall_fsdpturbo` | LAYER-009 | L4 | operation requires router_layer |
| `alltoall_hccl` | COMM-009 | L1 | operation requires quantized_dispatch |
| `alltoall_hccl` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `alltoall_hccl` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `alltoall_hccl` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoall_hccl` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `alltoall_hccl` | FUSE-004 | L2 | operation requires gmm_combine |
| `alltoall_hccl` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `alltoall_hccl` | FUSE-006 | L2 | operation requires tile_schedule |
| `alltoall_hccl` | FUSE-007 | L2 | operation requires comm_resources |
| `alltoall_hccl` | FUSE-008 | L2 | operation requires quantized_fusion |
| `alltoall_hccl` | FUSE-009 | L2 | operation requires fused_backward |
| `alltoall_hccl` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoall_hccl` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoall_megatron` | COMM-001 | L1 | operation requires dispatch |
| `alltoall_megatron` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `alltoall_megatron` | COMM-003 | L1 | operation requires combine, dispatch |
| `alltoall_megatron` | COMM-004 | L1 | operation requires combine, dispatch |
| `alltoall_megatron` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `alltoall_megatron` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `alltoall_megatron` | COMM-007 | L1 | operation requires dispatch |
| `alltoall_megatron` | COMM-008 | L1 | operation requires dispatch |
| `alltoall_megatron` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `alltoall_megatron` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `alltoall_megatron` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `alltoall_megatron` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoall_megatron` | FUSE-001 | L2 | operation requires dispatch |
| `alltoall_megatron` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `alltoall_megatron` | FUSE-003 | L2 | operation requires combine, dispatch |
| `alltoall_megatron` | FUSE-004 | L2 | operation requires gmm_combine |
| `alltoall_megatron` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `alltoall_megatron` | FUSE-006 | L2 | operation requires tile_schedule |
| `alltoall_megatron` | FUSE-007 | L2 | operation requires comm_resources |
| `alltoall_megatron` | FUSE-008 | L2 | operation requires quantized_fusion |
| `alltoall_megatron` | FUSE-009 | L2 | operation requires fused_backward |
| `alltoall_megatron` | MOE-004 | L3 | operation requires recompute |
| `alltoall_megatron` | MOE-007 | L3 | operation requires concurrent |
| `alltoall_megatron` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `alltoall_megatron` | LAYER-001 | L4 | operation requires router_layer |
| `alltoall_megatron` | LAYER-002 | L4 | operation requires router_layer |
| `alltoall_megatron` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoall_megatron` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoall_megatron` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `alltoall_megatron` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `alltoall_megatron` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoall_megatron` | LAYER-009 | L4 | operation requires router_layer |
| `alltoallv_gmm_cann` | COMM-001 | L1 | operation requires dispatch |
| `alltoallv_gmm_cann` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `alltoallv_gmm_cann` | COMM-003 | L1 | operation requires combine, dispatch |
| `alltoallv_gmm_cann` | COMM-004 | L1 | operation requires combine, dispatch |
| `alltoallv_gmm_cann` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `alltoallv_gmm_cann` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `alltoallv_gmm_cann` | COMM-007 | L1 | operation requires dispatch |
| `alltoallv_gmm_cann` | COMM-008 | L1 | operation requires dispatch |
| `alltoallv_gmm_cann` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `alltoallv_gmm_cann` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `alltoallv_gmm_cann` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `alltoallv_gmm_cann` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoallv_gmm_cann` | FUSE-001 | L2 | operation requires dispatch |
| `alltoallv_gmm_cann` | FUSE-003 | L2 | operation requires combine, dispatch |
| `alltoallv_gmm_cann` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `alltoallv_gmm_cann` | FUSE-006 | L2 | operation requires tile_schedule |
| `alltoallv_gmm_cann` | FUSE-007 | L2 | operation requires comm_resources |
| `alltoallv_gmm_cann` | FUSE-008 | L2 | operation requires quantized_fusion |
| `alltoallv_gmm_cann` | MOE-004 | L3 | operation requires recompute |
| `alltoallv_gmm_cann` | MOE-007 | L3 | operation requires concurrent |
| `alltoallv_gmm_cann` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `alltoallv_gmm_cann` | LAYER-001 | L4 | operation requires router_layer |
| `alltoallv_gmm_cann` | LAYER-002 | L4 | operation requires router_layer |
| `alltoallv_gmm_cann` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoallv_gmm_cann` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoallv_gmm_cann` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `alltoallv_gmm_cann` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `alltoallv_gmm_cann` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoallv_gmm_cann` | LAYER-009 | L4 | operation requires router_layer |
| `alltoallv_quant_gmm_cann` | COMM-001 | L1 | operation requires dispatch |
| `alltoallv_quant_gmm_cann` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `alltoallv_quant_gmm_cann` | COMM-003 | L1 | operation requires combine, dispatch |
| `alltoallv_quant_gmm_cann` | COMM-004 | L1 | operation requires combine, dispatch |
| `alltoallv_quant_gmm_cann` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `alltoallv_quant_gmm_cann` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `alltoallv_quant_gmm_cann` | COMM-007 | L1 | operation requires dispatch |
| `alltoallv_quant_gmm_cann` | COMM-008 | L1 | operation requires dispatch |
| `alltoallv_quant_gmm_cann` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `alltoallv_quant_gmm_cann` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `alltoallv_quant_gmm_cann` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `alltoallv_quant_gmm_cann` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoallv_quant_gmm_cann` | FUSE-001 | L2 | operation requires dispatch |
| `alltoallv_quant_gmm_cann` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `alltoallv_quant_gmm_cann` | FUSE-003 | L2 | operation requires combine, dispatch |
| `alltoallv_quant_gmm_cann` | FUSE-004 | L2 | operation requires gmm_combine |
| `alltoallv_quant_gmm_cann` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `alltoallv_quant_gmm_cann` | FUSE-006 | L2 | operation requires tile_schedule |
| `alltoallv_quant_gmm_cann` | FUSE-007 | L2 | operation requires comm_resources |
| `alltoallv_quant_gmm_cann` | FUSE-009 | L2 | operation requires fused_backward |
| `alltoallv_quant_gmm_cann` | MOE-001 | L3 | operation requires moe_forward |
| `alltoallv_quant_gmm_cann` | MOE-002 | L3 | operation requires moe_backward |
| `alltoallv_quant_gmm_cann` | MOE-003 | L3 | operation requires moe_backward, moe_forward |
| `alltoallv_quant_gmm_cann` | MOE-004 | L3 | operation requires moe_backward, recompute |
| `alltoallv_quant_gmm_cann` | MOE-005 | L3 | operation requires moe_forward |
| `alltoallv_quant_gmm_cann` | MOE-006 | L3 | operation requires moe_forward |
| `alltoallv_quant_gmm_cann` | MOE-007 | L3 | operation requires concurrent |
| `alltoallv_quant_gmm_cann` | MOE-008 | L3 | operation requires moe_forward |
| `alltoallv_quant_gmm_cann` | MOE-009 | L3 | operation requires dynamic_shapes, moe_forward |
| `alltoallv_quant_gmm_cann` | LAYER-001 | L4 | operation requires router_layer |
| `alltoallv_quant_gmm_cann` | LAYER-002 | L4 | operation requires moe_backward, router_layer |
| `alltoallv_quant_gmm_cann` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoallv_quant_gmm_cann` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoallv_quant_gmm_cann` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `alltoallv_quant_gmm_cann` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `alltoallv_quant_gmm_cann` | LAYER-007 | L3 | L3 replay needs a real_trace_replay workload; this configuration does not select one |
| `alltoallv_quant_gmm_cann` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `alltoallv_quant_gmm_cann` | LAYER-009 | L4 | operation requires moe_backward, router_layer |
| `chunkmoe_fsdpturbo` | COMM-001 | L1 | operation requires dispatch |
| `chunkmoe_fsdpturbo` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `chunkmoe_fsdpturbo` | COMM-003 | L1 | operation requires combine, dispatch |
| `chunkmoe_fsdpturbo` | COMM-004 | L1 | operation requires combine, dispatch |
| `chunkmoe_fsdpturbo` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `chunkmoe_fsdpturbo` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `chunkmoe_fsdpturbo` | COMM-007 | L1 | operation requires dispatch |
| `chunkmoe_fsdpturbo` | COMM-008 | L1 | operation requires dispatch |
| `chunkmoe_fsdpturbo` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `chunkmoe_fsdpturbo` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `chunkmoe_fsdpturbo` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `chunkmoe_fsdpturbo` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `chunkmoe_fsdpturbo` | FUSE-001 | L2 | operation requires dispatch |
| `chunkmoe_fsdpturbo` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `chunkmoe_fsdpturbo` | FUSE-003 | L2 | operation requires combine, dispatch |
| `chunkmoe_fsdpturbo` | FUSE-004 | L2 | operation requires gmm_combine |
| `chunkmoe_fsdpturbo` | FUSE-006 | L2 | operation requires tile_schedule |
| `chunkmoe_fsdpturbo` | FUSE-007 | L2 | operation requires comm_resources |
| `chunkmoe_fsdpturbo` | FUSE-008 | L2 | operation requires quantized_fusion |
| `chunkmoe_fsdpturbo` | FUSE-009 | L2 | operation requires fused_backward |
| `chunkmoe_fsdpturbo` | MOE-004 | L3 | operation requires recompute |
| `chunkmoe_fsdpturbo` | MOE-007 | L3 | operation requires concurrent |
| `chunkmoe_fsdpturbo` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `chunkmoe_fsdpturbo` | LAYER-001 | L4 | operation requires router_layer |
| `chunkmoe_fsdpturbo` | LAYER-002 | L4 | operation requires router_layer |
| `chunkmoe_fsdpturbo` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `chunkmoe_fsdpturbo` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `chunkmoe_fsdpturbo` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `chunkmoe_fsdpturbo` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `chunkmoe_fsdpturbo` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `chunkmoe_fsdpturbo` | LAYER-009 | L4 | operation requires router_layer |
| `deepep_ascend` | COMM-005 | L1 | operation requires async_dispatch |
| `deepep_ascend` | COMM-006 | L1 | operation requires async_combine |
| `deepep_ascend` | COMM-009 | L1 | operation requires quantized_dispatch |
| `deepep_ascend` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `deepep_ascend` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `deepep_ascend` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_ascend` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `deepep_ascend` | FUSE-004 | L2 | operation requires gmm_combine |
| `deepep_ascend` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `deepep_ascend` | FUSE-006 | L2 | operation requires tile_schedule |
| `deepep_ascend` | FUSE-007 | L2 | operation requires comm_resources |
| `deepep_ascend` | FUSE-008 | L2 | operation requires quantized_fusion |
| `deepep_ascend` | FUSE-009 | L2 | operation requires fused_backward |
| `deepep_ascend` | MOE-004 | L3 | operation requires recompute |
| `deepep_ascend` | MOE-007 | L3 | operation requires concurrent |
| `deepep_ascend` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `deepep_ascend` | LAYER-001 | L4 | operation requires router_layer |
| `deepep_ascend` | LAYER-002 | L4 | operation requires router_layer |
| `deepep_ascend` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_ascend` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_ascend` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `deepep_ascend` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `deepep_ascend` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_ascend` | LAYER-009 | L4 | operation requires router_layer |
| `deepep_cann` | COMM-001 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_cann` | COMM-002 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_cann` | COMM-003 | L1 | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `deepep_cann` | COMM-004 | L1 | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `deepep_cann` | COMM-005 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_cann` | COMM-006 | L1 | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `deepep_cann` | COMM-007 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_cann` | COMM-008 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_cann` | COMM-009 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_cann` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `deepep_cann` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `deepep_cann` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_cann` | FUSE-001 | L2 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_cann` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `deepep_cann` | FUSE-003 | L2 | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `deepep_cann` | FUSE-004 | L2 | operation requires gmm_combine |
| `deepep_cann` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `deepep_cann` | FUSE-006 | L2 | operation requires tile_schedule |
| `deepep_cann` | FUSE-007 | L2 | operation requires comm_resources |
| `deepep_cann` | FUSE-008 | L2 | operation requires quantized_fusion |
| `deepep_cann` | FUSE-009 | L2 | operation requires fused_backward |
| `deepep_cann` | MOE-004 | L3 | operation requires recompute |
| `deepep_cann` | MOE-005 | L3 | adapter requires routing from ['balanced'] |
| `deepep_cann` | MOE-007 | L3 | operation requires concurrent |
| `deepep_cann` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `deepep_cann` | LAYER-001 | L4 | operation requires router_layer |
| `deepep_cann` | LAYER-002 | L4 | operation requires router_layer |
| `deepep_cann` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_cann` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_cann` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `deepep_cann` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `deepep_cann` | LAYER-007 | L3 | L3 replay needs a real_trace_replay workload; this configuration does not select one |
| `deepep_cann` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_cann` | LAYER-009 | L4 | operation requires router_layer |
| `deepep_direct_lueelu` | COMM-009 | L1 | operation requires quantized_dispatch |
| `deepep_direct_lueelu` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `deepep_direct_lueelu` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `deepep_direct_lueelu` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_direct_lueelu` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `deepep_direct_lueelu` | FUSE-004 | L2 | operation requires gmm_combine |
| `deepep_direct_lueelu` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `deepep_direct_lueelu` | FUSE-006 | L2 | operation requires tile_schedule |
| `deepep_direct_lueelu` | FUSE-007 | L2 | operation requires comm_resources |
| `deepep_direct_lueelu` | FUSE-008 | L2 | operation requires quantized_fusion |
| `deepep_direct_lueelu` | FUSE-009 | L2 | operation requires fused_backward |
| `deepep_direct_lueelu` | MOE-004 | L3 | operation requires recompute |
| `deepep_direct_lueelu` | MOE-007 | L3 | operation requires concurrent |
| `deepep_direct_lueelu` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `deepep_direct_lueelu` | LAYER-001 | L4 | operation requires router_layer |
| `deepep_direct_lueelu` | LAYER-002 | L4 | operation requires router_layer |
| `deepep_direct_lueelu` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_direct_lueelu` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_direct_lueelu` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `deepep_direct_lueelu` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `deepep_direct_lueelu` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_direct_lueelu` | LAYER-009 | L4 | operation requires router_layer |
| `deepep_lueelu` | COMM-009 | L1 | operation requires quantized_dispatch |
| `deepep_lueelu` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `deepep_lueelu` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `deepep_lueelu` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_lueelu` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `deepep_lueelu` | FUSE-004 | L2 | operation requires gmm_combine |
| `deepep_lueelu` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `deepep_lueelu` | FUSE-006 | L2 | operation requires tile_schedule |
| `deepep_lueelu` | FUSE-007 | L2 | operation requires comm_resources |
| `deepep_lueelu` | FUSE-008 | L2 | operation requires quantized_fusion |
| `deepep_lueelu` | FUSE-009 | L2 | operation requires fused_backward |
| `deepep_lueelu` | MOE-004 | L3 | operation requires recompute |
| `deepep_lueelu` | MOE-007 | L3 | operation requires concurrent |
| `deepep_lueelu` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `deepep_lueelu` | LAYER-001 | L4 | operation requires router_layer |
| `deepep_lueelu` | LAYER-002 | L4 | operation requires router_layer |
| `deepep_lueelu` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_lueelu` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_lueelu` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `deepep_lueelu` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `deepep_lueelu` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_lueelu` | LAYER-009 | L4 | operation requires router_layer |
| `deepep_sglang` | COMM-001 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_sglang` | COMM-002 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_sglang` | COMM-003 | L1 | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `deepep_sglang` | COMM-004 | L1 | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `deepep_sglang` | COMM-005 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_sglang` | COMM-006 | L1 | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `deepep_sglang` | COMM-007 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_sglang` | COMM-008 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_sglang` | COMM-009 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_sglang` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `deepep_sglang` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `deepep_sglang` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_sglang` | FUSE-001 | L2 | Native dispatch exists. Standalone layout validation is pending. |
| `deepep_sglang` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `deepep_sglang` | FUSE-003 | L2 | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `deepep_sglang` | FUSE-004 | L2 | operation requires gmm_combine |
| `deepep_sglang` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `deepep_sglang` | FUSE-006 | L2 | operation requires tile_schedule |
| `deepep_sglang` | FUSE-007 | L2 | operation requires comm_resources |
| `deepep_sglang` | FUSE-008 | L2 | operation requires quantized_fusion |
| `deepep_sglang` | FUSE-009 | L2 | operation requires fused_backward |
| `deepep_sglang` | MOE-004 | L3 | operation requires recompute |
| `deepep_sglang` | MOE-007 | L3 | operation requires concurrent |
| `deepep_sglang` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `deepep_sglang` | LAYER-001 | L4 | operation requires router_layer |
| `deepep_sglang` | LAYER-002 | L4 | operation requires router_layer |
| `deepep_sglang` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_sglang` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_sglang` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `deepep_sglang` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `deepep_sglang` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_sglang` | LAYER-009 | L4 | operation requires router_layer |
| `deepep_v2_ascend` | COMM-009 | L1 | operation requires quantized_dispatch |
| `deepep_v2_ascend` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `deepep_v2_ascend` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `deepep_v2_ascend` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_v2_ascend` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `deepep_v2_ascend` | FUSE-004 | L2 | operation requires gmm_combine |
| `deepep_v2_ascend` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `deepep_v2_ascend` | FUSE-006 | L2 | operation requires tile_schedule |
| `deepep_v2_ascend` | FUSE-007 | L2 | operation requires comm_resources |
| `deepep_v2_ascend` | FUSE-008 | L2 | operation requires quantized_fusion |
| `deepep_v2_ascend` | FUSE-009 | L2 | forward-only configuration selects a training case |
| `deepep_v2_ascend` | MOE-002 | L3 | forward-only configuration selects a training case |
| `deepep_v2_ascend` | MOE-003 | L3 | forward-only configuration selects a training case |
| `deepep_v2_ascend` | MOE-004 | L3 | forward-only configuration selects a training case |
| `deepep_v2_ascend` | MOE-007 | L3 | operation requires concurrent |
| `deepep_v2_ascend` | MOE-009 | L3 | Separate low-latency buffer lifecycle is pending |
| `deepep_v2_ascend` | LAYER-001 | L4 | operation requires router_layer |
| `deepep_v2_ascend` | LAYER-002 | L4 | forward-only configuration selects a training case |
| `deepep_v2_ascend` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_v2_ascend` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_v2_ascend` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `deepep_v2_ascend` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `deepep_v2_ascend` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `deepep_v2_ascend` | LAYER-009 | L4 | forward-only configuration selects a training case |
| `dispatch_ffn_combine_sglang` | COMM-001 | L1 | operation requires dispatch |
| `dispatch_ffn_combine_sglang` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `dispatch_ffn_combine_sglang` | COMM-003 | L1 | operation requires combine, dispatch |
| `dispatch_ffn_combine_sglang` | COMM-004 | L1 | operation requires combine, dispatch |
| `dispatch_ffn_combine_sglang` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `dispatch_ffn_combine_sglang` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `dispatch_ffn_combine_sglang` | COMM-007 | L1 | operation requires dispatch |
| `dispatch_ffn_combine_sglang` | COMM-008 | L1 | operation requires dispatch |
| `dispatch_ffn_combine_sglang` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `dispatch_ffn_combine_sglang` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `dispatch_ffn_combine_sglang` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `dispatch_ffn_combine_sglang` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `dispatch_ffn_combine_sglang` | FUSE-001 | L2 | operation requires dispatch |
| `dispatch_ffn_combine_sglang` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `dispatch_ffn_combine_sglang` | FUSE-003 | L2 | operation requires combine, dispatch |
| `dispatch_ffn_combine_sglang` | FUSE-004 | L2 | operation requires gmm_combine |
| `dispatch_ffn_combine_sglang` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `dispatch_ffn_combine_sglang` | FUSE-006 | L2 | operation requires tile_schedule |
| `dispatch_ffn_combine_sglang` | FUSE-007 | L2 | operation requires comm_resources |
| `dispatch_ffn_combine_sglang` | FUSE-008 | L2 | operation requires quantized_fusion |
| `dispatch_ffn_combine_sglang` | FUSE-009 | L2 | operation requires fused_backward |
| `dispatch_ffn_combine_sglang` | MOE-002 | L3 | operation requires moe_backward |
| `dispatch_ffn_combine_sglang` | MOE-003 | L3 | operation requires moe_backward |
| `dispatch_ffn_combine_sglang` | MOE-004 | L3 | operation requires moe_backward, recompute |
| `dispatch_ffn_combine_sglang` | MOE-007 | L3 | operation requires concurrent |
| `dispatch_ffn_combine_sglang` | MOE-009 | L3 | operation requires dynamic_shapes |
| `dispatch_ffn_combine_sglang` | LAYER-001 | L4 | operation requires router_layer |
| `dispatch_ffn_combine_sglang` | LAYER-002 | L4 | operation requires moe_backward, router_layer |
| `dispatch_ffn_combine_sglang` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `dispatch_ffn_combine_sglang` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `dispatch_ffn_combine_sglang` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `dispatch_ffn_combine_sglang` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `dispatch_ffn_combine_sglang` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `dispatch_ffn_combine_sglang` | LAYER-009 | L4 | operation requires moe_backward, router_layer |
| `dispatch_ffn_combine_vllm_ascend` | COMM-001 | L1 | operation requires dispatch |
| `dispatch_ffn_combine_vllm_ascend` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `dispatch_ffn_combine_vllm_ascend` | COMM-003 | L1 | operation requires combine, dispatch |
| `dispatch_ffn_combine_vllm_ascend` | COMM-004 | L1 | operation requires combine, dispatch |
| `dispatch_ffn_combine_vllm_ascend` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `dispatch_ffn_combine_vllm_ascend` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `dispatch_ffn_combine_vllm_ascend` | COMM-007 | L1 | operation requires dispatch |
| `dispatch_ffn_combine_vllm_ascend` | COMM-008 | L1 | operation requires dispatch |
| `dispatch_ffn_combine_vllm_ascend` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `dispatch_ffn_combine_vllm_ascend` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `dispatch_ffn_combine_vllm_ascend` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `dispatch_ffn_combine_vllm_ascend` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `dispatch_ffn_combine_vllm_ascend` | FUSE-001 | L2 | operation requires dispatch |
| `dispatch_ffn_combine_vllm_ascend` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `dispatch_ffn_combine_vllm_ascend` | FUSE-003 | L2 | operation requires combine, dispatch |
| `dispatch_ffn_combine_vllm_ascend` | FUSE-004 | L2 | operation requires gmm_combine |
| `dispatch_ffn_combine_vllm_ascend` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `dispatch_ffn_combine_vllm_ascend` | FUSE-006 | L2 | operation requires tile_schedule |
| `dispatch_ffn_combine_vllm_ascend` | FUSE-007 | L2 | operation requires comm_resources |
| `dispatch_ffn_combine_vllm_ascend` | FUSE-008 | L2 | operation requires quantized_fusion |
| `dispatch_ffn_combine_vllm_ascend` | FUSE-009 | L2 | operation requires fused_backward |
| `dispatch_ffn_combine_vllm_ascend` | MOE-002 | L3 | operation requires moe_backward |
| `dispatch_ffn_combine_vllm_ascend` | MOE-003 | L3 | operation requires moe_backward |
| `dispatch_ffn_combine_vllm_ascend` | MOE-004 | L3 | operation requires moe_backward, recompute |
| `dispatch_ffn_combine_vllm_ascend` | MOE-007 | L3 | operation requires concurrent |
| `dispatch_ffn_combine_vllm_ascend` | MOE-009 | L3 | operation requires dynamic_shapes |
| `dispatch_ffn_combine_vllm_ascend` | LAYER-001 | L4 | operation requires router_layer |
| `dispatch_ffn_combine_vllm_ascend` | LAYER-002 | L4 | operation requires moe_backward, router_layer |
| `dispatch_ffn_combine_vllm_ascend` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `dispatch_ffn_combine_vllm_ascend` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `dispatch_ffn_combine_vllm_ascend` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `dispatch_ffn_combine_vllm_ascend` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `dispatch_ffn_combine_vllm_ascend` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `dispatch_ffn_combine_vllm_ascend` | LAYER-009 | L4 | operation requires moe_backward, router_layer |
| `domino_fsdpturbo` | COMM-001 | L1 | operation requires dispatch |
| `domino_fsdpturbo` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `domino_fsdpturbo` | COMM-003 | L1 | operation requires combine, dispatch |
| `domino_fsdpturbo` | COMM-004 | L1 | operation requires combine, dispatch |
| `domino_fsdpturbo` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `domino_fsdpturbo` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `domino_fsdpturbo` | COMM-007 | L1 | operation requires dispatch |
| `domino_fsdpturbo` | COMM-008 | L1 | operation requires dispatch |
| `domino_fsdpturbo` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `domino_fsdpturbo` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `domino_fsdpturbo` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `domino_fsdpturbo` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `domino_fsdpturbo` | FUSE-001 | L2 | operation requires dispatch |
| `domino_fsdpturbo` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `domino_fsdpturbo` | FUSE-003 | L2 | operation requires combine, dispatch |
| `domino_fsdpturbo` | FUSE-004 | L2 | operation requires gmm_combine |
| `domino_fsdpturbo` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `domino_fsdpturbo` | FUSE-006 | L2 | operation requires tile_schedule |
| `domino_fsdpturbo` | FUSE-007 | L2 | operation requires comm_resources |
| `domino_fsdpturbo` | FUSE-008 | L2 | operation requires quantized_fusion |
| `domino_fsdpturbo` | FUSE-009 | L2 | operation requires fused_backward |
| `domino_fsdpturbo` | MOE-004 | L3 | operation requires recompute |
| `domino_fsdpturbo` | MOE-007 | L3 | operation requires concurrent |
| `domino_fsdpturbo` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `domino_fsdpturbo` | LAYER-001 | L4 | operation requires router_layer |
| `domino_fsdpturbo` | LAYER-002 | L4 | operation requires router_layer |
| `domino_fsdpturbo` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `domino_fsdpturbo` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `domino_fsdpturbo` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `domino_fsdpturbo` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `domino_fsdpturbo` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `domino_fsdpturbo` | LAYER-009 | L4 | operation requires router_layer |
| `ep_gmm_fused_lueelu` | COMM-001 | L1 | operation requires dispatch |
| `ep_gmm_fused_lueelu` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `ep_gmm_fused_lueelu` | COMM-003 | L1 | operation requires combine, dispatch |
| `ep_gmm_fused_lueelu` | COMM-004 | L1 | operation requires combine, dispatch |
| `ep_gmm_fused_lueelu` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `ep_gmm_fused_lueelu` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `ep_gmm_fused_lueelu` | COMM-007 | L1 | operation requires dispatch |
| `ep_gmm_fused_lueelu` | COMM-008 | L1 | operation requires dispatch |
| `ep_gmm_fused_lueelu` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `ep_gmm_fused_lueelu` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `ep_gmm_fused_lueelu` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `ep_gmm_fused_lueelu` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `ep_gmm_fused_lueelu` | FUSE-001 | L2 | operation requires dispatch |
| `ep_gmm_fused_lueelu` | FUSE-003 | L2 | operation requires combine, dispatch |
| `ep_gmm_fused_lueelu` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `ep_gmm_fused_lueelu` | FUSE-008 | L2 | operation requires quantized_fusion |
| `ep_gmm_fused_lueelu` | MOE-004 | L3 | operation requires recompute |
| `ep_gmm_fused_lueelu` | MOE-007 | L3 | operation requires concurrent |
| `ep_gmm_fused_lueelu` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `ep_gmm_fused_lueelu` | LAYER-001 | L4 | operation requires router_layer |
| `ep_gmm_fused_lueelu` | LAYER-002 | L4 | operation requires router_layer |
| `ep_gmm_fused_lueelu` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `ep_gmm_fused_lueelu` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `ep_gmm_fused_lueelu` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `ep_gmm_fused_lueelu` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `ep_gmm_fused_lueelu` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `ep_gmm_fused_lueelu` | LAYER-009 | L4 | operation requires router_layer |
| `fused_deep_moe_sglang` | COMM-001 | L1 | operation requires dispatch |
| `fused_deep_moe_sglang` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `fused_deep_moe_sglang` | COMM-003 | L1 | operation requires combine, dispatch |
| `fused_deep_moe_sglang` | COMM-004 | L1 | operation requires combine, dispatch |
| `fused_deep_moe_sglang` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `fused_deep_moe_sglang` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `fused_deep_moe_sglang` | COMM-007 | L1 | operation requires dispatch |
| `fused_deep_moe_sglang` | COMM-008 | L1 | operation requires dispatch |
| `fused_deep_moe_sglang` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `fused_deep_moe_sglang` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `fused_deep_moe_sglang` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `fused_deep_moe_sglang` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `fused_deep_moe_sglang` | FUSE-001 | L2 | operation requires dispatch |
| `fused_deep_moe_sglang` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `fused_deep_moe_sglang` | FUSE-003 | L2 | operation requires combine, dispatch |
| `fused_deep_moe_sglang` | FUSE-004 | L2 | operation requires gmm_combine |
| `fused_deep_moe_sglang` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `fused_deep_moe_sglang` | FUSE-006 | L2 | operation requires tile_schedule |
| `fused_deep_moe_sglang` | FUSE-007 | L2 | operation requires comm_resources |
| `fused_deep_moe_sglang` | FUSE-008 | L2 | operation requires quantized_fusion |
| `fused_deep_moe_sglang` | FUSE-009 | L2 | operation requires fused_backward |
| `fused_deep_moe_sglang` | MOE-002 | L3 | operation requires moe_backward |
| `fused_deep_moe_sglang` | MOE-003 | L3 | operation requires moe_backward |
| `fused_deep_moe_sglang` | MOE-004 | L3 | operation requires moe_backward, recompute |
| `fused_deep_moe_sglang` | MOE-007 | L3 | operation requires concurrent |
| `fused_deep_moe_sglang` | MOE-009 | L3 | operation requires dynamic_shapes |
| `fused_deep_moe_sglang` | LAYER-001 | L4 | operation requires router_layer |
| `fused_deep_moe_sglang` | LAYER-002 | L4 | operation requires moe_backward, router_layer |
| `fused_deep_moe_sglang` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `fused_deep_moe_sglang` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `fused_deep_moe_sglang` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `fused_deep_moe_sglang` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `fused_deep_moe_sglang` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `fused_deep_moe_sglang` | LAYER-009 | L4 | operation requires moe_backward, router_layer |
| `fused_fsdpturbo` | COMM-001 | L1 | operation requires dispatch |
| `fused_fsdpturbo` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `fused_fsdpturbo` | COMM-003 | L1 | operation requires combine, dispatch |
| `fused_fsdpturbo` | COMM-004 | L1 | operation requires combine, dispatch |
| `fused_fsdpturbo` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `fused_fsdpturbo` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `fused_fsdpturbo` | COMM-007 | L1 | operation requires dispatch |
| `fused_fsdpturbo` | COMM-008 | L1 | operation requires dispatch |
| `fused_fsdpturbo` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `fused_fsdpturbo` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `fused_fsdpturbo` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `fused_fsdpturbo` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `fused_fsdpturbo` | FUSE-001 | L2 | operation requires dispatch |
| `fused_fsdpturbo` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `fused_fsdpturbo` | FUSE-003 | L2 | operation requires combine, dispatch |
| `fused_fsdpturbo` | FUSE-004 | L2 | operation requires gmm_combine |
| `fused_fsdpturbo` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `fused_fsdpturbo` | FUSE-006 | L2 | operation requires tile_schedule |
| `fused_fsdpturbo` | FUSE-007 | L2 | operation requires comm_resources |
| `fused_fsdpturbo` | FUSE-008 | L2 | operation requires quantized_fusion |
| `fused_fsdpturbo` | FUSE-009 | L2 | operation requires fused_backward |
| `fused_fsdpturbo` | MOE-004 | L3 | operation requires recompute |
| `fused_fsdpturbo` | MOE-007 | L3 | operation requires concurrent |
| `fused_fsdpturbo` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `fused_fsdpturbo` | LAYER-001 | L4 | operation requires router_layer |
| `fused_fsdpturbo` | LAYER-002 | L4 | operation requires router_layer |
| `fused_fsdpturbo` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `fused_fsdpturbo` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `fused_fsdpturbo` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `fused_fsdpturbo` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `fused_fsdpturbo` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `fused_fsdpturbo` | LAYER-009 | L4 | operation requires router_layer |
| `hierarchical_alltoallv_mindspeed` | COMM-001 | L1 | operation requires dispatch |
| `hierarchical_alltoallv_mindspeed` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `hierarchical_alltoallv_mindspeed` | COMM-003 | L1 | operation requires combine, dispatch |
| `hierarchical_alltoallv_mindspeed` | COMM-004 | L1 | operation requires combine, dispatch |
| `hierarchical_alltoallv_mindspeed` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `hierarchical_alltoallv_mindspeed` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `hierarchical_alltoallv_mindspeed` | COMM-007 | L1 | operation requires dispatch |
| `hierarchical_alltoallv_mindspeed` | COMM-008 | L1 | operation requires dispatch |
| `hierarchical_alltoallv_mindspeed` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `hierarchical_alltoallv_mindspeed` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `hierarchical_alltoallv_mindspeed` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `hierarchical_alltoallv_mindspeed` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `hierarchical_alltoallv_mindspeed` | FUSE-001 | L2 | operation requires dispatch |
| `hierarchical_alltoallv_mindspeed` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `hierarchical_alltoallv_mindspeed` | FUSE-003 | L2 | operation requires combine, dispatch |
| `hierarchical_alltoallv_mindspeed` | FUSE-004 | L2 | operation requires gmm_combine |
| `hierarchical_alltoallv_mindspeed` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `hierarchical_alltoallv_mindspeed` | FUSE-006 | L2 | operation requires tile_schedule |
| `hierarchical_alltoallv_mindspeed` | FUSE-007 | L2 | operation requires comm_resources |
| `hierarchical_alltoallv_mindspeed` | FUSE-008 | L2 | operation requires quantized_fusion |
| `hierarchical_alltoallv_mindspeed` | FUSE-009 | L2 | operation requires fused_backward |
| `hierarchical_alltoallv_mindspeed` | MOE-004 | L3 | operation requires recompute |
| `hierarchical_alltoallv_mindspeed` | MOE-007 | L3 | operation requires concurrent |
| `hierarchical_alltoallv_mindspeed` | MOE-009 | L3 | operation requires dynamic_shapes |
| `hierarchical_alltoallv_mindspeed` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `hierarchical_alltoallv_mindspeed` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `hierarchical_alltoallv_mindspeed` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `hierarchical_alltoallv_mindspeed` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `hierarchical_alltoallv_mindspeed` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_combine_add_rmsnorm_cann` | COMM-002 | L1 | operation requires cached_dispatch |
| `mc2_combine_add_rmsnorm_cann` | COMM-003 | L1 | operation requires combine |
| `mc2_combine_add_rmsnorm_cann` | COMM-004 | L1 | operation requires combine |
| `mc2_combine_add_rmsnorm_cann` | COMM-005 | L1 | operation requires async_dispatch |
| `mc2_combine_add_rmsnorm_cann` | COMM-006 | L1 | operation requires async_combine, combine |
| `mc2_combine_add_rmsnorm_cann` | COMM-009 | L1 | operation requires quantized_dispatch |
| `mc2_combine_add_rmsnorm_cann` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `mc2_combine_add_rmsnorm_cann` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_combine_add_rmsnorm_cann` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `mc2_combine_add_rmsnorm_cann` | FUSE-003 | L2 | operation requires combine |
| `mc2_combine_add_rmsnorm_cann` | FUSE-004 | L2 | operation requires gmm_combine |
| `mc2_combine_add_rmsnorm_cann` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `mc2_combine_add_rmsnorm_cann` | FUSE-006 | L2 | operation requires tile_schedule |
| `mc2_combine_add_rmsnorm_cann` | FUSE-007 | L2 | operation requires comm_resources |
| `mc2_combine_add_rmsnorm_cann` | FUSE-008 | L2 | operation requires quantized_fusion |
| `mc2_combine_add_rmsnorm_cann` | FUSE-009 | L2 | operation requires fused_backward |
| `mc2_combine_add_rmsnorm_cann` | MOE-001 | L3 | operation requires moe_forward |
| `mc2_combine_add_rmsnorm_cann` | MOE-002 | L3 | operation requires moe_backward |
| `mc2_combine_add_rmsnorm_cann` | MOE-003 | L3 | operation requires moe_backward, moe_forward |
| `mc2_combine_add_rmsnorm_cann` | MOE-004 | L3 | operation requires moe_backward, recompute |
| `mc2_combine_add_rmsnorm_cann` | MOE-005 | L3 | operation requires moe_forward |
| `mc2_combine_add_rmsnorm_cann` | MOE-006 | L3 | operation requires moe_forward |
| `mc2_combine_add_rmsnorm_cann` | MOE-007 | L3 | operation requires concurrent |
| `mc2_combine_add_rmsnorm_cann` | MOE-008 | L3 | operation requires moe_forward |
| `mc2_combine_add_rmsnorm_cann` | MOE-009 | L3 | operation requires dynamic_shapes, moe_forward |
| `mc2_combine_add_rmsnorm_cann` | LAYER-001 | L4 | operation requires router_layer |
| `mc2_combine_add_rmsnorm_cann` | LAYER-002 | L4 | operation requires moe_backward, router_layer |
| `mc2_combine_add_rmsnorm_cann` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_combine_add_rmsnorm_cann` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_combine_add_rmsnorm_cann` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `mc2_combine_add_rmsnorm_cann` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `mc2_combine_add_rmsnorm_cann` | LAYER-007 | L3 | L3 replay needs a real_trace_replay workload; this configuration does not select one |
| `mc2_combine_add_rmsnorm_cann` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_combine_add_rmsnorm_cann` | LAYER-009 | L4 | operation requires moe_backward, router_layer |
| `mc2_dispatch_cann` | COMM-002 | L1 | operation requires cached_dispatch |
| `mc2_dispatch_cann` | COMM-005 | L1 | operation requires async_dispatch |
| `mc2_dispatch_cann` | COMM-006 | L1 | operation requires async_combine |
| `mc2_dispatch_cann` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `mc2_dispatch_cann` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `mc2_dispatch_cann` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_dispatch_cann` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `mc2_dispatch_cann` | FUSE-004 | L2 | operation requires gmm_combine |
| `mc2_dispatch_cann` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `mc2_dispatch_cann` | FUSE-006 | L2 | operation requires tile_schedule |
| `mc2_dispatch_cann` | FUSE-007 | L2 | operation requires comm_resources |
| `mc2_dispatch_cann` | FUSE-008 | L2 | operation requires quantized_fusion |
| `mc2_dispatch_cann` | FUSE-009 | L2 | operation requires fused_backward |
| `mc2_dispatch_cann` | MOE-004 | L3 | operation requires recompute |
| `mc2_dispatch_cann` | MOE-007 | L3 | operation requires concurrent |
| `mc2_dispatch_cann` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `mc2_dispatch_cann` | LAYER-001 | L4 | operation requires router_layer |
| `mc2_dispatch_cann` | LAYER-002 | L4 | operation requires router_layer |
| `mc2_dispatch_cann` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_dispatch_cann` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_dispatch_cann` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `mc2_dispatch_cann` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `mc2_dispatch_cann` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_dispatch_cann` | LAYER-009 | L4 | operation requires router_layer |
| `mc2_dispatch_cann_v1` | COMM-002 | L1 | operation requires cached_dispatch |
| `mc2_dispatch_cann_v1` | COMM-005 | L1 | operation requires async_dispatch |
| `mc2_dispatch_cann_v1` | COMM-006 | L1 | operation requires async_combine |
| `mc2_dispatch_cann_v1` | COMM-009 | L1 | operation requires quantized_dispatch |
| `mc2_dispatch_cann_v1` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `mc2_dispatch_cann_v1` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `mc2_dispatch_cann_v1` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_dispatch_cann_v1` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `mc2_dispatch_cann_v1` | FUSE-004 | L2 | operation requires gmm_combine |
| `mc2_dispatch_cann_v1` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `mc2_dispatch_cann_v1` | FUSE-006 | L2 | operation requires tile_schedule |
| `mc2_dispatch_cann_v1` | FUSE-007 | L2 | operation requires comm_resources |
| `mc2_dispatch_cann_v1` | FUSE-008 | L2 | operation requires quantized_fusion |
| `mc2_dispatch_cann_v1` | FUSE-009 | L2 | operation requires fused_backward |
| `mc2_dispatch_cann_v1` | MOE-002 | L3 | operation requires moe_backward |
| `mc2_dispatch_cann_v1` | MOE-003 | L3 | operation requires moe_backward |
| `mc2_dispatch_cann_v1` | MOE-004 | L3 | operation requires moe_backward, recompute |
| `mc2_dispatch_cann_v1` | MOE-007 | L3 | operation requires concurrent |
| `mc2_dispatch_cann_v1` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `mc2_dispatch_cann_v1` | LAYER-001 | L4 | operation requires router_layer |
| `mc2_dispatch_cann_v1` | LAYER-002 | L4 | operation requires moe_backward, router_layer |
| `mc2_dispatch_cann_v1` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_dispatch_cann_v1` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_dispatch_cann_v1` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `mc2_dispatch_cann_v1` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `mc2_dispatch_cann_v1` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_dispatch_cann_v1` | LAYER-009 | L4 | operation requires moe_backward, router_layer |
| `mc2_dispatch_cann_v3` | COMM-002 | L1 | operation requires cached_dispatch |
| `mc2_dispatch_cann_v3` | COMM-003 | L1 | operation requires combine, which mc2_dispatch_cann_v3 does not implement on this host (SoC unknown) (combine declared for Ascend910_93) |
| `mc2_dispatch_cann_v3` | COMM-004 | L1 | operation requires combine, which mc2_dispatch_cann_v3 does not implement on this host (SoC unknown) (combine declared for Ascend910_93) |
| `mc2_dispatch_cann_v3` | COMM-005 | L1 | operation requires async_dispatch |
| `mc2_dispatch_cann_v3` | COMM-006 | L1 | operation requires async_combine, combine, which mc2_dispatch_cann_v3 does not implement on this host (SoC unknown) (combine declared for Ascend910_93) |
| `mc2_dispatch_cann_v3` | COMM-009 | L1 | operation requires quantized_dispatch, which mc2_dispatch_cann_v3 does not implement on this host (SoC unknown) (quantized_dispatch declared for Ascend950) |
| `mc2_dispatch_cann_v3` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `mc2_dispatch_cann_v3` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `mc2_dispatch_cann_v3` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_dispatch_cann_v3` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `mc2_dispatch_cann_v3` | FUSE-003 | L2 | operation requires combine, which mc2_dispatch_cann_v3 does not implement on this host (SoC unknown) (combine declared for Ascend910_93) |
| `mc2_dispatch_cann_v3` | FUSE-004 | L2 | operation requires gmm_combine |
| `mc2_dispatch_cann_v3` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `mc2_dispatch_cann_v3` | FUSE-006 | L2 | operation requires tile_schedule |
| `mc2_dispatch_cann_v3` | FUSE-007 | L2 | operation requires comm_resources |
| `mc2_dispatch_cann_v3` | FUSE-008 | L2 | operation requires quantized_fusion |
| `mc2_dispatch_cann_v3` | FUSE-009 | L2 | forward-only configuration selects a training case |
| `mc2_dispatch_cann_v3` | MOE-001 | L3 | operation requires moe_forward, which mc2_dispatch_cann_v3 does not implement on this host (SoC unknown) (moe_forward declared for Ascend910_93) |
| `mc2_dispatch_cann_v3` | MOE-002 | L3 | forward-only configuration selects a training case |
| `mc2_dispatch_cann_v3` | MOE-003 | L3 | forward-only configuration selects a training case |
| `mc2_dispatch_cann_v3` | MOE-004 | L3 | forward-only configuration selects a training case |
| `mc2_dispatch_cann_v3` | MOE-005 | L3 | operation requires moe_forward, which mc2_dispatch_cann_v3 does not implement on this host (SoC unknown) (moe_forward declared for Ascend910_93) |
| `mc2_dispatch_cann_v3` | MOE-006 | L3 | operation requires moe_forward, which mc2_dispatch_cann_v3 does not implement on this host (SoC unknown) (moe_forward declared for Ascend910_93) |
| `mc2_dispatch_cann_v3` | MOE-007 | L3 | operation requires concurrent |
| `mc2_dispatch_cann_v3` | MOE-008 | L3 | operation requires moe_forward, which mc2_dispatch_cann_v3 does not implement on this host (SoC unknown) (moe_forward declared for Ascend910_93) |
| `mc2_dispatch_cann_v3` | MOE-009 | L3 | operation requires dynamic_shapes, moe_forward, which mc2_dispatch_cann_v3 does not implement on this host (SoC unknown) (moe_forward declared for Ascend910_93) |
| `mc2_dispatch_cann_v3` | LAYER-001 | L4 | operation requires router_layer |
| `mc2_dispatch_cann_v3` | LAYER-002 | L4 | forward-only configuration selects a training case |
| `mc2_dispatch_cann_v3` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_dispatch_cann_v3` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_dispatch_cann_v3` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `mc2_dispatch_cann_v3` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `mc2_dispatch_cann_v3` | LAYER-007 | L3 | L3 replay needs a real_trace_replay workload; this configuration does not select one |
| `mc2_dispatch_cann_v3` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_dispatch_cann_v3` | LAYER-009 | L4 | forward-only configuration selects a training case |
| `mc2_fsdpturbo` | COMM-001 | L1 | operation requires dispatch |
| `mc2_fsdpturbo` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `mc2_fsdpturbo` | COMM-003 | L1 | operation requires combine, dispatch |
| `mc2_fsdpturbo` | COMM-004 | L1 | operation requires combine, dispatch |
| `mc2_fsdpturbo` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `mc2_fsdpturbo` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `mc2_fsdpturbo` | COMM-007 | L1 | operation requires dispatch |
| `mc2_fsdpturbo` | COMM-008 | L1 | operation requires dispatch |
| `mc2_fsdpturbo` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `mc2_fsdpturbo` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `mc2_fsdpturbo` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `mc2_fsdpturbo` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_fsdpturbo` | FUSE-001 | L2 | operation requires dispatch |
| `mc2_fsdpturbo` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `mc2_fsdpturbo` | FUSE-003 | L2 | operation requires combine, dispatch |
| `mc2_fsdpturbo` | FUSE-004 | L2 | operation requires gmm_combine |
| `mc2_fsdpturbo` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `mc2_fsdpturbo` | FUSE-006 | L2 | operation requires tile_schedule |
| `mc2_fsdpturbo` | FUSE-007 | L2 | operation requires comm_resources |
| `mc2_fsdpturbo` | FUSE-008 | L2 | operation requires quantized_fusion |
| `mc2_fsdpturbo` | FUSE-009 | L2 | operation requires fused_backward |
| `mc2_fsdpturbo` | MOE-004 | L3 | operation requires recompute |
| `mc2_fsdpturbo` | MOE-007 | L3 | operation requires concurrent |
| `mc2_fsdpturbo` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `mc2_fsdpturbo` | LAYER-001 | L4 | operation requires router_layer |
| `mc2_fsdpturbo` | LAYER-002 | L4 | operation requires router_layer |
| `mc2_fsdpturbo` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_fsdpturbo` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_fsdpturbo` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `mc2_fsdpturbo` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `mc2_fsdpturbo` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `mc2_fsdpturbo` | LAYER-009 | L4 | operation requires router_layer |
| `megamoe_cann` | COMM-001 | L1 | operation requires dispatch |
| `megamoe_cann` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `megamoe_cann` | COMM-003 | L1 | operation requires combine, dispatch |
| `megamoe_cann` | COMM-004 | L1 | operation requires combine, dispatch |
| `megamoe_cann` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `megamoe_cann` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `megamoe_cann` | COMM-007 | L1 | operation requires dispatch |
| `megamoe_cann` | COMM-008 | L1 | operation requires dispatch |
| `megamoe_cann` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `megamoe_cann` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `megamoe_cann` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `megamoe_cann` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_cann` | FUSE-001 | L2 | operation requires dispatch |
| `megamoe_cann` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `megamoe_cann` | FUSE-003 | L2 | operation requires combine, dispatch |
| `megamoe_cann` | FUSE-004 | L2 | operation requires gmm_combine |
| `megamoe_cann` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `megamoe_cann` | FUSE-006 | L2 | operation requires tile_schedule |
| `megamoe_cann` | FUSE-007 | L2 | operation requires comm_resources |
| `megamoe_cann` | FUSE-008 | L2 | operation requires quantized_fusion |
| `megamoe_cann` | FUSE-009 | L2 | operation requires fused_backward |
| `megamoe_cann` | MOE-002 | L3 | operation requires moe_backward |
| `megamoe_cann` | MOE-003 | L3 | operation requires moe_backward |
| `megamoe_cann` | MOE-004 | L3 | operation requires moe_backward, recompute |
| `megamoe_cann` | MOE-007 | L3 | operation requires concurrent |
| `megamoe_cann` | MOE-009 | L3 | Symmetric window resize and reuse are pending |
| `megamoe_cann` | LAYER-001 | L4 | operation requires router_layer |
| `megamoe_cann` | LAYER-002 | L4 | operation requires moe_backward, router_layer |
| `megamoe_cann` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_cann` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_cann` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `megamoe_cann` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `megamoe_cann` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_cann` | LAYER-009 | L4 | operation requires moe_backward, router_layer |
| `megamoe_deepgemm_ascend` | COMM-001 | L1 | operation requires dispatch |
| `megamoe_deepgemm_ascend` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `megamoe_deepgemm_ascend` | COMM-003 | L1 | operation requires combine, dispatch |
| `megamoe_deepgemm_ascend` | COMM-004 | L1 | operation requires combine, dispatch |
| `megamoe_deepgemm_ascend` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `megamoe_deepgemm_ascend` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `megamoe_deepgemm_ascend` | COMM-007 | L1 | operation requires dispatch |
| `megamoe_deepgemm_ascend` | COMM-008 | L1 | operation requires dispatch |
| `megamoe_deepgemm_ascend` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `megamoe_deepgemm_ascend` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `megamoe_deepgemm_ascend` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `megamoe_deepgemm_ascend` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_deepgemm_ascend` | FUSE-001 | L2 | operation requires dispatch |
| `megamoe_deepgemm_ascend` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `megamoe_deepgemm_ascend` | FUSE-003 | L2 | operation requires combine, dispatch |
| `megamoe_deepgemm_ascend` | FUSE-004 | L2 | operation requires gmm_combine |
| `megamoe_deepgemm_ascend` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `megamoe_deepgemm_ascend` | FUSE-006 | L2 | operation requires tile_schedule |
| `megamoe_deepgemm_ascend` | FUSE-007 | L2 | operation requires comm_resources |
| `megamoe_deepgemm_ascend` | FUSE-008 | L2 | operation requires quantized_fusion |
| `megamoe_deepgemm_ascend` | FUSE-009 | L2 | operation requires fused_backward |
| `megamoe_deepgemm_ascend` | MOE-002 | L3 | operation requires moe_backward |
| `megamoe_deepgemm_ascend` | MOE-003 | L3 | operation requires moe_backward |
| `megamoe_deepgemm_ascend` | MOE-004 | L3 | operation requires moe_backward, recompute |
| `megamoe_deepgemm_ascend` | MOE-007 | L3 | operation requires concurrent |
| `megamoe_deepgemm_ascend` | MOE-009 | L3 | operation requires dynamic_shapes |
| `megamoe_deepgemm_ascend` | LAYER-001 | L4 | operation requires router_layer |
| `megamoe_deepgemm_ascend` | LAYER-002 | L4 | operation requires moe_backward, router_layer |
| `megamoe_deepgemm_ascend` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_deepgemm_ascend` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_deepgemm_ascend` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `megamoe_deepgemm_ascend` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `megamoe_deepgemm_ascend` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_deepgemm_ascend` | LAYER-009 | L4 | operation requires moe_backward, router_layer |
| `megamoe_fsdpturbo` | COMM-001 | L1 | operation requires dispatch |
| `megamoe_fsdpturbo` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `megamoe_fsdpturbo` | COMM-003 | L1 | operation requires combine, dispatch |
| `megamoe_fsdpturbo` | COMM-004 | L1 | operation requires combine, dispatch |
| `megamoe_fsdpturbo` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `megamoe_fsdpturbo` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `megamoe_fsdpturbo` | COMM-007 | L1 | operation requires dispatch |
| `megamoe_fsdpturbo` | COMM-008 | L1 | operation requires dispatch |
| `megamoe_fsdpturbo` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `megamoe_fsdpturbo` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `megamoe_fsdpturbo` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `megamoe_fsdpturbo` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_fsdpturbo` | FUSE-001 | L2 | operation requires dispatch |
| `megamoe_fsdpturbo` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `megamoe_fsdpturbo` | FUSE-003 | L2 | operation requires combine, dispatch |
| `megamoe_fsdpturbo` | FUSE-004 | L2 | operation requires gmm_combine |
| `megamoe_fsdpturbo` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `megamoe_fsdpturbo` | FUSE-006 | L2 | operation requires tile_schedule |
| `megamoe_fsdpturbo` | FUSE-007 | L2 | operation requires comm_resources |
| `megamoe_fsdpturbo` | FUSE-008 | L2 | operation requires quantized_fusion |
| `megamoe_fsdpturbo` | FUSE-009 | L2 | operation requires fused_backward |
| `megamoe_fsdpturbo` | MOE-004 | L3 | operation requires recompute |
| `megamoe_fsdpturbo` | MOE-007 | L3 | operation requires concurrent |
| `megamoe_fsdpturbo` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `megamoe_fsdpturbo` | LAYER-001 | L4 | operation requires router_layer |
| `megamoe_fsdpturbo` | LAYER-002 | L4 | operation requires router_layer |
| `megamoe_fsdpturbo` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_fsdpturbo` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_fsdpturbo` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `megamoe_fsdpturbo` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `megamoe_fsdpturbo` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_fsdpturbo` | LAYER-009 | L4 | operation requires router_layer |
| `megamoe_lueelu` | COMM-001 | L1 | operation requires dispatch |
| `megamoe_lueelu` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `megamoe_lueelu` | COMM-003 | L1 | operation requires combine, dispatch |
| `megamoe_lueelu` | COMM-004 | L1 | operation requires combine, dispatch |
| `megamoe_lueelu` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `megamoe_lueelu` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `megamoe_lueelu` | COMM-007 | L1 | operation requires dispatch |
| `megamoe_lueelu` | COMM-008 | L1 | operation requires dispatch |
| `megamoe_lueelu` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `megamoe_lueelu` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `megamoe_lueelu` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `megamoe_lueelu` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_lueelu` | FUSE-001 | L2 | operation requires dispatch |
| `megamoe_lueelu` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `megamoe_lueelu` | FUSE-003 | L2 | operation requires combine, dispatch |
| `megamoe_lueelu` | FUSE-004 | L2 | operation requires gmm_combine |
| `megamoe_lueelu` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `megamoe_lueelu` | FUSE-006 | L2 | operation requires tile_schedule |
| `megamoe_lueelu` | FUSE-007 | L2 | operation requires comm_resources |
| `megamoe_lueelu` | FUSE-008 | L2 | operation requires quantized_fusion |
| `megamoe_lueelu` | FUSE-009 | L2 | operation requires fused_backward |
| `megamoe_lueelu` | MOE-004 | L3 | operation requires recompute |
| `megamoe_lueelu` | MOE-005 | L3 | adapter requires routing from ['balanced'] |
| `megamoe_lueelu` | MOE-007 | L3 | operation requires concurrent |
| `megamoe_lueelu` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `megamoe_lueelu` | LAYER-001 | L4 | operation requires router_layer |
| `megamoe_lueelu` | LAYER-002 | L4 | operation requires router_layer |
| `megamoe_lueelu` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_lueelu` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_lueelu` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `megamoe_lueelu` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `megamoe_lueelu` | LAYER-007 | L3 | L3 replay needs a real_trace_replay workload; this configuration does not select one |
| `megamoe_lueelu` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_lueelu` | LAYER-009 | L4 | operation requires router_layer |
| `megamoe_td` | COMM-001 | L1 | operation requires dispatch |
| `megamoe_td` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `megamoe_td` | COMM-003 | L1 | operation requires combine, dispatch |
| `megamoe_td` | COMM-004 | L1 | operation requires combine, dispatch |
| `megamoe_td` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `megamoe_td` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `megamoe_td` | COMM-007 | L1 | operation requires dispatch |
| `megamoe_td` | COMM-008 | L1 | operation requires dispatch |
| `megamoe_td` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `megamoe_td` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `megamoe_td` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `megamoe_td` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_td` | FUSE-001 | L2 | operation requires dispatch |
| `megamoe_td` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `megamoe_td` | FUSE-003 | L2 | operation requires combine, dispatch |
| `megamoe_td` | FUSE-004 | L2 | operation requires gmm_combine |
| `megamoe_td` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `megamoe_td` | FUSE-006 | L2 | operation requires tile_schedule |
| `megamoe_td` | FUSE-007 | L2 | operation requires comm_resources |
| `megamoe_td` | FUSE-008 | L2 | operation requires quantized_fusion |
| `megamoe_td` | FUSE-009 | L2 | operation requires fused_backward |
| `megamoe_td` | MOE-004 | L3 | operation requires recompute |
| `megamoe_td` | MOE-005 | L3 | adapter requires routing from ['balanced'] |
| `megamoe_td` | MOE-007 | L3 | operation requires concurrent |
| `megamoe_td` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `megamoe_td` | LAYER-001 | L4 | operation requires router_layer |
| `megamoe_td` | LAYER-002 | L4 | operation requires router_layer |
| `megamoe_td` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_td` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_td` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `megamoe_td` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `megamoe_td` | LAYER-007 | L3 | L3 replay needs a real_trace_replay workload; this configuration does not select one |
| `megamoe_td` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `megamoe_td` | LAYER-009 | L4 | operation requires router_layer |
| `moonep` | COMM-001 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `moonep` | COMM-002 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `moonep` | COMM-003 | L1 | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `moonep` | COMM-004 | L1 | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `moonep` | COMM-005 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `moonep` | COMM-006 | L1 | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `moonep` | COMM-007 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `moonep` | COMM-008 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `moonep` | COMM-009 | L1 | Native dispatch exists. Standalone layout validation is pending. |
| `moonep` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `moonep` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `moonep` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `moonep` | FUSE-001 | L2 | Native dispatch exists. Standalone layout validation is pending. |
| `moonep` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `moonep` | FUSE-003 | L2 | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `moonep` | FUSE-004 | L2 | operation requires gmm_combine |
| `moonep` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `moonep` | FUSE-006 | L2 | operation requires tile_schedule |
| `moonep` | FUSE-007 | L2 | operation requires comm_resources |
| `moonep` | FUSE-008 | L2 | operation requires quantized_fusion |
| `moonep` | FUSE-009 | L2 | operation requires fused_backward |
| `moonep` | MOE-004 | L3 | operation requires recompute |
| `moonep` | MOE-005 | L3 | adapter requires routing from ['balanced'] |
| `moonep` | MOE-007 | L3 | operation requires concurrent |
| `moonep` | MOE-009 | L3 | Native resized workspace lifecycle is pending |
| `moonep` | LAYER-001 | L4 | operation requires router_layer |
| `moonep` | LAYER-002 | L4 | operation requires router_layer |
| `moonep` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `moonep` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `moonep` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `moonep` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `moonep` | LAYER-007 | L3 | L3 replay needs a real_trace_replay workload; this configuration does not select one |
| `moonep` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `moonep` | LAYER-009 | L4 | operation requires router_layer |
| `moonep_dynamic_planner` | COMM-001 | L1 | operation requires dispatch |
| `moonep_dynamic_planner` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `moonep_dynamic_planner` | COMM-003 | L1 | operation requires combine, dispatch |
| `moonep_dynamic_planner` | COMM-004 | L1 | operation requires combine, dispatch |
| `moonep_dynamic_planner` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `moonep_dynamic_planner` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `moonep_dynamic_planner` | COMM-007 | L1 | operation requires dispatch |
| `moonep_dynamic_planner` | COMM-008 | L1 | operation requires dispatch |
| `moonep_dynamic_planner` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `moonep_dynamic_planner` | COMM-010 | L1 | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none |
| `moonep_dynamic_planner` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `moonep_dynamic_planner` | FUSE-001 | L2 | operation requires dispatch |
| `moonep_dynamic_planner` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `moonep_dynamic_planner` | FUSE-003 | L2 | operation requires combine, dispatch |
| `moonep_dynamic_planner` | FUSE-004 | L2 | operation requires gmm_combine |
| `moonep_dynamic_planner` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `moonep_dynamic_planner` | FUSE-006 | L2 | operation requires tile_schedule |
| `moonep_dynamic_planner` | FUSE-007 | L2 | operation requires comm_resources |
| `moonep_dynamic_planner` | FUSE-008 | L2 | operation requires quantized_fusion |
| `moonep_dynamic_planner` | FUSE-009 | L2 | operation requires fused_backward |
| `moonep_dynamic_planner` | MOE-001 | L3 | operation requires moe_forward |
| `moonep_dynamic_planner` | MOE-002 | L3 | operation requires moe_backward |
| `moonep_dynamic_planner` | MOE-003 | L3 | operation requires moe_backward, moe_forward |
| `moonep_dynamic_planner` | MOE-004 | L3 | operation requires moe_backward, recompute |
| `moonep_dynamic_planner` | MOE-005 | L3 | operation requires moe_forward |
| `moonep_dynamic_planner` | MOE-006 | L3 | operation requires moe_forward |
| `moonep_dynamic_planner` | MOE-007 | L3 | operation requires concurrent |
| `moonep_dynamic_planner` | MOE-008 | L3 | operation requires moe_forward |
| `moonep_dynamic_planner` | MOE-009 | L3 | operation requires dynamic_shapes, moe_forward |
| `moonep_dynamic_planner` | LAYER-001 | L4 | operation requires router_layer |
| `moonep_dynamic_planner` | LAYER-002 | L4 | operation requires moe_backward, router_layer |
| `moonep_dynamic_planner` | LAYER-005 | L4 | this case measures rank dedup; the plan selects dedup.mode=none |
| `moonep_dynamic_planner` | LAYER-006 | L4 | this case measures server dedup; the plan selects dedup.mode=none |
| `moonep_dynamic_planner` | LAYER-007 | L3 | L3 replay needs a real_trace_replay workload; this configuration does not select one |
| `moonep_dynamic_planner` | LAYER-009 | L4 | operation requires moe_backward, router_layer |
| `moonep_server_dedup` | COMM-001 | L1 | operation requires dispatch |
| `moonep_server_dedup` | COMM-002 | L1 | operation requires cached_dispatch, dispatch |
| `moonep_server_dedup` | COMM-003 | L1 | operation requires combine, dispatch |
| `moonep_server_dedup` | COMM-004 | L1 | operation requires combine, dispatch |
| `moonep_server_dedup` | COMM-005 | L1 | operation requires async_dispatch, dispatch |
| `moonep_server_dedup` | COMM-006 | L1 | operation requires async_combine, combine, dispatch |
| `moonep_server_dedup` | COMM-007 | L1 | operation requires dispatch |
| `moonep_server_dedup` | COMM-008 | L1 | operation requires dispatch |
| `moonep_server_dedup` | COMM-009 | L1 | operation requires dispatch, quantized_dispatch |
| `moonep_server_dedup` | COMM-011 | L1 | operation requires combine_add_rmsnorm |
| `moonep_server_dedup` | COMM-012 | L1 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `moonep_server_dedup` | FUSE-001 | L2 | operation requires dispatch |
| `moonep_server_dedup` | FUSE-002 | L2 | operation requires dispatch_gmm |
| `moonep_server_dedup` | FUSE-003 | L2 | operation requires combine, dispatch |
| `moonep_server_dedup` | FUSE-004 | L2 | operation requires gmm_combine |
| `moonep_server_dedup` | FUSE-005 | L2 | operation requires chunk_pipeline |
| `moonep_server_dedup` | FUSE-006 | L2 | operation requires tile_schedule |
| `moonep_server_dedup` | FUSE-007 | L2 | operation requires comm_resources |
| `moonep_server_dedup` | FUSE-008 | L2 | operation requires quantized_fusion |
| `moonep_server_dedup` | FUSE-009 | L2 | operation requires fused_backward |
| `moonep_server_dedup` | MOE-001 | L3 | operation requires moe_forward |
| `moonep_server_dedup` | MOE-002 | L3 | operation requires moe_backward |
| `moonep_server_dedup` | MOE-003 | L3 | operation requires moe_backward, moe_forward |
| `moonep_server_dedup` | MOE-004 | L3 | operation requires moe_backward, recompute |
| `moonep_server_dedup` | MOE-005 | L3 | operation requires moe_forward |
| `moonep_server_dedup` | MOE-006 | L3 | operation requires moe_forward |
| `moonep_server_dedup` | MOE-007 | L3 | operation requires concurrent |
| `moonep_server_dedup` | MOE-008 | L3 | operation requires moe_forward |
| `moonep_server_dedup` | MOE-009 | L3 | operation requires dynamic_shapes, moe_forward |
| `moonep_server_dedup` | LAYER-001 | L4 | operation requires router_layer |
| `moonep_server_dedup` | LAYER-002 | L4 | operation requires moe_backward, router_layer |
| `moonep_server_dedup` | LAYER-003 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `moonep_server_dedup` | LAYER-004 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `moonep_server_dedup` | LAYER-007 | L3 | L3 replay needs a real_trace_replay workload; this configuration does not select one |
| `moonep_server_dedup` | LAYER-008 | L4 | the planner is disabled in this configuration; the load_balance suite measures this case with load_balance.enabled=true |
| `moonep_server_dedup` | LAYER-009 | L4 | operation requires moe_backward, router_layer |
