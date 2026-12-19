# NPU smoke report: smoke-22-full-01

- execution mode: **npu_only** (NPU_ONLY: operator tests run on real Ascend NPU devices only)
- stage: all
- conclusion: **INCOMPLETE**

## Environment

| item | value |
| --- | --- |
| NPU available | True |
| device count | 8 |
| devices | Ascend950DT_9582 |
| HCCL backend | True |
| torch / torch_npu | 2.10.0+cpu / 2.10.0.post7 |
| CANN | 9.2.1 |
| driver | None |

## Hardware verdict

- planned SoC: `Ascend950DT_9582`
- device count: 8
| planning verdict | tasks |
| --- | ---: |
| unsupported | 1 |
| blocked_topology | 0 |

Filtered out before execution:

- `unsupported`: accelerator mode 'default' is not offered by the installed hccl_test

## Stage 1: environment smoke (L0)

| category | tasks | passed | blocked | failed | required | ok |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| collective | 8 | 8 | 0 | 0 | yes | True |
| compute | 16 | 16 | 0 | 0 | yes | True |
| overlap | 4 | 4 | 0 | 0 | yes | True |
| transport | 2 | 0 | 2 | 0 | no | False |
| memory | 2 | 2 | 0 | 0 | no | True |
| execution | 1 | 0 | 1 | 0 | no | False |

Stage 1 passed: **True**

## Stage 2: operator smoke (real NPU main path)

| operator | family | level | case | EP | direction | status | reason |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| `allgather_hccl` | hccl | L1 | COMM-001 | 8 | both | **PASSED** |  |
| `alltoall_hccl` | hccl | L1 | COMM-001 | 8 | both | **PASSED** |  |
| `allgather_megatron` | megatron | L3 | MOE-001 | 8 | both | **PASSED** |  |
| `alltoall_megatron` | megatron | L3 | MOE-001 | 8 | both | **PASSED** |  |
| `allgather_fsdpturbo` | fsdpturbo | L3 | MOE-001 | 8 | both | **PASSED** |  |
| `alltoall_fsdpturbo` | fsdpturbo | L3 | MOE-001 | 8 | both | **PASSED** |  |
| `fused_fsdpturbo` | fsdpturbo | L3 | MOE-001 | 8 | both | **PASSED** |  |
| `chunkmoe_fsdpturbo` | fsdpturbo | L2 | FUSE-005 | 8 | both | **PASSED** |  |
| `domino_fsdpturbo` | fsdpturbo | L3 | MOE-001 | 8 | both | **PASSED** |  |
| `mc2_fsdpturbo` | fsdpturbo | L3 | MOE-001 | 8 | both | **PASSED** |  |
| `megamoe_fsdpturbo` | fsdpturbo | L3 | MOE-001 | 8 | both | **PASSED** |  |
| `allgather_overlap_mindspeed` | mindspeed | L3 | MOE-001 | 8 | forward | **PASSED** |  |
| `hierarchical_alltoallv_mindspeed` | mindspeed | L3 | MOE-001 | 16 | both | **BLOCKED_HARDWARE** | requested 16 NPU devices, found 8 |
| `mc2_dispatch_cann` | cann | L1 | COMM-001 | 8 | both | **PASSED** |  |
| `mc2_dispatch_cann_v1` | cann | L1 | COMM-001 | 8 | forward | **PASSED** |  |
| `mc2_dispatch_cann_v3` | cann | L1 | COMM-001 | 8 | forward | **PASSED** |  |
| `mc2_combine_add_rmsnorm_cann` | cann | L1 | COMM-011 | 8 | forward | **PASSED** |  |
| `alltoallv_gmm_cann` | cann | L2 | FUSE-002 | 8 | both | **PASSED** |  |
| `alltoallv_quant_gmm_cann` | cann | L2 | FUSE-008 | 8 | forward | **PASSED** |  |
| `megamoe_cann` | cann | L3 | MOE-001 | 8 | forward | **PASSED** |  |
| `deepep_cann` | cann | L3 | MOE-001 | 8 | both | **PASSED** |  |
| `deepep_ascend` | deepep | L1 | COMM-001 | 8 | both | **PASSED** |  |
| `deepep_lueelu` | deepep | L1 | COMM-001 | 8 | both | **PASSED** |  |
| `deepep_direct_lueelu` | deepep | L1 | COMM-001 | 8 | both | **PASSED** |  |
| `deepep_sglang` | deepep | L3 | MOE-001 | 8 | both | **PASSED** |  |
| `ep_gmm_fused_lueelu` | lueelu | L2 | FUSE-002 | 8 | both | **PASSED** |  |
| `megamoe_lueelu` | lueelu | L3 | MOE-001 | 8 | forward | **PASSED** |  |
| `megamoe_td` | megamoe | L3 | MOE-001 | 8 | both | **PASSED** |  |
| `megamoe_deepgemm_ascend` | deepgemm | L3 | MOE-001 | 8 | forward | **PASSED** |  |
| `moonep` | moonep | L3 | MOE-001 | 8 | both | **PASSED** |  |
| `moonep_dynamic_planner` | moonep | L4 | LAYER-004 | 8 | forward | **PASSED** |  |
| `moonep_server_dedup` | moonep | L1 | COMM-010 | 8 | forward | **PASSED** |  |
| `dispatch_ffn_combine_vllm_ascend` | vllm | L3 | MOE-001 | 8 | forward | **BLOCKED_PLATFORM** | the pinned BF16 custom op is compiled for Ascend 910_93 (Atlas A3) |
| `dispatch_ffn_combine_sglang` | sglang | L3 | MOE-001 | 8 | forward | **BLOCKED_PLATFORM** | the selected SGLang quantized recipe targets Atlas A3 |
| `fused_deep_moe_sglang` | sglang | L3 | MOE-001 | 8 | forward | **PASSED** |  |

## Coverage

| dimension | covered | total |
| --- | ---: | ---: |
| operators (NPU main path passed) | 32 | 35 |
| levels L0-L4 | 5 | 5 |
| execution paths | 15 | 15 |

| level | profiles | passed | covered | source |
| --- | ---: | ---: | --- | --- |
| L0 | 0 | 0 | True | Stage 1 environment smoke |
| L1 | 10 | 10 | True | operator profiles |
| L2 | 4 | 4 | True | operator profiles |
| L3 | 20 | 17 | True | operator profiles |
| L4 | 1 | 1 | True | operator profiles |

## COVERAGE_GAP (0)

None: every required path, level and operator was covered by a passed NPU run.

## Dependency readiness

host SoC: `Ascend950`

| state | operators |
| --- | ---: |
| READY | 25 |
| VERSION_MISMATCH | 8 |
| UNSUPPORTED_PLATFORM | 2 |

These adapters declare no support for this SoC, so installing their dependency would not make them runnable:

`dispatch_ffn_combine_vllm_ascend`, `dispatch_ffn_combine_sglang`

## Outcome buckets

| bucket | count | next action |
| --- | ---: | --- |
| PASSED | 32 | - |
| BLOCKED_HARDWARE | 1 | run this EP size on a host with enough cards |
| BLOCKED_PLATFORM | 2 | the adapter targets other silicon; do not retry here |
