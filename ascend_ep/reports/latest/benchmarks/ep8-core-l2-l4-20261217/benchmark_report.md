# EP benchmark report — run `ep8-core-l2-l4-20261217`

This is the main analysis report of one benchmark run. It is meant to be read on its own: it states the test scope, the task outcomes, the hardware baseline, the operator performance, the comparison and scaling verdicts, the failures and the evidence files. Specialty reports hold the detailed tables.

- Device: Ascend NPU
- EP size(s): EP8 · planned tasks: 640 · result records: 640

Every number is shown with three significant digits, `-` means "not recorded" and `N/A (reason)` means "does not apply to this case"; neither is a zero. Sample counts are shown next to every performance table, because a percentile of a handful of iterations is a weak estimate.

## Contents

0. Executive Summary · 1. Environment and Hardware Capability · 2. Test Coverage Summary · 3. L0 Hardware Baseline · 4. L1-L4 Operator Performance · 5. Backend Comparison · 6. EP Scalability · 7. Communication and Compute Overlap · 8. Load Balance and Planner · 9. Failures and Limitations · 10. Evidence and Raw Data · 11. Recommendations and Next Steps

## 0. Executive Summary

### 0.1 Run scope

| Item | Value |
| --- | --- |
| Device | Ascend NPU |
| NPU model | Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582 |
| EP size | EP8 |
| TP size | TP1 |
| Benchmark level | L0, L1, L2, L3, L4 |
| Backend | allgather_fsdpturbo, allgather_hccl, allgather_megatron, allgather_overlap_mindspeed, alltoall_fsdpturbo, alltoall_hccl, alltoall_megatron, alltoallv_gmm_cann and 24 more (see section 2.4) |
| Planned tasks | 640 |
| Result records | 640 |
| CANN | 9.2.1 |
| Git commit | 7da02109f6f4441dfb5824feab1e6db1d77b8df0 |

### 0.2 Task outcomes

| Status category | Tasks | Share of planned |
| --- | --- | --- |
| Passed | 75 | 11.7% |
| Unverified | 0 | 0% |
| Failed | 0 | 0% |
| Unsupported | 565 | 88.3% |
| Dependency Missing | 0 | 0% |
| Environment Unavailable | 0 | 0% |
| Source Unavailable | 0 | 0% |
| Not Run | 0 | 0% |
| Not Applicable | 0 | 0% |
| Blocked Topology | 0 | 0% |
| Missing | 0 | 0% |

_75 of 640 planned tasks produced a measurement; 0 failed, 565 unsupported, 0 blocked by a missing dependency or environment, 0 were never run and 0 have no result record at all._

### 0.3 Correctness

| Item | Value |
| --- | --- |
| Tasks that ran | 75 |
| Correctness checked | 75 |
| Correctness passed | 75 |
| Correctness pass rate | 100% |

### 0.4 Main performance findings

- FUSE-001 · variant `default` · EP8 · output_ready timing: deepep_direct_lueelu measured 7.64 ms P50 against deepep_lueelu 25.8 ms (3.37x spread) under identical conditions.
- FUSE-001 · variant `default` · EP8 · output_ready timing: alltoall_hccl measured 8.35 ms P50 against allgather_hccl 8.7 ms (1.04x spread) under identical conditions.
- FUSE-002 · variant `default` · EP8 · output_ready timing: alltoallv_gmm_cann measured 7.14 ms P50 against ep_gmm_fused_lueelu 8.18 ms (1.15x spread) under identical conditions.
- FUSE-003 · variant `default` · EP8 · output_ready timing: deepep_lueelu measured 4.17 ms P50 against deepep_direct_lueelu 4.24 ms (1.02x spread) under identical conditions.
- FUSE-003 · variant `default` · EP8 · output_ready timing: alltoall_hccl measured 4.99 ms P50 against allgather_hccl 19.8 ms (3.96x spread) under identical conditions.
- FUSE-004 · variant `default` · EP8 · output_ready timing: alltoallv_gmm_cann measured 4.49 ms P50 against ep_gmm_fused_lueelu 4.58 ms (1.02x spread) under identical conditions.
- 20 group(s) satisfy the comparison rule and are ranked in section 5.
- 15 group(s) contain a single measurement. A single measurement is reported as a measured value, never as a performance advantage.
- No scalability conclusion is possible: the run measured EP size EP8 only, and a scaling trend needs at least two EP sizes with the same case, backend, variant, model, workload semantics and timing boundary.
- L0 hardware baseline: no L0 task produced a result, so no hardware capability is claimed in this report.
- Communication/compute overlap is not verified: no parsed profiler artifact exists, so the report makes no device-level overlap claim.
- Highest measured throughput: 8.3e+06 source tokens/s on FUSE-008 (alltoallv_quant_gmm_cann, EP8) — a single-point measurement of this configuration.

### 0.5 Current performance bottlenecks

- Tail latency: FUSE-005/chunkmoe_fsdpturbo has P95/P50 = 1.23 on 50 iteration(s). With few iterations a P95/P99 is a weak estimate and is reported as such, not as a reliable tail SLO.
- Host submission overhead: on FUSE-005/chunkmoe_fsdpturbo the host issue time is 92.5% of the measured P50. Host issue and host wait are reported separately; their sum is not device execution time.

### 0.6 Capabilities this run did not verify

- L0 (hardware baseline): no task passed, so this level has no verified performance result.
- L1 (communication operators): no task passed, so this level has no verified performance result.
- No profiler artifact was parsed, so device-level overlap and device idle behaviour are unverified.
- No rank/server dedup comparison exists (no dedup pair was measured).
- No Planner Suite comparison exists (no planner case was measured).

## 1. Environment and Hardware Capability

### 1.1 Run environment

| Information | Value |
| --- | --- |
| Host | hccl-node01 |
| Device | Ascend NPU |
| NPU model | Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582 |
| Driver | 25.1.rc3 (source: npu-smi info) |
| CANN | 9.2.1 (source: file:/usr/local/Ascend/cann-9.2.1/opp/version.info) |
| PyTorch | 2.10.0+cpu |
| torch_npu | 2.10.0.post7 |
| Python | 3.12.16 (main, Oct 28 2026, 13:47:05) [GCC 12.3.1 (openEuler 12.3.1-110.oe2403sp4)] |
| OS | Linux-6.6.0-145.3.33.164.oe2403sp3.aarch64-aarch64-with-glibc2.38 |
| Git | 7da02109f6f4441dfb5824feab1e6db1d77b8df0 |
| EP size | EP8 |
| TP size | TP1 |
| Topology | EP8: 1 server(s), 1 supernode(s), source `synthetic`, verified=False |
| Rank mapping | 8 rank(s) on 1 host(s) (hccl-node01); visible devices: - |

### 1.2 Topology

| Rank | Node | Host | Device | Physical device | Server | Supernode |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | hccl-node01 | npu:0 | - | 0 | 0 |
| 1 | 0 | hccl-node01 | npu:1 | - | 0 | 0 |
| 2 | 0 | hccl-node01 | npu:2 | - | 0 | 0 |
| 3 | 0 | hccl-node01 | npu:3 | - | 0 | 0 |
| 4 | 0 | hccl-node01 | npu:4 | - | 0 | 0 |
| 5 | 0 | hccl-node01 | npu:5 | - | 0 | 0 |
| 6 | 0 | hccl-node01 | npu:6 | - | 0 | 0 |
| 7 | 0 | hccl-node01 | npu:7 | - | 0 | 0 |

### 1.3 Capability matrix

_No capability matrix is available for this run._

- Source: `unavailable`
- Reason: capability discovery did not run

## 2. Test Coverage Summary

Every planned task resolves to exactly one bucket. `Missing` means the manifest planned the task but no result record exists; the raw status is preserved in `coverage_matrix.json` and in every result file.

### 2.1 Status vocabulary

| Status category | Raw statuses included |
| --- | --- |
| Passed | `passed` |
| Unverified | `unverified` |
| Failed | `correctness_failed`, `runtime_failed`, `timeout`, `oom` |
| Unsupported | `unsupported`, `not_implemented` |
| Dependency Missing | `dependency_missing` |
| Environment Unavailable | `environment_unavailable` |
| Source Unavailable | `source_unavailable` |
| Not Run | `not_run` |
| Not Applicable | `not_applicable` |
| Blocked Topology | `blocked_topology` |
| Missing | `missing` |

### 2.2 Level coverage (L0-L4)

| Level | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L2 (communication / compute fusion) | 27 | 0 | 0 | 485 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 512 |
| L3 (full MoE execution) | 44 | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 64 |
| L4 (router, planner and training) | 4 | 0 | 0 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 64 |

### 2.3 EP size coverage

| EP size | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EP8 | 75 | 0 | 0 | 565 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 640 |

### 2.4 Backend coverage

| Backend | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allgather_fsdpturbo | 2 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| allgather_hccl | 6 | 0 | 0 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| allgather_megatron | 2 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| allgather_overlap_mindspeed | 1 | 0 | 0 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| alltoall_fsdpturbo | 2 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| alltoall_hccl | 6 | 0 | 0 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| alltoall_megatron | 2 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| alltoallv_gmm_cann | 5 | 0 | 0 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| alltoallv_quant_gmm_cann | 1 | 0 | 0 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| chunkmoe_fsdpturbo | 5 | 0 | 0 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| deepep_ascend | 4 | 0 | 0 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| deepep_cann | 2 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| deepep_direct_lueelu | 4 | 0 | 0 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| deepep_lueelu | 4 | 0 | 0 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| deepep_sglang | 2 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| domino_fsdpturbo | 2 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| ep_gmm_fused_lueelu | 12 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| fused_deep_moe_sglang | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| fused_fsdpturbo | 2 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| mc2_combine_add_rmsnorm_cann | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| mc2_dispatch_cann | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| mc2_dispatch_cann_v1 | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| mc2_dispatch_cann_v3 | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| mc2_fsdpturbo | 2 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| megamoe_cann | 1 | 0 | 0 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| megamoe_deepgemm_ascend | 1 | 0 | 0 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| megamoe_fsdpturbo | 2 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| megamoe_lueelu | 1 | 0 | 0 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| megamoe_td | 2 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| moonep | 2 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| moonep_dynamic_planner | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| moonep_server_dedup | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |

### 2.5 Case x EP size matrix

| Case | Level | Category | EP8 |
| --- | --- | --- | --- |
| COMM-001 | L1 | operator | out_of_scope |
| COMM-002 | L1 | operator | out_of_scope |
| COMM-003 | L1 | operator | out_of_scope |
| COMM-004 | L1 | operator | out_of_scope |
| COMM-005 | L1 | operator | out_of_scope |
| COMM-006 | L1 | operator | out_of_scope |
| COMM-007 | L1 | operator | out_of_scope |
| COMM-008 | L1 | operator | out_of_scope |
| COMM-009 | L1 | operator | out_of_scope |
| COMM-010 | L1 | operator | out_of_scope |
| COMM-011 | L1 | operator | out_of_scope |
| COMM-012 | L1 | operator | out_of_scope |
| EXEC-001 | L0 | execution | out_of_scope |
| EXEC-002 | L0 | execution | out_of_scope |
| EXEC-003 | L0 | execution | out_of_scope |
| EXEC-004 | L0 | execution | out_of_scope |
| EXEC-005 | L0 | execution | out_of_scope |
| EXEC-006 | L0 | execution | out_of_scope |
| FUSE-001 | L2 | operator | passed |
| FUSE-002 | L2 | operator | passed |
| FUSE-003 | L2 | operator | passed |
| FUSE-004 | L2 | operator | passed |
| FUSE-005 | L2 | operator | passed |
| FUSE-006 | L2 | operator | passed |
| FUSE-007 | L2 | operator | passed |
| FUSE-008 | L2 | operator | passed |
| FUSE-009 | L2 | operator | passed |
| HW-001 | L0 | collective | out_of_scope |
| HW-002 | L0 | collective | out_of_scope |
| HW-003 | L0 | collective | out_of_scope |
| HW-004 | L0 | collective | out_of_scope |
| HW-005 | L0 | collective | out_of_scope |
| HW-006 | L0 | collective | out_of_scope |
| HW-010 | L0 | compute | out_of_scope |
| HW-011 | L0 | compute | out_of_scope |
| LAYER-001 | L4 | operator | passed |
| LAYER-002 | L4 | operator | passed |
| LAYER-003 | L4 | operator | out_of_scope |
| LAYER-004 | L4 | operator | out_of_scope |
| LAYER-005 | L4 | operator | out_of_scope |
| LAYER-006 | L4 | operator | out_of_scope |
| LAYER-007 | L3 | operator | out_of_scope |
| LAYER-008 | L4 | operator | out_of_scope |
| LAYER-009 | L4 | operator | out_of_scope |
| LINK-001 | L0 | transport | out_of_scope |
| LINK-002 | L0 | transport | out_of_scope |
| LINK-003 | L0 | transport | out_of_scope |
| LINK-004 | L0 | transport | out_of_scope |
| LINK-005 | L0 | transport | out_of_scope |
| LINK-006 | L0 | transport | out_of_scope |
| LINK-007 | L0 | transport | out_of_scope |
| LINK-008 | L0 | transport | out_of_scope |
| LINK-009 | L0 | transport | out_of_scope |
| LINK-010 | L0 | transport | out_of_scope |
| LINK-011 | L0 | transport | out_of_scope |
| LINK-012 | L0 | transport | out_of_scope |
| LINK-013 | L0 | transport | out_of_scope |
| MEM-001 | L0 | memory | out_of_scope |
| MEM-002 | L0 | memory | out_of_scope |
| MEM-003 | L0 | memory | out_of_scope |
| MEM-004 | L0 | memory | out_of_scope |
| MOE-001 | L3 | operator | passed |
| MOE-002 | L3 | operator | passed |
| MOE-003 | L3 | operator | out_of_scope |
| MOE-004 | L3 | operator | out_of_scope |
| MOE-005 | L3 | operator | out_of_scope |
| MOE-006 | L3 | operator | out_of_scope |
| MOE-007 | L3 | operator | out_of_scope |
| MOE-008 | L3 | operator | out_of_scope |
| MOE-009 | L3 | operator | out_of_scope |
| OVERLAP-001 | L0 | overlap | out_of_scope |
| OVERLAP-002 | L0 | overlap | out_of_scope |
| OVERLAP-003 | L0 | overlap | out_of_scope |
| OVERLAP-004 | L0 | overlap | out_of_scope |
| OVERLAP-005 | L0 | overlap | out_of_scope |
| OVERLAP-006 | L0 | overlap | out_of_scope |
| OVERLAP-007 | L0 | overlap | out_of_scope |
| OVERLAP-008 | L0 | overlap | out_of_scope |
| OVERLAP-009 | L0 | overlap | out_of_scope |

`missing` = planned but no result record; `out_of_scope` = the case is not part of this plan; `alias->X` = a legacy ID that resolves to a canonical case.

### 2.6 Case x backend matrix

| Case | Backend `allgather_fsdpturbo` | Backend `allgather_hccl` | Backend `allgather_megatron` | Backend `allgather_overlap_mindspeed` | Backend `alltoall_fsdpturbo` | Backend `alltoall_hccl` | Backend `alltoall_megatron` | Backend `alltoallv_gmm_cann` | Backend `alltoallv_quant_gmm_cann` | Backend `chunkmoe_fsdpturbo` | Backend `deepep_ascend` | Backend `deepep_cann` | Backend `deepep_direct_lueelu` | Backend `deepep_lueelu` | Backend `deepep_sglang` | Backend `domino_fsdpturbo` | Backend `ep_gmm_fused_lueelu` | Backend `fused_deep_moe_sglang` | Backend `fused_fsdpturbo` | Backend `mc2_combine_add_rmsnorm_cann` | Backend `mc2_dispatch_cann` | Backend `mc2_dispatch_cann_v1` | Backend `mc2_dispatch_cann_v3` | Backend `mc2_fsdpturbo` | Backend `megamoe_cann` | Backend `megamoe_deepgemm_ascend` | Backend `megamoe_fsdpturbo` | Backend `megamoe_lueelu` | Backend `megamoe_td` | Backend `moonep` | Backend `moonep_dynamic_planner` | Backend `moonep_server_dedup` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FUSE-001 | unsupported | passed | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | passed | not_implemented | passed | passed | not_implemented | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | not_implemented | unsupported | unsupported |
| FUSE-002 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| FUSE-003 | unsupported | passed | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | passed | not_implemented | passed | passed | not_implemented | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | not_implemented | unsupported | unsupported |
| FUSE-004 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| FUSE-005 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| FUSE-006 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| FUSE-007 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| FUSE-008 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| FUSE-009 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| LAYER-001 | unsupported | passed | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| LAYER-002 | unsupported | passed | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| MOE-001 | passed | passed | passed | passed | passed | passed | passed | passed | unsupported | passed | passed | passed | passed | passed | passed | passed | passed | unsupported | passed | unsupported | unsupported | unsupported | unsupported | passed | passed | passed | passed | passed | passed | passed | unsupported | unsupported |
| MOE-002 | passed | passed | passed | unsupported | passed | passed | passed | passed | unsupported | passed | passed | passed | passed | passed | passed | passed | passed | unsupported | passed | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | passed | unsupported | passed | passed | unsupported | unsupported |

A cell is the worst status of that case/backend pair across EP sizes; the EP list is shown when more than one EP size contributed.

### 2.7 Variant coverage

| Item | Count |
| --- | --- |
| Planned task variants | 640 |
| Result records | 640 |
| Matched variants | 640 |
| Missing variants | 0 |
| Measured variants | 75 |

| Level | Variants | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L2 (communication / compute fusion) | 512 | 27 | 0 | 0 | 485 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| L3 (full MoE execution) | 64 | 44 | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| L4 (router, planner and training) | 64 | 4 | 0 | 0 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### 2.8 Coverage metrics

| Metric | Value | Counts | What it means |
| --- | --- | --- | --- |
| Planning | 100.0% | 416 / 416 planned | the matrix contains the requirement |
| Execution | 16.3% | 68 / 416 applicable | the run reached it (`not_applicable` leaves the denominator) |
| Correctness | 100.0% | 68 / 68 executed | the measurement passed its checks |
| Verified performance | 16.3% | 68 / 416 applicable | the mechanism was proven, not a fallback or `unverified` |


Status breakdown: `passed`=68, `not_run`=348

### 2.9 Capability gaps

| Status | Points | Examples | Reason |
| --- | --- | --- | --- |
| `not_implemented` | 3 | FUSE-003/deepep_cann, FUSE-003/deepep_sglang, FUSE-003/moonep | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `not_implemented` | 3 | FUSE-001/deepep_cann, FUSE-001/deepep_sglang, FUSE-001/moonep | Native dispatch exists. Standalone layout validation is pending. |
| `unsupported` | 78 | FUSE-005/allgather_fsdpturbo, FUSE-005/allgather_hccl, FUSE-005/allgather_megatron, FUSE-005/allgather_overlap_mindspeed ... | operation requires chunk_pipeline |
| `unsupported` | 19 | FUSE-003/allgather_fsdpturbo, FUSE-003/allgather_megatron, FUSE-003/allgather_overlap_mindspeed, FUSE-003/alltoall_fsdpturbo ... | operation requires combine, dispatch |
| `unsupported` | 104 | FUSE-007/allgather_fsdpturbo, FUSE-007/allgather_hccl, FUSE-007/allgather_megatron, FUSE-007/allgather_overlap_mindspeed ... | operation requires comm_resources |
| `unsupported` | 19 | FUSE-001/allgather_fsdpturbo, FUSE-001/allgather_megatron, FUSE-001/allgather_overlap_mindspeed, FUSE-001/alltoall_fsdpturbo ... | operation requires dispatch |
| `unsupported` | 25 | FUSE-002/allgather_fsdpturbo, FUSE-002/allgather_hccl, FUSE-002/allgather_megatron, FUSE-002/allgather_overlap_mindspeed ... | operation requires dispatch_gmm |
| `unsupported` | 25 | FUSE-009/allgather_fsdpturbo, FUSE-009/allgather_hccl, FUSE-009/allgather_megatron, FUSE-009/allgather_overlap_mindspeed ... | operation requires fused_backward |
| `unsupported` | 25 | FUSE-004/allgather_fsdpturbo, FUSE-004/allgather_hccl, FUSE-004/allgather_megatron, FUSE-004/allgather_overlap_mindspeed ... | operation requires gmm_combine |
| `unsupported` | 7 | MOE-002/allgather_overlap_mindspeed, MOE-002/alltoallv_quant_gmm_cann, MOE-002/megamoe_cann, MOE-002/megamoe_deepgemm_ascend ... | operation requires moe_backward |
| `unsupported` | 7 | LAYER-002/allgather_overlap_mindspeed, LAYER-002/alltoallv_quant_gmm_cann, LAYER-002/megamoe_cann, LAYER-002/megamoe_deepgemm_ascend ... | operation requires moe_backward, router_layer |
| `unsupported` | 3 | MOE-001/alltoallv_quant_gmm_cann, MOE-001/moonep_dynamic_planner, MOE-001/moonep_server_dedup | operation requires moe_forward |
| `unsupported` | 26 | FUSE-008/allgather_fsdpturbo, FUSE-008/allgather_hccl, FUSE-008/allgather_megatron, FUSE-008/allgather_overlap_mindspeed ... | operation requires quantized_fusion |
| `unsupported` | 43 | LAYER-001/allgather_fsdpturbo, LAYER-001/allgather_megatron, LAYER-001/allgather_overlap_mindspeed, LAYER-001/alltoall_fsdpturbo ... | operation requires router_layer |
| `unsupported` | 78 | FUSE-006/allgather_fsdpturbo, FUSE-006/allgather_hccl, FUSE-006/allgather_megatron, FUSE-006/allgather_overlap_mindspeed ... | operation requires tile_schedule |
| `unsupported` | 20 | FUSE-001/fused_deep_moe_sglang, FUSE-002/fused_deep_moe_sglang, FUSE-003/fused_deep_moe_sglang, FUSE-004/fused_deep_moe_sglang ... | tokens per rank exceeds adapter capacity 256 |
| `unsupported` | 80 | FUSE-001/mc2_combine_add_rmsnorm_cann, FUSE-001/mc2_dispatch_cann, FUSE-001/mc2_dispatch_cann_v1, FUSE-001/mc2_dispatch_cann_v3 ... | tokens per rank exceeds adapter capacity 512 |


`unverified` means the measurement ran but the mechanism was not proven; it does not count as verified coverage.

## 3. L0 Hardware Baseline

### Why L0 Is Not Available

#### Status

Not Available

#### Current Findings

This run contains no L0 result record.

#### Why Analysis Is Unavailable

- No L0 task was planned for this run, or every planned L0 task has no result record (see section 2 for `Missing`).
- L0 is a shared hardware baseline: it needs `benchmark_plan` levels to include `L0` and a device that exposes a communication mechanism.

#### Required Conditions

- Plan at least one L0 case (LINK-*, EXEC-*, MEM-*, HW-010/HW-011, OVERLAP-*).
- Run the plan on an Ascend device with the requested mechanism available.
- Collect verification evidence (native descriptor, runtime API or HCCL log) so the result can be attributed to a mechanism.

#### Available Alternative Evidence

- The L1-L4 operator performance is analysed in section 4.
- The capability matrix in section 1.3 still lists which mechanisms the probe considers supported.

#### Conclusion

No hardware capability conclusion is drawn, because this run measured no L0 baseline.

## 4. L1-L4 Operator Performance

Every row is one task. `-` means the metric was not recorded for that task and `N/A (<reason>)` means it does not apply to it; neither is a zero. Rank Min / Mean / Max are the medians across iterations of the per-iteration cross-rank values, and the headline P50/P95/P99 are percentiles of the per-iteration **rank max**.

### 4.1 L1 (communication operators)

_No L1 task was planned for this run, so this level is out of scope._

### 4.2 L2 (communication / compute fusion)

#### Latency

| Case | Operator | EP | Status | P50 ms | P95 ms | P99 ms | Rank min ms | Rank mean ms | Rank max ms | Rank avg P50 ms | CV | P95/P50 | Host issue ms | Host wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FUSE-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | allgather_hccl | EP8 | passed | 8.7 | 8.85 | 8.95 | 8.57 | 8.62 | 8.7 | 8.62 | 0.00827 | 1.02 | 3.69 | 0.0121 |
| FUSE-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | alltoall_hccl | EP8 | passed | 8.35 | 8.42 | 8.44 | 8.27 | 8.3 | 8.35 | 8.3 | 0.00377 | 1.01 | 3.34 | 0.0164 |
| FUSE-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | deepep_ascend | EP8 | passed | 24.8 | 28.1 | 30.2 | 24.6 | 24.6 | 24.8 | 24.6 | 0.0767 | 1.13 | 19.8 | 0.0178 |
| FUSE-001 | deepep_cann | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | deepep_direct_lueelu | EP8 | passed | 7.64 | 7.77 | 8.25 | 7.54 | 7.6 | 7.64 | 7.6 | 0.0193 | 1.02 | 2.64 | 0.0138 |
| FUSE-001 | deepep_lueelu | EP8 | passed | 25.8 | 28.5 | 31.5 | 25.6 | 25.7 | 25.8 | 25.7 | 0.0756 | 1.11 | 20.7 | 0.0155 |
| FUSE-001 | deepep_sglang | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | moonep | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | alltoallv_gmm_cann | EP8 | passed | 7.14 | 7.43 | 8.65 | 7.1 | 7.12 | 7.14 | 7.12 | 0.042 | 1.04 | 0.967 | 0.0112 |
| FUSE-002 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | ep_gmm_fused_lueelu | EP8 | passed | 8.18 | 9.35 | 11.1 | 8.1 | 8.15 | 8.18 | 8.15 | 0.0727 | 1.14 | 1.29 | 0.0173 |
| FUSE-002 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-002 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | allgather_hccl | EP8 | passed | 19.8 | 20 | 21 | 19.7 | 19.7 | 19.8 | 19.7 | 0.0129 | 1.01 | 0.752 | 0.0151 |
| FUSE-003 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | alltoall_hccl | EP8 | passed | 4.99 | 5.02 | 5.11 | 4.97 | 4.98 | 4.99 | 4.98 | 0.00517 | 1.01 | 0.563 | 0.0136 |
| FUSE-003 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | deepep_ascend | EP8 | passed | 4.13 | 4.19 | 4.8 | 4.12 | 4.13 | 4.13 | 4.13 | 0.0395 | 1.01 | 0.785 | 0.0128 |
| FUSE-003 | deepep_cann | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | deepep_direct_lueelu | EP8 | passed | 4.24 | 4.29 | 4.37 | 4.23 | 4.24 | 4.24 | 4.24 | 0.00695 | 1.01 | 0.771 | 0.0142 |
| FUSE-003 | deepep_lueelu | EP8 | passed | 4.17 | 4.31 | 5 | 4.14 | 4.15 | 4.17 | 4.15 | 0.0396 | 1.04 | 0.816 | 0.0162 |
| FUSE-003 | deepep_sglang | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | moonep | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-003 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | alltoallv_gmm_cann | EP8 | passed | 4.49 | 4.59 | 4.78 | 4.45 | 4.47 | 4.49 | 4.47 | 0.0163 | 1.02 | 0.641 | 0.0117 |
| FUSE-004 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | ep_gmm_fused_lueelu | EP8 | passed | 4.58 | 4.67 | 5.56 | 4.57 | 4.58 | 4.58 | 4.58 | 0.0549 | 1.02 | 0.857 | 0.015 |
| FUSE-004 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-004 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-005 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FUSE-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | allgather_hccl | EP8 | passed | 3.76e+06 | N/A (no bandwidth model for this case) | 1.99e+03 | - | passed | 50 | output_ready | - |
| FUSE-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | alltoall_hccl | EP8 | passed | 3.92e+06 | N/A (no bandwidth model for this case) | 2.07e+03 | - | passed | 50 | output_ready | - |
| FUSE-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | deepep_ascend | EP8 | passed | 1.32e+06 | N/A (no bandwidth model for this case) | 697 | - | passed | 50 | output_ready | - |
| FUSE-001 | deepep_cann | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | deepep_direct_lueelu | EP8 | passed | 4.29e+06 | N/A (no bandwidth model for this case) | 2.27e+03 | - | passed | 50 | output_ready | - |
| FUSE-001 | deepep_lueelu | EP8 | passed | 1.27e+06 | N/A (no bandwidth model for this case) | 672 | - | passed | 50 | output_ready | - |
| FUSE-001 | deepep_sglang | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | moonep | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | alltoallv_gmm_cann | EP8 | passed | 4.59e+06 | N/A (no bandwidth model for this case) | 2.43e+03 | - | passed | 50 | output_ready | - |
| FUSE-002 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | ep_gmm_fused_lueelu | EP8 | passed | 4e+06 | N/A (no bandwidth model for this case) | 2.12e+03 | - | passed | 50 | output_ready | - |
| FUSE-002 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-002 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | allgather_hccl | EP8 | passed | 1.66e+06 | N/A (no bandwidth model for this case) | 438 | - | passed | 50 | output_ready | - |
| FUSE-003 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | alltoall_hccl | EP8 | passed | 6.57e+06 | N/A (no bandwidth model for this case) | 1.74e+03 | - | passed | 50 | output_ready | - |
| FUSE-003 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | deepep_ascend | EP8 | passed | 7.93e+06 | N/A (no bandwidth model for this case) | 2.09e+03 | - | passed | 50 | output_ready | - |
| FUSE-003 | deepep_cann | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | deepep_direct_lueelu | EP8 | passed | 7.72e+06 | N/A (no bandwidth model for this case) | 2.04e+03 | - | passed | 50 | output_ready | - |
| FUSE-003 | deepep_lueelu | EP8 | passed | 7.87e+06 | N/A (no bandwidth model for this case) | 2.08e+03 | - | passed | 50 | output_ready | - |
| FUSE-003 | deepep_sglang | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | moonep | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-003 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | alltoallv_gmm_cann | EP8 | passed | 7.3e+06 | N/A (no bandwidth model for this case) | 1.93e+03 | - | passed | 50 | output_ready | - |
| FUSE-004 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | ep_gmm_fused_lueelu | EP8 | passed | 7.15e+06 | N/A (no bandwidth model for this case) | 1.89e+03 | - | passed | 50 | output_ready | - |
| FUSE-004 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-004 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-005 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |

_150 of 512 L2 task(s) are shown. The complete list, including every failed and unsupported task, is in `benchmark_summary.csv`, `coverage_matrix.json` and section 9._

### 4.3 L3 (full MoE execution)

#### Latency

| Case | Operator | EP | Status | P50 ms | P95 ms | P99 ms | Rank min ms | Rank mean ms | Rank max ms | Rank avg P50 ms | CV | P95/P50 | Host issue ms | Host wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MOE-001 | allgather_fsdpturbo | EP8 | passed | 16.7 | 17.2 | 18.3 | 16.7 | 16.7 | 16.7 | 16.7 | 0.0227 | 1.03 | 3.7 | 0.0319 |
| MOE-001 | allgather_hccl | EP8 | passed | 29 | 29.1 | 29.2 | 28.9 | 29 | 29 | 29 | 0.00281 | 1.01 | 9.99 | 0.0325 |
| MOE-001 | allgather_megatron | EP8 | passed | 12.9 | 13.5 | 14.1 | 12.8 | 12.8 | 12.9 | 12.8 | 0.0221 | 1.05 | 8.91 | 0.052 |
| MOE-001 | allgather_overlap_mindspeed | EP8 | passed | 13.1 | 13.6 | 14.4 | 13 | 13.1 | 13.1 | 13.1 | 0.0212 | 1.04 | 11.3 | 0.0707 |
| MOE-001 | alltoall_fsdpturbo | EP8 | passed | 13.8 | 14.1 | 16.9 | 13.7 | 13.7 | 13.8 | 13.7 | 0.0489 | 1.02 | 9.1 | 0.0396 |
| MOE-001 | alltoall_hccl | EP8 | passed | 13.9 | 14.7 | 17.5 | 13.9 | 13.9 | 13.9 | 13.9 | 0.0619 | 1.05 | 9.53 | 0.0364 |
| MOE-001 | alltoall_megatron | EP8 | passed | 12.9 | 13.6 | 13.9 | 12.9 | 12.9 | 12.9 | 12.9 | 0.0202 | 1.05 | 9.31 | 0.0666 |
| MOE-001 | alltoallv_gmm_cann | EP8 | passed | 11.4 | 12 | 13.6 | 11.3 | 11.3 | 11.4 | 11.3 | 0.0395 | 1.06 | 1.01 | 0.028 |
| MOE-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | chunkmoe_fsdpturbo | EP8 | passed | 11.2 | 11.8 | 12.9 | 11.2 | 11.2 | 11.2 | 11.2 | 0.031 | 1.05 | 6.55 | 0.0638 |
| MOE-001 | deepep_ascend | EP8 | passed | 31.7 | 34.2 | 35.5 | 31.6 | 31.6 | 31.7 | 31.6 | 0.0449 | 1.08 | 27.9 | 0.201 |
| MOE-001 | deepep_cann | EP8 | passed | 11.1 | 11.5 | 13.1 | 11 | 11 | 11.1 | 11 | 0.0367 | 1.04 | 7.34 | 0.0298 |
| MOE-001 | deepep_direct_lueelu | EP8 | passed | 12.7 | 13.9 | 15.1 | 12.6 | 12.7 | 12.7 | 12.7 | 0.0408 | 1.1 | 8.81 | 0.139 |
| MOE-001 | deepep_lueelu | EP8 | passed | 31.2 | 33.5 | 34.3 | 31.1 | 31.2 | 31.2 | 31.2 | 0.0497 | 1.07 | 27.5 | 0.173 |
| MOE-001 | deepep_sglang | EP8 | passed | 12.9 | 13.4 | 14.1 | 12.8 | 12.9 | 12.9 | 12.9 | 0.0189 | 1.03 | 8.67 | 0.0374 |
| MOE-001 | domino_fsdpturbo | EP8 | passed | 11 | 11.2 | 11.2 | 11 | 11 | 11 | 11 | 0.00471 | 1.01 | 2.27 | 0.077 |
| MOE-001 | ep_gmm_fused_lueelu | EP8 | passed | 12.3 | 12.4 | 13 | 12.2 | 12.3 | 12.3 | 12.3 | 0.0146 | 1.01 | 0.953 | 0.0269 |
| MOE-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | fused_fsdpturbo | EP8 | passed | 12 | 12.3 | 12.7 | 11.9 | 12 | 12 | 12 | 0.0123 | 1.02 | 1.33 | 0.0329 |
| MOE-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_fsdpturbo | EP8 | passed | 10.8 | 10.9 | 10.9 | 10.7 | 10.8 | 10.8 | 10.8 | 0.00376 | 1.01 | 0.915 | 0.0217 |
| MOE-001 | megamoe_cann | EP8 | passed | 6.49 | 6.7 | 6.79 | 6.46 | 6.47 | 6.49 | 6.47 | 0.0151 | 1.03 | 0.244 | 0.00197 |
| MOE-001 | megamoe_deepgemm_ascend | EP8 | passed | 4.2 | 4.29 | 4.55 | 4.17 | 4.19 | 4.2 | 4.19 | 0.02 | 1.02 | 0.259 | 0.00159 |
| MOE-001 | megamoe_fsdpturbo | EP8 | passed | 9.04 | 9.21 | 9.56 | 9.03 | 9.03 | 9.04 | 9.03 | 0.013 | 1.02 | 0.529 | 0.01 |
| MOE-001 | megamoe_lueelu | EP8 | passed | 6.92 | 7.25 | 7.78 | 6.89 | 6.91 | 6.92 | 6.91 | 0.0297 | 1.05 | 0.398 | 0.0134 |
| MOE-001 | megamoe_td | EP8 | passed | 13.9 | 14.1 | 14.2 | 13.9 | 13.9 | 13.9 | 13.9 | 0.0056 | 1.01 | 3.02 | 0.031 |
| MOE-001 | moonep | EP8 | passed | 31.2 | 31.5 | 32.1 | 31.2 | 31.2 | 31.2 | 31.2 | 0.0102 | 1.01 | 26.8 | 0.0358 |
| MOE-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-002 | allgather_fsdpturbo | EP8 | passed | 24.2 | 24.4 | 25.5 | 24.2 | 24.2 | 24.2 | 24.2 | 0.0128 | 1.01 | 1.13 | 0.0248 |
| MOE-002 | allgather_hccl | EP8 | passed | 29.3 | 29.6 | 30.2 | 29.3 | 29.3 | 29.3 | 29.3 | 0.00845 | 1.01 | 22.8 | 0.0157 |
| MOE-002 | allgather_megatron | EP8 | passed | 22.1 | 22.7 | 24.2 | 22 | 22.1 | 22.1 | 22.1 | 0.0198 | 1.03 | 1.5 | 0.0126 |
| MOE-002 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-002 | alltoall_fsdpturbo | EP8 | passed | 23.6 | 23.6 | 23.9 | 23.5 | 23.5 | 23.6 | 23.5 | 0.00324 | 1 | 1.43 | 0.0143 |
| MOE-002 | alltoall_hccl | EP8 | passed | 23.2 | 23.3 | 23.6 | 23.1 | 23.2 | 23.2 | 23.2 | 0.00394 | 1 | 16.6 | 0.0147 |
| MOE-002 | alltoall_megatron | EP8 | passed | 21.8 | 22.8 | 23.1 | 21.8 | 21.8 | 21.8 | 21.8 | 0.0145 | 1.04 | 2.19 | 0.0275 |
| MOE-002 | alltoallv_gmm_cann | EP8 | passed | 21 | 21.1 | 21.7 | 20.9 | 21 | 21 | 21 | 0.00697 | 1.01 | 1.12 | 0.0272 |
| MOE-002 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-002 | chunkmoe_fsdpturbo | EP8 | passed | 23.1 | 23.3 | 23.7 | 23 | 23.1 | 23.1 | 23.1 | 0.00589 | 1.01 | 1.74 | 0.0255 |
| MOE-002 | deepep_ascend | EP8 | passed | 38.5 | 41.1 | 41.3 | 38.2 | 38.2 | 38.5 | 38.2 | 0.039 | 1.07 | 33.2 | 0.0433 |
| MOE-002 | deepep_cann | EP8 | passed | 20.3 | 20.5 | 20.6 | 20.3 | 20.3 | 20.3 | 20.3 | 0.00321 | 1.01 | 14.9 | 0.0265 |
| MOE-002 | deepep_direct_lueelu | EP8 | passed | 21.2 | 21.2 | 22.7 | 21.1 | 21.1 | 21.2 | 21.1 | 0.0188 | 1 | 15.5 | 0.0349 |
| MOE-002 | deepep_lueelu | EP8 | passed | 38.5 | 41.8 | 43.6 | 38.2 | 38.2 | 38.5 | 38.2 | 0.0507 | 1.09 | 33.1 | 0.0458 |
| MOE-002 | deepep_sglang | EP8 | passed | 21.4 | 21.9 | 23.5 | 21.4 | 21.4 | 21.4 | 21.4 | 0.0206 | 1.02 | 15.2 | 0.0167 |
| MOE-002 | domino_fsdpturbo | EP8 | passed | 23.1 | 23.3 | 23.6 | 23 | 23.1 | 23.1 | 23.1 | 0.00477 | 1.01 | 2.43 | 0.0154 |
| MOE-002 | ep_gmm_fused_lueelu | EP8 | passed | 21.2 | 21.3 | 21.6 | 21 | 21.1 | 21.2 | 21.1 | 0.00498 | 1.01 | 1.23 | 0.0258 |
| MOE-002 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-002 | fused_fsdpturbo | EP8 | passed | 20.2 | 20.2 | 20.3 | 20.1 | 20.2 | 20.2 | 20.2 | 0.00153 | 1 | 0.697 | 0.0143 |
| MOE-002 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-002 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-002 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-002 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-002 | mc2_fsdpturbo | EP8 | passed | 19.3 | 19.7 | 19.8 | 19.3 | 19.3 | 19.3 | 19.3 | 0.00731 | 1.02 | 8.57 | 0.0138 |
| MOE-002 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-002 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-002 | megamoe_fsdpturbo | EP8 | passed | 17.3 | 17.7 | 18.1 | 17.1 | 17.2 | 17.3 | 17.2 | 0.0133 | 1.03 | 0.439 | 0.0225 |
| MOE-002 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-002 | megamoe_td | EP8 | passed | 30.1 | 33.2 | 34 | 29.8 | 29.9 | 30.1 | 29.9 | 0.0334 | 1.1 | 17.2 | 0.0292 |
| MOE-002 | moonep | EP8 | passed | 22.5 | 22.8 | 24.8 | 22.5 | 22.5 | 22.5 | 22.5 | 0.0244 | 1.01 | 16.2 | 0.0235 |
| MOE-002 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-002 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MOE-001 | allgather_fsdpturbo | EP8 | passed | 1.96e+06 | N/A (no bandwidth model for this case) | 1.56e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | allgather_hccl | EP8 | passed | 1.13e+06 | N/A (no bandwidth model for this case) | 897 | - | passed | 50 | output_ready | - |
| MOE-001 | allgather_megatron | EP8 | passed | 2.55e+06 | N/A (no bandwidth model for this case) | 2.02e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | allgather_overlap_mindspeed | EP8 | passed | 2.5e+06 | N/A (no bandwidth model for this case) | 1.99e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoall_fsdpturbo | EP8 | passed | 2.38e+06 | N/A (no bandwidth model for this case) | 1.89e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoall_hccl | EP8 | passed | 2.35e+06 | N/A (no bandwidth model for this case) | 1.87e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoall_megatron | EP8 | passed | 2.54e+06 | N/A (no bandwidth model for this case) | 2.01e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoallv_gmm_cann | EP8 | passed | 2.88e+06 | N/A (no bandwidth model for this case) | 2.28e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | chunkmoe_fsdpturbo | EP8 | passed | 2.91e+06 | N/A (no bandwidth model for this case) | 2.31e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | deepep_ascend | EP8 | passed | 1.03e+06 | N/A (no bandwidth model for this case) | 820 | - | passed | 50 | output_ready | - |
| MOE-001 | deepep_cann | EP8 | passed | 2.96e+06 | N/A (no bandwidth model for this case) | 2.35e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | deepep_direct_lueelu | EP8 | passed | 2.58e+06 | N/A (no bandwidth model for this case) | 2.04e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | deepep_lueelu | EP8 | passed | 1.05e+06 | N/A (no bandwidth model for this case) | 832 | - | passed | 50 | output_ready | - |
| MOE-001 | deepep_sglang | EP8 | passed | 2.54e+06 | N/A (no bandwidth model for this case) | 2.01e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | domino_fsdpturbo | EP8 | passed | 2.97e+06 | N/A (no bandwidth model for this case) | 2.35e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | ep_gmm_fused_lueelu | EP8 | passed | 2.66e+06 | N/A (no bandwidth model for this case) | 2.11e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | fused_fsdpturbo | EP8 | passed | 2.72e+06 | N/A (no bandwidth model for this case) | 2.16e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_fsdpturbo | EP8 | passed | 3.03e+06 | N/A (no bandwidth model for this case) | 2.4e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | megamoe_cann | EP8 | passed | 5.05e+06 | N/A (no bandwidth model for this case) | 4e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | megamoe_deepgemm_ascend | EP8 | passed | 7.81e+06 | N/A (no bandwidth model for this case) | 6.19e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | megamoe_fsdpturbo | EP8 | passed | 3.62e+06 | N/A (no bandwidth model for this case) | 2.87e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | megamoe_lueelu | EP8 | passed | 4.74e+06 | N/A (no bandwidth model for this case) | 3.76e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | megamoe_td | EP8 | passed | 2.35e+06 | N/A (no bandwidth model for this case) | 1.86e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | moonep | EP8 | passed | 1.05e+06 | N/A (no bandwidth model for this case) | 832 | - | passed | 50 | output_ready | - |
| MOE-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-002 | allgather_fsdpturbo | EP8 | passed | 1.35e+06 | N/A (no bandwidth model for this case) | 2.14e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | allgather_hccl | EP8 | passed | 1.12e+06 | N/A (no bandwidth model for this case) | 1.77e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | allgather_megatron | EP8 | passed | 1.49e+06 | N/A (no bandwidth model for this case) | 2.35e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-002 | alltoall_fsdpturbo | EP8 | passed | 1.39e+06 | N/A (no bandwidth model for this case) | 2.2e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | alltoall_hccl | EP8 | passed | 1.41e+06 | N/A (no bandwidth model for this case) | 2.24e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | alltoall_megatron | EP8 | passed | 1.5e+06 | N/A (no bandwidth model for this case) | 2.38e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | alltoallv_gmm_cann | EP8 | passed | 1.56e+06 | N/A (no bandwidth model for this case) | 2.47e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-002 | chunkmoe_fsdpturbo | EP8 | passed | 1.42e+06 | N/A (no bandwidth model for this case) | 2.25e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | deepep_ascend | EP8 | passed | 8.52e+05 | N/A (no bandwidth model for this case) | 1.35e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | deepep_cann | EP8 | passed | 1.61e+06 | N/A (no bandwidth model for this case) | 2.55e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | deepep_direct_lueelu | EP8 | passed | 1.55e+06 | N/A (no bandwidth model for this case) | 2.46e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | deepep_lueelu | EP8 | passed | 8.51e+05 | N/A (no bandwidth model for this case) | 1.35e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | deepep_sglang | EP8 | passed | 1.53e+06 | N/A (no bandwidth model for this case) | 2.42e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | domino_fsdpturbo | EP8 | passed | 1.42e+06 | N/A (no bandwidth model for this case) | 2.25e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | ep_gmm_fused_lueelu | EP8 | passed | 1.55e+06 | N/A (no bandwidth model for this case) | 2.46e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-002 | fused_fsdpturbo | EP8 | passed | 1.62e+06 | N/A (no bandwidth model for this case) | 2.58e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-002 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-002 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-002 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-002 | mc2_fsdpturbo | EP8 | passed | 1.69e+06 | N/A (no bandwidth model for this case) | 2.69e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-002 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-002 | megamoe_fsdpturbo | EP8 | passed | 1.9e+06 | N/A (no bandwidth model for this case) | 3e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-002 | megamoe_td | EP8 | passed | 1.09e+06 | N/A (no bandwidth model for this case) | 1.73e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | moonep | EP8 | passed | 1.45e+06 | N/A (no bandwidth model for this case) | 2.31e+03 | - | passed | 50 | output_ready | - |
| MOE-002 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-002 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |

### 4.4 L4 (router, planner and training)

#### Latency

| Case | Operator | EP | Status | P50 ms | P95 ms | P99 ms | Rank min ms | Rank mean ms | Rank max ms | Rank avg P50 ms | CV | P95/P50 | Host issue ms | Host wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAYER-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | allgather_hccl | EP8 | passed | 29.5 | 30.1 | 32.1 | 29.5 | 29.5 | 29.5 | 29.5 | 0.0192 | 1.02 | 10.5 | 0.0532 |
| LAYER-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | alltoall_hccl | EP8 | passed | 14.5 | 15.2 | 17.8 | 14.3 | 14.4 | 14.5 | 14.4 | 0.0474 | 1.05 | 10.1 | 0.0809 |
| LAYER-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | allgather_hccl | EP8 | passed | 59.4 | 60.4 | 60.7 | 59.3 | 59.4 | 59.4 | 59.4 | 0.00674 | 1.02 | 52.8 | 0.0232 |
| LAYER-002 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | alltoall_hccl | EP8 | passed | 37.9 | 38.3 | 38.7 | 37.6 | 37.7 | 37.9 | 37.7 | 0.00561 | 1.01 | 31.1 | 0.0118 |
| LAYER-002 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-002 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAYER-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | allgather_hccl | EP8 | passed | 1.11e+06 | N/A (no bandwidth model for this case) | 880 | - | passed | 50 | output_ready | - |
| LAYER-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | alltoall_hccl | EP8 | passed | 2.26e+06 | N/A (no bandwidth model for this case) | 1.79e+03 | - | passed | 50 | output_ready | - |
| LAYER-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | allgather_hccl | EP8 | passed | 5.52e+05 | N/A (no bandwidth model for this case) | 1.31e+03 | - | passed | 50 | output_ready | - |
| LAYER-002 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | alltoall_hccl | EP8 | passed | 8.66e+05 | N/A (no bandwidth model for this case) | 2.06e+03 | - | passed | 50 | output_ready | - |
| LAYER-002 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-002 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |

## 5. Backend Comparison

The comparison rule is stated once, in `analysis/comparability.py`: two results are comparable only when case, benchmark level, operation, case parameters, device/NPU/CANN environment, topology, EP/TP size, model, per-rank workload, routing trace, timing boundary, dedup/load-balance state, **completion semantics** and the **numeric path** all match. Speedups are computed only inside such a group.

### Comparison groups

#### Group 1: `FUSE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_direct_lueelu=1, deepep_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_direct_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 83252a54d236 | 7.64 | 7.77 | 4289458.885180526 | N/A (no bandwidth model for this case) | 2.27e+03 | 50 | 3.37 | 0% | 0 | local_complete |
| deepep_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 25.8 | 28.5 | 1272475.494517187 | N/A (no bandwidth model for this case) | 672 | 50 | 1 | 237% | 18.1 | local_complete |

Spread between fastest and slowest backend: 3.37x. Backend IDs of this group: deepep_direct_lueelu, deepep_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 2: `FUSE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `remote_visible`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_hccl=1, alltoall_hccl=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoall_hccl | communication_plus_gmm | shared_gmm | operator_alltoall_hccl | - | 8.35 | 8.42 | 3923217.5747887297 | N/A (no bandwidth model for this case) | 2.07e+03 | 50 | 1.04 | 0% | 0 | remote_visible |
| allgather_hccl | communication_plus_gmm | shared_gmm | operator_allgather_hccl | - | 8.7 | 8.85 | 3764916.31799043 | N/A (no bandwidth model for this case) | 1.99e+03 | 50 | 1 | 4.2% | 0.351 | remote_visible |

Spread between fastest and slowest backend: 1.04x. Backend IDs of this group: allgather_hccl, alltoall_hccl.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 3: `FUSE-002` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend alltoallv_gmm_cann=1, ep_gmm_fused_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoallv_gmm_cann | native_fused | fused_native | operator_alltoallv_gmm_cann | 24ff84d3ab8c | 7.14 | 7.43 | 4590877.676114757 | N/A (no bandwidth model for this case) | 2.43e+03 | 50 | 1.15 | 0% | 0 | local_complete |
| ep_gmm_fused_lueelu | native_fused | fused_native | deep_ep_lueelu | 24ff84d3ab8c | 8.18 | 9.35 | 4004947.5181743074 | N/A (no bandwidth model for this case) | 2.12e+03 | 50 | 1 | 14.6% | 1.04 | local_complete |

Spread between fastest and slowest backend: 1.15x. Backend IDs of this group: alltoallv_gmm_cann, ep_gmm_fused_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 4: `FUSE-003` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_direct_lueelu=1, deepep_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 4.17 | 4.31 | 7866141.169003448 | N/A (no bandwidth model for this case) | 2.08e+03 | 50 | 1.02 | 0% | 0 | local_complete |
| deepep_direct_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 83252a54d236 | 4.24 | 4.29 | 7723338.184775115 | N/A (no bandwidth model for this case) | 2.04e+03 | 50 | 1 | 1.85% | 0.077 | local_complete |

Spread between fastest and slowest backend: 1.02x. Backend IDs of this group: deepep_direct_lueelu, deepep_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 5: `FUSE-003` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `remote_visible`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_hccl=1, alltoall_hccl=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoall_hccl | communication_plus_gmm | shared_gmm | operator_alltoall_hccl | - | 4.99 | 5.02 | 6569174.198189066 | N/A (no bandwidth model for this case) | 1.74e+03 | 50 | 3.96 | 0% | 0 | remote_visible |
| allgather_hccl | communication_plus_gmm | shared_gmm | operator_allgather_hccl | - | 19.8 | 20 | 1658797.234311994 | N/A (no bandwidth model for this case) | 438 | 50 | 1 | 296% | 14.8 | remote_visible |

Spread between fastest and slowest backend: 3.96x. Backend IDs of this group: allgather_hccl, alltoall_hccl.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 6: `FUSE-004` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend alltoallv_gmm_cann=1, ep_gmm_fused_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoallv_gmm_cann | native_fused | fused_native | operator_alltoallv_gmm_cann | 24ff84d3ab8c | 4.49 | 4.59 | 7295245.611759932 | N/A (no bandwidth model for this case) | 1.93e+03 | 50 | 1.02 | 0% | 0 | local_complete |
| ep_gmm_fused_lueelu | native_fused | fused_native | deep_ep_lueelu | 24ff84d3ab8c | 4.58 | 4.67 | 7149502.449786789 | N/A (no bandwidth model for this case) | 1.89e+03 | 50 | 1 | 2.04% | 0.0916 | local_complete |

Spread between fastest and slowest backend: 1.02x. Backend IDs of this group: alltoallv_gmm_cann, ep_gmm_fused_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 7: `FUSE-009` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend alltoallv_gmm_cann=1, ep_gmm_fused_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoallv_gmm_cann | native_fused | fused_native | operator_alltoallv_gmm_cann | 24ff84d3ab8c | 32.2 | 32.4 | 1018285.4615433704 | N/A (no bandwidth model for this case) | 1.61e+03 | 50 | 1.03 | 0% | 0 | local_complete |
| ep_gmm_fused_lueelu | native_fused | fused_native | deep_ep_lueelu | 24ff84d3ab8c | 33.2 | 33.6 | 987142.7429252912 | N/A (no bandwidth model for this case) | 1.57e+03 | 50 | 1 | 3.15% | 1.02 | local_complete |

Spread between fastest and slowest backend: 1.03x. Backend IDs of this group: alltoallv_gmm_cann, ep_gmm_fused_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 8: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_ascend=1, deepep_cann=1, deepep_sglang=1, moonep=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_cann | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 11.1 | 11.5 | 2963549.284381712 | N/A (no bandwidth model for this case) | 2.35e+03 | 50 | 2.87 | 0% | 0 | local_complete |
| deepep_sglang | communication_plus_gmm | shared_gmm | deep_ep_sglang | 24ff84d3ab8c | 12.9 | 13.4 | 2539983.146876959 | N/A (no bandwidth model for this case) | 2.01e+03 | 50 | 2.46 | 16.7% | 1.84 | local_complete |
| moonep | communication_plus_gmm | shared_gmm | moonep_npu | 24ff84d3ab8c | 31.2 | 31.5 | 1050073.185947939 | N/A (no bandwidth model for this case) | 832 | 50 | 1.02 | 182% | 20.1 | local_complete |
| deepep_ascend | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 31.7 | 34.2 | 1034284.5702310567 | N/A (no bandwidth model for this case) | 820 | 50 | 1 | 187% | 20.6 | local_complete |

Spread between fastest and slowest backend: 2.87x. Backend IDs of this group: deepep_ascend, deepep_cann, deepep_sglang, moonep.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 9: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `remote_visible`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_hccl=1, alltoall_hccl=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoall_hccl | communication_plus_gmm | shared_gmm | operator_alltoall_hccl | - | 13.9 | 14.7 | 2354871.2158244355 | N/A (no bandwidth model for this case) | 1.87e+03 | 50 | 2.08 | 0% | 0 | remote_visible |
| allgather_hccl | communication_plus_gmm | shared_gmm | operator_allgather_hccl | - | 29 | 29.1 | 1131432.2500039882 | N/A (no bandwidth model for this case) | 897 | 50 | 1 | 108% | 15 | remote_visible |

Spread between fastest and slowest backend: 2.08x. Backend IDs of this group: allgather_hccl, alltoall_hccl.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 10: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend alltoallv_gmm_cann=1, chunkmoe_fsdpturbo=1, domino_fsdpturbo=1, ep_gmm_fused_lueelu=1, fused_fsdpturbo=1, mc2_fsdpturbo=1, megamoe_fsdpturbo=1, megamoe_td=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| megamoe_fsdpturbo | native_fused | fused_native | operator_megamoe_fsdpturbo | 24ff84d3ab8c | 9.04 | 9.21 | 3624178.6067063897 | N/A (no bandwidth model for this case) | 2.87e+03 | 50 | 1.54 | 0% | 0 | local_complete |
| mc2_fsdpturbo | native_fused | fused_native | operator_mc2_fsdpturbo | 24ff84d3ab8c | 10.8 | 10.9 | 3032832.9994961782 | N/A (no bandwidth model for this case) | 2.4e+03 | 50 | 1.29 | 19.5% | 1.76 | local_complete |
| domino_fsdpturbo | native_fused | fused_native | operator_domino_fsdpturbo | 24ff84d3ab8c | 11 | 11.2 | 2965904.6774094426 | N/A (no bandwidth model for this case) | 2.35e+03 | 50 | 1.26 | 22.2% | 2.01 | local_complete |
| chunkmoe_fsdpturbo | native_fused | fused_native | operator_chunkmoe_fsdpturbo | 24ff84d3ab8c | 11.2 | 11.8 | 2913729.232854609 | N/A (no bandwidth model for this case) | 2.31e+03 | 50 | 1.24 | 24.4% | 2.2 | local_complete |
| alltoallv_gmm_cann | native_fused | fused_native | operator_alltoallv_gmm_cann | 24ff84d3ab8c | 11.4 | 12 | 2880351.9570689728 | N/A (no bandwidth model for this case) | 2.28e+03 | 50 | 1.22 | 25.8% | 2.33 | local_complete |
| fused_fsdpturbo | native_fused | fused_native | operator_fused_fsdpturbo | 24ff84d3ab8c | 12 | 12.3 | 2724042.816054079 | N/A (no bandwidth model for this case) | 2.16e+03 | 50 | 1.16 | 33% | 2.99 | local_complete |
| ep_gmm_fused_lueelu | native_fused | fused_native | deep_ep_lueelu | 24ff84d3ab8c | 12.3 | 12.4 | 2663238.89528415 | N/A (no bandwidth model for this case) | 2.11e+03 | 50 | 1.13 | 36.1% | 3.26 | local_complete |
| megamoe_td | native_fused | fused_native | operator_megamoe_td | 24ff84d3ab8c | 13.9 | 14.1 | 2352510.4189475877 | N/A (no bandwidth model for this case) | 1.86e+03 | 50 | 1 | 54.1% | 4.89 | local_complete |

Spread between fastest and slowest backend: 1.54x. Backend IDs of this group: alltoallv_gmm_cann, chunkmoe_fsdpturbo, domino_fsdpturbo, ep_gmm_fused_lueelu, fused_fsdpturbo, mc2_fsdpturbo, megamoe_fsdpturbo, megamoe_td.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 11: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_direct_lueelu=1, deepep_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_direct_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 83252a54d236 | 12.7 | 13.9 | 2576738.635088932 | N/A (no bandwidth model for this case) | 2.04e+03 | 50 | 2.45 | 0% | 0 | local_complete |
| deepep_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 31.2 | 33.5 | 1049788.2618916081 | N/A (no bandwidth model for this case) | 832 | 50 | 1 | 145% | 18.5 | local_complete |

Spread between fastest and slowest backend: 2.45x. Backend IDs of this group: deepep_direct_lueelu, deepep_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 12: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_fsdpturbo=1, allgather_megatron=1, alltoall_fsdpturbo=1, alltoall_megatron=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allgather_megatron | native_framework | native_experts | megatron_core | 24ff84d3ab8c | 12.9 | 13.5 | 2548944.153868856 | N/A (no bandwidth model for this case) | 2.02e+03 | 50 | 1.3 | 0% | 0 | local_complete |
| alltoall_megatron | native_framework | native_experts | megatron_core | 24ff84d3ab8c | 12.9 | 13.6 | 2538047.279030988 | N/A (no bandwidth model for this case) | 2.01e+03 | 50 | 1.29 | 0.429% | 0.0552 | local_complete |
| alltoall_fsdpturbo | native_framework | native_experts | operator_alltoall_fsdpturbo | 24ff84d3ab8c | 13.8 | 14.1 | 2379823.644813064 | N/A (no bandwidth model for this case) | 1.89e+03 | 50 | 1.21 | 7.11% | 0.914 | local_complete |
| allgather_fsdpturbo | native_framework | native_experts | operator_allgather_fsdpturbo | 24ff84d3ab8c | 16.7 | 17.2 | 1962890.7735867072 | N/A (no bandwidth model for this case) | 1.56e+03 | 50 | 1 | 29.9% | 3.84 | local_complete |

Spread between fastest and slowest backend: 1.3x. Backend IDs of this group: allgather_fsdpturbo, allgather_megatron, alltoall_fsdpturbo, alltoall_megatron.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 13: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend megamoe_cann=1, megamoe_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| megamoe_cann [mxfp8] | native_fused | fused_native | operator_megamoe_cann | 68a67e130417 | 6.49 | 6.7 | 5049357.126908398 | N/A (no bandwidth model for this case) | 4e+03 | 50 | 1.07 | 0% | 0 | local_complete |
| megamoe_lueelu [mxfp8] | native_fused | fused_native | deep_ep_lueelu | 24ff84d3ab8c | 6.92 | 7.25 | 4737537.830688251 | N/A (no bandwidth model for this case) | 3.76e+03 | 50 | 1 | 6.58% | 0.427 | local_complete |

Spread between fastest and slowest backend: 1.07x. Backend IDs of this group: megamoe_cann, megamoe_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 14: `MOE-002` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend alltoallv_gmm_cann=1, chunkmoe_fsdpturbo=1, domino_fsdpturbo=1, ep_gmm_fused_lueelu=1, fused_fsdpturbo=1, mc2_fsdpturbo=1, megamoe_fsdpturbo=1, megamoe_td=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| megamoe_fsdpturbo | native_fused | fused_native | operator_megamoe_fsdpturbo | 24ff84d3ab8c | 17.3 | 17.7 | 1895056.2298426537 | N/A (no bandwidth model for this case) | 3e+03 | 50 | 1.74 | 0% | 0 | local_complete |
| mc2_fsdpturbo | native_fused | fused_native | operator_mc2_fsdpturbo | 24ff84d3ab8c | 19.3 | 19.7 | 1694763.4251350875 | N/A (no bandwidth model for this case) | 2.69e+03 | 50 | 1.56 | 11.8% | 2.04 | local_complete |
| fused_fsdpturbo | native_fused | fused_native | operator_fused_fsdpturbo | 24ff84d3ab8c | 20.2 | 20.2 | 1624683.487802962 | N/A (no bandwidth model for this case) | 2.58e+03 | 50 | 1.49 | 16.6% | 2.88 | local_complete |
| alltoallv_gmm_cann | native_fused | fused_native | operator_alltoallv_gmm_cann | 24ff84d3ab8c | 21 | 21.1 | 1559412.5571829416 | N/A (no bandwidth model for this case) | 2.47e+03 | 50 | 1.43 | 21.5% | 3.72 | local_complete |
| ep_gmm_fused_lueelu | native_fused | fused_native | deep_ep_lueelu | 24ff84d3ab8c | 21.2 | 21.3 | 1548789.8094470506 | N/A (no bandwidth model for this case) | 2.46e+03 | 50 | 1.42 | 22.4% | 3.87 | local_complete |
| domino_fsdpturbo | native_fused | fused_native | operator_domino_fsdpturbo | 24ff84d3ab8c | 23.1 | 23.3 | 1416838.696386467 | N/A (no bandwidth model for this case) | 2.25e+03 | 50 | 1.3 | 33.8% | 5.84 | local_complete |
| chunkmoe_fsdpturbo | native_fused | fused_native | operator_chunkmoe_fsdpturbo | 24ff84d3ab8c | 23.1 | 23.3 | 1416014.3146740058 | N/A (no bandwidth model for this case) | 2.25e+03 | 50 | 1.3 | 33.8% | 5.85 | local_complete |
| megamoe_td | native_fused | fused_native | operator_megamoe_td | 24ff84d3ab8c | 30.1 | 33.2 | 1089121.2119983346 | N/A (no bandwidth model for this case) | 1.73e+03 | 50 | 1 | 74% | 12.8 | local_complete |

Spread between fastest and slowest backend: 1.74x. Backend IDs of this group: alltoallv_gmm_cann, chunkmoe_fsdpturbo, domino_fsdpturbo, ep_gmm_fused_lueelu, fused_fsdpturbo, mc2_fsdpturbo, megamoe_fsdpturbo, megamoe_td.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 15: `MOE-002` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_direct_lueelu=1, deepep_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_direct_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 83252a54d236 | 21.2 | 21.2 | 1548734.90836573 | N/A (no bandwidth model for this case) | 2.46e+03 | 50 | 1.82 | 0% | 0 | local_complete |
| deepep_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 38.5 | 41.8 | 850813.7724233101 | N/A (no bandwidth model for this case) | 1.35e+03 | 50 | 1 | 82% | 17.4 | local_complete |

Spread between fastest and slowest backend: 1.82x. Backend IDs of this group: deepep_direct_lueelu, deepep_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 16: `MOE-002` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `remote_visible`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_hccl=1, alltoall_hccl=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoall_hccl | communication_plus_gmm | shared_gmm | operator_alltoall_hccl | - | 23.2 | 23.3 | 1409849.4471133926 | N/A (no bandwidth model for this case) | 2.24e+03 | 50 | 1.26 | 0% | 0 | remote_visible |
| allgather_hccl | communication_plus_gmm | shared_gmm | operator_allgather_hccl | - | 29.3 | 29.6 | 1116579.401529388 | N/A (no bandwidth model for this case) | 1.77e+03 | 50 | 1 | 26.3% | 6.1 | remote_visible |

Spread between fastest and slowest backend: 1.26x. Backend IDs of this group: allgather_hccl, alltoall_hccl.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 17: `MOE-002` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_ascend=1, deepep_cann=1, deepep_sglang=1, moonep=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_cann | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 20.3 | 20.5 | 1611055.1976429862 | N/A (no bandwidth model for this case) | 2.55e+03 | 50 | 1.89 | 0% | 0 | local_complete |
| deepep_sglang | communication_plus_gmm | shared_gmm | deep_ep_sglang | 24ff84d3ab8c | 21.4 | 21.9 | 1527694.082430257 | N/A (no bandwidth model for this case) | 2.42e+03 | 50 | 1.79 | 5.46% | 1.11 | local_complete |
| moonep | communication_plus_gmm | shared_gmm | moonep_npu | 24ff84d3ab8c | 22.5 | 22.8 | 1454560.1757688245 | N/A (no bandwidth model for this case) | 2.31e+03 | 50 | 1.71 | 10.8% | 2.19 | local_complete |
| deepep_ascend | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 38.5 | 41.1 | 851991.1920522387 | N/A (no bandwidth model for this case) | 1.35e+03 | 50 | 1 | 89.1% | 18.1 | local_complete |

Spread between fastest and slowest backend: 1.89x. Backend IDs of this group: deepep_ascend, deepep_cann, deepep_sglang, moonep.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 18: `MOE-002` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `1e80968e4ba5e25243e5221a2af45fbd2f5ccc91e6c7e1f199b0220ab89611b6`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_fsdpturbo=1, allgather_megatron=1, alltoall_fsdpturbo=1, alltoall_megatron=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoall_megatron | native_framework | native_experts | megatron_core | 24ff84d3ab8c | 21.8 | 22.8 | 1501874.363772781 | N/A (no bandwidth model for this case) | 2.38e+03 | 50 | 1.11 | 0% | 0 | local_complete |
| allgather_megatron | native_framework | native_experts | megatron_core | 24ff84d3ab8c | 22.1 | 22.7 | 1485055.238068046 | N/A (no bandwidth model for this case) | 2.35e+03 | 50 | 1.1 | 1.13% | 0.247 | local_complete |
| alltoall_fsdpturbo | native_framework | native_experts | operator_alltoall_fsdpturbo | 24ff84d3ab8c | 23.6 | 23.6 | 1390706.5424152762 | N/A (no bandwidth model for this case) | 2.2e+03 | 50 | 1.03 | 7.99% | 1.74 | local_complete |
| allgather_fsdpturbo | native_framework | native_experts | operator_allgather_fsdpturbo | 24ff84d3ab8c | 24.2 | 24.4 | 1352749.66143072 | N/A (no bandwidth model for this case) | 2.14e+03 | 50 | 1 | 11% | 2.41 | local_complete |

Spread between fastest and slowest backend: 1.11x. Backend IDs of this group: allgather_fsdpturbo, allgather_megatron, alltoall_fsdpturbo, alltoall_megatron.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 19: `LAYER-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `b3afe4a9c1fef61e2b03262487045b7b0efb4b6a10f10f06eee0fdc0e873447e`; completion `remote_visible`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_hccl=1, alltoall_hccl=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoall_hccl | communication_plus_gmm | shared_gmm | operator_alltoall_hccl | - | 14.5 | 15.2 | 2261470.3643032205 | N/A (no bandwidth model for this case) | 1.79e+03 | 50 | 2.04 | 0% | 0 | remote_visible |
| allgather_hccl | communication_plus_gmm | shared_gmm | operator_allgather_hccl | - | 29.5 | 30.1 | 1110126.981614606 | N/A (no bandwidth model for this case) | 880 | 50 | 1 | 104% | 15 | remote_visible |

Spread between fastest and slowest backend: 2.04x. Backend IDs of this group: allgather_hccl, alltoall_hccl.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 20: `LAYER-002` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `balanced`; seed 42; routing trace `b3afe4a9c1fef61e2b03262487045b7b0efb4b6a10f10f06eee0fdc0e873447e`; completion `remote_visible`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_hccl=1, alltoall_hccl=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoall_hccl | communication_plus_gmm | shared_gmm | operator_alltoall_hccl | - | 37.9 | 38.3 | 865558.6962405912 | N/A (no bandwidth model for this case) | 2.06e+03 | 50 | 1.57 | 0% | 0 | remote_visible |
| allgather_hccl | communication_plus_gmm | shared_gmm | operator_allgather_hccl | - | 59.4 | 60.4 | 551742.1277045781 | N/A (no bandwidth model for this case) | 1.31e+03 | 50 | 1 | 56.9% | 21.5 | remote_visible |

Spread between fastest and slowest backend: 1.57x. Backend IDs of this group: allgather_hccl, alltoall_hccl.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

### Non-strict cross-numeric-path comparisons

The groups below put **different numeric paths** side by side. They are marked `strict: false`: the numbers were not measured under the same arithmetic, so this is not a same-condition comparison and no speedup is claimed from it.

| Case | Level | Numeric paths | Backends | Non-strict reason |
| --- | --- | --- | --- | --- |
| MOE-001 | L3 | mxfp8, mxfp8_mxfp4, undeclared | alltoallv_gmm_cann, chunkmoe_fsdpturbo, domino_fsdpturbo, ep_gmm_fused_lueelu, fused_fsdpturbo, mc2_fsdpturbo, megamoe_cann, megamoe_deepgemm_ascend, megamoe_fsdpturbo, megamoe_lueelu, megamoe_td | cross-numeric-path comparison: numeric path undeclared vs mxfp8; not a same-condition comparison |

### Single measurements

| Case | Variant | EP | Timing | Backend | P50 ms | Throughput tok/s | Payload GB/s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FUSE-001 | default | EP8 | output_ready | deepep_ascend | 24.8 | 1.32e+06 | - | Single Measurement |
| FUSE-003 | default | EP8 | output_ready | deepep_ascend | 4.13 | 7.93e+06 | - | Single Measurement |
| FUSE-005 | chunks_2 | EP8 | output_ready | chunkmoe_fsdpturbo | 11.2 | 2.92e+06 | - | Single Measurement |
| FUSE-005 | chunks_4 | EP8 | output_ready | chunkmoe_fsdpturbo | 11.5 | 2.84e+06 | - | Single Measurement |
| FUSE-005 | chunks_8 | EP8 | output_ready | chunkmoe_fsdpturbo | 12.3 | 2.66e+06 | - | Single Measurement |
| FUSE-006 | tile_128_256_256 | EP8 | output_ready | ep_gmm_fused_lueelu | 7.67 | 4.27e+06 | - | Single Measurement |
| FUSE-006 | tile_256_128_256 | EP8 | output_ready | ep_gmm_fused_lueelu | 7.57 | 4.33e+06 | - | Single Measurement |
| FUSE-006 | tile_256_256_256 | EP8 | output_ready | ep_gmm_fused_lueelu | 6.82 | 4.8e+06 | - | Single Measurement |
| FUSE-007 | copy_cores_1 | EP8 | output_ready | ep_gmm_fused_lueelu | 7.68 | 4.26e+06 | - | Single Measurement |
| FUSE-007 | copy_cores_2 | EP8 | output_ready | ep_gmm_fused_lueelu | 7.54 | 4.34e+06 | - | Single Measurement |
| FUSE-007 | copy_cores_4 | EP8 | output_ready | ep_gmm_fused_lueelu | 7.59 | 4.32e+06 | - | Single Measurement |
| FUSE-007 | copy_cores_8 | EP8 | output_ready | ep_gmm_fused_lueelu | 7.6 | 4.31e+06 | - | Single Measurement |
| FUSE-008 | default | EP8 | output_ready | alltoallv_quant_gmm_cann [mxfp8] | 3.95 | 8.3e+06 | - | Single Measurement |
| MOE-001 | default | EP8 | output_ready | allgather_overlap_mindspeed | 13.1 | 2.5e+06 | - | Single Measurement |
| MOE-001 | default | EP8 | output_ready | megamoe_deepgemm_ascend [mxfp8_mxfp4] | 4.2 | 7.81e+06 | - | Single Measurement |

A `Single Measurement` is the measured value of that configuration. It is not evidence of a performance advantage over any other backend.

### Repeat measurements of one backend

_No backend was measured more than once._

## 6. EP Scalability

### Why EP Scalability Cannot Be Analysed

#### Status

Not Available

#### Current Findings

This run measured EP8, so it supports no scalability conclusion.

#### Why Analysis Is Unavailable

- Only the following EP size produced results: EP8 (declared: EP8).
- A scaling trend needs at least two EP sizes with valid measurements.

#### Required Conditions

- Run at least two EP sizes from the same plan point (for example `--plan configs/benchmark_plan.yaml` at EP8 and EP64).
- Select a suite that declares `scaling: {mode: strong|weak, ...}` so the workload is normalised instead of changing unbounded with the EP size.
- Keep the timing boundary, dtype and model shape identical across the series.

#### Available Alternative Evidence

- Single-EP measurements are in section 4 and section 5.

#### Conclusion

No strong-scaling or weak-scaling statement is made: the data can describe a measurement point, not a trend.

## 7. Communication and Compute Overlap

Profiler evidence and latency-derived fusion gains are reported separately. `internal_overlap_ratio` stays `-` unless instrumentation measures it; the visible overlap is an interval intersection on the parsed device timeline, which is evidence only when the profiler actually recorded concurrent streams.

### Unified overlap metrics

_No task measured a serial/overlap phase pair or a parsed profiler timeline, so no overlap metric is reported here._

`Saved` = T_serial - T_overlap, kept raw (a negative saving means the fused run was slower). `Hiding ratio` = saved / T_comm x 100. `Efficiency` = saved / min(T_comm, T_compute) x 100. `Exposed comm` = max(0, T_comm - saved). `Speedup` = T_serial / T_overlap. A saving above `min(T_comm, T_compute)` is kept and marked `anomaly`; a non-positive saving is `no_overlap`, with the ratio reported as computed.

### Not measurable

| Status | Applicable | Tasks | Reason | Examples |
| --- | --- | --- | --- | --- |
| not_exposed | yes | 25 | the operator's overlap is only observable on a device timeline, and this task carries no parsed profiler artifact, so the interval intersection cannot be computed | FUSE-002-b918505d5b671634, FUSE-002-f71b62ec07f47691, FUSE-004-0151364fd84c2f3e (+22 more) |
| not_measured | no | 18 | the operator declares no communication/compute overlap capability (implementation.overlap.capability is false), so there is nothing to measure | FUSE-001-a2cf4cc2e4c2dbbf, FUSE-003-0d42ff6b60fa268a, MOE-001-161740c7f955a246 (+15 more) |
| not_measured | yes | 32 | the operator declares a communication/compute overlap capability, but this task measured neither a serial/overlap pair nor a parsed profiler timeline | FUSE-001-275c38a348695c32, FUSE-001-aaf7e4cc539be7d1, FUSE-001-b7e2fbc989170a57 (+29 more) |

`not_measured` means the capability exists but nothing in this run measured it; `not_exposed` means fused execution exists but no timeline can be observed; `unsupported` means the dependency or hardware cannot measure it. A case with no overlap capability at all is listed with `Applicable: no`. Neither a withheld status nor `Applicable: no` is a zero, and neither is a failed attempt.

### Profiler evidence

#### Why Device-Level Overlap Is Not Reported

##### Status

Not Available

##### Current Findings

No profiler artifact was collected or parsed, so no claim is made about device-level communication/compute overlap.

##### Why Analysis Is Unavailable

- No successful profiling artifact was parsed for this run.
- Profiling was enabled in the task configuration and the `profile` stage did not produce a parsable artifact.

##### Required Conditions

- Enable profiling in the configuration (`benchmark.profiling.enabled: true`).
- Execute `python run_benchmark.py profile --run-id <RUN_ID> --cases <CASES>` after a passing measurement exists.
- Make sure the collected trace can be parsed (`kernel_details.csv` or the supported export formats).

##### Available Alternative Evidence

- No serial/fused pair was measured either.
- 75 task(s) carry measured P50/P95 latencies; they describe duration, not concurrency.

##### Conclusion

The report cannot state that communication and compute overlap in this run. A fused-latency gain, where present, is reported separately and is not the same quantity.

### Serial vs fused benchmark

_No serial/fused pair was measured under the same conditions, so no fusion gain is reported._

## 8. Load Balance and Planner

### Expert and rank distribution

| Case | Backend | EP | Source | Expert max/mean | Rank max/mean | Rank TX max/mean | Rank RX max/mean | Cross-server routes | Local route ratio | Rank dedup opportunity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FUSE-001 | deepep_direct_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-001 | deepep_ascend | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-001 | allgather_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-001 | alltoall_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-001 | deepep_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-002 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-002 | alltoallv_gmm_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-003 | deepep_ascend | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-003 | deepep_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-003 | alltoall_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-003 | allgather_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-003 | deepep_direct_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-004 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-004 | alltoallv_gmm_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-005 | chunkmoe_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-005 | chunkmoe_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-005 | chunkmoe_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-006 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-006 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-006 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-007 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-007 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-007 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-007 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-008 | alltoallv_quant_gmm_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-009 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| FUSE-009 | alltoallv_gmm_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| LAYER-001 | allgather_hccl | EP8 | routing_trace | 1.02 | 1.01 | 1 | 1.01 | 0% | 12.5% | - |
| LAYER-001 | alltoall_hccl | EP8 | routing_trace | 1.02 | 1.01 | 1 | 1.01 | 0% | 12.5% | - |
| LAYER-002 | allgather_hccl | EP8 | routing_trace | 1.02 | 1.01 | 1 | 1.01 | 0% | 12.5% | - |
| LAYER-002 | alltoall_hccl | EP8 | routing_trace | 1.02 | 1.01 | 1 | 1.01 | 0% | 12.5% | - |
| MOE-001 | megamoe_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | allgather_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | moonep | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | deepep_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | fused_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | deepep_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | alltoall_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | alltoallv_gmm_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | deepep_sglang | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | deepep_direct_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | mc2_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | chunkmoe_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | domino_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | megamoe_td | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | allgather_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | megamoe_deepgemm_ascend | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | alltoall_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | alltoall_megatron | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | allgather_overlap_mindspeed | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | megamoe_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | allgather_megatron | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | megamoe_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | deepep_ascend | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | deepep_sglang | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | deepep_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | allgather_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | deepep_ascend | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | deepep_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | allgather_megatron | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | deepep_direct_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | allgather_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | alltoallv_gmm_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | alltoall_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | alltoall_megatron | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | moonep | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | mc2_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | fused_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | domino_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | megamoe_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | megamoe_td | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | alltoall_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-002 | chunkmoe_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |

> **Synthetic workload**: routing strategies balanced generate a balanced/controlled synthetic routing trace. These numbers describe the load balance reachable under that synthetic distribution and do **not** represent a real production traffic mix.

`Expert max/mean` and `Rank max/mean` are `max * count / sum` over the routing trace; the source-to-destination traffic matrix is in `load_balance_analysis.md` and in the `.png` chart for each trace.

### Dedup

#### Why No Dedup Result Is Reported

##### Status

Not Available

##### Current Findings

No rank-dedup or server-dedup comparison exists in this run.

##### Why Analysis Is Unavailable

- No dedup case (COMM-010, LAYER-005, LAYER-006) produced a passing result with a non-`none` dedup mode.
- A dedup comparison needs two modes of the *same* case at the same EP size: `rank` vs `server`, or `fixed_owner` vs the native mode.

##### Required Conditions

- Set `dedup.mode` to `rank` and to `server` in two configurations of the same dedup case, or use `configs/dedup.yaml`.
- Run both so the routing trace matches (same seed, same placement).

##### Available Alternative Evidence

- Section 8.1 reports the rank-dedup opportunity derived from the routing trace where a trace exists.

##### Conclusion

No dedup benefit is claimed; the payload saving of a dedup mode was not measured in this run.

### Planner and training stages

_No planner stage measurement exists: no result carries `planned_expert_copies` or the per-stage planner latencies._

_No fresh/cached plan pair exists, so no cached-plan benefit is reported._

## 9. Routing Imbalance, Stragglers and Combined Long Tail

# Routing Imbalance, Stragglers and Combined Long Tail: unavailable

## Status

Not Available

## Current Findings

This run produced no routing-target or straggler point, so there is no long-tail measurement to analyse.

## Why Analysis Is Unavailable

- the plan did not include the `routing_imbalance`, `straggler` or `long_tail` suite, or those points did not run

## Required Conditions

- plan at least one of those suites and let its points execute

## Available Alternative Evidence

- No alternative evidence exists in this run.

## Conclusion

no slowdown, retention or amplification number can be claimed for this run.

## 9. Failures and Limitations

565 task(s) did not produce a passing measurement (565 with a result record, 0 planned but missing). A `Missing` row has the planned request from the manifest and no result at all.

### Summary by category

| Category | Tasks |
| --- | --- |
| Unsupported | 565 |

### Task detail

| Task ID | Case | Level | EP | Backend | Category | Parameters | Status | Error reason | Log path |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `FUSE-001-93810d4ea2ef395a` | FUSE-001 | L2 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-aaa36f0dff8920f3` | FUSE-001 | L2 | EP8 | allgather_megatron | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-07c72e5edec73575` | FUSE-001 | L2 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-7062590c621a8ef9` | FUSE-001 | L2 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-2dba79afe933e74e` | FUSE-001 | L2 | EP8 | alltoall_megatron | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-280f3b40e1d4d353` | FUSE-001 | L2 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-1216bbc88f366cf7` | FUSE-001 | L2 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-3bfc15081e185fff` | FUSE-001 | L2 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-d14e478335984f1d` | FUSE-001 | L2 | EP8 | deepep_cann | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `FUSE-001-1cd0e67f6c3df9f1` | FUSE-001 | L2 | EP8 | deepep_sglang | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `FUSE-001-b146fecc53617f2f` | FUSE-001 | L2 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-3cd92626a35c68e5` | FUSE-001 | L2 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-5ea825e411883995` | FUSE-001 | L2 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 256 | - |
| `FUSE-001-a331b3f879370d06` | FUSE-001 | L2 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-4ea2c93b49121f12` | FUSE-001 | L2 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-001-88b2d2496c5170dc` | FUSE-001 | L2 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-001-83537f3b7873097d` | FUSE-001 | L2 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-001-dea1d2526f7ff7cf` | FUSE-001 | L2 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-001-f0029c9f9cdb8564` | FUSE-001 | L2 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-2f9415d84f0cf095` | FUSE-001 | L2 | EP8 | megamoe_cann | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-3aa97962af20d6fc` | FUSE-001 | L2 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-db8811758f8a5257` | FUSE-001 | L2 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-f2a4f1408d836b7e` | FUSE-001 | L2 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-7e5674af3444480b` | FUSE-001 | L2 | EP8 | megamoe_td | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-58c67b51ac92f6cc` | FUSE-001 | L2 | EP8 | moonep | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `FUSE-001-027db788084d8605` | FUSE-001 | L2 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-001-247ba5ed45c45b99` | FUSE-001 | L2 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires dispatch | - |
| `FUSE-002-e2681e2390d376f9` | FUSE-002 | L2 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-6ab64931ecefde6d` | FUSE-002 | L2 | EP8 | allgather_hccl | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-fb586991c07bb174` | FUSE-002 | L2 | EP8 | allgather_megatron | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-a2e8c8f3a6b65800` | FUSE-002 | L2 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-9bda3ed3c47d7528` | FUSE-002 | L2 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-1c6d8626d96e57e2` | FUSE-002 | L2 | EP8 | alltoall_hccl | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-b810f82e2ae6b77d` | FUSE-002 | L2 | EP8 | alltoall_megatron | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-1392c3fd87dd5c29` | FUSE-002 | L2 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-0e6fd5a1dc40edd5` | FUSE-002 | L2 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-90ecf9a0615452f8` | FUSE-002 | L2 | EP8 | deepep_ascend | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-6d018fa44f72d076` | FUSE-002 | L2 | EP8 | deepep_cann | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-b2117b184fcc981e` | FUSE-002 | L2 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-154ccb1746de6cb7` | FUSE-002 | L2 | EP8 | deepep_lueelu | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-ed4a2bd6f2feb210` | FUSE-002 | L2 | EP8 | deepep_sglang | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-5219b8469a40f432` | FUSE-002 | L2 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-0fabd3805b2ace36` | FUSE-002 | L2 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 256 | - |
| `FUSE-002-18fef74cd049ce56` | FUSE-002 | L2 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-ff3ede615caf8898` | FUSE-002 | L2 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-002-425022db2da51e0f` | FUSE-002 | L2 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-002-6ffb1e5eae41cca9` | FUSE-002 | L2 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-002-1eefaa3209b98ba6` | FUSE-002 | L2 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-002-1ee255b3d21f28a1` | FUSE-002 | L2 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-b9102fb18572ee45` | FUSE-002 | L2 | EP8 | megamoe_cann | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-33f39dce8cbbe89d` | FUSE-002 | L2 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-157d3d176a06fa6a` | FUSE-002 | L2 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-bcf2cf3bf1f3c6a8` | FUSE-002 | L2 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-f0f95aab35c658b7` | FUSE-002 | L2 | EP8 | megamoe_td | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-8a2aa5b9ba9878bc` | FUSE-002 | L2 | EP8 | moonep | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-4d8b7fced5e268b7` | FUSE-002 | L2 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-002-f8c3aeafc06ebb43` | FUSE-002 | L2 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires dispatch_gmm | - |
| `FUSE-003-ce91221439fa00e3` | FUSE-003 | L2 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-65d7009c9703f0a3` | FUSE-003 | L2 | EP8 | allgather_megatron | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-ae362fbda4b4a214` | FUSE-003 | L2 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-73d2237baa0d4624` | FUSE-003 | L2 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-79959fb292b25003` | FUSE-003 | L2 | EP8 | alltoall_megatron | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-1743414600373bca` | FUSE-003 | L2 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-bde009367e61abab` | FUSE-003 | L2 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-e9de0665c9d52a01` | FUSE-003 | L2 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-6daa90d61c23bc96` | FUSE-003 | L2 | EP8 | deepep_cann | operator | variant=default | not_implemented | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. | - |
| `FUSE-003-79ef12f334dcf24e` | FUSE-003 | L2 | EP8 | deepep_sglang | operator | variant=default | not_implemented | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. | - |
| `FUSE-003-ebc73cdebc90c9dc` | FUSE-003 | L2 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-46bb93d6b1d3aa21` | FUSE-003 | L2 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-bbce827d0663bd9e` | FUSE-003 | L2 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 256 | - |
| `FUSE-003-0b534e85ebf9d32f` | FUSE-003 | L2 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-fa5e3f541de4f38d` | FUSE-003 | L2 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-003-9a834679aa1a7c3d` | FUSE-003 | L2 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-003-115543bc2a6f8b24` | FUSE-003 | L2 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-003-80567caab4fb7de1` | FUSE-003 | L2 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-003-6ea5f6a90f5578b0` | FUSE-003 | L2 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-a1ef3c99dd87d61e` | FUSE-003 | L2 | EP8 | megamoe_cann | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-ae70463ece093890` | FUSE-003 | L2 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-116172d4a6252c13` | FUSE-003 | L2 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-2ad79c87eee94904` | FUSE-003 | L2 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-b4a27a939135d207` | FUSE-003 | L2 | EP8 | megamoe_td | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-c58689be552e3ab1` | FUSE-003 | L2 | EP8 | moonep | operator | variant=default | not_implemented | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. | - |
| `FUSE-003-7611701b2b624733` | FUSE-003 | L2 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-003-e38a74083a915ded` | FUSE-003 | L2 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `FUSE-004-8c786f6137a5ec20` | FUSE-004 | L2 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-36c689a933b6dd4f` | FUSE-004 | L2 | EP8 | allgather_hccl | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-9aadba4ed9dbb74a` | FUSE-004 | L2 | EP8 | allgather_megatron | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-252df0ba4cf2ce83` | FUSE-004 | L2 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-5bcdf68bbcb3f8b1` | FUSE-004 | L2 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-42ac95e201a0d695` | FUSE-004 | L2 | EP8 | alltoall_hccl | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-b288a7b411c4cd68` | FUSE-004 | L2 | EP8 | alltoall_megatron | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-e0b2858052ab0a26` | FUSE-004 | L2 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-97da54f33218d4eb` | FUSE-004 | L2 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-8645330c765e84f7` | FUSE-004 | L2 | EP8 | deepep_ascend | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-702b24f827525d13` | FUSE-004 | L2 | EP8 | deepep_cann | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-78031b668add8a2a` | FUSE-004 | L2 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-66d428b2de044e4c` | FUSE-004 | L2 | EP8 | deepep_lueelu | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-c14df5e80acdab0a` | FUSE-004 | L2 | EP8 | deepep_sglang | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-b0a4b908d391252a` | FUSE-004 | L2 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-e56f19ff183a5c0a` | FUSE-004 | L2 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 256 | - |
| `FUSE-004-7b1fb120ad0711a0` | FUSE-004 | L2 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-990806754df44fe9` | FUSE-004 | L2 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-004-220a5e1553b51088` | FUSE-004 | L2 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-004-25a6ee3176a63710` | FUSE-004 | L2 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-004-cc734df6bf76a6bb` | FUSE-004 | L2 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-004-9ddaf362db6396c4` | FUSE-004 | L2 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-b75917d94c5db5ba` | FUSE-004 | L2 | EP8 | megamoe_cann | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-85d7f5cdfaf3858b` | FUSE-004 | L2 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-930b6a5a21a63fbb` | FUSE-004 | L2 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-0833986035be1338` | FUSE-004 | L2 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-18cc6647d1afa603` | FUSE-004 | L2 | EP8 | megamoe_td | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-0a7bd0a50fb12996` | FUSE-004 | L2 | EP8 | moonep | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-20ef8eaee57ef799` | FUSE-004 | L2 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-004-33d09a2d791c46c0` | FUSE-004 | L2 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires gmm_combine | - |
| `FUSE-005-5086e42ea3b41635` | FUSE-005 | L2 | EP8 | allgather_fsdpturbo | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-691a4fb094d8cbd8` | FUSE-005 | L2 | EP8 | allgather_fsdpturbo | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-b1f632ae49c65efe` | FUSE-005 | L2 | EP8 | allgather_fsdpturbo | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-009a377990e5d336` | FUSE-005 | L2 | EP8 | allgather_hccl | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-363e330dfda9014e` | FUSE-005 | L2 | EP8 | allgather_hccl | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-7c7a78f802b7a6ae` | FUSE-005 | L2 | EP8 | allgather_hccl | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-2ee57ca0dae99185` | FUSE-005 | L2 | EP8 | allgather_megatron | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-36e2654c44647375` | FUSE-005 | L2 | EP8 | allgather_megatron | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-ee3b5f517f053b39` | FUSE-005 | L2 | EP8 | allgather_megatron | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-980dc8bbc734141f` | FUSE-005 | L2 | EP8 | allgather_overlap_mindspeed | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-a28bfc0ff6790fb8` | FUSE-005 | L2 | EP8 | allgather_overlap_mindspeed | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-fa6f160437854cea` | FUSE-005 | L2 | EP8 | allgather_overlap_mindspeed | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-2f83db8e4cd9c32c` | FUSE-005 | L2 | EP8 | alltoall_fsdpturbo | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-9b5628365ff39014` | FUSE-005 | L2 | EP8 | alltoall_fsdpturbo | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-add7f0c2685df798` | FUSE-005 | L2 | EP8 | alltoall_fsdpturbo | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-0084e1c405127eaf` | FUSE-005 | L2 | EP8 | alltoall_hccl | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-12db49a7ffd0a77c` | FUSE-005 | L2 | EP8 | alltoall_hccl | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-82adcd03a2484387` | FUSE-005 | L2 | EP8 | alltoall_hccl | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-199f23d12e10f6e6` | FUSE-005 | L2 | EP8 | alltoall_megatron | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-964a3a3f5889a0eb` | FUSE-005 | L2 | EP8 | alltoall_megatron | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-a38920e905f9c2ea` | FUSE-005 | L2 | EP8 | alltoall_megatron | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-a63d07c2e181681d` | FUSE-005 | L2 | EP8 | alltoallv_gmm_cann | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-ab7f739b8faad937` | FUSE-005 | L2 | EP8 | alltoallv_gmm_cann | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-f594035926ac5dd0` | FUSE-005 | L2 | EP8 | alltoallv_gmm_cann | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-1122934de28bee98` | FUSE-005 | L2 | EP8 | alltoallv_quant_gmm_cann | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-34a966bc90c74152` | FUSE-005 | L2 | EP8 | alltoallv_quant_gmm_cann | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-d74440310b83aefb` | FUSE-005 | L2 | EP8 | alltoallv_quant_gmm_cann | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-249cc2607361cc39` | FUSE-005 | L2 | EP8 | deepep_ascend | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-6f657f333dee99c8` | FUSE-005 | L2 | EP8 | deepep_ascend | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-ca7e8f7944b9a7a1` | FUSE-005 | L2 | EP8 | deepep_ascend | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-1717138144d73c12` | FUSE-005 | L2 | EP8 | deepep_cann | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-73f7b078665ca668` | FUSE-005 | L2 | EP8 | deepep_cann | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-f16999d4e10a9265` | FUSE-005 | L2 | EP8 | deepep_cann | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-1b5f271bf34659ff` | FUSE-005 | L2 | EP8 | deepep_direct_lueelu | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-883845ec9631ed1f` | FUSE-005 | L2 | EP8 | deepep_direct_lueelu | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-bb83ba57ef49c859` | FUSE-005 | L2 | EP8 | deepep_direct_lueelu | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-789ecfdd3047d576` | FUSE-005 | L2 | EP8 | deepep_lueelu | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-e74ea8e38fd69a56` | FUSE-005 | L2 | EP8 | deepep_lueelu | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-f8e09df133b6d8c9` | FUSE-005 | L2 | EP8 | deepep_lueelu | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-41c08939cf4a6f08` | FUSE-005 | L2 | EP8 | deepep_sglang | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-d09617ffa0b77b92` | FUSE-005 | L2 | EP8 | deepep_sglang | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-d5212a436b4d8dde` | FUSE-005 | L2 | EP8 | deepep_sglang | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-252b2d2ae782c5d5` | FUSE-005 | L2 | EP8 | domino_fsdpturbo | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-972d5a7741c0e10f` | FUSE-005 | L2 | EP8 | domino_fsdpturbo | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-f58c49c9e5a136c7` | FUSE-005 | L2 | EP8 | domino_fsdpturbo | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-aa56c0b6f3d40e79` | FUSE-005 | L2 | EP8 | ep_gmm_fused_lueelu | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-bdf11cb81fd6d814` | FUSE-005 | L2 | EP8 | ep_gmm_fused_lueelu | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-ebec3ecb9fba2eda` | FUSE-005 | L2 | EP8 | ep_gmm_fused_lueelu | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-20a21e99ccad61d9` | FUSE-005 | L2 | EP8 | fused_deep_moe_sglang | operator | variant=chunks_4 | unsupported | tokens per rank exceeds adapter capacity 256 | - |
| `FUSE-005-3a2762206d8c4925` | FUSE-005 | L2 | EP8 | fused_deep_moe_sglang | operator | variant=chunks_2 | unsupported | tokens per rank exceeds adapter capacity 256 | - |
| `FUSE-005-ed9161eb028da106` | FUSE-005 | L2 | EP8 | fused_deep_moe_sglang | operator | variant=chunks_8 | unsupported | tokens per rank exceeds adapter capacity 256 | - |
| `FUSE-005-043c9e60d1531b8b` | FUSE-005 | L2 | EP8 | fused_fsdpturbo | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-6e58be676dff5c2a` | FUSE-005 | L2 | EP8 | fused_fsdpturbo | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-f4cfaa09186f160e` | FUSE-005 | L2 | EP8 | fused_fsdpturbo | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-537332b686b3897b` | FUSE-005 | L2 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=chunks_4 | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-005-7ad2f9399b18dee3` | FUSE-005 | L2 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=chunks_8 | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-005-c8a207230f936111` | FUSE-005 | L2 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=chunks_2 | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-005-2aecea520d15a093` | FUSE-005 | L2 | EP8 | mc2_dispatch_cann | operator | variant=chunks_2 | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-005-49928b098788df8d` | FUSE-005 | L2 | EP8 | mc2_dispatch_cann | operator | variant=chunks_8 | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-005-dd614fc239495764` | FUSE-005 | L2 | EP8 | mc2_dispatch_cann | operator | variant=chunks_4 | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-005-a4ebf3b67b07d6db` | FUSE-005 | L2 | EP8 | mc2_dispatch_cann_v1 | operator | variant=chunks_8 | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-005-c31034122f1e5f57` | FUSE-005 | L2 | EP8 | mc2_dispatch_cann_v1 | operator | variant=chunks_4 | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-005-cb0ab7731fd0c9da` | FUSE-005 | L2 | EP8 | mc2_dispatch_cann_v1 | operator | variant=chunks_2 | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-005-14d71c02caf74ea8` | FUSE-005 | L2 | EP8 | mc2_dispatch_cann_v3 | operator | variant=chunks_2 | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-005-2113b5170caad9cc` | FUSE-005 | L2 | EP8 | mc2_dispatch_cann_v3 | operator | variant=chunks_4 | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-005-505ec3e544f5f27f` | FUSE-005 | L2 | EP8 | mc2_dispatch_cann_v3 | operator | variant=chunks_8 | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `FUSE-005-21d57654c37c428c` | FUSE-005 | L2 | EP8 | mc2_fsdpturbo | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-e25a604627f51bc3` | FUSE-005 | L2 | EP8 | mc2_fsdpturbo | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-e6d568eefb87dfe2` | FUSE-005 | L2 | EP8 | mc2_fsdpturbo | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-17e524a6d715e81a` | FUSE-005 | L2 | EP8 | megamoe_cann | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-93448b801a421a33` | FUSE-005 | L2 | EP8 | megamoe_cann | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-e563f4eaba32cbc7` | FUSE-005 | L2 | EP8 | megamoe_cann | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-16ef51a79e128ede` | FUSE-005 | L2 | EP8 | megamoe_deepgemm_ascend | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-1b30e725964a51b0` | FUSE-005 | L2 | EP8 | megamoe_deepgemm_ascend | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-1ca552af764f92cc` | FUSE-005 | L2 | EP8 | megamoe_deepgemm_ascend | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-1d5fd746806334af` | FUSE-005 | L2 | EP8 | megamoe_fsdpturbo | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-4f66a2cc5325af90` | FUSE-005 | L2 | EP8 | megamoe_fsdpturbo | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-b71c60016c9ea059` | FUSE-005 | L2 | EP8 | megamoe_fsdpturbo | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-6769f9dd3d6929b1` | FUSE-005 | L2 | EP8 | megamoe_lueelu | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-9127d57030b714cc` | FUSE-005 | L2 | EP8 | megamoe_lueelu | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-c2fe837db0789fb2` | FUSE-005 | L2 | EP8 | megamoe_lueelu | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-a4d9c9de3d7be5b7` | FUSE-005 | L2 | EP8 | megamoe_td | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-c601f07356960ec0` | FUSE-005 | L2 | EP8 | megamoe_td | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-ccb08bd91e8e8fc1` | FUSE-005 | L2 | EP8 | megamoe_td | operator | variant=chunks_4 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-710384688ba44d62` | FUSE-005 | L2 | EP8 | moonep | operator | variant=chunks_2 | unsupported | operation requires chunk_pipeline | - |
| `FUSE-005-b292581381645693` | FUSE-005 | L2 | EP8 | moonep | operator | variant=chunks_8 | unsupported | operation requires chunk_pipeline | - |

_200 of 565 task(s) are shown; the complete list is in `failure_summary.md`._

`Parameters` is the planned request (`case_parameters`), so an unsupported or missing task still states which variant, mechanism, message size or peer count was asked for. `-` means the value was not recorded; it is never a zero.

## 10. Evidence and Raw Data

### 10.1 Run-level artifacts

| Artifact | Location |
| --- | --- |
| Run manifest | [manifest.json](../manifest.json) |
| Environment and versions | [environment.json](../environment.json) |
| Plan matrix metadata | [matrix.json](../matrix.json) |
| Topology | [topology.json](../topology.json) |
| Resolved configuration | [resolved_config.yaml](../resolved_config.yaml) |
| Capability matrix | capabilities.json (not written by this run) |
| Per-EP completion summary | [ep_summary.json](../ep_summary.json) |
| Analysis results | [analysis/results.json](../analysis/results.json) |

### 10.2 Per-task raw data

| Case | Task | Raw files |
| --- | --- | --- |
| FUSE-001 | `FUSE-001-027db788084d8605` | [metrics.json](../operators/moonep_dynamic_planner/FUSE-001-027db788084d8605/metrics.json), [correctness.json](../operators/moonep_dynamic_planner/FUSE-001-027db788084d8605/correctness.json), [status.json](../operators/moonep_dynamic_planner/FUSE-001-027db788084d8605/status.json), [config.yaml](../operators/moonep_dynamic_planner/FUSE-001-027db788084d8605/config.yaml), [samples.jsonl](../operators/moonep_dynamic_planner/FUSE-001-027db788084d8605/samples.jsonl) |
| FUSE-001 | `FUSE-001-07c72e5edec73575` | [metrics.json](../operators/allgather_overlap_mindspeed/FUSE-001-07c72e5edec73575/metrics.json), [correctness.json](../operators/allgather_overlap_mindspeed/FUSE-001-07c72e5edec73575/correctness.json), [status.json](../operators/allgather_overlap_mindspeed/FUSE-001-07c72e5edec73575/status.json), [config.yaml](../operators/allgather_overlap_mindspeed/FUSE-001-07c72e5edec73575/config.yaml), [samples.jsonl](../operators/allgather_overlap_mindspeed/FUSE-001-07c72e5edec73575/samples.jsonl) |
| FUSE-001 | `FUSE-001-1216bbc88f366cf7` | [metrics.json](../operators/alltoallv_quant_gmm_cann/FUSE-001-1216bbc88f366cf7/metrics.json), [correctness.json](../operators/alltoallv_quant_gmm_cann/FUSE-001-1216bbc88f366cf7/correctness.json), [status.json](../operators/alltoallv_quant_gmm_cann/FUSE-001-1216bbc88f366cf7/status.json), [config.yaml](../operators/alltoallv_quant_gmm_cann/FUSE-001-1216bbc88f366cf7/config.yaml), [samples.jsonl](../operators/alltoallv_quant_gmm_cann/FUSE-001-1216bbc88f366cf7/samples.jsonl) |
| FUSE-001 | `FUSE-001-1cd0e67f6c3df9f1` | [metrics.json](../operators/deepep_sglang/FUSE-001-1cd0e67f6c3df9f1/metrics.json), [correctness.json](../operators/deepep_sglang/FUSE-001-1cd0e67f6c3df9f1/correctness.json), [status.json](../operators/deepep_sglang/FUSE-001-1cd0e67f6c3df9f1/status.json), [config.yaml](../operators/deepep_sglang/FUSE-001-1cd0e67f6c3df9f1/config.yaml), [samples.jsonl](../operators/deepep_sglang/FUSE-001-1cd0e67f6c3df9f1/samples.jsonl) |
| FUSE-001 | `FUSE-001-247ba5ed45c45b99` | [metrics.json](../operators/moonep_server_dedup/FUSE-001-247ba5ed45c45b99/metrics.json), [correctness.json](../operators/moonep_server_dedup/FUSE-001-247ba5ed45c45b99/correctness.json), [status.json](../operators/moonep_server_dedup/FUSE-001-247ba5ed45c45b99/status.json), [config.yaml](../operators/moonep_server_dedup/FUSE-001-247ba5ed45c45b99/config.yaml), [samples.jsonl](../operators/moonep_server_dedup/FUSE-001-247ba5ed45c45b99/samples.jsonl) |

Layout: `operators/<backend>/<task_id>/` (or `baseline_results/...` for an L0 task). `metrics.json` is the complete result record; `samples.jsonl` is one line per iteration per rank; `routing_trace.json` is the routing summary the byte model used.

### 10.3 L0 evidence

_No L0 evidence file was written (this run has no L0 result to report)._

### 10.4 Profiler artifacts

_No profiler artifact was recorded for this run._

### 10.5 Logs

Controller and worker logs are under `../logs/`.

| Task | Log files |
| --- | --- |
| `FUSE-001-275c38a348695c32` | logs/FUSE-001-275c38a348695c32/a5a53b6aac6946438685a716ae8b6879/node-0.log |
| `FUSE-001-a2cf4cc2e4c2dbbf` | logs/FUSE-001-a2cf4cc2e4c2dbbf/d726c381c69d449b9ed85620184e05a7/node-0.log |
| `FUSE-001-aaf7e4cc539be7d1` | logs/FUSE-001-aaf7e4cc539be7d1/b0d1f1d0728a4190a43ac3ebd880e24e/node-0.log |
| `FUSE-001-b7e2fbc989170a57` | logs/FUSE-001-b7e2fbc989170a57/b0e1688c353d45fc8dc88451192d29c2/node-0.log |
| `FUSE-001-fdbd6da35ba39f31` | logs/FUSE-001-fdbd6da35ba39f31/fca52437b9bb43e1a6d6ab2175a8097e/node-0.log |
| `FUSE-002-b918505d5b671634` | logs/FUSE-002-b918505d5b671634/4964b46959414ad6acf7cca56e1f60b1/node-0.log |
| `FUSE-002-f71b62ec07f47691` | logs/FUSE-002-f71b62ec07f47691/ed3b98d7c6b7487eae05c30d05eeb687/node-0.log |
| `FUSE-003-0d42ff6b60fa268a` | logs/FUSE-003-0d42ff6b60fa268a/c0de2f469bb24068b6fdc793276a9b93/node-0.log |
| `FUSE-003-77714747712a8743` | logs/FUSE-003-77714747712a8743/2d3c8ef876c545a4b03a8a797ecef809/node-0.log |
| `FUSE-003-a89ec3bb437edaa6` | logs/FUSE-003-a89ec3bb437edaa6/c82e53e61cb84bf6b7b50a60c0cd6887/node-0.log |
| `FUSE-003-d243af2d3ce4b690` | logs/FUSE-003-d243af2d3ce4b690/827cd5c7f396464693916afa6d99ff28/node-0.log |
| `FUSE-003-ea60b1f596fbc7fe` | logs/FUSE-003-ea60b1f596fbc7fe/17a21d0a3e86418e88cbc6b235c566b5/node-0.log |
| `FUSE-004-0151364fd84c2f3e` | logs/FUSE-004-0151364fd84c2f3e/89f35cc3fa374285ba8eda48ab4120a1/node-0.log |
| `FUSE-004-4b7552c19d3b5d5b` | logs/FUSE-004-4b7552c19d3b5d5b/a22c8c6daef142409d323e943d7753d5/node-0.log |
| `FUSE-005-1745ba448b55b6a3` | logs/FUSE-005-1745ba448b55b6a3/105a460817d44afa850ba35bc4775123/node-0.log |
| `FUSE-005-50f5b2a366522337` | logs/FUSE-005-50f5b2a366522337/71edc8f4b8034f81baa94c4e18e61a34/node-0.log |
| `FUSE-005-d0e66aa4a61be4bd` | logs/FUSE-005-d0e66aa4a61be4bd/6cf310de14654127b0e78b20e8c2350f/node-0.log |
| `FUSE-006-0c072dac28d80555` | logs/FUSE-006-0c072dac28d80555/1ac746bc3dfd4aae99e8643d69468b06/node-0.log |
| `FUSE-006-314bf54823dc14fa` | logs/FUSE-006-314bf54823dc14fa/168b71ef572048febe83528c0abbe881/node-0.log |
| `FUSE-006-4f014233bba49016` | logs/FUSE-006-4f014233bba49016/dea93eeb5d074f8fb7308781858981c4/node-0.log |

### 10.6 Charts

15 chart(s) generated, 3 skipped.

| Chart | File |
| --- | --- |
| latency-FUSE-001-0fe26edd6e | [latency-FUSE-001-0fe26edd6e](charts/latency-FUSE-001-0fe26edd6e.png) |
| latency-FUSE-001-5e026d22e4 | [latency-FUSE-001-5e026d22e4](charts/latency-FUSE-001-5e026d22e4.png) |
| latency-FUSE-002-4617be6c09 | [latency-FUSE-002-4617be6c09](charts/latency-FUSE-002-4617be6c09.png) |
| latency-FUSE-003-039975b78a | [latency-FUSE-003-039975b78a](charts/latency-FUSE-003-039975b78a.png) |
| latency-FUSE-003-b09e04de02 | [latency-FUSE-003-b09e04de02](charts/latency-FUSE-003-b09e04de02.png) |
| latency-FUSE-004-f9d62d76e0 | [latency-FUSE-004-f9d62d76e0](charts/latency-FUSE-004-f9d62d76e0.png) |
| pareto-0ae235d303 | [pareto-0ae235d303](charts/pareto-0ae235d303.png) |
| pareto-2b8ddfc476 | [pareto-2b8ddfc476](charts/pareto-2b8ddfc476.png) |
| expert-load-FUSE-001-275c38a348695c32 | [expert-load-FUSE-001-275c38a348695c32](charts/expert-load-FUSE-001-275c38a348695c32.png) |
| rank-load-FUSE-001-275c38a348695c32 | [rank-load-FUSE-001-275c38a348695c32](charts/rank-load-FUSE-001-275c38a348695c32.png) |
| traffic-FUSE-001-275c38a348695c32 | [traffic-FUSE-001-275c38a348695c32](charts/traffic-FUSE-001-275c38a348695c32.png) |
| expert-load-LAYER-001-c920ba85762aed95 | [expert-load-LAYER-001-c920ba85762aed95](charts/expert-load-LAYER-001-c920ba85762aed95.png) |
| rank-load-LAYER-001-c920ba85762aed95 | [rank-load-LAYER-001-c920ba85762aed95](charts/rank-load-LAYER-001-c920ba85762aed95.png) |
| traffic-LAYER-001-c920ba85762aed95 | [traffic-LAYER-001-c920ba85762aed95](charts/traffic-LAYER-001-c920ba85762aed95.png) |
| peak-allocator | [peak-allocator](charts/peak-allocator.png) |

Charts that were not generated, with the reason:

- `ep-scaling`: no case has two EP sizes with compatible conditions
- `fusion-speedup`: no serial/fused pair was measured under the same conditions
- `device-idle`: no parsed profiler artifact contains a device idle ratio

### 10.7 Generated reports

| Report | File |
| --- | --- |
| Case coverage matrix | [coverage_matrix.md](coverage_matrix.md) |
| Operator coverage | [operator_coverage.md](operator_coverage.md) |
| Case x operator x variant coverage | [variant_coverage.md](variant_coverage.md) |
| EP size comparison | [ep_size_comparison.md](ep_size_comparison.md) |
| L0 scale-out | [l0_scaleout.md](l0_scaleout.md) |
| Operator Comparison | [operator_comparison.md](operator_comparison.md) |
| Bandwidth Analysis | [bandwidth_analysis.md](bandwidth_analysis.md) |
| Overlap Analysis | [overlap_analysis.md](overlap_analysis.md) |
| Scalability Analysis | [scalability_analysis.md](scalability_analysis.md) |
| Load Balance Analysis | [load_balance_analysis.md](load_balance_analysis.md) |
| Planner Training | [planner_training.md](planner_training.md) |
| Dedup Comparison | [dedup_comparison.md](dedup_comparison.md) |
| Failure Summary | [failure_summary.md](failure_summary.md) |

The report layer only reads these files. No report step rewrites `metrics.json`, `samples.jsonl` or any profiler artifact, so the raw measurement is always the authority over the Markdown.

## 11. Recommendations and Next Steps

### 11.1 EP sizes to add

- **Add a second EP size to enable any scalability analysis.** — basis: section 6 states the same: a trend needs two EP sizes.

### 11.2 Backend comparisons to add

- **Measure a second backend on FUSE-001, FUSE-003, FUSE-005, FUSE-006, FUSE-007, FUSE-008, MOE-001 so the single measurement becomes a comparison.** — basis: section 5.2 lists 15 group(s) with one backend only.

### 11.3 Missing profiler data

- **The profile stage ran but no artifact could be parsed; check the trace export format and the profiler output path.** — basis: section 7 reports no profiler evidence.

### 11.4 Performance anomalies to investigate

- **Investigate the tail latency of 1 task(s); the highest P95/P50 is 1.23.** — basis: section 0.5 and the latency tables in section 4.
