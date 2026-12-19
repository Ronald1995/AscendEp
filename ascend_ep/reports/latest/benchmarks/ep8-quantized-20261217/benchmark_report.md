# EP benchmark report — run `ep8-quantized-20261217`

This is the main analysis report of one benchmark run. It is meant to be read on its own: it states the test scope, the task outcomes, the hardware baseline, the operator performance, the comparison and scaling verdicts, the failures and the evidence files. Specialty reports hold the detailed tables.

- Device: Ascend NPU
- EP size(s): EP8 · planned tasks: 96 · result records: 96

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
| Planned tasks | 96 |
| Result records | 96 |
| CANN | 9.2.1 |
| Git commit | 7da02109f6f4441dfb5824feab1e6db1d77b8df0 |

### 0.2 Task outcomes

| Status category | Tasks | Share of planned |
| --- | --- | --- |
| Passed | 29 | 30.2% |
| Unverified | 0 | 0% |
| Failed | 1 | 1.04% |
| Unsupported | 66 | 68.8% |
| Dependency Missing | 0 | 0% |
| Environment Unavailable | 0 | 0% |
| Source Unavailable | 0 | 0% |
| Not Run | 0 | 0% |
| Not Applicable | 0 | 0% |
| Blocked Topology | 0 | 0% |
| Missing | 0 | 0% |

_29 of 96 planned tasks produced a measurement; 1 failed, 66 unsupported, 0 blocked by a missing dependency or environment, 0 were never run and 0 have no result record at all._

### 0.3 Correctness

| Item | Value |
| --- | --- |
| Tasks that ran | 30 |
| Correctness checked | 29 |
| Correctness passed | 29 |
| Correctness pass rate | 100% |

### 0.4 Main performance findings

- COMM-009 · variant `default` · EP8 · output_ready timing: mc2_dispatch_cann_v3 measured 0.459 ms P50 against mc2_dispatch_cann 1.15 ms (2.52x spread) under identical conditions.
- MOE-006 · variant `default` · EP8 · output_ready timing: deepep_direct_lueelu measured 2.82 ms P50 against deepep_lueelu 20.1 ms (7.14x spread) under identical conditions.
- MOE-006 · variant `default` · EP8 · output_ready timing: deepep_cann measured 1.78 ms P50 against deepep_ascend 20.1 ms (11.3x spread) under identical conditions.
- MOE-006 · variant `default` · EP8 · output_ready timing: megamoe_fsdpturbo measured 0.982 ms P50 against megamoe_td 4.05 ms (4.12x spread) under identical conditions.
- MOE-006 · variant `default` · EP8 · output_ready timing: allgather_fsdpturbo measured 1.69 ms P50 against alltoall_megatron 2.71 ms (1.6x spread) under identical conditions.
- MOE-006 · variant `default` · EP8 · output_ready timing: megamoe_cann measured 0.448 ms P50 against megamoe_lueelu 0.539 ms (1.2x spread) under identical conditions.
- 7 group(s) satisfy the comparison rule and are ranked in section 5.
- 2 group(s) contain a single measurement. A single measurement is reported as a measured value, never as a performance advantage.
- No scalability conclusion is possible: the run measured EP size EP8 only, and a scaling trend needs at least two EP sizes with the same case, backend, variant, model, workload semantics and timing boundary.
- L0 hardware baseline: no L0 task produced a result, so no hardware capability is claimed in this report.
- Communication/compute overlap is not verified: no parsed profiler artifact exists, so the report makes no device-level overlap claim.
- Highest measured throughput: 2.29e+06 source tokens/s on MOE-006 (megamoe_cann, EP8) — a single-point measurement of this configuration.

### 0.5 Current performance bottlenecks

- Tail latency: MOE-006/fused_fsdpturbo has P95/P50 = 1.76 on 50 iteration(s). With few iterations a P95/P99 is a weak estimate and is reported as such, not as a reliable tail SLO.
- Rank imbalance: COMM-009/mc2_dispatch_cann_v3 has a coefficient of variation of 0.368 across rank maxima, so the slowest rank gates the step.
- Host submission overhead: on MOE-006/deepep_lueelu the host issue time is 99.7% of the measured P50. Host issue and host wait are reported separately; their sum is not device execution time.

### 0.6 Capabilities this run did not verify

- L0 (hardware baseline): no task passed, so this level has no verified performance result.
- L4 (router, planner and training): no task passed, so this level has no verified performance result.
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
| L1 (communication operators) | 2 | 0 | 0 | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 32 |
| L2 (communication / compute fusion) | 1 | 0 | 0 | 31 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 32 |
| L3 (full MoE execution) | 26 | 0 | 1 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 32 |

### 2.3 EP size coverage

| EP size | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EP8 | 29 | 0 | 1 | 66 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 96 |

### 2.4 Backend coverage

| Backend | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allgather_fsdpturbo | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| allgather_hccl | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| allgather_megatron | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| allgather_overlap_mindspeed | 0 | 0 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| alltoall_fsdpturbo | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| alltoall_hccl | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| alltoall_megatron | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| alltoallv_gmm_cann | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| alltoallv_quant_gmm_cann | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| chunkmoe_fsdpturbo | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| deepep_ascend | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| deepep_cann | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| deepep_direct_lueelu | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| deepep_lueelu | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| deepep_sglang | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| domino_fsdpturbo | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| ep_gmm_fused_lueelu | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| fused_deep_moe_sglang | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| fused_fsdpturbo | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| mc2_combine_add_rmsnorm_cann | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| mc2_dispatch_cann | 2 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| mc2_dispatch_cann_v1 | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| mc2_dispatch_cann_v3 | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| mc2_fsdpturbo | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| megamoe_cann | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| megamoe_deepgemm_ascend | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| megamoe_fsdpturbo | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| megamoe_lueelu | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| megamoe_td | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| moonep | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| moonep_dynamic_planner | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| moonep_server_dedup | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |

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
| COMM-009 | L1 | operator | passed |
| COMM-010 | L1 | operator | out_of_scope |
| COMM-011 | L1 | operator | out_of_scope |
| COMM-012 | L1 | operator | out_of_scope |
| EXEC-001 | L0 | execution | out_of_scope |
| EXEC-002 | L0 | execution | out_of_scope |
| EXEC-003 | L0 | execution | out_of_scope |
| EXEC-004 | L0 | execution | out_of_scope |
| EXEC-005 | L0 | execution | out_of_scope |
| EXEC-006 | L0 | execution | out_of_scope |
| FUSE-001 | L2 | operator | out_of_scope |
| FUSE-002 | L2 | operator | out_of_scope |
| FUSE-003 | L2 | operator | out_of_scope |
| FUSE-004 | L2 | operator | out_of_scope |
| FUSE-005 | L2 | operator | out_of_scope |
| FUSE-006 | L2 | operator | out_of_scope |
| FUSE-007 | L2 | operator | out_of_scope |
| FUSE-008 | L2 | operator | passed |
| FUSE-009 | L2 | operator | out_of_scope |
| HW-001 | L0 | collective | out_of_scope |
| HW-002 | L0 | collective | out_of_scope |
| HW-003 | L0 | collective | out_of_scope |
| HW-004 | L0 | collective | out_of_scope |
| HW-005 | L0 | collective | out_of_scope |
| HW-006 | L0 | collective | out_of_scope |
| HW-010 | L0 | compute | out_of_scope |
| HW-011 | L0 | compute | out_of_scope |
| LAYER-001 | L4 | operator | out_of_scope |
| LAYER-002 | L4 | operator | out_of_scope |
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
| MOE-001 | L3 | operator | out_of_scope |
| MOE-002 | L3 | operator | out_of_scope |
| MOE-003 | L3 | operator | out_of_scope |
| MOE-004 | L3 | operator | out_of_scope |
| MOE-005 | L3 | operator | out_of_scope |
| MOE-006 | L3 | operator | runtime_failed |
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
| COMM-009 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | not_implemented | unsupported | unsupported | not_implemented | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | not_implemented | unsupported | unsupported |
| FUSE-008 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| MOE-006 | passed | passed | passed | runtime_failed | passed | passed | passed | passed | unsupported | passed | passed | passed | passed | passed | passed | passed | passed | passed | passed | unsupported | passed | passed | unsupported | passed | passed | passed | passed | passed | passed | passed | unsupported | unsupported |

A cell is the worst status of that case/backend pair across EP sizes; the EP list is shown when more than one EP size contributed.

### 2.7 Variant coverage

| Item | Count |
| --- | --- |
| Planned task variants | 96 |
| Result records | 96 |
| Matched variants | 96 |
| Missing variants | 0 |
| Measured variants | 29 |

| Level | Variants | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 (communication operators) | 32 | 2 | 0 | 0 | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| L2 (communication / compute fusion) | 32 | 1 | 0 | 0 | 31 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| L3 (full MoE execution) | 32 | 26 | 0 | 1 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### 2.8 Coverage metrics

| Metric | Value | Counts | What it means |
| --- | --- | --- | --- |
| Planning | 100.0% | 96 / 96 planned | the matrix contains the requirement |
| Execution | 31.2% | 30 / 96 applicable | the run reached it (`not_applicable` leaves the denominator) |
| Correctness | 96.7% | 29 / 30 executed | the measurement passed its checks |
| Verified performance | 30.2% | 29 / 96 applicable | the mechanism was proven, not a fallback or `unverified` |


Status breakdown: `passed`=29, `failed`=1, `not_run`=66

### 2.9 Capability gaps

| Status | Points | Examples | Reason |
| --- | --- | --- | --- |
| `not_implemented` | 3 | COMM-009/deepep_cann, COMM-009/deepep_sglang, COMM-009/moonep | Native dispatch exists. Standalone layout validation is pending. |
| `unsupported` | 20 | COMM-009/allgather_fsdpturbo, COMM-009/allgather_megatron, COMM-009/allgather_overlap_mindspeed, COMM-009/alltoall_fsdpturbo ... | operation requires dispatch, quantized_dispatch |
| `unsupported` | 4 | MOE-006/alltoallv_quant_gmm_cann, MOE-006/mc2_combine_add_rmsnorm_cann, MOE-006/moonep_dynamic_planner, MOE-006/moonep_server_dedup | operation requires moe_forward |
| `unsupported` | 1 | MOE-006/mc2_dispatch_cann_v3 | operation requires moe_forward, which mc2_dispatch_cann_v3 does not implement on Ascend950 (moe_forward declared for Ascend910_93) |
| `unsupported` | 7 | COMM-009/allgather_hccl, COMM-009/alltoall_hccl, COMM-009/deepep_ascend, COMM-009/deepep_direct_lueelu ... | operation requires quantized_dispatch |
| `unsupported` | 31 | FUSE-008/allgather_fsdpturbo, FUSE-008/allgather_hccl, FUSE-008/allgather_megatron, FUSE-008/allgather_overlap_mindspeed ... | operation requires quantized_fusion |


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

#### Latency

| Case | Operator | EP | Status | P50 ms | P95 ms | P99 ms | Rank min ms | Rank mean ms | Rank max ms | Rank avg P50 ms | CV | P95/P50 | Host issue ms | Host wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COMM-009 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | deepep_cann | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | deepep_sglang | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | mc2_dispatch_cann | EP8 | passed | 1.15 | 1.18 | 1.64 | 1.13 | 1.15 | 1.15 | 1.15 | 0.11 | 1.02 | 1.12 | 0.00764 |
| COMM-009 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | mc2_dispatch_cann_v3 | EP8 | passed | 0.459 | 0.504 | 1.14 | 0.407 | 0.436 | 0.459 | 0.436 | 0.368 | 1.1 | 0.423 | 0.01 |
| COMM-009 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | moonep | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-009 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COMM-009 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | deepep_cann | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | deepep_sglang | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | mc2_dispatch_cann | EP8 | passed | 8.87e+05 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-009 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | mc2_dispatch_cann_v3 | EP8 | passed | 2.23e+06 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-009 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | moonep | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-009 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |

### 4.2 L2 (communication / compute fusion)

#### Latency

| Case | Operator | EP | Status | P50 ms | P95 ms | P99 ms | Rank min ms | Rank mean ms | Rank max ms | Rank avg P50 ms | CV | P95/P50 | Host issue ms | Host wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FUSE-008 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | alltoallv_quant_gmm_cann | EP8 | passed | 1.36 | 1.46 | 1.78 | 1.33 | 1.34 | 1.36 | 1.34 | 0.0633 | 1.08 | 0.637 | 0.0023 |
| FUSE-008 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| FUSE-008 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FUSE-008 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | alltoallv_quant_gmm_cann | EP8 | passed | 7.55e+05 | N/A (no bandwidth model for this case) | 399 | - | passed | 50 | output_ready | - |
| FUSE-008 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| FUSE-008 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |

### 4.3 L3 (full MoE execution)

#### Latency

| Case | Operator | EP | Status | P50 ms | P95 ms | P99 ms | Rank min ms | Rank mean ms | Rank max ms | Rank avg P50 ms | CV | P95/P50 | Host issue ms | Host wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MOE-006 | allgather_fsdpturbo | EP8 | passed | 1.69 | 1.76 | 2.33 | 1.67 | 1.68 | 1.69 | 1.68 | 0.0895 | 1.04 | 1.47 | 0.00267 |
| MOE-006 | allgather_hccl | EP8 | passed | 4.01 | 5.27 | 5.98 | 3.98 | 4 | 4.01 | 4 | 0.118 | 1.32 | 3.51 | 0.00221 |
| MOE-006 | allgather_megatron | EP8 | passed | 2.31 | 3.04 | 4.03 | 2.29 | 2.3 | 2.31 | 2.3 | 0.164 | 1.32 | 2.17 | 0.0032 |
| MOE-006 | allgather_overlap_mindspeed | EP8 | runtime_failed | - | - | - | - | - | - | - | - | - | - | - |
| MOE-006 | alltoall_fsdpturbo | EP8 | passed | 2.02 | 2.24 | 4.27 | 1.87 | 1.94 | 2.02 | 1.94 | 0.232 | 1.11 | 1.99 | 0.00292 |
| MOE-006 | alltoall_hccl | EP8 | passed | 2.79 | 2.93 | 3.56 | 2.77 | 2.78 | 2.79 | 2.78 | 0.0654 | 1.05 | 2.69 | 0.00262 |
| MOE-006 | alltoall_megatron | EP8 | passed | 2.71 | 3.05 | 3.66 | 2.63 | 2.67 | 2.71 | 2.67 | 0.0746 | 1.13 | 2.66 | 0.00362 |
| MOE-006 | alltoallv_gmm_cann | EP8 | passed | 2.17 | 2.2 | 2.23 | 2.08 | 2.13 | 2.17 | 2.13 | 0.0159 | 1.02 | 0.937 | 0.00257 |
| MOE-006 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-006 | chunkmoe_fsdpturbo | EP8 | passed | 1.89 | 1.96 | 2.94 | 1.85 | 1.87 | 1.89 | 1.87 | 0.11 | 1.03 | 1.85 | 0.00204 |
| MOE-006 | deepep_ascend | EP8 | passed | 20.1 | 23.4 | 24.9 | 19.8 | 19.9 | 20.1 | 19.9 | 0.0676 | 1.16 | 19.9 | 0.0099 |
| MOE-006 | deepep_cann | EP8 | passed | 1.78 | 2.1 | 3.65 | 1.73 | 1.75 | 1.78 | 1.75 | 0.201 | 1.18 | 1.74 | 0.00199 |
| MOE-006 | deepep_direct_lueelu | EP8 | passed | 2.82 | 2.91 | 3.02 | 2.54 | 2.67 | 2.82 | 2.67 | 0.0202 | 1.03 | 2.69 | 0.0109 |
| MOE-006 | deepep_lueelu | EP8 | passed | 20.1 | 23.1 | 23.5 | 20 | 20 | 20.1 | 20 | 0.0627 | 1.15 | 20.1 | 0.00758 |
| MOE-006 | deepep_sglang | EP8 | passed | 2 | 2.3 | 2.81 | 1.98 | 1.99 | 2 | 1.99 | 0.0877 | 1.15 | 1.9 | 0.00171 |
| MOE-006 | domino_fsdpturbo | EP8 | passed | 2.37 | 3.44 | 6.09 | 2.32 | 2.33 | 2.37 | 2.33 | 0.306 | 1.45 | 2.33 | 0.00241 |
| MOE-006 | ep_gmm_fused_lueelu | EP8 | passed | 2.29 | 2.48 | 4.03 | 2.22 | 2.26 | 2.29 | 2.26 | 0.167 | 1.08 | 0.974 | 0.00224 |
| MOE-006 | fused_deep_moe_sglang | EP8 | passed | 0.481 | 0.509 | 0.579 | 0.454 | 0.473 | 0.481 | 0.473 | 0.0444 | 1.06 | 0.132 | 0.00133 |
| MOE-006 | fused_fsdpturbo | EP8 | passed | 1.31 | 2.29 | 2.7 | 1.26 | 1.27 | 1.31 | 1.27 | 0.238 | 1.76 | 1.25 | 0.00254 |
| MOE-006 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-006 | mc2_dispatch_cann | EP8 | passed | 3.25 | 3.38 | 3.6 | 3.22 | 3.23 | 3.25 | 3.23 | 0.027 | 1.04 | 3.22 | 0.00178 |
| MOE-006 | mc2_dispatch_cann_v1 | EP8 | passed | 1.84 | 2.01 | 2.77 | 1.81 | 1.83 | 1.84 | 1.83 | 0.118 | 1.09 | 1.75 | 0.0018 |
| MOE-006 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-006 | mc2_fsdpturbo | EP8 | passed | 2.12 | 2.17 | 2.4 | 2.03 | 2.07 | 2.12 | 2.07 | 0.0387 | 1.03 | 0.902 | 0.00194 |
| MOE-006 | megamoe_cann | EP8 | passed | 0.448 | 0.46 | 0.468 | 0.438 | 0.443 | 0.448 | 0.443 | 0.0146 | 1.03 | 0.178 | 0.0013 |
| MOE-006 | megamoe_deepgemm_ascend | EP8 | passed | 0.454 | 0.476 | 0.481 | 0.428 | 0.443 | 0.454 | 0.443 | 0.0242 | 1.05 | 0.233 | 0.00152 |
| MOE-006 | megamoe_fsdpturbo | EP8 | passed | 0.982 | 1.03 | 1.04 | 0.953 | 0.975 | 0.982 | 0.975 | 0.0223 | 1.04 | 0.538 | 0.00178 |
| MOE-006 | megamoe_lueelu | EP8 | passed | 0.539 | 0.571 | 0.64 | 0.514 | 0.526 | 0.539 | 0.526 | 0.0458 | 1.06 | 0.31 | 0.0175 |
| MOE-006 | megamoe_td | EP8 | passed | 4.05 | 4.14 | 4.2 | 3.97 | 4.01 | 4.05 | 4.01 | 0.0162 | 1.02 | 2.82 | 0.00198 |
| MOE-006 | moonep | EP8 | passed | 2.87 | 3.27 | 3.62 | 2.85 | 2.86 | 2.87 | 2.86 | 0.0601 | 1.14 | 2.82 | 0.00193 |
| MOE-006 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-006 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MOE-006 | allgather_fsdpturbo | EP8 | passed | 6.04e+05 | N/A (no bandwidth model for this case) | 479 | - | passed | 50 | output_ready | - |
| MOE-006 | allgather_hccl | EP8 | passed | 2.56e+05 | N/A (no bandwidth model for this case) | 203 | - | passed | 50 | output_ready | - |
| MOE-006 | allgather_megatron | EP8 | passed | 4.44e+05 | N/A (no bandwidth model for this case) | 352 | - | passed | 50 | output_ready | - |
| MOE-006 | allgather_overlap_mindspeed | EP8 | runtime_failed | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-006 | alltoall_fsdpturbo | EP8 | passed | 5.06e+05 | N/A (no bandwidth model for this case) | 401 | - | passed | 50 | output_ready | - |
| MOE-006 | alltoall_hccl | EP8 | passed | 3.67e+05 | N/A (no bandwidth model for this case) | 291 | - | passed | 50 | output_ready | - |
| MOE-006 | alltoall_megatron | EP8 | passed | 3.78e+05 | N/A (no bandwidth model for this case) | 299 | - | passed | 50 | output_ready | - |
| MOE-006 | alltoallv_gmm_cann | EP8 | passed | 4.73e+05 | N/A (no bandwidth model for this case) | 375 | - | passed | 50 | output_ready | - |
| MOE-006 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-006 | chunkmoe_fsdpturbo | EP8 | passed | 5.41e+05 | N/A (no bandwidth model for this case) | 429 | - | passed | 50 | output_ready | - |
| MOE-006 | deepep_ascend | EP8 | passed | 5.11e+04 | N/A (no bandwidth model for this case) | 40.5 | - | passed | 50 | output_ready | - |
| MOE-006 | deepep_cann | EP8 | passed | 5.76e+05 | N/A (no bandwidth model for this case) | 456 | - | passed | 50 | output_ready | - |
| MOE-006 | deepep_direct_lueelu | EP8 | passed | 3.63e+05 | N/A (no bandwidth model for this case) | 288 | - | passed | 50 | output_ready | - |
| MOE-006 | deepep_lueelu | EP8 | passed | 5.09e+04 | N/A (no bandwidth model for this case) | 40.4 | - | passed | 50 | output_ready | - |
| MOE-006 | deepep_sglang | EP8 | passed | 5.13e+05 | N/A (no bandwidth model for this case) | 407 | - | passed | 50 | output_ready | - |
| MOE-006 | domino_fsdpturbo | EP8 | passed | 4.32e+05 | N/A (no bandwidth model for this case) | 342 | - | passed | 50 | output_ready | - |
| MOE-006 | ep_gmm_fused_lueelu | EP8 | passed | 4.46e+05 | N/A (no bandwidth model for this case) | 354 | - | passed | 50 | output_ready | - |
| MOE-006 | fused_deep_moe_sglang | EP8 | passed | 2.13e+06 | N/A (no bandwidth model for this case) | 1.69e+03 | - | passed | 50 | output_ready | - |
| MOE-006 | fused_fsdpturbo | EP8 | passed | 7.84e+05 | N/A (no bandwidth model for this case) | 622 | - | passed | 50 | output_ready | - |
| MOE-006 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-006 | mc2_dispatch_cann | EP8 | passed | 3.15e+05 | N/A (no bandwidth model for this case) | 250 | - | passed | 50 | output_ready | - |
| MOE-006 | mc2_dispatch_cann_v1 | EP8 | passed | 5.57e+05 | N/A (no bandwidth model for this case) | 441 | - | passed | 50 | output_ready | - |
| MOE-006 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-006 | mc2_fsdpturbo | EP8 | passed | 4.83e+05 | N/A (no bandwidth model for this case) | 383 | - | passed | 50 | output_ready | - |
| MOE-006 | megamoe_cann | EP8 | passed | 2.29e+06 | N/A (no bandwidth model for this case) | 1.81e+03 | - | passed | 50 | output_ready | - |
| MOE-006 | megamoe_deepgemm_ascend | EP8 | passed | 2.25e+06 | N/A (no bandwidth model for this case) | 1.79e+03 | - | passed | 50 | output_ready | - |
| MOE-006 | megamoe_fsdpturbo | EP8 | passed | 1.04e+06 | N/A (no bandwidth model for this case) | 826 | - | passed | 50 | output_ready | - |
| MOE-006 | megamoe_lueelu | EP8 | passed | 1.9e+06 | N/A (no bandwidth model for this case) | 1.5e+03 | - | passed | 50 | output_ready | - |
| MOE-006 | megamoe_td | EP8 | passed | 2.53e+05 | N/A (no bandwidth model for this case) | 201 | - | passed | 50 | output_ready | - |
| MOE-006 | moonep | EP8 | passed | 3.57e+05 | N/A (no bandwidth model for this case) | 283 | - | passed | 50 | output_ready | - |
| MOE-006 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-006 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |

### 4.4 L4 (router, planner and training)

_No L4 task was planned for this run, so this level is out of scope._

## 5. Backend Comparison

The comparison rule is stated once, in `analysis/comparability.py`: two results are comparable only when case, benchmark level, operation, case parameters, device/NPU/CANN environment, topology, EP/TP size, model, per-rank workload, routing trace, timing boundary, dedup/load-balance state, **completion semantics** and the **numeric path** all match. Speedups are computed only inside such a group.

### Comparison groups

#### Group 1: `COMM-009` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 128 x 128 x 128 x 128 x 128 x 128 x 128 x 128; routing `balanced`; seed 42; routing trace `e4b7dd8e8f3c7bc22f43773165b8e054e4226c5e8d03385fd51977c9dbd0e63e`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend mc2_dispatch_cann=1, mc2_dispatch_cann_v3=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mc2_dispatch_cann_v3 | communication_plus_gmm | shared_gmm | mc2_v3_legacy | 68a67e130417 | 0.459 | 0.504 | 2232571.1195995323 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 2.52 | 0% | 0 | local_complete |
| mc2_dispatch_cann | communication_plus_gmm | shared_gmm | operator_mc2_dispatch_cann | 24ff84d3ab8c | 1.15 | 1.18 | 887344.1244430811 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 1 | 152% | 0.695 | local_complete |

Spread between fastest and slowest backend: 2.52x. Backend IDs of this group: mc2_dispatch_cann, mc2_dispatch_cann_v3.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 2: `MOE-006` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 128 x 128 x 128 x 128 x 128 x 128 x 128 x 128; routing `balanced`; seed 42; routing trace `e4b7dd8e8f3c7bc22f43773165b8e054e4226c5e8d03385fd51977c9dbd0e63e`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_direct_lueelu=1, deepep_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_direct_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 83252a54d236 | 2.82 | 2.91 | 363427.4186822278 | N/A (no bandwidth model for this case) | 288 | 50 | 7.14 | 0% | 0 | local_complete |
| deepep_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 20.1 | 23.1 | 50909.83430837598 | N/A (no bandwidth model for this case) | 40.4 | 50 | 1 | 614% | 17.3 | local_complete |

Spread between fastest and slowest backend: 7.14x. Backend IDs of this group: deepep_direct_lueelu, deepep_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 3: `MOE-006` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 128 x 128 x 128 x 128 x 128 x 128 x 128 x 128; routing `balanced`; seed 42; routing trace `e4b7dd8e8f3c7bc22f43773165b8e054e4226c5e8d03385fd51977c9dbd0e63e`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_ascend=1, deepep_cann=1, deepep_sglang=1, mc2_dispatch_cann=1, mc2_dispatch_cann_v1=1, moonep=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_cann | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 1.78 | 2.1 | 575661.7087989387 | N/A (no bandwidth model for this case) | 456 | 50 | 11.3 | 0% | 0 | local_complete |
| mc2_dispatch_cann_v1 | communication_plus_gmm | shared_gmm | operator_mc2_dispatch_cann_v1 | c83e36b808c4 | 1.84 | 2.01 | 556760.3290866766 | N/A (no bandwidth model for this case) | 441 | 50 | 10.9 | 3.39% | 0.0604 | local_complete |
| deepep_sglang | communication_plus_gmm | shared_gmm | deep_ep_sglang | 24ff84d3ab8c | 2 | 2.3 | 512915.68272258044 | N/A (no bandwidth model for this case) | 407 | 50 | 10 | 12.2% | 0.218 | local_complete |
| moonep | communication_plus_gmm | shared_gmm | moonep_npu | 24ff84d3ab8c | 2.87 | 3.27 | 356993.69473831734 | N/A (no bandwidth model for this case) | 283 | 50 | 6.99 | 61.3% | 1.09 | local_complete |
| mc2_dispatch_cann | communication_plus_gmm | shared_gmm | operator_mc2_dispatch_cann | 24ff84d3ab8c | 3.25 | 3.38 | 315066.4047061813 | N/A (no bandwidth model for this case) | 250 | 50 | 6.17 | 82.7% | 1.47 | local_complete |
| deepep_ascend | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 20.1 | 23.4 | 51059.65360662282 | N/A (no bandwidth model for this case) | 40.5 | 50 | 1 | 1.03e+03% | 18.3 | local_complete |

Spread between fastest and slowest backend: 11.3x. Backend IDs of this group: deepep_ascend, deepep_cann, deepep_sglang, mc2_dispatch_cann, mc2_dispatch_cann_v1, moonep.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 4: `MOE-006` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 128 x 128 x 128 x 128 x 128 x 128 x 128 x 128; routing `balanced`; seed 42; routing trace `e4b7dd8e8f3c7bc22f43773165b8e054e4226c5e8d03385fd51977c9dbd0e63e`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend alltoallv_gmm_cann=1, chunkmoe_fsdpturbo=1, domino_fsdpturbo=1, ep_gmm_fused_lueelu=1, fused_fsdpturbo=1, mc2_fsdpturbo=1, megamoe_fsdpturbo=1, megamoe_td=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| megamoe_fsdpturbo | native_fused | fused_native | operator_megamoe_fsdpturbo | 24ff84d3ab8c | 0.982 | 1.03 | 1042373.9251791325 | N/A (no bandwidth model for this case) | 826 | 50 | 4.12 | 0% | 0 | local_complete |
| fused_fsdpturbo | native_fused | fused_native | operator_fused_fsdpturbo | 24ff84d3ab8c | 1.31 | 2.29 | 784089.7170155891 | N/A (no bandwidth model for this case) | 622 | 50 | 3.1 | 32.9% | 0.324 | local_complete |
| chunkmoe_fsdpturbo | native_fused | fused_native | operator_chunkmoe_fsdpturbo | 24ff84d3ab8c | 1.89 | 1.96 | 541048.6304442358 | N/A (no bandwidth model for this case) | 429 | 50 | 2.14 | 92.7% | 0.91 | local_complete |
| mc2_fsdpturbo | native_fused | fused_native | operator_mc2_fsdpturbo | 24ff84d3ab8c | 2.12 | 2.17 | 483185.7037429905 | N/A (no bandwidth model for this case) | 383 | 50 | 1.91 | 116% | 1.14 | local_complete |
| alltoallv_gmm_cann | native_fused | fused_native | operator_alltoallv_gmm_cann | 24ff84d3ab8c | 2.17 | 2.2 | 472862.91016181937 | N/A (no bandwidth model for this case) | 375 | 50 | 1.87 | 120% | 1.18 | local_complete |
| ep_gmm_fused_lueelu | native_fused | fused_native | deep_ep_lueelu | 24ff84d3ab8c | 2.29 | 2.48 | 446192.1271054963 | N/A (no bandwidth model for this case) | 354 | 50 | 1.76 | 134% | 1.31 | local_complete |
| domino_fsdpturbo | native_fused | fused_native | operator_domino_fsdpturbo | 24ff84d3ab8c | 2.37 | 3.44 | 431895.2991317808 | N/A (no bandwidth model for this case) | 342 | 50 | 1.71 | 141% | 1.39 | local_complete |
| megamoe_td | native_fused | fused_native | operator_megamoe_td | 24ff84d3ab8c | 4.05 | 4.14 | 252965.7704456681 | N/A (no bandwidth model for this case) | 201 | 50 | 1 | 312% | 3.07 | local_complete |

Spread between fastest and slowest backend: 4.12x. Backend IDs of this group: alltoallv_gmm_cann, chunkmoe_fsdpturbo, domino_fsdpturbo, ep_gmm_fused_lueelu, fused_fsdpturbo, mc2_fsdpturbo, megamoe_fsdpturbo, megamoe_td.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 5: `MOE-006` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 128 x 128 x 128 x 128 x 128 x 128 x 128 x 128; routing `balanced`; seed 42; routing trace `e4b7dd8e8f3c7bc22f43773165b8e054e4226c5e8d03385fd51977c9dbd0e63e`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_fsdpturbo=1, allgather_megatron=1, alltoall_fsdpturbo=1, alltoall_megatron=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allgather_fsdpturbo | native_framework | native_experts | operator_allgather_fsdpturbo | 24ff84d3ab8c | 1.69 | 1.76 | 604147.9714138891 | N/A (no bandwidth model for this case) | 479 | 50 | 1.6 | 0% | 0 | local_complete |
| alltoall_fsdpturbo | native_framework | native_experts | operator_alltoall_fsdpturbo | 24ff84d3ab8c | 2.02 | 2.24 | 505869.1192097376 | N/A (no bandwidth model for this case) | 401 | 50 | 1.34 | 19.4% | 0.329 | local_complete |
| allgather_megatron | native_framework | native_experts | megatron_core | 24ff84d3ab8c | 2.31 | 3.04 | 444076.1156870322 | N/A (no bandwidth model for this case) | 352 | 50 | 1.18 | 36% | 0.611 | local_complete |
| alltoall_megatron | native_framework | native_experts | megatron_core | 24ff84d3ab8c | 2.71 | 3.05 | 377521.2632215394 | N/A (no bandwidth model for this case) | 299 | 50 | 1 | 60% | 1.02 | local_complete |

Spread between fastest and slowest backend: 1.6x. Backend IDs of this group: allgather_fsdpturbo, allgather_megatron, alltoall_fsdpturbo, alltoall_megatron.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 6: `MOE-006` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 128 x 128 x 128 x 128 x 128 x 128 x 128 x 128; routing `balanced`; seed 42; routing trace `e4b7dd8e8f3c7bc22f43773165b8e054e4226c5e8d03385fd51977c9dbd0e63e`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend fused_deep_moe_sglang=1, megamoe_cann=1, megamoe_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| megamoe_cann [mxfp8] | native_fused | fused_native | operator_megamoe_cann | 68a67e130417 | 0.448 | 0.46 | 2285183.7966186423 | N/A (no bandwidth model for this case) | 1.81e+03 | 50 | 1.2 | 0% | 0 | local_complete |
| fused_deep_moe_sglang [mxfp8] | native_fused | fused_native | deep_ep_sglang | 458e72caf6cd | 0.481 | 0.509 | 2129768.190123408 | N/A (no bandwidth model for this case) | 1.69e+03 | 50 | 1.12 | 7.3% | 0.0327 | local_complete |
| megamoe_lueelu [mxfp8] | native_fused | fused_native | deep_ep_lueelu | 24ff84d3ab8c | 0.539 | 0.571 | 1898447.870549586 | N/A (no bandwidth model for this case) | 1.5e+03 | 50 | 1 | 20.4% | 0.0913 | local_complete |

Spread between fastest and slowest backend: 1.2x. Backend IDs of this group: fused_deep_moe_sglang, megamoe_cann, megamoe_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 7: `MOE-006` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 128 x 128 x 128 x 128 x 128 x 128 x 128 x 128; routing `balanced`; seed 42; routing trace `e4b7dd8e8f3c7bc22f43773165b8e054e4226c5e8d03385fd51977c9dbd0e63e`; completion `remote_visible`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_hccl=1, alltoall_hccl=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoall_hccl | communication_plus_gmm | shared_gmm | operator_alltoall_hccl | - | 2.79 | 2.93 | 366542.4097443008 | N/A (no bandwidth model for this case) | 291 | 50 | 1.43 | 0% | 0 | remote_visible |
| allgather_hccl | communication_plus_gmm | shared_gmm | operator_allgather_hccl | - | 4.01 | 5.27 | 255609.93923273086 | N/A (no bandwidth model for this case) | 203 | 50 | 1 | 43.4% | 1.21 | remote_visible |

Spread between fastest and slowest backend: 1.43x. Backend IDs of this group: allgather_hccl, alltoall_hccl.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

### Non-strict cross-numeric-path comparisons

The groups below put **different numeric paths** side by side. They are marked `strict: false`: the numbers were not measured under the same arithmetic, so this is not a same-condition comparison and no speedup is claimed from it.

| Case | Level | Numeric paths | Backends | Non-strict reason |
| --- | --- | --- | --- | --- |
| MOE-006 | L3 | mxfp8, mxfp8_mxfp4, undeclared | alltoallv_gmm_cann, chunkmoe_fsdpturbo, domino_fsdpturbo, ep_gmm_fused_lueelu, fused_deep_moe_sglang, fused_fsdpturbo, mc2_fsdpturbo, megamoe_cann, megamoe_deepgemm_ascend, megamoe_fsdpturbo, megamoe_lueelu, megamoe_td | cross-numeric-path comparison: numeric path undeclared vs mxfp8; not a same-condition comparison |

### Single measurements

| Case | Variant | EP | Timing | Backend | P50 ms | Throughput tok/s | Payload GB/s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FUSE-008 | default | EP8 | output_ready | alltoallv_quant_gmm_cann [mxfp8] | 1.36 | 7.55e+05 | - | Single Measurement |
| MOE-006 | default | EP8 | output_ready | megamoe_deepgemm_ascend [mxfp8_mxfp4] | 0.454 | 2.25e+06 | - | Single Measurement |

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
| not_exposed | yes | 9 | the operator's overlap is only observable on a device timeline, and this task carries no parsed profiler artifact, so the interval intersection cannot be computed | FUSE-008-6343d550cb93d7a7, MOE-006-0b5b548892223b44, MOE-006-536aab8822e5b6bf (+6 more) |
| not_measured | no | 12 | the operator declares no communication/compute overlap capability (implementation.overlap.capability is false), so there is nothing to measure | COMM-009-0b60accf079f0cf8, COMM-009-3e35120c45f8040d, MOE-006-003f825b51b8a529 (+9 more) |
| not_measured | yes | 8 | the operator declares a communication/compute overlap capability, but this task measured neither a serial/overlap pair nor a parsed profiler timeline | MOE-006-28ccc076441291b0, MOE-006-2a10cacc7673d19c, MOE-006-85f328863e750850 (+5 more) |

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
- 29 task(s) carry measured P50/P95 latencies; they describe duration, not concurrency.

##### Conclusion

The report cannot state that communication and compute overlap in this run. A fused-latency gain, where present, is reported separately and is not the same quantity.

### Serial vs fused benchmark

_No serial/fused pair was measured under the same conditions, so no fusion gain is reported._

## 8. Load Balance and Planner

### Expert and rank distribution

| Case | Backend | EP | Source | Expert max/mean | Rank max/mean | Rank TX max/mean | Rank RX max/mean | Cross-server routes | Local route ratio | Rank dedup opportunity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COMM-009 | mc2_dispatch_cann_v3 | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-009 | mc2_dispatch_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| FUSE-008 | alltoallv_quant_gmm_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | allgather_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | allgather_megatron | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | mc2_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | mc2_dispatch_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | domino_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | alltoall_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | deepep_sglang | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | alltoall_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | deepep_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | mc2_dispatch_cann_v1 | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | alltoallv_gmm_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | fused_deep_moe_sglang | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | megamoe_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | deepep_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | megamoe_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | chunkmoe_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | allgather_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | megamoe_deepgemm_ascend | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | deepep_ascend | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | moonep | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | fused_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | megamoe_td | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | alltoall_megatron | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | megamoe_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-006 | deepep_direct_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |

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

67 task(s) did not produce a passing measurement (67 with a result record, 0 planned but missing). A `Missing` row has the planned request from the manifest and no result at all.

### Summary by category

| Category | Tasks |
| --- | --- |
| Failed | 1 |
| Unsupported | 66 |

### Task detail

| Task ID | Case | Level | EP | Backend | Category | Parameters | Status | Error reason | Log path |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `COMM-009-bce12a9869688ee0` | COMM-009 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-36c6684331e6ea18` | COMM-009 | L1 | EP8 | allgather_hccl | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-026c6493e97464c9` | COMM-009 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-51517b4726b19312` | COMM-009 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-f4ad7b70a411e19e` | COMM-009 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-25475507d97677a6` | COMM-009 | L1 | EP8 | alltoall_hccl | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-53161518ecf22d32` | COMM-009 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-a8fc45f217e8c853` | COMM-009 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-f66465b63a18a122` | COMM-009 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-817efbc484c10a79` | COMM-009 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-7d7498427396472d` | COMM-009 | L1 | EP8 | deepep_ascend | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-056c6874958c2289` | COMM-009 | L1 | EP8 | deepep_cann | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-009-62e51ce0b3706682` | COMM-009 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-5b3f5a699f6c7c78` | COMM-009 | L1 | EP8 | deepep_lueelu | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-5b8fb8a8465a2284` | COMM-009 | L1 | EP8 | deepep_sglang | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-009-ef8b47ba8b275753` | COMM-009 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-eabdcf0f576137ee` | COMM-009 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-6d4960bf063d3e8c` | COMM-009 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-ea6e55d001c4b2c1` | COMM-009 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-f3cd83f08f69cf60` | COMM-009 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-f83fa8ea325baa12` | COMM-009 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-783f4b2865473eef` | COMM-009 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-d71a95a8658313fb` | COMM-009 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-46436868a00dec1c` | COMM-009 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-d3aa9e5dca9eff99` | COMM-009 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-6dd6878c6eb4aeb5` | COMM-009 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-3d7d196d1c43a222` | COMM-009 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-822c690a1729b276` | COMM-009 | L1 | EP8 | moonep | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-009-6ca97910f2c951e5` | COMM-009 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-ed5890f1c992eba8` | COMM-009 | L1 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `FUSE-008-da28054cc53b9a12` | FUSE-008 | L2 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-5e364b34f01ff6ca` | FUSE-008 | L2 | EP8 | allgather_hccl | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-24f442abc4d185cf` | FUSE-008 | L2 | EP8 | allgather_megatron | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-a2ea256c44653efa` | FUSE-008 | L2 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-05d4e1dff3598b85` | FUSE-008 | L2 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-3e37086cd36811c3` | FUSE-008 | L2 | EP8 | alltoall_hccl | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-c2be00c0b6fcea83` | FUSE-008 | L2 | EP8 | alltoall_megatron | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-1e22cf561edb9ee5` | FUSE-008 | L2 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-b24befb123b0243f` | FUSE-008 | L2 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-dfa7a69913e960f5` | FUSE-008 | L2 | EP8 | deepep_ascend | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-c84fa45897107e66` | FUSE-008 | L2 | EP8 | deepep_cann | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-44823998a6147cf1` | FUSE-008 | L2 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-3a22191f0b4eba8c` | FUSE-008 | L2 | EP8 | deepep_lueelu | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-15c29249b4d33188` | FUSE-008 | L2 | EP8 | deepep_sglang | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-1eda3988e3157e22` | FUSE-008 | L2 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-ef8c62382ddc6484` | FUSE-008 | L2 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-ae1e95f9b44c1ea4` | FUSE-008 | L2 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-b6907ef0670e069f` | FUSE-008 | L2 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-da140d77ba1bc8de` | FUSE-008 | L2 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-9174f07c7dc88f6f` | FUSE-008 | L2 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-b171979998a0ecc7` | FUSE-008 | L2 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-42e0ebd24e26ecd9` | FUSE-008 | L2 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-31ebb26564ebf581` | FUSE-008 | L2 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-06025799eb4c9cab` | FUSE-008 | L2 | EP8 | megamoe_cann | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-8064c6cc473991e9` | FUSE-008 | L2 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-88e4d0708e49d7d5` | FUSE-008 | L2 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-c988e880255dceb3` | FUSE-008 | L2 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-107492075afd176e` | FUSE-008 | L2 | EP8 | megamoe_td | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-e36e0ce6ea263283` | FUSE-008 | L2 | EP8 | moonep | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-6646a9246b712176` | FUSE-008 | L2 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-ba7d2b165aa192fc` | FUSE-008 | L2 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `MOE-006-3ce7468d9de7b6fe` | MOE-006 | L3 | EP8 | allgather_overlap_mindspeed | operator | variant=default | runtime_failed | The Inner error is reported as above. The process exits for this inner error, and the current working operator name is HcclAllreduce. Since the operator is called asynchronously, the stacktrace may be inaccurate. If you want to get the accurate stacktrace, please set the environment variable ASCEND_LAUNCH_BLOCKING=1. Note: ASCEND_LAUNCH_BLOCKING=1 will force ops to run in synchronous mode, resulting in performance degradation. Please unset ASCEND_LAUNCH_BLOCKING in time after debugging. [ERROR] 2026-12-17-16:00:47 (PID:156904, Device:0, RankID:0) ERR00100 PTA call acl api failed. | logs/MOE-006-3ce7468d9de7b6fe/66fe01337c184522b19cb2a0ceb65024/node-0.log, logs/MOE-006-3ce7468d9de7b6fe/66fe01337c184522b19cb2a0ceb65024/rank-0-error.json (+6 more) |
| `MOE-006-59e978cc74e6dd3f` | MOE-006 | L3 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-006-8b355c0c61a8e86a` | MOE-006 | L3 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-006-d3821571fad25e59` | MOE-006 | L3 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | operation requires moe_forward, which mc2_dispatch_cann_v3 does not implement on Ascend950 (moe_forward declared for Ascend910_93) | - |
| `MOE-006-4ba36f408cdc72b3` | MOE-006 | L3 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-006-6fe1a9c835866537` | MOE-006 | L3 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires moe_forward | - |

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
| COMM-009 | `COMM-009-026c6493e97464c9` | [metrics.json](../operators/allgather_megatron/COMM-009-026c6493e97464c9/metrics.json), [correctness.json](../operators/allgather_megatron/COMM-009-026c6493e97464c9/correctness.json), [status.json](../operators/allgather_megatron/COMM-009-026c6493e97464c9/status.json), [config.yaml](../operators/allgather_megatron/COMM-009-026c6493e97464c9/config.yaml), [samples.jsonl](../operators/allgather_megatron/COMM-009-026c6493e97464c9/samples.jsonl) |
| COMM-009 | `COMM-009-056c6874958c2289` | [metrics.json](../operators/deepep_cann/COMM-009-056c6874958c2289/metrics.json), [correctness.json](../operators/deepep_cann/COMM-009-056c6874958c2289/correctness.json), [status.json](../operators/deepep_cann/COMM-009-056c6874958c2289/status.json), [config.yaml](../operators/deepep_cann/COMM-009-056c6874958c2289/config.yaml), [samples.jsonl](../operators/deepep_cann/COMM-009-056c6874958c2289/samples.jsonl) |
| COMM-009 | `COMM-009-0b60accf079f0cf8` | [metrics.json](../operators/mc2_dispatch_cann_v3/COMM-009-0b60accf079f0cf8/metrics.json), [correctness.json](../operators/mc2_dispatch_cann_v3/COMM-009-0b60accf079f0cf8/correctness.json), [status.json](../operators/mc2_dispatch_cann_v3/COMM-009-0b60accf079f0cf8/status.json), [config.yaml](../operators/mc2_dispatch_cann_v3/COMM-009-0b60accf079f0cf8/config.yaml), [samples.jsonl](../operators/mc2_dispatch_cann_v3/COMM-009-0b60accf079f0cf8/samples.jsonl) |
| COMM-009 | `COMM-009-25475507d97677a6` | [metrics.json](../operators/alltoall_hccl/COMM-009-25475507d97677a6/metrics.json), [correctness.json](../operators/alltoall_hccl/COMM-009-25475507d97677a6/correctness.json), [status.json](../operators/alltoall_hccl/COMM-009-25475507d97677a6/status.json), [config.yaml](../operators/alltoall_hccl/COMM-009-25475507d97677a6/config.yaml), [samples.jsonl](../operators/alltoall_hccl/COMM-009-25475507d97677a6/samples.jsonl) |
| COMM-009 | `COMM-009-36c6684331e6ea18` | [metrics.json](../operators/allgather_hccl/COMM-009-36c6684331e6ea18/metrics.json), [correctness.json](../operators/allgather_hccl/COMM-009-36c6684331e6ea18/correctness.json), [status.json](../operators/allgather_hccl/COMM-009-36c6684331e6ea18/status.json), [config.yaml](../operators/allgather_hccl/COMM-009-36c6684331e6ea18/config.yaml), [samples.jsonl](../operators/allgather_hccl/COMM-009-36c6684331e6ea18/samples.jsonl) |

Layout: `operators/<backend>/<task_id>/` (or `baseline_results/...` for an L0 task). `metrics.json` is the complete result record; `samples.jsonl` is one line per iteration per rank; `routing_trace.json` is the routing summary the byte model used.

### 10.3 L0 evidence

_No L0 evidence file was written (this run has no L0 result to report)._

### 10.4 Profiler artifacts

_No profiler artifact was recorded for this run._

### 10.5 Logs

Controller and worker logs are under `../logs/`.

| Task | Log files |
| --- | --- |
| `COMM-009-0b60accf079f0cf8` | logs/COMM-009-0b60accf079f0cf8/20b6cdc5219c492eb2b64ef030cd357f/node-0.log |
| `COMM-009-3e35120c45f8040d` | logs/COMM-009-3e35120c45f8040d/060e92dbb4054cb0a073627d1de05f67/node-0.log |
| `FUSE-008-6343d550cb93d7a7` | logs/FUSE-008-6343d550cb93d7a7/31c73366c4b446708c70cc026931b38e/node-0.log |
| `MOE-006-003f825b51b8a529` | logs/MOE-006-003f825b51b8a529/79402f9d96934e739fe239d40831a485/node-0.log |
| `MOE-006-08c19661ca6b7370` | logs/MOE-006-08c19661ca6b7370/27dae140ddfa4e9e8432c4a15fc61990/node-0.log |
| `MOE-006-0b5b548892223b44` | logs/MOE-006-0b5b548892223b44/e8f6cc522e7840e68d048e35b1694687/node-0.log |
| `MOE-006-25106b8c8df6442a` | logs/MOE-006-25106b8c8df6442a/a1872099832c464a85e16c7baf8c8105/node-0.log |
| `MOE-006-28ccc076441291b0` | logs/MOE-006-28ccc076441291b0/7bfcec20b6344b2181159082a89ad32e/node-0.log |
| `MOE-006-2a10cacc7673d19c` | logs/MOE-006-2a10cacc7673d19c/e1330c34629e4abfba859410d1bcaf12/node-0.log |
| `MOE-006-32ceb9891a13c070` | logs/MOE-006-32ceb9891a13c070/7a4478b64e1f4b1db176651de2885a8c/node-0.log |
| `MOE-006-3ce7468d9de7b6fe` | logs/MOE-006-3ce7468d9de7b6fe/66fe01337c184522b19cb2a0ceb65024/node-0.log, logs/MOE-006-3ce7468d9de7b6fe/66fe01337c184522b19cb2a0ceb65024/rank-0-error.json, logs/MOE-006-3ce7468d9de7b6fe/66fe01337c184522b19cb2a0ceb65024/rank-1-error.json, logs/MOE-006-3ce7468d9de7b6fe/66fe01337c184522b19cb2a0ceb65024/rank-2-error.json, logs/MOE-006-3ce7468d9de7b6fe/66fe01337c184522b19cb2a0ceb65024/rank-3-error.json, logs/MOE-006-3ce7468d9de7b6fe/66fe01337c184522b19cb2a0ceb65024/rank-4-error.json, logs/MOE-006-3ce7468d9de7b6fe/66fe01337c184522b19cb2a0ceb65024/rank-5-error.json, logs/MOE-006-3ce7468d9de7b6fe/66fe01337c184522b19cb2a0ceb65024/rank-6-error.json |
| `MOE-006-44bc5d7c9b5d6d02` | logs/MOE-006-44bc5d7c9b5d6d02/94a3784c322a4355af8e595fd3b20edc/node-0.log |
| `MOE-006-4553d68eeb430aec` | logs/MOE-006-4553d68eeb430aec/770355d3dfda4fb68c39eaaabf23ce04/node-0.log |
| `MOE-006-536787d314b67411` | logs/MOE-006-536787d314b67411/e2e1ddb07c6741918497d4aa787cfc32/node-0.log |
| `MOE-006-536aab8822e5b6bf` | logs/MOE-006-536aab8822e5b6bf/451801a8a6f84a618aa85e6274112763/node-0.log |
| `MOE-006-558c1cfdf15ae1b5` | logs/MOE-006-558c1cfdf15ae1b5/de8316651ace4e4abc466df3448d85e5/node-0.log |
| `MOE-006-5870f070e7290a91` | logs/MOE-006-5870f070e7290a91/63cf6de0c7314a589d1d913794447c59/node-0.log |
| `MOE-006-7e0f7b0b6e5128ae` | logs/MOE-006-7e0f7b0b6e5128ae/e2527711851f4248b3186a6b6dee908f/node-0.log |
| `MOE-006-85f328863e750850` | logs/MOE-006-85f328863e750850/2bba3ba4f1704b0c96f2b509d9148dd5/node-0.log |
| `MOE-006-885bfdecabca70f9` | logs/MOE-006-885bfdecabca70f9/ca3e2b214d6b44aea8d88bed515172d4/node-0.log |

### 10.6 Charts

12 chart(s) generated, 3 skipped.

| Chart | File |
| --- | --- |
| latency-COMM-009-9efcd91c5d | [latency-COMM-009-9efcd91c5d](charts/latency-COMM-009-9efcd91c5d.png) |
| latency-MOE-006-3649897dd1 | [latency-MOE-006-3649897dd1](charts/latency-MOE-006-3649897dd1.png) |
| latency-MOE-006-51002e5488 | [latency-MOE-006-51002e5488](charts/latency-MOE-006-51002e5488.png) |
| latency-MOE-006-928b47c3ba | [latency-MOE-006-928b47c3ba](charts/latency-MOE-006-928b47c3ba.png) |
| latency-MOE-006-d585dc2427 | [latency-MOE-006-d585dc2427](charts/latency-MOE-006-d585dc2427.png) |
| latency-MOE-006-d7802fe7fe | [latency-MOE-006-d7802fe7fe](charts/latency-MOE-006-d7802fe7fe.png) |
| pareto-2ecd606643 | [pareto-2ecd606643](charts/pareto-2ecd606643.png) |
| pareto-f6795db94e | [pareto-f6795db94e](charts/pareto-f6795db94e.png) |
| expert-load-COMM-009-0b60accf079f0cf8 | [expert-load-COMM-009-0b60accf079f0cf8](charts/expert-load-COMM-009-0b60accf079f0cf8.png) |
| rank-load-COMM-009-0b60accf079f0cf8 | [rank-load-COMM-009-0b60accf079f0cf8](charts/rank-load-COMM-009-0b60accf079f0cf8.png) |
| traffic-COMM-009-0b60accf079f0cf8 | [traffic-COMM-009-0b60accf079f0cf8](charts/traffic-COMM-009-0b60accf079f0cf8.png) |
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

- **Measure a second backend on FUSE-008, MOE-006 so the single measurement becomes a comparison.** — basis: section 5.2 lists 2 group(s) with one backend only.

### 11.3 Missing profiler data

- **The profile stage ran but no artifact could be parsed; check the trace export format and the profiler output path.** — basis: section 7 reports no profiler evidence.

### 11.4 Performance anomalies to investigate

- **Investigate the tail latency of 4 task(s); the highest P95/P50 is 1.76.** — basis: section 0.5 and the latency tables in section 4.
- **Investigate the rank imbalance of 11 task(s) (CV above 0.1).** — basis: section 0.5 reports the worst coefficient of variation.
