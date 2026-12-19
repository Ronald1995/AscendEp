# EP benchmark report — run `ep8-load-balance-20261217`

This is the main analysis report of one benchmark run. It is meant to be read on its own: it states the test scope, the task outcomes, the hardware baseline, the operator performance, the comparison and scaling verdicts, the failures and the evidence files. Specialty reports hold the detailed tables.

- Device: Ascend NPU
- EP size(s): EP8 · planned tasks: 382 · result records: 382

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
| Planned tasks | 382 |
| Result records | 382 |
| CANN | 9.2.1 |
| Git commit | dd099f9b6610e83133a2ad67bc1c3e847a113604 |

### 0.2 Task outcomes

| Status category | Tasks | Share of planned |
| --- | --- | --- |
| Passed | 7 | 1.83% |
| Unverified | 0 | 0% |
| Failed | 0 | 0% |
| Unsupported | 248 | 64.9% |
| Dependency Missing | 0 | 0% |
| Environment Unavailable | 0 | 0% |
| Source Unavailable | 0 | 0% |
| Not Run | 0 | 0% |
| Not Applicable | 127 | 33.2% |
| Blocked Topology | 0 | 0% |
| Missing | 0 | 0% |

_7 of 382 planned tasks produced a measurement; 0 failed, 248 unsupported, 0 blocked by a missing dependency or environment, 0 were never run and 0 have no result record at all._

### 0.3 Correctness

| Item | Value |
| --- | --- |
| Tasks that ran | 7 |
| Correctness checked | 7 |
| Correctness passed | 7 |
| Correctness pass rate | 100% |

### 0.4 Main performance findings

- No backend can be ranked: this run produced no pair of backends under identical conditions (same case, variant, EP size, workload, timing boundary and completion semantics).
- 5 group(s) contain a single measurement. A single measurement is reported as a measured value, never as a performance advantage.
- 1 group(s) contain repeat measurements of one backend; repeats are not turned into a cross-backend comparison.
- No scalability conclusion is possible: the run measured EP size EP8 only, and a scaling trend needs at least two EP sizes with the same case, backend, variant, model, workload semantics and timing boundary.
- L0 hardware baseline: no L0 task produced a result, so no hardware capability is claimed in this report.
- Communication/compute overlap is not verified: no parsed profiler artifact exists, so the report makes no device-level overlap claim.
- Highest measured throughput: 6.55e+06 source tokens/s on COMM-012 (moonep_dynamic_planner, EP8) — a single-point measurement of this configuration.

### 0.5 Current performance bottlenecks

- Host submission overhead: on LAYER-008/moonep_dynamic_planner the host issue time is 96.3% of the measured P50. Host issue and host wait are reported separately; their sum is not device execution time.
- Expert load imbalance: COMM-012/moonep_dynamic_planner routes 4x the mean row count to its hottest expert. The workload is a synthetic routing trace, not production traffic.

### 0.6 Capabilities this run did not verify

- L0 (hardware baseline): no task passed, so this level has no verified performance result.
- L2 (communication / compute fusion): no task passed, so this level has no verified performance result.
- L3 (full MoE execution): no task passed, so this level has no verified performance result.
- No profiler artifact was parsed, so device-level overlap and device idle behaviour are unverified.
- No rank/server dedup comparison exists (no dedup pair was measured).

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
| Git | dd099f9b6610e83133a2ad67bc1c3e847a113604 |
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
| L1 (communication operators) | 2 | 0 | 0 | 62 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 64 |
| L3 (full MoE execution) | 0 | 0 | 0 | 64 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 64 |
| L4 (router, planner and training) | 5 | 0 | 0 | 122 | 0 | 0 | 0 | 0 | 127 | 0 | 0 | 254 |

### 2.3 EP size coverage

| EP size | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EP8 | 7 | 0 | 0 | 248 | 0 | 0 | 0 | 0 | 127 | 0 | 0 | 382 |

### 2.4 Backend coverage

| Backend | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allgather_fsdpturbo | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| allgather_hccl | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| allgather_megatron | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| allgather_overlap_mindspeed | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| alltoall_fsdpturbo | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| alltoall_hccl | 1 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 10 |
| alltoall_megatron | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| alltoallv_gmm_cann | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| alltoallv_quant_gmm_cann | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| chunkmoe_fsdpturbo | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| deepep_ascend | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| deepep_cann | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| deepep_direct_lueelu | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| deepep_lueelu | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| deepep_sglang | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| domino_fsdpturbo | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| ep_gmm_fused_lueelu | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| fused_deep_moe_sglang | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| fused_fsdpturbo | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| mc2_combine_add_rmsnorm_cann | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| mc2_dispatch_cann | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| mc2_dispatch_cann_v1 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| mc2_dispatch_cann_v3 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| mc2_fsdpturbo | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| megamoe_cann | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| megamoe_deepgemm_ascend | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| megamoe_fsdpturbo | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| megamoe_lueelu | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| megamoe_td | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| moonep | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| moonep_dynamic_planner | 6 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |
| moonep_server_dedup | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 12 |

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
| COMM-012 | L1 | operator | passed |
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
| FUSE-008 | L2 | operator | out_of_scope |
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
| LAYER-003 | L4 | operator | passed |
| LAYER-004 | L4 | operator | passed |
| LAYER-005 | L4 | operator | out_of_scope |
| LAYER-006 | L4 | operator | out_of_scope |
| LAYER-007 | L3 | operator | out_of_scope |
| LAYER-008 | L4 | operator | passed |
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
| MOE-005 | L3 | operator | unsupported |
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
| COMM-012 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported |
| LAYER-003 | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported |
| LAYER-004 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported |
| LAYER-008 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported |
| MOE-005 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |

A cell is the worst status of that case/backend pair across EP sizes; the EP list is shown when more than one EP size contributed.

### 2.7 Variant coverage

| Item | Count |
| --- | --- |
| Planned task variants | 382 |
| Result records | 382 |
| Matched variants | 382 |
| Missing variants | 0 |
| Measured variants | 7 |

| Level | Variants | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 (communication operators) | 64 | 2 | 0 | 0 | 62 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| L3 (full MoE execution) | 64 | 0 | 0 | 0 | 64 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| L4 (router, planner and training) | 254 | 5 | 0 | 0 | 122 | 0 | 0 | 0 | 0 | 127 | 0 | 0 |

### 2.8 Coverage metrics

| Metric | Value | Counts | What it means |
| --- | --- | --- | --- |
| Planning | 100.0% | 160 / 160 planned | the matrix contains the requirement |
| Execution | 0.6% | 1 / 156 applicable | the run reached it (`not_applicable` leaves the denominator) |
| Correctness | 100.0% | 1 / 1 executed | the measurement passed its checks |
| Verified performance | 0.6% | 1 / 156 applicable | the mechanism was proven, not a fallback or `unverified` |


Status breakdown: `passed`=1, `not_run`=155, `not_applicable`=4

### 2.9 Capability gaps

| Status | Points | Examples | Reason |
| --- | --- | --- | --- |
| `unsupported` | 2 | COMM-012/mc2_dispatch_cann | a single 950DT V2 invocation supports at most 512 tokens per rank |
| `unsupported` | 32 | COMM-012/deepep_cann, COMM-012/megamoe_lueelu, COMM-012/megamoe_td, COMM-012/moonep ... | adapter requires routing from ['balanced'] |
| `unsupported` | 2 | MOE-005/moonep_dynamic_planner | operation requires moe_forward |
| `unsupported` | 188 | COMM-012/allgather_fsdpturbo, COMM-012/allgather_hccl, COMM-012/allgather_megatron, COMM-012/allgather_overlap_mindspeed ... | requested planner has no adapter implementation |
| `unsupported` | 24 | COMM-012/mc2_combine_add_rmsnorm_cann, COMM-012/mc2_dispatch_cann_v1, COMM-012/mc2_dispatch_cann_v3, LAYER-003/mc2_combine_add_rmsnorm_cann ... | tokens per rank exceeds adapter capacity 512 |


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
| COMM-012 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | moonep_dynamic_planner | EP8 | passed | 5.01 | 5.11 | 5.21 | 4.99 | 5 | 5.01 | 5 | 0.00931 | 1.02 | 0.512 | 0.0118 |
| COMM-012 | moonep_dynamic_planner | EP8 | passed | 5.02 | 5.06 | 5.09 | 5 | 5.01 | 5.02 | 5.01 | 0.00421 | 1.01 | 0.521 | 0.0123 |
| COMM-012 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-012 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COMM-012 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | moonep_dynamic_planner | EP8 | passed | 6.55e+06 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-012 | moonep_dynamic_planner | EP8 | passed | 6.53e+06 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-012 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-012 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |

### 4.2 L2 (communication / compute fusion)

_No L2 task was planned for this run, so this level is out of scope._

### 4.3 L3 (full MoE execution)

#### Latency

| Case | Operator | EP | Status | P50 ms | P95 ms | P99 ms | Rank min ms | Rank mean ms | Rank max ms | Rank avg P50 ms | CV | P95/P50 | Host issue ms | Host wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MOE-005 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-005 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MOE-005 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-005 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |

### 4.4 L4 (router, planner and training)

#### Latency

| Case | Operator | EP | Status | P50 ms | P95 ms | P99 ms | Rank min ms | Rank mean ms | Rank max ms | Rank avg P50 ms | CV | P95/P50 | Host issue ms | Host wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAYER-003 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoall_hccl | EP8 | passed | 65.1 | 65.7 | 66.3 | 65 | 65 | 65.1 | 65 | 0.00461 | 1.01 | 52.6 | 0.0117 |
| LAYER-003 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_ascend | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_ascend | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | fused_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | fused_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_combine_add_rmsnorm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_combine_add_rmsnorm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_dispatch_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_dispatch_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_dispatch_cann_v1 | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_dispatch_cann_v1 | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_dispatch_cann_v3 | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_dispatch_cann_v3 | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_deepgemm_ascend | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_deepgemm_ascend | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_td | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_td | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | moonep | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | moonep | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | moonep_dynamic_planner | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | moonep_dynamic_planner | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | moonep_dynamic_planner | EP8 | passed | 59.6 | 59.7 | 59.9 | 59.1 | 59.5 | 59.6 | 59.5 | 0.002 | 1 | 50.7 | 0.0561 |
| LAYER-003 | moonep_dynamic_planner | EP8 | passed | 59.1 | 59.3 | 59.9 | 58.7 | 59 | 59.1 | 59 | 0.00344 | 1 | 50.2 | 0.041 |
| LAYER-003 | moonep_server_dedup | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-003 | moonep_server_dedup | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | allgather_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | allgather_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | deepep_ascend | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-004 | deepep_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAYER-003 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoall_hccl | EP8 | passed | 5.04e+05 | N/A (no bandwidth model for this case) | 1.2e+03 | - | passed | 50 | output_ready | - |
| LAYER-003 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_ascend | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_ascend | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | fused_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | fused_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_combine_add_rmsnorm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_combine_add_rmsnorm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_dispatch_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_dispatch_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_dispatch_cann_v1 | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_dispatch_cann_v1 | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_dispatch_cann_v3 | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_dispatch_cann_v3 | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_deepgemm_ascend | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_deepgemm_ascend | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_td | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_td | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | moonep | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | moonep | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | moonep_dynamic_planner | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | moonep_dynamic_planner | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | moonep_dynamic_planner | EP8 | passed | 5.5e+05 | N/A (no bandwidth model for this case) | 1.31e+03 | - | passed | 50 | output_ready | - |
| LAYER-003 | moonep_dynamic_planner | EP8 | passed | 5.55e+05 | N/A (no bandwidth model for this case) | 1.32e+03 | - | passed | 50 | output_ready | - |
| LAYER-003 | moonep_server_dedup | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-003 | moonep_server_dedup | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | allgather_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | allgather_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | deepep_ascend | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-004 | deepep_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |

_150 of 254 L4 task(s) are shown. The complete list, including every failed and unsupported task, is in `benchmark_summary.csv`, `coverage_matrix.json` and section 9._

## 5. Backend Comparison

The comparison rule is stated once, in `analysis/comparability.py`: two results are comparable only when case, benchmark level, operation, case parameters, device/NPU/CANN environment, topology, EP/TP size, model, per-rank workload, routing trace, timing boundary, dedup/load-balance state, **completion semantics** and the **numeric path** all match. Speedups are computed only inside such a group.

### Comparison groups

### Why No Backend Can Be Ranked

#### Status

Not Available

#### Current Findings

No pair of backends was measured under identical conditions, so this run supports no backend performance ranking.

#### Why Analysis Is Unavailable

- 5 measurement group(s) contain exactly one backend, so there is nothing to compare.
- 1 group(s) contain repeat measurements of a single backend; repeats are samples of one implementation, not a comparison.
- Every comparison group needs at least two different backends under identical conditions -- including the same completion semantics.

#### Required Conditions

- Run the same case with at least two adapters in one plan (`--operators a,b` or `operators: [a, b]`).
- Keep case parameters, EP size, workload, timing boundary and dedup/load-balance state identical across the adapters.
- For L0, collect verification evidence so the execution path is `verified`.

#### Available Alternative Evidence

- Single measurements exist for 5 group(s) and are listed in section 5.2 with their measured value.

#### Conclusion

Reporting a backend order here would compare different measurements. The measured values are kept as single measurements instead.

### Single measurements

| Case | Variant | EP | Timing | Backend | P50 ms | Throughput tok/s | Payload GB/s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAYER-003 | cached_plan | EP8 | output_ready | moonep_dynamic_planner | 59.1 | 5.55e+05 | - | Single Measurement |
| LAYER-003 | fixed_owner | EP8 | output_ready | alltoall_hccl | 65.1 | 5.04e+05 | - | Single Measurement |
| LAYER-003 | fresh_plan | EP8 | output_ready | moonep_dynamic_planner | 59.6 | 5.5e+05 | - | Single Measurement |
| LAYER-004 | default | EP8 | output_ready | moonep_dynamic_planner | 60 | 5.46e+05 | - | Single Measurement |
| LAYER-008 | default | EP8 | output_ready | moonep_dynamic_planner | 238 | 5.5e+05 | - | Single Measurement |

A `Single Measurement` is the measured value of that configuration. It is not evidence of a performance advantage over any other backend.

### Repeat measurements of one backend

| Case | Variant | EP | Timing | Backend | Samples | Median P50 ms | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| COMM-012 | default | EP8 | output_ready | moonep_dynamic_planner | 2 | 5.01 | Repeated Measurement |

Repeat samples are not a comparison and are never presented as one; the median is shown for reference only.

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
| not_measured | no | 6 | the operator declares no communication/compute overlap capability (implementation.overlap.capability is false), so there is nothing to measure | COMM-012-1e4c947adf8075d1, COMM-012-336a09359823d8d5, LAYER-003-6f43238848dadaa4 (+3 more) |
| not_measured | yes | 1 | the operator declares a communication/compute overlap capability, but this task measured neither a serial/overlap pair nor a parsed profiler timeline | LAYER-003-05c094bc8646c0fa |

`not_measured` means the capability exists but nothing in this run measured it; `not_exposed` means fused execution exists but no timeline can be observed; `unsupported` means the dependency or hardware cannot measure it. A case with no overlap capability at all is listed with `Applicable: no`. Neither a withheld status nor `Applicable: no` is a zero, and neither is a failed attempt.

### Profiler evidence

#### Why Device-Level Overlap Is Not Reported

##### Status

Not Available

##### Current Findings

No profiler artifact was collected or parsed, so no claim is made about device-level communication/compute overlap.

##### Why Analysis Is Unavailable

- No successful profiling artifact was parsed for this run.
- Profiling was not enabled in the task configuration; the profile stage was not executed.

##### Required Conditions

- Enable profiling in the configuration (`benchmark.profiling.enabled: true`).
- Execute `python run_benchmark.py profile --run-id <RUN_ID> --cases <CASES>` after a passing measurement exists.
- Make sure the collected trace can be parsed (`kernel_details.csv` or the supported export formats).

##### Available Alternative Evidence

- No serial/fused pair was measured either.
- 7 task(s) carry measured P50/P95 latencies; they describe duration, not concurrency.

##### Conclusion

The report cannot state that communication and compute overlap in this run. A fused-latency gain, where present, is reported separately and is not the same quantity.

### Serial vs fused benchmark

_No serial/fused pair was measured under the same conditions, so no fusion gain is reported._

## 8. Load Balance and Planner

### Expert and rank distribution

| Case | Backend | EP | Source | Expert max/mean | Rank max/mean | Rank TX max/mean | Rank RX max/mean | Cross-server routes | Local route ratio | Rank dedup opportunity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COMM-012 | moonep_dynamic_planner | EP8 | routing_trace | 4 | 1.91 | 1.02 | 1.91 | 0% | 12.5% | 20.3% |
| COMM-012 | moonep_dynamic_planner | EP8 | routing_trace | 4 | 1.91 | 1.02 | 1.91 | 0% | 12.5% | 20.3% |
| LAYER-003 | alltoall_hccl | EP8 | routing_trace | 4 | 1.91 | 1.02 | 1.91 | 0% | 12.5% | - |
| LAYER-003 | moonep_dynamic_planner | EP8 | routing_trace | 4 | 1.91 | 1.02 | 1.91 | 0% | 12.5% | - |
| LAYER-003 | moonep_dynamic_planner | EP8 | routing_trace | 4 | 1.91 | 1.02 | 1.91 | 0% | 12.5% | - |
| LAYER-004 | moonep_dynamic_planner | EP8 | routing_trace | 4 | 1.91 | 1.02 | 1.91 | 0% | 12.5% | - |
| LAYER-008 | moonep_dynamic_planner | EP8 | routing_trace | 4 | 1.91 | 1.02 | 1.91 | 0% | 12.5% | - |

> **Synthetic workload**: routing strategies expert_hotspot generate a balanced/controlled synthetic routing trace. These numbers describe the load balance reachable under that synthetic distribution and do **not** represent a real production traffic mix.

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

| Case | Backend | Planned rank max/mean | Planner dispatch ms | Planner latency ms | Weight prefetch ms | Gradient reduce ms | Redundant weight bytes | Net speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAYER-003 | moonep_dynamic_planner | [1.0] | - | - | - | - | 882 MiB | - |
| LAYER-003 | moonep_dynamic_planner | [1.0] | - | - | - | - | 882 MiB | - |
| LAYER-004 | moonep_dynamic_planner | [1.0] | 4.9 | - | 4.26 | 10.9 | 882 MiB | - |
| LAYER-008 | moonep_dynamic_planner | [1.0, 1.0, 1.0, 1.0] | - | - | - | - | 882 MiB | - |

#### Fresh vs cached plan

| Fresh task | Cached task | Fresh P50 ms | Cached P50 ms | Cached-plan speedup |
| --- | --- | --- | --- | --- |
| LAYER-003-6f43238848dadaa4 | LAYER-003-dbb34c5c755a6e8b | 59.6 | 59.1 | 1.01 |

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

375 task(s) did not produce a passing measurement (375 with a result record, 0 planned but missing). A `Missing` row has the planned request from the manifest and no result at all.

### Summary by category

| Category | Tasks |
| --- | --- |
| Unsupported | 248 |
| Not Applicable | 127 |

### Task detail

| Task ID | Case | Level | EP | Backend | Category | Parameters | Status | Error reason | Log path |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `COMM-012-4c37424d308dff5d` | COMM-012 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-d6a3551bb8727abf` | COMM-012 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-8ed8f9284f2cfb98` | COMM-012 | L1 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-cd119dc74d066cea` | COMM-012 | L1 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-382347bae7fcdf3b` | COMM-012 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-78cf13c0657782c4` | COMM-012 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-0cf5ccf1fc78ed39` | COMM-012 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-3ada6e00bb607619` | COMM-012 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-bea39b394886a058` | COMM-012 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-c5626322fb2f7a8d` | COMM-012 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-5102b11cf10cb786` | COMM-012 | L1 | EP8 | alltoall_hccl | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-707904ff08213ebd` | COMM-012 | L1 | EP8 | alltoall_hccl | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-0814187fefd5c2cf` | COMM-012 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-6fc65ae7ebc5c7fb` | COMM-012 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-7a6b0b1cbb5535cf` | COMM-012 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-a413f47c2c72fece` | COMM-012 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-266b814269c6c572` | COMM-012 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-6afa266fd89d7633` | COMM-012 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-a4400f3df18354d9` | COMM-012 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-ccbd2d06c5ab1dec` | COMM-012 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-77fe46930eaf61d9` | COMM-012 | L1 | EP8 | deepep_ascend | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-da894c8a64e9919d` | COMM-012 | L1 | EP8 | deepep_ascend | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-fc7e3e1a6ef63566` | COMM-012 | L1 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-012-fed0c38448f4bd2d` | COMM-012 | L1 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-012-1b41a7675177ab74` | COMM-012 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-c35b0f44c8f82f53` | COMM-012 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-45ef1cf8395e768d` | COMM-012 | L1 | EP8 | deepep_lueelu | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-60e9cb12215c827a` | COMM-012 | L1 | EP8 | deepep_lueelu | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-0ffea72d3181b471` | COMM-012 | L1 | EP8 | deepep_sglang | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-e5daa97cf4bd5184` | COMM-012 | L1 | EP8 | deepep_sglang | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-675611a80e4ba549` | COMM-012 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-ba87920659402a97` | COMM-012 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-49ef3568f166a70b` | COMM-012 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-a6344ce9d82026da` | COMM-012 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-94051d7b61c69e80` | COMM-012 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-ac43af1ce4a23055` | COMM-012 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-4c2e6a11e56b116f` | COMM-012 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-69963ecddd644897` | COMM-012 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-22362298ea8b6c4f` | COMM-012 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-012-7695059e5bcb1c82` | COMM-012 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-012-a5932b13827924e9` | COMM-012 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | a single 950DT V2 invocation supports at most 512 tokens per rank | - |
| `COMM-012-e76154d638c1665e` | COMM-012 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | a single 950DT V2 invocation supports at most 512 tokens per rank | - |
| `COMM-012-23a87b40437450dd` | COMM-012 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-012-34b2ba438af8aa77` | COMM-012 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-012-7640ec440bcf2808` | COMM-012 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-012-d9d41c5a406df3a9` | COMM-012 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-012-39f4991d572e0e9d` | COMM-012 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-d1604ccd2816784c` | COMM-012 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-1b773b42af208ece` | COMM-012 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-465d978171222c6c` | COMM-012 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-754c45179f1d6eb5` | COMM-012 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-df48039539019cbe` | COMM-012 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-2776e92caa14cd23` | COMM-012 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-f4e702566c3f2d62` | COMM-012 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-79e537975c8c7fd3` | COMM-012 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-012-e7df36b99ffc8339` | COMM-012 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-012-4b1e0333c13eca2a` | COMM-012 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-012-515a2d9b874ee16c` | COMM-012 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-012-34f6d8dee8604b42` | COMM-012 | L1 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-012-60e27ccfc06954f6` | COMM-012 | L1 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-012-70e82f26a9af944d` | COMM-012 | L1 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `COMM-012-cfdebe0f66fce597` | COMM-012 | L1 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-4664b5d73bfdaa03` | MOE-005 | L3 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-ecbd7bacb969d88b` | MOE-005 | L3 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-c6edeb98e1267b26` | MOE-005 | L3 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-e0c7130e270fda55` | MOE-005 | L3 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-2f336434e1b3cd93` | MOE-005 | L3 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-b9c08eb8a42e906d` | MOE-005 | L3 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-52fc250f6b7a908d` | MOE-005 | L3 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-bf8332f59c84da24` | MOE-005 | L3 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-85aa3556c4130998` | MOE-005 | L3 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-9fe49ddab76da6dc` | MOE-005 | L3 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-b7d068976ace4772` | MOE-005 | L3 | EP8 | alltoall_hccl | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-cf249f7e26667f18` | MOE-005 | L3 | EP8 | alltoall_hccl | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-412234a7d85c5bc7` | MOE-005 | L3 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-c8672d585567ff01` | MOE-005 | L3 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-45c76fa4b1e3352b` | MOE-005 | L3 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-a1ff476e3011db13` | MOE-005 | L3 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-10d03220cf57ea48` | MOE-005 | L3 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-5d169ccc9bbf853e` | MOE-005 | L3 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-4b424f9090efa687` | MOE-005 | L3 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-5fce947df7f6c0c5` | MOE-005 | L3 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-6db400f1fbbfe68e` | MOE-005 | L3 | EP8 | deepep_ascend | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-bf87a470d385a7e3` | MOE-005 | L3 | EP8 | deepep_ascend | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-5cffd743c5ac357f` | MOE-005 | L3 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-005-b404f5b75f015365` | MOE-005 | L3 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-005-8f957c3a56066d1d` | MOE-005 | L3 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-e9a962fb61afd7c6` | MOE-005 | L3 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-b4bc351bb251dc70` | MOE-005 | L3 | EP8 | deepep_lueelu | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-bd76f435be8d2d29` | MOE-005 | L3 | EP8 | deepep_lueelu | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-1ee092ee6ed20e09` | MOE-005 | L3 | EP8 | deepep_sglang | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-fc59ef5555e09566` | MOE-005 | L3 | EP8 | deepep_sglang | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-2ec850a4e43e5eb4` | MOE-005 | L3 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-4ee60dc948264b6d` | MOE-005 | L3 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-315b8fa9341e10a8` | MOE-005 | L3 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-8f6e93646202ed83` | MOE-005 | L3 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-6625cdd2a4f0bf9a` | MOE-005 | L3 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-f1c8d54a389d679b` | MOE-005 | L3 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-c002d8beba924e79` | MOE-005 | L3 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-fa6fb25860f59717` | MOE-005 | L3 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-2530f8dd0d216ea5` | MOE-005 | L3 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-005-377ad57f46ba6b55` | MOE-005 | L3 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-005-9dd23ccd43310ce8` | MOE-005 | L3 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-c8f993ee2efbd3df` | MOE-005 | L3 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-55cc5188693c77ca` | MOE-005 | L3 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-005-e7887cbae801b35c` | MOE-005 | L3 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-005-6fbc03ffa7747bf3` | MOE-005 | L3 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-005-a16fcc4edd15bf98` | MOE-005 | L3 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-005-ad27089f8692d6c2` | MOE-005 | L3 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-be448b4fdbadf874` | MOE-005 | L3 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-9a61b99a50a27315` | MOE-005 | L3 | EP8 | megamoe_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-bff691a72c8cdc65` | MOE-005 | L3 | EP8 | megamoe_cann | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-734297ab78ffb769` | MOE-005 | L3 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-e26a6349f44d6b20` | MOE-005 | L3 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-048ec505ee5beccf` | MOE-005 | L3 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-355b7d08b5a3dcc8` | MOE-005 | L3 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-0a0a76c5b7e8fd90` | MOE-005 | L3 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-005-477a2d97b662ed84` | MOE-005 | L3 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-005-4fb3314cf5aa7f10` | MOE-005 | L3 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-005-683f961e03e3241b` | MOE-005 | L3 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-005-326640683d4d2695` | MOE-005 | L3 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-005-50f57d8375580d29` | MOE-005 | L3 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-005-b2b0e4e462f256dd` | MOE-005 | L3 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-005-eff048cc557370f6` | MOE-005 | L3 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-005-235a784b74ed22fc` | MOE-005 | L3 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `MOE-005-c2dcea6902ab87f8` | MOE-005 | L3 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-1ef89022bed7aff7` | LAYER-003 | L4 | EP8 | allgather_fsdpturbo | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-fab9ef55478b7aca` | LAYER-003 | L4 | EP8 | allgather_fsdpturbo | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-0ec2004ddd562185` | LAYER-003 | L4 | EP8 | allgather_fsdpturbo | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-bc4b8fc98b60f7c7` | LAYER-003 | L4 | EP8 | allgather_fsdpturbo | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-3079ed18af3dfea0` | LAYER-003 | L4 | EP8 | allgather_hccl | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-77e3581568731f54` | LAYER-003 | L4 | EP8 | allgather_hccl | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-faa01624ed3496df` | LAYER-003 | L4 | EP8 | allgather_hccl | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-fd64f1d9d6748020` | LAYER-003 | L4 | EP8 | allgather_hccl | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-552467d659a511e2` | LAYER-003 | L4 | EP8 | allgather_megatron | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-9e9bf7d80571c54e` | LAYER-003 | L4 | EP8 | allgather_megatron | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-34f182bf27d3e892` | LAYER-003 | L4 | EP8 | allgather_megatron | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-9397d1d7058fd53c` | LAYER-003 | L4 | EP8 | allgather_megatron | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-21298f051d939b55` | LAYER-003 | L4 | EP8 | allgather_overlap_mindspeed | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-271eb579cccb5842` | LAYER-003 | L4 | EP8 | allgather_overlap_mindspeed | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-0a50484550ec447f` | LAYER-003 | L4 | EP8 | allgather_overlap_mindspeed | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-8f604ea2c0345998` | LAYER-003 | L4 | EP8 | allgather_overlap_mindspeed | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-c7057dd8bcec74bd` | LAYER-003 | L4 | EP8 | alltoall_fsdpturbo | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-fad9fde1c37a0d90` | LAYER-003 | L4 | EP8 | alltoall_fsdpturbo | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-32103081e2685089` | LAYER-003 | L4 | EP8 | alltoall_fsdpturbo | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-dd1b8adb9ea8e46a` | LAYER-003 | L4 | EP8 | alltoall_fsdpturbo | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-f80d8679d3d91950` | LAYER-003 | L4 | EP8 | alltoall_hccl | operator | variant=fixed_owner | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-0ec8d5222ae2f1d9` | LAYER-003 | L4 | EP8 | alltoall_megatron | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-7e825a585e6ac254` | LAYER-003 | L4 | EP8 | alltoall_megatron | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-c263d30a9745b510` | LAYER-003 | L4 | EP8 | alltoall_megatron | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-d8b0c887a79c2ebd` | LAYER-003 | L4 | EP8 | alltoall_megatron | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-211fc9238eec3ff4` | LAYER-003 | L4 | EP8 | alltoallv_gmm_cann | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-532de815667eb0c0` | LAYER-003 | L4 | EP8 | alltoallv_gmm_cann | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-03d2ce386bab846b` | LAYER-003 | L4 | EP8 | alltoallv_gmm_cann | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-7b2756fcb8b7e743` | LAYER-003 | L4 | EP8 | alltoallv_gmm_cann | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-0366b1fec10d2cbe` | LAYER-003 | L4 | EP8 | alltoallv_quant_gmm_cann | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-1e4e6485840941f3` | LAYER-003 | L4 | EP8 | alltoallv_quant_gmm_cann | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-43373631cccba303` | LAYER-003 | L4 | EP8 | alltoallv_quant_gmm_cann | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-98961f07dd88d9fd` | LAYER-003 | L4 | EP8 | alltoallv_quant_gmm_cann | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-19f68c04aecbd4c1` | LAYER-003 | L4 | EP8 | chunkmoe_fsdpturbo | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-a8c2cb5ae209009c` | LAYER-003 | L4 | EP8 | chunkmoe_fsdpturbo | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-7c96ae269a534130` | LAYER-003 | L4 | EP8 | chunkmoe_fsdpturbo | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-ef19680e6e861c80` | LAYER-003 | L4 | EP8 | chunkmoe_fsdpturbo | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-3c6546958296d169` | LAYER-003 | L4 | EP8 | deepep_ascend | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-eded354836b6a0a7` | LAYER-003 | L4 | EP8 | deepep_ascend | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-76b2f82f9652eb1b` | LAYER-003 | L4 | EP8 | deepep_ascend | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-dbcf4cb47a537068` | LAYER-003 | L4 | EP8 | deepep_ascend | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-1d45ec89b15604a6` | LAYER-003 | L4 | EP8 | deepep_cann | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-94d47ff053ae8054` | LAYER-003 | L4 | EP8 | deepep_cann | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-47244b25aa12fdcd` | LAYER-003 | L4 | EP8 | deepep_cann | operator | variant=cached_plan | unsupported | adapter requires routing from ['balanced'] | - |
| `LAYER-003-9e219ec8bca1d627` | LAYER-003 | L4 | EP8 | deepep_cann | operator | variant=fresh_plan | unsupported | adapter requires routing from ['balanced'] | - |
| `LAYER-003-889cd3bbae3b35aa` | LAYER-003 | L4 | EP8 | deepep_direct_lueelu | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-e016f5f328c37db9` | LAYER-003 | L4 | EP8 | deepep_direct_lueelu | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-2fd87f570d4abf4f` | LAYER-003 | L4 | EP8 | deepep_direct_lueelu | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-b61896315a0ddf69` | LAYER-003 | L4 | EP8 | deepep_direct_lueelu | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-32ad1bbe730e8d13` | LAYER-003 | L4 | EP8 | deepep_lueelu | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-f38fe6411e2cc152` | LAYER-003 | L4 | EP8 | deepep_lueelu | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-71cdc04316558681` | LAYER-003 | L4 | EP8 | deepep_lueelu | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-f2067ac0c160b9cd` | LAYER-003 | L4 | EP8 | deepep_lueelu | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-5de9c2cc05626da1` | LAYER-003 | L4 | EP8 | deepep_sglang | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-862a88bfbda5df73` | LAYER-003 | L4 | EP8 | deepep_sglang | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-750e98260fa4e486` | LAYER-003 | L4 | EP8 | deepep_sglang | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-9bc5480aa2d3b91b` | LAYER-003 | L4 | EP8 | deepep_sglang | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-e939a5eb0296cefe` | LAYER-003 | L4 | EP8 | domino_fsdpturbo | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-e9c7ce2d906f3e1e` | LAYER-003 | L4 | EP8 | domino_fsdpturbo | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-d9408727ba571bd0` | LAYER-003 | L4 | EP8 | domino_fsdpturbo | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-de598b91ae6d8bf2` | LAYER-003 | L4 | EP8 | domino_fsdpturbo | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-2dd3192ebe520db4` | LAYER-003 | L4 | EP8 | ep_gmm_fused_lueelu | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-c54925a1cb0f77bc` | LAYER-003 | L4 | EP8 | ep_gmm_fused_lueelu | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-07d637c461bc5855` | LAYER-003 | L4 | EP8 | ep_gmm_fused_lueelu | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-bade346076e01bf1` | LAYER-003 | L4 | EP8 | ep_gmm_fused_lueelu | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-29731e571bc6c981` | LAYER-003 | L4 | EP8 | fused_deep_moe_sglang | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-45a3f26cf654596f` | LAYER-003 | L4 | EP8 | fused_deep_moe_sglang | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-6753eec5f8089d0a` | LAYER-003 | L4 | EP8 | fused_deep_moe_sglang | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-9ea3075096a99266` | LAYER-003 | L4 | EP8 | fused_deep_moe_sglang | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-e19e86a072f15d4b` | LAYER-003 | L4 | EP8 | fused_fsdpturbo | operator | variant=cached_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-f19f47cc5ecfad79` | LAYER-003 | L4 | EP8 | fused_fsdpturbo | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |
| `LAYER-003-6e62805052a23fd4` | LAYER-003 | L4 | EP8 | fused_fsdpturbo | operator | variant=fresh_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-ff0f184a1287ce94` | LAYER-003 | L4 | EP8 | fused_fsdpturbo | operator | variant=cached_plan | unsupported | requested planner has no adapter implementation | - |
| `LAYER-003-3897eeffc4784206` | LAYER-003 | L4 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=fresh_plan | not_applicable | forward-only configuration selects a training case | - |

_200 of 375 task(s) are shown; the complete list is in `failure_summary.md`._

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
| COMM-012 | `COMM-012-0814187fefd5c2cf` | [metrics.json](../operators/alltoall_megatron/COMM-012-0814187fefd5c2cf/metrics.json), [correctness.json](../operators/alltoall_megatron/COMM-012-0814187fefd5c2cf/correctness.json), [status.json](../operators/alltoall_megatron/COMM-012-0814187fefd5c2cf/status.json), [config.yaml](../operators/alltoall_megatron/COMM-012-0814187fefd5c2cf/config.yaml), [samples.jsonl](../operators/alltoall_megatron/COMM-012-0814187fefd5c2cf/samples.jsonl) |
| COMM-012 | `COMM-012-0cf5ccf1fc78ed39` | [metrics.json](../operators/allgather_overlap_mindspeed/COMM-012-0cf5ccf1fc78ed39/metrics.json), [correctness.json](../operators/allgather_overlap_mindspeed/COMM-012-0cf5ccf1fc78ed39/correctness.json), [status.json](../operators/allgather_overlap_mindspeed/COMM-012-0cf5ccf1fc78ed39/status.json), [config.yaml](../operators/allgather_overlap_mindspeed/COMM-012-0cf5ccf1fc78ed39/config.yaml), [samples.jsonl](../operators/allgather_overlap_mindspeed/COMM-012-0cf5ccf1fc78ed39/samples.jsonl) |
| COMM-012 | `COMM-012-0ffea72d3181b471` | [metrics.json](../operators/deepep_sglang/COMM-012-0ffea72d3181b471/metrics.json), [correctness.json](../operators/deepep_sglang/COMM-012-0ffea72d3181b471/correctness.json), [status.json](../operators/deepep_sglang/COMM-012-0ffea72d3181b471/status.json), [config.yaml](../operators/deepep_sglang/COMM-012-0ffea72d3181b471/config.yaml), [samples.jsonl](../operators/deepep_sglang/COMM-012-0ffea72d3181b471/samples.jsonl) |
| COMM-012 | `COMM-012-1b41a7675177ab74` | [metrics.json](../operators/deepep_direct_lueelu/COMM-012-1b41a7675177ab74/metrics.json), [correctness.json](../operators/deepep_direct_lueelu/COMM-012-1b41a7675177ab74/correctness.json), [status.json](../operators/deepep_direct_lueelu/COMM-012-1b41a7675177ab74/status.json), [config.yaml](../operators/deepep_direct_lueelu/COMM-012-1b41a7675177ab74/config.yaml), [samples.jsonl](../operators/deepep_direct_lueelu/COMM-012-1b41a7675177ab74/samples.jsonl) |
| COMM-012 | `COMM-012-1b773b42af208ece` | [metrics.json](../operators/megamoe_cann/COMM-012-1b773b42af208ece/metrics.json), [correctness.json](../operators/megamoe_cann/COMM-012-1b773b42af208ece/correctness.json), [status.json](../operators/megamoe_cann/COMM-012-1b773b42af208ece/status.json), [config.yaml](../operators/megamoe_cann/COMM-012-1b773b42af208ece/config.yaml), [samples.jsonl](../operators/megamoe_cann/COMM-012-1b773b42af208ece/samples.jsonl) |

Layout: `operators/<backend>/<task_id>/` (or `baseline_results/...` for an L0 task). `metrics.json` is the complete result record; `samples.jsonl` is one line per iteration per rank; `routing_trace.json` is the routing summary the byte model used.

### 10.3 L0 evidence

_No L0 evidence file was written (this run has no L0 result to report)._

### 10.4 Profiler artifacts

_No profiler artifact was recorded for this run._

### 10.5 Logs

Controller and worker logs are under `../logs/`.

| Task | Log files |
| --- | --- |
| `COMM-012-1e4c947adf8075d1` | logs/COMM-012-1e4c947adf8075d1/e388201023f04ea4b825ffdb33fdc122/node-0.log |
| `COMM-012-336a09359823d8d5` | logs/COMM-012-336a09359823d8d5/beaeabf0fe194ff28d824c69fe8bd631/node-0.log |
| `LAYER-003-05c094bc8646c0fa` | logs/LAYER-003-05c094bc8646c0fa/3f478cb85ec64a51a398791c4be25cb6/node-0.log |
| `LAYER-003-6f43238848dadaa4` | logs/LAYER-003-6f43238848dadaa4/827d69b933bd4f1eb24d50c3b5766cbe/node-0.log |
| `LAYER-003-dbb34c5c755a6e8b` | logs/LAYER-003-dbb34c5c755a6e8b/44a6ee79b06a48d3971e13f61068a6e3/node-0.log |
| `LAYER-004-62cc703c69f7b346` | logs/LAYER-004-62cc703c69f7b346/b1ccbe5e9c0a4df794d9b551c39337fb/node-0.log |
| `LAYER-008-b45d641d18101ba9` | logs/LAYER-008-b45d641d18101ba9/1b9d1271e78f4c728baa7e2a77d8282f/node-0.log |

### 10.6 Charts

10 chart(s) generated, 4 skipped.

| Chart | File |
| --- | --- |
| expert-load-COMM-012-1e4c947adf8075d1 | [expert-load-COMM-012-1e4c947adf8075d1](charts/expert-load-COMM-012-1e4c947adf8075d1.png) |
| rank-load-COMM-012-1e4c947adf8075d1 | [rank-load-COMM-012-1e4c947adf8075d1](charts/rank-load-COMM-012-1e4c947adf8075d1.png) |
| traffic-COMM-012-1e4c947adf8075d1 | [traffic-COMM-012-1e4c947adf8075d1](charts/traffic-COMM-012-1e4c947adf8075d1.png) |
| expert-load-LAYER-003-05c094bc8646c0fa | [expert-load-LAYER-003-05c094bc8646c0fa](charts/expert-load-LAYER-003-05c094bc8646c0fa.png) |
| rank-load-LAYER-003-05c094bc8646c0fa | [rank-load-LAYER-003-05c094bc8646c0fa](charts/rank-load-LAYER-003-05c094bc8646c0fa.png) |
| traffic-LAYER-003-05c094bc8646c0fa | [traffic-LAYER-003-05c094bc8646c0fa](charts/traffic-LAYER-003-05c094bc8646c0fa.png) |
| expert-load-LAYER-008-b45d641d18101ba9 | [expert-load-LAYER-008-b45d641d18101ba9](charts/expert-load-LAYER-008-b45d641d18101ba9.png) |
| rank-load-LAYER-008-b45d641d18101ba9 | [rank-load-LAYER-008-b45d641d18101ba9](charts/rank-load-LAYER-008-b45d641d18101ba9.png) |
| traffic-LAYER-008-b45d641d18101ba9 | [traffic-LAYER-008-b45d641d18101ba9](charts/traffic-LAYER-008-b45d641d18101ba9.png) |
| peak-allocator | [peak-allocator](charts/peak-allocator.png) |

Charts that were not generated, with the reason:

- `backend-comparison`: no group has two or more valid backends; one backend is a measurement, not a comparison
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

- **Measure a second backend on LAYER-003, LAYER-004, LAYER-008 so the single measurement becomes a comparison.** — basis: section 5.2 lists 5 group(s) with one backend only.

### 11.3 Missing profiler data

- **Enable profiling (`benchmark.profiling.enabled: true`) and run the `profile` stage so device-level overlap and idle time can be analysed.** — basis: section 7 reports no profiler evidence.
