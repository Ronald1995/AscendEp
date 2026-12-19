# EP benchmark report — run `ep8-decode-20261217`

This is the main analysis report of one benchmark run. It is meant to be read on its own: it states the test scope, the task outcomes, the hardware baseline, the operator performance, the comparison and scaling verdicts, the failures and the evidence files. Specialty reports hold the detailed tables.

- Device: Ascend NPU
- EP size(s): EP8 · planned tasks: 128 · result records: 128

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
| Planned tasks | 128 |
| Result records | 128 |
| CANN | 9.2.1 |
| Git commit | dd099f9b6610e83133a2ad67bc1c3e847a113604 |

### 0.2 Task outcomes

| Status category | Tasks | Share of planned |
| --- | --- | --- |
| Passed | 43 | 33.6% |
| Unverified | 0 | 0% |
| Failed | 2 | 1.56% |
| Unsupported | 83 | 64.8% |
| Dependency Missing | 0 | 0% |
| Environment Unavailable | 0 | 0% |
| Source Unavailable | 0 | 0% |
| Not Run | 0 | 0% |
| Not Applicable | 0 | 0% |
| Blocked Topology | 0 | 0% |
| Missing | 0 | 0% |

_43 of 128 planned tasks produced a measurement; 2 failed, 83 unsupported, 0 blocked by a missing dependency or environment, 0 were never run and 0 have no result record at all._

### 0.3 Correctness

| Item | Value |
| --- | --- |
| Tasks that ran | 45 |
| Correctness checked | 43 |
| Correctness passed | 43 |
| Correctness pass rate | 100% |

### 0.4 Main performance findings

- COMM-001 · variant `default` · EP8 · output_ready timing: alltoall_hccl measured 1.36 ms P50 against allgather_hccl 2.05 ms (1.5x spread) under identical conditions.
- COMM-001 · variant `default` · EP8 · output_ready timing: mc2_dispatch_cann_v3 measured 0.428 ms P50 against deepep_ascend 19.9 ms (46.5x spread) under identical conditions.
- COMM-001 · variant `default` · EP8 · output_ready timing: deepep_direct_lueelu measured 1.29 ms P50 against deepep_lueelu 20 ms (15.5x spread) under identical conditions.
- COMM-003 · variant `default` · EP8 · output_ready timing: mc2_dispatch_cann_v1 measured 0.242 ms P50 against mc2_dispatch_cann 1.46 ms (6.02x spread) under identical conditions.
- COMM-003 · variant `default` · EP8 · output_ready timing: alltoall_hccl measured 0.329 ms P50 against allgather_hccl 0.514 ms (1.56x spread) under identical conditions.
- COMM-003 · variant `default` · EP8 · output_ready timing: deepep_lueelu measured 0.486 ms P50 against deepep_direct_lueelu 0.522 ms (1.07x spread) under identical conditions.
- 12 group(s) satisfy the comparison rule and are ranked in section 5.
- 4 group(s) contain a single measurement. A single measurement is reported as a measured value, never as a performance advantage.
- No scalability conclusion is possible: the run measured EP size EP8 only, and a scaling trend needs at least two EP sizes with the same case, backend, variant, model, workload semantics and timing boundary.
- L0 hardware baseline: no L0 task produced a result, so no hardware capability is claimed in this report.
- Communication/compute overlap is not verified: no parsed profiler artifact exists, so the report makes no device-level overlap claim.
- Highest measured throughput: 5.3e+05 source tokens/s on COMM-003 (mc2_dispatch_cann_v1, EP8) — a single-point measurement of this configuration.

### 0.5 Current performance bottlenecks

- Tail latency: MOE-001/alltoall_megatron has P95/P50 = 2.07 on 50 iteration(s). With few iterations a P95/P99 is a weak estimate and is reported as such, not as a reliable tail SLO.
- Rank imbalance: COMM-003/allgather_hccl has a coefficient of variation of 1.26 across rank maxima, so the slowest rank gates the step.
- Host submission overhead: on MOE-001/deepep_lueelu the host issue time is 99.8% of the measured P50. Host issue and host wait are reported separately; their sum is not device execution time.

### 0.6 Capabilities this run did not verify

- L0 (hardware baseline): no task passed, so this level has no verified performance result.
- L2 (communication / compute fusion): no task passed, so this level has no verified performance result.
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
| L1 (communication operators) | 16 | 0 | 0 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 64 |
| L3 (full MoE execution) | 25 | 0 | 2 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 32 |
| L4 (router, planner and training) | 2 | 0 | 0 | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 32 |

### 2.3 EP size coverage

| EP size | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EP8 | 43 | 0 | 2 | 83 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 128 |

### 2.4 Backend coverage

| Backend | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allgather_fsdpturbo | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| allgather_hccl | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| allgather_megatron | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| allgather_overlap_mindspeed | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| alltoall_fsdpturbo | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| alltoall_hccl | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| alltoall_megatron | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| alltoallv_gmm_cann | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| alltoallv_quant_gmm_cann | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| chunkmoe_fsdpturbo | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| deepep_ascend | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| deepep_cann | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| deepep_direct_lueelu | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| deepep_lueelu | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| deepep_sglang | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| domino_fsdpturbo | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| ep_gmm_fused_lueelu | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| fused_deep_moe_sglang | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| fused_fsdpturbo | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| mc2_combine_add_rmsnorm_cann | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| mc2_dispatch_cann | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| mc2_dispatch_cann_v1 | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| mc2_dispatch_cann_v3 | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| mc2_fsdpturbo | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| megamoe_cann | 0 | 0 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| megamoe_deepgemm_ascend | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| megamoe_fsdpturbo | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| megamoe_lueelu | 0 | 0 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| megamoe_td | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| moonep | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| moonep_dynamic_planner | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| moonep_server_dedup | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |

### 2.5 Case x EP size matrix

| Case | Level | Category | EP8 |
| --- | --- | --- | --- |
| COMM-001 | L1 | operator | passed |
| COMM-002 | L1 | operator | out_of_scope |
| COMM-003 | L1 | operator | passed |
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
| LAYER-001 | L4 | operator | passed |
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
| MOE-001 | L3 | operator | correctness_failed |
| MOE-002 | L3 | operator | out_of_scope |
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
| COMM-001 | unsupported | passed | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | passed | not_implemented | passed | passed | not_implemented | unsupported | unsupported | unsupported | unsupported | passed | passed | passed | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | not_implemented | unsupported | unsupported |
| COMM-003 | unsupported | passed | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | passed | not_implemented | passed | passed | not_implemented | unsupported | unsupported | unsupported | unsupported | unsupported | passed | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | not_implemented | unsupported | unsupported |
| LAYER-001 | unsupported | passed | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| MOE-001 | passed | passed | passed | passed | passed | passed | passed | passed | unsupported | passed | passed | passed | passed | passed | passed | passed | passed | passed | passed | unsupported | passed | passed | unsupported | passed | correctness_failed | passed | passed | correctness_failed | passed | passed | unsupported | unsupported |

A cell is the worst status of that case/backend pair across EP sizes; the EP list is shown when more than one EP size contributed.

### 2.7 Variant coverage

| Item | Count |
| --- | --- |
| Planned task variants | 128 |
| Result records | 128 |
| Matched variants | 128 |
| Missing variants | 0 |
| Measured variants | 43 |

| Level | Variants | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 (communication operators) | 64 | 16 | 0 | 0 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| L3 (full MoE execution) | 32 | 25 | 0 | 2 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| L4 (router, planner and training) | 32 | 2 | 0 | 0 | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### 2.8 Coverage metrics

| Metric | Value | Counts | What it means |
| --- | --- | --- | --- |
| Planning | 100.0% | 128 / 128 planned | the matrix contains the requirement |
| Execution | 35.2% | 45 / 128 applicable | the run reached it (`not_applicable` leaves the denominator) |
| Correctness | 95.6% | 43 / 45 executed | the measurement passed its checks |
| Verified performance | 33.6% | 43 / 128 applicable | the mechanism was proven, not a fallback or `unverified` |


Status breakdown: `passed`=43, `failed`=2, `not_run`=83

### 2.9 Capability gaps

| Status | Points | Examples | Reason |
| --- | --- | --- | --- |
| `not_implemented` | 3 | COMM-003/deepep_cann, COMM-003/deepep_sglang, COMM-003/moonep | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. |
| `not_implemented` | 3 | COMM-001/deepep_cann, COMM-001/deepep_sglang, COMM-001/moonep | Native dispatch exists. Standalone layout validation is pending. |
| `unsupported` | 1 | COMM-003/mc2_combine_add_rmsnorm_cann | operation requires combine |
| `unsupported` | 20 | COMM-003/allgather_fsdpturbo, COMM-003/allgather_megatron, COMM-003/allgather_overlap_mindspeed, COMM-003/alltoall_fsdpturbo ... | operation requires combine, dispatch |
| `unsupported` | 1 | COMM-003/mc2_dispatch_cann_v3 | operation requires combine, which mc2_dispatch_cann_v3 does not implement on Ascend950 (combine declared for Ascend910_93) |
| `unsupported` | 20 | COMM-001/allgather_fsdpturbo, COMM-001/allgather_megatron, COMM-001/allgather_overlap_mindspeed, COMM-001/alltoall_fsdpturbo ... | operation requires dispatch |
| `unsupported` | 4 | MOE-001/alltoallv_quant_gmm_cann, MOE-001/mc2_combine_add_rmsnorm_cann, MOE-001/moonep_dynamic_planner, MOE-001/moonep_server_dedup | operation requires moe_forward |
| `unsupported` | 1 | MOE-001/mc2_dispatch_cann_v3 | operation requires moe_forward, which mc2_dispatch_cann_v3 does not implement on Ascend950 (moe_forward declared for Ascend910_93) |
| `unsupported` | 30 | LAYER-001/allgather_fsdpturbo, LAYER-001/allgather_megatron, LAYER-001/allgather_overlap_mindspeed, LAYER-001/alltoall_fsdpturbo ... | operation requires router_layer |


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
| COMM-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | allgather_hccl | EP8 | passed | 2.05 | 2.56 | 7.13 | 1.52 | 1.72 | 2.05 | 1.72 | 0.451 | 1.25 | 2 | 0.0148 |
| COMM-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoall_hccl | EP8 | passed | 1.36 | 2.15 | 4.49 | 1.33 | 1.35 | 1.36 | 1.35 | 0.459 | 1.58 | 1.25 | 0.0164 |
| COMM-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_ascend | EP8 | passed | 19.9 | 22.6 | 23.9 | 19.5 | 19.6 | 19.9 | 19.6 | 0.0772 | 1.14 | 19.7 | 0.156 |
| COMM-001 | deepep_cann | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_direct_lueelu | EP8 | passed | 1.29 | 1.39 | 1.59 | 1.11 | 1.19 | 1.29 | 1.19 | 0.0563 | 1.08 | 1.07 | 0.154 |
| COMM-001 | deepep_lueelu | EP8 | passed | 20 | 23 | 24.1 | 19.6 | 19.7 | 20 | 19.7 | 0.0733 | 1.15 | 19.7 | 0.165 |
| COMM-001 | deepep_sglang | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_combine_add_rmsnorm_cann | EP8 | passed | 1.5 | 1.68 | 3.97 | 1.43 | 1.46 | 1.5 | 1.46 | 0.326 | 1.12 | 1.46 | 0.0135 |
| COMM-001 | mc2_dispatch_cann | EP8 | passed | 1.46 | 1.52 | 1.54 | 1.4 | 1.42 | 1.46 | 1.42 | 0.0183 | 1.04 | 1.42 | 0.0116 |
| COMM-001 | mc2_dispatch_cann_v1 | EP8 | passed | 0.47 | 0.505 | 0.508 | 0.418 | 0.439 | 0.47 | 0.439 | 0.0322 | 1.08 | 0.432 | 0.00795 |
| COMM-001 | mc2_dispatch_cann_v3 | EP8 | passed | 0.428 | 0.476 | 0.507 | 0.395 | 0.412 | 0.428 | 0.412 | 0.054 | 1.11 | 0.395 | 0.00779 |
| COMM-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | moonep | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | allgather_hccl | EP8 | passed | 0.514 | 0.609 | 3.55 | 0.486 | 0.499 | 0.514 | 0.499 | 1.26 | 1.18 | 0.408 | 0.00868 |
| COMM-003 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | alltoall_hccl | EP8 | passed | 0.329 | 0.35 | 0.359 | 0.305 | 0.315 | 0.329 | 0.315 | 0.0297 | 1.06 | 0.246 | 0.0084 |
| COMM-003 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | deepep_ascend | EP8 | passed | 0.504 | 0.601 | 3.25 | 0.408 | 0.466 | 0.504 | 0.466 | 0.888 | 1.19 | 0.442 | 0.0184 |
| COMM-003 | deepep_cann | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | deepep_direct_lueelu | EP8 | passed | 0.522 | 0.577 | 0.672 | 0.417 | 0.467 | 0.522 | 0.467 | 0.0703 | 1.11 | 0.456 | 0.0183 |
| COMM-003 | deepep_lueelu | EP8 | passed | 0.486 | 0.509 | 0.516 | 0.401 | 0.444 | 0.486 | 0.444 | 0.0223 | 1.05 | 0.427 | 0.014 |
| COMM-003 | deepep_sglang | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | mc2_dispatch_cann | EP8 | passed | 1.46 | 1.49 | 1.5 | 1.42 | 1.43 | 1.46 | 1.43 | 0.014 | 1.03 | 1.41 | 0.00907 |
| COMM-003 | mc2_dispatch_cann_v1 | EP8 | passed | 0.242 | 0.298 | 0.386 | 0.22 | 0.233 | 0.242 | 0.233 | 0.133 | 1.23 | 0.157 | 0.00327 |
| COMM-003 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | moonep | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-003 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COMM-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | allgather_hccl | EP8 | passed | 6.25e+04 | 6.27 | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoall_hccl | EP8 | passed | 9.39e+04 | 7.07 | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_ascend | EP8 | passed | 6.43e+03 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | deepep_cann | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_direct_lueelu | EP8 | passed | 9.93e+04 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | deepep_lueelu | EP8 | passed | 6.41e+03 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | deepep_sglang | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_combine_add_rmsnorm_cann | EP8 | passed | 8.53e+04 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | mc2_dispatch_cann | EP8 | passed | 8.77e+04 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | mc2_dispatch_cann_v1 | EP8 | passed | 2.73e+05 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | mc2_dispatch_cann_v3 | EP8 | passed | 2.99e+05 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | moonep | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | allgather_hccl | EP8 | passed | 2.49e+05 | 150 | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-003 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | alltoall_hccl | EP8 | passed | 3.89e+05 | 29.3 | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-003 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | deepep_ascend | EP8 | passed | 2.54e+05 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-003 | deepep_cann | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | deepep_direct_lueelu | EP8 | passed | 2.45e+05 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-003 | deepep_lueelu | EP8 | passed | 2.63e+05 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-003 | deepep_sglang | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | mc2_dispatch_cann | EP8 | passed | 8.79e+04 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-003 | mc2_dispatch_cann_v1 | EP8 | passed | 5.3e+05 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-003 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | moonep | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-003 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |

### 4.2 L2 (communication / compute fusion)

_No L2 task was planned for this run, so this level is out of scope._

### 4.3 L3 (full MoE execution)

#### Latency

| Case | Operator | EP | Status | P50 ms | P95 ms | P99 ms | Rank min ms | Rank mean ms | Rank max ms | Rank avg P50 ms | CV | P95/P50 | Host issue ms | Host wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MOE-001 | allgather_fsdpturbo | EP8 | passed | 1.51 | 1.58 | 1.65 | 1.48 | 1.49 | 1.51 | 1.49 | 0.0324 | 1.05 | 1.39 | 0.00209 |
| MOE-001 | allgather_hccl | EP8 | passed | 3.7 | 3.81 | 3.86 | 3.67 | 3.69 | 3.7 | 3.69 | 0.0208 | 1.03 | 3.61 | 0.00302 |
| MOE-001 | allgather_megatron | EP8 | passed | 2.07 | 2.29 | 2.7 | 2.05 | 2.06 | 2.07 | 2.06 | 0.0628 | 1.11 | 1.99 | 0.00367 |
| MOE-001 | allgather_overlap_mindspeed | EP8 | passed | 2.48 | 2.8 | 3.42 | 2.46 | 2.47 | 2.48 | 2.47 | 0.0894 | 1.13 | 2.43 | 0.00571 |
| MOE-001 | alltoall_fsdpturbo | EP8 | passed | 2.18 | 2.71 | 3.68 | 1.96 | 2.06 | 2.18 | 2.06 | 0.141 | 1.24 | 2.13 | 0.00289 |
| MOE-001 | alltoall_hccl | EP8 | passed | 2.6 | 2.82 | 3.14 | 2.57 | 2.59 | 2.6 | 2.59 | 0.0488 | 1.09 | 2.53 | 0.00201 |
| MOE-001 | alltoall_megatron | EP8 | passed | 2.7 | 5.58 | 7.77 | 2.6 | 2.62 | 2.7 | 2.62 | 0.384 | 2.07 | 2.65 | 0.00428 |
| MOE-001 | alltoallv_gmm_cann | EP8 | passed | 2.05 | 2.1 | 2.13 | 1.96 | 2.01 | 2.05 | 2.01 | 0.0188 | 1.03 | 0.946 | 0.00273 |
| MOE-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | chunkmoe_fsdpturbo | EP8 | passed | 1.84 | 3 | 3.48 | 1.79 | 1.8 | 1.84 | 1.8 | 0.198 | 1.63 | 1.81 | 0.00194 |
| MOE-001 | deepep_ascend | EP8 | passed | 20 | 25.2 | 27.6 | 19.8 | 19.9 | 20 | 19.9 | 0.108 | 1.26 | 20 | 0.0107 |
| MOE-001 | deepep_cann | EP8 | passed | 1.63 | 1.74 | 2.77 | 1.56 | 1.59 | 1.63 | 1.59 | 0.141 | 1.07 | 1.6 | 0.00172 |
| MOE-001 | deepep_direct_lueelu | EP8 | passed | 2.67 | 2.72 | 2.83 | 2.44 | 2.5 | 2.67 | 2.5 | 0.0214 | 1.02 | 2.57 | 0.0102 |
| MOE-001 | deepep_lueelu | EP8 | passed | 21.2 | 23.4 | 25.9 | 21 | 21.1 | 21.2 | 21.1 | 0.0803 | 1.11 | 21.1 | 0.00777 |
| MOE-001 | deepep_sglang | EP8 | passed | 2.05 | 2.11 | 2.27 | 2.02 | 2.04 | 2.05 | 2.04 | 0.0239 | 1.03 | 1.97 | 0.00194 |
| MOE-001 | domino_fsdpturbo | EP8 | passed | 2.6 | 4.06 | 4.42 | 2.53 | 2.56 | 2.6 | 2.56 | 0.178 | 1.56 | 2.56 | 0.00327 |
| MOE-001 | ep_gmm_fused_lueelu | EP8 | passed | 2.2 | 2.45 | 3.22 | 2.12 | 2.16 | 2.2 | 2.16 | 0.105 | 1.12 | 1.02 | 0.00261 |
| MOE-001 | fused_deep_moe_sglang | EP8 | passed | 0.32 | 0.34 | 0.379 | 0.292 | 0.31 | 0.32 | 0.31 | 0.0466 | 1.06 | 0.139 | 0.00164 |
| MOE-001 | fused_fsdpturbo | EP8 | passed | 1.29 | 1.33 | 1.37 | 1.23 | 1.25 | 1.29 | 1.25 | 0.0174 | 1.03 | 1.25 | 0.00258 |
| MOE-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_dispatch_cann | EP8 | passed | 3.5 | 3.55 | 3.91 | 3.42 | 3.45 | 3.5 | 3.45 | 0.0253 | 1.02 | 3.46 | 0.00217 |
| MOE-001 | mc2_dispatch_cann_v1 | EP8 | passed | 1.67 | 2.07 | 2.56 | 1.65 | 1.66 | 1.67 | 1.66 | 0.113 | 1.24 | 1.61 | 0.00167 |
| MOE-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_fsdpturbo | EP8 | passed | 2.01 | 2.27 | 3.49 | 1.93 | 1.97 | 2.01 | 1.97 | 0.167 | 1.13 | 0.941 | 0.00241 |
| MOE-001 | megamoe_cann | EP8 | correctness_failed | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_deepgemm_ascend | EP8 | passed | 0.341 | 0.608 | 0.697 | 0.313 | 0.332 | 0.341 | 0.332 | 0.248 | 1.78 | 0.243 | 0.00148 |
| MOE-001 | megamoe_fsdpturbo | EP8 | passed | 0.767 | 0.907 | 1.19 | 0.739 | 0.76 | 0.767 | 0.76 | 0.122 | 1.18 | 0.546 | 0.00182 |
| MOE-001 | megamoe_lueelu | EP8 | correctness_failed | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_td | EP8 | passed | 3.58 | 3.85 | 6.98 | 3.5 | 3.53 | 3.58 | 3.53 | 0.224 | 1.08 | 2.67 | 0.002 |
| MOE-001 | moonep | EP8 | passed | 2.42 | 2.87 | 3.74 | 2.4 | 2.41 | 2.42 | 2.41 | 0.114 | 1.18 | 2.38 | 0.00188 |
| MOE-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MOE-001 | allgather_fsdpturbo | EP8 | passed | 8.5e+04 | N/A (no bandwidth model for this case) | 67.4 | - | passed | 50 | output_ready | - |
| MOE-001 | allgather_hccl | EP8 | passed | 3.46e+04 | N/A (no bandwidth model for this case) | 27.4 | - | passed | 50 | output_ready | - |
| MOE-001 | allgather_megatron | EP8 | passed | 6.18e+04 | N/A (no bandwidth model for this case) | 49 | - | passed | 50 | output_ready | - |
| MOE-001 | allgather_overlap_mindspeed | EP8 | passed | 5.16e+04 | N/A (no bandwidth model for this case) | 40.9 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoall_fsdpturbo | EP8 | passed | 5.88e+04 | N/A (no bandwidth model for this case) | 46.6 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoall_hccl | EP8 | passed | 4.93e+04 | N/A (no bandwidth model for this case) | 39.1 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoall_megatron | EP8 | passed | 4.74e+04 | N/A (no bandwidth model for this case) | 37.6 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoallv_gmm_cann | EP8 | passed | 6.25e+04 | N/A (no bandwidth model for this case) | 49.6 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | chunkmoe_fsdpturbo | EP8 | passed | 6.95e+04 | N/A (no bandwidth model for this case) | 55.1 | - | passed | 50 | output_ready | - |
| MOE-001 | deepep_ascend | EP8 | passed | 6.38e+03 | N/A (no bandwidth model for this case) | 5.06 | - | passed | 50 | output_ready | - |
| MOE-001 | deepep_cann | EP8 | passed | 7.88e+04 | N/A (no bandwidth model for this case) | 62.4 | - | passed | 50 | output_ready | - |
| MOE-001 | deepep_direct_lueelu | EP8 | passed | 4.79e+04 | N/A (no bandwidth model for this case) | 38 | - | passed | 50 | output_ready | - |
| MOE-001 | deepep_lueelu | EP8 | passed | 6.04e+03 | N/A (no bandwidth model for this case) | 4.79 | - | passed | 50 | output_ready | - |
| MOE-001 | deepep_sglang | EP8 | passed | 6.25e+04 | N/A (no bandwidth model for this case) | 49.5 | - | passed | 50 | output_ready | - |
| MOE-001 | domino_fsdpturbo | EP8 | passed | 4.91e+04 | N/A (no bandwidth model for this case) | 39 | - | passed | 50 | output_ready | - |
| MOE-001 | ep_gmm_fused_lueelu | EP8 | passed | 5.82e+04 | N/A (no bandwidth model for this case) | 46.1 | - | passed | 50 | output_ready | - |
| MOE-001 | fused_deep_moe_sglang | EP8 | passed | 4e+05 | N/A (no bandwidth model for this case) | 317 | - | passed | 50 | output_ready | - |
| MOE-001 | fused_fsdpturbo | EP8 | passed | 9.92e+04 | N/A (no bandwidth model for this case) | 78.6 | - | passed | 50 | output_ready | - |
| MOE-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_dispatch_cann | EP8 | passed | 3.66e+04 | N/A (no bandwidth model for this case) | 29 | - | passed | 50 | output_ready | - |
| MOE-001 | mc2_dispatch_cann_v1 | EP8 | passed | 7.66e+04 | N/A (no bandwidth model for this case) | 60.7 | - | passed | 50 | output_ready | - |
| MOE-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_fsdpturbo | EP8 | passed | 6.37e+04 | N/A (no bandwidth model for this case) | 50.5 | - | passed | 50 | output_ready | - |
| MOE-001 | megamoe_cann | EP8 | correctness_failed | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_deepgemm_ascend | EP8 | passed | 3.75e+05 | N/A (no bandwidth model for this case) | 297 | - | passed | 50 | output_ready | - |
| MOE-001 | megamoe_fsdpturbo | EP8 | passed | 1.67e+05 | N/A (no bandwidth model for this case) | 132 | - | passed | 50 | output_ready | - |
| MOE-001 | megamoe_lueelu | EP8 | correctness_failed | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_td | EP8 | passed | 3.57e+04 | N/A (no bandwidth model for this case) | 28.3 | - | passed | 50 | output_ready | - |
| MOE-001 | moonep | EP8 | passed | 5.28e+04 | N/A (no bandwidth model for this case) | 41.9 | - | passed | 50 | output_ready | - |
| MOE-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |

### 4.4 L4 (router, planner and training)

#### Latency

| Case | Operator | EP | Status | P50 ms | P95 ms | P99 ms | Rank min ms | Rank mean ms | Rank max ms | Rank avg P50 ms | CV | P95/P50 | Host issue ms | Host wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAYER-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | allgather_hccl | EP8 | passed | 3.79 | 3.93 | 4.47 | 3.76 | 3.79 | 3.79 | 3.79 | 0.0458 | 1.04 | 3.67 | 0.00211 |
| LAYER-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-001 | alltoall_hccl | EP8 | passed | 2.65 | 2.85 | 3.07 | 2.64 | 2.65 | 2.65 | 2.65 | 0.0387 | 1.07 | 2.59 | 0.0017 |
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

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAYER-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | allgather_hccl | EP8 | passed | 3.37e+04 | N/A (no bandwidth model for this case) | 26.7 | - | passed | 50 | output_ready | - |
| LAYER-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-001 | alltoall_hccl | EP8 | passed | 4.82e+04 | N/A (no bandwidth model for this case) | 38.2 | - | passed | 50 | output_ready | - |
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

## 5. Backend Comparison

The comparison rule is stated once, in `analysis/comparability.py`: two results are comparable only when case, benchmark level, operation, case parameters, device/NPU/CANN environment, topology, EP/TP size, model, per-rank workload, routing trace, timing boundary, dedup/load-balance state, **completion semantics** and the **numeric path** all match. Speedups are computed only inside such a group.

### Comparison groups

#### Group 1: `COMM-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 16 x 16 x 16 x 16 x 16 x 16 x 16 x 16; routing `balanced`; seed 42; routing trace `8142e44e6af5b1a92938464bda3b8a1faaccda362c392b3a50d47b3b4b1cc012`; completion `remote_visible`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_hccl=1, alltoall_hccl=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoall_hccl | communication_plus_gmm | shared_gmm | operator_alltoall_hccl | - | 1.36 | 2.15 | 93925.789820499 | 7.07 | N/A (no compute model for this case) | 50 | 1.5 | 0% | 0 | remote_visible |
| allgather_hccl | communication_plus_gmm | shared_gmm | operator_allgather_hccl | - | 2.05 | 2.56 | 62512.07203344201 | 6.27 | N/A (no compute model for this case) | 50 | 1 | 50.3% | 0.685 | remote_visible |

Spread between fastest and slowest backend: 1.5x. Backend IDs of this group: allgather_hccl, alltoall_hccl.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 2: `COMM-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 16 x 16 x 16 x 16 x 16 x 16 x 16 x 16; routing `balanced`; seed 42; routing trace `8142e44e6af5b1a92938464bda3b8a1faaccda362c392b3a50d47b3b4b1cc012`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_ascend=1, mc2_dispatch_cann=1, mc2_dispatch_cann_v1=1, mc2_dispatch_cann_v3=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mc2_dispatch_cann_v3 | communication_plus_gmm | shared_gmm | mc2_v3_legacy | 68a67e130417 | 0.428 | 0.476 | 298898.163294138 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 46.5 | 0% | 0 | local_complete |
| mc2_dispatch_cann_v1 | communication_plus_gmm | shared_gmm | operator_mc2_dispatch_cann_v1 | c83e36b808c4 | 0.47 | 0.505 | 272532.35789460235 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 42.4 | 9.67% | 0.0414 | local_complete |
| mc2_dispatch_cann | communication_plus_gmm | shared_gmm | operator_mc2_dispatch_cann | 24ff84d3ab8c | 1.46 | 1.52 | 87686.72820265498 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 13.6 | 241% | 1.03 | local_complete |
| deepep_ascend | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 19.9 | 22.6 | 6432.8315640952505 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 1 | 4.55e+03% | 19.5 | local_complete |

Spread between fastest and slowest backend: 46.5x. Backend IDs of this group: deepep_ascend, mc2_dispatch_cann, mc2_dispatch_cann_v1, mc2_dispatch_cann_v3.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 3: `COMM-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 16 x 16 x 16 x 16 x 16 x 16 x 16 x 16; routing `balanced`; seed 42; routing trace `8142e44e6af5b1a92938464bda3b8a1faaccda362c392b3a50d47b3b4b1cc012`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_direct_lueelu=1, deepep_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_direct_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 83252a54d236 | 1.29 | 1.39 | 99250.27274440187 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 15.5 | 0% | 0 | local_complete |
| deepep_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 20 | 23 | 6413.526287278027 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 1 | 1.45e+03% | 18.7 | local_complete |

Spread between fastest and slowest backend: 15.5x. Backend IDs of this group: deepep_direct_lueelu, deepep_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 4: `COMM-003` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 16 x 16 x 16 x 16 x 16 x 16 x 16 x 16; routing `balanced`; seed 42; routing trace `8142e44e6af5b1a92938464bda3b8a1faaccda362c392b3a50d47b3b4b1cc012`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_ascend=1, mc2_dispatch_cann=1, mc2_dispatch_cann_v1=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mc2_dispatch_cann_v1 | communication_plus_gmm | shared_gmm | operator_mc2_dispatch_cann_v1 | c83e36b808c4 | 0.242 | 0.298 | 529742.1231898753 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 6.02 | 0% | 0 | local_complete |
| deepep_ascend | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 0.504 | 0.601 | 254145.2479802402 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 2.89 | 108% | 0.262 | local_complete |
| mc2_dispatch_cann | communication_plus_gmm | shared_gmm | operator_mc2_dispatch_cann | 24ff84d3ab8c | 1.46 | 1.49 | 87935.55148471965 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 1 | 502% | 1.21 | local_complete |

Spread between fastest and slowest backend: 6.02x. Backend IDs of this group: deepep_ascend, mc2_dispatch_cann, mc2_dispatch_cann_v1.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 5: `COMM-003` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 16 x 16 x 16 x 16 x 16 x 16 x 16 x 16; routing `balanced`; seed 42; routing trace `8142e44e6af5b1a92938464bda3b8a1faaccda362c392b3a50d47b3b4b1cc012`; completion `remote_visible`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_hccl=1, alltoall_hccl=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoall_hccl | communication_plus_gmm | shared_gmm | operator_alltoall_hccl | - | 0.329 | 0.35 | 389068.39396822406 | 29.3 | N/A (no compute model for this case) | 50 | 1.56 | 0% | 0 | remote_visible |
| allgather_hccl | communication_plus_gmm | shared_gmm | operator_allgather_hccl | - | 0.514 | 0.609 | 248877.62026330474 | 150 | N/A (no compute model for this case) | 50 | 1 | 56.3% | 0.185 | remote_visible |

Spread between fastest and slowest backend: 1.56x. Backend IDs of this group: allgather_hccl, alltoall_hccl.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 6: `COMM-003` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 16 x 16 x 16 x 16 x 16 x 16 x 16 x 16; routing `balanced`; seed 42; routing trace `8142e44e6af5b1a92938464bda3b8a1faaccda362c392b3a50d47b3b4b1cc012`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_direct_lueelu=1, deepep_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 0.486 | 0.509 | 263475.3218309888 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 1.07 | 0% | 0 | local_complete |
| deepep_direct_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 83252a54d236 | 0.522 | 0.577 | 245357.14319943797 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 1 | 7.38% | 0.0359 | local_complete |

Spread between fastest and slowest backend: 1.07x. Backend IDs of this group: deepep_direct_lueelu, deepep_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 7: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 16 x 16 x 16 x 16 x 16 x 16 x 16 x 16; routing `balanced`; seed 42; routing trace `8142e44e6af5b1a92938464bda3b8a1faaccda362c392b3a50d47b3b4b1cc012`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_direct_lueelu=1, deepep_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_direct_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 83252a54d236 | 2.67 | 2.72 | 47910.53007948469 | N/A (no bandwidth model for this case) | 38 | 50 | 7.93 | 0% | 0 | local_complete |
| deepep_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 21.2 | 23.4 | 6039.586612001173 | N/A (no bandwidth model for this case) | 4.79 | 50 | 1 | 693% | 18.5 | local_complete |

Spread between fastest and slowest backend: 7.93x. Backend IDs of this group: deepep_direct_lueelu, deepep_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 8: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 16 x 16 x 16 x 16 x 16 x 16 x 16 x 16; routing `balanced`; seed 42; routing trace `8142e44e6af5b1a92938464bda3b8a1faaccda362c392b3a50d47b3b4b1cc012`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_ascend=1, deepep_cann=1, deepep_sglang=1, mc2_dispatch_cann=1, mc2_dispatch_cann_v1=1, moonep=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_cann | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 1.63 | 1.74 | 78754.49762013752 | N/A (no bandwidth model for this case) | 62.4 | 50 | 12.3 | 0% | 0 | local_complete |
| mc2_dispatch_cann_v1 | communication_plus_gmm | shared_gmm | operator_mc2_dispatch_cann_v1 | c83e36b808c4 | 1.67 | 2.07 | 76570.6403040333 | N/A (no bandwidth model for this case) | 60.7 | 50 | 12 | 2.85% | 0.0464 | local_complete |
| deepep_sglang | communication_plus_gmm | shared_gmm | deep_ep_sglang | 24ff84d3ab8c | 2.05 | 2.11 | 62501.99896529893 | N/A (no bandwidth model for this case) | 49.5 | 50 | 9.79 | 26% | 0.423 | local_complete |
| moonep | communication_plus_gmm | shared_gmm | moonep_npu | 24ff84d3ab8c | 2.42 | 2.87 | 52796.8295503855 | N/A (no bandwidth model for this case) | 41.9 | 50 | 8.27 | 49.2% | 0.799 | local_complete |
| mc2_dispatch_cann | communication_plus_gmm | shared_gmm | operator_mc2_dispatch_cann | 24ff84d3ab8c | 3.5 | 3.55 | 36618.44665693608 | N/A (no bandwidth model for this case) | 29 | 50 | 5.74 | 115% | 1.87 | local_complete |
| deepep_ascend | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 20 | 25.2 | 6384.422647183137 | N/A (no bandwidth model for this case) | 5.06 | 50 | 1 | 1.13e+03% | 18.4 | local_complete |

Spread between fastest and slowest backend: 12.3x. Backend IDs of this group: deepep_ascend, deepep_cann, deepep_sglang, mc2_dispatch_cann, mc2_dispatch_cann_v1, moonep.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 9: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 16 x 16 x 16 x 16 x 16 x 16 x 16 x 16; routing `balanced`; seed 42; routing trace `8142e44e6af5b1a92938464bda3b8a1faaccda362c392b3a50d47b3b4b1cc012`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend alltoallv_gmm_cann=1, chunkmoe_fsdpturbo=1, domino_fsdpturbo=1, ep_gmm_fused_lueelu=1, fused_fsdpturbo=1, mc2_fsdpturbo=1, megamoe_fsdpturbo=1, megamoe_td=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| megamoe_fsdpturbo | native_fused | fused_native | operator_megamoe_fsdpturbo | 24ff84d3ab8c | 0.767 | 0.907 | 166852.4203377458 | N/A (no bandwidth model for this case) | 132 | 50 | 4.67 | 0% | 0 | local_complete |
| fused_fsdpturbo | native_fused | fused_native | operator_fused_fsdpturbo | 24ff84d3ab8c | 1.29 | 1.33 | 99184.90157835724 | N/A (no bandwidth model for this case) | 78.6 | 50 | 2.78 | 68.2% | 0.523 | local_complete |
| chunkmoe_fsdpturbo | native_fused | fused_native | operator_chunkmoe_fsdpturbo | 24ff84d3ab8c | 1.84 | 3 | 69511.87458320028 | N/A (no bandwidth model for this case) | 55.1 | 50 | 1.95 | 140% | 1.07 | local_complete |
| mc2_fsdpturbo | native_fused | fused_native | operator_mc2_fsdpturbo | 24ff84d3ab8c | 2.01 | 2.27 | 63745.829441559144 | N/A (no bandwidth model for this case) | 50.5 | 50 | 1.78 | 162% | 1.24 | local_complete |
| alltoallv_gmm_cann | native_fused | fused_native | operator_alltoallv_gmm_cann | 24ff84d3ab8c | 2.05 | 2.1 | 62549.03441149789 | N/A (no bandwidth model for this case) | 49.6 | 50 | 1.75 | 167% | 1.28 | local_complete |
| ep_gmm_fused_lueelu | native_fused | fused_native | deep_ep_lueelu | 24ff84d3ab8c | 2.2 | 2.45 | 58164.81819177395 | N/A (no bandwidth model for this case) | 46.1 | 50 | 1.63 | 187% | 1.43 | local_complete |
| domino_fsdpturbo | native_fused | fused_native | operator_domino_fsdpturbo | 24ff84d3ab8c | 2.6 | 4.06 | 49137.18179835943 | N/A (no bandwidth model for this case) | 39 | 50 | 1.38 | 240% | 1.84 | local_complete |
| megamoe_td | native_fused | fused_native | operator_megamoe_td | 24ff84d3ab8c | 3.58 | 3.85 | 35716.29874228402 | N/A (no bandwidth model for this case) | 28.3 | 50 | 1 | 367% | 2.82 | local_complete |

Spread between fastest and slowest backend: 4.67x. Backend IDs of this group: alltoallv_gmm_cann, chunkmoe_fsdpturbo, domino_fsdpturbo, ep_gmm_fused_lueelu, fused_fsdpturbo, mc2_fsdpturbo, megamoe_fsdpturbo, megamoe_td.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 10: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 16 x 16 x 16 x 16 x 16 x 16 x 16 x 16; routing `balanced`; seed 42; routing trace `8142e44e6af5b1a92938464bda3b8a1faaccda362c392b3a50d47b3b4b1cc012`; completion `remote_visible`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_hccl=1, alltoall_hccl=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoall_hccl | communication_plus_gmm | shared_gmm | operator_alltoall_hccl | - | 2.6 | 2.82 | 49322.73716529898 | N/A (no bandwidth model for this case) | 39.1 | 50 | 1.43 | 0% | 0 | remote_visible |
| allgather_hccl | communication_plus_gmm | shared_gmm | operator_allgather_hccl | - | 3.7 | 3.81 | 34571.903279158534 | N/A (no bandwidth model for this case) | 27.4 | 50 | 1 | 42.7% | 1.11 | remote_visible |

Spread between fastest and slowest backend: 1.43x. Backend IDs of this group: allgather_hccl, alltoall_hccl.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 11: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 16 x 16 x 16 x 16 x 16 x 16 x 16 x 16; routing `balanced`; seed 42; routing trace `8142e44e6af5b1a92938464bda3b8a1faaccda362c392b3a50d47b3b4b1cc012`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_fsdpturbo=1, allgather_megatron=1, alltoall_fsdpturbo=1, alltoall_megatron=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allgather_fsdpturbo | native_framework | native_experts | operator_allgather_fsdpturbo | 24ff84d3ab8c | 1.51 | 1.58 | 85011.08464845923 | N/A (no bandwidth model for this case) | 67.4 | 50 | 1.79 | 0% | 0 | local_complete |
| allgather_megatron | native_framework | native_experts | megatron_core | 24ff84d3ab8c | 2.07 | 2.29 | 61781.30960931045 | N/A (no bandwidth model for this case) | 49 | 50 | 1.3 | 37.6% | 0.566 | local_complete |
| alltoall_fsdpturbo | native_framework | native_experts | operator_alltoall_fsdpturbo | 24ff84d3ab8c | 2.18 | 2.71 | 58815.069339750306 | N/A (no bandwidth model for this case) | 46.6 | 50 | 1.24 | 44.5% | 0.671 | local_complete |
| alltoall_megatron | native_framework | native_experts | megatron_core | 24ff84d3ab8c | 2.7 | 5.58 | 47433.29368824061 | N/A (no bandwidth model for this case) | 37.6 | 50 | 1 | 79.2% | 1.19 | local_complete |

Spread between fastest and slowest backend: 1.79x. Backend IDs of this group: allgather_fsdpturbo, allgather_megatron, alltoall_fsdpturbo, alltoall_megatron.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 12: `LAYER-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 16 x 16 x 16 x 16 x 16 x 16 x 16 x 16; routing `balanced`; seed 42; routing trace `e23465f71efd945b925063a63ac866fe93b16372c030abbd490ec67e7e9f0f1c`; completion `remote_visible`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_hccl=1, alltoall_hccl=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoall_hccl | communication_plus_gmm | shared_gmm | operator_alltoall_hccl | - | 2.65 | 2.85 | 48223.27375749721 | N/A (no bandwidth model for this case) | 38.2 | 50 | 1.43 | 0% | 0 | remote_visible |
| allgather_hccl | communication_plus_gmm | shared_gmm | operator_allgather_hccl | - | 3.79 | 3.93 | 33736.586576976544 | N/A (no bandwidth model for this case) | 26.7 | 50 | 1 | 42.9% | 1.14 | remote_visible |

Spread between fastest and slowest backend: 1.43x. Backend IDs of this group: allgather_hccl, alltoall_hccl.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

### Non-strict cross-numeric-path comparisons

The groups below put **different numeric paths** side by side. They are marked `strict: false`: the numbers were not measured under the same arithmetic, so this is not a same-condition comparison and no speedup is claimed from it.

| Case | Level | Numeric paths | Backends | Non-strict reason |
| --- | --- | --- | --- | --- |
| MOE-001 | L3 | mxfp8, mxfp8_mxfp4, undeclared | alltoallv_gmm_cann, chunkmoe_fsdpturbo, domino_fsdpturbo, ep_gmm_fused_lueelu, fused_deep_moe_sglang, fused_fsdpturbo, mc2_fsdpturbo, megamoe_deepgemm_ascend, megamoe_fsdpturbo, megamoe_td | cross-numeric-path comparison: numeric path undeclared vs mxfp8; not a same-condition comparison |

### Single measurements

| Case | Variant | EP | Timing | Backend | P50 ms | Throughput tok/s | Payload GB/s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COMM-001 | default | EP8 | output_ready | mc2_combine_add_rmsnorm_cann | 1.5 | 8.53e+04 | - | Single Measurement |
| MOE-001 | default | EP8 | output_ready | fused_deep_moe_sglang [mxfp8] | 0.32 | 4e+05 | - | Single Measurement |
| MOE-001 | default | EP8 | output_ready | megamoe_deepgemm_ascend [mxfp8_mxfp4] | 0.341 | 3.75e+05 | - | Single Measurement |
| MOE-001 | default | EP8 | output_ready | allgather_overlap_mindspeed | 2.48 | 5.16e+04 | - | Single Measurement |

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
| not_exposed | yes | 6 | the operator's overlap is only observable on a device timeline, and this task carries no parsed profiler artifact, so the interval intersection cannot be computed | MOE-001-02d7f6f33cb94f0f, MOE-001-4cb52a90f3278b34, MOE-001-648da6155d10f459 (+3 more) |
| not_measured | no | 18 | the operator declares no communication/compute overlap capability (implementation.overlap.capability is false), so there is nothing to measure | COMM-001-0adafe14594a8959, COMM-001-3001fb84741de0e7, COMM-001-a917b4ed340e609d (+15 more) |
| not_measured | yes | 19 | the operator declares a communication/compute overlap capability, but this task measured neither a serial/overlap pair nor a parsed profiler timeline | COMM-001-33cf975d5a4bbf19, COMM-001-44384c8efe33a671, COMM-001-921aa947bf446a67 (+16 more) |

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
- 43 task(s) carry measured P50/P95 latencies; they describe duration, not concurrency.

##### Conclusion

The report cannot state that communication and compute overlap in this run. A fused-latency gain, where present, is reported separately and is not the same quantity.

### Serial vs fused benchmark

_No serial/fused pair was measured under the same conditions, so no fusion gain is reported._

## 8. Load Balance and Planner

### Expert and rank distribution

| Case | Backend | EP | Source | Expert max/mean | Rank max/mean | Rank TX max/mean | Rank RX max/mean | Cross-server routes | Local route ratio | Rank dedup opportunity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COMM-001 | mc2_dispatch_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-001 | deepep_ascend | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-001 | deepep_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-001 | allgather_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-001 | deepep_direct_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-001 | mc2_dispatch_cann_v1 | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-001 | alltoall_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-001 | mc2_combine_add_rmsnorm_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-001 | mc2_dispatch_cann_v3 | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-003 | deepep_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-003 | deepep_direct_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-003 | mc2_dispatch_cann_v1 | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-003 | mc2_dispatch_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-003 | deepep_ascend | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-003 | allgather_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| COMM-003 | alltoall_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | 66.7% |
| LAYER-001 | allgather_hccl | EP8 | routing_trace | 1.38 | 1.14 | 1.03 | 1.1 | 0% | 13.9% | - |
| LAYER-001 | alltoall_hccl | EP8 | routing_trace | 1.38 | 1.14 | 1.03 | 1.1 | 0% | 13.9% | - |
| MOE-001 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | allgather_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | deepep_ascend | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | chunkmoe_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | allgather_overlap_mindspeed | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | allgather_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | allgather_megatron | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | deepep_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | deepep_sglang | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | fused_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | megamoe_td | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | mc2_dispatch_cann_v1 | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | fused_deep_moe_sglang | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | deepep_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | moonep | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | deepep_direct_lueelu | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | domino_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | megamoe_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | alltoall_hccl | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | mc2_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | mc2_dispatch_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | megamoe_deepgemm_ascend | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | alltoall_fsdpturbo | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | alltoall_megatron | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |
| MOE-001 | alltoallv_gmm_cann | EP8 | routing_trace | 1 | 1 | 1 | 1 | 0% | 12.5% | - |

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

85 task(s) did not produce a passing measurement (85 with a result record, 0 planned but missing). A `Missing` row has the planned request from the manifest and no result at all.

### Summary by category

| Category | Tasks |
| --- | --- |
| Failed | 2 |
| Unsupported | 83 |

### Task detail

| Task ID | Case | Level | EP | Backend | Category | Parameters | Status | Error reason | Log path |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `COMM-001-52875bd2da471a5c` | COMM-001 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-a3ded11c523eaa16` | COMM-001 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-0c5e975c4ed87282` | COMM-001 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-dc878112b3ec8d84` | COMM-001 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-35a991cde0ee12db` | COMM-001 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-a668e4487057b814` | COMM-001 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-20f0e17574dbea4b` | COMM-001 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-4ff003e35091c37b` | COMM-001 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-093b10a429bc2ae6` | COMM-001 | L1 | EP8 | deepep_cann | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-001-b5c7de875d5f2346` | COMM-001 | L1 | EP8 | deepep_sglang | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-001-2043b9d7a63160a1` | COMM-001 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-47ef9f7d98132275` | COMM-001 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-b237dac5560ad53f` | COMM-001 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-f3a48cb15cf06c70` | COMM-001 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-48982134728006e5` | COMM-001 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-64b3ef2b13f3bf3c` | COMM-001 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-064f7e508435688e` | COMM-001 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-dc27b127e0257575` | COMM-001 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-0263b117cb82f741` | COMM-001 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-f57bba3a6e769075` | COMM-001 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-9f0fa768df2360f4` | COMM-001 | L1 | EP8 | moonep | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-001-d934b5817be8e201` | COMM-001 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-2eee28cd17bd1389` | COMM-001 | L1 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-003-aaf0ff13e95cd9b3` | COMM-003 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-b6cf406cca93f009` | COMM-003 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-163efb1659d51da1` | COMM-003 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-f6706c3c301947ff` | COMM-003 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-10f58e35ec8788ae` | COMM-003 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-f3ebbc13fb4c67f4` | COMM-003 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-3fb54dddfe2fd586` | COMM-003 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-f7b55d545d68573d` | COMM-003 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-07777f781dae27bc` | COMM-003 | L1 | EP8 | deepep_cann | operator | variant=default | not_implemented | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-003-ffccdca0484ed5b8` | COMM-003 | L1 | EP8 | deepep_sglang | operator | variant=default | not_implemented | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-003-0796f1bd801276dc` | COMM-003 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-58a2a97001b7b99e` | COMM-003 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-df142949795c14fe` | COMM-003 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-92142d28fd98c1ae` | COMM-003 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-27be5a6000a6b114` | COMM-003 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | operation requires combine | - |
| `COMM-003-bdc7ede79ea9dd1f` | COMM-003 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | operation requires combine, which mc2_dispatch_cann_v3 does not implement on Ascend950 (combine declared for Ascend910_93) | - |
| `COMM-003-2fdf543f41b677d8` | COMM-003 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-ced1962276465001` | COMM-003 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-215d6a36708a780d` | COMM-003 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-e5c49b6b441b9dcc` | COMM-003 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-c87ea07b9f69b483` | COMM-003 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-a79bc50f003cc930` | COMM-003 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-acb92fdb5c35b679` | COMM-003 | L1 | EP8 | moonep | operator | variant=default | not_implemented | Native combine exists. Standalone layout validation is pending.; Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-003-cac4f35a16605cd2` | COMM-003 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `COMM-003-8807c9f1dd96a044` | COMM-003 | L1 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires combine, dispatch | - |
| `MOE-001-f5afcb78031de4ea` | MOE-001 | L3 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-001-35a3d553bc36b66d` | MOE-001 | L3 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-001-88b63eac2f356212` | MOE-001 | L3 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | operation requires moe_forward, which mc2_dispatch_cann_v3 does not implement on Ascend950 (moe_forward declared for Ascend910_93) | - |
| `MOE-001-fe719c02c92caf15` | MOE-001 | L3 | EP8 | megamoe_cann | operator | variant=default | correctness_failed | output: relative L2 0.0772845 exceeds 0.04 | logs/MOE-001-fe719c02c92caf15/bffdc3df55a646ffa860156a68666ecb/node-0.log, logs/MOE-001-fe719c02c92caf15/bffdc3df55a646ffa860156a68666ecb/rank-0-error.json (+7 more) |
| `MOE-001-8ac436746943506a` | MOE-001 | L3 | EP8 | megamoe_lueelu | operator | variant=default | correctness_failed | output: relative L2 0.0772845 exceeds 0.04 | logs/MOE-001-8ac436746943506a/4cd583ef95234594a54e27d2d2a97879/node-0.log, logs/MOE-001-8ac436746943506a/4cd583ef95234594a54e27d2d2a97879/rank-0-error.json (+7 more) |
| `MOE-001-a55c2b281b8b4f14` | MOE-001 | L3 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-001-b8a2c019b1d264cc` | MOE-001 | L3 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires moe_forward | - |
| `LAYER-001-2156a27e58372508` | LAYER-001 | L4 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-6fa939c55a1e2e09` | LAYER-001 | L4 | EP8 | allgather_megatron | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-41e64457fc0d6eea` | LAYER-001 | L4 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-9f6c9f71f88ce207` | LAYER-001 | L4 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-c408615f8910eebe` | LAYER-001 | L4 | EP8 | alltoall_megatron | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-5b32d2eda097a277` | LAYER-001 | L4 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-38fa4bd4f9515418` | LAYER-001 | L4 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-26ca7a8dabcfba94` | LAYER-001 | L4 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-f065ab6f4b68c63a` | LAYER-001 | L4 | EP8 | deepep_ascend | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-aaf4bf65accb746e` | LAYER-001 | L4 | EP8 | deepep_cann | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-ede523e8cddc771f` | LAYER-001 | L4 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-090e5c897beaf4b2` | LAYER-001 | L4 | EP8 | deepep_lueelu | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-fd1fadf4daa9ea16` | LAYER-001 | L4 | EP8 | deepep_sglang | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-4aad3af92afc8982` | LAYER-001 | L4 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-c4bef500cd43ff3f` | LAYER-001 | L4 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-229640a8baa33a0c` | LAYER-001 | L4 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-003eede562da0274` | LAYER-001 | L4 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-d39e20bda91e1aca` | LAYER-001 | L4 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-32181a7045f3c191` | LAYER-001 | L4 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-96f20555b2064265` | LAYER-001 | L4 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-a534111491be56df` | LAYER-001 | L4 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-0f3ebdab3a48de16` | LAYER-001 | L4 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-400a68eaa3c3515d` | LAYER-001 | L4 | EP8 | megamoe_cann | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-60a2c4a18e73efe8` | LAYER-001 | L4 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-4958b022fcbd4e98` | LAYER-001 | L4 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-0293ad59462924fa` | LAYER-001 | L4 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-ab6cb43421ff9aa2` | LAYER-001 | L4 | EP8 | megamoe_td | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-58686eb95ea4f151` | LAYER-001 | L4 | EP8 | moonep | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-16f623249213bf49` | LAYER-001 | L4 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires router_layer | - |
| `LAYER-001-4bc5df1bc9d275dc` | LAYER-001 | L4 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires router_layer | - |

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
| COMM-001 | `COMM-001-0263b117cb82f741` | [metrics.json](../operators/megamoe_lueelu/COMM-001-0263b117cb82f741/metrics.json), [correctness.json](../operators/megamoe_lueelu/COMM-001-0263b117cb82f741/correctness.json), [status.json](../operators/megamoe_lueelu/COMM-001-0263b117cb82f741/status.json), [config.yaml](../operators/megamoe_lueelu/COMM-001-0263b117cb82f741/config.yaml), [samples.jsonl](../operators/megamoe_lueelu/COMM-001-0263b117cb82f741/samples.jsonl) |
| COMM-001 | `COMM-001-064f7e508435688e` | [metrics.json](../operators/megamoe_deepgemm_ascend/COMM-001-064f7e508435688e/metrics.json), [correctness.json](../operators/megamoe_deepgemm_ascend/COMM-001-064f7e508435688e/correctness.json), [status.json](../operators/megamoe_deepgemm_ascend/COMM-001-064f7e508435688e/status.json), [config.yaml](../operators/megamoe_deepgemm_ascend/COMM-001-064f7e508435688e/config.yaml), [samples.jsonl](../operators/megamoe_deepgemm_ascend/COMM-001-064f7e508435688e/samples.jsonl) |
| COMM-001 | `COMM-001-093b10a429bc2ae6` | [metrics.json](../operators/deepep_cann/COMM-001-093b10a429bc2ae6/metrics.json), [correctness.json](../operators/deepep_cann/COMM-001-093b10a429bc2ae6/correctness.json), [status.json](../operators/deepep_cann/COMM-001-093b10a429bc2ae6/status.json), [config.yaml](../operators/deepep_cann/COMM-001-093b10a429bc2ae6/config.yaml), [samples.jsonl](../operators/deepep_cann/COMM-001-093b10a429bc2ae6/samples.jsonl) |
| COMM-001 | `COMM-001-0adafe14594a8959` | [metrics.json](../operators/mc2_dispatch_cann/COMM-001-0adafe14594a8959/metrics.json), [correctness.json](../operators/mc2_dispatch_cann/COMM-001-0adafe14594a8959/correctness.json), [status.json](../operators/mc2_dispatch_cann/COMM-001-0adafe14594a8959/status.json), [config.yaml](../operators/mc2_dispatch_cann/COMM-001-0adafe14594a8959/config.yaml), [samples.jsonl](../operators/mc2_dispatch_cann/COMM-001-0adafe14594a8959/samples.jsonl) |
| COMM-001 | `COMM-001-0c5e975c4ed87282` | [metrics.json](../operators/allgather_overlap_mindspeed/COMM-001-0c5e975c4ed87282/metrics.json), [correctness.json](../operators/allgather_overlap_mindspeed/COMM-001-0c5e975c4ed87282/correctness.json), [status.json](../operators/allgather_overlap_mindspeed/COMM-001-0c5e975c4ed87282/status.json), [config.yaml](../operators/allgather_overlap_mindspeed/COMM-001-0c5e975c4ed87282/config.yaml), [samples.jsonl](../operators/allgather_overlap_mindspeed/COMM-001-0c5e975c4ed87282/samples.jsonl) |

Layout: `operators/<backend>/<task_id>/` (or `baseline_results/...` for an L0 task). `metrics.json` is the complete result record; `samples.jsonl` is one line per iteration per rank; `routing_trace.json` is the routing summary the byte model used.

### 10.3 L0 evidence

_No L0 evidence file was written (this run has no L0 result to report)._

### 10.4 Profiler artifacts

_No profiler artifact was recorded for this run._

### 10.5 Logs

Controller and worker logs are under `../logs/`.

| Task | Log files |
| --- | --- |
| `COMM-001-0adafe14594a8959` | logs/COMM-001-0adafe14594a8959/2b0680d0856c4e75a47ecc2bd1ae20eb/node-0.log |
| `COMM-001-3001fb84741de0e7` | logs/COMM-001-3001fb84741de0e7/3820b7fe1752450faaf5cf8f6c6288ac/node-0.log |
| `COMM-001-33cf975d5a4bbf19` | logs/COMM-001-33cf975d5a4bbf19/b544cb216189447598126f07de83720f/node-0.log |
| `COMM-001-44384c8efe33a671` | logs/COMM-001-44384c8efe33a671/a87932bd97134278996333d21df85979/node-0.log |
| `COMM-001-921aa947bf446a67` | logs/COMM-001-921aa947bf446a67/60d535e3d96e4a318d61d75aa6683ed0/node-0.log |
| `COMM-001-a917b4ed340e609d` | logs/COMM-001-a917b4ed340e609d/20afe657bf09411eb18bff0f553041ad/node-0.log |
| `COMM-001-d59954bd85f640b1` | logs/COMM-001-d59954bd85f640b1/6d28e9bd5ebf4c0baa727aec624f6257/node-0.log |
| `COMM-001-d9ca949dd75ef3c5` | logs/COMM-001-d9ca949dd75ef3c5/a012d3e1bac1478ab2eec766bec23046/node-0.log |
| `COMM-001-f276f08181bfa158` | logs/COMM-001-f276f08181bfa158/d53c783594d94b9ea552195279e63b7a/node-0.log |
| `COMM-003-25ed70dd46db02f3` | logs/COMM-003-25ed70dd46db02f3/df8a393eacfa4a32bba8e9b46a62066c/node-0.log |
| `COMM-003-428aa0ac19ddcbbb` | logs/COMM-003-428aa0ac19ddcbbb/e5bffeb1211b467f84e8e9787b2eecdc/node-0.log |
| `COMM-003-61c5a299a1fa920c` | logs/COMM-003-61c5a299a1fa920c/5511c692fb0b450caa5600fe3be63fa7/node-0.log |
| `COMM-003-c1dc326ebca23fb3` | logs/COMM-003-c1dc326ebca23fb3/0a31465497f04512bb3a1adab312c7de/node-0.log |
| `COMM-003-c7c3122ecf8fd0a6` | logs/COMM-003-c7c3122ecf8fd0a6/bedea5ce6f754f2ea399ce68ff58145c/node-0.log |
| `COMM-003-f1f21565f1d49d34` | logs/COMM-003-f1f21565f1d49d34/79900302faec4040afc413f1d1955526/node-0.log |
| `COMM-003-fbb715fcb5d47636` | logs/COMM-003-fbb715fcb5d47636/8c05331afee445f9b5e18cdc4642912e/node-0.log |
| `LAYER-001-2bbd1f9e2d9143c9` | logs/LAYER-001-2bbd1f9e2d9143c9/d3712e3472c6499c885695d9b9765230/node-0.log |
| `LAYER-001-32c6fa601a086d73` | logs/LAYER-001-32c6fa601a086d73/435857c21a474e0a94500b12e5a38102/node-0.log |
| `MOE-001-02d7f6f33cb94f0f` | logs/MOE-001-02d7f6f33cb94f0f/21ae699dbed34523be9e811264c4feaa/node-0.log |
| `MOE-001-0ecc50269379519c` | logs/MOE-001-0ecc50269379519c/4fb3faa539db46b1b6e22fcace09dc15/node-0.log |

### 10.6 Charts

19 chart(s) generated, 3 skipped.

| Chart | File |
| --- | --- |
| latency-COMM-001-051f024da5 | [latency-COMM-001-051f024da5](charts/latency-COMM-001-051f024da5.png) |
| bandwidth-COMM-001-051f024da5 | [bandwidth-COMM-001-051f024da5](charts/bandwidth-COMM-001-051f024da5.png) |
| latency-COMM-001-22e666680b | [latency-COMM-001-22e666680b](charts/latency-COMM-001-22e666680b.png) |
| latency-COMM-001-39c0e48713 | [latency-COMM-001-39c0e48713](charts/latency-COMM-001-39c0e48713.png) |
| latency-COMM-003-6565b3d023 | [latency-COMM-003-6565b3d023](charts/latency-COMM-003-6565b3d023.png) |
| latency-COMM-003-bed5c9ef7f | [latency-COMM-003-bed5c9ef7f](charts/latency-COMM-003-bed5c9ef7f.png) |
| bandwidth-COMM-003-bed5c9ef7f | [bandwidth-COMM-003-bed5c9ef7f](charts/bandwidth-COMM-003-bed5c9ef7f.png) |
| latency-COMM-003-f2121c0de8 | [latency-COMM-003-f2121c0de8](charts/latency-COMM-003-f2121c0de8.png) |
| pareto-11374b25dc | [pareto-11374b25dc](charts/pareto-11374b25dc.png) |
| pareto-170e85ed5d | [pareto-170e85ed5d](charts/pareto-170e85ed5d.png) |
| pareto-3564962689 | [pareto-3564962689](charts/pareto-3564962689.png) |
| pareto-6ec150ff76 | [pareto-6ec150ff76](charts/pareto-6ec150ff76.png) |
| expert-load-COMM-001-0adafe14594a8959 | [expert-load-COMM-001-0adafe14594a8959](charts/expert-load-COMM-001-0adafe14594a8959.png) |
| rank-load-COMM-001-0adafe14594a8959 | [rank-load-COMM-001-0adafe14594a8959](charts/rank-load-COMM-001-0adafe14594a8959.png) |
| traffic-COMM-001-0adafe14594a8959 | [traffic-COMM-001-0adafe14594a8959](charts/traffic-COMM-001-0adafe14594a8959.png) |
| expert-load-LAYER-001-2bbd1f9e2d9143c9 | [expert-load-LAYER-001-2bbd1f9e2d9143c9](charts/expert-load-LAYER-001-2bbd1f9e2d9143c9.png) |
| rank-load-LAYER-001-2bbd1f9e2d9143c9 | [rank-load-LAYER-001-2bbd1f9e2d9143c9](charts/rank-load-LAYER-001-2bbd1f9e2d9143c9.png) |
| traffic-LAYER-001-2bbd1f9e2d9143c9 | [traffic-LAYER-001-2bbd1f9e2d9143c9](charts/traffic-LAYER-001-2bbd1f9e2d9143c9.png) |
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

- **Measure a second backend on COMM-001, MOE-001 so the single measurement becomes a comparison.** — basis: section 5.2 lists 4 group(s) with one backend only.

### 11.3 Missing profiler data

- **Enable profiling (`benchmark.profiling.enabled: true`) and run the `profile` stage so device-level overlap and idle time can be analysed.** — basis: section 7 reports no profiler evidence.

### 11.4 Performance anomalies to investigate

- **Investigate the tail latency of 10 task(s); the highest P95/P50 is 2.07.** — basis: section 0.5 and the latency tables in section 4.
- **Investigate the rank imbalance of 19 task(s) (CV above 0.1).** — basis: section 0.5 reports the worst coefficient of variation.
