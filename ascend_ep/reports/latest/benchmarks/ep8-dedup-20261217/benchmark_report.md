# EP benchmark report — run `ep8-dedup-20261217`

This is the main analysis report of one benchmark run. It is meant to be read on its own: it states the test scope, the task outcomes, the hardware baseline, the operator performance, the comparison and scaling verdicts, the failures and the evidence files. Specialty reports hold the detailed tables.

- Device: Ascend NPU
- EP size(s): EP8 · planned tasks: 480 · result records: 480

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
| Planned tasks | 480 |
| Result records | 480 |
| CANN | 9.2.1 |
| Git commit | dd099f9b6610e83133a2ad67bc1c3e847a113604 |

### 0.2 Task outcomes

| Status category | Tasks | Share of planned |
| --- | --- | --- |
| Passed | 30 | 6.25% |
| Unverified | 0 | 0% |
| Failed | 3 | 0.625% |
| Unsupported | 287 | 59.8% |
| Dependency Missing | 0 | 0% |
| Environment Unavailable | 0 | 0% |
| Source Unavailable | 0 | 0% |
| Not Run | 0 | 0% |
| Not Applicable | 160 | 33.3% |
| Blocked Topology | 0 | 0% |
| Missing | 0 | 0% |

_30 of 480 planned tasks produced a measurement; 3 failed, 287 unsupported, 0 blocked by a missing dependency or environment, 0 were never run and 0 have no result record at all._

### 0.3 Correctness

| Item | Value |
| --- | --- |
| Tasks that ran | 33 |
| Correctness checked | 30 |
| Correctness passed | 30 |
| Correctness pass rate | 100% |

### 0.4 Main performance findings

- COMM-001 · variant `default` · EP8 · output_ready timing: allgather_hccl measured 3.04 ms P50 against alltoall_hccl 5.12 ms (1.69x spread) under identical conditions.
- COMM-001 · variant `default` · EP8 · output_ready timing: deepep_direct_lueelu measured 3.23 ms P50 against deepep_lueelu 19.7 ms (6.11x spread) under identical conditions.
- MOE-001 · variant `default` · EP8 · output_ready timing: deepep_sglang measured 18.1 ms P50 against deepep_ascend 31.7 ms (1.75x spread) under identical conditions.
- MOE-001 · variant `default` · EP8 · output_ready timing: deepep_direct_lueelu measured 15.4 ms P50 against deepep_lueelu 31.7 ms (2.05x spread) under identical conditions.
- MOE-001 · variant `default` · EP8 · output_ready timing: alltoall_hccl measured 19 ms P50 against allgather_hccl 29.4 ms (1.55x spread) under identical conditions.
- MOE-001 · variant `default` · EP8 · output_ready timing: allgather_megatron measured 12.9 ms P50 against alltoall_fsdpturbo 19.1 ms (1.48x spread) under identical conditions.
- 7 group(s) satisfy the comparison rule and are ranked in section 5.
- 9 group(s) contain a single measurement. A single measurement is reported as a measured value, never as a performance advantage.
- No scalability conclusion is possible: the run measured EP size EP8 only, and a scaling trend needs at least two EP sizes with the same case, backend, variant, model, workload semantics and timing boundary.
- L0 hardware baseline: no L0 task produced a result, so no hardware capability is claimed in this report.
- Communication/compute overlap is not verified: no parsed profiler artifact exists, so the report makes no device-level overlap claim.
- Highest measured throughput: 1.08e+07 source tokens/s on COMM-001 (allgather_hccl, EP8) — a single-point measurement of this configuration.

### 0.5 Current performance bottlenecks

- Host submission overhead: on COMM-001/deepep_lueelu the host issue time is 99.2% of the measured P50. Host issue and host wait are reported separately; their sum is not device execution time.

### 0.6 Capabilities this run did not verify

- L0 (hardware baseline): no task passed, so this level has no verified performance result.
- L2 (communication / compute fusion): no task passed, so this level has no verified performance result.
- No profiler artifact was parsed, so device-level overlap and device idle behaviour are unverified.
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
| L1 (communication operators) | 7 | 0 | 0 | 153 | 0 | 0 | 0 | 0 | 32 | 0 | 0 | 192 |
| L3 (full MoE execution) | 19 | 0 | 3 | 74 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 96 |
| L4 (router, planner and training) | 4 | 0 | 0 | 60 | 0 | 0 | 0 | 0 | 128 | 0 | 0 | 192 |

### 2.3 EP size coverage

| EP size | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EP8 | 30 | 0 | 3 | 287 | 0 | 0 | 0 | 0 | 160 | 0 | 0 | 480 |

### 2.4 Backend coverage

| Backend | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allgather_fsdpturbo | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| allgather_hccl | 2 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| allgather_megatron | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| allgather_overlap_mindspeed | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| alltoall_fsdpturbo | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| alltoall_hccl | 4 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| alltoall_megatron | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| alltoallv_gmm_cann | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| alltoallv_quant_gmm_cann | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| chunkmoe_fsdpturbo | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| deepep_ascend | 2 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| deepep_cann | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| deepep_direct_lueelu | 2 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| deepep_lueelu | 2 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| deepep_sglang | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| domino_fsdpturbo | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| ep_gmm_fused_lueelu | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| fused_deep_moe_sglang | 0 | 0 | 1 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| fused_fsdpturbo | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| mc2_combine_add_rmsnorm_cann | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| mc2_dispatch_cann | 0 | 0 | 1 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| mc2_dispatch_cann_v1 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| mc2_dispatch_cann_v3 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| mc2_fsdpturbo | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| megamoe_cann | 0 | 0 | 1 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| megamoe_deepgemm_ascend | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| megamoe_fsdpturbo | 1 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| megamoe_lueelu | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| megamoe_td | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| moonep | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| moonep_dynamic_planner | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |
| moonep_server_dedup | 4 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 15 |

### 2.5 Case x EP size matrix

| Case | Level | Category | EP8 |
| --- | --- | --- | --- |
| COMM-001 | L1 | operator | passed |
| COMM-002 | L1 | operator | out_of_scope |
| COMM-003 | L1 | operator | out_of_scope |
| COMM-004 | L1 | operator | out_of_scope |
| COMM-005 | L1 | operator | out_of_scope |
| COMM-006 | L1 | operator | out_of_scope |
| COMM-007 | L1 | operator | out_of_scope |
| COMM-008 | L1 | operator | out_of_scope |
| COMM-009 | L1 | operator | out_of_scope |
| COMM-010 | L1 | operator | passed |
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
| LAYER-001 | L4 | operator | out_of_scope |
| LAYER-002 | L4 | operator | out_of_scope |
| LAYER-003 | L4 | operator | out_of_scope |
| LAYER-004 | L4 | operator | out_of_scope |
| LAYER-005 | L4 | operator | passed |
| LAYER-006 | L4 | operator | passed |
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
| MOE-001 | L3 | operator | runtime_failed |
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
| COMM-001 | unsupported | passed | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | passed | unsupported | passed | passed | not_implemented | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| COMM-010 | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed |
| LAYER-005 | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed |
| LAYER-006 | unsupported | unsupported | unsupported | unsupported | unsupported | passed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | passed |
| MOE-001 | passed | passed | passed | passed | passed | passed | passed | passed | unsupported | passed | passed | unsupported | passed | passed | passed | passed | passed | runtime_failed | passed | unsupported | runtime_failed | unsupported | unsupported | passed | correctness_failed | passed | passed | unsupported | unsupported | unsupported | unsupported | unsupported |

A cell is the worst status of that case/backend pair across EP sizes; the EP list is shown when more than one EP size contributed.

### 2.7 Variant coverage

| Item | Count |
| --- | --- |
| Planned task variants | 480 |
| Result records | 480 |
| Matched variants | 480 |
| Missing variants | 0 |
| Measured variants | 30 |

| Level | Variants | Passed | Unverified | Failed | Unsupported | Dependency Missing | Environment Unavailable | Source Unavailable | Not Run | Not Applicable | Blocked Topology | Missing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 (communication operators) | 192 | 7 | 0 | 0 | 153 | 0 | 0 | 0 | 0 | 32 | 0 | 0 |
| L3 (full MoE execution) | 96 | 19 | 0 | 3 | 74 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| L4 (router, planner and training) | 192 | 4 | 0 | 0 | 60 | 0 | 0 | 0 | 0 | 128 | 0 | 0 |

### 2.8 Coverage metrics

| Metric | Value | Counts | What it means |
| --- | --- | --- | --- |
| Planning | 100.0% | 160 / 160 planned | the matrix contains the requirement |
| Execution | 1.9% | 3 / 155 applicable | the run reached it (`not_applicable` leaves the denominator) |
| Correctness | 0.0% | 0 / 3 executed | the measurement passed its checks |
| Verified performance | 0.0% | 0 / 155 applicable | the mechanism was proven, not a fallback or `unverified` |


Status breakdown: `failed`=3, `not_run`=152, `not_applicable`=5

### 2.9 Capability gaps

| Status | Points | Examples | Reason |
| --- | --- | --- | --- |
| `not_implemented` | 1 | COMM-001/deepep_sglang | Native dispatch exists. Standalone layout validation is pending. |
| `unsupported` | 3 | COMM-001/mc2_dispatch_cann | a single 950DT V2 invocation supports at most 512 tokens per rank |
| `unsupported` | 32 | COMM-001/deepep_cann, COMM-001/megamoe_lueelu, COMM-001/megamoe_td, COMM-001/moonep ... | adapter requires routing from ['balanced'] |
| `unsupported` | 31 | COMM-010/allgather_fsdpturbo, COMM-010/allgather_hccl, COMM-010/allgather_megatron, COMM-010/allgather_overlap_mindspeed ... | no rank dedup path |
| `unsupported` | 31 | COMM-010/allgather_fsdpturbo, COMM-010/allgather_hccl, COMM-010/allgather_megatron, COMM-010/allgather_overlap_mindspeed ... | no server dedup path |
| `unsupported` | 20 | COMM-001/allgather_fsdpturbo, COMM-001/allgather_megatron, COMM-001/allgather_overlap_mindspeed, COMM-001/alltoall_fsdpturbo ... | operation requires dispatch |
| `unsupported` | 5 | MOE-001/alltoallv_quant_gmm_cann, MOE-001/moonep_dynamic_planner, MOE-001/moonep_server_dedup | operation requires moe_forward |
| `unsupported` | 140 | COMM-001/allgather_fsdpturbo, COMM-001/allgather_hccl, COMM-001/allgather_megatron, COMM-001/allgather_overlap_mindspeed ... | requested dedup mode has no adapter implementation |
| `unsupported` | 24 | COMM-001/mc2_combine_add_rmsnorm_cann, COMM-001/mc2_dispatch_cann_v1, COMM-001/mc2_dispatch_cann_v3, LAYER-005/mc2_combine_add_rmsnorm_cann ... | tokens per rank exceeds adapter capacity 512 |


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
| COMM-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | allgather_hccl | EP8 | passed | 3.04 | 3.13 | 3.45 | 2.84 | 2.92 | 3.04 | 2.92 | 0.034 | 1.03 | 2.83 | 0.0108 |
| COMM-001 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoall_hccl | EP8 | passed | 5.12 | 5.34 | 5.82 | 5.09 | 5.11 | 5.12 | 5.11 | 0.0323 | 1.04 | 1.22 | 0.0143 |
| COMM-001 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_ascend | EP8 | passed | 19.8 | 23.2 | 27.4 | 19.3 | 19.6 | 19.8 | 19.6 | 0.0877 | 1.17 | 19.7 | 0.105 |
| COMM-001 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_direct_lueelu | EP8 | passed | 3.23 | 3.53 | 3.96 | 3.17 | 3.19 | 3.23 | 3.19 | 0.0486 | 1.09 | 3.07 | 0.0939 |
| COMM-001 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_lueelu | EP8 | passed | 19.7 | 21.2 | 24.4 | 19.3 | 19.5 | 19.7 | 19.5 | 0.0621 | 1.07 | 19.6 | 0.101 |
| COMM-001 | deepep_sglang | EP8 | not_implemented | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | allgather_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | allgather_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_ascend | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| COMM-010 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COMM-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | allgather_hccl | EP8 | passed | 1.08e+07 | 1.08e+03 | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoall_hccl | EP8 | passed | 6.4e+06 | 511 | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_ascend | EP8 | passed | 1.65e+06 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_direct_lueelu | EP8 | passed | 1.01e+07 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_lueelu | EP8 | passed | 1.66e+06 | N/A (not a communication payload) | N/A (no compute model for this case) | - | passed | 50 | output_ready | global_ep_group · routing_trace_model · GB/s |
| COMM-001 | deepep_sglang | EP8 | not_implemented | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | allgather_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | allgather_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_ascend | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| COMM-010 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |

_150 of 192 L1 task(s) are shown. The complete list, including every failed and unsupported task, is in `benchmark_summary.csv`, `coverage_matrix.json` and section 9._

### 4.2 L2 (communication / compute fusion)

_No L2 task was planned for this run, so this level is out of scope._

### 4.3 L3 (full MoE execution)

#### Latency

| Case | Operator | EP | Status | P50 ms | P95 ms | P99 ms | Rank min ms | Rank mean ms | Rank max ms | Rank avg P50 ms | CV | P95/P50 | Host issue ms | Host wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MOE-001 | allgather_fsdpturbo | EP8 | passed | 16.9 | 17 | 18 | 16.8 | 16.8 | 16.9 | 16.8 | 0.0162 | 1.01 | 3.71 | 0.031 |
| MOE-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | allgather_hccl | EP8 | passed | 29.4 | 29.5 | 29.9 | 29.4 | 29.4 | 29.4 | 29.4 | 0.00412 | 1 | 10.4 | 0.0449 |
| MOE-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | allgather_megatron | EP8 | passed | 12.9 | 13 | 14.1 | 12.9 | 12.9 | 12.9 | 12.9 | 0.02 | 1.01 | 8.88 | 0.0475 |
| MOE-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | allgather_overlap_mindspeed | EP8 | passed | 13.1 | 13.8 | 16 | 13.1 | 13.1 | 13.1 | 13.1 | 0.0463 | 1.05 | 11.4 | 0.0763 |
| MOE-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | alltoall_fsdpturbo | EP8 | passed | 19.1 | 19.2 | 19.2 | 19 | 19 | 19.1 | 19 | 0.00287 | 1 | 11.8 | 0.0477 |
| MOE-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | alltoall_hccl | EP8 | passed | 19 | 19.5 | 19.9 | 18.9 | 19 | 19 | 19 | 0.0116 | 1.03 | 12.1 | 0.0363 |
| MOE-001 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | alltoall_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | alltoall_megatron | EP8 | passed | 18.1 | 18.6 | 19.4 | 18.1 | 18.1 | 18.1 | 18.1 | 0.0153 | 1.03 | 12 | 0.0851 |
| MOE-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | alltoallv_gmm_cann | EP8 | passed | 14.1 | 14.2 | 15 | 14 | 14.1 | 14.1 | 14.1 | 0.0132 | 1.01 | 0.98 | 0.0276 |
| MOE-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | chunkmoe_fsdpturbo | EP8 | passed | 14 | 14.1 | 15.3 | 13.9 | 13.9 | 14 | 13.9 | 0.0244 | 1.01 | 7.88 | 0.0526 |
| MOE-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | deepep_ascend | EP8 | passed | 31.7 | 33.5 | 34 | 31.6 | 31.6 | 31.7 | 31.6 | 0.0302 | 1.06 | 27.4 | 0.133 |
| MOE-001 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | deepep_direct_lueelu | EP8 | passed | 15.4 | 15.9 | 16.4 | 15.4 | 15.4 | 15.4 | 15.4 | 0.0146 | 1.03 | 10.1 | 0.119 |
| MOE-001 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | deepep_lueelu | EP8 | passed | 31.7 | 33.9 | 35.5 | 31.6 | 31.6 | 31.7 | 31.6 | 0.0366 | 1.07 | 27.4 | 0.131 |
| MOE-001 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | deepep_sglang | EP8 | passed | 18.1 | 18.4 | 18.7 | 18 | 18 | 18.1 | 18 | 0.00688 | 1.01 | 11.4 | 0.0558 |
| MOE-001 | domino_fsdpturbo | EP8 | passed | 13.9 | 15.5 | 18 | 13.8 | 13.9 | 13.9 | 13.9 | 0.0609 | 1.11 | 2.31 | 0.0858 |
| MOE-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | ep_gmm_fused_lueelu | EP8 | passed | 15.1 | 15.1 | 15.2 | 15 | 15 | 15.1 | 15 | 0.00271 | 1 | 0.954 | 0.0283 |
| MOE-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | fused_deep_moe_sglang | EP8 | runtime_failed | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | fused_fsdpturbo | EP8 | passed | 17.1 | 17.5 | 18 | 17 | 17.1 | 17.1 | 17.1 | 0.0111 | 1.02 | 1.23 | 0.0301 |
| MOE-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_dispatch_cann | EP8 | runtime_failed | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | mc2_fsdpturbo | EP8 | passed | 13.6 | 13.7 | 14.2 | 13.5 | 13.5 | 13.6 | 13.5 | 0.0097 | 1.01 | 0.98 | 0.0272 |
| MOE-001 | megamoe_cann | EP8 | correctness_failed | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_deepgemm_ascend | EP8 | passed | 5.67 | 6.09 | 6.48 | 5.63 | 5.65 | 5.67 | 5.65 | 0.0329 | 1.07 | 0.257 | 0.00174 |
| MOE-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_fsdpturbo | EP8 | passed | 11 | 11.1 | 11.7 | 11 | 11 | 11 | 11 | 0.0153 | 1.01 | 0.528 | 0.0103 |
| MOE-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| MOE-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MOE-001 | allgather_fsdpturbo | EP8 | passed | 1.94e+06 | N/A (no bandwidth model for this case) | 1.54e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | allgather_hccl | EP8 | passed | 1.11e+06 | N/A (no bandwidth model for this case) | 884 | - | passed | 50 | output_ready | - |
| MOE-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | allgather_megatron | EP8 | passed | 2.55e+06 | N/A (no bandwidth model for this case) | 2.02e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | allgather_overlap_mindspeed | EP8 | passed | 2.49e+06 | N/A (no bandwidth model for this case) | 1.98e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | alltoall_fsdpturbo | EP8 | passed | 1.72e+06 | N/A (no bandwidth model for this case) | 1.36e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | alltoall_hccl | EP8 | passed | 1.73e+06 | N/A (no bandwidth model for this case) | 1.37e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | alltoall_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | alltoall_megatron | EP8 | passed | 1.81e+06 | N/A (no bandwidth model for this case) | 1.43e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | alltoallv_gmm_cann | EP8 | passed | 2.32e+06 | N/A (no bandwidth model for this case) | 1.84e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | chunkmoe_fsdpturbo | EP8 | passed | 2.35e+06 | N/A (no bandwidth model for this case) | 1.86e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | deepep_ascend | EP8 | passed | 1.03e+06 | N/A (no bandwidth model for this case) | 820 | - | passed | 50 | output_ready | - |
| MOE-001 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | deepep_direct_lueelu | EP8 | passed | 2.12e+06 | N/A (no bandwidth model for this case) | 1.68e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | deepep_lueelu | EP8 | passed | 1.03e+06 | N/A (no bandwidth model for this case) | 820 | - | passed | 50 | output_ready | - |
| MOE-001 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | deepep_sglang | EP8 | passed | 1.81e+06 | N/A (no bandwidth model for this case) | 1.43e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | domino_fsdpturbo | EP8 | passed | 2.35e+06 | N/A (no bandwidth model for this case) | 1.87e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | ep_gmm_fused_lueelu | EP8 | passed | 2.18e+06 | N/A (no bandwidth model for this case) | 1.73e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | fused_deep_moe_sglang | EP8 | runtime_failed | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | fused_fsdpturbo | EP8 | passed | 1.92e+06 | N/A (no bandwidth model for this case) | 1.52e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_dispatch_cann | EP8 | runtime_failed | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | mc2_fsdpturbo | EP8 | passed | 2.41e+06 | N/A (no bandwidth model for this case) | 1.91e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | megamoe_cann | EP8 | correctness_failed | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_deepgemm_ascend | EP8 | passed | 5.78e+06 | N/A (no bandwidth model for this case) | 4.58e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_fsdpturbo | EP8 | passed | 2.98e+06 | N/A (no bandwidth model for this case) | 2.36e+03 | - | passed | 50 | output_ready | - |
| MOE-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| MOE-001 | moonep_server_dedup | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |

### 4.4 L4 (router, planner and training)

#### Latency

| Case | Operator | EP | Status | P50 ms | P95 ms | P99 ms | Rank min ms | Rank mean ms | Rank max ms | Rank avg P50 ms | CV | P95/P50 | Host issue ms | Host wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAYER-005 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | allgather_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | allgather_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | allgather_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | allgather_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoall_hccl | EP8 | passed | 37.8 | 38 | 38.4 | 37.6 | 37.7 | 37.8 | 37.7 | 0.00424 | 1.01 | 31.1 | 0.0134 |
| LAYER-005 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_ascend | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_ascend | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | deepep_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | fused_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | fused_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_combine_add_rmsnorm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_combine_add_rmsnorm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_dispatch_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_dispatch_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_dispatch_cann_v1 | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_dispatch_cann_v1 | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_dispatch_cann_v3 | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_dispatch_cann_v3 | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | mc2_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_deepgemm_ascend | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_deepgemm_ascend | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_td | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_td | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | megamoe_td | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | moonep | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | moonep | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | moonep | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | moonep_dynamic_planner | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | moonep_dynamic_planner | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | moonep_server_dedup | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | moonep_server_dedup | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-005 | moonep_server_dedup | EP8 | passed | 57.2 | 58 | 58.4 | 56.8 | 57.1 | 57.2 | 57.1 | 0.00526 | 1.01 | 48.6 | 0.0666 |
| LAYER-006 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | allgather_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | allgather_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | allgather_hccl | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | allgather_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | allgather_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | allgather_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoall_hccl | EP8 | passed | 37.9 | 38.4 | 39.9 | 37.7 | 37.8 | 37.9 | 37.8 | 0.0131 | 1.01 | 31.3 | 0.0238 |
| LAYER-006 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoall_megatron | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_ascend | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_ascend | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_ascend | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_cann | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_cann | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | deepep_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | - | - | - | - | - | - | - |
| LAYER-006 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | - | - | - | - | - | - | - |

#### Throughput, bandwidth and compute

| Case | Operator | EP | Status | Throughput tok/s | Payload GB/s | Effective TFLOPS | Verification | Correctness | Iterations | Timing mode | Bandwidth scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAYER-005 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | allgather_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | allgather_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | allgather_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | allgather_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoall_hccl | EP8 | passed | 8.67e+05 | N/A (no bandwidth model for this case) | 2.06e+03 | - | passed | 50 | output_ready | - |
| LAYER-005 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_ascend | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_ascend | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | deepep_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | fused_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | fused_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | fused_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_combine_add_rmsnorm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_combine_add_rmsnorm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_combine_add_rmsnorm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_dispatch_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_dispatch_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_dispatch_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_dispatch_cann_v1 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_dispatch_cann_v1 | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_dispatch_cann_v1 | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_dispatch_cann_v3 | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_dispatch_cann_v3 | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_dispatch_cann_v3 | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | mc2_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_deepgemm_ascend | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_deepgemm_ascend | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_deepgemm_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_td | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_td | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | megamoe_td | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | moonep | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | moonep | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | moonep | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | moonep_dynamic_planner | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | moonep_dynamic_planner | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | moonep_dynamic_planner | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | moonep_server_dedup | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | moonep_server_dedup | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-005 | moonep_server_dedup | EP8 | passed | 5.73e+05 | N/A (no bandwidth model for this case) | 1.36e+03 | - | passed | 50 | output_ready | - |
| LAYER-006 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | allgather_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | allgather_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | allgather_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | allgather_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | allgather_hccl | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | allgather_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | allgather_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | allgather_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | allgather_overlap_mindspeed | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | allgather_overlap_mindspeed | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoall_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoall_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoall_hccl | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoall_hccl | EP8 | passed | 8.64e+05 | N/A (no bandwidth model for this case) | 2.05e+03 | - | passed | 50 | output_ready | - |
| LAYER-006 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoall_megatron | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoall_megatron | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoallv_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoallv_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoallv_quant_gmm_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | alltoallv_quant_gmm_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | chunkmoe_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | chunkmoe_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_ascend | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_ascend | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_ascend | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_cann | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_cann | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_direct_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_direct_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | deepep_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | domino_fsdpturbo | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | domino_fsdpturbo | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | ep_gmm_fused_lueelu | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | ep_gmm_fused_lueelu | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | fused_deep_moe_sglang | EP8 | unsupported | - | - | - | - | N/A (not measured) | - | output_ready | - |
| LAYER-006 | fused_deep_moe_sglang | EP8 | not_applicable | - | - | - | - | N/A (not measured) | - | output_ready | - |

_150 of 192 L4 task(s) are shown. The complete list, including every failed and unsupported task, is in `benchmark_summary.csv`, `coverage_matrix.json` and section 9._

## 5. Backend Comparison

The comparison rule is stated once, in `analysis/comparability.py`: two results are comparable only when case, benchmark level, operation, case parameters, device/NPU/CANN environment, topology, EP/TP size, model, per-rank workload, routing trace, timing boundary, dedup/load-balance state, **completion semantics** and the **numeric path** all match. Speedups are computed only inside such a group.

### Comparison groups

#### Group 1: `COMM-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `dedup_controlled`; seed 42; routing trace `fd8147fb770f049570c448017ca8af49b4a17114d75cf850a82dd9814f16c493`; completion `remote_visible`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_hccl=1, alltoall_hccl=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allgather_hccl | communication_plus_gmm | shared_gmm | operator_allgather_hccl | - | 3.04 | 3.13 | 10782423.281189332 | 1.08e+03 | N/A (no compute model for this case) | 50 | 1.69 | 0% | 0 | remote_visible |
| alltoall_hccl | communication_plus_gmm | shared_gmm | operator_alltoall_hccl | - | 5.12 | 5.34 | 6396454.465278816 | 511 | N/A (no compute model for this case) | 50 | 1 | 68.6% | 2.08 | remote_visible |

Spread between fastest and slowest backend: 1.69x. Backend IDs of this group: allgather_hccl, alltoall_hccl.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 2: `COMM-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `dedup_controlled`; seed 42; routing trace `fd8147fb770f049570c448017ca8af49b4a17114d75cf850a82dd9814f16c493`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_direct_lueelu=1, deepep_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_direct_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 83252a54d236 | 3.23 | 3.53 | 10149721.39993551 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 6.11 | 0% | 0 | local_complete |
| deepep_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 19.7 | 21.2 | 1661341.801201147 | N/A (not a communication payload) | N/A (no compute model for this case) | 50 | 1 | 511% | 16.5 | local_complete |

Spread between fastest and slowest backend: 6.11x. Backend IDs of this group: deepep_direct_lueelu, deepep_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 3: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `dedup_controlled`; seed 42; routing trace `fd8147fb770f049570c448017ca8af49b4a17114d75cf850a82dd9814f16c493`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_ascend=1, deepep_sglang=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_sglang | communication_plus_gmm | shared_gmm | deep_ep_sglang | 24ff84d3ab8c | 18.1 | 18.4 | 1809222.490665192 | N/A (no bandwidth model for this case) | 1.43e+03 | 50 | 1.75 | 0% | 0 | local_complete |
| deepep_ascend | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 31.7 | 33.5 | 1034892.5840209496 | N/A (no bandwidth model for this case) | 820 | 50 | 1 | 74.8% | 13.6 | local_complete |

Spread between fastest and slowest backend: 1.75x. Backend IDs of this group: deepep_ascend, deepep_sglang.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 4: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `dedup_controlled`; seed 42; routing trace `fd8147fb770f049570c448017ca8af49b4a17114d75cf850a82dd9814f16c493`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend deepep_direct_lueelu=1, deepep_lueelu=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepep_direct_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 83252a54d236 | 15.4 | 15.9 | 2123474.591030413 | N/A (no bandwidth model for this case) | 1.68e+03 | 50 | 2.05 | 0% | 0 | local_complete |
| deepep_lueelu | communication_plus_gmm | shared_gmm | deep_ep_lueelu | 24ff84d3ab8c | 31.7 | 33.9 | 1033928.8184435131 | N/A (no bandwidth model for this case) | 820 | 50 | 1 | 105% | 16.3 | local_complete |

Spread between fastest and slowest backend: 2.05x. Backend IDs of this group: deepep_direct_lueelu, deepep_lueelu.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 5: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `dedup_controlled`; seed 42; routing trace `fd8147fb770f049570c448017ca8af49b4a17114d75cf850a82dd9814f16c493`; completion `remote_visible`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_hccl=1, alltoall_hccl=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alltoall_hccl | communication_plus_gmm | shared_gmm | operator_alltoall_hccl | - | 19 | 19.5 | 1726093.7165958819 | N/A (no bandwidth model for this case) | 1.37e+03 | 50 | 1.55 | 0% | 0 | remote_visible |
| allgather_hccl | communication_plus_gmm | shared_gmm | operator_allgather_hccl | - | 29.4 | 29.5 | 1114709.14299965 | N/A (no bandwidth model for this case) | 884 | 50 | 1 | 54.8% | 10.4 | remote_visible |

Spread between fastest and slowest backend: 1.55x. Backend IDs of this group: allgather_hccl, alltoall_hccl.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 6: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `dedup_controlled`; seed 42; routing trace `fd8147fb770f049570c448017ca8af49b4a17114d75cf850a82dd9814f16c493`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend allgather_fsdpturbo=1, allgather_megatron=1, alltoall_fsdpturbo=1, alltoall_megatron=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allgather_megatron | native_framework | native_experts | megatron_core | 24ff84d3ab8c | 12.9 | 13 | 2545791.1045080344 | N/A (no bandwidth model for this case) | 2.02e+03 | 50 | 1.48 | 0% | 0 | local_complete |
| allgather_fsdpturbo | native_framework | native_experts | operator_allgather_fsdpturbo | 24ff84d3ab8c | 16.9 | 17 | 1944673.596999572 | N/A (no bandwidth model for this case) | 1.54e+03 | 50 | 1.13 | 30.9% | 3.98 | local_complete |
| alltoall_megatron | native_framework | native_experts | megatron_core | 24ff84d3ab8c | 18.1 | 18.6 | 1807935.8385816973 | N/A (no bandwidth model for this case) | 1.43e+03 | 50 | 1.05 | 40.8% | 5.25 | local_complete |
| alltoall_fsdpturbo | native_framework | native_experts | operator_alltoall_fsdpturbo | 24ff84d3ab8c | 19.1 | 19.2 | 1718607.8584036636 | N/A (no bandwidth model for this case) | 1.36e+03 | 50 | 1 | 48.1% | 6.2 | local_complete |

Spread between fastest and slowest backend: 1.48x. Backend IDs of this group: allgather_fsdpturbo, allgather_megatron, alltoall_fsdpturbo, alltoall_megatron.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

#### Group 7: `MOE-001` · variant `default` · EP8 · output_ready timing

Conditions: workload tokens/rank 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096 x 4096; routing `dedup_controlled`; seed 42; routing trace `fd8147fb770f049570c448017ca8af49b4a17114d75cf850a82dd9814f16c493`; completion `local_complete`; topology 8 server(s) (source `discovered`); environment npu/Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582, Ascend950DT_9582/CANN 9.2.1; samples per backend alltoallv_gmm_cann=1, chunkmoe_fsdpturbo=1, domino_fsdpturbo=1, ep_gmm_fused_lueelu=1, fused_fsdpturbo=1, mc2_fsdpturbo=1, megamoe_fsdpturbo=1.

| Backend | Execution type | Compute | Environment | Native revision | P50 ms | P95 ms | Throughput tok/s | Payload GB/s | Effective TFLOPS | Iterations | Speedup vs slowest | Slower than fastest by | Latency delta ms | Completion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| megamoe_fsdpturbo | native_fused | fused_native | operator_megamoe_fsdpturbo | 24ff84d3ab8c | 11 | 11.1 | 2982869.392367348 | N/A (no bandwidth model for this case) | 2.36e+03 | 50 | 1.56 | 0% | 0 | local_complete |
| mc2_fsdpturbo | native_fused | fused_native | operator_mc2_fsdpturbo | 24ff84d3ab8c | 13.6 | 13.7 | 2410642.4331186134 | N/A (no bandwidth model for this case) | 1.91e+03 | 50 | 1.26 | 23.7% | 2.61 | local_complete |
| domino_fsdpturbo | native_fused | fused_native | operator_domino_fsdpturbo | 24ff84d3ab8c | 13.9 | 15.5 | 2353145.292359344 | N/A (no bandwidth model for this case) | 1.87e+03 | 50 | 1.23 | 26.8% | 2.94 | local_complete |
| chunkmoe_fsdpturbo | native_fused | fused_native | operator_chunkmoe_fsdpturbo | 24ff84d3ab8c | 14 | 14.1 | 2346588.4164982466 | N/A (no bandwidth model for this case) | 1.86e+03 | 50 | 1.22 | 27.1% | 2.98 | local_complete |
| alltoallv_gmm_cann | native_fused | fused_native | operator_alltoallv_gmm_cann | 24ff84d3ab8c | 14.1 | 14.2 | 2321848.210448671 | N/A (no bandwidth model for this case) | 1.84e+03 | 50 | 1.21 | 28.5% | 3.13 | local_complete |
| ep_gmm_fused_lueelu | native_fused | fused_native | deep_ep_lueelu | 24ff84d3ab8c | 15.1 | 15.1 | 2176080.8550042687 | N/A (no bandwidth model for this case) | 1.73e+03 | 50 | 1.14 | 37.1% | 4.07 | local_complete |
| fused_fsdpturbo | native_fused | fused_native | operator_fused_fsdpturbo | 24ff84d3ab8c | 17.1 | 17.5 | 1915767.3888426078 | N/A (no bandwidth model for this case) | 1.52e+03 | 50 | 1 | 55.7% | 6.12 | local_complete |

Spread between fastest and slowest backend: 1.56x. Backend IDs of this group: alltoallv_gmm_cann, chunkmoe_fsdpturbo, domino_fsdpturbo, ep_gmm_fused_lueelu, fused_fsdpturbo, mc2_fsdpturbo, megamoe_fsdpturbo.

Only results of the same execution type share a group: a native-framework E2E latency, a native-communication + shared-GMM latency and a native fused operator latency answer different questions.

### Non-strict cross-numeric-path comparisons

The groups below put **different numeric paths** side by side. They are marked `strict: false`: the numbers were not measured under the same arithmetic, so this is not a same-condition comparison and no speedup is claimed from it.

| Case | Level | Numeric paths | Backends | Non-strict reason |
| --- | --- | --- | --- | --- |
| MOE-001 | L3 | mxfp8_mxfp4, undeclared | alltoallv_gmm_cann, chunkmoe_fsdpturbo, domino_fsdpturbo, ep_gmm_fused_lueelu, fused_fsdpturbo, mc2_fsdpturbo, megamoe_deepgemm_ascend, megamoe_fsdpturbo | cross-numeric-path comparison: numeric path undeclared vs mxfp8_mxfp4; not a same-condition comparison |

### Single measurements

| Case | Variant | EP | Timing | Backend | P50 ms | Throughput tok/s | Payload GB/s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COMM-001 | default | EP8 | output_ready | deepep_ascend | 19.8 | 1.65e+06 | - | Single Measurement |
| COMM-010 | default | EP8 | output_ready | moonep_server_dedup | 4.82 | 6.79e+06 | - | Single Measurement |
| COMM-010 | default | EP8 | output_ready | moonep_server_dedup | 3.84 | 8.54e+06 | - | Single Measurement |
| MOE-001 | default | EP8 | output_ready | megamoe_deepgemm_ascend [mxfp8_mxfp4] | 5.67 | 5.78e+06 | - | Single Measurement |
| MOE-001 | default | EP8 | output_ready | allgather_overlap_mindspeed | 13.1 | 2.49e+06 | - | Single Measurement |
| LAYER-005 | default | EP8 | output_ready | moonep_server_dedup | 57.2 | 5.73e+05 | - | Single Measurement |
| LAYER-005 | fixed_owner | EP8 | output_ready | alltoall_hccl | 37.8 | 8.67e+05 | - | Single Measurement |
| LAYER-006 | default | EP8 | output_ready | moonep_server_dedup | 54.5 | 6.01e+05 | - | Single Measurement |
| LAYER-006 | fixed_owner | EP8 | output_ready | alltoall_hccl | 37.9 | 8.64e+05 | - | Single Measurement |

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
| not_exposed | yes | 4 | the operator's overlap is only observable on a device timeline, and this task carries no parsed profiler artifact, so the interval intersection cannot be computed | MOE-001-56ae9efe26c6c735, MOE-001-c1b1dffc4c0bb9a0, MOE-001-e91b9c38e29cc372 (+1 more) |
| not_measured | no | 11 | the operator declares no communication/compute overlap capability (implementation.overlap.capability is false), so there is nothing to measure | COMM-001-a4715bb33a2d9786, COMM-010-861b2ba17153e8c5, COMM-010-d06ccb36a8285ee2 (+8 more) |
| not_measured | yes | 15 | the operator declares a communication/compute overlap capability, but this task measured neither a serial/overlap pair nor a parsed profiler timeline | COMM-001-648fe7476e93d138, COMM-001-7f531d15718651dc, COMM-001-84ae567095e4cb6b (+12 more) |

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
- 30 task(s) carry measured P50/P95 latencies; they describe duration, not concurrency.

##### Conclusion

The report cannot state that communication and compute overlap in this run. A fused-latency gain, where present, is reported separately and is not the same quantity.

### Serial vs fused benchmark

_No serial/fused pair was measured under the same conditions, so no fusion gain is reported._

## 8. Load Balance and Planner

### Expert and rank distribution

| Case | Backend | EP | Source | Expert max/mean | Rank max/mean | Rank TX max/mean | Rank RX max/mean | Cross-server routes | Local route ratio | Rank dedup opportunity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COMM-001 | alltoall_hccl | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | 40.4% |
| COMM-001 | allgather_hccl | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | 40.4% |
| COMM-001 | deepep_direct_lueelu | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | 40.4% |
| COMM-001 | deepep_ascend | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | 40.4% |
| COMM-001 | deepep_lueelu | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | 40.4% |
| COMM-010 | moonep_server_dedup | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | 40.4% |
| COMM-010 | moonep_server_dedup | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | 40.4% |
| LAYER-005 | alltoall_hccl | EP8 | routing_trace | 1.02 | 1.01 | 1 | 1.01 | 0% | 12.5% | - |
| LAYER-005 | moonep_server_dedup | EP8 | routing_trace | 1.02 | 1.01 | 1 | 1.01 | 0% | 12.5% | - |
| LAYER-006 | moonep_server_dedup | EP8 | routing_trace | 1.02 | 1.01 | 1 | 1.01 | 0% | 12.5% | - |
| LAYER-006 | alltoall_hccl | EP8 | routing_trace | 1.02 | 1.01 | 1 | 1.01 | 0% | 12.5% | - |
| MOE-001 | allgather_fsdpturbo | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | deepep_direct_lueelu | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | deepep_lueelu | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | alltoall_megatron | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | fused_fsdpturbo | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | alltoall_fsdpturbo | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | megamoe_deepgemm_ascend | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | allgather_overlap_mindspeed | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | chunkmoe_fsdpturbo | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | alltoall_hccl | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | allgather_megatron | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | deepep_ascend | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | deepep_sglang | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | domino_fsdpturbo | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | alltoallv_gmm_cann | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | megamoe_fsdpturbo | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | ep_gmm_fused_lueelu | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | allgather_hccl | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |
| MOE-001 | mc2_fsdpturbo | EP8 | routing_trace | 1.01 | 1.01 | 1 | 1.01 | 0% | 7.08% | - |

> **Synthetic workload**: routing strategies dedup_controlled generate a balanced/controlled synthetic routing trace. These numbers describe the load balance reachable under that synthetic distribution and do **not** represent a real production traffic mix.

`Expert max/mean` and `Rank max/mean` are `max * count / sum` over the routing trace; the source-to-destination traffic matrix is in `load_balance_analysis.md` and in the `.png` chart for each trace.

### Dedup

| Level | Baseline mode | Native mode | Baseline task | Native task | Baseline P50 ms | Native P50 ms | Speedup | Baseline cross-server bytes (model) | Native cross-server bytes (model) | Modelled payload saving |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | rank | server | COMM-010-861b2ba17153e8c5 | COMM-010-d06ccb36a8285ee2 | 4.82 | 3.84 | 1.26 | 0 MiB | 0 MiB | - |
| L4 | rank | server | LAYER-005-c029b4b7639bce0a | LAYER-006-7c8dea2820aa2957 | 57.2 | 54.5 | 1.05 | 0 MiB | 0 MiB | - |

Cross-server bytes come from the routing-trace model (`payload_source: routing_trace_model_of_dispatch`), not from a link counter.

### Planner and training stages

| Case | Backend | Planned rank max/mean | Planner dispatch ms | Planner latency ms | Weight prefetch ms | Gradient reduce ms | Redundant weight bytes | Net speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAYER-005 | moonep_server_dedup | [1.0] | - | - | - | - | 882 MiB | - |
| LAYER-006 | moonep_server_dedup | [1.0] | - | - | - | - | 882 MiB | - |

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

450 task(s) did not produce a passing measurement (450 with a result record, 0 planned but missing). A `Missing` row has the planned request from the manifest and no result at all.

### Summary by category

| Category | Tasks |
| --- | --- |
| Failed | 3 |
| Unsupported | 287 |
| Not Applicable | 160 |

### Task detail

| Task ID | Case | Level | EP | Backend | Category | Parameters | Status | Error reason | Log path |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `COMM-001-60bd57ee8c97babc` | COMM-001 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-79f271f64a9f4888` | COMM-001 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-bd61c39645c7090c` | COMM-001 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-2513a27dc9362172` | COMM-001 | L1 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-b1b87154a63efdd9` | COMM-001 | L1 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-094c57293c04c407` | COMM-001 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-291f0423dcde19c0` | COMM-001 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-675854c4292d9808` | COMM-001 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-bd4e8f23f5abbd9d` | COMM-001 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-e9cfab523f68a356` | COMM-001 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-e9f5edc2452cf050` | COMM-001 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-85921dfe34c5b77b` | COMM-001 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-ec72968c36610944` | COMM-001 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-f9de27596eeaa0b8` | COMM-001 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-89af7b16b27c77d8` | COMM-001 | L1 | EP8 | alltoall_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-d91ff73f426923b3` | COMM-001 | L1 | EP8 | alltoall_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-02362357d0295b48` | COMM-001 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-3ba1caf00e413df4` | COMM-001 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-ae744517f61a40a8` | COMM-001 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-08585bb80b1c183d` | COMM-001 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-99e29466a73bb193` | COMM-001 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-fe20084d2901478f` | COMM-001 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-1bfbc72f98881f19` | COMM-001 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-2a2a1912760e035d` | COMM-001 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-e959085aab5b1185` | COMM-001 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-9de6fccd74a1ca21` | COMM-001 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-b9fe79a31f8fee35` | COMM-001 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-c7674d872c72ff94` | COMM-001 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-0dc50a79d6d5f744` | COMM-001 | L1 | EP8 | deepep_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-7f55b412b756a5b0` | COMM-001 | L1 | EP8 | deepep_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-07bf61c7951eff9a` | COMM-001 | L1 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-b0be8da5e05b4f0a` | COMM-001 | L1 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-bd3dbdccf815b3f3` | COMM-001 | L1 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-91fb1a43f82742bb` | COMM-001 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-a2b75b02276cdf37` | COMM-001 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-418a4e6566beff2a` | COMM-001 | L1 | EP8 | deepep_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-e204e94f75f72e6b` | COMM-001 | L1 | EP8 | deepep_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-66ad9a24f99c44f1` | COMM-001 | L1 | EP8 | deepep_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-7a615a63529df54a` | COMM-001 | L1 | EP8 | deepep_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-0847bcdae19d163a` | COMM-001 | L1 | EP8 | deepep_sglang | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-001-65545ce6c73cbf53` | COMM-001 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-9ecf895b008939ab` | COMM-001 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-da5aaffeabf093ad` | COMM-001 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-2e8e201d0dbbc94b` | COMM-001 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-611a12a8f8684965` | COMM-001 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-df5b0d0e36d0f6d7` | COMM-001 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-5790f9f64b83203f` | COMM-001 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-5d4087b48f44277f` | COMM-001 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-c8fab4eecd0b7b7f` | COMM-001 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-41f267139fd97d27` | COMM-001 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-6d0fe7d53de658bb` | COMM-001 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-e5ee5349651f6f7d` | COMM-001 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-656c5b87d1d837df` | COMM-001 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-8507236fded983c8` | COMM-001 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-c5f1cbe4cb5c2ddb` | COMM-001 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-44169626c0fb467d` | COMM-001 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | a single 950DT V2 invocation supports at most 512 tokens per rank | - |
| `COMM-001-7e88ee5f5abc5b4f` | COMM-001 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | a single 950DT V2 invocation supports at most 512 tokens per rank | - |
| `COMM-001-da66b07f1e965b0d` | COMM-001 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | a single 950DT V2 invocation supports at most 512 tokens per rank | - |
| `COMM-001-17fdf715bc3028a9` | COMM-001 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-217603658271ee88` | COMM-001 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-a6f8248431f8d747` | COMM-001 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-47923467fd0944fe` | COMM-001 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-52ba6b38873fedb8` | COMM-001 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-8983cc8d9bbc3259` | COMM-001 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-07e060123bc2db03` | COMM-001 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-1d102bd10a197cdf` | COMM-001 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-7683a34e2c4f993b` | COMM-001 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-8328a37a1b6a7bb3` | COMM-001 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-8758cd07600b7f5c` | COMM-001 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-de81fcdf70496485` | COMM-001 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-307680eba771dd15` | COMM-001 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-80a87b4a42caed96` | COMM-001 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-e433a169cefa7610` | COMM-001 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-503b0b67dc67f680` | COMM-001 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-78209126f1570a4d` | COMM-001 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-c8248265075f9b25` | COMM-001 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-cd03c215ef12352c` | COMM-001 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-fe4f372a04f18527` | COMM-001 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-ff7650f16f161851` | COMM-001 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-2dc8aa9e6c398778` | COMM-001 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-c6c48c2a8d6662bb` | COMM-001 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-ee27213950bacdc8` | COMM-001 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-15e058f94b3d1206` | COMM-001 | L1 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-885798a4ce0c5c27` | COMM-001 | L1 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-89f6aef7ca34eeeb` | COMM-001 | L1 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-1f239a0f66531af1` | COMM-001 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-998ff4b230ad16a4` | COMM-001 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-b4804631ac817b7c` | COMM-001 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-1cce7f42c8e41695` | COMM-001 | L1 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-7d8c8681cd3326de` | COMM-001 | L1 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-f430f197fe8dd6d2` | COMM-001 | L1 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-010-8bda33b280451655` | COMM-010 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-784b367b486abf16` | COMM-010 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-83d65229a1b443a5` | COMM-010 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-48cbe5cd5fb3c8f5` | COMM-010 | L1 | EP8 | allgather_hccl | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-352d69b01644b4a0` | COMM-010 | L1 | EP8 | allgather_hccl | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-8f62dd74b64121cf` | COMM-010 | L1 | EP8 | allgather_hccl | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-17eba3e69a680a6a` | COMM-010 | L1 | EP8 | allgather_megatron | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-5cdd73cbbb34c216` | COMM-010 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-8bcf407f1705fd56` | COMM-010 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-e1ca763ecb05acc9` | COMM-010 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-63b9479711790e99` | COMM-010 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-96cbe2e34b35bace` | COMM-010 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-fa8e282a78fdb97c` | COMM-010 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-b7ae57e634d6d609` | COMM-010 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-c42e191aa90c2279` | COMM-010 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-bae42f68fabcba70` | COMM-010 | L1 | EP8 | alltoall_hccl | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-0de571baf0a25e00` | COMM-010 | L1 | EP8 | alltoall_hccl | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-8c7ad2dbcb2a7248` | COMM-010 | L1 | EP8 | alltoall_hccl | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-c87aeaed24158e49` | COMM-010 | L1 | EP8 | alltoall_megatron | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-5b22aebb5493735b` | COMM-010 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-ad7783f36d157cf7` | COMM-010 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-5c0e781fd7891232` | COMM-010 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-7b037dd65622e94b` | COMM-010 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-9d77ce50792cbc9b` | COMM-010 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-05303d1c6ae222e2` | COMM-010 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-10827ec171fce3c0` | COMM-010 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-39496e30023a76ec` | COMM-010 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-63219c4186d790ae` | COMM-010 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-49471e72675f1cc9` | COMM-010 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-b258f0d4e71a55e3` | COMM-010 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-355372b621bf3349` | COMM-010 | L1 | EP8 | deepep_ascend | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-507bcd7c8eb2c926` | COMM-010 | L1 | EP8 | deepep_ascend | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-6c93e50630a7b251` | COMM-010 | L1 | EP8 | deepep_ascend | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-b4ccf8a2d9de9091` | COMM-010 | L1 | EP8 | deepep_cann | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-210f05b2efa0da37` | COMM-010 | L1 | EP8 | deepep_cann | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-b23710c3edb218e8` | COMM-010 | L1 | EP8 | deepep_cann | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-f20b23b98eaac3ed` | COMM-010 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-60e8e5746c8afd4b` | COMM-010 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-ef7c21f156a27731` | COMM-010 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-7ab5c4a1bf7e0df9` | COMM-010 | L1 | EP8 | deepep_lueelu | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-5c75198f86c15b12` | COMM-010 | L1 | EP8 | deepep_lueelu | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-82a33f1bbdaf0b73` | COMM-010 | L1 | EP8 | deepep_lueelu | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-13366a55ff907077` | COMM-010 | L1 | EP8 | deepep_sglang | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-07d9d260f5aceffb` | COMM-010 | L1 | EP8 | deepep_sglang | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-2cfafc89cdf1985a` | COMM-010 | L1 | EP8 | deepep_sglang | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-5862616ad10d696d` | COMM-010 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-9235fb048de11d96` | COMM-010 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-e2af20cafdd34859` | COMM-010 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-afddf3a427437d68` | COMM-010 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-692f273c882dd76a` | COMM-010 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-8dcb2b3ad4e14a71` | COMM-010 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-2298d8d39dfd5ad1` | COMM-010 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-a7161f851168c0c9` | COMM-010 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-eb50969a1088e883` | COMM-010 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-423de0f98f659c33` | COMM-010 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-78d7d66d25114b6d` | COMM-010 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-bc114a6718e65e19` | COMM-010 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-db80ce937daebed6` | COMM-010 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-11dbeb15da3439d5` | COMM-010 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-bb74c8b11229c336` | COMM-010 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-a94ade5d3a8a4143` | COMM-010 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-11e923a1fadd28a7` | COMM-010 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-4c7180a0d0b4b3fa` | COMM-010 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-ffd5afe1c71fda96` | COMM-010 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-35a0b40593965a59` | COMM-010 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-6b413b435c9261d7` | COMM-010 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-38d23893a606db56` | COMM-010 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-0498d7fe3f5b3761` | COMM-010 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-84a51b08f47cc506` | COMM-010 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-4c8c0d54ddf5a4a7` | COMM-010 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-3ebad3d38f7a0bd8` | COMM-010 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-ca2ad7d11ca422e7` | COMM-010 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-8f034f81626266b3` | COMM-010 | L1 | EP8 | megamoe_cann | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-25cf47093a30b604` | COMM-010 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-f954c23d4256988a` | COMM-010 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-9fd8745447e4414d` | COMM-010 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-480ff818c1820ae8` | COMM-010 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-c4fabbb6f7733088` | COMM-010 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-10cf1a983e91ea9c` | COMM-010 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-bf30ab165e55efeb` | COMM-010 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-bfcba53a5e080126` | COMM-010 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-fa440c0bce360e52` | COMM-010 | L1 | EP8 | megamoe_lueelu | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-a489f2d93b425dc6` | COMM-010 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-c502fa4fc12afd6f` | COMM-010 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-4f4624e498a8a06b` | COMM-010 | L1 | EP8 | megamoe_td | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-4fef15d694dc24f5` | COMM-010 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-99c2968d4e3bc903` | COMM-010 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-84afe699464f99f8` | COMM-010 | L1 | EP8 | moonep | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-0d2feb7cc0e64aac` | COMM-010 | L1 | EP8 | moonep | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-36d0ccf250c4af33` | COMM-010 | L1 | EP8 | moonep | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-a3b050a722c18b6c` | COMM-010 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-13a377659baef905` | COMM-010 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-781588a7642d3be5` | COMM-010 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-30da603511f6b4bb` | COMM-010 | L1 | EP8 | moonep_server_dedup | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `MOE-001-c643957cb8baa985` | MOE-001 | L3 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-daa8afea46e18b4a` | MOE-001 | L3 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-2c8d77e9accb46a3` | MOE-001 | L3 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-83cf437a79749b7f` | MOE-001 | L3 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-11d52f06b6152844` | MOE-001 | L3 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-aba14f44d4eb3706` | MOE-001 | L3 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-880467dfe394105e` | MOE-001 | L3 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-8842ee7b9c77afc3` | MOE-001 | L3 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-3e8150e68af5b587` | MOE-001 | L3 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-b3f68353e23cc7a1` | MOE-001 | L3 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-c6186ef77435c0b3` | MOE-001 | L3 | EP8 | alltoall_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-d44ba06a5dade767` | MOE-001 | L3 | EP8 | alltoall_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-002b8cdf98f56c94` | MOE-001 | L3 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-d40ead4ae86386ea` | MOE-001 | L3 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-918cea0bce6ec3de` | MOE-001 | L3 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |

_200 of 450 task(s) are shown; the complete list is in `failure_summary.md`._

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
| COMM-001 | `COMM-001-02362357d0295b48` | [metrics.json](../operators/alltoall_megatron/COMM-001-02362357d0295b48/metrics.json), [correctness.json](../operators/alltoall_megatron/COMM-001-02362357d0295b48/correctness.json), [status.json](../operators/alltoall_megatron/COMM-001-02362357d0295b48/status.json), [config.yaml](../operators/alltoall_megatron/COMM-001-02362357d0295b48/config.yaml), [samples.jsonl](../operators/alltoall_megatron/COMM-001-02362357d0295b48/samples.jsonl) |
| COMM-001 | `COMM-001-07bf61c7951eff9a` | [metrics.json](../operators/deepep_cann/COMM-001-07bf61c7951eff9a/metrics.json), [correctness.json](../operators/deepep_cann/COMM-001-07bf61c7951eff9a/correctness.json), [status.json](../operators/deepep_cann/COMM-001-07bf61c7951eff9a/status.json), [config.yaml](../operators/deepep_cann/COMM-001-07bf61c7951eff9a/config.yaml), [samples.jsonl](../operators/deepep_cann/COMM-001-07bf61c7951eff9a/samples.jsonl) |
| COMM-001 | `COMM-001-07e060123bc2db03` | [metrics.json](../operators/mc2_fsdpturbo/COMM-001-07e060123bc2db03/metrics.json), [correctness.json](../operators/mc2_fsdpturbo/COMM-001-07e060123bc2db03/correctness.json), [status.json](../operators/mc2_fsdpturbo/COMM-001-07e060123bc2db03/status.json), [config.yaml](../operators/mc2_fsdpturbo/COMM-001-07e060123bc2db03/config.yaml), [samples.jsonl](../operators/mc2_fsdpturbo/COMM-001-07e060123bc2db03/samples.jsonl) |
| COMM-001 | `COMM-001-0847bcdae19d163a` | [metrics.json](../operators/deepep_sglang/COMM-001-0847bcdae19d163a/metrics.json), [correctness.json](../operators/deepep_sglang/COMM-001-0847bcdae19d163a/correctness.json), [status.json](../operators/deepep_sglang/COMM-001-0847bcdae19d163a/status.json), [config.yaml](../operators/deepep_sglang/COMM-001-0847bcdae19d163a/config.yaml), [samples.jsonl](../operators/deepep_sglang/COMM-001-0847bcdae19d163a/samples.jsonl) |
| COMM-001 | `COMM-001-08585bb80b1c183d` | [metrics.json](../operators/alltoallv_gmm_cann/COMM-001-08585bb80b1c183d/metrics.json), [correctness.json](../operators/alltoallv_gmm_cann/COMM-001-08585bb80b1c183d/correctness.json), [status.json](../operators/alltoallv_gmm_cann/COMM-001-08585bb80b1c183d/status.json), [config.yaml](../operators/alltoallv_gmm_cann/COMM-001-08585bb80b1c183d/config.yaml), [samples.jsonl](../operators/alltoallv_gmm_cann/COMM-001-08585bb80b1c183d/samples.jsonl) |

Layout: `operators/<backend>/<task_id>/` (or `baseline_results/...` for an L0 task). `metrics.json` is the complete result record; `samples.jsonl` is one line per iteration per rank; `routing_trace.json` is the routing summary the byte model used.

### 10.3 L0 evidence

_No L0 evidence file was written (this run has no L0 result to report)._

### 10.4 Profiler artifacts

_No profiler artifact was recorded for this run._

### 10.5 Logs

Controller and worker logs are under `../logs/`.

| Task | Log files |
| --- | --- |
| `COMM-001-648fe7476e93d138` | logs/COMM-001-648fe7476e93d138/cdf8d25063954b37b1cc2184dbe2af4d/node-0.log |
| `COMM-001-7f531d15718651dc` | logs/COMM-001-7f531d15718651dc/aa573387195c4b62933a49576ef81974/node-0.log |
| `COMM-001-84ae567095e4cb6b` | logs/COMM-001-84ae567095e4cb6b/4dd10df7b9c84ef0b530c430d6bc71c3/node-0.log |
| `COMM-001-a4715bb33a2d9786` | logs/COMM-001-a4715bb33a2d9786/8b876db4a9d640d18885ccac1e459346/node-0.log |
| `COMM-001-f976d6a5ce0511d9` | logs/COMM-001-f976d6a5ce0511d9/a7594a2eb135461b88c63e239b96000b/node-0.log |
| `COMM-010-861b2ba17153e8c5` | logs/COMM-010-861b2ba17153e8c5/896662422df84f13ab37b166b09df06f/node-0.log |
| `COMM-010-d06ccb36a8285ee2` | logs/COMM-010-d06ccb36a8285ee2/bd69449aa5f248449930f855dfe8feef/node-0.log |
| `LAYER-005-8c398ebbebc6e7b7` | logs/LAYER-005-8c398ebbebc6e7b7/a84ed8e877e64a5699de3f5fedda7431/node-0.log |
| `LAYER-005-c029b4b7639bce0a` | logs/LAYER-005-c029b4b7639bce0a/11357c8c40ee42c99ff67f85cf686212/node-0.log |
| `LAYER-006-7c8dea2820aa2957` | logs/LAYER-006-7c8dea2820aa2957/2a7315e285474a94985f83c3ad187302/node-0.log |
| `LAYER-006-e8908447a06d7e0c` | logs/LAYER-006-e8908447a06d7e0c/fec9ad036aa0409f858f9f20bd67bdf7/node-0.log |
| `MOE-001-11aeeb953ebc2aad` | logs/MOE-001-11aeeb953ebc2aad/64e79f4fbf2043a3a485e86947673ba1/node-0.log |
| `MOE-001-187d8293f0d804fa` | logs/MOE-001-187d8293f0d804fa/9f0cb9649a2e47359e3fb4f1045ab987/node-0.log |
| `MOE-001-37815d005978d20b` | logs/MOE-001-37815d005978d20b/38718d57db4f4ab390c259ec17736797/node-0.log, logs/MOE-001-37815d005978d20b/38718d57db4f4ab390c259ec17736797/rank-0-error.json, logs/MOE-001-37815d005978d20b/38718d57db4f4ab390c259ec17736797/rank-1-error.json, logs/MOE-001-37815d005978d20b/38718d57db4f4ab390c259ec17736797/rank-2-error.json, logs/MOE-001-37815d005978d20b/38718d57db4f4ab390c259ec17736797/rank-3-error.json, logs/MOE-001-37815d005978d20b/38718d57db4f4ab390c259ec17736797/rank-4-error.json, logs/MOE-001-37815d005978d20b/38718d57db4f4ab390c259ec17736797/rank-5-error.json, logs/MOE-001-37815d005978d20b/38718d57db4f4ab390c259ec17736797/rank-6-error.json, logs/MOE-001-37815d005978d20b/38718d57db4f4ab390c259ec17736797/rank-7-error.json |
| `MOE-001-412a12f425f17ac1` | logs/MOE-001-412a12f425f17ac1/e752e4b6f54c4b37a9e059f3cbf7c0a8/node-0.log |
| `MOE-001-46800ab00eb4689e` | logs/MOE-001-46800ab00eb4689e/f51f5d7c657147e1a4fab378e0a9d5dd/node-0.log, logs/MOE-001-46800ab00eb4689e/f51f5d7c657147e1a4fab378e0a9d5dd/rank-0-error.json, logs/MOE-001-46800ab00eb4689e/f51f5d7c657147e1a4fab378e0a9d5dd/rank-1-error.json, logs/MOE-001-46800ab00eb4689e/f51f5d7c657147e1a4fab378e0a9d5dd/rank-2-error.json, logs/MOE-001-46800ab00eb4689e/f51f5d7c657147e1a4fab378e0a9d5dd/rank-3-error.json, logs/MOE-001-46800ab00eb4689e/f51f5d7c657147e1a4fab378e0a9d5dd/rank-4-error.json, logs/MOE-001-46800ab00eb4689e/f51f5d7c657147e1a4fab378e0a9d5dd/rank-5-error.json, logs/MOE-001-46800ab00eb4689e/f51f5d7c657147e1a4fab378e0a9d5dd/rank-6-error.json, logs/MOE-001-46800ab00eb4689e/f51f5d7c657147e1a4fab378e0a9d5dd/rank-7-error.json |
| `MOE-001-46d2f0c884b9caf6` | logs/MOE-001-46d2f0c884b9caf6/10687d4a6aa14958a51c8102a64ff492/node-0.log |
| `MOE-001-4ad1f6c7717f00a9` | logs/MOE-001-4ad1f6c7717f00a9/bb9dabd0a64149e78fd91dc91fc82168/node-0.log |
| `MOE-001-4eb52ff2dda8d007` | logs/MOE-001-4eb52ff2dda8d007/d85fe9420b4f460ca126dc3977ec5f07/node-0.log |
| `MOE-001-56ae9efe26c6c735` | logs/MOE-001-56ae9efe26c6c735/47d42f08e4d54be4a23c75f5f8fc52de/node-0.log |

### 10.6 Charts

16 chart(s) generated, 3 skipped.

| Chart | File |
| --- | --- |
| latency-COMM-001-28cf9a72cb | [latency-COMM-001-28cf9a72cb](charts/latency-COMM-001-28cf9a72cb.png) |
| bandwidth-COMM-001-28cf9a72cb | [bandwidth-COMM-001-28cf9a72cb](charts/bandwidth-COMM-001-28cf9a72cb.png) |
| latency-COMM-001-602268c833 | [latency-COMM-001-602268c833](charts/latency-COMM-001-602268c833.png) |
| latency-MOE-001-483ff27d45 | [latency-MOE-001-483ff27d45](charts/latency-MOE-001-483ff27d45.png) |
| latency-MOE-001-9a11dcfb51 | [latency-MOE-001-9a11dcfb51](charts/latency-MOE-001-9a11dcfb51.png) |
| latency-MOE-001-afc862feda | [latency-MOE-001-afc862feda](charts/latency-MOE-001-afc862feda.png) |
| latency-MOE-001-b32c65cafa | [latency-MOE-001-b32c65cafa](charts/latency-MOE-001-b32c65cafa.png) |
| pareto-08e6dd21aa | [pareto-08e6dd21aa](charts/pareto-08e6dd21aa.png) |
| pareto-8b4a269d64 | [pareto-8b4a269d64](charts/pareto-8b4a269d64.png) |
| expert-load-COMM-001-648fe7476e93d138 | [expert-load-COMM-001-648fe7476e93d138](charts/expert-load-COMM-001-648fe7476e93d138.png) |
| rank-load-COMM-001-648fe7476e93d138 | [rank-load-COMM-001-648fe7476e93d138](charts/rank-load-COMM-001-648fe7476e93d138.png) |
| traffic-COMM-001-648fe7476e93d138 | [traffic-COMM-001-648fe7476e93d138](charts/traffic-COMM-001-648fe7476e93d138.png) |
| expert-load-LAYER-005-8c398ebbebc6e7b7 | [expert-load-LAYER-005-8c398ebbebc6e7b7](charts/expert-load-LAYER-005-8c398ebbebc6e7b7.png) |
| rank-load-LAYER-005-8c398ebbebc6e7b7 | [rank-load-LAYER-005-8c398ebbebc6e7b7](charts/rank-load-LAYER-005-8c398ebbebc6e7b7.png) |
| traffic-LAYER-005-8c398ebbebc6e7b7 | [traffic-LAYER-005-8c398ebbebc6e7b7](charts/traffic-LAYER-005-8c398ebbebc6e7b7.png) |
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

- **Measure a second backend on COMM-001, COMM-010, LAYER-005, LAYER-006, MOE-001 so the single measurement becomes a comparison.** — basis: section 5.2 lists 9 group(s) with one backend only.

### 11.3 Missing profiler data

- **Enable profiling (`benchmark.profiling.enabled: true`) and run the `profile` stage so device-level overlap and idle time can be analysed.** — basis: section 7 reports no profiler evidence.
