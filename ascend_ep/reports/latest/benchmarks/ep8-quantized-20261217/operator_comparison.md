# Backend Comparison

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

## Measurements excluded from comparison

A record is excluded when it is not an accepted measurement, or when an L0 execution path is not `verified`.

| Task | Case | Backend | Status | Reason |
| --- | --- | --- | --- | --- |
| COMM-009-bce12a9869688ee0 | COMM-009 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-009-36c6684331e6ea18 | COMM-009 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-009-026c6493e97464c9 | COMM-009 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-009-51517b4726b19312 | COMM-009 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| COMM-009-f4ad7b70a411e19e | COMM-009 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-009-25475507d97677a6 | COMM-009 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-009-53161518ecf22d32 | COMM-009 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-009-a8fc45f217e8c853 | COMM-009 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-009-f66465b63a18a122 | COMM-009 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-009-817efbc484c10a79 | COMM-009 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-009-7d7498427396472d | COMM-009 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-009-056c6874958c2289 | COMM-009 | deepep_cann | not_implemented | the task status is not_implemented, not `passed` |
| COMM-009-62e51ce0b3706682 | COMM-009 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-009-5b3f5a699f6c7c78 | COMM-009 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-009-5b8fb8a8465a2284 | COMM-009 | deepep_sglang | not_implemented | the task status is not_implemented, not `passed` |
| COMM-009-ef8b47ba8b275753 | COMM-009 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-009-eabdcf0f576137ee | COMM-009 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-009-6d4960bf063d3e8c | COMM-009 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-009-ea6e55d001c4b2c1 | COMM-009 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-009-f3cd83f08f69cf60 | COMM-009 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-009-f83fa8ea325baa12 | COMM-009 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| COMM-009-783f4b2865473eef | COMM-009 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-009-d71a95a8658313fb | COMM-009 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-009-46436868a00dec1c | COMM-009 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-009-d3aa9e5dca9eff99 | COMM-009 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-009-6dd6878c6eb4aeb5 | COMM-009 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-009-3d7d196d1c43a222 | COMM-009 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| COMM-009-822c690a1729b276 | COMM-009 | moonep | not_implemented | the task status is not_implemented, not `passed` |
| COMM-009-6ca97910f2c951e5 | COMM-009 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| COMM-009-ed5890f1c992eba8 | COMM-009 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-da28054cc53b9a12 | FUSE-008 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-5e364b34f01ff6ca | FUSE-008 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-24f442abc4d185cf | FUSE-008 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-a2ea256c44653efa | FUSE-008 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-05d4e1dff3598b85 | FUSE-008 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-3e37086cd36811c3 | FUSE-008 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-c2be00c0b6fcea83 | FUSE-008 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-1e22cf561edb9ee5 | FUSE-008 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-b24befb123b0243f | FUSE-008 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-dfa7a69913e960f5 | FUSE-008 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-c84fa45897107e66 | FUSE-008 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-44823998a6147cf1 | FUSE-008 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-3a22191f0b4eba8c | FUSE-008 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-15c29249b4d33188 | FUSE-008 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-1eda3988e3157e22 | FUSE-008 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-ef8c62382ddc6484 | FUSE-008 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-ae1e95f9b44c1ea4 | FUSE-008 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-b6907ef0670e069f | FUSE-008 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-da140d77ba1bc8de | FUSE-008 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-9174f07c7dc88f6f | FUSE-008 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-b171979998a0ecc7 | FUSE-008 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-42e0ebd24e26ecd9 | FUSE-008 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-31ebb26564ebf581 | FUSE-008 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-06025799eb4c9cab | FUSE-008 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-8064c6cc473991e9 | FUSE-008 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-88e4d0708e49d7d5 | FUSE-008 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-c988e880255dceb3 | FUSE-008 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-107492075afd176e | FUSE-008 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-e36e0ce6ea263283 | FUSE-008 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-6646a9246b712176 | FUSE-008 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-ba7d2b165aa192fc | FUSE-008 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| MOE-006-3ce7468d9de7b6fe | MOE-006 | allgather_overlap_mindspeed | runtime_failed | the task status is runtime_failed, not `passed` |
| MOE-006-59e978cc74e6dd3f | MOE-006 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-006-8b355c0c61a8e86a | MOE-006 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-006-d3821571fad25e59 | MOE-006 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| MOE-006-4ba36f408cdc72b3 | MOE-006 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| MOE-006-6fe1a9c835866537 | MOE-006 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
