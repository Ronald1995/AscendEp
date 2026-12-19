# Backend Comparison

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

## Measurements excluded from comparison

A record is excluded when it is not an accepted measurement, or when an L0 execution path is not `verified`.

| Task | Case | Backend | Status | Reason |
| --- | --- | --- | --- | --- |
| COMM-001-60bd57ee8c97babc | COMM-001 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-79f271f64a9f4888 | COMM-001 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-bd61c39645c7090c | COMM-001 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-2513a27dc9362172 | COMM-001 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-001-b1b87154a63efdd9 | COMM-001 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-001-094c57293c04c407 | COMM-001 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-001-291f0423dcde19c0 | COMM-001 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-001-675854c4292d9808 | COMM-001 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-001-bd4e8f23f5abbd9d | COMM-001 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| COMM-001-e9cfab523f68a356 | COMM-001 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| COMM-001-e9f5edc2452cf050 | COMM-001 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| COMM-001-85921dfe34c5b77b | COMM-001 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-ec72968c36610944 | COMM-001 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-f9de27596eeaa0b8 | COMM-001 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-89af7b16b27c77d8 | COMM-001 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-001-d91ff73f426923b3 | COMM-001 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-001-02362357d0295b48 | COMM-001 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-001-3ba1caf00e413df4 | COMM-001 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-001-ae744517f61a40a8 | COMM-001 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-001-08585bb80b1c183d | COMM-001 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-99e29466a73bb193 | COMM-001 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-fe20084d2901478f | COMM-001 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-1bfbc72f98881f19 | COMM-001 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-2a2a1912760e035d | COMM-001 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-e959085aab5b1185 | COMM-001 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-9de6fccd74a1ca21 | COMM-001 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-b9fe79a31f8fee35 | COMM-001 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-c7674d872c72ff94 | COMM-001 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-0dc50a79d6d5f744 | COMM-001 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-001-7f55b412b756a5b0 | COMM-001 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-001-07bf61c7951eff9a | COMM-001 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-b0be8da5e05b4f0a | COMM-001 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-bd3dbdccf815b3f3 | COMM-001 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-91fb1a43f82742bb | COMM-001 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-001-a2b75b02276cdf37 | COMM-001 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-001-418a4e6566beff2a | COMM-001 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-001-e204e94f75f72e6b | COMM-001 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-001-0847bcdae19d163a | COMM-001 | deepep_sglang | not_implemented | the task status is not_implemented, not `passed` |
| COMM-001-66ad9a24f99c44f1 | COMM-001 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-001-7a615a63529df54a | COMM-001 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-001-65545ce6c73cbf53 | COMM-001 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-9ecf895b008939ab | COMM-001 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-da5aaffeabf093ad | COMM-001 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-2e8e201d0dbbc94b | COMM-001 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-001-611a12a8f8684965 | COMM-001 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-001-df5b0d0e36d0f6d7 | COMM-001 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-001-5790f9f64b83203f | COMM-001 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-001-5d4087b48f44277f | COMM-001 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-001-c8fab4eecd0b7b7f | COMM-001 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-001-41f267139fd97d27 | COMM-001 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-6d0fe7d53de658bb | COMM-001 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-e5ee5349651f6f7d | COMM-001 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-656c5b87d1d837df | COMM-001 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-8507236fded983c8 | COMM-001 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-c5f1cbe4cb5c2ddb | COMM-001 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-44169626c0fb467d | COMM-001 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-7e88ee5f5abc5b4f | COMM-001 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-da66b07f1e965b0d | COMM-001 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-17fdf715bc3028a9 | COMM-001 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| COMM-001-217603658271ee88 | COMM-001 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| COMM-001-a6f8248431f8d747 | COMM-001 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| COMM-001-47923467fd0944fe | COMM-001 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| COMM-001-52ba6b38873fedb8 | COMM-001 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| COMM-001-8983cc8d9bbc3259 | COMM-001 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| COMM-001-07e060123bc2db03 | COMM-001 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-1d102bd10a197cdf | COMM-001 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-7683a34e2c4f993b | COMM-001 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-8328a37a1b6a7bb3 | COMM-001 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-8758cd07600b7f5c | COMM-001 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-de81fcdf70496485 | COMM-001 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-307680eba771dd15 | COMM-001 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-001-80a87b4a42caed96 | COMM-001 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-001-e433a169cefa7610 | COMM-001 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-001-503b0b67dc67f680 | COMM-001 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-78209126f1570a4d | COMM-001 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-c8248265075f9b25 | COMM-001 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-cd03c215ef12352c | COMM-001 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-001-fe4f372a04f18527 | COMM-001 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-001-ff7650f16f161851 | COMM-001 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-001-2dc8aa9e6c398778 | COMM-001 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| COMM-001-c6c48c2a8d6662bb | COMM-001 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| COMM-001-ee27213950bacdc8 | COMM-001 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| COMM-001-15e058f94b3d1206 | COMM-001 | moonep | unsupported | the task status is unsupported, not `passed` |
| COMM-001-885798a4ce0c5c27 | COMM-001 | moonep | unsupported | the task status is unsupported, not `passed` |
| COMM-001-89f6aef7ca34eeeb | COMM-001 | moonep | unsupported | the task status is unsupported, not `passed` |
| COMM-001-1f239a0f66531af1 | COMM-001 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| COMM-001-998ff4b230ad16a4 | COMM-001 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| COMM-001-b4804631ac817b7c | COMM-001 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| COMM-001-1cce7f42c8e41695 | COMM-001 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| COMM-001-7d8c8681cd3326de | COMM-001 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| COMM-001-f430f197fe8dd6d2 | COMM-001 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| COMM-010-784b367b486abf16 | COMM-010 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-83d65229a1b443a5 | COMM-010 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-8bda33b280451655 | COMM-010 | allgather_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-352d69b01644b4a0 | COMM-010 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-010-48cbe5cd5fb3c8f5 | COMM-010 | allgather_hccl | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-8f62dd74b64121cf | COMM-010 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-010-17eba3e69a680a6a | COMM-010 | allgather_megatron | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-5cdd73cbbb34c216 | COMM-010 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-010-8bcf407f1705fd56 | COMM-010 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-010-63b9479711790e99 | COMM-010 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| COMM-010-96cbe2e34b35bace | COMM-010 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| COMM-010-e1ca763ecb05acc9 | COMM-010 | allgather_overlap_mindspeed | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-b7ae57e634d6d609 | COMM-010 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-c42e191aa90c2279 | COMM-010 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-fa8e282a78fdb97c | COMM-010 | alltoall_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-0de571baf0a25e00 | COMM-010 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-010-8c7ad2dbcb2a7248 | COMM-010 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-010-bae42f68fabcba70 | COMM-010 | alltoall_hccl | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-5b22aebb5493735b | COMM-010 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-010-ad7783f36d157cf7 | COMM-010 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-010-c87aeaed24158e49 | COMM-010 | alltoall_megatron | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-5c0e781fd7891232 | COMM-010 | alltoallv_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-7b037dd65622e94b | COMM-010 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-010-9d77ce50792cbc9b | COMM-010 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-010-05303d1c6ae222e2 | COMM-010 | alltoallv_quant_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-10827ec171fce3c0 | COMM-010 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-010-39496e30023a76ec | COMM-010 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-010-49471e72675f1cc9 | COMM-010 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-63219c4186d790ae | COMM-010 | chunkmoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-b258f0d4e71a55e3 | COMM-010 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-355372b621bf3349 | COMM-010 | deepep_ascend | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-507bcd7c8eb2c926 | COMM-010 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-010-6c93e50630a7b251 | COMM-010 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-010-210f05b2efa0da37 | COMM-010 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-010-b23710c3edb218e8 | COMM-010 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-010-b4ccf8a2d9de9091 | COMM-010 | deepep_cann | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-60e8e5746c8afd4b | COMM-010 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-010-ef7c21f156a27731 | COMM-010 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-010-f20b23b98eaac3ed | COMM-010 | deepep_direct_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-5c75198f86c15b12 | COMM-010 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-010-7ab5c4a1bf7e0df9 | COMM-010 | deepep_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-82a33f1bbdaf0b73 | COMM-010 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-010-07d9d260f5aceffb | COMM-010 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-010-13366a55ff907077 | COMM-010 | deepep_sglang | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-2cfafc89cdf1985a | COMM-010 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-010-5862616ad10d696d | COMM-010 | domino_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-9235fb048de11d96 | COMM-010 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-e2af20cafdd34859 | COMM-010 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-692f273c882dd76a | COMM-010 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-010-8dcb2b3ad4e14a71 | COMM-010 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-010-afddf3a427437d68 | COMM-010 | ep_gmm_fused_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-2298d8d39dfd5ad1 | COMM-010 | fused_deep_moe_sglang | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-a7161f851168c0c9 | COMM-010 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-010-eb50969a1088e883 | COMM-010 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-010-423de0f98f659c33 | COMM-010 | fused_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-78d7d66d25114b6d | COMM-010 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-bc114a6718e65e19 | COMM-010 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-11dbeb15da3439d5 | COMM-010 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-010-bb74c8b11229c336 | COMM-010 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-010-db80ce937daebed6 | COMM-010 | mc2_combine_add_rmsnorm_cann | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-11e923a1fadd28a7 | COMM-010 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-010-4c7180a0d0b4b3fa | COMM-010 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-010-a94ade5d3a8a4143 | COMM-010 | mc2_dispatch_cann | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-35a0b40593965a59 | COMM-010 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| COMM-010-6b413b435c9261d7 | COMM-010 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| COMM-010-ffd5afe1c71fda96 | COMM-010 | mc2_dispatch_cann_v1 | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-0498d7fe3f5b3761 | COMM-010 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| COMM-010-38d23893a606db56 | COMM-010 | mc2_dispatch_cann_v3 | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-84a51b08f47cc506 | COMM-010 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| COMM-010-3ebad3d38f7a0bd8 | COMM-010 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-4c8c0d54ddf5a4a7 | COMM-010 | mc2_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-ca2ad7d11ca422e7 | COMM-010 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-25cf47093a30b604 | COMM-010 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-010-8f034f81626266b3 | COMM-010 | megamoe_cann | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-f954c23d4256988a | COMM-010 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-010-480ff818c1820ae8 | COMM-010 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-010-9fd8745447e4414d | COMM-010 | megamoe_deepgemm_ascend | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-c4fabbb6f7733088 | COMM-010 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-010-10cf1a983e91ea9c | COMM-010 | megamoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-bf30ab165e55efeb | COMM-010 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-bfcba53a5e080126 | COMM-010 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-010-a489f2d93b425dc6 | COMM-010 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-010-c502fa4fc12afd6f | COMM-010 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-010-fa440c0bce360e52 | COMM-010 | megamoe_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-4f4624e498a8a06b | COMM-010 | megamoe_td | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-4fef15d694dc24f5 | COMM-010 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| COMM-010-99c2968d4e3bc903 | COMM-010 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| COMM-010-0d2feb7cc0e64aac | COMM-010 | moonep | unsupported | the task status is unsupported, not `passed` |
| COMM-010-36d0ccf250c4af33 | COMM-010 | moonep | unsupported | the task status is unsupported, not `passed` |
| COMM-010-84afe699464f99f8 | COMM-010 | moonep | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-13a377659baef905 | COMM-010 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| COMM-010-781588a7642d3be5 | COMM-010 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| COMM-010-a3b050a722c18b6c | COMM-010 | moonep_dynamic_planner | not_applicable | the task status is not_applicable, not `passed` |
| COMM-010-30da603511f6b4bb | COMM-010 | moonep_server_dedup | not_applicable | the task status is not_applicable, not `passed` |
| MOE-001-c643957cb8baa985 | MOE-001 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-daa8afea46e18b4a | MOE-001 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-2c8d77e9accb46a3 | MOE-001 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| MOE-001-83cf437a79749b7f | MOE-001 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| MOE-001-11d52f06b6152844 | MOE-001 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| MOE-001-aba14f44d4eb3706 | MOE-001 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| MOE-001-880467dfe394105e | MOE-001 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| MOE-001-8842ee7b9c77afc3 | MOE-001 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| MOE-001-3e8150e68af5b587 | MOE-001 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-b3f68353e23cc7a1 | MOE-001 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-c6186ef77435c0b3 | MOE-001 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| MOE-001-d44ba06a5dade767 | MOE-001 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| MOE-001-002b8cdf98f56c94 | MOE-001 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| MOE-001-d40ead4ae86386ea | MOE-001 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| MOE-001-918cea0bce6ec3de | MOE-001 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-c9637cccd64debff | MOE-001 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-0070b8b83dc32046 | MOE-001 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-974dc6158252f1de | MOE-001 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-d1f28b1e728a3bb2 | MOE-001 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-27f60a4a8d44c0c3 | MOE-001 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-c6f880a7eb55275c | MOE-001 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-704b1cc2fefc49c7 | MOE-001 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| MOE-001-c32426378574f5ed | MOE-001 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| MOE-001-0581a042f1cf307b | MOE-001 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-659003191862bd3b | MOE-001 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-d111d6dbccbf23af | MOE-001 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-63103be2e7cec14e | MOE-001 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-001-eed3b5a1f3a588af | MOE-001 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-001-33de3dc3d4d45010 | MOE-001 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-001-ea1471de6ef410b1 | MOE-001 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-001-61130be5140b1f91 | MOE-001 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| MOE-001-70ec707356b34b06 | MOE-001 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| MOE-001-b5be917d99724015 | MOE-001 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-f27191400d30cae5 | MOE-001 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-43008da43530a97d | MOE-001 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-001-9eb19beb181ff479 | MOE-001 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-001-0b01bd66e831121d | MOE-001 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| MOE-001-5d825c7d7c540c47 | MOE-001 | fused_deep_moe_sglang | runtime_failed | the task status is runtime_failed, not `passed` |
| MOE-001-bbe995d64a78aad7 | MOE-001 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| MOE-001-42e5820504b01f0e | MOE-001 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-a631f43a1bf2d901 | MOE-001 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-3c9ad00605bfb043 | MOE-001 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-9d15ac0ca4f5d1a4 | MOE-001 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-b078f8aed2ebbb7f | MOE-001 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-2c93dacbcfb91935 | MOE-001 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-32bf44352b631d38 | MOE-001 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-37815d005978d20b | MOE-001 | mc2_dispatch_cann | runtime_failed | the task status is runtime_failed, not `passed` |
| MOE-001-cc2b848d3c641913 | MOE-001 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| MOE-001-e8d6170db28d0445 | MOE-001 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| MOE-001-eeb1969b7d5bb931 | MOE-001 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| MOE-001-4b094d56c53141c2 | MOE-001 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| MOE-001-626bc035c460bb73 | MOE-001 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| MOE-001-aa97f2c36670d3f7 | MOE-001 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| MOE-001-c54adf0b4f67ec38 | MOE-001 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-cad0ba2549b5edba | MOE-001 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-46800ab00eb4689e | MOE-001 | megamoe_cann | correctness_failed | the task status is correctness_failed, not `passed` |
| MOE-001-78ed0d0c65e183dc | MOE-001 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-8a3a4ee582482545 | MOE-001 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-ab8bc5b24463fe01 | MOE-001 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| MOE-001-f25c9c094fb54b74 | MOE-001 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| MOE-001-b7d0a0d928678a6f | MOE-001 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-b98b4b41fa5d4ec6 | MOE-001 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-001-31dd19153d0387a4 | MOE-001 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-001-c9e3ea6f5503cc4f | MOE-001 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-001-e96cfa42e6a9db33 | MOE-001 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-001-44cc2144718e17d1 | MOE-001 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| MOE-001-aa1678b82d80ea1c | MOE-001 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| MOE-001-eb6efea911581e17 | MOE-001 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| MOE-001-08a30013d61ab323 | MOE-001 | moonep | unsupported | the task status is unsupported, not `passed` |
| MOE-001-1d51f352840a3935 | MOE-001 | moonep | unsupported | the task status is unsupported, not `passed` |
| MOE-001-289a185604078943 | MOE-001 | moonep | unsupported | the task status is unsupported, not `passed` |
| MOE-001-27fdb05a4c04ee84 | MOE-001 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| MOE-001-78dd5dd049449bad | MOE-001 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| MOE-001-e7e72e005c3989df | MOE-001 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| MOE-001-76ac584bfc4d43d7 | MOE-001 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| MOE-001-8020f0a15e75b791 | MOE-001 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| MOE-001-d202cc6f7ecfef54 | MOE-001 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-8986af8f3fca4150 | LAYER-005 | allgather_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-c7392a87fbb5bdfc | LAYER-005 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-f0b2a145b2625d66 | LAYER-005 | allgather_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-1766685797fdfbbc | LAYER-005 | allgather_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-599a426600df57d2 | LAYER-005 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-f41e19affc5c6457 | LAYER-005 | allgather_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-0380678c2a3c17d7 | LAYER-005 | allgather_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-bc080c7f50529937 | LAYER-005 | allgather_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-fe1b917e1bb9eb7d | LAYER-005 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-24374618f80f8ddc | LAYER-005 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-a7fc6884e5aa64e7 | LAYER-005 | allgather_overlap_mindspeed | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-ad712e4b3e4e46f0 | LAYER-005 | allgather_overlap_mindspeed | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-36f6ee475783c5d6 | LAYER-005 | alltoall_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-af3706de0f991bb6 | LAYER-005 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-da14cde58e927562 | LAYER-005 | alltoall_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-777405f20be2bf80 | LAYER-005 | alltoall_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-8bfba8ad2ac1e1d1 | LAYER-005 | alltoall_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-685ca37384db0014 | LAYER-005 | alltoall_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-af588147b262244d | LAYER-005 | alltoall_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-b5b5e63bbee664da | LAYER-005 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-3ddd960e5a115607 | LAYER-005 | alltoallv_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-61f7d51fe8594c46 | LAYER-005 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-fc7ba94f2ddc8af1 | LAYER-005 | alltoallv_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-1edebc3481a9321c | LAYER-005 | alltoallv_quant_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-a461848ddaa3ab88 | LAYER-005 | alltoallv_quant_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-d9f3ebc1b33cd88b | LAYER-005 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-49ce035a560ce4cc | LAYER-005 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-76e844d26ad86777 | LAYER-005 | chunkmoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-d9988f3da63950b5 | LAYER-005 | chunkmoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-60d0a8f464e35b43 | LAYER-005 | deepep_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-a38efe7fd5456b07 | LAYER-005 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-b795b8cf9583139c | LAYER-005 | deepep_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-1cfa1829622114a2 | LAYER-005 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-4b0343da43bae3ca | LAYER-005 | deepep_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-9703230d9b2c66af | LAYER-005 | deepep_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-f6be8931b2fb5207 | LAYER-005 | deepep_direct_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-faa96c86d986e968 | LAYER-005 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-fdcc39ae6dc10b69 | LAYER-005 | deepep_direct_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-0f2237a6aad4ae60 | LAYER-005 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-1c44c3d83f6ec0fa | LAYER-005 | deepep_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-f354fc0d83290a81 | LAYER-005 | deepep_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-0e4ee61e1b5663e2 | LAYER-005 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-779261db43803a93 | LAYER-005 | deepep_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-fcfbd5e0d42dd064 | LAYER-005 | deepep_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-62396f175ac37681 | LAYER-005 | domino_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-7d5ff0617fdb149e | LAYER-005 | domino_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-a15872704b71d02f | LAYER-005 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-4c0c3bb0394ec8b0 | LAYER-005 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-b31d5b63f742b8b2 | LAYER-005 | ep_gmm_fused_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-e81d8b53b264db6a | LAYER-005 | ep_gmm_fused_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-1d010b484bef8ab5 | LAYER-005 | fused_deep_moe_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-27ccbacaad9cf814 | LAYER-005 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-cc6514adc2c07e1c | LAYER-005 | fused_deep_moe_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-4def469102e7b109 | LAYER-005 | fused_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-9d5cfa741060904f | LAYER-005 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-e76280ffbd470b42 | LAYER-005 | fused_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-c73f722bb852e33b | LAYER-005 | mc2_combine_add_rmsnorm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-caf52312763b3c0c | LAYER-005 | mc2_combine_add_rmsnorm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-ed7068bdd32a0ec2 | LAYER-005 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-0e296e07dc43cd97 | LAYER-005 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-12d3ad28737b313f | LAYER-005 | mc2_dispatch_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-400fab9faed50bd1 | LAYER-005 | mc2_dispatch_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-10297cf916e7ef09 | LAYER-005 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-62dd932c05d787c0 | LAYER-005 | mc2_dispatch_cann_v1 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-df3d00fa6b6330b7 | LAYER-005 | mc2_dispatch_cann_v1 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-0ba74312456f0cd0 | LAYER-005 | mc2_dispatch_cann_v3 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-752c860216f4d97d | LAYER-005 | mc2_dispatch_cann_v3 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-b335b6d5ba4cdae1 | LAYER-005 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-456b91dc95a311ef | LAYER-005 | mc2_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-5a3efe339c29b887 | LAYER-005 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-a018a7ac69fbf6e3 | LAYER-005 | mc2_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-0ef14c649fea41bc | LAYER-005 | megamoe_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-4f20ad927130837c | LAYER-005 | megamoe_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-e2f6a4267a7174f8 | LAYER-005 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-3f976a32f96847bf | LAYER-005 | megamoe_deepgemm_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-90b7e2294d3f6c50 | LAYER-005 | megamoe_deepgemm_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-9baf8ab125afceb0 | LAYER-005 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-8f515959b2125fa6 | LAYER-005 | megamoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-9217a6c9ee4b9576 | LAYER-005 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-f09a7a0a94df02bc | LAYER-005 | megamoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-1b7bafd8aa7c9509 | LAYER-005 | megamoe_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-607fa8e38c4e300c | LAYER-005 | megamoe_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-97fd2338a5824e0e | LAYER-005 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-143276bf7a90b7af | LAYER-005 | megamoe_td | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-41e409ed497d6c1e | LAYER-005 | megamoe_td | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-6bd2a20a876b7ad7 | LAYER-005 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-02226391f65ef9f3 | LAYER-005 | moonep | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-21d74b87f782705e | LAYER-005 | moonep | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-ee17af8b94fc161d | LAYER-005 | moonep | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-122ddb83552f0692 | LAYER-005 | moonep_dynamic_planner | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-9535672e1b548613 | LAYER-005 | moonep_dynamic_planner | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-b5ed27d4a5a2a6de | LAYER-005 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| LAYER-005-59dbdb16f0931e73 | LAYER-005 | moonep_server_dedup | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-005-b5b483e559e41765 | LAYER-005 | moonep_server_dedup | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-93b855f123e8a744 | LAYER-006 | allgather_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-b85fd729644bbb6d | LAYER-006 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-c6ac0e225c3d27c5 | LAYER-006 | allgather_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-2dcf38d076490bed | LAYER-006 | allgather_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-4eef050112a21b13 | LAYER-006 | allgather_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-fdd2a41d70f59edf | LAYER-006 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-4b156725ad0c9f7c | LAYER-006 | allgather_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-bef60358199e0f2e | LAYER-006 | allgather_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-cae1d1f1c551b146 | LAYER-006 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-2fe7b61220da6206 | LAYER-006 | allgather_overlap_mindspeed | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-4080fe7a08fffdcd | LAYER-006 | allgather_overlap_mindspeed | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-bf65b9bdff728cb4 | LAYER-006 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-45a731b3f195e4f1 | LAYER-006 | alltoall_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-8d4c77d8a4b64bf5 | LAYER-006 | alltoall_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-d3f2bb6b075b1f31 | LAYER-006 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-2be6ff3008233dcf | LAYER-006 | alltoall_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-b3b4550c8202f0eb | LAYER-006 | alltoall_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-16116bec2f7340e1 | LAYER-006 | alltoall_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-81ddb7191198004a | LAYER-006 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-b60a401665271399 | LAYER-006 | alltoall_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-0126bc5c3ddf8e6d | LAYER-006 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-a518e58ae6b6f83d | LAYER-006 | alltoallv_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-aa51d053a63025cf | LAYER-006 | alltoallv_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-4c9ea2d0c78b44c0 | LAYER-006 | alltoallv_quant_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-783260687432e719 | LAYER-006 | alltoallv_quant_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-8258527372575459 | LAYER-006 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-2c2c57ffb2c50428 | LAYER-006 | chunkmoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-5d0b27f9feacb977 | LAYER-006 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-853e7a9741cbd2e2 | LAYER-006 | chunkmoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-0300cf80d0118cee | LAYER-006 | deepep_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-1ca8634072ecf351 | LAYER-006 | deepep_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-93d6d4dc91055613 | LAYER-006 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-5527c0c1f7f48b77 | LAYER-006 | deepep_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-b2b6c93acc1978f8 | LAYER-006 | deepep_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-fdee1c880e4ebc5b | LAYER-006 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-035ce03ed4c7b2ff | LAYER-006 | deepep_direct_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-1a3ed9e79a0eadb0 | LAYER-006 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-d248655c800ff830 | LAYER-006 | deepep_direct_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-961593690810f5f9 | LAYER-006 | deepep_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-cc8be20192b04e84 | LAYER-006 | deepep_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-d9e70fd2c82bf8e2 | LAYER-006 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-452e453b02007d23 | LAYER-006 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-7465e26898150a31 | LAYER-006 | deepep_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-deac6eeef1dd0821 | LAYER-006 | deepep_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-29f0a18f207efe8d | LAYER-006 | domino_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-2cd5baff9965012f | LAYER-006 | domino_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-cfce8c41f4d52400 | LAYER-006 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-b487c32abbe21409 | LAYER-006 | ep_gmm_fused_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-d0c4aa692278347c | LAYER-006 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-ee52cc1d03903195 | LAYER-006 | ep_gmm_fused_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-516d80708704ad3f | LAYER-006 | fused_deep_moe_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-b5cc92d22a74825d | LAYER-006 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-fc782dc40ab2d781 | LAYER-006 | fused_deep_moe_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-059aaa431ba7bb78 | LAYER-006 | fused_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-68b4f85da1e219c3 | LAYER-006 | fused_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-c618be547a2fc78c | LAYER-006 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-8bc3892a552aaac7 | LAYER-006 | mc2_combine_add_rmsnorm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-8ccc635c92c9177a | LAYER-006 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-dc611ab82607df00 | LAYER-006 | mc2_combine_add_rmsnorm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-09c98520d0c8c7fa | LAYER-006 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-c43a6738508c4149 | LAYER-006 | mc2_dispatch_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-f636b098a400663e | LAYER-006 | mc2_dispatch_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-1cc8befed6ec643f | LAYER-006 | mc2_dispatch_cann_v1 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-2ec0ccad808ef164 | LAYER-006 | mc2_dispatch_cann_v1 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-ec011181cd5f0c87 | LAYER-006 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-14e85e3ff2502426 | LAYER-006 | mc2_dispatch_cann_v3 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-41a8a828ef93983d | LAYER-006 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-fedac906cdc3b52f | LAYER-006 | mc2_dispatch_cann_v3 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-6ea74696c8e38f53 | LAYER-006 | mc2_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-a1514330dc492477 | LAYER-006 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-a4bfb496d2c60885 | LAYER-006 | mc2_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-3ae86d94f2c86351 | LAYER-006 | megamoe_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-56d3b89b9d48b6c0 | LAYER-006 | megamoe_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-c3a7ec4ed07976d6 | LAYER-006 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-0ca459e2ae05cc4a | LAYER-006 | megamoe_deepgemm_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-8f2fd15b8db3cb1d | LAYER-006 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-f399cc000f342b0c | LAYER-006 | megamoe_deepgemm_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-0d9e982f8b8743c9 | LAYER-006 | megamoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-4289e3c8311b6bd2 | LAYER-006 | megamoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-bab2c8fa90038b71 | LAYER-006 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-9d525429589dd95e | LAYER-006 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-c49d4c078844ce20 | LAYER-006 | megamoe_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-e9fc57b8dcb2ad11 | LAYER-006 | megamoe_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-56a0b54de4ba7345 | LAYER-006 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-5e1ed16a915f6422 | LAYER-006 | megamoe_td | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-5ffef0923700b364 | LAYER-006 | megamoe_td | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-47534dc0e830f475 | LAYER-006 | moonep | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-9c83d789d30169cf | LAYER-006 | moonep | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-e2958685403f25e4 | LAYER-006 | moonep | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-9b1533ee31e2a278 | LAYER-006 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| LAYER-006-d814e73007ec94b0 | LAYER-006 | moonep_dynamic_planner | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-f079d17d9671bf48 | LAYER-006 | moonep_dynamic_planner | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-5283fb4340a2770c | LAYER-006 | moonep_server_dedup | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-006-f0a628f4d33cabb9 | LAYER-006 | moonep_server_dedup | not_applicable | the task status is not_applicable, not `passed` |
