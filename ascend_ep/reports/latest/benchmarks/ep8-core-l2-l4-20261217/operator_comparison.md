# Backend Comparison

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

## Measurements excluded from comparison

A record is excluded when it is not an accepted measurement, or when an L0 execution path is not `verified`.

| Task | Case | Backend | Status | Reason |
| --- | --- | --- | --- | --- |
| FUSE-001-93810d4ea2ef395a | FUSE-001 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-aaa36f0dff8920f3 | FUSE-001 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-07c72e5edec73575 | FUSE-001 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-7062590c621a8ef9 | FUSE-001 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-2dba79afe933e74e | FUSE-001 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-280f3b40e1d4d353 | FUSE-001 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-1216bbc88f366cf7 | FUSE-001 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-3bfc15081e185fff | FUSE-001 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-d14e478335984f1d | FUSE-001 | deepep_cann | not_implemented | the task status is not_implemented, not `passed` |
| FUSE-001-1cd0e67f6c3df9f1 | FUSE-001 | deepep_sglang | not_implemented | the task status is not_implemented, not `passed` |
| FUSE-001-b146fecc53617f2f | FUSE-001 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-3cd92626a35c68e5 | FUSE-001 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-5ea825e411883995 | FUSE-001 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-a331b3f879370d06 | FUSE-001 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-4ea2c93b49121f12 | FUSE-001 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-88b2d2496c5170dc | FUSE-001 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-83537f3b7873097d | FUSE-001 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-dea1d2526f7ff7cf | FUSE-001 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-f0029c9f9cdb8564 | FUSE-001 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-2f9415d84f0cf095 | FUSE-001 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-3aa97962af20d6fc | FUSE-001 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-db8811758f8a5257 | FUSE-001 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-f2a4f1408d836b7e | FUSE-001 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-7e5674af3444480b | FUSE-001 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-58c67b51ac92f6cc | FUSE-001 | moonep | not_implemented | the task status is not_implemented, not `passed` |
| FUSE-001-027db788084d8605 | FUSE-001 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-001-247ba5ed45c45b99 | FUSE-001 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-e2681e2390d376f9 | FUSE-002 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-6ab64931ecefde6d | FUSE-002 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-fb586991c07bb174 | FUSE-002 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-a2e8c8f3a6b65800 | FUSE-002 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-9bda3ed3c47d7528 | FUSE-002 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-1c6d8626d96e57e2 | FUSE-002 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-b810f82e2ae6b77d | FUSE-002 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-1392c3fd87dd5c29 | FUSE-002 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-0e6fd5a1dc40edd5 | FUSE-002 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-90ecf9a0615452f8 | FUSE-002 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-6d018fa44f72d076 | FUSE-002 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-b2117b184fcc981e | FUSE-002 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-154ccb1746de6cb7 | FUSE-002 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-ed4a2bd6f2feb210 | FUSE-002 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-5219b8469a40f432 | FUSE-002 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-0fabd3805b2ace36 | FUSE-002 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-18fef74cd049ce56 | FUSE-002 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-ff3ede615caf8898 | FUSE-002 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-425022db2da51e0f | FUSE-002 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-6ffb1e5eae41cca9 | FUSE-002 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-1eefaa3209b98ba6 | FUSE-002 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-1ee255b3d21f28a1 | FUSE-002 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-b9102fb18572ee45 | FUSE-002 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-33f39dce8cbbe89d | FUSE-002 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-157d3d176a06fa6a | FUSE-002 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-bcf2cf3bf1f3c6a8 | FUSE-002 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-f0f95aab35c658b7 | FUSE-002 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-8a2aa5b9ba9878bc | FUSE-002 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-4d8b7fced5e268b7 | FUSE-002 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-002-f8c3aeafc06ebb43 | FUSE-002 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-ce91221439fa00e3 | FUSE-003 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-65d7009c9703f0a3 | FUSE-003 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-ae362fbda4b4a214 | FUSE-003 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-73d2237baa0d4624 | FUSE-003 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-79959fb292b25003 | FUSE-003 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-1743414600373bca | FUSE-003 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-bde009367e61abab | FUSE-003 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-e9de0665c9d52a01 | FUSE-003 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-6daa90d61c23bc96 | FUSE-003 | deepep_cann | not_implemented | the task status is not_implemented, not `passed` |
| FUSE-003-79ef12f334dcf24e | FUSE-003 | deepep_sglang | not_implemented | the task status is not_implemented, not `passed` |
| FUSE-003-ebc73cdebc90c9dc | FUSE-003 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-46bb93d6b1d3aa21 | FUSE-003 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-bbce827d0663bd9e | FUSE-003 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-0b534e85ebf9d32f | FUSE-003 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-fa5e3f541de4f38d | FUSE-003 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-9a834679aa1a7c3d | FUSE-003 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-115543bc2a6f8b24 | FUSE-003 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-80567caab4fb7de1 | FUSE-003 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-6ea5f6a90f5578b0 | FUSE-003 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-a1ef3c99dd87d61e | FUSE-003 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-ae70463ece093890 | FUSE-003 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-116172d4a6252c13 | FUSE-003 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-2ad79c87eee94904 | FUSE-003 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-b4a27a939135d207 | FUSE-003 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-c58689be552e3ab1 | FUSE-003 | moonep | not_implemented | the task status is not_implemented, not `passed` |
| FUSE-003-7611701b2b624733 | FUSE-003 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-003-e38a74083a915ded | FUSE-003 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-8c786f6137a5ec20 | FUSE-004 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-36c689a933b6dd4f | FUSE-004 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-9aadba4ed9dbb74a | FUSE-004 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-252df0ba4cf2ce83 | FUSE-004 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-5bcdf68bbcb3f8b1 | FUSE-004 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-42ac95e201a0d695 | FUSE-004 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-b288a7b411c4cd68 | FUSE-004 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-e0b2858052ab0a26 | FUSE-004 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-97da54f33218d4eb | FUSE-004 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-8645330c765e84f7 | FUSE-004 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-702b24f827525d13 | FUSE-004 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-78031b668add8a2a | FUSE-004 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-66d428b2de044e4c | FUSE-004 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-c14df5e80acdab0a | FUSE-004 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-b0a4b908d391252a | FUSE-004 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-e56f19ff183a5c0a | FUSE-004 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-7b1fb120ad0711a0 | FUSE-004 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-990806754df44fe9 | FUSE-004 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-220a5e1553b51088 | FUSE-004 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-25a6ee3176a63710 | FUSE-004 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-cc734df6bf76a6bb | FUSE-004 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-9ddaf362db6396c4 | FUSE-004 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-b75917d94c5db5ba | FUSE-004 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-85d7f5cdfaf3858b | FUSE-004 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-930b6a5a21a63fbb | FUSE-004 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-0833986035be1338 | FUSE-004 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-18cc6647d1afa603 | FUSE-004 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-0a7bd0a50fb12996 | FUSE-004 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-20ef8eaee57ef799 | FUSE-004 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-004-33d09a2d791c46c0 | FUSE-004 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-5086e42ea3b41635 | FUSE-005 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-691a4fb094d8cbd8 | FUSE-005 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-b1f632ae49c65efe | FUSE-005 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-009a377990e5d336 | FUSE-005 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-363e330dfda9014e | FUSE-005 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-7c7a78f802b7a6ae | FUSE-005 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-2ee57ca0dae99185 | FUSE-005 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-36e2654c44647375 | FUSE-005 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-ee3b5f517f053b39 | FUSE-005 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-980dc8bbc734141f | FUSE-005 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-a28bfc0ff6790fb8 | FUSE-005 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-fa6f160437854cea | FUSE-005 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-2f83db8e4cd9c32c | FUSE-005 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-9b5628365ff39014 | FUSE-005 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-add7f0c2685df798 | FUSE-005 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-0084e1c405127eaf | FUSE-005 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-12db49a7ffd0a77c | FUSE-005 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-82adcd03a2484387 | FUSE-005 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-199f23d12e10f6e6 | FUSE-005 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-964a3a3f5889a0eb | FUSE-005 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-a38920e905f9c2ea | FUSE-005 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-a63d07c2e181681d | FUSE-005 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-ab7f739b8faad937 | FUSE-005 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-f594035926ac5dd0 | FUSE-005 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-1122934de28bee98 | FUSE-005 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-34a966bc90c74152 | FUSE-005 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-d74440310b83aefb | FUSE-005 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-249cc2607361cc39 | FUSE-005 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-6f657f333dee99c8 | FUSE-005 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-ca7e8f7944b9a7a1 | FUSE-005 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-1717138144d73c12 | FUSE-005 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-73f7b078665ca668 | FUSE-005 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-f16999d4e10a9265 | FUSE-005 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-1b5f271bf34659ff | FUSE-005 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-883845ec9631ed1f | FUSE-005 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-bb83ba57ef49c859 | FUSE-005 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-789ecfdd3047d576 | FUSE-005 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-e74ea8e38fd69a56 | FUSE-005 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-f8e09df133b6d8c9 | FUSE-005 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-41c08939cf4a6f08 | FUSE-005 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-d09617ffa0b77b92 | FUSE-005 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-d5212a436b4d8dde | FUSE-005 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-252b2d2ae782c5d5 | FUSE-005 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-972d5a7741c0e10f | FUSE-005 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-f58c49c9e5a136c7 | FUSE-005 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-aa56c0b6f3d40e79 | FUSE-005 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-bdf11cb81fd6d814 | FUSE-005 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-ebec3ecb9fba2eda | FUSE-005 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-20a21e99ccad61d9 | FUSE-005 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-3a2762206d8c4925 | FUSE-005 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-ed9161eb028da106 | FUSE-005 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-043c9e60d1531b8b | FUSE-005 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-6e58be676dff5c2a | FUSE-005 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-f4cfaa09186f160e | FUSE-005 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-537332b686b3897b | FUSE-005 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-7ad2f9399b18dee3 | FUSE-005 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-c8a207230f936111 | FUSE-005 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-2aecea520d15a093 | FUSE-005 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-49928b098788df8d | FUSE-005 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-dd614fc239495764 | FUSE-005 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-a4ebf3b67b07d6db | FUSE-005 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-c31034122f1e5f57 | FUSE-005 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-cb0ab7731fd0c9da | FUSE-005 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-14d71c02caf74ea8 | FUSE-005 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-2113b5170caad9cc | FUSE-005 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-505ec3e544f5f27f | FUSE-005 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-21d57654c37c428c | FUSE-005 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-e25a604627f51bc3 | FUSE-005 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-e6d568eefb87dfe2 | FUSE-005 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-17e524a6d715e81a | FUSE-005 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-93448b801a421a33 | FUSE-005 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-e563f4eaba32cbc7 | FUSE-005 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-16ef51a79e128ede | FUSE-005 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-1b30e725964a51b0 | FUSE-005 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-1ca552af764f92cc | FUSE-005 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-1d5fd746806334af | FUSE-005 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-4f66a2cc5325af90 | FUSE-005 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-b71c60016c9ea059 | FUSE-005 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-6769f9dd3d6929b1 | FUSE-005 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-9127d57030b714cc | FUSE-005 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-c2fe837db0789fb2 | FUSE-005 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-a4d9c9de3d7be5b7 | FUSE-005 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-c601f07356960ec0 | FUSE-005 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-ccb08bd91e8e8fc1 | FUSE-005 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-710384688ba44d62 | FUSE-005 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-b292581381645693 | FUSE-005 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-bc1e9c3e1afa0c29 | FUSE-005 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-169c2d99535b266d | FUSE-005 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-1ddc772f7f77a35b | FUSE-005 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-2aa98f8844992f94 | FUSE-005 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-4ab2247679f81ce8 | FUSE-005 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-61a19e1c5f3760fb | FUSE-005 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-005-e2c9f1a4dd2bb6e4 | FUSE-005 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-5558ca96166306da | FUSE-006 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-78d1e53a6ab843f1 | FUSE-006 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-8450c2c427cb6e08 | FUSE-006 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-4586c1a918be3b46 | FUSE-006 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-6b488ce653391354 | FUSE-006 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-bf2965789ad33c02 | FUSE-006 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-0a8c0de82cd04b47 | FUSE-006 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-c55614988a859c16 | FUSE-006 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-ed86609efeddcfaf | FUSE-006 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-22ea580c4d77237a | FUSE-006 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-4000eaa7b45f0779 | FUSE-006 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-c72baebd73bcc576 | FUSE-006 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-2d7fb692dc77a60f | FUSE-006 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-3daccbfb3c38924f | FUSE-006 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-f4337845886764b6 | FUSE-006 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-3cfb449f454e1c38 | FUSE-006 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-ea753fa224c20220 | FUSE-006 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-f0f59330788a62cf | FUSE-006 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-04b6ebc2e6aa1098 | FUSE-006 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-420baf4343eec937 | FUSE-006 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-b733ee9780638df6 | FUSE-006 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-17528e9ef88549f5 | FUSE-006 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-bb71b7f449ad8dc7 | FUSE-006 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-f14f51f6e6d504c5 | FUSE-006 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-2dedd353ff02b886 | FUSE-006 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-f2c9cc006594bc87 | FUSE-006 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-f9fcdeb61e798206 | FUSE-006 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-2212338f82c20bc2 | FUSE-006 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-880cb083be41ed1e | FUSE-006 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-d225da6e71b0c638 | FUSE-006 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-62553609aaa64dc4 | FUSE-006 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-be9e80661213ed95 | FUSE-006 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-f3407d4d4179d33e | FUSE-006 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-5bd402a7fb190222 | FUSE-006 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-bc1bc401e72c74cd | FUSE-006 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-d2a07578d07da271 | FUSE-006 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-3a872fdb49531412 | FUSE-006 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-8c982ec2d27f2bf0 | FUSE-006 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-ba8703fa27ec6244 | FUSE-006 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-14d08f4d83e10aae | FUSE-006 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-2c0d71145162e0df | FUSE-006 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-494deea7197398f5 | FUSE-006 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-33bf7f8600e4a523 | FUSE-006 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-7d1e6a1a446318d9 | FUSE-006 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-92f828416ea5f216 | FUSE-006 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-057183498f08f44b | FUSE-006 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-88e8695587976b78 | FUSE-006 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-fd9e2e5402258a2a | FUSE-006 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-93570f139a1bf49b | FUSE-006 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-c003d5026d89d753 | FUSE-006 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-e60583fa83e7a55f | FUSE-006 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-a56f0b3d760e9db8 | FUSE-006 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-bd56416c66b9b0c7 | FUSE-006 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-f2798611d0415d15 | FUSE-006 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-764d34cea5557248 | FUSE-006 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-81d237262dc51b74 | FUSE-006 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-d34afa538f1c4851 | FUSE-006 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-2f0e2add170ba5c6 | FUSE-006 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-342c0831471f3e84 | FUSE-006 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-613df35abc413dcf | FUSE-006 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-332ca71b0c083940 | FUSE-006 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-899a31703d5faa93 | FUSE-006 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-b4c085202bf21c1f | FUSE-006 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-027ff0a9a79d7dc2 | FUSE-006 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-1c3e76c473ebb720 | FUSE-006 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-800e35efd379b742 | FUSE-006 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-4c29696202bdd5c6 | FUSE-006 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-5d2bf08043366f19 | FUSE-006 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-8b4dd4a2691da838 | FUSE-006 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-2053712b14e25a3b | FUSE-006 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-5a13782b59811026 | FUSE-006 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-c626baea7f3bfcde | FUSE-006 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-91e0a5fe505e68a7 | FUSE-006 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-b49da3d313c7d086 | FUSE-006 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-d2b4d6ac7a1ddfe5 | FUSE-006 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-336219dc091e803c | FUSE-006 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-336f2a9d003e1b3f | FUSE-006 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-c48d65b8f3d729c7 | FUSE-006 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-2bfce167e3662e80 | FUSE-006 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-64155d5e8c9c52e2 | FUSE-006 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-f67e2e2536433c9a | FUSE-006 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-1f6c00824bc7696c | FUSE-006 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-2beae88a8d8dd42e | FUSE-006 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-a799051f9f9d4e63 | FUSE-006 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-ad5190c54da3d6cb | FUSE-006 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-ca17023ddb58665c | FUSE-006 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-fbeecc7c7d07604a | FUSE-006 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-01b1f916cc32efe1 | FUSE-006 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-5fab19487df4e4eb | FUSE-006 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-637442ef41d4038d | FUSE-006 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-0cd00bcc2d3b310a | FUSE-006 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-1a9c72c9ab550c9d | FUSE-006 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-006-caa8b9e006181f4c | FUSE-006 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-045b29b760de66b6 | FUSE-007 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-091ac81df6e8e03e | FUSE-007 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-77027fafcf3b558d | FUSE-007 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-8fd867297e2624a4 | FUSE-007 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-52c27fbf770020f6 | FUSE-007 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-69c856832b4c084b | FUSE-007 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-9daf034e0079bc0d | FUSE-007 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-dfe9aa603a3cc78f | FUSE-007 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-4fc3f86ecc4dd83b | FUSE-007 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-7f21462b1a4ae757 | FUSE-007 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-c73fdd3ae50a75e4 | FUSE-007 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-da2182483de706e1 | FUSE-007 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-1e081738e530d460 | FUSE-007 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-4871e9bf66b66ad1 | FUSE-007 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-5fa0ea77db485324 | FUSE-007 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-7614059289d1fb51 | FUSE-007 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-4ab8e7066d73e519 | FUSE-007 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-645115389d5abc59 | FUSE-007 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-67fecd4414f96684 | FUSE-007 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-d032d59dfe1a7253 | FUSE-007 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-0d8ff0116e5d6f2a | FUSE-007 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-1aeb153ce07d0424 | FUSE-007 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-7eac72336a2391b6 | FUSE-007 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-8ca17c50d3d86e7c | FUSE-007 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-2a754352d01eb3c0 | FUSE-007 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-b76a053fb19fe0bc | FUSE-007 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-db14f2dba5966459 | FUSE-007 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-fbd9b4d71a6e0de0 | FUSE-007 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-1bfb83bb0691cd8e | FUSE-007 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-24954bb7ed654fc3 | FUSE-007 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-a02557c96356fd4c | FUSE-007 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-aab248c3d98c41e2 | FUSE-007 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-0804d07eb1935396 | FUSE-007 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-687ead4f05ee0aaf | FUSE-007 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-8eeeaeb033a1fe7a | FUSE-007 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-9a0084ba3077e880 | FUSE-007 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-209ff60796f6afde | FUSE-007 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-39b9bfe893447eef | FUSE-007 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-3e80a6846fe96805 | FUSE-007 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-a5d83fc502fb2fd0 | FUSE-007 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-40d34da59ee97bf8 | FUSE-007 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-53dac681c4a0dfd9 | FUSE-007 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-91a6db74e990ed0d | FUSE-007 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-95f271b72010ebce | FUSE-007 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-9ab14d0b3c610e37 | FUSE-007 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-a2a9e151a197b621 | FUSE-007 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-ac6bc80be1e6ccb4 | FUSE-007 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-d7631d8cdcbbb8fa | FUSE-007 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-5bc6ba587ed15d32 | FUSE-007 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-5c86a4da285b532e | FUSE-007 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-5d3d8d1ed165edb7 | FUSE-007 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-95b6d95125d3c1e5 | FUSE-007 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-417215531772efb0 | FUSE-007 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-9f91689f32bac545 | FUSE-007 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-c171ce36139eb1ba | FUSE-007 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-eae1dd38f7d14986 | FUSE-007 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-1bd19efbde9a4010 | FUSE-007 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-5862f365c2907217 | FUSE-007 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-735373b960ea4458 | FUSE-007 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-f1dd32eff60ea33c | FUSE-007 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-16101d606ecc31f6 | FUSE-007 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-31f21da5e28ffbc2 | FUSE-007 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-9e611ef6023881e9 | FUSE-007 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-bca8d46cf4114323 | FUSE-007 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-05eeb4d89bbf0989 | FUSE-007 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-148a3c2d77bf175e | FUSE-007 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-376cef289f067d47 | FUSE-007 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-4d4a85cdbdc8f0d7 | FUSE-007 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-059875dd15ceb34d | FUSE-007 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-49ffe928bf510704 | FUSE-007 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-9a290abc5960c84f | FUSE-007 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-c8324feb85d0f3f4 | FUSE-007 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-1bb63ab48f4f5994 | FUSE-007 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-48db7d61d8190181 | FUSE-007 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-c518ef8abff2c97c | FUSE-007 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-d710c28e3c12830f | FUSE-007 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-13a70c2b18e3bf9e | FUSE-007 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-32dd56814ec3b88c | FUSE-007 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-3367a0bea2714b2a | FUSE-007 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-fdd2f71a2c656c00 | FUSE-007 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-16cf583d813e3f78 | FUSE-007 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-78a8a5089b218167 | FUSE-007 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-8ca4aa72826fb9c9 | FUSE-007 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-e322d73c731b2b1f | FUSE-007 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-ac824408d3fd9a70 | FUSE-007 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-c42c733d8a5e1346 | FUSE-007 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-ef70deeb298b2316 | FUSE-007 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-f6f1e63a54e68e8d | FUSE-007 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-26f72990d9766c1d | FUSE-007 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-327d3a8de974813d | FUSE-007 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-656380de4fda5e6a | FUSE-007 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-a0c306e5f19e7002 | FUSE-007 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-86be66ecaeb00aa5 | FUSE-007 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-bc24177c5ee07e54 | FUSE-007 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-e91989b905c976d2 | FUSE-007 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-f10f22166957610d | FUSE-007 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-04a3877cb16fe1cf | FUSE-007 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-059a2f5752dc881b | FUSE-007 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-3b0502ac149ca758 | FUSE-007 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-78fa91452c1edef1 | FUSE-007 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-0f4663172485db98 | FUSE-007 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-5957d2331464921e | FUSE-007 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-8608f72ff1b2ef35 | FUSE-007 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-a69bb1c120ab2ed1 | FUSE-007 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-0b6159a77ce026fe | FUSE-007 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-66c08bc50a927bf8 | FUSE-007 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-a84d39ae1bb631d3 | FUSE-007 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-b83ef1b60b5e9b14 | FUSE-007 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-00edc4f44865aba4 | FUSE-007 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-32f230ee5ccef667 | FUSE-007 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-669c93a34b57e9bf | FUSE-007 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-c6fe502a928aeb6b | FUSE-007 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-044d0363e5a303c9 | FUSE-007 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-2736036cc7d50fb0 | FUSE-007 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-6c831cc415f95940 | FUSE-007 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-a2f596c57e9f755e | FUSE-007 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-9e96ac73d351abff | FUSE-007 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-a867a3d00ddd885d | FUSE-007 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-b391139a1558d397 | FUSE-007 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-caddad0579c355b0 | FUSE-007 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-a3ac7665bf10cfdb | FUSE-007 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-bcbcdab13c4b3627 | FUSE-007 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-c9f579e31daf6356 | FUSE-007 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-007-f6eff2ed2e8ddfe3 | FUSE-007 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-495ef8627feb3e47 | FUSE-008 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-4f2479337cf08b1c | FUSE-008 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-e970a24127cc6221 | FUSE-008 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-d1645d447a66d8cb | FUSE-008 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-82da364293da5bd5 | FUSE-008 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-31c18629e0204044 | FUSE-008 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-27f54e38310c3f24 | FUSE-008 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-e047e9d489512012 | FUSE-008 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-150eaa1f467c953a | FUSE-008 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-0086aef41c9dfc5d | FUSE-008 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-108bdc762bb758b5 | FUSE-008 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-f9d0a9d01e7bbbc7 | FUSE-008 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-70f5f0a942c6ae76 | FUSE-008 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-cf0ffc11933d9917 | FUSE-008 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-51293f15a4b1217a | FUSE-008 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-fd7ac04c9ae9142c | FUSE-008 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-3bf9144adc053282 | FUSE-008 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-399e4e1ffda0fb08 | FUSE-008 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-dae9d8231439c1a1 | FUSE-008 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-dad062a15c7095fb | FUSE-008 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-cf6d9daed331dee5 | FUSE-008 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-37c917f29e8c8fae | FUSE-008 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-7b867da8f45d60b0 | FUSE-008 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-89b4174e45a21bdc | FUSE-008 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-7fc43d1659248a44 | FUSE-008 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-b8e9ce38fcbb7613 | FUSE-008 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-ace0b83db5c0fe18 | FUSE-008 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-583308621909a963 | FUSE-008 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-865aed940aca30dd | FUSE-008 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-84a32f850f5526ff | FUSE-008 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-008-1b67b99ed24ff30e | FUSE-008 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-9d276ab4970100fc | FUSE-009 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-0646fb315e092526 | FUSE-009 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-396f00cc4df3892e | FUSE-009 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-8dc1104806f94816 | FUSE-009 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-dd1c262b0e9fb7c8 | FUSE-009 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-a3ef7e36945de711 | FUSE-009 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-8a3f85b5de8664f3 | FUSE-009 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-2015ad215a1d0432 | FUSE-009 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-0445bc80c2fa5d71 | FUSE-009 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-2bcb3d65369ebb7e | FUSE-009 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-df75d82a59d78376 | FUSE-009 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-ea3a559ce0bacaf4 | FUSE-009 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-93d8660bca2d60df | FUSE-009 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-33d2f82a2190232c | FUSE-009 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-384afa45ed7d656b | FUSE-009 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-c9d27f93073b2211 | FUSE-009 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-74d66c2d207fafee | FUSE-009 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-fcf116f4cdb01f49 | FUSE-009 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-a072869fa472ff2c | FUSE-009 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-b9428febb807cd93 | FUSE-009 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-2fb30824eb307bbc | FUSE-009 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-0cde5f8120026d27 | FUSE-009 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-d2a7f6278a9c8271 | FUSE-009 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-7063e3f5a74bb48e | FUSE-009 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-419cbb33ee8411f9 | FUSE-009 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-2dcfd680fba36bd2 | FUSE-009 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-c7e00a85b163124f | FUSE-009 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-b2c9bcd24d0dc5d4 | FUSE-009 | moonep | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-366311f284fa8245 | FUSE-009 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| FUSE-009-091bd712c5044697 | FUSE-009 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| MOE-001-77e433400ecfae11 | MOE-001 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-e0d6001c6bd6c7f5 | MOE-001 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| MOE-001-49ecfd251e571ab7 | MOE-001 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-2e42881637bf37ee | MOE-001 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-fa5e3e8a07b76a62 | MOE-001 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| MOE-001-1b4a04cc955625cd | MOE-001 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| MOE-001-a33adfafabafedd9 | MOE-001 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| MOE-001-125398a9c095433d | MOE-001 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| MOE-002-bc7ca5f1318c0fb3 | MOE-002 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| MOE-002-712c9279c51c95c3 | MOE-002 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-002-fe2e2f02783ee79a | MOE-002 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| MOE-002-a980a3e158e22258 | MOE-002 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-002-ad7f99ff033eceec | MOE-002 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-002-36e06c4fb883f366 | MOE-002 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| MOE-002-80181810897066ff | MOE-002 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| MOE-002-c009f1ba0ceb29cc | MOE-002 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-002-199b2e29f29db5d2 | MOE-002 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| MOE-002-240d025d3a244d7e | MOE-002 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-002-ca10fdf06a0fc51c | MOE-002 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| MOE-002-3a2162f15f264062 | MOE-002 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-36bb95d331723809 | LAYER-001 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-0cd53196b09b8436 | LAYER-001 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-81101b75d88f37da | LAYER-001 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-934454cdb24c0015 | LAYER-001 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-73fc38139b8dcea2 | LAYER-001 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-e6df1cec5b2a5844 | LAYER-001 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-ad84d664f3988272 | LAYER-001 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-2b747c0ac5d8c006 | LAYER-001 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-b93fbc2dcaa7961e | LAYER-001 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-b8b8f9cbb90f6945 | LAYER-001 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-feb461bea1825967 | LAYER-001 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-69ebbac64a21192e | LAYER-001 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-7d207aadd866a6ae | LAYER-001 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-7d9cf1f049d9287a | LAYER-001 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-f98121318fb963c2 | LAYER-001 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-29acf918c79230df | LAYER-001 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-05c47c0a941ebdd3 | LAYER-001 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-582cf49946d57356 | LAYER-001 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-0137afa51d67b363 | LAYER-001 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-4ea27f30fc4a9af9 | LAYER-001 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-052032e0f3d9c7da | LAYER-001 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-bc09cb45013f614e | LAYER-001 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-a54c8299b5de3259 | LAYER-001 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-37e32c5f98b02d0a | LAYER-001 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-b2aa34cbdc742e1c | LAYER-001 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-6be922cd74b54299 | LAYER-001 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-7939e93fc77d8511 | LAYER-001 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-e3dbd7b47c43db43 | LAYER-001 | moonep | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-ab14b9da61114804 | LAYER-001 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-073dfa0f573f15f1 | LAYER-001 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-0af8f6a4d4705a8b | LAYER-002 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-0d1b7e9d36f8123b | LAYER-002 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-60383d10e5ab6f10 | LAYER-002 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-7a91aad77b5facb6 | LAYER-002 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-1ddeae493e76934c | LAYER-002 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-a9625d18133840a6 | LAYER-002 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-adf1f0fd5bf29457 | LAYER-002 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-7008ae25763f84a7 | LAYER-002 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-8fc86b968a6cbbca | LAYER-002 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-3912b187697e89ff | LAYER-002 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-060231ea6c2cbcb1 | LAYER-002 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-0881b341dc5bb055 | LAYER-002 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-8128241b6680718c | LAYER-002 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-34fd70d80fdf356e | LAYER-002 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-825761740537663a | LAYER-002 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-1741b6cdf820c357 | LAYER-002 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-bfef70ebc05259bc | LAYER-002 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-0fd6c7b6ef2d5dfc | LAYER-002 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-c9d41bec6cf5ab25 | LAYER-002 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-61cbaa8e615011c0 | LAYER-002 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-ee7c1668b9cdbfd2 | LAYER-002 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-841e58fdd85cffff | LAYER-002 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-162b03a17b154392 | LAYER-002 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-ce1782dec23b74e2 | LAYER-002 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-34e3470604deba48 | LAYER-002 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-9db30360a091c9ec | LAYER-002 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-6b377758cf2dbcf8 | LAYER-002 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-09e2e84843f9c484 | LAYER-002 | moonep | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-813d0dd055fe4dbc | LAYER-002 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| LAYER-002-c49d22723c38dc1d | LAYER-002 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
