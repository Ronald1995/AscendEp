# Backend Comparison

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

## Measurements excluded from comparison

A record is excluded when it is not an accepted measurement, or when an L0 execution path is not `verified`.

| Task | Case | Backend | Status | Reason |
| --- | --- | --- | --- | --- |
| COMM-001-52875bd2da471a5c | COMM-001 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-a3ded11c523eaa16 | COMM-001 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-001-0c5e975c4ed87282 | COMM-001 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| COMM-001-dc878112b3ec8d84 | COMM-001 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-35a991cde0ee12db | COMM-001 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-001-a668e4487057b814 | COMM-001 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-20f0e17574dbea4b | COMM-001 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-4ff003e35091c37b | COMM-001 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-093b10a429bc2ae6 | COMM-001 | deepep_cann | not_implemented | the task status is not_implemented, not `passed` |
| COMM-001-b5c7de875d5f2346 | COMM-001 | deepep_sglang | not_implemented | the task status is not_implemented, not `passed` |
| COMM-001-2043b9d7a63160a1 | COMM-001 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-47ef9f7d98132275 | COMM-001 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-001-b237dac5560ad53f | COMM-001 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-001-f3a48cb15cf06c70 | COMM-001 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-48982134728006e5 | COMM-001 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-64b3ef2b13f3bf3c | COMM-001 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-001-064f7e508435688e | COMM-001 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-001-dc27b127e0257575 | COMM-001 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-001-0263b117cb82f741 | COMM-001 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-001-f57bba3a6e769075 | COMM-001 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| COMM-001-9f0fa768df2360f4 | COMM-001 | moonep | not_implemented | the task status is not_implemented, not `passed` |
| COMM-001-d934b5817be8e201 | COMM-001 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| COMM-001-2eee28cd17bd1389 | COMM-001 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| COMM-003-aaf0ff13e95cd9b3 | COMM-003 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-003-b6cf406cca93f009 | COMM-003 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-003-163efb1659d51da1 | COMM-003 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| COMM-003-f6706c3c301947ff | COMM-003 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-003-10f58e35ec8788ae | COMM-003 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-003-f3ebbc13fb4c67f4 | COMM-003 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-003-3fb54dddfe2fd586 | COMM-003 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-003-f7b55d545d68573d | COMM-003 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-003-07777f781dae27bc | COMM-003 | deepep_cann | not_implemented | the task status is not_implemented, not `passed` |
| COMM-003-ffccdca0484ed5b8 | COMM-003 | deepep_sglang | not_implemented | the task status is not_implemented, not `passed` |
| COMM-003-0796f1bd801276dc | COMM-003 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-003-58a2a97001b7b99e | COMM-003 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-003-df142949795c14fe | COMM-003 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-003-92142d28fd98c1ae | COMM-003 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-003-27be5a6000a6b114 | COMM-003 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-003-bdc7ede79ea9dd1f | COMM-003 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| COMM-003-2fdf543f41b677d8 | COMM-003 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-003-ced1962276465001 | COMM-003 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-003-215d6a36708a780d | COMM-003 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-003-e5c49b6b441b9dcc | COMM-003 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-003-c87ea07b9f69b483 | COMM-003 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-003-a79bc50f003cc930 | COMM-003 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| COMM-003-acb92fdb5c35b679 | COMM-003 | moonep | not_implemented | the task status is not_implemented, not `passed` |
| COMM-003-cac4f35a16605cd2 | COMM-003 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| COMM-003-8807c9f1dd96a044 | COMM-003 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| MOE-001-f5afcb78031de4ea | MOE-001 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-35a3d553bc36b66d | MOE-001 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-001-88b63eac2f356212 | MOE-001 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| MOE-001-fe719c02c92caf15 | MOE-001 | megamoe_cann | correctness_failed | the task status is correctness_failed, not `passed` |
| MOE-001-8ac436746943506a | MOE-001 | megamoe_lueelu | correctness_failed | the task status is correctness_failed, not `passed` |
| MOE-001-a55c2b281b8b4f14 | MOE-001 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| MOE-001-b8a2c019b1d264cc | MOE-001 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-2156a27e58372508 | LAYER-001 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-6fa939c55a1e2e09 | LAYER-001 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-41e64457fc0d6eea | LAYER-001 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-9f6c9f71f88ce207 | LAYER-001 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-c408615f8910eebe | LAYER-001 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-5b32d2eda097a277 | LAYER-001 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-38fa4bd4f9515418 | LAYER-001 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-26ca7a8dabcfba94 | LAYER-001 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-f065ab6f4b68c63a | LAYER-001 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-aaf4bf65accb746e | LAYER-001 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-ede523e8cddc771f | LAYER-001 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-090e5c897beaf4b2 | LAYER-001 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-fd1fadf4daa9ea16 | LAYER-001 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-4aad3af92afc8982 | LAYER-001 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-c4bef500cd43ff3f | LAYER-001 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-229640a8baa33a0c | LAYER-001 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-003eede562da0274 | LAYER-001 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-d39e20bda91e1aca | LAYER-001 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-32181a7045f3c191 | LAYER-001 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-96f20555b2064265 | LAYER-001 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-a534111491be56df | LAYER-001 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-0f3ebdab3a48de16 | LAYER-001 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-400a68eaa3c3515d | LAYER-001 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-60a2c4a18e73efe8 | LAYER-001 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-4958b022fcbd4e98 | LAYER-001 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-0293ad59462924fa | LAYER-001 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-ab6cb43421ff9aa2 | LAYER-001 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-58686eb95ea4f151 | LAYER-001 | moonep | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-16f623249213bf49 | LAYER-001 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| LAYER-001-4bc5df1bc9d275dc | LAYER-001 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
