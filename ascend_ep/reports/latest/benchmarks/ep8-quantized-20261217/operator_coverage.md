# Operator coverage ep8-quantized-20261217

Per EP size and adapter: how many cases were supported, executed and passed.

| EP | operator | cases | passed | failed | unsupported | dependency_missing | environment_unavailable | not_applicable | not_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EP8 | allgather_fsdpturbo | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | allgather_hccl | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | allgather_megatron | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | allgather_overlap_mindspeed | 3 | 0 | 1 | 2 | 0 | 0 | 0 | 0 |
| EP8 | alltoall_fsdpturbo | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | alltoall_hccl | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | alltoall_megatron | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | alltoallv_gmm_cann | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | alltoallv_quant_gmm_cann | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | chunkmoe_fsdpturbo | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | deepep_ascend | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | deepep_cann | 3 | 1 | 0 | 1 | 0 | 0 | 0 | 1 |
| EP8 | deepep_direct_lueelu | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | deepep_lueelu | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | deepep_sglang | 3 | 1 | 0 | 1 | 0 | 0 | 0 | 1 |
| EP8 | domino_fsdpturbo | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | ep_gmm_fused_lueelu | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | fused_deep_moe_sglang | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | fused_fsdpturbo | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | mc2_combine_add_rmsnorm_cann | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | mc2_dispatch_cann | 3 | 2 | 0 | 1 | 0 | 0 | 0 | 0 |
| EP8 | mc2_dispatch_cann_v1 | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | mc2_dispatch_cann_v3 | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | mc2_fsdpturbo | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_cann | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_deepgemm_ascend | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_fsdpturbo | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_lueelu | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_td | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| EP8 | moonep | 3 | 1 | 0 | 1 | 0 | 0 | 0 | 1 |
| EP8 | moonep_dynamic_planner | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | moonep_server_dedup | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 |

`passed` counts only measured tasks; unsupported and missing-dependency tasks are never counted as passed.
