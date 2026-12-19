# Operator coverage ep8-dedup-20261217

Per EP size and adapter: how many cases were supported, executed and passed.

| EP | operator | cases | passed | failed | unsupported | dependency_missing | environment_unavailable | not_applicable | not_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EP8 | allgather_fsdpturbo | 5 | 1 | 0 | 9 | 0 | 0 | 5 | 0 |
| EP8 | allgather_hccl | 5 | 2 | 0 | 8 | 0 | 0 | 5 | 0 |
| EP8 | allgather_megatron | 5 | 1 | 0 | 9 | 0 | 0 | 5 | 0 |
| EP8 | allgather_overlap_mindspeed | 5 | 1 | 0 | 9 | 0 | 0 | 5 | 0 |
| EP8 | alltoall_fsdpturbo | 5 | 1 | 0 | 9 | 0 | 0 | 5 | 0 |
| EP8 | alltoall_hccl | 5 | 4 | 0 | 6 | 0 | 0 | 5 | 0 |
| EP8 | alltoall_megatron | 5 | 1 | 0 | 9 | 0 | 0 | 5 | 0 |
| EP8 | alltoallv_gmm_cann | 5 | 1 | 0 | 9 | 0 | 0 | 5 | 0 |
| EP8 | alltoallv_quant_gmm_cann | 5 | 0 | 0 | 10 | 0 | 0 | 5 | 0 |
| EP8 | chunkmoe_fsdpturbo | 5 | 1 | 0 | 9 | 0 | 0 | 5 | 0 |
| EP8 | deepep_ascend | 5 | 2 | 0 | 8 | 0 | 0 | 5 | 0 |
| EP8 | deepep_cann | 5 | 0 | 0 | 10 | 0 | 0 | 5 | 0 |
| EP8 | deepep_direct_lueelu | 5 | 2 | 0 | 8 | 0 | 0 | 5 | 0 |
| EP8 | deepep_lueelu | 5 | 2 | 0 | 8 | 0 | 0 | 5 | 0 |
| EP8 | deepep_sglang | 5 | 1 | 0 | 8 | 0 | 0 | 5 | 1 |
| EP8 | domino_fsdpturbo | 5 | 1 | 0 | 9 | 0 | 0 | 5 | 0 |
| EP8 | ep_gmm_fused_lueelu | 5 | 1 | 0 | 9 | 0 | 0 | 5 | 0 |
| EP8 | fused_deep_moe_sglang | 5 | 0 | 1 | 9 | 0 | 0 | 5 | 0 |
| EP8 | fused_fsdpturbo | 5 | 1 | 0 | 9 | 0 | 0 | 5 | 0 |
| EP8 | mc2_combine_add_rmsnorm_cann | 5 | 0 | 0 | 10 | 0 | 0 | 5 | 0 |
| EP8 | mc2_dispatch_cann | 5 | 0 | 1 | 9 | 0 | 0 | 5 | 0 |
| EP8 | mc2_dispatch_cann_v1 | 5 | 0 | 0 | 10 | 0 | 0 | 5 | 0 |
| EP8 | mc2_dispatch_cann_v3 | 5 | 0 | 0 | 10 | 0 | 0 | 5 | 0 |
| EP8 | mc2_fsdpturbo | 5 | 1 | 0 | 9 | 0 | 0 | 5 | 0 |
| EP8 | megamoe_cann | 5 | 0 | 1 | 9 | 0 | 0 | 5 | 0 |
| EP8 | megamoe_deepgemm_ascend | 5 | 1 | 0 | 9 | 0 | 0 | 5 | 0 |
| EP8 | megamoe_fsdpturbo | 5 | 1 | 0 | 9 | 0 | 0 | 5 | 0 |
| EP8 | megamoe_lueelu | 5 | 0 | 0 | 10 | 0 | 0 | 5 | 0 |
| EP8 | megamoe_td | 5 | 0 | 0 | 10 | 0 | 0 | 5 | 0 |
| EP8 | moonep | 5 | 0 | 0 | 10 | 0 | 0 | 5 | 0 |
| EP8 | moonep_dynamic_planner | 5 | 0 | 0 | 10 | 0 | 0 | 5 | 0 |
| EP8 | moonep_server_dedup | 5 | 4 | 0 | 6 | 0 | 0 | 5 | 0 |

`passed` counts only measured tasks; unsupported and missing-dependency tasks are never counted as passed.
