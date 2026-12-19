# Operator coverage ep8-core-l2-l4-20261217

Per EP size and adapter: how many cases were supported, executed and passed.

| EP | operator | cases | passed | failed | unsupported | dependency_missing | environment_unavailable | not_applicable | not_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EP8 | allgather_fsdpturbo | 13 | 2 | 0 | 18 | 0 | 0 | 0 | 0 |
| EP8 | allgather_hccl | 13 | 6 | 0 | 14 | 0 | 0 | 0 | 0 |
| EP8 | allgather_megatron | 13 | 2 | 0 | 18 | 0 | 0 | 0 | 0 |
| EP8 | allgather_overlap_mindspeed | 13 | 1 | 0 | 19 | 0 | 0 | 0 | 0 |
| EP8 | alltoall_fsdpturbo | 13 | 2 | 0 | 18 | 0 | 0 | 0 | 0 |
| EP8 | alltoall_hccl | 13 | 6 | 0 | 14 | 0 | 0 | 0 | 0 |
| EP8 | alltoall_megatron | 13 | 2 | 0 | 18 | 0 | 0 | 0 | 0 |
| EP8 | alltoallv_gmm_cann | 13 | 5 | 0 | 15 | 0 | 0 | 0 | 0 |
| EP8 | alltoallv_quant_gmm_cann | 13 | 1 | 0 | 19 | 0 | 0 | 0 | 0 |
| EP8 | chunkmoe_fsdpturbo | 13 | 5 | 0 | 15 | 0 | 0 | 0 | 0 |
| EP8 | deepep_ascend | 13 | 4 | 0 | 16 | 0 | 0 | 0 | 0 |
| EP8 | deepep_cann | 13 | 2 | 0 | 16 | 0 | 0 | 0 | 2 |
| EP8 | deepep_direct_lueelu | 13 | 4 | 0 | 16 | 0 | 0 | 0 | 0 |
| EP8 | deepep_lueelu | 13 | 4 | 0 | 16 | 0 | 0 | 0 | 0 |
| EP8 | deepep_sglang | 13 | 2 | 0 | 16 | 0 | 0 | 0 | 2 |
| EP8 | domino_fsdpturbo | 13 | 2 | 0 | 18 | 0 | 0 | 0 | 0 |
| EP8 | ep_gmm_fused_lueelu | 13 | 12 | 0 | 8 | 0 | 0 | 0 | 0 |
| EP8 | fused_deep_moe_sglang | 13 | 0 | 0 | 20 | 0 | 0 | 0 | 0 |
| EP8 | fused_fsdpturbo | 13 | 2 | 0 | 18 | 0 | 0 | 0 | 0 |
| EP8 | mc2_combine_add_rmsnorm_cann | 13 | 0 | 0 | 20 | 0 | 0 | 0 | 0 |
| EP8 | mc2_dispatch_cann | 13 | 0 | 0 | 20 | 0 | 0 | 0 | 0 |
| EP8 | mc2_dispatch_cann_v1 | 13 | 0 | 0 | 20 | 0 | 0 | 0 | 0 |
| EP8 | mc2_dispatch_cann_v3 | 13 | 0 | 0 | 20 | 0 | 0 | 0 | 0 |
| EP8 | mc2_fsdpturbo | 13 | 2 | 0 | 18 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_cann | 13 | 1 | 0 | 19 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_deepgemm_ascend | 13 | 1 | 0 | 19 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_fsdpturbo | 13 | 2 | 0 | 18 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_lueelu | 13 | 1 | 0 | 19 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_td | 13 | 2 | 0 | 18 | 0 | 0 | 0 | 0 |
| EP8 | moonep | 13 | 2 | 0 | 16 | 0 | 0 | 0 | 2 |
| EP8 | moonep_dynamic_planner | 13 | 0 | 0 | 20 | 0 | 0 | 0 | 0 |
| EP8 | moonep_server_dedup | 13 | 0 | 0 | 20 | 0 | 0 | 0 | 0 |

`passed` counts only measured tasks; unsupported and missing-dependency tasks are never counted as passed.
