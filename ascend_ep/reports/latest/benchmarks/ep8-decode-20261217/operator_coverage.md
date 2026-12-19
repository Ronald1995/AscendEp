# Operator coverage ep8-decode-20261217

Per EP size and adapter: how many cases were supported, executed and passed.

| EP | operator | cases | passed | failed | unsupported | dependency_missing | environment_unavailable | not_applicable | not_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EP8 | allgather_fsdpturbo | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | allgather_hccl | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| EP8 | allgather_megatron | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | allgather_overlap_mindspeed | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | alltoall_fsdpturbo | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | alltoall_hccl | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| EP8 | alltoall_megatron | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | alltoallv_gmm_cann | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | alltoallv_quant_gmm_cann | 4 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| EP8 | chunkmoe_fsdpturbo | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | deepep_ascend | 4 | 3 | 0 | 1 | 0 | 0 | 0 | 0 |
| EP8 | deepep_cann | 4 | 1 | 0 | 1 | 0 | 0 | 0 | 2 |
| EP8 | deepep_direct_lueelu | 4 | 3 | 0 | 1 | 0 | 0 | 0 | 0 |
| EP8 | deepep_lueelu | 4 | 3 | 0 | 1 | 0 | 0 | 0 | 0 |
| EP8 | deepep_sglang | 4 | 1 | 0 | 1 | 0 | 0 | 0 | 2 |
| EP8 | domino_fsdpturbo | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | ep_gmm_fused_lueelu | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | fused_deep_moe_sglang | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | fused_fsdpturbo | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | mc2_combine_add_rmsnorm_cann | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | mc2_dispatch_cann | 4 | 3 | 0 | 1 | 0 | 0 | 0 | 0 |
| EP8 | mc2_dispatch_cann_v1 | 4 | 3 | 0 | 1 | 0 | 0 | 0 | 0 |
| EP8 | mc2_dispatch_cann_v3 | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | mc2_fsdpturbo | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_cann | 4 | 0 | 1 | 3 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_deepgemm_ascend | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_fsdpturbo | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_lueelu | 4 | 0 | 1 | 3 | 0 | 0 | 0 | 0 |
| EP8 | megamoe_td | 4 | 1 | 0 | 3 | 0 | 0 | 0 | 0 |
| EP8 | moonep | 4 | 1 | 0 | 1 | 0 | 0 | 0 | 2 |
| EP8 | moonep_dynamic_planner | 4 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| EP8 | moonep_server_dedup | 4 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |

`passed` counts only measured tasks; unsupported and missing-dependency tasks are never counted as passed.
