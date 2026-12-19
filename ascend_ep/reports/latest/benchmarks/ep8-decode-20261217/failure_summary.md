# Failure Summary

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
