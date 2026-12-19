# Failure Summary

67 task(s) did not produce a passing measurement (67 with a result record, 0 planned but missing). A `Missing` row has the planned request from the manifest and no result at all.

### Summary by category

| Category | Tasks |
| --- | --- |
| Failed | 1 |
| Unsupported | 66 |

### Task detail

| Task ID | Case | Level | EP | Backend | Category | Parameters | Status | Error reason | Log path |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `COMM-009-bce12a9869688ee0` | COMM-009 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-36c6684331e6ea18` | COMM-009 | L1 | EP8 | allgather_hccl | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-026c6493e97464c9` | COMM-009 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-51517b4726b19312` | COMM-009 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-f4ad7b70a411e19e` | COMM-009 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-25475507d97677a6` | COMM-009 | L1 | EP8 | alltoall_hccl | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-53161518ecf22d32` | COMM-009 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-a8fc45f217e8c853` | COMM-009 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-f66465b63a18a122` | COMM-009 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-817efbc484c10a79` | COMM-009 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-7d7498427396472d` | COMM-009 | L1 | EP8 | deepep_ascend | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-056c6874958c2289` | COMM-009 | L1 | EP8 | deepep_cann | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-009-62e51ce0b3706682` | COMM-009 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-5b3f5a699f6c7c78` | COMM-009 | L1 | EP8 | deepep_lueelu | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-5b8fb8a8465a2284` | COMM-009 | L1 | EP8 | deepep_sglang | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-009-ef8b47ba8b275753` | COMM-009 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-eabdcf0f576137ee` | COMM-009 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-6d4960bf063d3e8c` | COMM-009 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-ea6e55d001c4b2c1` | COMM-009 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-f3cd83f08f69cf60` | COMM-009 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-f83fa8ea325baa12` | COMM-009 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | operation requires quantized_dispatch | - |
| `COMM-009-783f4b2865473eef` | COMM-009 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-d71a95a8658313fb` | COMM-009 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-46436868a00dec1c` | COMM-009 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-d3aa9e5dca9eff99` | COMM-009 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-6dd6878c6eb4aeb5` | COMM-009 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-3d7d196d1c43a222` | COMM-009 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-822c690a1729b276` | COMM-009 | L1 | EP8 | moonep | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-009-6ca97910f2c951e5` | COMM-009 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `COMM-009-ed5890f1c992eba8` | COMM-009 | L1 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires dispatch, quantized_dispatch | - |
| `FUSE-008-da28054cc53b9a12` | FUSE-008 | L2 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-5e364b34f01ff6ca` | FUSE-008 | L2 | EP8 | allgather_hccl | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-24f442abc4d185cf` | FUSE-008 | L2 | EP8 | allgather_megatron | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-a2ea256c44653efa` | FUSE-008 | L2 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-05d4e1dff3598b85` | FUSE-008 | L2 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-3e37086cd36811c3` | FUSE-008 | L2 | EP8 | alltoall_hccl | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-c2be00c0b6fcea83` | FUSE-008 | L2 | EP8 | alltoall_megatron | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-1e22cf561edb9ee5` | FUSE-008 | L2 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-b24befb123b0243f` | FUSE-008 | L2 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-dfa7a69913e960f5` | FUSE-008 | L2 | EP8 | deepep_ascend | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-c84fa45897107e66` | FUSE-008 | L2 | EP8 | deepep_cann | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-44823998a6147cf1` | FUSE-008 | L2 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-3a22191f0b4eba8c` | FUSE-008 | L2 | EP8 | deepep_lueelu | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-15c29249b4d33188` | FUSE-008 | L2 | EP8 | deepep_sglang | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-1eda3988e3157e22` | FUSE-008 | L2 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-ef8c62382ddc6484` | FUSE-008 | L2 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-ae1e95f9b44c1ea4` | FUSE-008 | L2 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-b6907ef0670e069f` | FUSE-008 | L2 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-da140d77ba1bc8de` | FUSE-008 | L2 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-9174f07c7dc88f6f` | FUSE-008 | L2 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-b171979998a0ecc7` | FUSE-008 | L2 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-42e0ebd24e26ecd9` | FUSE-008 | L2 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-31ebb26564ebf581` | FUSE-008 | L2 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-06025799eb4c9cab` | FUSE-008 | L2 | EP8 | megamoe_cann | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-8064c6cc473991e9` | FUSE-008 | L2 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-88e4d0708e49d7d5` | FUSE-008 | L2 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-c988e880255dceb3` | FUSE-008 | L2 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-107492075afd176e` | FUSE-008 | L2 | EP8 | megamoe_td | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-e36e0ce6ea263283` | FUSE-008 | L2 | EP8 | moonep | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-6646a9246b712176` | FUSE-008 | L2 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `FUSE-008-ba7d2b165aa192fc` | FUSE-008 | L2 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires quantized_fusion | - |
| `MOE-006-3ce7468d9de7b6fe` | MOE-006 | L3 | EP8 | allgather_overlap_mindspeed | operator | variant=default | runtime_failed | The Inner error is reported as above. The process exits for this inner error, and the current working operator name is HcclAllreduce. Since the operator is called asynchronously, the stacktrace may be inaccurate. If you want to get the accurate stacktrace, please set the environment variable ASCEND_LAUNCH_BLOCKING=1. Note: ASCEND_LAUNCH_BLOCKING=1 will force ops to run in synchronous mode, resulting in performance degradation. Please unset ASCEND_LAUNCH_BLOCKING in time after debugging. [ERROR] 2026-12-17-16:00:47 (PID:156904, Device:0, RankID:0) ERR00100 PTA call acl api failed. | logs/MOE-006-3ce7468d9de7b6fe/66fe01337c184522b19cb2a0ceb65024/node-0.log, logs/MOE-006-3ce7468d9de7b6fe/66fe01337c184522b19cb2a0ceb65024/rank-0-error.json (+6 more) |
| `MOE-006-59e978cc74e6dd3f` | MOE-006 | L3 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-006-8b355c0c61a8e86a` | MOE-006 | L3 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-006-d3821571fad25e59` | MOE-006 | L3 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | operation requires moe_forward, which mc2_dispatch_cann_v3 does not implement on Ascend950 (moe_forward declared for Ascend910_93) | - |
| `MOE-006-4ba36f408cdc72b3` | MOE-006 | L3 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-006-6fe1a9c835866537` | MOE-006 | L3 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires moe_forward | - |

`Parameters` is the planned request (`case_parameters`), so an unsupported or missing task still states which variant, mechanism, message size or peer count was asked for. `-` means the value was not recorded; it is never a zero.
