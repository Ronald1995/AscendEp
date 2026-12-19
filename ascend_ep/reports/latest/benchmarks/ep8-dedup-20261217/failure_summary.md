# Failure Summary

450 task(s) did not produce a passing measurement (450 with a result record, 0 planned but missing). A `Missing` row has the planned request from the manifest and no result at all.

### Summary by category

| Category | Tasks |
| --- | --- |
| Failed | 3 |
| Unsupported | 287 |
| Not Applicable | 160 |

### Task detail

| Task ID | Case | Level | EP | Backend | Category | Parameters | Status | Error reason | Log path |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `COMM-001-60bd57ee8c97babc` | COMM-001 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-79f271f64a9f4888` | COMM-001 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-bd61c39645c7090c` | COMM-001 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-2513a27dc9362172` | COMM-001 | L1 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-b1b87154a63efdd9` | COMM-001 | L1 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-094c57293c04c407` | COMM-001 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-291f0423dcde19c0` | COMM-001 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-675854c4292d9808` | COMM-001 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-bd4e8f23f5abbd9d` | COMM-001 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-e9cfab523f68a356` | COMM-001 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-e9f5edc2452cf050` | COMM-001 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-85921dfe34c5b77b` | COMM-001 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-ec72968c36610944` | COMM-001 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-f9de27596eeaa0b8` | COMM-001 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-89af7b16b27c77d8` | COMM-001 | L1 | EP8 | alltoall_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-d91ff73f426923b3` | COMM-001 | L1 | EP8 | alltoall_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-02362357d0295b48` | COMM-001 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-3ba1caf00e413df4` | COMM-001 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-ae744517f61a40a8` | COMM-001 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-08585bb80b1c183d` | COMM-001 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-99e29466a73bb193` | COMM-001 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-fe20084d2901478f` | COMM-001 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-1bfbc72f98881f19` | COMM-001 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-2a2a1912760e035d` | COMM-001 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-e959085aab5b1185` | COMM-001 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-9de6fccd74a1ca21` | COMM-001 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-b9fe79a31f8fee35` | COMM-001 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-c7674d872c72ff94` | COMM-001 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-0dc50a79d6d5f744` | COMM-001 | L1 | EP8 | deepep_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-7f55b412b756a5b0` | COMM-001 | L1 | EP8 | deepep_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-07bf61c7951eff9a` | COMM-001 | L1 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-b0be8da5e05b4f0a` | COMM-001 | L1 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-bd3dbdccf815b3f3` | COMM-001 | L1 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-91fb1a43f82742bb` | COMM-001 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-a2b75b02276cdf37` | COMM-001 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-418a4e6566beff2a` | COMM-001 | L1 | EP8 | deepep_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-e204e94f75f72e6b` | COMM-001 | L1 | EP8 | deepep_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-66ad9a24f99c44f1` | COMM-001 | L1 | EP8 | deepep_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-7a615a63529df54a` | COMM-001 | L1 | EP8 | deepep_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-0847bcdae19d163a` | COMM-001 | L1 | EP8 | deepep_sglang | operator | variant=default | not_implemented | Native dispatch exists. Standalone layout validation is pending. | - |
| `COMM-001-65545ce6c73cbf53` | COMM-001 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-9ecf895b008939ab` | COMM-001 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-da5aaffeabf093ad` | COMM-001 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-2e8e201d0dbbc94b` | COMM-001 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-611a12a8f8684965` | COMM-001 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-df5b0d0e36d0f6d7` | COMM-001 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-5790f9f64b83203f` | COMM-001 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-5d4087b48f44277f` | COMM-001 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-c8fab4eecd0b7b7f` | COMM-001 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-41f267139fd97d27` | COMM-001 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-6d0fe7d53de658bb` | COMM-001 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-e5ee5349651f6f7d` | COMM-001 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-656c5b87d1d837df` | COMM-001 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-8507236fded983c8` | COMM-001 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-c5f1cbe4cb5c2ddb` | COMM-001 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-44169626c0fb467d` | COMM-001 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | a single 950DT V2 invocation supports at most 512 tokens per rank | - |
| `COMM-001-7e88ee5f5abc5b4f` | COMM-001 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | a single 950DT V2 invocation supports at most 512 tokens per rank | - |
| `COMM-001-da66b07f1e965b0d` | COMM-001 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | a single 950DT V2 invocation supports at most 512 tokens per rank | - |
| `COMM-001-17fdf715bc3028a9` | COMM-001 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-217603658271ee88` | COMM-001 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-a6f8248431f8d747` | COMM-001 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-47923467fd0944fe` | COMM-001 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-52ba6b38873fedb8` | COMM-001 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-8983cc8d9bbc3259` | COMM-001 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `COMM-001-07e060123bc2db03` | COMM-001 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-1d102bd10a197cdf` | COMM-001 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-7683a34e2c4f993b` | COMM-001 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-8328a37a1b6a7bb3` | COMM-001 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-8758cd07600b7f5c` | COMM-001 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-de81fcdf70496485` | COMM-001 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-307680eba771dd15` | COMM-001 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-80a87b4a42caed96` | COMM-001 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-e433a169cefa7610` | COMM-001 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-503b0b67dc67f680` | COMM-001 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-78209126f1570a4d` | COMM-001 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-c8248265075f9b25` | COMM-001 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-cd03c215ef12352c` | COMM-001 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-fe4f372a04f18527` | COMM-001 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-ff7650f16f161851` | COMM-001 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-2dc8aa9e6c398778` | COMM-001 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-c6c48c2a8d6662bb` | COMM-001 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-ee27213950bacdc8` | COMM-001 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-15e058f94b3d1206` | COMM-001 | L1 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-885798a4ce0c5c27` | COMM-001 | L1 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-89f6aef7ca34eeeb` | COMM-001 | L1 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `COMM-001-1f239a0f66531af1` | COMM-001 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-998ff4b230ad16a4` | COMM-001 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-b4804631ac817b7c` | COMM-001 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `COMM-001-1cce7f42c8e41695` | COMM-001 | L1 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-7d8c8681cd3326de` | COMM-001 | L1 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-001-f430f197fe8dd6d2` | COMM-001 | L1 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires dispatch | - |
| `COMM-010-8bda33b280451655` | COMM-010 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-784b367b486abf16` | COMM-010 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-83d65229a1b443a5` | COMM-010 | L1 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-48cbe5cd5fb3c8f5` | COMM-010 | L1 | EP8 | allgather_hccl | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-352d69b01644b4a0` | COMM-010 | L1 | EP8 | allgather_hccl | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-8f62dd74b64121cf` | COMM-010 | L1 | EP8 | allgather_hccl | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-17eba3e69a680a6a` | COMM-010 | L1 | EP8 | allgather_megatron | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-5cdd73cbbb34c216` | COMM-010 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-8bcf407f1705fd56` | COMM-010 | L1 | EP8 | allgather_megatron | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-e1ca763ecb05acc9` | COMM-010 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-63b9479711790e99` | COMM-010 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-96cbe2e34b35bace` | COMM-010 | L1 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-fa8e282a78fdb97c` | COMM-010 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-b7ae57e634d6d609` | COMM-010 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-c42e191aa90c2279` | COMM-010 | L1 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-bae42f68fabcba70` | COMM-010 | L1 | EP8 | alltoall_hccl | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-0de571baf0a25e00` | COMM-010 | L1 | EP8 | alltoall_hccl | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-8c7ad2dbcb2a7248` | COMM-010 | L1 | EP8 | alltoall_hccl | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-c87aeaed24158e49` | COMM-010 | L1 | EP8 | alltoall_megatron | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-5b22aebb5493735b` | COMM-010 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-ad7783f36d157cf7` | COMM-010 | L1 | EP8 | alltoall_megatron | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-5c0e781fd7891232` | COMM-010 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-7b037dd65622e94b` | COMM-010 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-9d77ce50792cbc9b` | COMM-010 | L1 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-05303d1c6ae222e2` | COMM-010 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-10827ec171fce3c0` | COMM-010 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-39496e30023a76ec` | COMM-010 | L1 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-63219c4186d790ae` | COMM-010 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-49471e72675f1cc9` | COMM-010 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-b258f0d4e71a55e3` | COMM-010 | L1 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-355372b621bf3349` | COMM-010 | L1 | EP8 | deepep_ascend | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-507bcd7c8eb2c926` | COMM-010 | L1 | EP8 | deepep_ascend | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-6c93e50630a7b251` | COMM-010 | L1 | EP8 | deepep_ascend | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-b4ccf8a2d9de9091` | COMM-010 | L1 | EP8 | deepep_cann | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-210f05b2efa0da37` | COMM-010 | L1 | EP8 | deepep_cann | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-b23710c3edb218e8` | COMM-010 | L1 | EP8 | deepep_cann | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-f20b23b98eaac3ed` | COMM-010 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-60e8e5746c8afd4b` | COMM-010 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-ef7c21f156a27731` | COMM-010 | L1 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-7ab5c4a1bf7e0df9` | COMM-010 | L1 | EP8 | deepep_lueelu | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-5c75198f86c15b12` | COMM-010 | L1 | EP8 | deepep_lueelu | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-82a33f1bbdaf0b73` | COMM-010 | L1 | EP8 | deepep_lueelu | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-13366a55ff907077` | COMM-010 | L1 | EP8 | deepep_sglang | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-07d9d260f5aceffb` | COMM-010 | L1 | EP8 | deepep_sglang | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-2cfafc89cdf1985a` | COMM-010 | L1 | EP8 | deepep_sglang | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-5862616ad10d696d` | COMM-010 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-9235fb048de11d96` | COMM-010 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-e2af20cafdd34859` | COMM-010 | L1 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-afddf3a427437d68` | COMM-010 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-692f273c882dd76a` | COMM-010 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-8dcb2b3ad4e14a71` | COMM-010 | L1 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-2298d8d39dfd5ad1` | COMM-010 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-a7161f851168c0c9` | COMM-010 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-eb50969a1088e883` | COMM-010 | L1 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-423de0f98f659c33` | COMM-010 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-78d7d66d25114b6d` | COMM-010 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-bc114a6718e65e19` | COMM-010 | L1 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-db80ce937daebed6` | COMM-010 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-11dbeb15da3439d5` | COMM-010 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-bb74c8b11229c336` | COMM-010 | L1 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-a94ade5d3a8a4143` | COMM-010 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-11e923a1fadd28a7` | COMM-010 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-4c7180a0d0b4b3fa` | COMM-010 | L1 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-ffd5afe1c71fda96` | COMM-010 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-35a0b40593965a59` | COMM-010 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-6b413b435c9261d7` | COMM-010 | L1 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-38d23893a606db56` | COMM-010 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-0498d7fe3f5b3761` | COMM-010 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-84a51b08f47cc506` | COMM-010 | L1 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-4c8c0d54ddf5a4a7` | COMM-010 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-3ebad3d38f7a0bd8` | COMM-010 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-ca2ad7d11ca422e7` | COMM-010 | L1 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-8f034f81626266b3` | COMM-010 | L1 | EP8 | megamoe_cann | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-25cf47093a30b604` | COMM-010 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-f954c23d4256988a` | COMM-010 | L1 | EP8 | megamoe_cann | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-9fd8745447e4414d` | COMM-010 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-480ff818c1820ae8` | COMM-010 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-c4fabbb6f7733088` | COMM-010 | L1 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-10cf1a983e91ea9c` | COMM-010 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-bf30ab165e55efeb` | COMM-010 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-bfcba53a5e080126` | COMM-010 | L1 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-fa440c0bce360e52` | COMM-010 | L1 | EP8 | megamoe_lueelu | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-a489f2d93b425dc6` | COMM-010 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-c502fa4fc12afd6f` | COMM-010 | L1 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-4f4624e498a8a06b` | COMM-010 | L1 | EP8 | megamoe_td | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-4fef15d694dc24f5` | COMM-010 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-99c2968d4e3bc903` | COMM-010 | L1 | EP8 | megamoe_td | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-84afe699464f99f8` | COMM-010 | L1 | EP8 | moonep | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-0d2feb7cc0e64aac` | COMM-010 | L1 | EP8 | moonep | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-36d0ccf250c4af33` | COMM-010 | L1 | EP8 | moonep | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-a3b050a722c18b6c` | COMM-010 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `COMM-010-13a377659baef905` | COMM-010 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | no server dedup path | - |
| `COMM-010-781588a7642d3be5` | COMM-010 | L1 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | no rank dedup path | - |
| `COMM-010-30da603511f6b4bb` | COMM-010 | L1 | EP8 | moonep_server_dedup | operator | variant=default | not_applicable | deduplicated dispatch has no dedup path; the None control for this suite is COMM-001 with dedup.mode=none | - |
| `MOE-001-c643957cb8baa985` | MOE-001 | L3 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-daa8afea46e18b4a` | MOE-001 | L3 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-2c8d77e9accb46a3` | MOE-001 | L3 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-83cf437a79749b7f` | MOE-001 | L3 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-11d52f06b6152844` | MOE-001 | L3 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-aba14f44d4eb3706` | MOE-001 | L3 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-880467dfe394105e` | MOE-001 | L3 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-8842ee7b9c77afc3` | MOE-001 | L3 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-3e8150e68af5b587` | MOE-001 | L3 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-b3f68353e23cc7a1` | MOE-001 | L3 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-c6186ef77435c0b3` | MOE-001 | L3 | EP8 | alltoall_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-d44ba06a5dade767` | MOE-001 | L3 | EP8 | alltoall_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-002b8cdf98f56c94` | MOE-001 | L3 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-d40ead4ae86386ea` | MOE-001 | L3 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-918cea0bce6ec3de` | MOE-001 | L3 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-c9637cccd64debff` | MOE-001 | L3 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-0070b8b83dc32046` | MOE-001 | L3 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-974dc6158252f1de` | MOE-001 | L3 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-d1f28b1e728a3bb2` | MOE-001 | L3 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-001-27f60a4a8d44c0c3` | MOE-001 | L3 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-c6f880a7eb55275c` | MOE-001 | L3 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-704b1cc2fefc49c7` | MOE-001 | L3 | EP8 | deepep_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-c32426378574f5ed` | MOE-001 | L3 | EP8 | deepep_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-0581a042f1cf307b` | MOE-001 | L3 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-001-659003191862bd3b` | MOE-001 | L3 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-001-d111d6dbccbf23af` | MOE-001 | L3 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-001-63103be2e7cec14e` | MOE-001 | L3 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-eed3b5a1f3a588af` | MOE-001 | L3 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-33de3dc3d4d45010` | MOE-001 | L3 | EP8 | deepep_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-ea1471de6ef410b1` | MOE-001 | L3 | EP8 | deepep_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-61130be5140b1f91` | MOE-001 | L3 | EP8 | deepep_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-70ec707356b34b06` | MOE-001 | L3 | EP8 | deepep_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-b5be917d99724015` | MOE-001 | L3 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-f27191400d30cae5` | MOE-001 | L3 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-43008da43530a97d` | MOE-001 | L3 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-9eb19beb181ff479` | MOE-001 | L3 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-0b01bd66e831121d` | MOE-001 | L3 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-bbe995d64a78aad7` | MOE-001 | L3 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-5d825c7d7c540c47` | MOE-001 | L3 | EP8 | fused_deep_moe_sglang | operator | variant=default | runtime_failed | call aclnnFusedDeepMoe failed, detail:[PID: 143225] 2026-12-17-15:45:28.172.337 Execution_Error(EZ1008): Failed to execute operator FusedDeepMoe_0. Reason: Failed to execute tiling function.         Solution: 1.If the tiling function does not exist, check whether the tiling function is registered successfully. 2.If the tiling function fails to be executed, check the implementation logic of the tiling function. TraceBack (most recent call last):         batchSize(bs) must <= 256.[FUNC:CheckData][FILE:fused_deep_moe_tiling.cpp][LINE:629]         CheckData failed.[FUNC:FusedDeepMoeTilingFuncImpl][FILE:fused_deep_moe_tiling.cpp][LINE:968]         Failed to execute operator FusedDeepMoe_0. Reason: Failed to execute tiling function.         Check NnopbaseExecutorDoTiling(executor) failed         Check NnopbaseExecutorTilingAndUpdateBinInfo(executor) failed         Check NnopbaseExecutorMatchCache(executor) failed         Check NnopbaseRunForWorkspace(*executor, workspaceSize) failed | logs/MOE-001-5d825c7d7c540c47/d4ab03aadb2c494cae9f729d71904135/node-0.log, logs/MOE-001-5d825c7d7c540c47/d4ab03aadb2c494cae9f729d71904135/rank-0-error.json (+7 more) |
| `MOE-001-42e5820504b01f0e` | MOE-001 | L3 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-a631f43a1bf2d901` | MOE-001 | L3 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-3c9ad00605bfb043` | MOE-001 | L3 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-001-9d15ac0ca4f5d1a4` | MOE-001 | L3 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-001-b078f8aed2ebbb7f` | MOE-001 | L3 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-001-2c93dacbcfb91935` | MOE-001 | L3 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-32bf44352b631d38` | MOE-001 | L3 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-37815d005978d20b` | MOE-001 | L3 | EP8 | mc2_dispatch_cann | operator | variant=default | runtime_failed | npu_moe_distribute_dispatch_v2:../third_party/op-plugin/op_plugin/ops/opapi/MoeDistributeDispatchV2KernelOpApi.cpp:280 NPU function error: call aclnnMoeDistributeDispatchV4 failed, error code is 561002 [ERROR] 2026-12-17-15:46:29 (PID:144458, Device:0, RankID:0) ERR00100 PTA call acl api failed. [PID: 144458] 2026-12-17-15:46:29.568.844 Execution_Error(EZ1008): Failed to execute operator MoeDistributeDispatchV3_16. Reason: Failed to execute tiling function.         Solution: 1.If the tiling function does not exist, check whether the tiling function is registered successfully. 2.If the tiling function fails to be executed, check the implementation logic of the tiling function. TraceBack (most recent call last):         Get WinSize failed.[FUNC:CheckAndCalWinSize][FILE:moe_distribute_dispatch_v2_tiling.cpp][LINE:1611]         Tiling check window size failed.[FUNC:CheckSizeAndSetRelevantCfg][FILE:moe_distribute_dispatch_v2_tiling.cpp][LINE:1948]         Check UB/window size or set workspace/hcomm cfg failed.[FUNC:MoeDistributeDispatchA3TilingFuncImplPublic][FILE:moe_distribute_dispatch_v2_tiling.cpp][LINE:2071]         Failed to execute operator MoeDistributeDispatchV3_16. Reason: Failed to execute tiling function.         Check NnopbaseExecutorDoTiling(executor) failed         Check NnopbaseExecutorTilingAndUpdateBinInfo(executor) failed         Check NnopbaseExecutorMatchCache(executor) failed         Check NnopbaseRunForWorkspace(*executor, workspaceSize) failed | logs/MOE-001-37815d005978d20b/38718d57db4f4ab390c259ec17736797/node-0.log, logs/MOE-001-37815d005978d20b/38718d57db4f4ab390c259ec17736797/rank-0-error.json (+7 more) |
| `MOE-001-cc2b848d3c641913` | MOE-001 | L3 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-001-e8d6170db28d0445` | MOE-001 | L3 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-001-eeb1969b7d5bb931` | MOE-001 | L3 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-001-4b094d56c53141c2` | MOE-001 | L3 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-001-626bc035c460bb73` | MOE-001 | L3 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-001-aa97f2c36670d3f7` | MOE-001 | L3 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `MOE-001-c54adf0b4f67ec38` | MOE-001 | L3 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-cad0ba2549b5edba` | MOE-001 | L3 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-78ed0d0c65e183dc` | MOE-001 | L3 | EP8 | megamoe_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-8a3a4ee582482545` | MOE-001 | L3 | EP8 | megamoe_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-46800ab00eb4689e` | MOE-001 | L3 | EP8 | megamoe_cann | operator | variant=default | correctness_failed | output: relative L2 0.0778804 exceeds 0.04 | logs/MOE-001-46800ab00eb4689e/f51f5d7c657147e1a4fab378e0a9d5dd/node-0.log, logs/MOE-001-46800ab00eb4689e/f51f5d7c657147e1a4fab378e0a9d5dd/rank-0-error.json (+7 more) |
| `MOE-001-ab8bc5b24463fe01` | MOE-001 | L3 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-f25c9c094fb54b74` | MOE-001 | L3 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-b7d0a0d928678a6f` | MOE-001 | L3 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-b98b4b41fa5d4ec6` | MOE-001 | L3 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-31dd19153d0387a4` | MOE-001 | L3 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-001-c9e3ea6f5503cc4f` | MOE-001 | L3 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-001-e96cfa42e6a9db33` | MOE-001 | L3 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-001-44cc2144718e17d1` | MOE-001 | L3 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-001-aa1678b82d80ea1c` | MOE-001 | L3 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-001-eb6efea911581e17` | MOE-001 | L3 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-001-08a30013d61ab323` | MOE-001 | L3 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-001-1d51f352840a3935` | MOE-001 | L3 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-001-289a185604078943` | MOE-001 | L3 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `MOE-001-27fdb05a4c04ee84` | MOE-001 | L3 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-78dd5dd049449bad` | MOE-001 | L3 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `MOE-001-e7e72e005c3989df` | MOE-001 | L3 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-001-76ac584bfc4d43d7` | MOE-001 | L3 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-001-8020f0a15e75b791` | MOE-001 | L3 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires moe_forward | - |
| `MOE-001-d202cc6f7ecfef54` | MOE-001 | L3 | EP8 | moonep_server_dedup | operator | variant=default | unsupported | operation requires moe_forward | - |
| `LAYER-005-8986af8f3fca4150` | LAYER-005 | L4 | EP8 | allgather_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-f0b2a145b2625d66` | LAYER-005 | L4 | EP8 | allgather_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-c7392a87fbb5bdfc` | LAYER-005 | L4 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-1766685797fdfbbc` | LAYER-005 | L4 | EP8 | allgather_hccl | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-f41e19affc5c6457` | LAYER-005 | L4 | EP8 | allgather_hccl | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-599a426600df57d2` | LAYER-005 | L4 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-0380678c2a3c17d7` | LAYER-005 | L4 | EP8 | allgather_megatron | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-bc080c7f50529937` | LAYER-005 | L4 | EP8 | allgather_megatron | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-fe1b917e1bb9eb7d` | LAYER-005 | L4 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-a7fc6884e5aa64e7` | LAYER-005 | L4 | EP8 | allgather_overlap_mindspeed | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-ad712e4b3e4e46f0` | LAYER-005 | L4 | EP8 | allgather_overlap_mindspeed | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-24374618f80f8ddc` | LAYER-005 | L4 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-36f6ee475783c5d6` | LAYER-005 | L4 | EP8 | alltoall_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-da14cde58e927562` | LAYER-005 | L4 | EP8 | alltoall_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-af3706de0f991bb6` | LAYER-005 | L4 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-777405f20be2bf80` | LAYER-005 | L4 | EP8 | alltoall_hccl | operator | variant=fixed_owner | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-8bfba8ad2ac1e1d1` | LAYER-005 | L4 | EP8 | alltoall_hccl | operator | variant=fixed_owner | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-685ca37384db0014` | LAYER-005 | L4 | EP8 | alltoall_megatron | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-af588147b262244d` | LAYER-005 | L4 | EP8 | alltoall_megatron | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-b5b5e63bbee664da` | LAYER-005 | L4 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-3ddd960e5a115607` | LAYER-005 | L4 | EP8 | alltoallv_gmm_cann | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-fc7ba94f2ddc8af1` | LAYER-005 | L4 | EP8 | alltoallv_gmm_cann | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-61f7d51fe8594c46` | LAYER-005 | L4 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-1edebc3481a9321c` | LAYER-005 | L4 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-a461848ddaa3ab88` | LAYER-005 | L4 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-d9f3ebc1b33cd88b` | LAYER-005 | L4 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-76e844d26ad86777` | LAYER-005 | L4 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-d9988f3da63950b5` | LAYER-005 | L4 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-49ce035a560ce4cc` | LAYER-005 | L4 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-60d0a8f464e35b43` | LAYER-005 | L4 | EP8 | deepep_ascend | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-b795b8cf9583139c` | LAYER-005 | L4 | EP8 | deepep_ascend | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-a38efe7fd5456b07` | LAYER-005 | L4 | EP8 | deepep_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-4b0343da43bae3ca` | LAYER-005 | L4 | EP8 | deepep_cann | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-9703230d9b2c66af` | LAYER-005 | L4 | EP8 | deepep_cann | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-1cfa1829622114a2` | LAYER-005 | L4 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `LAYER-005-f6be8931b2fb5207` | LAYER-005 | L4 | EP8 | deepep_direct_lueelu | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-fdcc39ae6dc10b69` | LAYER-005 | L4 | EP8 | deepep_direct_lueelu | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-faa96c86d986e968` | LAYER-005 | L4 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-1c44c3d83f6ec0fa` | LAYER-005 | L4 | EP8 | deepep_lueelu | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-f354fc0d83290a81` | LAYER-005 | L4 | EP8 | deepep_lueelu | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-0f2237a6aad4ae60` | LAYER-005 | L4 | EP8 | deepep_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-779261db43803a93` | LAYER-005 | L4 | EP8 | deepep_sglang | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-fcfbd5e0d42dd064` | LAYER-005 | L4 | EP8 | deepep_sglang | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-0e4ee61e1b5663e2` | LAYER-005 | L4 | EP8 | deepep_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-62396f175ac37681` | LAYER-005 | L4 | EP8 | domino_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-7d5ff0617fdb149e` | LAYER-005 | L4 | EP8 | domino_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-a15872704b71d02f` | LAYER-005 | L4 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-b31d5b63f742b8b2` | LAYER-005 | L4 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-e81d8b53b264db6a` | LAYER-005 | L4 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-4c0c3bb0394ec8b0` | LAYER-005 | L4 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-1d010b484bef8ab5` | LAYER-005 | L4 | EP8 | fused_deep_moe_sglang | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-cc6514adc2c07e1c` | LAYER-005 | L4 | EP8 | fused_deep_moe_sglang | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-27ccbacaad9cf814` | LAYER-005 | L4 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-4def469102e7b109` | LAYER-005 | L4 | EP8 | fused_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-e76280ffbd470b42` | LAYER-005 | L4 | EP8 | fused_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-9d5cfa741060904f` | LAYER-005 | L4 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-c73f722bb852e33b` | LAYER-005 | L4 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-caf52312763b3c0c` | LAYER-005 | L4 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-ed7068bdd32a0ec2` | LAYER-005 | L4 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `LAYER-005-12d3ad28737b313f` | LAYER-005 | L4 | EP8 | mc2_dispatch_cann | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-400fab9faed50bd1` | LAYER-005 | L4 | EP8 | mc2_dispatch_cann | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-0e296e07dc43cd97` | LAYER-005 | L4 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-62dd932c05d787c0` | LAYER-005 | L4 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-df3d00fa6b6330b7` | LAYER-005 | L4 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-10297cf916e7ef09` | LAYER-005 | L4 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `LAYER-005-0ba74312456f0cd0` | LAYER-005 | L4 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-752c860216f4d97d` | LAYER-005 | L4 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-b335b6d5ba4cdae1` | LAYER-005 | L4 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `LAYER-005-456b91dc95a311ef` | LAYER-005 | L4 | EP8 | mc2_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-a018a7ac69fbf6e3` | LAYER-005 | L4 | EP8 | mc2_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-5a3efe339c29b887` | LAYER-005 | L4 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-0ef14c649fea41bc` | LAYER-005 | L4 | EP8 | megamoe_cann | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-4f20ad927130837c` | LAYER-005 | L4 | EP8 | megamoe_cann | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-e2f6a4267a7174f8` | LAYER-005 | L4 | EP8 | megamoe_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-3f976a32f96847bf` | LAYER-005 | L4 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-90b7e2294d3f6c50` | LAYER-005 | L4 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-9baf8ab125afceb0` | LAYER-005 | L4 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-8f515959b2125fa6` | LAYER-005 | L4 | EP8 | megamoe_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-f09a7a0a94df02bc` | LAYER-005 | L4 | EP8 | megamoe_fsdpturbo | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-9217a6c9ee4b9576` | LAYER-005 | L4 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-1b7bafd8aa7c9509` | LAYER-005 | L4 | EP8 | megamoe_lueelu | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-607fa8e38c4e300c` | LAYER-005 | L4 | EP8 | megamoe_lueelu | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-97fd2338a5824e0e` | LAYER-005 | L4 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `LAYER-005-143276bf7a90b7af` | LAYER-005 | L4 | EP8 | megamoe_td | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-41e409ed497d6c1e` | LAYER-005 | L4 | EP8 | megamoe_td | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-6bd2a20a876b7ad7` | LAYER-005 | L4 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `LAYER-005-02226391f65ef9f3` | LAYER-005 | L4 | EP8 | moonep | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-21d74b87f782705e` | LAYER-005 | L4 | EP8 | moonep | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-ee17af8b94fc161d` | LAYER-005 | L4 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `LAYER-005-122ddb83552f0692` | LAYER-005 | L4 | EP8 | moonep_dynamic_planner | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-9535672e1b548613` | LAYER-005 | L4 | EP8 | moonep_dynamic_planner | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-005-b5ed27d4a5a2a6de` | LAYER-005 | L4 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-005-59dbdb16f0931e73` | LAYER-005 | L4 | EP8 | moonep_server_dedup | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=server | - |
| `LAYER-005-b5b483e559e41765` | LAYER-005 | L4 | EP8 | moonep_server_dedup | operator | variant=default | not_applicable | this case measures rank dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-93b855f123e8a744` | LAYER-006 | L4 | EP8 | allgather_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-c6ac0e225c3d27c5` | LAYER-006 | L4 | EP8 | allgather_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-b85fd729644bbb6d` | LAYER-006 | L4 | EP8 | allgather_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-2dcf38d076490bed` | LAYER-006 | L4 | EP8 | allgather_hccl | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-4eef050112a21b13` | LAYER-006 | L4 | EP8 | allgather_hccl | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-fdd2a41d70f59edf` | LAYER-006 | L4 | EP8 | allgather_hccl | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-4b156725ad0c9f7c` | LAYER-006 | L4 | EP8 | allgather_megatron | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-bef60358199e0f2e` | LAYER-006 | L4 | EP8 | allgather_megatron | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-cae1d1f1c551b146` | LAYER-006 | L4 | EP8 | allgather_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-2fe7b61220da6206` | LAYER-006 | L4 | EP8 | allgather_overlap_mindspeed | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-4080fe7a08fffdcd` | LAYER-006 | L4 | EP8 | allgather_overlap_mindspeed | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-bf65b9bdff728cb4` | LAYER-006 | L4 | EP8 | allgather_overlap_mindspeed | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-45a731b3f195e4f1` | LAYER-006 | L4 | EP8 | alltoall_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-8d4c77d8a4b64bf5` | LAYER-006 | L4 | EP8 | alltoall_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-d3f2bb6b075b1f31` | LAYER-006 | L4 | EP8 | alltoall_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-2be6ff3008233dcf` | LAYER-006 | L4 | EP8 | alltoall_hccl | operator | variant=fixed_owner | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-b3b4550c8202f0eb` | LAYER-006 | L4 | EP8 | alltoall_hccl | operator | variant=fixed_owner | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-16116bec2f7340e1` | LAYER-006 | L4 | EP8 | alltoall_megatron | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-b60a401665271399` | LAYER-006 | L4 | EP8 | alltoall_megatron | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-81ddb7191198004a` | LAYER-006 | L4 | EP8 | alltoall_megatron | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-a518e58ae6b6f83d` | LAYER-006 | L4 | EP8 | alltoallv_gmm_cann | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-aa51d053a63025cf` | LAYER-006 | L4 | EP8 | alltoallv_gmm_cann | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-0126bc5c3ddf8e6d` | LAYER-006 | L4 | EP8 | alltoallv_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-4c9ea2d0c78b44c0` | LAYER-006 | L4 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-783260687432e719` | LAYER-006 | L4 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-8258527372575459` | LAYER-006 | L4 | EP8 | alltoallv_quant_gmm_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-2c2c57ffb2c50428` | LAYER-006 | L4 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-853e7a9741cbd2e2` | LAYER-006 | L4 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-5d0b27f9feacb977` | LAYER-006 | L4 | EP8 | chunkmoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-0300cf80d0118cee` | LAYER-006 | L4 | EP8 | deepep_ascend | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-1ca8634072ecf351` | LAYER-006 | L4 | EP8 | deepep_ascend | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-93d6d4dc91055613` | LAYER-006 | L4 | EP8 | deepep_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-5527c0c1f7f48b77` | LAYER-006 | L4 | EP8 | deepep_cann | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-b2b6c93acc1978f8` | LAYER-006 | L4 | EP8 | deepep_cann | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-fdee1c880e4ebc5b` | LAYER-006 | L4 | EP8 | deepep_cann | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `LAYER-006-035ce03ed4c7b2ff` | LAYER-006 | L4 | EP8 | deepep_direct_lueelu | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-d248655c800ff830` | LAYER-006 | L4 | EP8 | deepep_direct_lueelu | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-1a3ed9e79a0eadb0` | LAYER-006 | L4 | EP8 | deepep_direct_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-961593690810f5f9` | LAYER-006 | L4 | EP8 | deepep_lueelu | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-cc8be20192b04e84` | LAYER-006 | L4 | EP8 | deepep_lueelu | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-d9e70fd2c82bf8e2` | LAYER-006 | L4 | EP8 | deepep_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-7465e26898150a31` | LAYER-006 | L4 | EP8 | deepep_sglang | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-deac6eeef1dd0821` | LAYER-006 | L4 | EP8 | deepep_sglang | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-452e453b02007d23` | LAYER-006 | L4 | EP8 | deepep_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-29f0a18f207efe8d` | LAYER-006 | L4 | EP8 | domino_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-2cd5baff9965012f` | LAYER-006 | L4 | EP8 | domino_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-cfce8c41f4d52400` | LAYER-006 | L4 | EP8 | domino_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-b487c32abbe21409` | LAYER-006 | L4 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-ee52cc1d03903195` | LAYER-006 | L4 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-d0c4aa692278347c` | LAYER-006 | L4 | EP8 | ep_gmm_fused_lueelu | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-516d80708704ad3f` | LAYER-006 | L4 | EP8 | fused_deep_moe_sglang | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-fc782dc40ab2d781` | LAYER-006 | L4 | EP8 | fused_deep_moe_sglang | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-b5cc92d22a74825d` | LAYER-006 | L4 | EP8 | fused_deep_moe_sglang | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-059aaa431ba7bb78` | LAYER-006 | L4 | EP8 | fused_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-68b4f85da1e219c3` | LAYER-006 | L4 | EP8 | fused_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-c618be547a2fc78c` | LAYER-006 | L4 | EP8 | fused_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-8bc3892a552aaac7` | LAYER-006 | L4 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-dc611ab82607df00` | LAYER-006 | L4 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-8ccc635c92c9177a` | LAYER-006 | L4 | EP8 | mc2_combine_add_rmsnorm_cann | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `LAYER-006-c43a6738508c4149` | LAYER-006 | L4 | EP8 | mc2_dispatch_cann | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-f636b098a400663e` | LAYER-006 | L4 | EP8 | mc2_dispatch_cann | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-09c98520d0c8c7fa` | LAYER-006 | L4 | EP8 | mc2_dispatch_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-1cc8befed6ec643f` | LAYER-006 | L4 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-2ec0ccad808ef164` | LAYER-006 | L4 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-ec011181cd5f0c87` | LAYER-006 | L4 | EP8 | mc2_dispatch_cann_v1 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `LAYER-006-14e85e3ff2502426` | LAYER-006 | L4 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-fedac906cdc3b52f` | LAYER-006 | L4 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-41a8a828ef93983d` | LAYER-006 | L4 | EP8 | mc2_dispatch_cann_v3 | operator | variant=default | unsupported | tokens per rank exceeds adapter capacity 512 | - |
| `LAYER-006-6ea74696c8e38f53` | LAYER-006 | L4 | EP8 | mc2_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-a4bfb496d2c60885` | LAYER-006 | L4 | EP8 | mc2_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-a1514330dc492477` | LAYER-006 | L4 | EP8 | mc2_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-3ae86d94f2c86351` | LAYER-006 | L4 | EP8 | megamoe_cann | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-56d3b89b9d48b6c0` | LAYER-006 | L4 | EP8 | megamoe_cann | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-c3a7ec4ed07976d6` | LAYER-006 | L4 | EP8 | megamoe_cann | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-0ca459e2ae05cc4a` | LAYER-006 | L4 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-f399cc000f342b0c` | LAYER-006 | L4 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-8f2fd15b8db3cb1d` | LAYER-006 | L4 | EP8 | megamoe_deepgemm_ascend | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-0d9e982f8b8743c9` | LAYER-006 | L4 | EP8 | megamoe_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-4289e3c8311b6bd2` | LAYER-006 | L4 | EP8 | megamoe_fsdpturbo | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-bab2c8fa90038b71` | LAYER-006 | L4 | EP8 | megamoe_fsdpturbo | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-c49d4c078844ce20` | LAYER-006 | L4 | EP8 | megamoe_lueelu | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-e9fc57b8dcb2ad11` | LAYER-006 | L4 | EP8 | megamoe_lueelu | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-9d525429589dd95e` | LAYER-006 | L4 | EP8 | megamoe_lueelu | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `LAYER-006-5e1ed16a915f6422` | LAYER-006 | L4 | EP8 | megamoe_td | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-5ffef0923700b364` | LAYER-006 | L4 | EP8 | megamoe_td | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-56a0b54de4ba7345` | LAYER-006 | L4 | EP8 | megamoe_td | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `LAYER-006-47534dc0e830f475` | LAYER-006 | L4 | EP8 | moonep | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-e2958685403f25e4` | LAYER-006 | L4 | EP8 | moonep | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-9c83d789d30169cf` | LAYER-006 | L4 | EP8 | moonep | operator | variant=default | unsupported | adapter requires routing from ['balanced'] | - |
| `LAYER-006-d814e73007ec94b0` | LAYER-006 | L4 | EP8 | moonep_dynamic_planner | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-f079d17d9671bf48` | LAYER-006 | L4 | EP8 | moonep_dynamic_planner | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |
| `LAYER-006-9b1533ee31e2a278` | LAYER-006 | L4 | EP8 | moonep_dynamic_planner | operator | variant=default | unsupported | requested dedup mode has no adapter implementation | - |
| `LAYER-006-5283fb4340a2770c` | LAYER-006 | L4 | EP8 | moonep_server_dedup | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=none | - |
| `LAYER-006-f0a628f4d33cabb9` | LAYER-006 | L4 | EP8 | moonep_server_dedup | operator | variant=default | not_applicable | this case measures server dedup; the plan selects dedup.mode=rank | - |

`Parameters` is the planned request (`case_parameters`), so an unsupported or missing task still states which variant, mechanism, message size or peer count was asked for. `-` means the value was not recorded; it is never a zero.
