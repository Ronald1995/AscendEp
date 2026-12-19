# Backend Comparison

The comparison rule is stated once, in `analysis/comparability.py`: two results are comparable only when case, benchmark level, operation, case parameters, device/NPU/CANN environment, topology, EP/TP size, model, per-rank workload, routing trace, timing boundary, dedup/load-balance state, **completion semantics** and the **numeric path** all match. Speedups are computed only inside such a group.

### Comparison groups

### Why No Backend Can Be Ranked

#### Status

Not Available

#### Current Findings

No pair of backends was measured under identical conditions, so this run supports no backend performance ranking.

#### Why Analysis Is Unavailable

- 5 measurement group(s) contain exactly one backend, so there is nothing to compare.
- 1 group(s) contain repeat measurements of a single backend; repeats are samples of one implementation, not a comparison.
- Every comparison group needs at least two different backends under identical conditions -- including the same completion semantics.

#### Required Conditions

- Run the same case with at least two adapters in one plan (`--operators a,b` or `operators: [a, b]`).
- Keep case parameters, EP size, workload, timing boundary and dedup/load-balance state identical across the adapters.
- For L0, collect verification evidence so the execution path is `verified`.

#### Available Alternative Evidence

- Single measurements exist for 5 group(s) and are listed in section 5.2 with their measured value.

#### Conclusion

Reporting a backend order here would compare different measurements. The measured values are kept as single measurements instead.

### Single measurements

| Case | Variant | EP | Timing | Backend | P50 ms | Throughput tok/s | Payload GB/s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAYER-003 | cached_plan | EP8 | output_ready | moonep_dynamic_planner | 59.1 | 5.55e+05 | - | Single Measurement |
| LAYER-003 | fixed_owner | EP8 | output_ready | alltoall_hccl | 65.1 | 5.04e+05 | - | Single Measurement |
| LAYER-003 | fresh_plan | EP8 | output_ready | moonep_dynamic_planner | 59.6 | 5.5e+05 | - | Single Measurement |
| LAYER-004 | default | EP8 | output_ready | moonep_dynamic_planner | 60 | 5.46e+05 | - | Single Measurement |
| LAYER-008 | default | EP8 | output_ready | moonep_dynamic_planner | 238 | 5.5e+05 | - | Single Measurement |

A `Single Measurement` is the measured value of that configuration. It is not evidence of a performance advantage over any other backend.

### Repeat measurements of one backend

| Case | Variant | EP | Timing | Backend | Samples | Median P50 ms | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| COMM-012 | default | EP8 | output_ready | moonep_dynamic_planner | 2 | 5.01 | Repeated Measurement |

Repeat samples are not a comparison and are never presented as one; the median is shown for reference only.

## Measurements excluded from comparison

A record is excluded when it is not an accepted measurement, or when an L0 execution path is not `verified`.

| Task | Case | Backend | Status | Reason |
| --- | --- | --- | --- | --- |
| COMM-012-4c37424d308dff5d | COMM-012 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-d6a3551bb8727abf | COMM-012 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-8ed8f9284f2cfb98 | COMM-012 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-012-cd119dc74d066cea | COMM-012 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-012-382347bae7fcdf3b | COMM-012 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-012-78cf13c0657782c4 | COMM-012 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-012-0cf5ccf1fc78ed39 | COMM-012 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| COMM-012-3ada6e00bb607619 | COMM-012 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| COMM-012-bea39b394886a058 | COMM-012 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-c5626322fb2f7a8d | COMM-012 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-5102b11cf10cb786 | COMM-012 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-012-707904ff08213ebd | COMM-012 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| COMM-012-0814187fefd5c2cf | COMM-012 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-012-6fc65ae7ebc5c7fb | COMM-012 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| COMM-012-7a6b0b1cbb5535cf | COMM-012 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-012-a413f47c2c72fece | COMM-012 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-012-266b814269c6c572 | COMM-012 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-012-6afa266fd89d7633 | COMM-012 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-012-a4400f3df18354d9 | COMM-012 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-ccbd2d06c5ab1dec | COMM-012 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-77fe46930eaf61d9 | COMM-012 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-012-da894c8a64e9919d | COMM-012 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-012-fc7e3e1a6ef63566 | COMM-012 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-012-fed0c38448f4bd2d | COMM-012 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-012-1b41a7675177ab74 | COMM-012 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-012-c35b0f44c8f82f53 | COMM-012 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-012-45ef1cf8395e768d | COMM-012 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-012-60e9cb12215c827a | COMM-012 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-012-0ffea72d3181b471 | COMM-012 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-012-e5daa97cf4bd5184 | COMM-012 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-012-675611a80e4ba549 | COMM-012 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-ba87920659402a97 | COMM-012 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-49ef3568f166a70b | COMM-012 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-012-a6344ce9d82026da | COMM-012 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-012-94051d7b61c69e80 | COMM-012 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-012-ac43af1ce4a23055 | COMM-012 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| COMM-012-4c2e6a11e56b116f | COMM-012 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-69963ecddd644897 | COMM-012 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-22362298ea8b6c4f | COMM-012 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-012-7695059e5bcb1c82 | COMM-012 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-012-a5932b13827924e9 | COMM-012 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-012-e76154d638c1665e | COMM-012 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-012-23a87b40437450dd | COMM-012 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| COMM-012-34b2ba438af8aa77 | COMM-012 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| COMM-012-7640ec440bcf2808 | COMM-012 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| COMM-012-d9d41c5a406df3a9 | COMM-012 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| COMM-012-39f4991d572e0e9d | COMM-012 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-d1604ccd2816784c | COMM-012 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-1b773b42af208ece | COMM-012 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-012-465d978171222c6c | COMM-012 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| COMM-012-754c45179f1d6eb5 | COMM-012 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-012-df48039539019cbe | COMM-012 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| COMM-012-2776e92caa14cd23 | COMM-012 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-f4e702566c3f2d62 | COMM-012 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| COMM-012-79e537975c8c7fd3 | COMM-012 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-012-e7df36b99ffc8339 | COMM-012 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| COMM-012-4b1e0333c13eca2a | COMM-012 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| COMM-012-515a2d9b874ee16c | COMM-012 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| COMM-012-34f6d8dee8604b42 | COMM-012 | moonep | unsupported | the task status is unsupported, not `passed` |
| COMM-012-60e27ccfc06954f6 | COMM-012 | moonep | unsupported | the task status is unsupported, not `passed` |
| COMM-012-70e82f26a9af944d | COMM-012 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| COMM-012-cfdebe0f66fce597 | COMM-012 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| MOE-005-4664b5d73bfdaa03 | MOE-005 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-ecbd7bacb969d88b | MOE-005 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-c6edeb98e1267b26 | MOE-005 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| MOE-005-e0c7130e270fda55 | MOE-005 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| MOE-005-2f336434e1b3cd93 | MOE-005 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| MOE-005-b9c08eb8a42e906d | MOE-005 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| MOE-005-52fc250f6b7a908d | MOE-005 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| MOE-005-bf8332f59c84da24 | MOE-005 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| MOE-005-85aa3556c4130998 | MOE-005 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-9fe49ddab76da6dc | MOE-005 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-b7d068976ace4772 | MOE-005 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| MOE-005-cf249f7e26667f18 | MOE-005 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| MOE-005-412234a7d85c5bc7 | MOE-005 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| MOE-005-c8672d585567ff01 | MOE-005 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| MOE-005-45c76fa4b1e3352b | MOE-005 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-005-a1ff476e3011db13 | MOE-005 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-005-10d03220cf57ea48 | MOE-005 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-005-5d169ccc9bbf853e | MOE-005 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-005-4b424f9090efa687 | MOE-005 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-5fce947df7f6c0c5 | MOE-005 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-6db400f1fbbfe68e | MOE-005 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| MOE-005-bf87a470d385a7e3 | MOE-005 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| MOE-005-5cffd743c5ac357f | MOE-005 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-005-b404f5b75f015365 | MOE-005 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-005-8f957c3a56066d1d | MOE-005 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-005-e9a962fb61afd7c6 | MOE-005 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-005-b4bc351bb251dc70 | MOE-005 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-005-bd76f435be8d2d29 | MOE-005 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-005-1ee092ee6ed20e09 | MOE-005 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| MOE-005-fc59ef5555e09566 | MOE-005 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| MOE-005-2ec850a4e43e5eb4 | MOE-005 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-4ee60dc948264b6d | MOE-005 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-315b8fa9341e10a8 | MOE-005 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-005-8f6e93646202ed83 | MOE-005 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-005-6625cdd2a4f0bf9a | MOE-005 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| MOE-005-f1c8d54a389d679b | MOE-005 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| MOE-005-c002d8beba924e79 | MOE-005 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-fa6fb25860f59717 | MOE-005 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-2530f8dd0d216ea5 | MOE-005 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-005-377ad57f46ba6b55 | MOE-005 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-005-9dd23ccd43310ce8 | MOE-005 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-005-c8f993ee2efbd3df | MOE-005 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-005-55cc5188693c77ca | MOE-005 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| MOE-005-e7887cbae801b35c | MOE-005 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| MOE-005-6fbc03ffa7747bf3 | MOE-005 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| MOE-005-a16fcc4edd15bf98 | MOE-005 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| MOE-005-ad27089f8692d6c2 | MOE-005 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-be448b4fdbadf874 | MOE-005 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-9a61b99a50a27315 | MOE-005 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-005-bff691a72c8cdc65 | MOE-005 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| MOE-005-734297ab78ffb769 | MOE-005 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| MOE-005-e26a6349f44d6b20 | MOE-005 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| MOE-005-048ec505ee5beccf | MOE-005 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-355b7d08b5a3dcc8 | MOE-005 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| MOE-005-0a0a76c5b7e8fd90 | MOE-005 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-005-477a2d97b662ed84 | MOE-005 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| MOE-005-4fb3314cf5aa7f10 | MOE-005 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| MOE-005-683f961e03e3241b | MOE-005 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| MOE-005-326640683d4d2695 | MOE-005 | moonep | unsupported | the task status is unsupported, not `passed` |
| MOE-005-50f57d8375580d29 | MOE-005 | moonep | unsupported | the task status is unsupported, not `passed` |
| MOE-005-b2b0e4e462f256dd | MOE-005 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| MOE-005-eff048cc557370f6 | MOE-005 | moonep_dynamic_planner | unsupported | the task status is unsupported, not `passed` |
| MOE-005-235a784b74ed22fc | MOE-005 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| MOE-005-c2dcea6902ab87f8 | MOE-005 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-0ec2004ddd562185 | LAYER-003 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-1ef89022bed7aff7 | LAYER-003 | allgather_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-bc4b8fc98b60f7c7 | LAYER-003 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-fab9ef55478b7aca | LAYER-003 | allgather_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-3079ed18af3dfea0 | LAYER-003 | allgather_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-77e3581568731f54 | LAYER-003 | allgather_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-faa01624ed3496df | LAYER-003 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-fd64f1d9d6748020 | LAYER-003 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-34f182bf27d3e892 | LAYER-003 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-552467d659a511e2 | LAYER-003 | allgather_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-9397d1d7058fd53c | LAYER-003 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-9e9bf7d80571c54e | LAYER-003 | allgather_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-0a50484550ec447f | LAYER-003 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-21298f051d939b55 | LAYER-003 | allgather_overlap_mindspeed | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-271eb579cccb5842 | LAYER-003 | allgather_overlap_mindspeed | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-8f604ea2c0345998 | LAYER-003 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-32103081e2685089 | LAYER-003 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-c7057dd8bcec74bd | LAYER-003 | alltoall_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-dd1b8adb9ea8e46a | LAYER-003 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-fad9fde1c37a0d90 | LAYER-003 | alltoall_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-f80d8679d3d91950 | LAYER-003 | alltoall_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-0ec8d5222ae2f1d9 | LAYER-003 | alltoall_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-7e825a585e6ac254 | LAYER-003 | alltoall_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-c263d30a9745b510 | LAYER-003 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-d8b0c887a79c2ebd | LAYER-003 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-03d2ce386bab846b | LAYER-003 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-211fc9238eec3ff4 | LAYER-003 | alltoallv_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-532de815667eb0c0 | LAYER-003 | alltoallv_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-7b2756fcb8b7e743 | LAYER-003 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-0366b1fec10d2cbe | LAYER-003 | alltoallv_quant_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-1e4e6485840941f3 | LAYER-003 | alltoallv_quant_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-43373631cccba303 | LAYER-003 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-98961f07dd88d9fd | LAYER-003 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-19f68c04aecbd4c1 | LAYER-003 | chunkmoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-7c96ae269a534130 | LAYER-003 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-a8c2cb5ae209009c | LAYER-003 | chunkmoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-ef19680e6e861c80 | LAYER-003 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-3c6546958296d169 | LAYER-003 | deepep_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-76b2f82f9652eb1b | LAYER-003 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-dbcf4cb47a537068 | LAYER-003 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-eded354836b6a0a7 | LAYER-003 | deepep_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-1d45ec89b15604a6 | LAYER-003 | deepep_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-47244b25aa12fdcd | LAYER-003 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-94d47ff053ae8054 | LAYER-003 | deepep_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-9e219ec8bca1d627 | LAYER-003 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-2fd87f570d4abf4f | LAYER-003 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-889cd3bbae3b35aa | LAYER-003 | deepep_direct_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-b61896315a0ddf69 | LAYER-003 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-e016f5f328c37db9 | LAYER-003 | deepep_direct_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-32ad1bbe730e8d13 | LAYER-003 | deepep_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-71cdc04316558681 | LAYER-003 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-f2067ac0c160b9cd | LAYER-003 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-f38fe6411e2cc152 | LAYER-003 | deepep_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-5de9c2cc05626da1 | LAYER-003 | deepep_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-750e98260fa4e486 | LAYER-003 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-862a88bfbda5df73 | LAYER-003 | deepep_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-9bc5480aa2d3b91b | LAYER-003 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-d9408727ba571bd0 | LAYER-003 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-de598b91ae6d8bf2 | LAYER-003 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-e939a5eb0296cefe | LAYER-003 | domino_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-e9c7ce2d906f3e1e | LAYER-003 | domino_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-07d637c461bc5855 | LAYER-003 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-2dd3192ebe520db4 | LAYER-003 | ep_gmm_fused_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-bade346076e01bf1 | LAYER-003 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-c54925a1cb0f77bc | LAYER-003 | ep_gmm_fused_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-29731e571bc6c981 | LAYER-003 | fused_deep_moe_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-45a3f26cf654596f | LAYER-003 | fused_deep_moe_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-6753eec5f8089d0a | LAYER-003 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-9ea3075096a99266 | LAYER-003 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-6e62805052a23fd4 | LAYER-003 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-e19e86a072f15d4b | LAYER-003 | fused_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-f19f47cc5ecfad79 | LAYER-003 | fused_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-ff0f184a1287ce94 | LAYER-003 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-3897eeffc4784206 | LAYER-003 | mc2_combine_add_rmsnorm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-5840cf45682ec5fa | LAYER-003 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-9b61182ec38f1182 | LAYER-003 | mc2_combine_add_rmsnorm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-a1d8a6e8f9a5fbb0 | LAYER-003 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-79a3aef122cfb61d | LAYER-003 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-9bb6b410df2142ea | LAYER-003 | mc2_dispatch_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-b7e29c81f94bbc37 | LAYER-003 | mc2_dispatch_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-c83cfe03dba13b6f | LAYER-003 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-36c22f8fe0cea98c | LAYER-003 | mc2_dispatch_cann_v1 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-4e5cf7a923e26d0b | LAYER-003 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-9ab0104fad8382fd | LAYER-003 | mc2_dispatch_cann_v1 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-badb549254bf5580 | LAYER-003 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-0d48b2fbdda28e8a | LAYER-003 | mc2_dispatch_cann_v3 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-9143a2fb6e2d9ffc | LAYER-003 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-a64201180574fa7b | LAYER-003 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-bc4d5bbbcb82f86c | LAYER-003 | mc2_dispatch_cann_v3 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-863f8b33ad4c0e82 | LAYER-003 | mc2_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-931c3f9cfca50d3a | LAYER-003 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-f4c71ed316a6d928 | LAYER-003 | mc2_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-f9237fac8777b8ce | LAYER-003 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-12e0281ab5b99212 | LAYER-003 | megamoe_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-617fa6cb9516f1e4 | LAYER-003 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-6c48d1a75d0c50fa | LAYER-003 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-80e9af38865e188f | LAYER-003 | megamoe_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-524cebb733794908 | LAYER-003 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-97b4ce33596a9333 | LAYER-003 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-9a4bc5bbedd12e56 | LAYER-003 | megamoe_deepgemm_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-fd6b7ccf5e08a43c | LAYER-003 | megamoe_deepgemm_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-0235e5bcaf208c69 | LAYER-003 | megamoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-1729883d064aae20 | LAYER-003 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-a3eb2c938ff8b7d0 | LAYER-003 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-b5f1881c9c0489b8 | LAYER-003 | megamoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-9d858917604464cf | LAYER-003 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-ac6697b4647458af | LAYER-003 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-b2e2410a62dc3218 | LAYER-003 | megamoe_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-e28cb33e3ee9439d | LAYER-003 | megamoe_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-28aa629e788b26cc | LAYER-003 | megamoe_td | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-46ed4c31744ac8d0 | LAYER-003 | megamoe_td | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-9628b4e64926029c | LAYER-003 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-db562bb9e565a4a4 | LAYER-003 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-0972c61a640530dd | LAYER-003 | moonep | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-0d43ec81e8e590b2 | LAYER-003 | moonep | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-0fc20f3243a79e2c | LAYER-003 | moonep | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-778ac71ad2ca59e9 | LAYER-003 | moonep | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-061afa56998f7657 | LAYER-003 | moonep_dynamic_planner | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-47fd5a70191be883 | LAYER-003 | moonep_dynamic_planner | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-4643d90d7e1f23fa | LAYER-003 | moonep_server_dedup | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-003-662b91f0472a7e7d | LAYER-003 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-76481b98552e50c1 | LAYER-003 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| LAYER-003-ed51316a04913860 | LAYER-003 | moonep_server_dedup | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-1a808343326c83af | LAYER-004 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-df1901e5998bd3e6 | LAYER-004 | allgather_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-4021e955be14f059 | LAYER-004 | allgather_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-4f5eb2f3c4a30257 | LAYER-004 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-2112bd2df8d80115 | LAYER-004 | allgather_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-3013ff1cb03c2aeb | LAYER-004 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-2ec094a6fa70297a | LAYER-004 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-b8e07936c61c1712 | LAYER-004 | allgather_overlap_mindspeed | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-74e90c0edaa2cc3d | LAYER-004 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-b8c0c75a1affa96d | LAYER-004 | alltoall_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-2cb79f108157f0ed | LAYER-004 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-fa47027d0a58a57f | LAYER-004 | alltoall_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-35d73ab26fdf3fe4 | LAYER-004 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-4b3e1fb592fcb9e5 | LAYER-004 | alltoall_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-462e16cbecb792ad | LAYER-004 | alltoallv_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-744f1696c90c5fc7 | LAYER-004 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-cce3fc5f5c0c9ead | LAYER-004 | alltoallv_quant_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-db93d3d0a3567ab5 | LAYER-004 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-1f6a1dc16fba40dd | LAYER-004 | chunkmoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-b3649caa9606a581 | LAYER-004 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-7f438dae0f3fa6ef | LAYER-004 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-ec84b559e8c4826b | LAYER-004 | deepep_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-42972b9482ed2d05 | LAYER-004 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-a51154ed46ec1429 | LAYER-004 | deepep_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-69c3ac51819471fb | LAYER-004 | deepep_direct_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-cf1ba7463c8511ac | LAYER-004 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-2e8e7f1bf8d006c5 | LAYER-004 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-74bb303bbec4c5fe | LAYER-004 | deepep_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-195c5fa374c22823 | LAYER-004 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-50f0740ac8228372 | LAYER-004 | deepep_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-1f453eec27bba336 | LAYER-004 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-eddff0ba059d1cee | LAYER-004 | domino_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-1d4d0a292d3bfbbe | LAYER-004 | ep_gmm_fused_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-774d16f5da277cc0 | LAYER-004 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-7d5e5980cda823e4 | LAYER-004 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-f90f60e1e8f13f7c | LAYER-004 | fused_deep_moe_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-495b0432933439c0 | LAYER-004 | fused_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-50216287be88f425 | LAYER-004 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-38bd8b6623020337 | LAYER-004 | mc2_combine_add_rmsnorm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-ad477de7d235aed8 | LAYER-004 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-14683fbd92bce703 | LAYER-004 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-825c90b82a34b739 | LAYER-004 | mc2_dispatch_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-3e40c47d713707ee | LAYER-004 | mc2_dispatch_cann_v1 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-c25bf4e24b284e3c | LAYER-004 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-a83e249f64299780 | LAYER-004 | mc2_dispatch_cann_v3 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-f9a052723ea0e2d5 | LAYER-004 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-958c60a383f254d7 | LAYER-004 | mc2_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-f11806665bd09bf4 | LAYER-004 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-1ddc4f6693207095 | LAYER-004 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-736704b40e50e61a | LAYER-004 | megamoe_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-1b272f8c333ee5e1 | LAYER-004 | megamoe_deepgemm_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-b1c73d9f589f9086 | LAYER-004 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-1618c80d7a9fc155 | LAYER-004 | megamoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-188f4d90be43f63a | LAYER-004 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-10b4d5b743beac73 | LAYER-004 | megamoe_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-e2d401f35c76d681 | LAYER-004 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-1290d87215127258 | LAYER-004 | megamoe_td | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-641fe709d1396f4f | LAYER-004 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-781f2958fdd75b49 | LAYER-004 | moonep | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-a495524b4c4329c0 | LAYER-004 | moonep | unsupported | the task status is unsupported, not `passed` |
| LAYER-004-51210a01190247e5 | LAYER-004 | moonep_dynamic_planner | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-6daff2cc09fec000 | LAYER-004 | moonep_server_dedup | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-004-8393786b08e44d9f | LAYER-004 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-228fe55343a37655 | LAYER-008 | allgather_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-79a0f2040fdc2319 | LAYER-008 | allgather_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-02a51c60001ecaf1 | LAYER-008 | allgather_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-f84db6312b30feb1 | LAYER-008 | allgather_hccl | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-9a92dd1ad841189c | LAYER-008 | allgather_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-ffe3913d1ef3214f | LAYER-008 | allgather_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-4908f7d19b6a6ccc | LAYER-008 | allgather_overlap_mindspeed | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-96412e34e70c9da4 | LAYER-008 | allgather_overlap_mindspeed | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-ac7a681c692b8339 | LAYER-008 | alltoall_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-d6e222ae601d1352 | LAYER-008 | alltoall_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-a36200c82c7d6d70 | LAYER-008 | alltoall_hccl | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-f5451f1758a9c5db | LAYER-008 | alltoall_hccl | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-17d731a2d6b90577 | LAYER-008 | alltoall_megatron | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-62ee4ce45cb70bdb | LAYER-008 | alltoall_megatron | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-9976983c84d995e9 | LAYER-008 | alltoallv_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-cbcbc4acb61c0a55 | LAYER-008 | alltoallv_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-3437ccf63421be05 | LAYER-008 | alltoallv_quant_gmm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-bf77c51462ed3ac0 | LAYER-008 | alltoallv_quant_gmm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-095685d9e2fbb765 | LAYER-008 | chunkmoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-9cd37e4e0d054c62 | LAYER-008 | chunkmoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-2d46701d47c2fd8b | LAYER-008 | deepep_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-a6a6de3291830734 | LAYER-008 | deepep_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-3492a722c5994376 | LAYER-008 | deepep_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-7eb924e6d2e5433d | LAYER-008 | deepep_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-0dff3c55ad49cb03 | LAYER-008 | deepep_direct_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-896db17337ef3b18 | LAYER-008 | deepep_direct_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-b1cf80649a75d3f4 | LAYER-008 | deepep_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-e5bf7b13d86ab975 | LAYER-008 | deepep_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-734188c79bb3f13f | LAYER-008 | deepep_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-94f92e610cf0d7bf | LAYER-008 | deepep_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-3d91f400cd1e310d | LAYER-008 | domino_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-91c02e6828fffa6d | LAYER-008 | domino_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-3a37c87422df313e | LAYER-008 | ep_gmm_fused_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-f63474a19092eb56 | LAYER-008 | ep_gmm_fused_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-6b205e4f28ec0739 | LAYER-008 | fused_deep_moe_sglang | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-d1219cbb47c8ef8c | LAYER-008 | fused_deep_moe_sglang | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-2e735cbedce9d58a | LAYER-008 | fused_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-a9553671c329d47e | LAYER-008 | fused_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-4e1d159469e92d94 | LAYER-008 | mc2_combine_add_rmsnorm_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-dcfdc9bffc1c51c7 | LAYER-008 | mc2_combine_add_rmsnorm_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-5e40b736e35cd1ea | LAYER-008 | mc2_dispatch_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-7601ff9a2ee97844 | LAYER-008 | mc2_dispatch_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-0a27570cdd450f02 | LAYER-008 | mc2_dispatch_cann_v1 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-f7087cc1ca23e14b | LAYER-008 | mc2_dispatch_cann_v1 | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-894481fb12dd96cc | LAYER-008 | mc2_dispatch_cann_v3 | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-9ea666dd8a089507 | LAYER-008 | mc2_dispatch_cann_v3 | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-13125dee8cb9153b | LAYER-008 | mc2_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-b39cc49295663b0b | LAYER-008 | mc2_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-b29a4116c0a02099 | LAYER-008 | megamoe_cann | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-d59e92e2758a89c9 | LAYER-008 | megamoe_cann | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-7c07e5edb3b1f0fc | LAYER-008 | megamoe_deepgemm_ascend | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-7c3c454a9f3afd23 | LAYER-008 | megamoe_deepgemm_ascend | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-7dc0081c57ba26b9 | LAYER-008 | megamoe_fsdpturbo | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-7df56df75d2e883e | LAYER-008 | megamoe_fsdpturbo | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-407eab54dd20218c | LAYER-008 | megamoe_lueelu | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-487002da53ca667f | LAYER-008 | megamoe_lueelu | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-9f5f05444fd2da85 | LAYER-008 | megamoe_td | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-d1ebada6795ed378 | LAYER-008 | megamoe_td | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-2676b62e36b6589d | LAYER-008 | moonep | unsupported | the task status is unsupported, not `passed` |
| LAYER-008-7a153451994b971c | LAYER-008 | moonep | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-83c2af7772f713ab | LAYER-008 | moonep_dynamic_planner | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-87fed398a886777f | LAYER-008 | moonep_server_dedup | not_applicable | the task status is not_applicable, not `passed` |
| LAYER-008-e77e735650618f6f | LAYER-008 | moonep_server_dedup | unsupported | the task status is unsupported, not `passed` |
