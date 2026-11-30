# Dependency version audit

- verdict: **WARNING**
- checks: 7 PASS, 2 WARNING, 0 FAIL, 0 SKIP
- authority: `dependencies/manifest.yaml` (regenerate this file with `python scripts/dependency_audit.py --check --write-report --runtime`)

## Checks

| check | status | summary |
|---|---|---|
| a. required_by <-> operator registry | PASS | two-way consistent; 40 dependencies, 35 operators, 88 operator links |
| b. dependency environments | PASS | declared and reachable; 7 environments, 26 in use |
| c. generated source catalogue | PASS | sources.yaml matches the manifest (13 sources) |
| d. one checkout, one pin | PASS | one directory per commit, no cross-revision sharing; 23 modules, 3 shared |
| e. documentation commit pins | PASS | 198 commit reference(s) in 53 document(s), 4 line(s) explicitly naming a historical revision |
| f. Megatron revision claims | PASS | 35 claim(s) across 2 Megatron pin(s) |
| g. install paths | PASS | 5 hard-coded pin(s) checked in 10 file(s) |
| h. installed vs declared (runtime) | WARNING | 1 match, 22 unverifiable/mismatched, 0 mismatch(es) |
| i. auxiliary pin tables | WARNING | 1 reference-data row(s); 32 repeated fact(s) in 2 table(s) |

### Open findings

**h. installed vs declared (runtime)** (WARNING)
- cann-ops-transformer: cann_ops_transformer is not importable here (declared 68a67e1)
- deep-ep: deep_ep is not importable here (declared 83252a5)
- deep-ep-experimental: deep_ep_experimental is not importable here (declared 83252a5)
- deepgemm-ascend: deep_gemm is not importable here (declared 3a35326)
- fsdp-turbo: fsdp_turbo is not importable here (declared 474a39a)
- matplotlib: installed matplotlib 3.11.2 != declared 3.10.9 (host fact, not a repository fix; --strict-runtime makes it a FAIL)
- mega-moe: mega_moe is not importable here (declared ce559af)
- megatron: megatron is not importable here (declared 0.20.0)
- megatron-mindspeed: megatron is not importable here (declared core_r0.8.0)
- mindspeed: mindspeed is not importable here (declared core_r0.8.0)
- moonep-dedup-runtime: moonep is not importable here (declared d8495c4)
- moonep-runtime: moonep is not importable here (declared b4127ba)
- npu-patch: npu_patch is not importable here (declared b4127ba)
- npu-patch-dedup: npu_patch is not importable here (declared d8495c4)
- numpy: installed numpy 2.5.4 != declared 2.2.6 (host fact, not a repository fix; --strict-runtime makes it a FAIL)
- pandas: pandas is not importable here (declared 2.2.3)
- pyyaml: installed PyYAML 6.0.3 != declared 6.0.4 (host fact, not a repository fix; --strict-runtime makes it a FAIL)
- shmem: shmem is not importable here (declared v1.8.0)
- torch: installed torch 2.7.1+cpu != declared 2.10.0 (host fact, not a repository fix; --strict-runtime makes it a FAIL)
- torch-npu: torch_npu is not importable here (declared 2.10.0.post4)
- triton-distributed-ascend: triton_dist is not importable here (declared a7b51aa)
- vllm-ascend: vllm_ascend is not importable here (declared 0f63cfa)

**i. auxiliary pin tables** (WARNING)
- platform_support.yaml: sgl-kernel-npu is not a manifest dependency (reference data, not a pin)

## A. Dependency table

| Dependency | Operator(s) | Declared version | Actual / pinned version | Commit | Environment | Status |
|---|---|---|---|---|---|---|
| `asc-comm-build-toolchain` | (none) | >=3.20 (cmake) + any C++17 g++ + the CANN ASC-COMM toolchain | not probed (run --runtime) | `—` | `base` | declared (host) |
| `asc-comm-kernels` | (none) | ABI 1 (build id in build/manifest.json) | present in this repository (no checkout) | `—` | `base` | declared (in_repo) |
| `ascendc-toolchain` | (none) | >=8.1.RC1 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `cann-ops-transformer` | `deepep_cann`, `mc2_dispatch_cann_v3`, `megamoe_cann` | 68a67e1 | pin `68a67e1304` | `68a67e130417` | `base` | declared (not installed here) |
| `cann-toolkit` | (none) | >=9.0.0,<9.3 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `deep-ep` | `deepep_ascend`, `deepep_direct_lueelu`, `deepep_lueelu`, `deepep_sglang`, `dispatch_ffn_combine_sglang`, `fused_deep_moe_sglang` | 83252a5 | pin `83252a54d2` | `83252a54d236` | `deep_ep_lueelu` | declared (not installed here) |
| `deep-ep-experimental` | `ep_gmm_fused_lueelu`, `megamoe_lueelu` | 83252a5 | pin `83252a54d2` | `83252a54d236` | `deep_ep_lueelu` | declared (not installed here) |
| `deepgemm-ascend` | `megamoe_deepgemm_ascend` | 3a35326 | pin `3a35326271` | `3a35326271b0` | `base` | declared (not installed here) |
| `device-permissions` | (none) | driver-managed | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `fsdp-turbo` | `allgather_fsdpturbo`, `alltoall_fsdpturbo`, `chunkmoe_fsdpturbo`, `domino_fsdpturbo`, `fused_fsdpturbo`, `mc2_fsdpturbo`, `megamoe_fsdpturbo` | 474a39a | pin `474a39a4f3` | `474a39a4f367` | `base` | declared (not installed here) |
| `hccl` | (none) | >=8.1.RC1 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `hccl-config` | (none) | toolkit-managed | not probed (run --runtime) | `—` | `base` | declared (host) |
| `hccl-test` | (none) | toolkit-managed | not probed (run --runtime) | `—` | `base` | declared (host) |
| `hcomm` | (none) | >=8.1.RC1 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `jsonschema` | (none) | 4.26.0 | installed 4.26.0 | `—` | `base` | matches declared |
| `l0-native-bridges` | (none) | in-repo | present in this repository (no checkout) | `—` | `base` | declared (in_repo) |
| `matplotlib` | (none) | 3.10.9 | installed 3.11.2 | `—` | `base` | MISMATCH (host) |
| `mega-moe` | `megamoe_td` | ce559af | pin `ce559af3f6` | `ce559af3f65a` | `base` | declared (not installed here) |
| `megatron` | `allgather_megatron`, `alltoall_megatron` | 0.20.0 (tag `core_v0.20.0`) | pin `685fb8bd97` | `685fb8bd9701` | `megatron_core` | declared (not installed here) |
| `megatron-mindspeed` | `allgather_overlap_mindspeed`, `hierarchical_alltoallv_mindspeed` | core_r0.8.0 (tag `core_v0.8.0`) | pin `baf94af3c6` | `baf94af3c667` | `mindspeed` | declared (not installed here) |
| `mindspeed` | `allgather_overlap_mindspeed`, `hierarchical_alltoallv_mindspeed` | core_r0.8.0 | pin `3f2fb3701e` | `3f2fb3701ea2` | `mindspeed` | declared (not installed here) |
| `moonep-dedup-runtime` | `moonep_server_dedup` | d8495c4 | pin `d8495c4745` | `d8495c4745ba` | `moonep_dedup` | declared (not installed here) |
| `moonep-runtime` | `moonep_dynamic_planner` | b4127ba | pin `b4127baa1b` | `b4127baa1bec` | `moonep_npu` | declared (not installed here) |
| `mpi` | (none) | >=4.1 (Open MPI) or >=3.4 (MPICH/Hydra) | not probed (run --runtime) | `—` | `base` | declared (not installed here) |
| `msprof` | (none) | toolkit-managed | not probed (run --runtime) | `—` | `base` | declared (host) |
| `multinode-env` | (none) | deployment-managed | not probed (run --runtime) | `—` | `base` | declared (host) |
| `npu-driver` | (none) | >=24.1.RC1 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `npu-patch` | `moonep`, `moonep_dynamic_planner` | b4127ba | pin `b4127baa1b` | `b4127baa1bec` | `moonep_npu` | declared (not installed here) |
| `npu-patch-dedup` | `moonep_server_dedup` | d8495c4 | pin `d8495c4745` | `d8495c4745ba` | `moonep_dedup` | declared (not installed here) |
| `npu-smi` | (none) | >=24.1.RC1 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `numpy` | (none) | 2.2.6 | installed 2.5.4 | `—` | `base` | MISMATCH (host) |
| `pandas` | (none) | 2.2.3 | not installed on this host | `—` | `base` | declared (not installed here) |
| `python` | (none) | >=3.10,<3.13 | this interpreter (3.12.10) | `—` | `base` | declared (host) |
| `pyyaml` | (none) | 6.0.4 | installed 6.0.3 | `—` | `base` | MISMATCH (host) |
| `shmem` | (none) | v1.8.0 (tag `v1.8.0`) | pin `ed07fa687d` | `ed07fa687d1c` | `base` | declared (not installed here) |
| `torch` | `allgather_fsdpturbo`, `allgather_hccl`, `allgather_overlap_mindspeed`, `alltoall_fsdpturbo`, `alltoallv_gmm_cann`, `chunkmoe_fsdpturbo`, `deepep_ascend`, `deepep_cann`, `deepep_sglang`, `domino_fsdpturbo`, `ep_gmm_fused_lueelu`, `fused_fsdpturbo`, `hierarchical_alltoallv_mindspeed`, `mc2_dispatch_cann`, `mc2_fsdpturbo`, `megamoe_fsdpturbo`, `megamoe_lueelu`, `megamoe_td`, `moonep`, `moonep_dynamic_planner`, `moonep_server_dedup` | 2.10.0 | installed 2.7.1+cpu | `—` | `base` | MISMATCH (host) |
| `torch-npu` | `allgather_megatron`, `alltoall_hccl`, `alltoall_megatron`, `alltoallv_gmm_cann`, `alltoallv_quant_gmm_cann`, `dispatch_ffn_combine_sglang`, `dispatch_ffn_combine_vllm_ascend`, `fused_deep_moe_sglang`, `hierarchical_alltoallv_mindspeed`, `mc2_combine_add_rmsnorm_cann`, `mc2_dispatch_cann`, `mc2_dispatch_cann_v1`, `megamoe_deepgemm_ascend` | 2.10.0.post4 | not installed on this host | `—` | `base` | declared (container) |
| `triton-distributed-ascend` | `megamoe_td` | a7b51aa | pin `a7b51aa42f` | `a7b51aa42f40` | `base` | declared (not installed here) |
| `vendored-ascendep` | `allgather_fsdpturbo`, `allgather_megatron`, `allgather_overlap_mindspeed`, `alltoall_fsdpturbo`, `alltoall_megatron`, `alltoallv_gmm_cann`, `chunkmoe_fsdpturbo`, `deepep_ascend`, `deepep_cann`, `deepep_direct_lueelu`, `deepep_lueelu`, `deepep_sglang`, `domino_fsdpturbo`, `ep_gmm_fused_lueelu`, `fused_fsdpturbo`, `mc2_dispatch_cann`, `mc2_fsdpturbo`, `megamoe_fsdpturbo`, `megamoe_lueelu`, `megamoe_td`, `moonep` | 24ff84d | pin `24ff84d3ab` | `24ff84d3ab8c` | `base` | declared (vendored) |
| `vllm-ascend` | `dispatch_ffn_combine_vllm_ascend` | 0f63cfa | pin `0f63cfa1a5` | `0f63cfa1a522` | `base` | declared (not installed here) |

## B. Version-conflict table (before / after)

| Conflict class | Before | After | Status |
|---|---|---|---|
| README / docs vs manifest | dependencies/README.md quoted mega-moe 08873a6 and torch 2.6.0; the Megatron operators' READMEs stated no pin at all | every doc statement resolves to a manifest pin (checks e, f) | PASS |
| manifest vs generated catalogue | sources.yaml carried the single Megatron-LM checkout at 0.8.0 | two sources: megatron-lm (685fb8bd, Megatron-LM-0.20.0) and megatron-lm-mindspeed (baf94af3, Megatron-LM-r0.8.0) | PASS |
| environment vs manifest | megatron and mindspeed both lived in `base`; map.yaml gave the four operators a per-operator venv with closure base | megatron -> megatron_core (2 operators), megatron-mindspeed + mindspeed -> mindspeed (2 operators); base installs no `megatron` module | PASS |
| install script / requirement files vs manifest | base.txt and dependencies/README.md pinned torch 2.6.0 in prose while the manifest pinned ==2.10.0 | no install path quotes a version the manifest does not declare (check g) | PASS |
| actual vs declared | unknown: nothing compared the interpreter to the manifest | check h compares installed distributions with the declared pins; on this CPU host torch is 2.7.1+cpu against a declared 2.10.0 (WARNING: host fact, the benchmark image is not this box) | WARNING |
| upstream API incompatibility | one Megatron pin had to satisfy a 2024 MindSpeed adapter and a Megatron-Core 0.20.0 adapter: `megatron` imported whichever revision was installed last, so an API change in either direction was invisible. The two revisions are not interchangeable: `megatron/core/transformer/moe/` is 8 modules at 0.8.0 and 20 at 0.20.0 (0.20.0 adds moe_layer_config, router_diagnostics, fused_a2a, shared_experts, paged_stash, token_dispatcher_inference; it drops grouped_gemm_util), and 0.20.0's pyproject.toml declares requires-python >=3.12 while 0.8.0 declares none | the families are two dependencies, two environments and two checkouts; an API mismatch is now confined to one family and visible in its pin. NOT executed here (no NPU) -- see the cannot-verify list | NOT VERIFIED |
| cross-operator (Megatron vs MindSpeed split) | allgather_megatron / alltoall_megatron required Megatron 0.8.0 because the MindSpeed operators did | allgather_megatron / alltoall_megatron -> Megatron Core 0.20.0 (megatron_core); allgather_overlap_mindspeed / hierarchical_alltoallv_mindspeed -> Megatron Core 0.8.0 (mindspeed) | PASS |

### The Megatron / MindSpeed split

| environment | operators | members | checkout | pin |
|---|---|---|---|---|
| `megatron_core` | `allgather_megatron`, `alltoall_megatron` | `megatron` | Megatron-LM-0.20.0 | core_v0.20.0 = 685fb8bd970185e9ac3283fe32a5d6667bf4b268 |
| `mindspeed` | `allgather_overlap_mindspeed`, `hierarchical_alltoallv_mindspeed` | `mindspeed`, `megatron-mindspeed` | MindSpeed, Megatron-LM-r0.8.0 | mindspeed 3f2fb3701ea26507b739ee4c8ae5f04aea7fa556 + Megatron core_v0.8.0 = baf94af3c667248865f23df73b9fb8e2395e6fd0 |

## C. Fix log

| Before | After | Reason | Compatibility verification | Affected operator | Commit |
|---|---|---|---|---|---|
| megatron = baf94af3 (Megatron Core 0.8.0, environment base) | megatron = core_v0.20.0 / 685fb8bd (Megatron Core 0.20.0, environment megatron_core) | the single pin served two incompatible families: the pure-Megatron operators must run Megatron Core 0.20.0, and MindSpeed core_r0.8.0 needs 0.8.0 | megatron/core/package_info.py at 685fb8bd declares VERSION (0, 20, 0); `git ls-remote --tags` resolves refs/tags/core_v0.20.0 to it | `allgather_megatron`, `alltoall_megatron` | `685fb8bd` |
| (no such dependency; megatron 0.8.0 was shared with the pure-Megatron operators) | megatron-mindspeed = core_r0.8.0 / baf94af3 (Megatron Core 0.8.0, environment mindspeed) | MindSpeed core_r0.8.0 (3f2fb370) is built against Megatron Core 0.8.0; the revision needs its own id so it can be required, verified and reported separately | megatron/core/package_info.py at baf94af3 declares VERSION (0, 8, 0); refs/tags/core_v0.8.0 is an annotated tag (object 6f62ffe6) that dereferences to baf94af3 | `allgather_overlap_mindspeed`, `hierarchical_alltoallv_mindspeed` | `baf94af3` |
| mindspeed = 3f2fb370 (environment base) | mindspeed = 3f2fb370 (environment mindspeed) | the same module-name collision as Megatron: MindSpeed ships next to its own Megatron revision, and `base` must not carry a `megatron` module at all | no version change; the pin, source and install steps are unchanged | `allgather_overlap_mindspeed`, `hierarchical_alltoallv_mindspeed` | `3f2fb370` |
| map.yaml: *_megatron and *_mindspeed -> operator_<id> venv, closure base | map.yaml: *_megatron -> megatron_core (2 operators); *_mindspeed -> mindspeed (2) | the closure must install the family's Megatron revision, and the two families cannot share an interpreter | tests/dependencies/test_operator_environment_isolation.py; test_dependency_environments.py; scripts/dependency_audit.py check a/b/d | `allgather_megatron`, `alltoall_megatron`, `allgather_overlap_mindspeed`, `hierarchical_alltoallv_mindspeed` | `n/a (map.yaml)` |
| dependencies/README.md + platform_support.yaml: mega-moe = 08873a62 | mega-moe = ce559af3 (both files) | documentation drift: the manifest moved to ce559af3 (the commit ascendep names) and the two derived files were left behind | manifest notes cite ascendep/ep/README.md; audit check i now compares the table fields | `megamoe_td` | `ce559af3` |
| install-path text: torch 2.6.0 / torch_npu 2.6.0.post3 | no version quoted in the prose; the manifest pins ==2.10.0 / ==2.10.0.post4 | the container moved to 2.10.0/2.10.0.post4 and the duplicated prose was stale | no version change; audit check g plus tests/dependencies/test_manifest_consistency.py | — | `n/a (documentation)` |

## D. Cannot verify on this host

Nothing below is marked as passing: it was **not runnable** here.

- **NPU execution** — this host has no Ascend device (`torch.npu` is unavailable and there is no /dev/davinci*), so no operator was executed and no latency, correctness or overlap result exists. NOT a pass.
- **torch_npu / CANN** — torch_npu is not importable and no CANN toolkit is installed, so the declared torch_npu 2.10.0.post4 / CANN pairing was never resolved on this host. The audit reports the declared pin only.
- **isolated venv installations** — no `megatron_core` / `mindspeed` venv was created (`python scripts/env_manager.py --create` refuses without a usable NPU stack), so `pip install -e .` of the pinned Megatron 0.20.0 / 0.8.0 checkouts and of MindSpeed was not run. The pins are verified against `git ls-remote` and the checkout's own `package_info.py`, not by import.
- **Megatron API compatibility** — the 0.20.0 adapters were not compiled or run against Megatron Core 0.20.0 here; the split is justified by the declared pin and the operator's own recorded pairing, not by a new upstream-API test.
- **container image** — the benchmark image (liurong_vllm) is not available on this host; this CPU interpreter has torch 2.7.1+cpu, numpy 2.5.4, PyYAML 6.0.3, jsonschema 4.26.0 and matplotlib 3.11.2 (no pandas), so `--runtime` compares a dev box, not the benchmark stack (declared: torch 2.10.0, numpy 2.2.6, PyYAML 6.0.4, jsonschema 4.26.0, matplotlib 3.10.9). The differences are reported, not fixed: the audit cannot turn a host into the image.
