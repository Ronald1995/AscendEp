# Dependency version audit

- verdict: **WARNING**
- checks: 8 PASS, 1 WARNING, 0 FAIL, 1 SKIP, 2 BLOCKED
- authority: `dependencies/manifest.yaml` (regenerate this file with `python scripts/dependency_audit.py --check --write-report --runtime-all`)

## Checks (DEP-001 .. DEP-012)

| id | title | status | summary | details |
|---|---|---|---|---|
| DEP-001 | manifest/source alignment | PASS | two-way consistent; 42 dependencies, 35 operators, 88 operator links; sources.yaml matches the manifest (15 sources); 35 repeated fact(s) in 2 table(s) | 0 |
| DEP-002 | operator environment mapping | PASS | declared and reachable; 9 environments, 27 in use; registry and map.yaml agree; 35 operator(s), 35 assignment(s) | 0 |
| DEP-003 | checkout pin | PASS | one directory per commit, no cross-revision sharing; 23 modules, 5 shared; 15 source(s), one directory each | 0 |
| DEP-004 | distribution declaration | PASS | 25 python_module declaration(s) | 0 |
| DEP-005 | module path (runtime) | BLOCKED | module origins were not inspected: --runtime / --runtime-all is required | 2 |
| DEP-006 | API compatibility | BLOCKED | API compatibility not executed for 1 declaration(s); 8 declared API item(s), 0 probe(s) executed, 1 blocked, 0 problem(s) | 2 |
| DEP-007 | README / install-path versions | PASS | 348 commit reference(s) in 53 document(s), 5 line(s) explicitly naming a historical revision; 40 claim(s) across 2 Megatron pin(s); 5 hard-coded pin(s) checked in 10 file(s) | 0 |
| DEP-008 | candidate current_pin | PASS | 15 pinned source(s) compared with dependency_upgrade_candidates.yaml | 0 |
| DEP-009 | environment conflicts | PASS | 5 shared module name(s) | 0 |
| DEP-010 | runtime stack | SKIP | not requested; pass --runtime to compare the current interpreter | 0 |
| DEP-011 | submodule pins | PASS | 4 submodule pin(s) | 0 |
| DEP-012 | CANN compatibility | WARNING | 4 documentation gap(s); 4 documented, 4 undocumented (unproven), 0 validated; 5 container triple(s) | 4 |

### Open findings

**DEP-005** (BLOCKED) module path (runtime)
- runtime-only check: an unexecuted probe is never PASS
- fix: python scripts/dependency_audit.py --check --runtime-all

**DEP-006** (BLOCKED) API compatibility
- runtime API compatibility was not executed: --runtime / --runtime-all is required (BLOCKED, never PASS)
- ascend_ep\ep\04_scripts\dependencies\manifest.yaml:1935: sgl-kernel-npu-deep-ep in 'deep_ep_sglang': environment was not probed; API unverified (BLOCKED)

**DEP-012** (WARNING) CANN compatibility
- ascend_ep\ep\04_scripts\dependencies\platform_support.yaml:54: deep-ep-experimental@Ascend950 is undocumented: prepare it and classify it with a real run; WARNING, never promoted to supported
- ascend_ep\ep\04_scripts\dependencies\platform_support.yaml:44: fsdp-turbo@Ascend950 is undocumented: prepare it and classify it with a real run; WARNING, never promoted to supported
- ascend_ep\ep\04_scripts\dependencies\platform_support.yaml:64: mega-moe@Ascend950 is undocumented: prepare it and classify it with a real run; WARNING, never promoted to supported
- ascend_ep\ep\04_scripts\dependencies\platform_support.yaml:73: moonep-runtime@Ascend950 is undocumented: prepare it and classify it with a real run; WARNING, never promoted to supported

## A. Dependency table

| Dependency | Operator(s) | Declared version | Actual / pinned version | Commit | Environment | Status |
|---|---|---|---|---|---|---|
| `asc-comm-build-toolchain` | (none) | >=3.20 (cmake) + any C++17 g++ + the CANN ASC-COMM toolchain | not probed (run --runtime) | `—` | `base` | declared (host) |
| `asc-comm-kernels` | (none) | ABI 1 (build id in build/manifest.json) | present in this repository (no checkout) | `—` | `base` | declared (in_repo) |
| `ascendc-toolchain` | (none) | >=8.1.RC1 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `cann-ops-transformer` | `deepep_cann`, `megamoe_cann` | 1.0.0 (tag `v9.2.1`) | pin `8fbf1ffea0` | `8fbf1ffea0cf` | `base` | declared (not installed here) |
| `cann-ops-transformer-legacy` | `mc2_dispatch_cann_v3` | 1.0.0 | pin `68a67e1304` | `68a67e130417` | `mc2_v3_legacy` | declared (not installed here) |
| `cann-toolkit` | (none) | >=9.0.0,<9.3 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `deep-ep` | `deepep_ascend`, `deepep_direct_lueelu`, `deepep_lueelu` | 0.1.0.dev5 | pin `83252a54d2` | `83252a54d236` | `deep_ep_lueelu` | declared (not installed here) |
| `deep-ep-experimental` | `ep_gmm_fused_lueelu`, `megamoe_lueelu` | 0.1.0.dev5 | pin `83252a54d2` | `83252a54d236` | `deep_ep_lueelu` | declared (not installed here) |
| `deepgemm-ascend` | `megamoe_deepgemm_ascend` | 0.1.1 | pin `3a35326271` | `3a35326271b0` | `base` | declared (not installed here) |
| `device-permissions` | (none) | driver-managed | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `fsdp-turbo` | `allgather_fsdpturbo`, `alltoall_fsdpturbo`, `chunkmoe_fsdpturbo`, `domino_fsdpturbo`, `fused_fsdpturbo`, `mc2_fsdpturbo`, `megamoe_fsdpturbo` | 0.1.0 | pin `474a39a4f3` | `474a39a4f367` | `base` | declared (not installed here) |
| `hccl` | (none) | >=8.1.RC1 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `hccl-config` | (none) | toolkit-managed | not probed (run --runtime) | `—` | `base` | declared (host) |
| `hccl-test` | (none) | toolkit-managed | not probed (run --runtime) | `—` | `base` | declared (host) |
| `hcomm` | (none) | >=8.1.RC1 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `jsonschema` | (none) | 4.26.0 | not probed (run --runtime) | `—` | `base` | declared (not installed here) |
| `l0-native-bridges` | (none) | in-repo | present in this repository (no checkout) | `—` | `base` | declared (in_repo) |
| `matplotlib` | (none) | 3.10.9 | not probed (run --runtime) | `—` | `base` | declared (not installed here) |
| `mega-moe` | `megamoe_td` | 0.2.0 | pin `ce559af3f6` | `ce559af3f65a` | `base` | declared (not installed here) |
| `megatron` | `allgather_megatron`, `alltoall_megatron` | 0.20.0 (tag `core_v0.20.0`) | pin `685fb8bd97` | `685fb8bd9701` | `megatron_core` | declared (not installed here) |
| `megatron-mindspeed` | `allgather_overlap_mindspeed`, `hierarchical_alltoallv_mindspeed` | 0.12.1 (tag `core_v0.12.1`) | pin `a845aa7e12` | `a845aa7e12b3` | `mindspeed` | declared (not installed here) |
| `mindspeed` | `allgather_overlap_mindspeed`, `hierarchical_alltoallv_mindspeed` | 0.12.1 (tag `v26.1.0_core_r0.12.1`) | pin `81570f17ee` | `81570f17ee09` | `mindspeed` | declared (not installed here) |
| `moonep-dedup-runtime` | `moonep_server_dedup` | 0.0.1 | pin `d8495c4745` | `d8495c4745ba` | `moonep_dedup` | declared (not installed here) |
| `moonep-runtime` | `moonep_dynamic_planner` | 0.0.1 | pin `b4127baa1b` | `b4127baa1bec` | `moonep_npu` | declared (not installed here) |
| `mpi` | (none) | >=4.1 (Open MPI) or >=3.4 (MPICH/Hydra) | not probed (run --runtime) | `—` | `base` | declared (not installed here) |
| `msprof` | (none) | toolkit-managed | not probed (run --runtime) | `—` | `base` | declared (host) |
| `multinode-env` | (none) | deployment-managed | not probed (run --runtime) | `—` | `base` | declared (host) |
| `npu-driver` | (none) | >=24.1.RC1 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `npu-patch` | `moonep`, `moonep_dynamic_planner` | 0.0.1 | pin `b4127baa1b` | `b4127baa1bec` | `moonep_npu` | declared (not installed here) |
| `npu-patch-dedup` | `moonep_server_dedup` | 0.0.1 | pin `d8495c4745` | `d8495c4745ba` | `moonep_dedup` | declared (not installed here) |
| `npu-smi` | (none) | >=24.1.RC1 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `numpy` | (none) | 2.2.6 | not probed (run --runtime) | `—` | `base` | declared (not installed here) |
| `pandas` | (none) | 2.2.3 | not probed (run --runtime) | `—` | `base` | declared (not installed here) |
| `python` | (none) | >=3.10,<3.13 | this interpreter (3.12.10) | `—` | `base` | declared (host) |
| `pyyaml` | (none) | 6.0.4 | not probed (run --runtime) | `—` | `base` | declared (not installed here) |
| `sgl-kernel-npu-deep-ep` | `deepep_sglang`, `dispatch_ffn_combine_sglang`, `fused_deep_moe_sglang` | 1.0.0+*458e72ca | pin `458e72caf6` | `458e72caf6cd` | `deep_ep_sglang` | declared (not installed here) |
| `shmem` | (none) | 1.8.0 (tag `v1.8.0`) | pin `ed07fa687d` | `ed07fa687d1c` | `base` | declared (not installed here) |
| `torch` | `allgather_fsdpturbo`, `allgather_hccl`, `allgather_overlap_mindspeed`, `alltoall_fsdpturbo`, `alltoallv_gmm_cann`, `chunkmoe_fsdpturbo`, `deepep_ascend`, `deepep_cann`, `deepep_sglang`, `domino_fsdpturbo`, `ep_gmm_fused_lueelu`, `fused_fsdpturbo`, `hierarchical_alltoallv_mindspeed`, `mc2_dispatch_cann`, `mc2_fsdpturbo`, `megamoe_fsdpturbo`, `megamoe_lueelu`, `megamoe_td`, `moonep`, `moonep_dynamic_planner`, `moonep_server_dedup` | 2.10.0 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `torch-npu` | `allgather_megatron`, `alltoall_hccl`, `alltoall_megatron`, `alltoallv_gmm_cann`, `alltoallv_quant_gmm_cann`, `dispatch_ffn_combine_sglang`, `dispatch_ffn_combine_vllm_ascend`, `fused_deep_moe_sglang`, `hierarchical_alltoallv_mindspeed`, `mc2_combine_add_rmsnorm_cann`, `mc2_dispatch_cann`, `mc2_dispatch_cann_v1`, `megamoe_deepgemm_ascend` | 2.10.0.post4 | container-provided; not probed (container) | `—` | `base` | declared (container) |
| `triton-distributed-ascend` | `megamoe_td` | 3.4.0+* | pin `a7b51aa42f` | `a7b51aa42f40` | `base` | declared (not installed here) |
| `vendored-ascendep` | `allgather_fsdpturbo`, `allgather_megatron`, `allgather_overlap_mindspeed`, `alltoall_fsdpturbo`, `alltoall_megatron`, `alltoallv_gmm_cann`, `chunkmoe_fsdpturbo`, `deepep_ascend`, `deepep_cann`, `deepep_direct_lueelu`, `deepep_lueelu`, `deepep_sglang`, `domino_fsdpturbo`, `ep_gmm_fused_lueelu`, `fused_fsdpturbo`, `mc2_dispatch_cann`, `mc2_fsdpturbo`, `megamoe_fsdpturbo`, `megamoe_lueelu`, `megamoe_td`, `moonep` | 24ff84d | pin `24ff84d3ab` | `24ff84d3ab8c` | `base` | declared (vendored) |
| `vllm-ascend` | `dispatch_ffn_combine_vllm_ascend` | 0f63cfa | pin `0f63cfa1a5` | `0f63cfa1a522` | `base` | declared (not installed here) |

## B. Version-conflict table (before / after)

| Conflict class | Before | After | Status |
|---|---|---|---|
| README / docs vs manifest | dependencies/README.md quoted mega-moe 08873a6 and torch 2.6.0; the Megatron operators' READMEs stated no pin at all | every doc statement resolves to a manifest pin (DEP-007) | PASS |
| manifest vs generated catalogue | sources.yaml carried the single Megatron-LM checkout at 0.8.0 | two sources: megatron-lm (685fb8bd, Megatron-LM-0.20.0) and megatron-lm-mindspeed (a845aa7e, Megatron-LM-r0.12.1) (DEP-001) | PASS |
| environment vs manifest | megatron and mindspeed both lived in `base`; map.yaml gave the four operators a per-operator venv with closure base | megatron -> megatron_core (2 operators), megatron-mindspeed + mindspeed -> mindspeed (2 operators); base installs no `megatron` module (DEP-002) | PASS |
| install script / requirement files vs manifest | base.txt and dependencies/README.md pinned torch 2.6.0 in prose while the manifest pinned ==2.10.0 | no install path quotes a version the manifest does not declare (DEP-007) | PASS |
| module name used as distribution | deep_ep was asked for as distribution `deep_ep`; the wheel is `ascend-deepep`, so `importlib.metadata.version` could only lie or raise.  The same module name is installed by the SGLang build in `deep_ep_sglang`. | package.distribution/check.distribution name the real wheel for every python_module dependency, and the two `deep_ep` providers are reciprocal `conflicts` in two environments (DEP-004, DEP-009) | PASS |
| actual vs declared | unknown: nothing compared the interpreter to the manifest | DEP-010 compares installed distributions with the declared pins per interpreter; on this CPU host torch is 2.7.1+cpu against a declared 2.10.0 (WARNING: host fact, the benchmark image is not this box) | SKIP |
| upstream API incompatibility | one Megatron pin had to satisfy the MindSpeed adapter and the pure-Megatron adapter: `megatron` imported whichever revision was installed last, so an API change in either direction was invisible.  The revisions are not interchangeable: the vendor adapters pass `moe_permute_fusion=False` to TransformerConfig, which Megatron Core 0.12.1 defines (transformer_config.py:449) and the older 0.8.0 pairing did not, while the pure-Megatron adapter drives the 0.20 six-step dispatch/combine pipeline (`dispatch_preprocess`/`token_dispatch`/`dispatch_postprocess`) that 0.12.1 does not have, and 0.20.0's pyproject.toml declares requires-python >=3.12 | the families are two dependencies, two environments and two checkouts; an API mismatch is now confined to one family and visible in its pin.  The declared API surface is checked statically always and executed only when a runtime exists (DEP-006); it is NOT executed here (no NPU) -- see the not-verified list | BLOCKED |
| cross-operator (Megatron vs MindSpeed split) | allgather_megatron / alltoall_megatron required Megatron 0.8.0 because the MindSpeed operators did | allgather_megatron / alltoall_megatron -> Megatron Core 0.20.0 (megatron_core); allgather_overlap_mindspeed / hierarchical_alltoallv_mindspeed -> Megatron Core 0.12.1 (mindspeed) | PASS |

### The Megatron / MindSpeed split

| environment | operators | members | checkout | pin |
|---|---|---|---|---|
| `megatron_core` | `allgather_megatron`, `alltoall_megatron` | `megatron` | Megatron-LM-0.20.0 | core_v0.20.0 = 685fb8bd970185e9ac3283fe32a5d6667bf4b268 |
| `mindspeed` | `allgather_overlap_mindspeed`, `hierarchical_alltoallv_mindspeed` | `mindspeed`, `megatron-mindspeed` | MindSpeed, Megatron-LM-r0.12.1 | mindspeed 81570f17ee091e783fa68428c04fa536da122dc1 + Megatron core_v0.12.1 = a845aa7e12b3a117e24c2352b9e3e60bad2e3a17 |

## C. Fix log

| Before | After | Reason | Compatibility verification | Affected operator | Commit |
|---|---|---|---|---|---|
| megatron = baf94af3 (Megatron Core 0.8.0, environment base) | megatron = core_v0.20.0 / 685fb8bd (Megatron Core 0.20.0, environment megatron_core) | one pin served two families: the pure-Megatron operators must run Megatron Core 0.20.0, while the MindSpeed operators need the Megatron revision their Adapters are built against.  The pure pin keeps 0.20.0; the MindSpeed revision gets its own id below. | megatron/core/package_info.py at 685fb8bd declares VERSION (0, 20, 0); `git ls-remote --tags` resolves refs/tags/core_v0.20.0 to it | `allgather_megatron`, `alltoall_megatron` | `685fb8bd` |
| (no such dependency; megatron 0.8.0 was shared with the pure-Megatron operators) | megatron-mindspeed = core_v0.12.1 / a845aa7e (Megatron Core 0.12.1, environment mindspeed) | MindSpeed v26.1.0_core_r0.12.1 is built against Megatron Core 0.12.1, and the vendor adapters pass `moe_permute_fusion=False`, a field 0.8.0 does not define; the revision needs its own id so it can be required and verified separately | megatron/core/package_info.py at a845aa7e declares VERSION (0, 12, 1); refs/tags/core_v0.12.1 resolves to a845aa7e | `allgather_overlap_mindspeed`, `hierarchical_alltoallv_mindspeed` | `a845aa7e` |
| mindspeed = 3f2fb370 (commit on the core_r0.8.0 branch, environment base) | mindspeed = 81570f17 (release tag v26.1.0_core_r0.12.1, environment mindspeed) | the MindSpeed family moved to its release pair: the tag is a verifiable release, the branch commit was a moving master.  The environment split is unchanged. | `git ls-remote --tags https://gitcode.com/Ascend/MindSpeed` resolves v26.1.0_core_r0.12.1 to 81570f17ee091e783fa68428c04fa536da122dc1 | `allgather_overlap_mindspeed`, `hierarchical_alltoallv_mindspeed` | `81570f17` |
| map.yaml: *_megatron and *_mindspeed -> operator_<id> venv, closure base | map.yaml: *_megatron -> megatron_core (2 operators); *_mindspeed -> mindspeed (2) | the closure must install the family's Megatron revision, and the two families cannot share an interpreter | tests/dependencies/test_operator_environment_isolation.py; test_dependency_environments.py; scripts/dependency_audit.py check a/b/d | `allgather_megatron`, `alltoall_megatron`, `allgather_overlap_mindspeed`, `hierarchical_alltoallv_mindspeed` | `n/a (map.yaml)` |
| dependencies/README.md + platform_support.yaml: mega-moe = 08873a62 | mega-moe = ce559af3 (both files) | documentation drift: the manifest moved to ce559af3 (the commit ascendep names) and the two derived files were left behind | manifest notes cite ascendep/ep/README.md; audit check i now compares the table fields | `megamoe_td` | `ce559af3` |
| install-path text: torch 2.6.0 / torch_npu 2.6.0.post3 | no version quoted in the prose; the manifest pins ==2.10.0 / ==2.10.0.post4 | the container moved to 2.10.0/2.10.0.post4 and the duplicated prose was stale | no version change; audit check g plus tests/dependencies/test_manifest_consistency.py | — | `n/a (documentation)` |

## D. Cannot verify on this host (not verified here)

Nothing below is marked as passing: it was **not runnable** here.

- **NPU execution** — this host has no Ascend device (`torch.npu` is unavailable and there is no /dev/davinci*), so no operator was executed and no latency, correctness or overlap result exists. NOT a pass.
- **torch_npu / CANN** — torch_npu is not importable and no CANN toolkit is installed, so the declared torch_npu 2.10.0.post4 / CANN pairing was never resolved on this host. The audit reports the declared pin only.
- **isolated venv installations** — no `megatron_core` / `mindspeed` venv was created (`python scripts/env_manager.py --create` refuses without a usable NPU stack), so `pip install -e .` of the pinned Megatron 0.20.0 / 0.12.1 checkouts and of MindSpeed was not run. The pins are verified against `git ls-remote` and the checkout's own `package_info.py`, not by import.
- **Megatron API compatibility** — the 0.20.0 adapters were not compiled or run against Megatron Core 0.20.0 here; the split is justified by the declared pin and the operator's own recorded pairing, not by a new upstream-API test.
- **container image** — the benchmark image (liurong_vllm) is not available on this host; this CPU interpreter has torch 2.7.1+cpu, numpy 2.5.4, PyYAML 6.0.3, jsonschema 4.26.0 and matplotlib 3.11.2 (no pandas), so `--runtime` compares a dev box, not the benchmark stack (declared: torch 2.10.0, numpy 2.2.6, PyYAML 6.0.4, jsonschema 4.26.0, matplotlib 3.10.9). The differences are reported, not fixed: the audit cannot turn a host into the image.

## E. Runtime matrix (per environment)

No runtime probe ran (`--runtime` / `--runtime-all`): every runtime check is **BLOCKED**, not PASS.

## F. Not verified here

Every BLOCKED/SKIPPED item that this report is **not** claiming as verified:

- **DEP-005 module path (runtime)** (BLOCKED) — module origins were not inspected: --runtime / --runtime-all is required -- runtime-only check: an unexecuted probe is never PASS; fix: python scripts/dependency_audit.py --check --runtime-all
- **DEP-006 API compatibility** (BLOCKED) — API compatibility not executed for 1 declaration(s); 8 declared API item(s), 0 probe(s) executed, 1 blocked, 0 problem(s) -- runtime API compatibility was not executed: --runtime / --runtime-all is required (BLOCKED, never PASS); ascend_ep\ep\04_scripts\dependencies\manifest.yaml:1935: sgl-kernel-npu-deep-ep in 'deep_ep_sglang': environment was not probed; API unverified (BLOCKED)
- **DEP-010 runtime stack** (SKIP) — not requested; pass --runtime to compare the current interpreter
- **NPU execution** (NOT VERIFIED) — this host has no Ascend device (`torch.npu` is unavailable and there is no /dev/davinci*), so no operator was executed and no latency, correctness or overlap result exists. NOT a pass.
- **torch_npu / CANN** (NOT VERIFIED) — torch_npu is not importable and no CANN toolkit is installed, so the declared torch_npu 2.10.0.post4 / CANN pairing was never resolved on this host. The audit reports the declared pin only.
- **isolated venv installations** (NOT VERIFIED) — no `megatron_core` / `mindspeed` venv was created (`python scripts/env_manager.py --create` refuses without a usable NPU stack), so `pip install -e .` of the pinned Megatron 0.20.0 / 0.12.1 checkouts and of MindSpeed was not run. The pins are verified against `git ls-remote` and the checkout's own `package_info.py`, not by import.
- **Megatron API compatibility** (NOT VERIFIED) — the 0.20.0 adapters were not compiled or run against Megatron Core 0.20.0 here; the split is justified by the declared pin and the operator's own recorded pairing, not by a new upstream-API test.
- **container image** (NOT VERIFIED) — the benchmark image (liurong_vllm) is not available on this host; this CPU interpreter has torch 2.7.1+cpu, numpy 2.5.4, PyYAML 6.0.3, jsonschema 4.26.0 and matplotlib 3.11.2 (no pandas), so `--runtime` compares a dev box, not the benchmark stack (declared: torch 2.10.0, numpy 2.2.6, PyYAML 6.0.4, jsonschema 4.26.0, matplotlib 3.10.9). The differences are reported, not fixed: the audit cannot turn a host into the image.
