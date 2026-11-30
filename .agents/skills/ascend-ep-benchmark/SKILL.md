---
name: ascend-ep-benchmark
description: Run and analyze Ascend EP benchmarks, including dependency preparation, L0-L4 execution, NPU smoke tests, performance comparison and report generation.
---

# Ascend EP benchmark: autonomous benchmark agent

This skill turns one instruction into a complete, auditable Ascend EP benchmark workflow:

> 在 Ascend 950 上运行完整 EP Benchmark，EP8、EP16、EP32、EP64、EP128，覆盖 L0-L4 和所有算子。
> 如果缺少依赖，尝试安装；如果需要编译 Kernel，尝试编译。完成后进行性能分析和
> Profiling，生成完整报告。

The user never edits a YAML file and never needs to know which phase runs which command.
You interpret the request, hand it to the workflow orchestrator, and report the result.

**Hard rule: this file does not implement a benchmark.** Every phase calls an existing
command (`run_benchmark.py`, `scripts/npu_smoke.py`, `scripts/doctor.py`,
`scripts/install_deps.sh`, `kernels/asc_comm/build.sh`). Never re-implement the scheduler,
the runner, the timer or the case catalog to make the workflow simpler.

## 0. Where everything lives

This skill sits at the repository root; the executable benchmark lives one directory down.
**Every command in this file runs with the working directory set to the scripts root:**

```sh
cd <repository>/ascend_ep/ep/04_scripts
```

| What | Path (from the repository root) |
|---|---|
| this skill | `.agents/skills/ascend-ep-benchmark/SKILL.md` |
| scripts root (working directory for every command below) | `ascend_ep/ep/04_scripts/` |
| benchmark plan (EP sizes, levels, suites) | `ascend_ep/ep/04_scripts/configs/benchmark_plan.yaml` |
| per-EP environment | `ascend_ep/ep/04_scripts/configs/ep{8,16,32,64,128}_bf16.yaml` |
| case catalog (L0-L4, the single definition) | `ascend_ep/ep/04_scripts/common/case_spec.py` |
| operator registry (capabilities, constraints) | `ascend_ep/ep/04_scripts/operators/registry.yaml` |
| per-operator smoke profiles | `ascend_ep/ep/04_scripts/operators/smoke_profiles.yaml` |
| operator matrix (generated) | `ascend_ep/ep/04_scripts/operators/README.md` |
| dependency manifest (single authority) | `ascend_ep/ep/04_scripts/dependencies/manifest.yaml` |
| generated source catalogue | `ascend_ep/third_party/sources.yaml` |
| third-party checkouts / offline payload | `ascend_ep/third_party/` |
| raw results | `ascend_ep/ep/05_results/raw/<run-id>/` |
| workflow state | `ascend_ep/ep/05_results/workflows/<workflow-id>/` |
| reports | `<run-dir>/reports/`, plus `ascend_ep/reports/` |
| policy documents this skill applies | `ascend_ep/ep/04_scripts/references/*.md` |

Every command below uses a path that is relative to the scripts root, so the table above is
the only mapping you need. When you report a path to the user, report the repository-relative
path from this table so the link resolves.

## 1. When this skill applies

Trigger on any request to run, benchmark, test, measure, profile, compare, resume, analyze
or report an Ascend EP / MoE / dispatch / combine / GMM / AllToAll benchmark. Also trigger
on requests that only ask about feasibility ("can this machine run EP64?"), coverage,
dependencies or timing estimates.

Typical triggers:

| The user asks (any wording, Chinese or English) | What you do |
|---|---|
| 运行 Ascend EP Benchmark / run an Ascend EP benchmark | §6 execution, or full orchestrator (§4) |
| 运行所有 EP 算子的测试 / run every EP operator | NPU Smoke Stage 2 for all operators (§7) |
| 执行 EP8、EP64、EP128 Benchmark | plan with `--ep-size 8,64,128` (§5) |
| 运行 L0-L4 测试 / run L0-L4 | plan with `--levels L0,L1,L2,L3,L4` (§5) |
| 执行 NPU Smoke / smoke test | `scripts/npu_smoke.py run` (§7) |
| 安装和检查 Benchmark 依赖 / install and check dependencies | §3 dependency preparation |
| 分析 Benchmark 测试结果 / analyze results | `run_benchmark.py analyze` (§8) |
| 对比不同 EP 算子和通信后端 / compare operators and backends | comparability-gated comparison (§8) |
| 生成 Benchmark 报告 / generate a report | `run_benchmark.py report` (§9) |
| 检查环境 / can this machine run it | doctor + dependencies + capability only (§3) |

Do **not** trigger for a code change to the benchmark itself.

## 2. Rules this skill must never break

1. **No full run before dependency preparation is finished.** A missing dependency is
   resolved (or recorded as a blocker) before a single measurement starts.
2. **No CPU number may be presented as NPU performance.** `framework` mode is for
   self-checks only (§3); a formal run is `npu_only`.
3. **`not_implemented` is never a pass.** It is a recorded outcome with a reason.
4. **`unsupported` / `blocked_topology` are never silently deleted.** See
   [references/execution_policy.md](../../../ascend_ep/ep/04_scripts/references/execution_policy.md).
5. **Historical benchmark data is never passed off as this run's data.** A result is
   evidence for the commit, SoC, CANN version and dependency commits it recorded.
6. **Record the real device model, CANN version, dependency commits and the configuration**
   in every result and report.
7. **A case the device does not support keeps its status and its reason**; it is not
   dropped from the manifest.
8. **A run ends with a report**, not with a terminal log.
9. **When the user asked for one operator or one level, do not run the whole matrix.**
10. **When the user asked for a full run, expand every requested EP size**, not just the
    one that happens to fit this host.

Never, under any permission: install or upgrade the driver / firmware / CANN / device
nodes, change system network configuration, delete an existing build artifact or a pinned
source cache, delete historical results, kill another user's process, edit the plan file to
hide a failure, or switch CANN/PyTorch versions. A full-benchmark request is not a
system-administration permission.

## 3. Formal tests run on NPU only (no CPU fallback)

Two execution modes exist and they are **not** interchangeable backends
(`common/execution_mode.py`):

| mode | who may use it | counts as operator evidence |
|---|---|---|
| `npu_only` (default) | every formal Smoke and Benchmark run | only a real `device: npu` pass |
| `framework` | framework self-checks: import, config parsing, planner expansion, constraint filtering, reporting | never |

The mode is `npu_only` unless `--execution-mode framework` (or `EP_EXECUTION_MODE`) is
passed explicitly. In `npu_only` a CPU configuration is refused *before* the scheduler
expands it, so no CPU result can be reported as operator coverage.

Never, while a formal run is in progress:

* substitute CPU for NPU, or Gloo for HCCL, in a formal communication test;
* skip a case because an NPU kernel is missing — record `dependency_missing` instead;
* mark a mock or CPU number as an operator pass;
* decide "the operator works" from a Python import alone.

If the NPU gate fails, the affected tasks are blocked with a recorded reason and everything
else still runs. A blocked task is never a pass.

## 4. Which command owns which stage

| stage | command |
|---|---|
| environment gates, dependencies, kernel build | `python scripts/doctor.py`, `scripts/install_deps.sh`, `kernels/asc_comm/build.sh` |
| third-party sources (online prepare / offline verify) | `python scripts/fetch_third_party.py --check` / `--fetch` |
| source catalogue consistency (manifest → catalogue) | `python scripts/source_catalog.py --check` |
| dependency consistency (manifest ↔ environments ↔ registry ↔ docs) | `python scripts/dependency_audit.py --check [--runtime]` |
| the exact install plan, including offline | `python scripts/dependency_plan.py --profile all [--offline]` |
| per-operator dependency readiness | `python scripts/dependency_report.py` |
| isolated environments | `python scripts/env_manager.py --base-check` / `--check` / `--create` |
| native build | `python scripts/native_build.py --list` / `--run` / `--verify` |
| **NPU Smoke (L0 gate + one real run per operator)** | `python scripts/npu_smoke.py` |
| planning / full benchmark / profiling / analysis / report | `python run_benchmark.py …` |
| end-to-end orchestration of the above | `python scripts/benchmark_workflow.py` |
| regenerate the operator matrix | `python scripts/docgen.py` |

## 5. Dependency preparation pipeline

```
detect host SoC + CANN -> load 36 operators -> drop the operators whose own
constraints.hardware excludes the SoC -> resolve the closure of the rest
-> verify third_party checkouts -> CANN/HCCL/HCOMM probe -> TUNA python plan ->
isolated environments -> source installs -> native build -> doctor -> Stage 1 L0
-> Stage 2 operator smoke -> benchmark -> report
```

| step | command | states it may report |
|---|---|---|
| sources | `fetch_third_party.py --check` | `FOUND` / `MISSING` / `COMMIT_MISMATCH` / `UNPINNED` / `STALE_CATALOG` |
| environments | `env_manager.py --create` | `PRESENT` / `ABSENT` / `BROKEN`; refuses to build on an unusable NPU stack |
| native build | `native_build.py --run` | `BUILT` / `BUILT_HOST_ONLY` / `BUILD_FAILED` / `BLOCKED_DEPENDENCY` |
| dependencies | `npu_smoke.py deps` | `READY` / `MISSING` / `VERSION_MISMATCH` / `BUILD_FAILED` / `SOURCE_UNAVAILABLE` / `UNDOCUMENTED_ON_SOC` / `UNSUPPORTED_PLATFORM` |

Rules that keep the pipeline honest:

* **`dependencies/manifest.yaml` is the only place a dependency version, commit, URL or
  checkout directory is defined.** `third_party/sources.yaml` is generated from it by
  `scripts/source_catalog.py` and never edited by hand; `--check` reports `STALE_CATALOG`
  when the two disagree.
* **One source cache.** `fetch_third_party.py` downloads into `ascend_ep/third_party/`, and
  `dependency_plan.py` / `install_deps.sh --offline` read from that same directory
  (`--source-cache` / `$EP_SOURCE_CACHE` override it). A tree prepared on a networked
  machine is directly usable as the offline payload:

  ```
  networked machine:  fetch_third_party.py --fetch
          -> ascend_ep/third_party/                     (copy to the target host)
  offline NPU host:   install_deps.sh --offline
          -> dependency_plan.py --offline -> doctor -> benchmark
  ```

* a checkout is verified by **full commit id**, never by "the clone succeeded"; a
  `release_tag` pin is resolved to a commit and then compared;
* **one commit per checkout directory.** `moonep-runtime` (`MoonEP_dev_npu`, commit
  `b4127baa…`) and `moonep-dedup-runtime` (`MoonEP_dev_server_dedup`, commit
  `d8495c47…`) install the same module name, so they need both separate
  **directories** and separate **environments** — otherwise an editable install points at
  whichever checkout ran last;
* `--offline` never touches GitHub or GitCode. A cache that lacks the pinned checkout is a
  blocker that names the dependency and the expected commit, not a reason to clone;
* `BUILT_HOST_ONLY` exists because `kernels/asc_comm` links a host library even when
  `aiv/write_nbi/kernel.cpp` / `ccu/dsl/kernel.cpp` are absent — a host link is not a
  device kernel;
* a similarly named PyPI project is never a substitute; `dependencies/distributions.yaml`
  records the traps (megatron / megatron-core, megatron-mindspeed, mindspeed, deep-ep,
  deep-gemm) and `common/distributions.py::check_module_origin` verifies the imported module
  actually lives in the pinned checkout. The two Megatron rows are the same module at two
  commits, so "the import worked" says nothing about which revision ran;
* torch and torch_npu come from the container and are never installed or downgraded;
* HCCL and HCOMM come from CANN: not third-party sources, never reinstalled here;
* Python packages default to the TUNA mirror
  (`https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple`); a wheelhouse takes precedence
  when present (`--no-index --find-links`);
* **CANN, HCCL, HCOMM and torch_npu are verified, never overwritten.** They are declared
  `host_provided` in the manifest and the doctor only reads their versions;
* **SHMEM is tag-mapped, not guessed.** The manifest's `shmem_compatibility` maps a CANN
  release to the SHMEM release tag and that tag to its commit (v1.8.0 =
  `ed07fa68…`, requires CANN ≥ 8.3.RC1). A CANN version with no mapped tag is a recorded
  blocker; the installer never falls back to the newest tag.

### 5.1 Two modes: online preparation and offline verification

The A5 host has no route to GitHub or GitCode; a workstation does. Every dependency
question therefore has two answers, and the skill must know which one it is answering.

| mode | where | what may run | what must not |
|---|---|---|---|
| **Online preparation** | workstation | `fetch_third_party.py --fetch` (pins + submodules), wheelhouse download, native builds, `audit_third_party.py` | editing a pin without validation |
| **Offline verification** | A5 | `fetch_third_party.py --check`, `install_deps.sh --offline`, smoke, benchmark | `git pull`, branch switching, any online `pip install` |

* `--fetch` checks out the pinned commit **and every submodule** (`third-party/shmem`,
  `third-party/catlass` for DeepEP). `--check` re-proves the parent commit *and* each
  submodule commit; a missing submodule is `SUBMODULE_MISSING`, a wrong one is
  `SUBMODULE_MISMATCH`, and neither is a pass.
* `third_party/sources.yaml` is generated (`scripts/source_catalog.py --write`); a hand edit
  is detected as `STALE_CATALOG` and the installer refuses before it changes anything.
* an isolated environment is seeded with the pinned build tools in
  `dependencies/python/bootstrap.txt` (setuptools / wheel / packaging) **before** any
  `--no-build-isolation` install; a bare `venv` has pip only.
* a build entry comes from the checkout, not from habit: DeepEP has no `build.sh` at its
  pinned commit (its `setup.py`/`pyproject.toml` drive CMake), and `cann/ops-transformer`
  builds through `build.sh --opapi` + `pip install ./torch_extension`, because its root has
  no `setup.py`.

### 5.2 Upstream audit: candidates, never automatic upgrades

`python scripts/audit_third_party.py [--deep] [--write-candidates]` runs on a networked
machine and answers "where does each pin stand", writing
`reports/dependency_audit.{md,json}` and, with `--write-candidates`,
`third_party/dependency_upgrade_candidates.yaml`.

* branch head and release tag are compared **separately**; a release pin is not "behind"
  because the branch moved on;
* `--deep` adds ahead/behind, commit dates and "does the pinned commit still exist" (a
  deleted pin is `PIN_MISSING`, i.e. a broken baseline, not merely an old one);
* an unreachable upstream is `UNKNOWN` with the reason, never a guess;
* a candidate is evidence, not a baseline: `decision: pending` until build, runtime and
  benchmark validation pass. The audit never edits the manifest or the catalogue.

### 5.3 Operator-level environments

`dependencies/environments/map.yaml` is schema_version 2: it names, per operator, the
environment that runs it and the dependency *closure* installed into it.

```yaml
operators:
  deepep_lueelu:
    environment: operator_deepep_lueelu   # this operator's own venv
    closure: deep_ep_lueelu               # the family whose packages land in it
  allgather_megatron:
    environment: megatron_core            # a validated family venv, not a per-operator one
    closure: megatron_core
```

The validated *family* environments are the only shared ones, and each exists because two
families install the same module name:

| environment | operators | what it pins |
|---|---|---|
| `deep_ep_lueelu` | `deepep_ascend`, `deepep_cann`, `deepep_direct_lueelu`, `deepep_lueelu`, `deepep_sglang`, `ep_gmm_fused_lueelu`, `megamoe_lueelu` | `deep_ep` @83252a5 (distribution `ascend-deepep`) |
| `deep_ep_sglang` | `dispatch_ffn_combine_sglang`, `fused_deep_moe_sglang` | `deep_ep` @458e72ca from sgl-kernel-npu (`python/deep_ep`; wheel version dynamic) |
| `moonep_npu` | `moonep`, `moonep_dynamic_planner` | `moonep` + `npu_patch` @b4127ba |
| `moonep_dedup` | `moonep_server_dedup` | `moonep` + `npu_patch` @d8495c4 |
| `megatron_core` | `allgather_megatron`, `alltoall_megatron` | `megatron` = Megatron Core 0.20.0 (`core_v0.20.0` @685fb8bd) |
| `mindspeed` | `allgather_overlap_mindspeed`, `hierarchical_alltoallv_mindspeed` | `mindspeed` @81570f17 (`v26.1.0_core_r0.12.1`) + `megatron-mindspeed` = Megatron Core 0.12.1 (`core_v0.12.1` @a845aa7e) |

* every other operator materialises `operator_default`: its own venv, created with
  `--system-site-packages`, so the container's torch / torch_npu / CANN stack is visible
  without being reinstalled. `closure` keeps isolation cheap: an operator whose closure is
  `base` installs nothing on top of the inherited stack;
* **a full benchmark groups operators by environment and runs each group in that group's
  interpreter.** Never assume one shared Python environment: `megatron` at 0.12.1 and at
  0.20.0 cannot both be importable, and a run that installs one over the other silently
  measures a different revision. `scripts/dependency_report.py` prints the grouping;
* the declared environment has to agree with the manifest's `environment` for every
  dependency it names and with `operators/registry.yaml`'s
  `implementation.dependencies.environment`; `python scripts/dependency_audit.py --check`
  is the cross-check, and it also verifies the registry's `lock_reference` against the
  manifest's `required_by` in both directions;
* the build tools in `dependencies/python/bootstrap.txt` are re-checked for an *existing*
  venv too, so a venv created before the file existed is repaired instead of reused broken;
* the runner asks `common/operator_environments.py` for the interpreter; an isolated
  environment that does not exist is a **blocker** (`environment ... has no interpreter`),
  never a silent run in the base interpreter;
* **a failed run prints the environment it actually used** — environment name, interpreter
  path, and the pinned commit/distribution version of every dependency in the closure
  (`python scripts/dependency_audit.py --runtime --json`). A traceback without that
  attribution is not a result: the first question is always "which Megatron/DeepEP/MoonEP
  revision produced this?";
* commands that take an operator:

```sh
python scripts/env_manager.py --create --operator deepep_lueelu
python scripts/dependency_plan.py --operator deepep_lueelu --dry-run
python scripts/doctor.py --operator deepep_lueelu
```

### 5.4 Version policy: the manifest is the only authority, and nothing upgrades itself

`dependencies/manifest.yaml` is the single place a dependency version, commit, release tag,
checkout directory, environment or install recipe is defined. Everything else is derived or
verified:

* `third_party/sources.yaml` is generated (`scripts/source_catalog.py --write`);
  `--check` reports `STALE_CATALOG` and the installer refuses before it changes anything;
* an environment file names *what* a venv installs, never a numeric version; a requirement
  file pins only what the manifest also declares (`dependencies/python/*.txt` is checked
  against the catalog by `tests/dependencies/test_manifest_consistency.py`);
* a pin is proven by **commit** (`git rev-parse HEAD` == the full 40-hex object id) and,
  for a `release_tag` pin, by `refs/tags/<tag>^{commit}` (never the tag object, never "the
  clone succeeded"). A distribution is proven by `importlib.metadata.version(<name>)`
  against the manifest's `distribution_version` — an import that happens to succeed is not
  evidence of the pinned release;
* **no automatic upgrades.** `scripts/audit_third_party.py` may write
  `third_party/dependency_upgrade_candidates.yaml`, but a candidate is evidence with
  `decision: pending`, never a new baseline. Moving a pin needs build + run + benchmark
  evidence and a recorded reason; a newer tag is not a documentation fix;
* **`scripts/dependency_audit.py` is the consistency gate**: `--check` exits non-zero when
  the manifest, `environments/map.yaml`, the operator registry, the generated catalogue or
  a README/doc pin disagree, and `--runtime` adds the installed-vs-declared comparison for
  the current interpreter (a module that is not importable is a WARNING, never a pass);
* the A5 host cannot reach github.com, so every source on the install path is a GitCode URL:
  `DeepEP`, `DeepGEMM-Ascend`, `Megatron-LM` and `vllm-ascend` come from the user's mirrors
  (`gitcode.com/Ronald1995/...`), everything else from its upstream GitCode project.
  `scripts/audit_third_party.py` reports a pin upstream no longer has; a submodule whose
  `.gitmodules` still points at github.com is listed in
  `tests/dependencies/test_gitcode_sources.py` as an explicit, reviewed exception and has to
  be staged as a separate mirror before an offline build.
  One whole checkout is such an exception: `sgl-kernel-npu` (the SGLang DeepEP source) has no
  GitCode mirror -- both candidate GitCode URLs answer 403/not found -- so its verified
  upstream GitHub commit `458e72ca` is the pin, recorded in the same reviewed exception list.
  An offline A5 host must stage that checkout from a mirror; the audit reports it as a
  documentation-known GitHub source, never as a silent fallback.

## 6. Test plan generation

```sh
# the whole documented matrix: EP8/16/32/64/128, L0-L4, all suites, profile full
python run_benchmark.py plan --plan configs/benchmark_plan.yaml --run-id <id>

# narrow one dimension only
python run_benchmark.py plan --plan configs/benchmark_plan.yaml \
    --ep-size 8,64 --levels L1,L2 --operators alltoall_hccl,deepep_ascend --run-id <id>

# what the planner would expand, without writing a manifest
python run_benchmark.py capabilities --plan configs/benchmark_plan.yaml --json
```

How a plan is built (`common/plan.py` → `common/scheduler.py::make_plan`):

1. read the benchmark plan (`configs/benchmark_plan.yaml`) and the per-EP environment
   (`configs/ep<N>_bf16.yaml`);
2. expand the suites into the canonical case catalog (`common/case_spec.py`);
3. resolve the operator for each case from `operators/registry.yaml`;
4. expand L0 as `EP size × L0 case × parameter variant` and L1-L4 as
   `EP size × case × operator × parameter variant`;
5. attach a verdict to every point: `not_run`, `unsupported`, `not_implemented`,
   `blocked_topology`, `not_applicable`, or a structural/policy reason.

The SoC that the plan was generated for is carried in `hardware.soc` and drives the
capability verdict (`common/registry.py::capabilities_for`): an adapter may declare
`capabilities_by_hardware`, so `mc2_dispatch_cann_v3` schedules a dispatch case on Ascend
950DT but reports combine / MoE-forward cases as `unsupported` there, **at planning time**.

Rules for scope:

* **Defaults come from the plan**, not from this document. EP sizes, levels and suites are
  read from `configs/benchmark_plan.yaml` (EP8/16/32/64/128, L0-L4, all suites,
  `profile: full`) unless the user names others.
* An explicit value overrides **only its own dimension**. "EP64, L1-L2" narrows the EP size
  and the level; it does not drop suites, operators or cases.
* **Every EP size produces a complete case matrix.** A case an operator cannot run at
  EP64 stays in the plan as `unsupported` with a reason. Never delete the task and never
  count a planned task as tested.
* The five counts are reported separately: Planned / Executable / Passed / Failed /
  Unsupported (+ `not_implemented`, `blocked_topology`, `blocked_dependency`,
  `blocked_hardware`). Planning coverage is not execution coverage.
* Ask the user **only** for what cannot be derived: multi-node placement, the real physical
  topology (a rank→server map for server dedup), an unreadable SoC, or a permission you do
  not have (sudo, network).
* Never ask the user to repeat what the plan already declares.

Details, including the precedence between trigger words: [references/request_interpretation.md](../../../ascend_ep/ep/04_scripts/references/request_interpretation.md).

## 7. Test execution

```sh
# Full Benchmark: plan -> run -> profile -> analyze -> report
python run_benchmark.py run    --plan configs/benchmark_plan.yaml --run-id <id>
python run_benchmark.py resume --run-id <id>          # continue the same run, never a second one
python run_benchmark.py profile --run-id <id>
python run_benchmark.py analyze --run-id <id>
python run_benchmark.py report  --run-id <id>

# one operator / one level / one EP size
python run_benchmark.py run --plan configs/benchmark_plan.yaml \
    --operators deepep_ascend --levels L1,L3 --ep-size 8,64 --run-id <id>
```

Supported selections: **L0-L4 full**, **one operator**, **one level**, **one or several EP
sizes**, **one case**, **one suite**, and `--execution-profile smoke|core|full|exhaustive`.
The complete matrix is EP8, EP16, EP32, EP64, EP128.

A task has six terminal outcomes and three blocked ones, and they are not
interchangeable — `common/status_map.py` maps them to the delivery buckets:
`PASSED` · `FAILED` · `BLOCKED_DEPENDENCY` · `BLOCKED_HARDWARE` · `BLOCKED_PLATFORM` ·
`BLOCKED_ENVIRONMENT` · `BLOCKED_TOPOLOGY` · `BUILD_FAILED` · `SKIPPED_BY_USER`.
An EP size larger than the host's card count is `BLOCKED_HARDWARE`, never a CPU run and
never a plain failure. A retryable status (`runtime_failed`, `timeout`, `oom`, …) is retried
by `resume`; `correctness_failed` is not retried blindly.

### NPU Smoke: the command and what it must prove

```sh
# 1. expand the profiles; touches no device, safe on any host
python scripts/npu_smoke.py plan

# 2. the real smoke: Stage 1 L0 gate + Stage 2 one declared case per operator
python scripts/npu_smoke.py run --output 05_results/smoke --run-id smoke-ep8

# narrow without changing the policy
python scripts/npu_smoke.py run --output 05_results/smoke --run-id smoke-comm \
    --stage operators --operators alltoall_hccl,moonep --direction forward

# gate only: build the plan, apply the NPU/hardware preflight, create no run
python scripts/npu_smoke.py run --output 05_results/smoke --run-id gate --dry-run

# continue an interrupted run: results already on disk are reused, only tasks that
# are not terminal are retried, and a "too few cards" verdict is re-evaluated
python scripts/npu_smoke.py run --output 05_results/smoke --run-id smoke-ep8 --resume

# the Full Benchmark gate: only operators the smoke actually passed
python run_benchmark.py run --plan configs/benchmark_plan.yaml --ep-size 8 \
    --operators "$(python scripts/npu_smoke.py gate --report 05_results/smoke/smoke-ep8/smoke_report.json)"
```

A run directory is created once. A second `run` into the same `--run-id` is refused
unless `--resume` is passed, and `--resume` refuses a stored plan that differs from the
current request instead of silently mixing two plans. `gate` is operator-level by design: a
run where some adapters are blocked by a missing package still lets the passed ones proceed
to measurement; `--strict` additionally requires the smoke run's own conclusion to be `PASS`.

Exit codes: `0` complete coverage, `1` ran but coverage incomplete or something failed,
`2` invalid request/profile table (nothing executed).

Artifacts, under `<output>/<run-id>/`:

```
smoke_report.json   machine-readable report (environment, hardware, stage1, operators, coverage, gaps)
smoke_report.md     the same, for a human
manifest.json       standard manifest: every task the run planned
metrics.json        per task, including correctness and latency of the points that ran
logs/<task>/…       per-attempt worker logs
```

Stage 1 **environment smoke** exercises the L0 families a host must be able to run — P2P,
collectives, GMM, SwiGLU, communication/compute overlap, plus memory and native transport as
reported-but-optional families. It is cheap by construction
(`configs/smoke_environment.yaml`: one value per swept dimension) and it is what gives L0
real coverage; no operator profile repeats it.

Stage 2 **operator smoke** runs each profile's forward case, plus the backward case when the
adapter declares `moe_backward`. A profile passes only when **every** task it expanded to
passed on the NPU.

The report must state three coverages separately, because they can disagree:

| coverage | means |
|---|---|
| operator | operators whose main path really executed and passed on the NPU |
| level | L0-L4, each backed by a real passed result (L0 from Stage 1) |
| execution path | every path in `required_paths` (backend, compute, direction, routing, dedup, precision) backed by a passed profile |

A required path nobody covers, a level with no passed result, and an operator with no profile
are all reported as `COVERAGE_GAP`. Overall `PASS` requires all three coverages complete and
no gaps — "every operator passed" and "every required path was exercised" are different
claims and the report keeps them apart.

### Per-operator smoke profiles

A smoke run does **not** use "the first case the planner marked runnable" — that can pick a
case that is not an adapter's main path. Every operator declares its own profile in
`operators/smoke_profiles.yaml`:

```yaml
alltoall_hccl:
  family: hccl
  level: L1
  case: COMM-001
```

The table is validated against `operators/registry.yaml` and the case catalog by
`common/smoke_profile.py` before anything runs, and the run is refused when:

* an operator has no profile;
* the case's `requires` capabilities are not declared by the adapter on this SoC;
* the level does not match the case;
* the profile's declared topology cannot satisfy the case (`blocked_topology`);
* the planner cannot turn the profile into an executable task (a profile is a promise that
  the point runs, so a declaration the planner rejects is a defect in the table).

Whether a backward pass is required is derived from the adapter's own capabilities: an
adapter that declares `moe_backward` must run `MOE-002` as well, and a profile cannot opt
out silently.

**Server dedup topology is declared, never invented.** A `dedup.mode: server` case needs an
explicit rank→server map whose 8-rank blocks are contiguous and whose server count equals
`EP size / 8`. `common/topology.py::server_map` validates it, and the adapter re-checks at
run time that each 8-rank group is really one physical host. When the map is absent or
illegal the tasks are `blocked_topology` with a reason. The declared EP8 profile is a
single eight-card board; **cross-server dedup (EP16, two boards) is a separate scenario and
must not be claimed as verified on a single-board host.**

## 8. Result analysis

```sh
python run_benchmark.py analyze --run-id <id> [--compare-run <other-run-id>]
```

| what | where it comes from |
|---|---|
| latency P50 / P95 / P99, rank min / mean / max / avg | `metrics/summary.py`, per-task `metrics.json` |
| bandwidth (payload, per rank / global) | model plus observed bytes, never a byte model presented as physical bandwidth |
| throughput (tokens/s) | global source tokens per second, scope recorded |
| communication / compute overlap | `benchmarks/` timed windows, never inferred from a latency ratio |
| backend comparison | `analysis/comparability.py` group keys |
| EP-size comparison | `scaling_key()`, grouped by the suite's strong/weak scaling policy |
| correctness | the handler's own validator, recorded as a token list (§2 rule 3) |
| failure attribution | `BLOCKED_*` bucket + the recorded reason per task |

**Comparability is a contract, not a formatting choice.** Two measurements may be put next
to each other only when the case, the parameter variant, the environment (device, NPU model,
CANN version, packages), the topology, the model shape, the workload, the timing boundary,
the execution mode (dedup / load balance / completion level) **and the numeric contract**
agree. In particular a BF16 path and an MXFP8 path, or MXFP8 and W8A8, or two different
scale formats, are **not** a same-condition comparison: they land in different groups. A
cross-numeric-path view is allowed only when it is labelled non-strict, with the two
contracts printed next to it.

The four coverage numbers from `analysis/results.json` (`coverage_metrics`) are separate on
purpose: planning, execution, correctness and verified performance. Planning can be 100%
while a mechanism without an implementation keeps verified coverage below it, and the report
must say which one is low and why.

Routing targets and slow-rank injections are *paired* measurements: every stressed point
needs a baseline under the same condition, and the long-tail section reports the slowdown,
retention, amplification and calibration error — or lists the point as `not_applicable`
with the reason when no baseline exists. Never quote a slowdown ratio without its baseline.

## 9. Report generation

```sh
python run_benchmark.py report --run-id <id>
```

| artifact | content |
|---|---|
| `reports/benchmark_report.md` | the main report: scope, outcomes, hardware baseline, findings, failures |
| `reports/benchmark_summary.{json,csv}` | one machine-readable row per task |
| `reports/operator_coverage.md` | which operator ran which case at which level |
| `reports/ep_size_comparison.md` | EP-size scaling, with the comparability verdict |
| `reports/variant_coverage.md` | parameter-variant coverage |
| `reports/coverage_matrix.{md,csv,json}` | planned vs executed vs matched, per case × operator × variant |
| `reports/failure_summary.md` | every blocked / failed task with its reason |
| `reports/l0_report.md` | the independent L0 hardware baseline |

The operator matrix (`operators/README.md`) is generated by `python scripts/docgen.py` from
the registry and the dependency state; it lists backend, supported levels, L2 serial vs
native-fusion distinction, SoC range, EP sizes, dtypes, numeric contract, Python
environment, dependency status, implementation status and the **evidence class** of the last
verification.

Evidence classes are never mixed: `static` (YAML/Python shape), `cpu_functional`
(CPU/Gloo two-rank test), `npu_smoke` (one real case per operator), `npu_benchmark` (the
full matrix), `historical` (a previous repository revision). A CPU/Gloo pass is not an NPU
operator pass, and a historical report is not evidence for the current commit.

Acceptance gates for the delivery ([references/report_acceptance.md](../../../ascend_ep/ep/04_scripts/references/report_acceptance.md)): the status buckets sum
to the planned tasks, coverage accounts for every variant, and every link in the main report
resolves. Final `partial` is a real delivery; final `failed`/`blocked` means explain what
stopped it.

## 10. Platform support: a release note is a hint, a run is a verdict

`dependencies/manifest.yaml` defines `supported_soc` as what a *release is documented for*.
A dependency whose notes omit Ascend950 is therefore **undocumented**, not unsupported.

The four states live in `dependencies/platform_support.yaml` and are enforced by
`common/platform_support.py`:

| status | meaning | may block the platform? |
|---|---|---|
| `documented` | the release declares this SoC | no |
| `undocumented` | notes omit it → prepare it and let a real run decide | **no** |
| `validated` | a real run on this SoC passed (cite the run) | no |
| `rejected` | a real run or the vendor proved it cannot work (cite the evidence) | yes |

Only two things may produce `BLOCKED_PLATFORM`: an operator's own
`constraints.hardware` excluding the host SoC, or a `rejected` verdict carrying evidence.
`platform_support.promote()` refuses a rejection without evidence.

**Hardware capability is declared per SoC family.** An adapter's `capabilities` list is the
baseline every SoC family it supports provides; `capabilities_by_hardware` names the complete
set for a family that provides more. The Full Benchmark scheduler and the NPU Smoke planner
call the same resolver, so the two can never disagree about what this host can run.

## 11. Coverage profiles and what a run must prove

A run narrows the matrix only through a declared execution profile; it never silently drops
a requirement:

| Profile | Scope | Use |
|---|---|---|
| `smoke` | one case per level (L0, L1), one value per swept dimension | environment and correctness check |
| `core` | every EP size, every standard case, every applicable operator, all dimension values, standard suites only | baseline comparison |
| `full` | the plan's whole suite list, including routing targets, stragglers, combined long tail, topology, scaling, dedup, quantized | the default benchmark |
| `exhaustive` | full plus the legacy alias identifiers as their own tasks | deep parameter study |

`--execution-profile` selects it for one invocation; the plan's own `profile:` is the
default. A request may set `scope.execution_profile` explicitly (the workflow passes it to
the plan), and the interpreter only recognises the words `smoke`, `core` and `exhaustive`
(plus `冒烟`): a vague phrase never narrows the matrix silently. The manifest records the
resolved profile, so a `smoke` run can never be reported as benchmark coverage.

## 12. Turn the instruction into a request

Write a `request.json` (schema: `scripts/workflow/request.schema.json`) or let the
interpreter do it:

```sh
python scripts/benchmark_workflow.py interpret "<the user's sentence>" --out request.json
```

| The user says | intent | what changes |
|---|---|---|
| 完整 / 全部 / full Benchmark | `full_benchmark` | nothing narrowed; the plan's scope |
| 只跑 EP64 的 L1、L2 | `partial_benchmark` | only `scope.ep_sizes` / `scope.levels` |
| 冒烟 / smoke / 快速验证 | `smoke_test` | NPU_ONLY: Stage 1 L0 gate + one declared case per operator; never a CPU configuration |
| 估算…不要执行 | `estimate` | stops after `resource_estimation` |
| 只生成计划 | `plan_only` | stops after `resource_estimation` |
| 继续上次没跑完的 | `resume` | resumes the latest unfinished workflow |
| 执行 Profiling | `profile` | profiling + analysis + report of an existing run |
| 分析已有结果 / 只生成报告 | `analyze` / `report` | only the downstream phases |
| 检查环境 | `environment_check` | doctor + dependencies + capability only |

Profiling defaults to `representative` (one passing task per EP size × level × operator),
never to the whole matrix.

## 13. Run the workflow

```sh
python scripts/benchmark_workflow.py execute --request request.json
python scripts/benchmark_workflow.py plan    --request request.json   # plan + estimate only
python scripts/benchmark_workflow.py resume  --workflow-id <id>
python scripts/benchmark_workflow.py status  --workflow-id <id> --json
```

Phases, in order, each with a gate ([references/workflow_gates.md](../../../ascend_ep/ep/04_scripts/references/workflow_gates.md)):

```
request_resolution -> environment_discovery -> dependency_check -> dependency_install
-> capability_probe -> kernel_build -> plan_generation -> resource_estimation
-> benchmark_execution -> result_validation -> profiling -> analysis
-> report_generation -> final_validation
```

The workflow decides the phases; a phase that is not part of the intent is recorded as
`skipped` with that reason. Never call the phases yourself in a different order: the
orchestrator is what makes the run resumable and auditable.

State lives in `05_results/workflows/<workflow_id>/`:

```
state.json  events.jsonl  request.json  environment.json  dependency_report.json
capability_report.json  kernel_report.json  plan_manifest.json  resource_estimate.json
execution_summary.json  result_validation.json  profiling_summary.json
analysis_summary.json  report_summary.json  final_report.json  logs/
```

**One request, one run.** Execution is always `run` → `profile` → `analyze` → `report`.
Never `run` and then `pipeline`; never start a second run for the same request. An
incomplete run continues with `resume --run-id <same id>`.

**An exit code is not a task status.** `run` exits non-zero when a task failed or is
blocked. If every task reached a terminal status, continue to analysis and report, and say
what failed. Only a run with no manifest or an inconsistent summary is a failed phase.

## 14. Failure and recovery

Resume the workflow, do not restart the run:

```sh
python scripts/benchmark_workflow.py resume --workflow-id <id>
python run_benchmark.py resume --run-id <id>
```

The workflow resumes at its first phase that is not `passed`/`skipped`, keeps the run id,
and invalidates the plan when the request hash or the repository commit changed. Details:
[references/recovery_policy.md](../../../ascend_ep/ep/04_scripts/references/recovery_policy.md).

**A blocked item blocks its own scope.** A missing operator dependency, a missing AIV/CCU
kernel, an unimplemented combine path on this SoC, or an EP size larger than the host blocks
exactly the tasks that need it. The rest still runs. Never measure AIV/CCU cases through the
host NBI path. **`not_run` is not a pass**, and `completion_status: complete` only means
every task reached a terminal status — report the difference.

**Nothing is invented.** No backend ranking from one measurement, no scaling trend from one
EP size, no overlap from a latency ratio, no physical bandwidth from a byte model, no CPU
result presented as Ascend performance. **Every claim is traceable**: each phase writes its
JSON artifact and every command keeps its exit code and log path.

## 15. Deliver

Report, in this order:

1. **what ran** — workflow id, run id, device model, CANN version, EP sizes, levels,
   repository commit, dependency commits;
2. **what passed** — counts, sample counts, which groups are actually comparable;
3. **what is blocked and why** — dependency, hardware, platform, topology, environment,
   build, with the recorded reason for each. Use the `BLOCKED_*` bucket names, never a single
   "failed" count. A blocked task is not a pass and does not contribute coverage;
4. **the three coverages, separately** — for a smoke run: operator, level and execution path
   from `<output>/<run-id>/smoke_report.json`, plus every `COVERAGE_GAP` it lists. Never
   claim complete coverage because "all operators passed";
5. **what was not verified** — no profile, no L0 verification, single measurement, no real
   cross-server run, a numeric path compared non-strictly;
6. **where the evidence is** — `reports/benchmark_report.md`, `reports/*`, raw
   `metrics.json`, `05_results/workflows/<id>/`, and for smoke
   `<output>/<run-id>/smoke_report.{json,md}`.

Safety boundaries, per-dependency install policy and the exact meaning of each execution
state: [references/dependency_policy.md](../../../ascend_ep/ep/04_scripts/references/dependency_policy.md), [references/execution_policy.md](../../../ascend_ep/ep/04_scripts/references/execution_policy.md).
The vendored adapter tree needs no installation and no external checkout: verify it with
`python scripts/vendor_ascendep.py --check`. Whether a dependency is installable, host-only
or absent is decided by the manifest's `ownership` + `pin` + `install_spec`, and per-operator
readiness is in `python scripts/dependency_report.py`; deployment from a bare host is
[docs/installation.md](../../../ascend_ep/ep/04_scripts/docs/installation.md).

Allowed without asking (when the request implies them): read-only checks (`doctor`,
`capabilities`, `--dry-run`, `--check-only`); plan generation and resource estimation; the
benchmark the user asked for; installing a dependency the manifest marks installable
**only** with `dependency_policy: install_missing` **and** network or a wheelhouse (the
installer is manifest-driven and pinned, so it installs exactly the pinned commit into that
dependency's environment); building a kernel whose source and toolchain are both present;
analysis and report generation.

Requires explicit permission in the request: network downloads, `sudo`, system packages,
multi-node launches, profiling runs that would exceed the user's budget.
