# AscendEp

Ascend EP (expert-parallel) benchmark suite: a reproducible L0-L4 test system for dispatch,
combine, GMM, fused MoE and full-MoE communication adapters on Ascend NPUs, plus the
CPU-only validation path that keeps the framework itself honest.

This repository is the standalone home of the benchmark that used to live under
`infra/ascend_ep`. It answers three questions with evidence instead of assertion:

1. **Does this adapter work on this silicon?** — L0-L4 cases, per-operator smoke profiles,
   hardware-specific capability declarations, real NPU runs.
2. **How fast is it, and is the number comparable?** — a timing boundary per case, a
   numeric contract per adapter, and a comparability key that refuses to merge two
   different measurements.
3. **What is *not* verified?** — every unsupported, unimplemented, blocked or unverified
   point keeps its status and its reason, in the manifest and in the report.

## Latest Results & Interactive Dashboard

- **Interactive Web Dashboard (GitHub Pages):** [https://ronald1995.github.io/AscendEp/](https://ronald1995.github.io/AscendEp/)
- **Latest Curated Reports (Markdown / CSV / JSON):** [ascend_ep/reports/latest/README.md](ascend_ep/reports/latest/README.md)
- **Current Verified Snapshot:** 8× `Ascend950DT_9582` · CANN `9.2.1` · `npu_only` · **32 / 32** runnable EP8 operators passed NPU Smoke (`5/5` levels L0–L4, `15/15` execution paths, `0 COVERAGE_GAP`) and **5** formal EP8 benchmark suites (`184` passed tasks covering all `32` runnable operators).
- **Auto-Deployment:** `.github/workflows/pages.yml` deploys `docs/` to GitHub Pages on pushes to `main` (or enable GitHub Pages from `main` / `/docs` in repository settings). Refresh both the report archive and dashboard data after a new run via `python scripts/build_dashboard.py`.

## Repository layout

```text
AscendEp/
├── README.md                      this file
├── .github/workflows/pages.yml    GitHub Pages auto-deployment workflow for docs/
├── docs/                          static interactive benchmark dashboard (GitHub Pages root)
│   ├── index.html                 zero-dependency interactive frontend (charts, tables, filters)
│   ├── assets/                    dashboard stylesheet and client logic
│   └── data/latest.{json,js}      generated benchmark & smoke dataset
├── .agents/skills/ascend-ep-benchmark/SKILL.md    the Agent Skill (see §6)
└── ascend_ep/
    ├── ep.md                      EP overview and operator index
    ├── ep/
    │   ├── 01_architecture/       hardware paths, topology, communication primitives
    │   ├── 02_implementations/    per-backend implementation notes
    │   ├── 03_benchmark/          methodology and case matrix specification
    │   ├── 04_scripts/            the executable benchmark (see below)
    │   ├── 05_results/            raw results, workflow state, archived reports
    │   └── 06_analysis/           bandwidth, overlap, load-balance and scaling analyses
    ├── packages/                  native artifacts and the offline wheelhouse
    ├── reports/
    │   └── latest/                curated latest NPU smoke & EP8 benchmark reports
    └── third_party/               pinned third-party checkouts (the offline payload)
```

`ascend_ep/ep/04_scripts/` is the scripts root — the working directory for every command
in this README, in `docs/installation.md` and in the Agent Skill:

```text
common/         case catalog, suites, plan, scheduler, registry, config, runner, validation
benchmarks/     case handlers (L0 router + cases/l1,l2,l3,l4)
baselines/      L0 hardware baselines and the reference collective/experts
operators/      one directory per adapter (36), plus the generated operator matrix
metrics/        latency, traffic model, bandwidth, throughput, effective FLOPs
profiling/      trace collection and parsing
analysis/       comparability, comparison groups, L0 analysis, report entry point
reporting/      main report sections, coverage matrices, L0 report
schemas/        versioned result/config/capability vocabularies
dependencies/   dependency manifest, environments, requirement files
scripts/        doctor, dependency plan/report, installer, smoke, workflow, docgen
configs/        base + per-EP-size + suite + plan configurations
references/     the policies the Agent Skill applies
kernels/        ASC-COMM AIV/CCU kernel project (device sources are blocked)
docs/           architecture, installation, execution flow, reporting, data plane
```

## 2. The L0-L4 test system

| Level | Unique cases | What it establishes |
|---|---:|---|
| **L0** | 40 | hardware, memory, communication and compute baselines (P2P, multi-peer, HBM copy, UB copy, HCCL collectives, AllToAll/AllToAllV, GMM, SwiGLU, communication overlap) |
| **L1** | 12 | standalone communication operators, timing the single communication API only |
| **L2** | 9 | communication/compute fusion, with the serial composition and the native fused API kept apart |
| **L3** | 9 | full MoE execution: forward, backward, forward+backward, recomputation, imbalanced routing, dynamic tokens, multi-layer, concurrent requests |
| **L4** | 9 | router, planner, redundant experts, rank dedup, server dedup, trace replay, planner training, large-batch router training |
| **total** | **79** | unique test cases |

Four historical identifiers (`HW-007`, `HW-008`, `HW-009`, `HW-012`) remain as aliases of
their canonical cases and are **not** counted in the 79. The catalog is defined once, in
`common/case_spec.py`; the count above is asserted by `tests/test_case_declarations.py`.

`LAYER-007` (trace replay) is measured at the **L3** boundary — it replays a full MoE
forward — so it is reported under L3 even though its identifier is in the L4 series. Level
is decided by the real execution boundary, never by the identifier prefix.

**Level classification follows the actual API boundary**, not the operator's name:

| Operator | Level |
|---|---|
| `allgather_hccl`, `alltoall_hccl` | L1 baseline |
| `allgather_megatron`, `allgather_fsdpturbo` | L3 (their complete adapter call is a full MoE step) |
| `deepep_*`, `mc2_dispatch_cann*` | L1-L3 |
| `alltoallv_gmm_cann` | L2-L3 |
| `alltoallv_quant_gmm_cann` | L2 |
| `moonep_dynamic_planner`, `moonep_server_dedup` | L1, L4 |
| `dispatch_ffn_combine_*`, `fused_deep_moe_sglang`, MegaMoE family | L3 |

The generated matrix in `ascend_ep/ep/04_scripts/operators/README.md` is the authoritative
per-adapter view: backend family, supported levels, L2 serial vs native-fusion split, SoC
range, EP sizes, dtypes, numeric contract, isolated Python environment, dependencies,
implementation status and **evidence class**.

## 3. Supported EP sizes

Every plan expands the **complete case matrix at every requested EP size**:

```text
EP8 · EP16 · EP32 · EP64 · EP128
```

A case an operator cannot run at a given EP size stays in the manifest as `unsupported`
with a reason. Planned tasks, executable tasks, passed tasks, failed tasks, unsupported
tasks, not-implemented tasks and blocked-topology tasks are counted **separately** — the
planned count is never reported as coverage.

## 4. Dependency preparation

`ascend_ep/ep/04_scripts/dependencies/manifest.yaml` is the single authority for every
dependency: id, version, commit or release tag, upstream URL, source id, checkout directory,
install command, Python environment, import module, required-by set, SoC constraints, CANN
compatibility and installation mode.

`ascend_ep/third_party/sources.yaml` is **generated** from that manifest by
`scripts/source_catalog.py` and never edited by hand. The source cache is
`ascend_ep/third_party/` for both the fetcher and the installer, so a tree prepared on a
networked machine is directly usable as the offline payload:

```sh
# on a machine with network
python scripts/fetch_third_party.py --fetch
# copy ascend_ep/third_party/ to the target host, then
scripts/install_deps.sh --offline
python scripts/dependency_plan.py --profile all --offline        # review the exact plan
python scripts/doctor.py                                          # verdict per dependency
```

Rules the pipeline enforces:

* a checkout is verified by its **full commit id**; a release tag is resolved to a commit
  and then compared;
* one commit per checkout directory — two commits never share a mutable directory, and two
  dependencies that install the same module name never share an interpreter environment;
* `--offline` never reaches GitHub or GitCode; a missing checkout is a blocker that names
  the dependency and the expected commit;
* CANN, HCCL, HCOMM and torch_npu are **verified, never installed or replaced** — they come
  from the host image or container;
* Python packages default to the TUNA mirror; a wheelhouse takes precedence when present.

## 5. Running a benchmark

```sh
cd ascend_ep/ep/04_scripts

# the whole documented matrix
python run_benchmark.py plan --plan configs/benchmark_plan.yaml --run-id <id>
python run_benchmark.py run    --plan configs/benchmark_plan.yaml --run-id <id>
python run_benchmark.py profile --run-id <id>
python run_benchmark.py analyze --run-id <id>
python run_benchmark.py report  --run-id <id>

# NPU smoke: Stage 1 L0 gate + one declared case per operator
python scripts/npu_smoke.py plan
python scripts/npu_smoke.py run --output 05_results/smoke --run-id smoke-ep8

# one operator, one level, one EP size
python run_benchmark.py run --plan configs/benchmark_plan.yaml \
    --operators deepep_ascend --levels L1,L3 --ep-size 8,64 --run-id <id>
```

Exit codes: `0` complete coverage, `1` ran with an incomplete or failed coverage, `2`
invalid input (nothing executed). An exit code is **not** a task status: a non-zero run
where every task reached a terminal status is still analysed and reported, with the failed
and blocked tasks named.

## 6. The Agent Skill

The repository-root Agent Skill tells an agent how to drive this benchmark end to end —
dependency preparation, plan generation, L0-L4 execution, NPU smoke, result analysis and
report generation — by calling the existing commands rather than re-implementing them:

```text
.agents/skills/ascend-ep-benchmark/SKILL.md
```

It is discovered from the repository root, so an agent working anywhere in `AscendEp/` finds
it. Ask for what you want in natural language ("在 Ascend 950 上跑 EP8/EP64/EP128 的 L1-L3，
对比 deepep 和 mc2，生成报告"), and the skill maps it to a request, a plan, a run and a
report. The skill also states the rules that make the output trustworthy: no full run before
dependencies are ready, no CPU number presented as NPU performance, `not_implemented` is
never a pass, `unsupported` is never silently dropped, and a run always ends with a report.

The policies the skill applies live in `ascend_ep/ep/04_scripts/references/`.

## 7. Where the reports are

| Artifact | Location |
|---|---|
| main report | `<run-dir>/reports/benchmark_report.md` |
| summary (json/csv) | `<run-dir>/reports/benchmark_summary.{json,csv}` |
| coverage matrix | `<run-dir>/reports/coverage_matrix.{md,csv,json}` |
| operator coverage | `<run-dir>/reports/operator_coverage.md` |
| EP-size comparison | `<run-dir>/reports/ep_size_comparison.md` |
| failure summary | `<run-dir>/reports/failure_summary.md` |
| L0 hardware baseline | `<run-dir>/reports/l0_report.md` |
| smoke report | `05_results/smoke/<run-id>/smoke_report.{json,md}` |
| raw per-task metrics | `<run-dir>/operators/<operator>/<task-id>/metrics.json` |
| workflow state | `05_results/workflows/<workflow-id>/` |
| delivered reports | `ascend_ep/reports/` |

Default run directory: `05_results/raw/<run-id>/`.

## 8. What "verified" means here

A claim carries one of these evidence classes, and they are never mixed:

| Class | Meaning |
|---|---|
| `static` | the declaration exists and the plan expands (no execution at all) |
| `cpu_functional` | a CPU/Gloo two-rank test passed — proves the wiring, **not** the NPU operator |
| `npu_smoke` | one real case per operator passed on an NPU |
| `npu_benchmark` | the full matrix ran on an NPU |
| `historical` | inherited from the vendored `ascendep` revision — **not evidence for this commit** |

A CPU/Gloo pass is not an NPU operator pass. A historical report is not evidence for the
current code. Every real NPU run records the repository commit, SoC, CANN version, Python
environment, dependency source commits, EP size, dtype, case id, correctness and status.

**This repository's CI is CPU-only.** Anything that needs a device is reported as
unverified or blocked rather than claimed: see
`ascend_ep/ep/04_scripts/docs/blocked.md` for the complete list of what is not done and the
exact missing capability.

## 9. Development

```sh
cd ascend_ep/ep/04_scripts
python -m pytest -q                                    # offline, CPU only
python -m pytest -q tests/test_integration.py           # CPU two-rank Gloo (needs PyTorch)
EP_RUN_NPU_TESTS=1 python -m pytest -m npu              # NPU tests, explicit runtime required
python scripts/docgen.py --check                        # generated docs are current
python scripts/source_catalog.py --check                # source catalogue matches the manifest
```

Python project entry: the distribution is `ascend-ep-benchmark` and the console script is
`ep-benchmark` (aliasing `run_benchmark.py main`).

**Supported runtime model: run from the source tree**, optionally with an editable install
(`pip install -e .`) to get the `ep-benchmark` command. A built wheel is *not* a supported
runtime: the suite resolves `configs/`, `dependencies/`, `operators/`, `schemas/`,
`references/` and `docs/` relative to the scripts root, and a non-editable install would
place the code in `site-packages` with none of them. `tests/test_project_packaging.py`
locks that statement to the packaging configuration.
