# Latest Ascend EP Benchmark & NPU Smoke Reports

> **Interactive Web Dashboard (GitHub Pages):** [https://ronald1995.github.io/AscendEp/](https://ronald1995.github.io/AscendEp/)

This directory stores the latest curated, auditable benchmark and NPU smoke reports generated from real Ascend NPU runs (`npu_only` mode; no CPU fallback numbers).

## Hardware & Software Environment

| Item | Value |
| --- | --- |
| Host | `hccl-node01` |
| NPU | `8x Ascend950DT_9582` (91.75 GiB HBM / card) |
| Driver | `25.1.rc3` |
| CANN | `9.2.1` |
| PyTorch / torch_npu | `2.10.0+cpu` / `2.10.0.post7` |
| Python | `3.12.16 (main, Oct 28 2026, 13:47:05) [GCC 12.3.1 (openEuler 12.3.1-110.oe2403sp4)]` |
| Export timestamp (UTC) | `2026-12-19T01:39:37Z` |

## 1. NPU Smoke Coverage (`smoke/smoke_report.md`)

| Dimension | Covered | Total | Status |
| --- | ---: | ---: | --- |
| Stage 1 L0 Environment Smoke | 30 | 33 | `PASSED (True)` |
| Operators (NPU main path) | 32 | 35 | 32/32 Ascend 950 EP8 runnable operators passed |
| Levels L0–L4 | 5 | 5 | Complete |
| Execution Paths | 15 | 15 | Complete |
| `COVERAGE_GAP` | 0 | 0 | None |

- Full report: [smoke/smoke_report.md](smoke/smoke_report.md) · [smoke/smoke_report.json](smoke/smoke_report.json)

## 2. EP8 Performance Benchmark Suites

| Run ID | Suite | Tokens/Rank | Planned | Passed | Failed | Main Report | Comparison | CSV |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `ep8-core-l2-l4-20261217` | Core L2–L4 (4096 tok) | 4096 | 640 | **75** | 0 | [benchmark_report.md](benchmarks/ep8-core-l2-l4-20261217/benchmark_report.md) | [operator_comparison.md](benchmarks/ep8-core-l2-l4-20261217/operator_comparison.md) | [benchmark_summary.csv](benchmarks/ep8-core-l2-l4-20261217/benchmark_summary.csv) |
| `ep8-decode-20261217` | Decode (16 tok) | 16 | 128 | **43** | 2 | [benchmark_report.md](benchmarks/ep8-decode-20261217/benchmark_report.md) | [operator_comparison.md](benchmarks/ep8-decode-20261217/operator_comparison.md) | [benchmark_summary.csv](benchmarks/ep8-decode-20261217/benchmark_summary.csv) |
| `ep8-quantized-20261217` | Quantized / MXFP8 (128 tok) | 128 | 96 | **29** | 1 | [benchmark_report.md](benchmarks/ep8-quantized-20261217/benchmark_report.md) | [operator_comparison.md](benchmarks/ep8-quantized-20261217/operator_comparison.md) | [benchmark_summary.csv](benchmarks/ep8-quantized-20261217/benchmark_summary.csv) |
| `ep8-load-balance-20261217` | Load Balance Planner | 4096 | 382 | **7** | 0 | [benchmark_report.md](benchmarks/ep8-load-balance-20261217/benchmark_report.md) | [operator_comparison.md](benchmarks/ep8-load-balance-20261217/operator_comparison.md) | [benchmark_summary.csv](benchmarks/ep8-load-balance-20261217/benchmark_summary.csv) |
| `ep8-dedup-20261217` | Server Dedup (4096 tok) | 4096 | 480 | **30** | 3 | [benchmark_report.md](benchmarks/ep8-dedup-20261217/benchmark_report.md) | [operator_comparison.md](benchmarks/ep8-dedup-20261217/operator_comparison.md) | [benchmark_summary.csv](benchmarks/ep8-dedup-20261217/benchmark_summary.csv) |

Unique operators with passed formal EP8 benchmark measurements: **32 / 32** runnable Ascend 950 EP8 operators.

## 3. Blocked & Out-of-Scope Operators (Explicit Disclosure)

| Operator | Bucket | Reason |
| --- | --- | --- |
| `hierarchical_alltoallv_mindspeed` | `BLOCKED_HARDWARE` | requested 16 NPU devices, found 8 |
| `dispatch_ffn_combine_vllm_ascend` | `BLOCKED_PLATFORM` | the pinned BF16 custom op is compiled for Ascend 910_93 (Atlas A3) |
| `dispatch_ffn_combine_sglang` | `BLOCKED_PLATFORM` | the selected SGLang quantized recipe targets Atlas A3 |

## 4. Regenerating This Archive & Dashboard Data

```sh
cd ascend_ep/ep/04_scripts
python scripts/build_dashboard.py \
  --smoke /path/to/smoke-run \
  --benchmarks /path/to/bench-run-1 /path/to/bench-run-2 \
  --out-reports ../../reports/latest \
  --out-docs ../../../docs
```
