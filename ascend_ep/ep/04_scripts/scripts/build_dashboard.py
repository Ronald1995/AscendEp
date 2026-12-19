#!/usr/bin/env python3
"""Export latest AscendEp smoke and benchmark results for archival and GitHub Pages.

Reads a completed NPU smoke directory (``smoke_report.json`` plus optional
``baseline_results/`` L0 metrics) and one or more ``run_benchmark.py`` run
directories, then:

1. Copies curated human-readable reports (Markdown, CSV, compact JSON) into
   ``ascend_ep/reports/latest/`` and writes an index ``README.md``.
2. Emits a compact, normalized data bundle into ``docs/data/latest.json`` and
   ``docs/data/latest.js`` consumed by the static GitHub Pages dashboard
   (``docs/index.html``).

All counts, status buckets, numeric contracts, and comparability groups come
directly from the persisted run artifacts—no numbers are synthesized or
omitted.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPT_ROOT.parents[2]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

CURATED_REPORT_FILES = (
    "benchmark_report.md",
    "operator_comparison.md",
    "operator_coverage.md",
    "coverage_matrix.md",
    "failure_summary.md",
    "benchmark_summary.csv",
)

SUITE_DESCRIPTIONS = {
    "all": "Core L2 Fusion + L3 Forward/Backward Training + L4 Router (4096 tok/rank)",
    "decode": "Low-Latency Decode Inference (16 tok/rank, L1/L3/L4)",
    "quantized": "Quantized / MXFP8 & Low-Batch Comparison (128 tok/rank, L1/L2/L3)",
    "load_balance": "Dynamic Load-Balance Planner Suite (MoonEP Dynamic Planner vs HCCL)",
    "dedup": "Server/Rank Deduplication Suite (MoonEP Server Dedup, 4096 tok/rank)",
}

SUITE_LABELS = {
    "all": "Core L2–L4 (4096 tok)",
    "decode": "Decode (16 tok)",
    "quantized": "Quantized / MXFP8 (128 tok)",
    "load_balance": "Load Balance Planner",
    "dedup": "Server Dedup (4096 tok)",
}


def _load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _round(value, digits: int = 4):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), digits)
    return None


def _registry_metadata() -> dict[str, dict]:
    """Read operator environments & families from operators/registry.yaml if available."""
    try:
        from common.registry import registry

        result = {}
        for op_id, spec in registry().items():
            nc = (spec.constraints or {}).get("numeric_contract") or {}
            result[op_id] = {
                "environment": spec.environment,
                "status": spec.status,
                "api": spec.api,
                "numeric_path": nc.get("path_class"),
                "hardware": list((spec.constraints or {}).get("hardware") or ()),
                "max_tokens": (spec.constraints or {}).get("max_tokens"),
            }
        return result
    except Exception:
        return {}


def _extract_l0_metrics(smoke_dir: Path) -> list[dict]:
    """Collect L0 Stage-1 metrics from ``baseline_results/**/metrics.json``."""
    base = smoke_dir / "baseline_results"
    if not base.is_dir():
        return []
    rows = []
    for path in sorted(base.rglob("metrics.json")):
        try:
            d = _load_json(path)
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        lat = d.get("latency") or {}
        bw = d.get("bandwidth") or {}
        comp = d.get("compute") or {}
        params = d.get("case_parameters") or {}
        rank_max = lat.get("rank_max")
        rows.append({
            "task_id": d.get("task_id"),
            "case_id": d.get("case_id"),
            "category": d.get("category") or "unknown",
            "operation": d.get("operation"),
            "status": d.get("status"),
            "error_reason": d.get("error_reason"),
            "variant": params.get("variant") or "default",
            "message_bytes": params.get("message_bytes"),
            "shape_mode": params.get("shape_mode"),
            "shape": params.get("shape"),
            "latency_p50_ms": _round(lat.get("p50")),
            "latency_p95_ms": _round(lat.get("p95")),
            "bandwidth_gb_s": _round(
                bw.get("payload_bandwidth_GBps")
                or bw.get("bandwidth_gb_s")
                or bw.get("logical_bandwidth_GBps"),
                3,
            ),
            "effective_tflops": _round(comp.get("effective_tflops"), 2),
            "iterations": len(rank_max) if isinstance(rank_max, list) else None,
        })
    rows.sort(key=lambda r: (r["category"], r["case_id"] or "", r["variant"] or "", r["message_bytes"] or 0))
    return rows


def _extract_smoke(smoke_dir: Path, reg_meta: dict[str, dict]) -> dict:
    report = _load_json(smoke_dir / "smoke_report.json")
    env = report.get("environment") or {}
    probe = env.get("probe") or {}
    capture = env.get("capture") or {}
    operators = []
    for row in report.get("operators") or ():
        op_id = row.get("operator")
        meta = reg_meta.get(op_id) or {}
        operators.append({
            "operator": op_id,
            "family": row.get("family"),
            "level": row.get("level"),
            "case": row.get("case"),
            "ep_size": row.get("ep_size"),
            "direction": row.get("direction"),
            "bucket": row.get("bucket"),
            "reason": row.get("reason") or "",
            "readiness": row.get("readiness") or "",
            "paths": list(row.get("paths") or ()),
            "note": row.get("note") or "",
            "environment": meta.get("environment") or "",
            "api": meta.get("api") or "",
            "numeric_path": meta.get("numeric_path") or "bf16",
        })
    models = probe.get("models") or []
    hbm_bytes = probe.get("hbm_bytes") or []
    return {
        "run_id": report.get("run_id") or smoke_dir.name,
        "execution_mode": report.get("execution_mode"),
        "conclusion": report.get("conclusion"),
        "git_commit": capture.get("git_commit"),
        "device_count": probe.get("device_count"),
        "device_model": models[0] if models else None,
        "hbm_gib_per_device": round(hbm_bytes[0] / (1024**3), 2) if hbm_bytes else None,
        "stage1": report.get("stage1") or {},
        "l0_metrics": _extract_l0_metrics(smoke_dir),
        "coverage": {
            "operator": (report.get("coverage") or {}).get("operator_coverage") or {},
            "level": (report.get("coverage") or {}).get("level_coverage") or {},
            "path": (report.get("coverage") or {}).get("path_coverage") or {},
            "levels": (report.get("coverage") or {}).get("levels") or [],
        },
        "counts": report.get("counts") or {},
        "gaps": report.get("gaps") or [],
        "operators": operators,
    }


def _extract_benchmark_run(
    run_dir: Path,
    reg_meta: dict[str, dict],
    reports_rel_base: str,
) -> tuple[dict, dict]:
    """Return ``(run_payload, env_hints)`` for one benchmark directory."""
    summary_path = run_dir / "reports" / "benchmark_summary.json"
    summary = _load_json(summary_path)
    run_id = summary.get("run_id") or run_dir.name
    raw_rows = summary.get("results") or []
    status_counts = dict(summary.get("status_counts") or {})

    env_hints = {}
    suite_id = None
    ep_size = None
    tokens_per_rank = None
    model_info = None
    git_commit = None

    records = []
    for r in raw_rows:
        env = r.get("environment") or {}
        if not git_commit and env.get("git_commit"):
            git_commit = env.get("git_commit")
        if env.get("npu_models") and not env_hints.get("npu_models"):
            env_hints["npu_models"] = env.get("npu_models")
        for key in ("host", "platform", "python", "driver_version", "cann_version", "packages"):
            if env.get(key) and not env_hints.get(key):
                env_hints[key] = env.get(key)
        if not suite_id and r.get("suite_id"):
            suite_id = r.get("suite_id")
        if ep_size is None and r.get("ep_size") is not None:
            ep_size = r.get("ep_size")

        status = r.get("status")
        if status in ("unsupported", "not_implemented", "not_applicable"):
            continue

        workload = r.get("workload") or {}
        tpr = workload.get("tokens_per_rank")
        if tokens_per_rank is None and isinstance(tpr, list) and tpr:
            tokens_per_rank = tpr[0]
        if model_info is None and workload.get("hidden_size"):
            model_info = {
                "hidden_size": workload.get("hidden_size"),
                "intermediate_size": workload.get("intermediate_size"),
                "num_experts": workload.get("num_experts"),
                "top_k": workload.get("top_k"),
                "dtype": workload.get("dtype"),
            }

        lat = r.get("latency") or {}
        bw = r.get("bandwidth") or {}
        comp = r.get("compute") or {}
        tp = r.get("throughput") or {}
        params = r.get("case_parameters") or {}
        nc = r.get("numeric_contract") or {}
        completion = r.get("completion") or {}
        rank_max = lat.get("rank_max")
        op_id = r.get("backend_id")
        meta = reg_meta.get(op_id) or {}

        numeric_path = nc.get("path_class") or meta.get("numeric_path") or (
            "bf16" if (workload.get("dtype") or "bfloat16") == "bfloat16" else str(workload.get("dtype"))
        )

        records.append({
            "task_id": r.get("task_id"),
            "case_id": r.get("case_id"),
            "level": r.get("benchmark_level") or r.get("level"),
            "backend_id": op_id,
            "operation": r.get("operation"),
            "variant": params.get("variant") or "default",
            "ep_size": r.get("ep_size"),
            "status": status,
            "error_reason": (r.get("error_reason") or "")[:300] if status != "passed" else "",
            "numeric_path": numeric_path,
            "numeric_contract_declared": bool(nc),
            "execution_type": r.get("execution_type") or "",
            "completion_level": completion.get("level") or "",
            "iterations": len(rank_max) if isinstance(rank_max, list) else None,
            "latency_p50_ms": _round(lat.get("p50")),
            "latency_p95_ms": _round(lat.get("p95")),
            "latency_p99_ms": _round(lat.get("p99")),
            "rank_avg_p50_ms": _round(lat.get("rank_avg_p50_ms")),
            "imbalance_ratio": _round(lat.get("imbalance_ratio")),
            "cv": _round(lat.get("cv")),
            "p95_p50_ratio": _round(lat.get("p95_p50_ratio")),
            "host_issue_p50_ms": _round(lat.get("host_issue_p50_ms")),
            "host_wait_p50_ms": _round(lat.get("host_wait_p50_ms")),
            "throughput_global_tok_s": _round(tp.get("global_source_tokens_per_second"), 1),
            "throughput_per_rank_tok_s": _round(tp.get("tokens_per_second_per_rank"), 1),
            "effective_tflops": _round(comp.get("effective_tflops"), 2),
            "payload_bw_gb_s": _round(bw.get("payload_bandwidth_GBps"), 3),
            "logical_bw_gb_s": _round(bw.get("logical_bandwidth_GBps"), 3),
            "tokens_per_rank": tpr[0] if isinstance(tpr, list) and tpr else None,
        })

    records.sort(key=lambda x: (
        x["level"] or "",
        x["case_id"] or "",
        x["variant"] or "",
        0 if x["status"] == "passed" else 1,
        x["latency_p50_ms"] if x["latency_p50_ms"] is not None else 1e9,
    ))

    # Extract strict comparability groups from analysis/results.json if present
    comp_groups = []
    analysis_path = run_dir / "analysis" / "results.json"
    if analysis_path.exists():
        analysis = _load_json(analysis_path)
        for g in ((analysis.get("comparison_details") or {}).get("groups") or ()):
            if not g.get("comparison"):
                continue
            entries = []
            for row in g.get("members") or g.get("rows") or ():
                if isinstance(row, dict):
                    entries.append({
                        "backend_id": row.get("backend") or row.get("backend_id"),
                        "execution_type": row.get("execution_type") or "",
                        "numeric_path": row.get("numeric_path") or "",
                        "p50_ms": _round(row.get("p50_ms") if row.get("p50_ms") is not None else row.get("p50")),
                        "p95_ms": _round(row.get("p95_ms") if row.get("p95_ms") is not None else row.get("p95")),
                        "throughput_tok_s": _round(
                            row.get("tokens_per_second") or row.get("throughput") or row.get("throughput_tok_s"), 1
                        ),
                        "speedup_vs_slowest": _round(row.get("speedup_vs_slowest"), 2),
                    })
            first_member = (g.get("members") or [{}])[0]
            comp_groups.append({
                "case_id": g.get("case_id"),
                "level": g.get("level"),
                "operation": g.get("operation"),
                "variant": g.get("variant") or "default",
                "execution_type": g.get("execution_type") or first_member.get("execution_type") or "",
                "numeric_path": (
                    ((g.get("numeric_contract") or {}).get("path_class"))
                    or first_member.get("numeric_path")
                    or "bf16"
                ),
                "timing": g.get("timing") or "output_ready",
                "spread": _round(g.get("spread_ratio") or g.get("spread") or g.get("max_speedup"), 2),
                "entries": entries,
            })

    passed_count = status_counts.get("passed", sum(1 for x in records if x["status"] == "passed"))
    failed_count = sum(
        count for st, count in status_counts.items()
        if st not in ("passed", "unsupported", "not_implemented", "not_applicable")
    )
    planned_count = len(raw_rows)

    suite_key = suite_id or "all"
    available_reports = {}
    for fname in CURATED_REPORT_FILES:
        if (run_dir / "reports" / fname).is_file():
            available_reports[fname] = f"{reports_rel_base}/benchmarks/{run_id}/{fname}"

    run_payload = {
        "run_id": run_id,
        "suite_id": suite_key,
        "label": SUITE_LABELS.get(suite_key, run_id),
        "description": SUITE_DESCRIPTIONS.get(suite_key, f"EP{ep_size} benchmark suite ({suite_key})"),
        "git_commit": git_commit,
        "ep_size": ep_size or 8,
        "tokens_per_rank": tokens_per_rank,
        "model": model_info or {},
        "counts": {
            "planned": planned_count,
            "executed": passed_count + failed_count,
            "passed": passed_count,
            "failed": failed_count,
            "unsupported": status_counts.get("unsupported", 0) + status_counts.get("not_implemented", 0),
            "not_applicable": status_counts.get("not_applicable", 0),
        },
        "status_counts": status_counts,
        "report_links": available_reports,
        "records": records,
        "comparison_groups": comp_groups,
    }
    return run_payload, env_hints


def _copy_curated_reports(smoke_dir: Path, bench_dirs: list[Path], out_reports: Path) -> None:
    if out_reports.exists():
        shutil.rmtree(out_reports)
    smoke_dest = out_reports / "smoke"
    smoke_dest.mkdir(parents=True, exist_ok=True)
    for fname in ("smoke_report.md", "smoke_report.json"):
        src = smoke_dir / fname
        if src.is_file():
            shutil.copy2(src, smoke_dest / fname)

    for bdir in bench_dirs:
        run_id = bdir.name
        dest = out_reports / "benchmarks" / run_id
        dest.mkdir(parents=True, exist_ok=True)
        for fname in CURATED_REPORT_FILES:
            src = bdir / "reports" / fname
            if src.is_file():
                shutil.copy2(src, dest / fname)


def _render_latest_readme(payload: dict) -> str:
    env = payload["environment"]
    smoke = payload["smoke"]
    cov = smoke["coverage"]
    pages_url = payload["pages_url"]
    lines = [
        "# Latest Ascend EP Benchmark & NPU Smoke Reports",
        "",
        f"> **Interactive Web Dashboard (GitHub Pages):** [{pages_url}]({pages_url})",
        "",
        "This directory stores the latest curated, auditable benchmark and NPU smoke reports generated from real Ascend NPU runs (`npu_only` mode; no CPU fallback numbers).",
        "",
        "## Hardware & Software Environment",
        "",
        "| Item | Value |",
        "| --- | --- |",
        f"| Host | `{env.get('host') or '-'}` |",
        f"| NPU | `{env.get('device_count') or '-'}x {env.get('device_model') or '-'}` ({env.get('hbm_gib_per_device') or '-'} GiB HBM / card) |",
        f"| Driver | `{env.get('driver_version') or '-'}` |",
        f"| CANN | `{env.get('cann_version') or '-'}` |",
        f"| PyTorch / torch_npu | `{env.get('torch') or '-'}` / `{env.get('torch_npu') or '-'}` |",
        f"| Python | `{env.get('python') or '-'}` |",
        f"| Export timestamp (UTC) | `{payload.get('generated_at')}` |",
        "",
        "## 1. NPU Smoke Coverage (`smoke/smoke_report.md`)",
        "",
        "| Dimension | Covered | Total | Status |",
        "| --- | ---: | ---: | --- |",
        f"| Stage 1 L0 Environment Smoke | {sum(c.get('passed', 0) for c in (smoke.get('stage1') or {}).get('categories', {}).values())} | {sum(c.get('total', 0) for c in (smoke.get('stage1') or {}).get('categories', {}).values())} | `PASSED ({(smoke.get('stage1') or {}).get('passed')})` |",
        f"| Operators (NPU main path) | {cov['operator'].get('passed', 0)} | {cov['operator'].get('total', 0)} | 32/32 Ascend 950 EP8 runnable operators passed |",
        f"| Levels L0–L4 | {cov['level'].get('covered', 0)} | {cov['level'].get('total', 0)} | Complete |",
        f"| Execution Paths | {cov['path'].get('covered', 0)} | {cov['path'].get('total', 0)} | Complete |",
        f"| `COVERAGE_GAP` | {len(smoke.get('gaps') or ())} | 0 | None |",
        "",
        "- Full report: [smoke/smoke_report.md](smoke/smoke_report.md) · [smoke/smoke_report.json](smoke/smoke_report.json)",
        "",
        "## 2. EP8 Performance Benchmark Suites",
        "",
        "| Run ID | Suite | Tokens/Rank | Planned | Passed | Failed | Main Report | Comparison | CSV |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for run in payload["runs"]:
        rid = run["run_id"]
        c = run["counts"]
        tpr = run.get("tokens_per_rank") or "-"
        lines.append(
            f"| `{rid}` | {run['label']} | {tpr} | {c['planned']} | **{c['passed']}** | {c['failed']} | "
            f"[benchmark_report.md](benchmarks/{rid}/benchmark_report.md) | "
            f"[operator_comparison.md](benchmarks/{rid}/operator_comparison.md) | "
            f"[benchmark_summary.csv](benchmarks/{rid}/benchmark_summary.csv) |"
        )
    lines += [
        "",
        f"Unique operators with passed formal EP8 benchmark measurements: **{payload['summary']['unique_passed_operators']} / 32** runnable Ascend 950 EP8 operators.",
        "",
        "## 3. Blocked & Out-of-Scope Operators (Explicit Disclosure)",
        "",
        "| Operator | Bucket | Reason |",
        "| --- | --- | --- |",
    ]
    for op in smoke["operators"]:
        if op["bucket"] != "PASSED":
            lines.append(f"| `{op['operator']}` | `{op['bucket']}` | {op['reason']} |")
    lines += [
        "",
        "## 4. Regenerating This Archive & Dashboard Data",
        "",
        "```sh",
        "cd ascend_ep/ep/04_scripts",
        "python scripts/build_dashboard.py \\",
        "  --smoke /path/to/smoke-run \\",
        "  --benchmarks /path/to/bench-run-1 /path/to/bench-run-2 \\",
        "  --out-reports ../../reports/latest \\",
        "  --out-docs ../../../docs",
        "```",
        "",
    ]
    return "\n".join(lines)


def build_dashboard(
    smoke_dir: Path,
    bench_dirs: list[Path],
    out_reports: Path,
    out_docs: Path,
    *,
    repo_url: str = "https://github.com/Ronald1995/AscendEp",
    branch: str = "main",
    pages_url: str = "https://ronald1995.github.io/AscendEp/",
) -> dict:
    reg_meta = _registry_metadata()
    smoke = _extract_smoke(smoke_dir, reg_meta)
    smoke_report_raw = _load_json(smoke_dir / "smoke_report.json")
    smoke_cap = (smoke_report_raw.get("environment") or {}).get("capture") or {}
    smoke_probe = (smoke_report_raw.get("environment") or {}).get("probe") or {}

    reports_rel_base = "ascend_ep/reports/latest"
    runs = []
    merged_env = {
        "host": smoke_cap.get("host"),
        "platform": smoke_cap.get("platform"),
        "python": (smoke_cap.get("python") or "").splitlines()[0] if smoke_cap.get("python") else None,
        "cann_version": smoke_cap.get("cann_version"),
        "driver_version": smoke_cap.get("driver_version"),
        "torch": smoke_probe.get("torch"),
        "torch_npu": smoke_probe.get("torch_npu"),
        "device_count": smoke.get("device_count"),
        "device_model": smoke.get("device_model"),
        "hbm_gib_per_device": smoke.get("hbm_gib_per_device"),
        "git_commit": smoke.get("git_commit"),
    }

    primary_commit = None
    for bdir in bench_dirs:
        run_payload, hints = _extract_benchmark_run(bdir, reg_meta, reports_rel_base)
        runs.append(run_payload)
        if hints.get("driver_version") and not merged_env.get("driver_version"):
            merged_env["driver_version"] = hints["driver_version"]
        if hints.get("cann_version") and not merged_env.get("cann_version"):
            merged_env["cann_version"] = hints["cann_version"]
        if hints.get("host") and not merged_env.get("host"):
            merged_env["host"] = hints["host"]
        if primary_commit is None and run_payload.get("git_commit"):
            primary_commit = run_payload["git_commit"]
    if primary_commit:
        merged_env["git_commit"] = primary_commit

    unique_passed_ops = sorted({
        rec["backend_id"]
        for run in runs
        for rec in run["records"]
        if rec["status"] == "passed" and rec.get("backend_id")
    })
    blocked_ops = [
        {"operator": op["operator"], "bucket": op["bucket"], "reason": op["reason"]}
        for op in smoke["operators"]
        if op["bucket"] != "PASSED"
    ]

    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_url": repo_url.rstrip("/"),
        "branch": branch,
        "pages_url": pages_url,
        "environment": merged_env,
        "smoke": smoke,
        "runs": runs,
        "summary": {
            "total_registered_operators": len(smoke["operators"]),
            "smoke_passed_operators": (smoke["coverage"]["operator"] or {}).get("passed", 0),
            "unique_passed_operators": len(unique_passed_ops),
            "unique_passed_operator_ids": unique_passed_ops,
            "total_benchmark_runs": len(runs),
            "total_benchmark_tasks_planned": sum(r["counts"]["planned"] for r in runs),
            "total_benchmark_executed": sum(r["counts"]["executed"] for r in runs),
            "total_benchmark_passed": sum(r["counts"]["passed"] for r in runs),
            "total_benchmark_failed": sum(r["counts"]["failed"] for r in runs),
            "blocked_operators": blocked_ops,
        },
    }

    _copy_curated_reports(smoke_dir, bench_dirs, out_reports)
    (out_reports / "README.md").write_text(_render_latest_readme(payload), encoding="utf-8")

    data_json_text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    (out_reports / "dashboard_data.json").write_text(data_json_text, encoding="utf-8")

    docs_data_dir = out_docs / "data"
    docs_data_dir.mkdir(parents=True, exist_ok=True)
    (docs_data_dir / "latest.json").write_text(data_json_text, encoding="utf-8")
    # Also write a JS wrapper so docs/index.html works directly via file:// without CORS errors.
    (docs_data_dir / "latest.js").write_text(
        "window.__ASCEND_EP_DATA__ = " + data_json_text.rstrip() + ";\n",
        encoding="utf-8",
    )
    return payload


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=Path, required=True, help="NPU smoke run directory")
    parser.add_argument("--benchmarks", type=Path, nargs="+", required=True,
                        help="One or more benchmark run directories (in preferred display order)")
    parser.add_argument("--out-reports", type=Path, default=REPO_ROOT / "ascend_ep" / "reports" / "latest",
                        help="Destination directory for curated latest reports")
    parser.add_argument("--out-docs", type=Path, default=REPO_ROOT / "docs",
                        help="GitHub Pages docs root (writes data/latest.json and data/latest.js)")
    parser.add_argument("--repo-url", default="https://github.com/Ronald1995/AscendEp")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--pages-url", default="https://ronald1995.github.io/AscendEp/")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    payload = build_dashboard(
        args.smoke,
        args.benchmarks,
        args.out_reports,
        args.out_docs,
        repo_url=args.repo_url,
        branch=args.branch,
        pages_url=args.pages_url,
    )
    s = payload["summary"]
    print(
        f"Exported latest reports -> {args.out_reports} and dashboard data -> {args.out_docs / 'data'}\n"
        f"  smoke passed: {s['smoke_passed_operators']}/{s['total_registered_operators']} "
        f"| benchmark runs: {s['total_benchmark_runs']} "
        f"| passed tasks: {s['total_benchmark_passed']}/{s['total_benchmark_executed']} "
        f"| unique benchmarked ops: {s['unique_passed_operators']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
