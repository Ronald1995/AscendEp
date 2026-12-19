"""Unit tests for the latest reports & GitHub Pages dashboard exporter."""
import json
from pathlib import Path

from scripts import build_dashboard


def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_build_dashboard_exports_reports_and_json_bundle(tmp_path):
    smoke_dir = tmp_path / "smoke-run"
    _write_json(smoke_dir / "smoke_report.json", {
        "schema_version": 1,
        "run_id": "smoke-unit",
        "execution_mode": "npu_only",
        "conclusion": "PASS",
        "environment": {
            "probe": {
                "npu_available": True,
                "device_count": 8,
                "models": ["Ascend950DT_9582"] * 8,
                "torch": "2.10.0+cpu",
                "torch_npu": "2.10.0.post7",
                "hbm_bytes": [98515812352] * 8,
            },
            "capture": {
                "host": "test-node",
                "platform": "Linux",
                "python": "3.12.16",
                "cann_version": "9.2.1",
                "driver_version": "25.1.rc3",
                "git_commit": "abcdef1234567890",
            },
        },
        "stage1": {"passed": True, "categories": {"collective": {"total": 1, "passed": 1, "failed": 0, "blocked": 0, "ok": True}}},
        "coverage": {
            "operator_coverage": {"passed": 1, "total": 2},
            "level_coverage": {"covered": 5, "total": 5},
            "path_coverage": {"covered": 15, "total": 15},
            "levels": [],
        },
        "counts": {"PASSED": 1, "BLOCKED_PLATFORM": 1},
        "gaps": [],
        "operators": [
            {
                "operator": "alltoall_hccl", "family": "hccl", "level": "L1",
                "case": "COMM-001", "ep_size": 8, "direction": "both",
                "bucket": "PASSED", "reason": "", "readiness": "READY",
            },
            {
                "operator": "dispatch_ffn_combine_sglang", "family": "sglang", "level": "L3",
                "case": "MOE-001", "ep_size": 8, "direction": "forward",
                "bucket": "BLOCKED_PLATFORM", "reason": "Atlas A3 only",
                "readiness": "UNSUPPORTED_PLATFORM",
            },
        ],
    })
    (smoke_dir / "smoke_report.md").write_text("# smoke\n", encoding="utf-8")
    _write_json(smoke_dir / "baseline_results" / "hw" / "metrics.json", {
        "task_id": "HW-004-1", "case_id": "HW-004", "category": "collective",
        "operation": "alltoall", "status": "passed",
        "case_parameters": {"variant": "default", "message_bytes": 1048576},
        "latency": {"p50": 0.167, "p95": 0.18, "rank_max": [0.167] * 10},
    })

    bench_dir = tmp_path / "ep8-decode-unit"
    _write_json(bench_dir / "reports" / "benchmark_summary.json", {
        "schema_version": 1,
        "run_id": "ep8-decode-unit",
        "status_counts": {"passed": 1, "unsupported": 1},
        "results": [
            {
                "task_id": "MOE-001-1", "case_id": "MOE-001", "suite_id": "decode",
                "backend_id": "alltoall_hccl", "benchmark_level": "L3",
                "operation": "moe_forward", "ep_size": 8, "status": "passed",
                "execution_type": "communication_plus_gmm",
                "environment": {"git_commit": "7da02109f6f4441dfb5824feab1e6db1d77b8df0", "driver_version": "25.1.rc3"},
                "workload": {"hidden_size": 7168, "intermediate_size": 3072, "num_experts": 24, "top_k": 6, "dtype": "bfloat16", "tokens_per_rank": [16] * 8},
                "case_parameters": {"variant": "default"},
                "latency": {"p50": 2.595, "p95": 2.71, "p99": 2.9, "rank_max": [2.6] * 50, "imbalance_ratio": 1.02},
                "throughput": {"global_source_tokens_per_second": 49325.0, "tokens_per_second_per_rank": 6165.6},
                "compute": {"effective_tflops": 39.1},
                "completion": {"level": "remote_visible"},
            },
            {
                "task_id": "MOE-001-2", "case_id": "MOE-001", "suite_id": "decode",
                "backend_id": "dispatch_ffn_combine_sglang", "benchmark_level": "L3",
                "operation": "moe_forward", "ep_size": 8, "status": "unsupported",
            },
        ],
    })
    _write_json(bench_dir / "analysis" / "results.json", {
        "comparison_details": {
            "groups": [{
                "comparison": True, "case_id": "MOE-001", "level": "L3", "operation": "moe_forward",
                "variant": "default", "timing": "output_ready", "spread_ratio": 1.5,
                "members": [
                    {"backend": "alltoall_hccl", "execution_type": "communication_plus_gmm",
                     "numeric_path": "bf16", "p50_ms": 2.595, "p95_ms": 2.71, "tokens_per_second": 49325.0},
                ],
            }],
        },
    })
    (bench_dir / "reports" / "benchmark_report.md").write_text("# report\n", encoding="utf-8")
    (bench_dir / "reports" / "benchmark_summary.csv").write_text("task_id\nMOE-001-1\n", encoding="utf-8")

    out_reports = tmp_path / "out_reports"
    out_docs = tmp_path / "out_docs"
    payload = build_dashboard.build_dashboard(smoke_dir, [bench_dir], out_reports, out_docs)

    assert payload["summary"]["smoke_passed_operators"] == 1
    assert payload["summary"]["unique_passed_operators"] == 1
    assert payload["summary"]["total_benchmark_passed"] == 1
    assert payload["environment"]["git_commit"] == "7da02109f6f4441dfb5824feab1e6db1d77b8df0"
    assert len(payload["smoke"]["l0_metrics"]) == 1
    assert len(payload["runs"][0]["comparison_groups"]) == 1
    assert len(payload["runs"][0]["comparison_groups"][0]["entries"]) == 1
    assert (out_reports / "README.md").is_file()
    assert (out_reports / "smoke" / "smoke_report.md").is_file()
    assert (out_reports / "benchmarks" / "ep8-decode-unit" / "benchmark_report.md").is_file()
    assert (out_docs / "data" / "latest.json").is_file()
    assert (out_docs / "data" / "latest.js").is_file()
    assert "window.__ASCEND_EP_DATA__" in (out_docs / "data" / "latest.js").read_text(encoding="utf-8")
