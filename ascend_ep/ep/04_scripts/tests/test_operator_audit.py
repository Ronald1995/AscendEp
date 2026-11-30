"""The implementation audit is derived data and must not drift from the code.

`scripts/operator_audit.py` reads every operator's measured path and compares it with
the registry's `implementation` declaration.  Two properties are pinned here:

* no operator's measured path contradicts its declared compute implementation (the
  report's own verdicts contain no FAIL), and
* the committed report/JSON is what the current tree produces, so a code change that
  reintroduces a per-expert Linear loop into a `shared_gmm` adapter fails a test
  instead of silently invalidating the audit.
"""
import json
import subprocess
import sys

import pytest

from common.registry import ROOT

REPORTS = ROOT.parent.parent / "reports"
AUDIT = ROOT / "scripts" / "operator_audit.py"
JSON_PATH = REPORTS / "operator_implementation_audit.json"


@pytest.fixture(scope="module")
def audit():
    assert AUDIT.is_file(), "scripts/operator_audit.py is missing"
    completed = subprocess.run([sys.executable, str(AUDIT), "--check"],
                               cwd=ROOT, capture_output=True, text=True, timeout=300)
    return completed


def test_the_audit_is_up_to_date_and_has_no_failure(audit):
    assert audit.returncode == 0, (audit.stdout, audit.stderr)
    assert "up to date" in audit.stdout


def test_every_operator_is_classified(audit):
    payload = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert payload["evidence_class"] == "static"
    assert payload["verdict_counts"]["FAIL"] == 0, payload["verdict_counts"]
    assert len(payload["operators"]) == 35
    for operator, entry in payload["operators"].items():
        assert entry["execution_type"], operator
        assert entry["evidence"]["verdict"].startswith(("PASS", "WARN")), operator


def test_a_shared_gmm_operator_has_no_per_expert_linear_loop(audit):
    payload = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    shared = [operator for operator, entry in payload["operators"].items()
              if (entry["evidence"].get("measured_files") is not None
                  and entry["execution_type"] == "communication_plus_gmm")]
    assert shared, "no communication_plus_gmm operator was audited"
    for operator in shared:
        evidence = payload["operators"][operator]["evidence"]
        assert not evidence["per_expert_linear"], (operator, evidence["per_expert_linear"])
        assert evidence["grouped_matmul"], operator


def test_the_overlap_matrix_covers_every_operator(audit):
    payload = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    matrix = payload["overlap_capability_matrix"]
    assert len(matrix) == len(payload["operators"])
    for row in matrix:
        assert row["measurement_method"] in {"serial_vs_overlap", "profiler_timeline", "none"}
        if row["capability"]:
            assert row["measurement_method"] != "none"
        else:
            assert row["measurement_method"] == "none"
        assert row["reason"]
