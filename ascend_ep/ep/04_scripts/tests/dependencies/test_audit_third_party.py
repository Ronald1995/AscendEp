"""The upstream audit never invents a verdict and never moves a pin.

Every test hands the audit a fake git remote: no network, no checkout, no repository
mutation -- only the classification and the report formats are under test.
"""
import json

import pytest

from scripts import audit_third_party as audit

SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40


class FakeRunner:
    """The subset of GitRunner the audit uses, driven by dictionaries."""

    def __init__(self, heads=None, tags=None, default=None, unreachable=(), deep=None):
        self._heads = heads or {}
        self._tags = tags or {}
        self._default = default or {}
        self._unreachable = set(unreachable)
        self._deep = deep or {}

    def heads(self, url):
        if url in self._unreachable:
            raise audit.AuditError(f"cannot reach {url}")
        return self._heads.get(url, {})

    def tags(self, url):
        if url in self._unreachable:
            raise audit.AuditError(f"cannot reach {url}")
        return self._tags.get(url, {})

    def default_branch(self, url):
        return self._default.get(url)

    def mirror(self, url, name):
        return self._deep.get(url)

    def has_commit(self, repo, sha):
        return True

    def commit_date(self, repo, sha):
        return "2026-01-01T00:00:00+00:00"

    def ahead_behind(self, repo, base, head):
        return {"ahead": 0, "behind": 1}


def catalogue(**sources):
    return {"sources": sources}


def source(upstream="u", commit=SHA_A, **extra):
    entry = {"upstream": upstream, "commit": commit, "dependencies": ["dep"]}
    entry.update(extra)
    return entry


def test_pin_equal_to_branch_head_is_current():
    report = audit.audit(catalogue(dep=source(branch="main")),
                         runner=FakeRunner(heads={"u": {"main": SHA_A}}))
    row = report["sources"][0]
    assert row["status"] == audit.OK
    assert row["latest_upstream"]["commit"] == SHA_A


def test_pin_behind_branch_is_lagging_without_deep():
    report = audit.audit(catalogue(dep=source(branch="main")),
                         runner=FakeRunner(heads={"u": {"main": SHA_B}}))
    assert report["sources"][0]["status"] == audit.PIN_UNVERIFIED
    assert report["sources"][0]["difference"]["measured"] is False


def test_release_pin_is_reported_separately_from_branch_head():
    report = audit.audit(
        catalogue(dep=source(commit=SHA_A, tag="v1.0.0")),
        runner=FakeRunner(heads={"u": {"main": SHA_B}},
                          tags={"u": {"v1.0.0": SHA_A, "v0.9.0": SHA_C}},
                          default={"u": "main"}))
    row = report["sources"][0]
    assert row["status"] == audit.RELEASE_PINNED
    assert row["latest_release"] == {"tag": "v1.0.0", "commit": SHA_A}
    assert row["branch_source"] == "upstream default"


def test_unpinned_source_is_not_audited_as_current():
    report = audit.audit(catalogue(dep=source(commit=None)), runner=FakeRunner())
    assert report["sources"][0]["status"] == audit.UNPINNED
    assert report["sources"][0]["latest_upstream"]["commit"] is None


def test_short_sha_is_never_a_pin():
    report = audit.audit(catalogue(dep=source(commit="83252a5")), runner=FakeRunner())
    assert report["sources"][0]["status"] == audit.UNPINNED


def test_unreachable_upstream_is_unknown_not_ok():
    report = audit.audit(catalogue(dep=source()), runner=FakeRunner(unreachable={"u"}))
    row = report["sources"][0]
    assert row["status"] == audit.UNKNOWN
    assert "cannot reach" in row["reason"]


def test_missing_branch_is_reported_by_name():
    report = audit.audit(catalogue(dep=source(branch="dev_npu")),
                         runner=FakeRunner(heads={"u": {"main": SHA_A}}))
    assert report["sources"][0]["status"] == audit.BRANCH_MISSING


def test_latest_release_ignores_prereleases_and_branches():
    tags = {"v1.8.0": SHA_A, "v1.9.0-rc.1": SHA_B, "master": SHA_C, "v2.0": SHA_A}
    assert audit.latest_release(tags) == ("v2.0", SHA_A)


def test_release_tag_pattern_lets_a_project_name_its_own_scheme():
    tags = {"core_v0.12.1": SHA_A, "core_v0.20.1": SHA_B, "23.06": SHA_C}
    assert audit.latest_release(tags, r"^core_v\d+\.\d+\.\d+$") == ("core_v0.20.1", SHA_B)


def test_deep_mode_measures_difference():
    runner = FakeRunner(heads={"u": {"main": SHA_B}}, deep={"u": "/tmp/cache"})
    report = audit.audit(catalogue(dep=source(branch="main")), runner=runner, deep=True)
    row = report["sources"][0]
    assert row["difference"] == {"ahead": 0, "behind": 1, "measured": True}
    assert row["pin_exists"] is True


def test_candidates_are_pending_and_keep_the_current_pin():
    report = audit.audit(catalogue(dep=source(branch="main")),
                         runner=FakeRunner(heads={"u": {"main": SHA_B}}))
    text = audit.render_candidates(report)
    assert f"current_pin: {SHA_A}" in text
    assert "decision: pending" in text
    assert "build: pending" in text
    # The candidate file never claims the new commit is the answer.
    assert "candidate_upgrade:\n      commit: null" in text


def test_up_to_date_sources_are_a_baseline_snapshot_not_a_candidate():
    """Every pinned source keeps a row (the file is also the baseline snapshot), but an
    unchanged pin stays `status: OK` with `candidate_upgrade.commit: null` -- it is never
    promoted to an upgrade candidate."""
    report = audit.audit(catalogue(dep=source(branch="main")),
                         runner=FakeRunner(heads={"u": {"main": SHA_A}}))
    text = audit.render_candidates(report)
    assert "candidates:" in text
    assert "  dep:" in text
    assert f"current_pin: {SHA_A}" in text
    assert "status: OK" in text
    assert "candidate_upgrade:\n      commit: null" in text


def test_reports_are_written_and_json_round_trips(tmp_path):
    report = audit.audit(catalogue(dep=source(branch="main")),
                         runner=FakeRunner(heads={"u": {"main": SHA_B}}))
    written = audit.write(report, tmp_path, tmp_path / "candidates.yaml")
    names = {path.name for path in written}
    assert names == {"dependency_audit.md", "dependency_audit.json", "candidates.yaml"}
    payload = json.loads((tmp_path / "dependency_audit.json").read_text(encoding="utf-8"))
    assert payload["sources"][0]["source"] == "dep"
    assert "| dependency |" in (tmp_path / "dependency_audit.md").read_text(encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
