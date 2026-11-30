"""The dependency audit: the real repository passes, synthetic drift FAILs.

Two kinds of test live here, and the split is deliberate:

* **the real repository** -- the Megatron split (``megatron`` = Core 0.20.0 for the
  pure-Megatron operators, ``megatron-mindspeed`` = Core 0.12.1 for MindSpeed) must be
  visible in the manifest, the generated catalogue, ``environments/map.yaml`` and the four
  operator READMEs, and ``audit(load_context())`` must report no FAIL.  These tests fail
  when the pins drift, which is the whole point of the audit;
* **synthetic trees** -- a hand-written manifest/environment/doc in ``tmp_path`` must be
  reported as FAIL, so a green run means "the checks ran and found nothing", not "the
  checks are asleep".

Nothing here touches a device, a network or a venv.
"""
from pathlib import Path
import json
import sys

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[2]
PACKAGE = SCRIPTS.parent.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from common import registry as operator_registry          # noqa: E402
from scripts import dependency_audit as audit            # noqa: E402
from scripts import source_catalog                       # noqa: E402

MEGATRON_COMMIT = "685fb8bd970185e9ac3283fe32a5d6667bf4b268"
MEGATRON_MINDSPEED_COMMIT = "a845aa7e12b3a117e24c2352b9e3e60bad2e3a17"
MINDSPEED_COMMIT = "81570f17ee091e783fa68428c04fa536da122dc1"
PURE_OPERATORS = ("allgather_megatron", "alltoall_megatron")
MINDSPEED_OPERATORS = ("allgather_overlap_mindspeed", "hierarchical_alltoallv_mindspeed")


# --------------------------------------------------------------------------- helpers --
@pytest.fixture(scope="module")
def context():
    return audit.load_context()


@pytest.fixture(scope="module")
def result(context):
    return audit.audit(context)


def dependency(context, identifier):
    return context.dependencies[identifier]


def synthetic(manifest=None, **overrides):
    """A Context with only what a check needs -- no implicit repository state."""
    options = dict(root=SCRIPTS, package=PACKAGE, manifest=manifest or {"dependencies": []},
                   operators={}, assignments={}, closures={}, environments={}, template="",
                   docs=[], install_paths=[], requirement_files=[], auxiliary_tables=[])
    options.update(overrides)
    return audit.Context(**options)


#: The checks moved to stable DEP ids; the older tests name them by their legacy letter.
#: One letter may now be folded into a DEP id (c/i -> DEP-001, e/f/g -> DEP-007), so the
#: helper accepts either the id or the old name.
LEGACY_IDS = {"a.": "DEP-001", "b.": "DEP-002", "c.": "DEP-001", "d.": "DEP-003",
              "e.": "DEP-007", "f.": "DEP-007", "g.": "DEP-007", "h.": "DEP-010",
              "i.": "DEP-001"}


def status_of(result, key):
    for item in result:
        if item["check"] == key or item["check"].startswith(key):
            return item["status"], item
    mapped = LEGACY_IDS.get(key)
    if mapped:
        for item in result:
            if item["check"] == mapped:
                return item["status"], item
    raise AssertionError(f"no check {key!r} in {[item['check'] for item in result]}")


# ------------------------------------------------------------- the real repository --
def test_the_audit_reports_no_failure_on_this_repository(result):
    failures = [item for item in result["checks"] if item["status"] == audit.FAIL]
    assert failures == [], "\n".join(
        line for item in failures for line in [item["check"]] + item["details"])
    assert result["counts"][audit.PASS] >= 7, result["counts"]
    assert result["verdict"] in (audit.PASS, audit.WARNING)


def test_the_manifest_declares_the_two_megatron_revisions(context):
    megatron = dependency(context, "megatron")
    assert megatron["version"] == "0.20.0"
    assert megatron["release_tag"] == "core_v0.20.0"
    assert megatron["commit"] == MEGATRON_COMMIT
    assert megatron["environment"] == "megatron_core"
    assert megatron["install_spec"]["source"]["directory"] == "Megatron-LM-0.20.0"
    assert megatron["pin"]["kind"] == "release_tag"
    assert sorted(megatron["required_by"]) == sorted(f"operator:{name}" for name in PURE_OPERATORS)

    mindspeed_megatron = dependency(context, "megatron-mindspeed")
    assert mindspeed_megatron["version"] == "0.12.1"
    assert mindspeed_megatron["release_tag"] == "core_v0.12.1"
    assert mindspeed_megatron["commit"] == MEGATRON_MINDSPEED_COMMIT
    assert mindspeed_megatron["environment"] == "mindspeed"
    assert mindspeed_megatron["install_spec"]["source"]["directory"] == "Megatron-LM-r0.12.1"
    assert sorted(mindspeed_megatron["required_by"]) == \
        sorted(f"operator:{name}" for name in MINDSPEED_OPERATORS)

    # The two revisions share the module name, so they must be declared as conflicts.
    assert "megatron-mindspeed" in megatron["conflicts"]
    assert "megatron" in mindspeed_megatron["conflicts"]

    # MindSpeed itself did not change version, only environment.
    mindspeed = dependency(context, "mindspeed")
    assert mindspeed["commit"] == MINDSPEED_COMMIT
    assert mindspeed["environment"] == "mindspeed"


def test_no_operator_requires_both_megatron_revisions(context):
    for operator_id in (*PURE_OPERATORS, *MINDSPEED_OPERATORS):
        required = [identifier for identifier, entry in context.dependencies.items()
                    if f"operator:{operator_id}" in (entry.get("required_by") or ())
                    and "megatron" in (entry.get("modules") or ())]
        assert required == ["megatron"] if operator_id in PURE_OPERATORS else \
            required == ["megatron-mindspeed"], (operator_id, required)
        reachable = audit.reachable_environments(operator_id, context)
        assert len([name for name in reachable
                    if name in ("megatron_core", "mindspeed")]) == 1, (operator_id, reachable)


def test_the_environment_map_pins_the_two_families(context):
    assert context.environments["megatron_core"]["isolated"] is True
    assert context.environments["megatron_core"]["inherits"] == "base"
    assert "mindspeed" in context.environments["megatron_core"]["conflicts_with"]
    assert context.environments["mindspeed"]["isolated"] is True
    assert "megatron_core" in context.environments["mindspeed"]["conflicts_with"]
    assert sorted(context.environments["mindspeed"]["members"]) == \
        ["megatron-mindspeed", "mindspeed"]
    # `base` installs no Megatron at all, so `import megatron` can only be the family's pin.
    base_members = set(context.environments["base"].get("members") or ())
    assert not {identifier for identifier in base_members
                if "megatron" in (context.dependencies.get(identifier, {}).get("modules") or ())}
    for operator_id in PURE_OPERATORS:
        assert context.assignments[operator_id] == "megatron_core"
        assert context.closures[operator_id] == "megatron_core"
    for operator_id in MINDSPEED_OPERATORS:
        assert context.assignments[operator_id] == "mindspeed"
        assert context.closures[operator_id] == "mindspeed"


def test_the_generated_catalogue_lists_both_checkouts(context):
    catalogue = source_catalog.build(context.manifest)
    pure = catalogue["sources"]["megatron-lm"]
    mindspeed = catalogue["sources"]["megatron-lm-mindspeed"]
    assert (pure["commit"], pure["tag"], pure["directory"], pure["environment"]) == \
        (MEGATRON_COMMIT, "core_v0.20.0", "Megatron-LM-0.20.0", "megatron_core")
    assert (mindspeed["commit"], mindspeed["tag"], mindspeed["directory"],
            mindspeed["environment"]) == \
        (MEGATRON_MINDSPEED_COMMIT, "core_v0.12.1", "Megatron-LM-r0.12.1", "mindspeed")
    assert pure["operators"] == list(PURE_OPERATORS)
    assert mindspeed["operators"] == sorted(MINDSPEED_OPERATORS)
    assert source_catalog.check(context.manifest,
                                source_catalog.catalogue_path(context.manifest,
                                                              context.package))["state"] == \
        source_catalog.FRESH


def test_the_operator_readmes_state_the_real_pins(context):
    expectations = {
        "allgather_megatron": (MEGATRON_COMMIT, "megatron_core", "Megatron Core 0.20.0",
                               MEGATRON_MINDSPEED_COMMIT),
        "alltoall_megatron": (MEGATRON_COMMIT, "megatron_core", "Megatron Core 0.20.0",
                              MEGATRON_MINDSPEED_COMMIT),
        "allgather_overlap_mindspeed": (MINDSPEED_COMMIT, "mindspeed", "Megatron Core 0.12.1",
                                        MEGATRON_MINDSPEED_COMMIT),
        "hierarchical_alltoallv_mindspeed": (MINDSPEED_COMMIT, "mindspeed",
                                             "Megatron Core 0.12.1", MEGATRON_MINDSPEED_COMMIT),
    }
    for operator_id, needles in expectations.items():
        text = (SCRIPTS / "operators" / operator_id / "README.md").read_text(encoding="utf-8")
        for needle in needles:
            assert needle in text, f"{operator_id}/README.md does not state {needle!r}"
        assert "dependencies/manifest.yaml" in text, operator_id


def test_the_skill_maps_operators_to_environments():
    text = (PACKAGE.parent / ".agents" / "skills" / "ascend-ep-benchmark"
            / "SKILL.md").read_text(encoding="utf-8")
    for needle in ("megatron_core", "mindspeed", "megatron-mindspeed",
                   "is the only place a dependency version",
                   "a full benchmark groups operators by environment",
                   "a failed run prints the environment it actually used",
                   "dependency_audit.py"):
        assert needle in text, f"SKILL.md does not state {needle!r}"


def test_the_cli_contract(tmp_path, capsys):
    assert audit.main(["--check"]) == 0
    machine = tmp_path / "audit.json"
    assert audit.main(["--check", "--json", str(machine)]) == 0
    payload = json.loads(machine.read_text(encoding="utf-8"))
    assert payload["verdict"] in (audit.PASS, audit.WARNING)
    for key in ("dependencies", "conflicts", "fix_log", "cannot_verify", "checks"):
        assert payload[key], key
    tested = {row["dependency"] for row in payload["dependencies"]}
    declared = {entry["id"] for entry in yaml.safe_load(
        (SCRIPTS / "dependencies" / "manifest.yaml").read_text(encoding="utf-8"))["dependencies"]}
    assert tested == declared, "the report must cover every manifest dependency"
    assert "summary:" in capsys.readouterr().out

    with pytest.raises(SystemExit) as caught:
        audit.main(["--not-an-option"])
    assert caught.value.code == 2


def test_the_checked_in_report_covers_every_dependency(context):
    machine = PACKAGE / "reports" / audit.REPORT_JSON
    markdown = PACKAGE / "reports" / audit.REPORT_MD
    assert machine.is_file() and markdown.is_file(), "run --write-report"
    payload = json.loads(machine.read_text(encoding="utf-8"))
    assert {row["dependency"] for row in payload["dependencies"]} == set(context.dependencies)
    text = markdown.read_text(encoding="utf-8")
    for heading in ("## A. Dependency table", "## B. Version-conflict table",
                    "## C. Fix log", "## D. Cannot verify", "## E. Runtime matrix",
                    "## F. Not verified here"):
        assert heading in text, heading


def test_the_report_carries_the_dep_table_and_runtime_matrix(context, result):
    """Every finding is addressable by id, and an unprobed environment is listed, not hidden."""
    report = audit.build_report(result, context)
    assert [row["id"] for row in report["dep_table"]] == \
        [item["check"] for item in result["checks"]]
    assert [row["id"] for row in report["dep_table"]] == \
        [f"DEP-{number:03d}" for number in range(1, 13)]
    for row in report["dep_table"]:
        assert row["status"] in audit.STATUSES
        assert row["title"]
        assert isinstance(row["details"], int)
    # No runtime was requested for this context: the matrix is empty and the runtime
    # checks are BLOCKED.
    assert report["runtime_matrix"] == []
    blocked = {row["area"] for row in report["not_verified"]
               if row["status"] in (audit.BLOCKED, audit.SKIP)}
    assert any(area.startswith("DEP-005") for area in blocked)
    assert any(area.startswith("DEP-006") for area in blocked)
    rendered = audit.render_report(report)
    assert "| id | title | status | summary | details |" in rendered
    assert "## F. Not verified here" in rendered


# ------------------------------------------------------------------ check a: drift --
def test_an_operator_link_without_a_registry_entry_fails():
    manifest = {"dependencies": [
        {"id": "megatron", "environment": "base", "required_by": ["operator:ghost"]}]}
    result = [audit.check_required_by(synthetic(manifest, environments={"base": {}}))]
    status, item = status_of(result, "a.")
    assert status == audit.FAIL
    assert any("ghost" in line for line in item["details"])


def test_a_dependency_the_operator_cannot_reach_fails():
    manifest = {"dependencies": [
        {"id": "megatron", "environment": "megatron_core",
         "required_by": ["operator:alltoall_hccl"]}]}
    context = synthetic(manifest,
                        operators={"alltoall_hccl": {"environment": "operator_alltoall_hccl",
                                                     "lock_reference": ["megatron"]}},
                        assignments={"alltoall_hccl": "operator_alltoall_hccl"},
                        closures={"alltoall_hccl": "base"},
                        environments={"base": {}, "megatron_core": {"inherits": "base"}})
    status, item = status_of([audit.check_required_by(context)], "a.")
    assert status == audit.FAIL
    assert any("cannot reach" in line for line in item["details"])


def test_a_registry_environment_that_disagrees_with_the_map_fails():
    manifest = {"dependencies": []}
    context = synthetic(manifest,
                        operators={"op": {"environment": "megatron_core", "lock_reference": []}},
                        assignments={"op": "mindspeed"}, closures={"op": "mindspeed"},
                        environments={"mindspeed": {}, "megatron_core": {}})
    status, item = status_of([audit.check_required_by(context)], "a.")
    assert status == audit.FAIL
    assert any("map.yaml" in line for line in item["details"])


def test_lock_reference_must_match_required_by_both_ways():
    manifest = {"dependencies": [
        {"id": "megatron", "environment": "megatron_core",
         "required_by": ["operator:op"]},
        {"id": "numpy", "environment": "megatron_core", "required_by": []}]}
    context = synthetic(manifest,
                        operators={"op": {"environment": "megatron_core",
                                          "lock_reference": ["numpy"]}},
                        assignments={"op": "megatron_core"}, closures={"op": "megatron_core"},
                        environments={"megatron_core": {}})
    status, item = status_of([audit.check_required_by(context)], "a.")
    assert status == audit.FAIL
    joined = "\n".join(item["details"])
    assert "lock_reference names 'numpy'" in joined
    assert "required_by names 'megatron'" in joined


def test_an_unreadable_registry_is_a_failure_not_a_crash():
    context = synthetic({"dependencies": []}, registry_error="ValueError: nope")
    status, item = status_of([audit.check_required_by(context)], "a.")
    assert status == audit.FAIL
    assert "ValueError: nope" in " ".join(item["details"])


# -------------------------------------------------------- check b: environments ----
def test_an_unknown_dependency_environment_fails():
    manifest = {"dependencies": [{"id": "megatron", "environment": "nope"}]}
    context = synthetic(manifest, environments={"base": {"schema_version": 1, "id": "base",
                                                         "title": "b", "isolated": False,
                                                         "python": ">=3.10"}})
    status, item = status_of([audit.check_environments(context)], "b.")
    assert status == audit.FAIL
    assert any("nope" in line for line in item["details"])


def test_a_requirement_file_that_does_not_exist_fails(tmp_path):
    environment = {"schema_version": 1, "id": "mindspeed", "title": "m", "isolated": True,
                   "python": ">=3.10", "inherits": "base", "requirements": ["python/nope.txt"]}
    context = synthetic({"dependencies": []}, root=tmp_path,
                        environments={"mindspeed": environment,
                                      "base": {"schema_version": 1, "id": "base",
                                               "title": "b", "isolated": False,
                                               "python": ">=3.10"}})
    status, item = status_of([audit.check_environments(context)], "b.")
    assert status == audit.FAIL
    assert any("python/nope.txt" in line for line in item["details"])


def test_an_asymmetric_conflict_fails():
    environments = {
        "megatron_core": {"schema_version": 1, "id": "megatron_core", "title": "m",
                          "isolated": True, "python": ">=3.12", "inherits": "base",
                          "conflicts_with": ["mindspeed"]},
        "mindspeed": {"schema_version": 1, "id": "mindspeed", "title": "s", "isolated": True,
                      "python": ">=3.10", "inherits": "base", "conflicts_with": []},
        "base": {"schema_version": 1, "id": "base", "title": "b", "isolated": False,
                 "python": ">=3.10"},
    }
    context = synthetic({"dependencies": []}, environments=environments)
    status, item = status_of([audit.check_environments(context)], "b.")
    assert status == audit.FAIL
    assert any("not reciprocal" in line for line in item["details"])


# ---------------------------------------------------------- check c/d: checkouts ---
def test_a_stale_generated_catalogue_fails(tmp_path):
    manifest = {"dependencies": [], "source_catalog": {"generated": "third_party/sources.yaml"},
                "vocabulary": {}}
    package = tmp_path / "package"
    (package / "third_party").mkdir(parents=True)
    (package / "third_party" / "sources.yaml").write_text("schema_version: 1\nsources: {}\n",
                                                          encoding="utf-8")
    context = synthetic(manifest, package=package)
    status, item = status_of([audit.check_source_catalog(context)], "c.")
    assert status == audit.FAIL
    assert item["details"]


def test_a_missing_catalog_is_reported_not_crashed(tmp_path):
    manifest = {"dependencies": []}
    context = synthetic(manifest, package=tmp_path)
    status, _item = status_of([audit.check_source_catalog(context)], "c.")
    assert status == audit.FAIL


def test_two_commits_in_one_checkout_directory_fail():
    manifest = {"dependencies": [
        {"id": "one", "environment": "base", "modules": ["m"],
         "install_spec": {"source": {"url": "https://example.invalid/r", "directory": "R",
                                     "pin": {"kind": "commit", "value": "a" * 40}}},
         "pin": {"kind": "commit", "value": "a" * 40}, "commit": "a" * 40},
        {"id": "two", "environment": "base", "modules": ["m2"],
         "install_spec": {"source": {"url": "https://example.invalid/r", "directory": "R",
                                     "pin": {"kind": "commit", "value": "b" * 40}}},
         "pin": {"kind": "commit", "value": "b" * 40}, "commit": "b" * 40}]}
    status, item = status_of([audit.check_checkouts(synthetic(manifest))], "d.")
    assert status == audit.FAIL
    assert any("R" in line for line in item["details"])


def test_the_same_module_at_two_commits_in_one_environment_fails():
    manifest = {"dependencies": [
        {"id": "megatron", "environment": "base", "modules": ["megatron"],
         "commit": "a" * 40, "conflicts": []},
        {"id": "megatron-mindspeed", "environment": "base", "modules": ["megatron"],
         "commit": "b" * 40, "conflicts": []}]}
    status, item = status_of([audit.check_checkouts(synthetic(manifest, operators={}))], "d.")
    assert status == audit.FAIL
    joined = "\n".join(item["details"])
    assert "same interpreter" in joined
    assert "conflicts does not name" in joined


# ------------------------------------------------------------- check e: doc pins ---
def test_an_unknown_commit_in_a_document_fails(tmp_path):
    doc = tmp_path / "README.md"
    unknown = "0123456789abcdef0123456789abcdef01234567"
    doc.write_text(f"pinned at {unknown}\n", encoding="utf-8")
    context = synthetic({"dependencies": [{"id": "x", "commit": "a" * 40}]}, docs=[doc])
    status, item = status_of([audit.check_doc_commits(context)], "e.")
    assert status == audit.FAIL
    assert unknown in " ".join(item["details"])


def test_a_declared_pin_and_its_prefix_are_accepted(tmp_path):
    doc = tmp_path / "README.md"
    pinned = "685fb8bd970185e9ac3283fe32a5d6667bf4b268"
    doc.write_text(f"pinned at {pinned} (short {pinned[:7]})\n", encoding="utf-8")
    context = synthetic({"dependencies": [{"id": "megatron", "commit": pinned}]}, docs=[doc])
    status, _item = status_of([audit.check_doc_commits(context)], "e.")
    assert status == audit.PASS


def test_a_historical_revision_line_is_skipped(tmp_path):
    doc = tmp_path / "README.md"
    stale = "0123456789abcdef0123456789abcdef01234567"
    doc.write_text(f"the old {stale} is history; 685fb8bd970185e9ac3283fe32a5d6667bf4b268 "
                   f"is the pin\n", encoding="utf-8")
    context = synthetic({"dependencies": [{"id": "megatron",
                                           "commit": "685fb8bd970185e9ac3283fe32a5d6667bf4b268"}]},
                        docs=[doc])
    status, item = status_of([audit.check_doc_commits(context)], "e.")
    assert status == audit.PASS
    assert "historical revision" in item["summary"]


def test_a_decimal_is_not_a_commit_prefix(tmp_path):
    doc = tmp_path / "formatting.md"
    doc.write_text("three significant digits: `0.000123456` -> `0.000123`\n", encoding="utf-8")
    context = synthetic({"dependencies": []}, docs=[doc])
    status, _item = status_of([audit.check_doc_commits(context)], "e.")
    assert status == audit.PASS


# --------------------------------------------------------- check f: Megatron text --
def _megatron_context(tmp_path, readme_text, operator="allgather_megatron"):
    manifest = {"dependencies": [
        {"id": "megatron", "environment": "megatron_core", "modules": ["megatron"],
         "version": "0.20.0", "release_tag": "core_v0.20.0",
         "commit": MEGATRON_COMMIT, "required_by": [f"operator:{operator}"]},
        {"id": "megatron-mindspeed", "environment": "mindspeed", "modules": ["megatron"],
         "version": "core_r0.12.1", "release_tag": "core_v0.12.1",
         "commit": MEGATRON_MINDSPEED_COMMIT, "required_by": []},
        {"id": "mindspeed", "environment": "mindspeed", "modules": ["mindspeed"],
         "version": "core_r0.12.1", "commit": MINDSPEED_COMMIT, "required_by": []}]}
    directory = tmp_path / "operators" / operator
    directory.mkdir(parents=True)
    readme = directory / "README.md"
    readme.write_text(readme_text, encoding="utf-8")
    return synthetic(manifest, docs=[readme],
                     operators={operator: {"environment": "megatron_core",
                                           "lock_reference": ["megatron"]}},
                     assignments={operator: "megatron_core"},
                     closures={operator: "megatron_core"},
                     environments={"megatron_core": {"inherits": "base"},
                                   "mindspeed": {"inherits": "base"}, "base": {}})


def test_the_operator_own_revision_passes(tmp_path):
    context = _megatron_context(tmp_path, "Megatron Core 0.20.0 (tag `core_v0.20.0`)\n")
    status, _item = status_of([audit.check_megatron_versions(context)], "f.")
    assert status == audit.PASS


def test_a_pre_split_megatron_claim_fails(tmp_path):
    context = _megatron_context(tmp_path, "Megatron Core 0.12.0 is what this runs\n")
    status, item = status_of([audit.check_megatron_versions(context)], "f.")
    assert status == audit.FAIL
    assert "0.12.0" in " ".join(item["details"])


def test_the_other_family_revision_needs_to_be_attributed(tmp_path):
    bad = _megatron_context(tmp_path, "Megatron Core 0.12.1 is what this runs\n")
    status, _item = status_of([audit.check_megatron_versions(bad)], "f.")
    assert status == audit.FAIL

    good = _megatron_context(tmp_path / "qualified",
                             "Megatron Core 0.12.1 is the `mindspeed` family, not this one\n")
    status, _item = status_of([audit.check_megatron_versions(good)], "f.")
    assert status == audit.PASS


def test_a_readme_that_states_no_revision_warns(tmp_path):
    context = _megatron_context(tmp_path, "no revision here\n")
    status, item = status_of([audit.check_megatron_versions(context)], "f.")
    assert status == audit.WARNING
    assert any("states no Megatron revision" in line for line in item["details"])


# ------------------------------------------------------- check g: install paths ----
def test_a_contradicting_install_pin_fails(tmp_path):
    path = tmp_path / "install_deps.sh"
    path.write_text("pip install torch==2.6.0\n", encoding="utf-8")
    manifest = {"dependencies": [{"id": "torch", "version": "==2.10.0",
                                  "distribution_version": "2.10.0",
                                  "check": {"distribution": "torch"}}]}
    context = synthetic(manifest, install_paths=[path])
    status, item = status_of([audit.check_install_paths(context)], "g.")
    assert status == audit.FAIL
    assert any("torch==2.6.0" in line for line in item["details"])


def test_a_matching_install_pin_passes(tmp_path):
    path = tmp_path / "requirements.txt"
    path.write_text("torch==2.10.0\n", encoding="utf-8")
    manifest = {"dependencies": [{"id": "torch", "version": "==2.10.0",
                                  "check": {"distribution": "torch"}}]}
    status, _item = status_of([audit.check_install_paths(synthetic(manifest, install_paths=[path]))],
                              "g.")
    assert status == audit.PASS


def test_an_unknown_install_pin_warns(tmp_path):
    path = tmp_path / "requirements.txt"
    path.write_text("some-tool==1.2.3\n", encoding="utf-8")
    status, item = status_of([audit.check_install_paths(synthetic({"dependencies": []},
                                                                 install_paths=[path]))], "g.")
    assert status == audit.WARNING
    assert any("some-tool" in line for line in item["details"])


# -------------------------------------------------------------- check h: runtime --
def test_runtime_is_skipped_without_the_flag():
    status, item = status_of([audit.check_runtime(synthetic({"dependencies": []}))], "h.")
    assert status == audit.SKIP
    assert "--runtime" in item["summary"]


def test_runtime_mismatch_is_a_warning_and_strict_makes_it_fail():
    manifest = {"dependencies": [{"id": "pyyaml", "version": "==0.0.1",
                                  "distribution_version": "0.0.1",
                                  "check": {"type": "python_module", "module": "yaml",
                                            "distribution": "PyYAML"}}]}
    warning, _item = status_of(
        [audit.check_runtime(synthetic(manifest, runtime=True))], "h.")
    assert warning == audit.WARNING
    strict, item = status_of(
        [audit.check_runtime(synthetic(manifest, runtime=True, strict_runtime=True))], "h.")
    assert strict == audit.FAIL
    assert "!= declared 0.0.1" in " ".join(item["details"])


def test_runtime_reports_a_missing_module_as_a_warning():
    manifest = {"dependencies": [{"id": "megatron", "version": "0.20.0",
                                  "check": {"type": "python_module", "module": "megatron"}}]}
    status, item = status_of([audit.check_runtime(synthetic(manifest, runtime=True))], "h.")
    assert status == audit.WARNING
    assert any("not importable" in line for line in item["details"])


# ------------------------------------------------------- check i: auxiliary tables --
def test_a_stale_platform_support_commit_fails(tmp_path):
    table = tmp_path / "platform_support.yaml"
    table.write_text(yaml.safe_dump({"schema_version": 1, "dependencies": {
        "megatron": {"upstream": "https://example.invalid/m", "commit": "b" * 40,
                     "Ascend950": {"status": "documented"}}}}), encoding="utf-8")
    manifest = {"dependencies": [{"id": "megatron", "commit": "a" * 40,
                                  "source_url": "https://example.invalid/m"}]}
    status, item = status_of([audit.check_auxiliary_tables(synthetic(manifest,
                                                                     auxiliary_tables=[table]))],
                             "i.")
    assert status == audit.FAIL
    assert any("commit" in line for line in item["details"])


def test_a_distribution_row_must_agree_with_the_manifest(tmp_path):
    table = tmp_path / "distributions.yaml"
    table.write_text(yaml.safe_dump({"schema_version": 1, "distributions": {
        "numpy": {"package_name": "numpy", "import_modules": ["numpy"]}}}), encoding="utf-8")
    manifest = {"dependencies": [{"id": "numpy", "pin": {"kind": "pip"},
                                  "modules": ["numpy"], "version": "==2.2.6",
                                  "check": {"distribution": "numpy"}}]}
    ok, _item = status_of([audit.check_auxiliary_tables(
        synthetic(manifest, auxiliary_tables=[table]))], "i.")
    assert ok == audit.PASS

    broken = tmp_path / "distributions-broken.yaml"
    broken.write_text(yaml.safe_dump({"schema_version": 1, "distributions": {
        "numpy": {"package_name": "num-py", "import_modules": []}}}), encoding="utf-8")
    status, item = status_of([audit.check_auxiliary_tables(
        synthetic(manifest, auxiliary_tables=[broken]))], "i.")
    assert status == audit.FAIL
    assert any("package_name" in line or "module" in line for line in item["details"])


# ------------------------------------------------------- DEP-004: distribution names --
def _distribution_entry(identifier="deep-ep", modules=("deep_ep",), **extra):
    entry = {"id": identifier, "modules": list(modules),
             "kind": "native_build", "source_id": identifier,
             "install_spec": {"mode": "source"},
             "check": {"type": "python_module", "module": modules[0]}}
    entry.update(extra)
    return entry


def test_dep004_a_missing_distribution_is_a_failure():
    manifest = {"dependencies": [_distribution_entry()]}
    status, item = status_of(
        [audit.check_distribution_declarations(synthetic(manifest))], "DEP-004")
    assert status == audit.FAIL
    joined = " ".join(item["details"])
    assert "no check.distribution/package.distribution" in joined
    assert "deep_ep" in joined


def test_dep004_module_used_as_distribution_fails_when_the_package_block_disagrees():
    """``module: deep_ep, distribution: deep_ep`` vs the real wheel ``ascend-deepep``."""
    entry = _distribution_entry(
        check={"type": "python_module", "module": "deep_ep", "distribution": "deep_ep"},
        package={"distribution": "ascend-deepep", "modules": ["deep_ep"]})
    status, item = status_of(
        [audit.check_distribution_declarations(synthetic({"dependencies": [entry]}))],
        "DEP-004")
    assert status == audit.FAIL
    assert "module used as distribution" in " ".join(item["details"])


def test_dep004_an_explicit_mapping_passes_even_when_module_and_distribution_differ():
    entry = _distribution_entry(
        check={"type": "python_module", "module": "deep_ep",
               "distribution": "ascend-deepep"},
        package={"distribution": "ascend-deepep", "modules": ["deep_ep"]})
    status, _item = status_of(
        [audit.check_distribution_declarations(synthetic({"dependencies": [entry]}))],
        "DEP-004")
    assert status == audit.PASS


def test_dep004_a_source_build_that_names_its_module_as_distribution_warns():
    entry = _distribution_entry(
        identifier="fsdp-turbo", modules=("fsdp_turbo",),
        check={"type": "python_module", "module": "fsdp_turbo",
               "distribution": "fsdp_turbo"})
    status, item = status_of(
        [audit.check_distribution_declarations(synthetic({"dependencies": [entry]}))],
        "DEP-004")
    assert status == audit.WARNING
    assert any("package.distribution" in line for line in item["details"])


# ------------------------------------------------------------ DEP-008: candidates --
CANDIDATE_SHA = "a" * 40


def _candidate_manifest(identifier="pkg", sha=CANDIDATE_SHA):
    return {"dependencies": [{
        "id": identifier, "source_id": identifier, "environment": "base",
        "kind": "native_build", "modules": ["pkg_module"], "commit": sha,
        "pin": {"kind": "commit", "value": sha},
        "install_spec": {"source": {"url": "https://example.invalid/pkg", "directory": "Pkg",
                                    "pin": {"kind": "commit", "value": sha}}},
    }]}


def _candidates_file(tmp_path, rows):
    path = tmp_path / "candidates.yaml"
    path.write_text(yaml.safe_dump({"schema_version": 1, "candidates": rows}),
                    encoding="utf-8")
    return path


def test_dep008_a_matching_candidate_pin_passes(tmp_path):
    path = _candidates_file(tmp_path, {"pkg": {"current_pin": CANDIDATE_SHA}})
    context = synthetic(_candidate_manifest(), package=tmp_path, candidates=path)
    status, _item = status_of([audit.check_candidate_pins(context)], "DEP-008")
    assert status == audit.PASS


def test_dep008_a_stale_candidate_pin_fails(tmp_path):
    path = _candidates_file(tmp_path, {"pkg": {"current_pin": "b" * 40}})
    context = synthetic(_candidate_manifest(), package=tmp_path, candidates=path)
    status, item = status_of([audit.check_candidate_pins(context)], "DEP-008")
    assert status == audit.FAIL
    assert any("current_pin" in line and "!=" in line for line in item["details"])


def test_dep008_a_missing_candidate_row_fails(tmp_path):
    path = _candidates_file(tmp_path, {})
    context = synthetic(_candidate_manifest(), package=tmp_path, candidates=path)
    status, item = status_of([audit.check_candidate_pins(context)], "DEP-008")
    assert status == audit.FAIL
    assert any("no candidate row" in line for line in item["details"])


def test_dep008_a_missing_candidate_file_fails(tmp_path):
    context = synthetic(_candidate_manifest(), package=tmp_path,
                        candidates=tmp_path / "nope.yaml")
    status, _item = status_of([audit.check_candidate_pins(context)], "DEP-008")
    assert status == audit.FAIL


# ------------------------------------------------------------- DEP-009: conflicts --
def _conflict_context(conflicts, environments):
    manifest = {"dependencies": [
        {"id": "fork", "modules": ["deep_ep"], "environment": environments[0],
         "conflicts": conflicts[0]},
        {"id": "sgl", "modules": ["deep_ep"], "environment": environments[1],
         "conflicts": conflicts[1]}]}
    return synthetic(manifest, environments={
        environments[0]: {"conflicts_with": [environments[1]]},
        environments[1]: {"conflicts_with": [environments[0]]}})


def test_dep009_two_dependencies_installing_one_module_need_reciprocal_conflicts():
    context = _conflict_context(([], []), ("deep_ep_lueelu", "deep_ep_sglang"))
    status, item = status_of([audit.check_environment_conflicts(context)], "DEP-009")
    assert status == audit.FAIL
    joined = " ".join(item["details"])
    assert "conflicts does not name" in joined


def test_dep009_reciprocal_conflicts_and_environments_pass():
    context = _conflict_context((["sgl"], ["fork"]),
                                ("deep_ep_lueelu", "deep_ep_sglang"))
    status, _item = status_of([audit.check_environment_conflicts(context)], "DEP-009")
    assert status == audit.PASS


def test_dep009_an_environment_without_conflicts_with_fails():
    manifest = {"dependencies": [
        {"id": "fork", "modules": ["deep_ep"], "environment": "one", "conflicts": ["sgl"]},
        {"id": "sgl", "modules": ["deep_ep"], "environment": "two", "conflicts": ["fork"]}]}
    context = synthetic(manifest, environments={"one": {}, "two": {}})
    status, item = status_of([audit.check_environment_conflicts(context)], "DEP-009")
    assert status == audit.FAIL
    assert any("conflicts_with" in line for line in item["details"])


# ------------------------------------------------------------ DEP-011: submodules --
def test_dep011_a_short_submodule_pin_fails():
    entry = _candidate_manifest()["dependencies"][0]
    entry["submodules"] = {"third-party/shmem": "7af7bf4"}
    status, item = status_of(
        [audit.check_submodule_pins(synthetic({"dependencies": [entry]}))], "DEP-011")
    assert status == audit.FAIL
    assert "40-hex" in " ".join(item["details"])


def test_dep011_a_submodule_that_is_not_in_the_catalogue_fails():
    entry = _candidate_manifest()["dependencies"][0]
    # No install_spec.source means the source catalogue has no entry to carry the pin.
    entry.pop("install_spec")
    entry["submodules"] = {"third-party/shmem": "7" * 40}
    status, item = status_of(
        [audit.check_submodule_pins(synthetic({"dependencies": [entry]}))], "DEP-011")
    assert status == audit.FAIL
    assert any("missing from" in line for line in item["details"])


# --------------------------------------------------------------- DEP-012: CANN --
def _platform_support(tmp_path, table):
    path = tmp_path / "platform_support.yaml"
    path.write_text(yaml.safe_dump({"schema_version": 1, "dependencies": table}),
                    encoding="utf-8")
    return path


def _compat_context(tmp_path, table, supported_soc=("Ascend950",),
                    supported_cann=("9.0.0",), rows=None):
    manifest = {"dependencies": [{"id": "widget", "modules": [],
                                  "supported_soc": list(supported_soc),
                                  "supported_cann": list(supported_cann)}],
                "compatibility": {"rows": rows or [
                    {"id": "triple", "cann": "9.0.0", "torch": "2.10.0", "torch_npu": None,
                     "soc": ["Ascend950"], "status": "documented",
                     "evidence": "vendor release matrix"}]}}
    return synthetic(manifest, platform_support=_platform_support(tmp_path, table))


def test_dep012_validated_without_evidence_fails(tmp_path):
    context = _compat_context(tmp_path, {
        "widget": {"Ascend950": {"status": "validated"}}})
    status, item = status_of([audit.check_cann_compatibility(context)], "DEP-012")
    assert status == audit.FAIL
    assert any("without an evidence citation" in line for line in item["details"])


def test_dep012_tested_cann_without_repository_evidence_fails(tmp_path):
    context = _compat_context(tmp_path, {
        "widget": {"declared_cann": ["9.0.0"], "repository_tested_cann": ["9.0.0"],
                   "repository_evidence": None,
                   "Ascend950": {"status": "documented"}}})
    status, item = status_of([audit.check_cann_compatibility(context)], "DEP-012")
    assert status == audit.FAIL
    assert any("repository_evidence" in line for line in item["details"])


def test_dep012_documented_with_a_cann_mismatch_warns(tmp_path):
    context = _compat_context(tmp_path, {
        "widget": {"declared_cann": ["8.2.RC1"],
                   "Ascend950": {"status": "documented"}}})
    status, item = status_of([audit.check_cann_compatibility(context)], "DEP-012")
    assert status == audit.WARNING
    joined = " ".join(item["details"])
    assert "declared_cann" in joined and "9.0.0" in joined


def test_dep012_an_undocumented_soc_warns_and_is_never_promoted(tmp_path):
    context = _compat_context(tmp_path, {
        "widget": {"Ascend950": {"status": "undocumented"}}})
    status, item = status_of([audit.check_cann_compatibility(context)], "DEP-012")
    assert status == audit.WARNING
    assert any("undocumented" in line and "never promoted" in line
               for line in item["details"])


def test_dep012_a_probed_triple_without_evidence_fails(tmp_path):
    rows = [{"id": "triple", "cann": "9.0.0", "torch": "2.10.0", "torch_npu": None,
             "soc": ["Ascend950"], "status": "probed", "evidence": None}]
    context = _compat_context(tmp_path, {
        "widget": {"Ascend950": {"status": "documented"}}}, rows=rows)
    status, item = status_of([audit.check_cann_compatibility(context)], "DEP-012")
    assert status == audit.FAIL
    assert any("no evidence citation" in line for line in item["details"])
