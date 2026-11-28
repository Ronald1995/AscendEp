"""Offline installs: one cache, verified pins, and no network step at all.

The A5 host has no route to GitCode or GitHub, so ``--offline`` is the normal mode there.
The tests build a real cache out of real git repositories, point the *real planner* at it
and read the plan it produces -- a plan, not a YAML file.
"""
from copy import deepcopy
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[2]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from scripts import dependency_plan  # noqa: E402

MOONEP = ("npu-patch", "npu-patch-dedup", "moonep-runtime", "moonep-dedup-runtime")
#: Nothing in an offline plan may reach the network.
FORBIDDEN = ("git clone", "git fetch", "git pull", "--index-url", "pip download",
             "pip install --upgrade")


def _mini_manifest(manifest, commits):
    """The real manifest reduced to the four MoonEP dependencies, pinned to ``commits``.

    Keeping the real schema (vocabulary, categories, profiles, capability groups,
    environments) means the planner validates exactly what it validates in production.
    """
    entries = []
    for entry in manifest["dependencies"]:
        if entry["id"] not in MOONEP:
            continue
        entry = deepcopy(entry)
        commit = commits[entry["id"]]
        entry["commit"] = commit
        entry["pin"]["value"] = commit
        entry["install_spec"]["source"]["pin"]["value"] = commit
        entries.append(entry)
    tokens = {token for entry in entries for token in entry["required_by"]}
    return {
        "schema_version": manifest["schema_version"],
        "vocabulary": deepcopy(manifest["vocabulary"]),
        "categories": deepcopy(manifest["categories"]),
        "profiles": deepcopy(manifest["profiles"]),
        "capability_groups": [group for group in manifest["capability_groups"]
                              if group["id"] in tokens],
        "ownership": deepcopy(manifest["ownership"]),
        "dependencies": entries,
    }


def _options(cache):
    return {"offline": True, "source_cache": str(cache), "wheelhouse": None,
            "check_only": False, "environments": None}


def _commands(plan, environment):
    return " ".join(step["command"] for step in plan["steps"]
                    if step["environment"] == environment)


def _blocked(plan):
    return {item["dependency"]: item for item in plan["blocked"]}


def test_offline_sources_are_installable(manifest, repo_factory, planner_root, run_plan,
                                         tmp_path):
    """A prepared cache installs with no fetch, each branch at its own commit."""
    cache = tmp_path / "source-cache"
    npu = repo_factory("source-cache/MoonEP_dev_npu")
    npu_commit = npu.commit("dev_npu", **{"npu_patch/__init__.py": "VALUE = 1\n"})
    dedup = repo_factory("source-cache/MoonEP_dev_server_dedup")
    dedup_commit = dedup.commit("dev_server_dedup", **{"npu_patch/__init__.py": "VALUE = 2\n"})
    assert npu_commit != dedup_commit
    commits = {"npu-patch": npu_commit, "moonep-runtime": npu_commit,
               "npu-patch-dedup": dedup_commit, "moonep-dedup-runtime": dedup_commit}
    root = planner_root(_mini_manifest(manifest, commits))

    plan = dependency_plan.build_plan("communication", _options(cache), root=root)
    assert plan["mode"] == "offline"
    assert plan["source_cache"] == str(cache), "the plan must use the cache it was given"
    assert plan["blocked"] == [], plan["blocked"]

    # (a) no clone, no fetch, no download: an offline plan is a verification plan.
    assert [step for step in plan["steps"] if step["kind"] == "fetch"] == []
    for step in plan["steps"]:
        command = step["command"].lower()
        for forbidden in FORBIDDEN:
            assert forbidden not in command, step

    # (b) the two MoonEP environments resolve to their own, distinct commits.
    npu_commands = _commands(plan, "moonep_npu")
    dedup_commands = _commands(plan, "moonep_dedup")
    assert npu_commit in npu_commands and dedup_commit not in npu_commands
    assert dedup_commit in dedup_commands and npu_commit not in dedup_commands
    assert "MoonEP_dev_npu" in npu_commands
    assert "MoonEP_dev_server_dedup" in dedup_commands
    verify = [step for step in plan["steps"] if step["kind"] == "verify_cache"]
    assert {Path(step["target"]).name for step in verify} == {"MoonEP_dev_npu",
                                                             "MoonEP_dev_server_dedup"}

    # (c) advance the dedup checkout: the plan reports the blocked dependency with the
    # commit the manifest pins, and does not install from the wrong tree.
    moved = dedup.commit("moved on")
    assert moved != dedup_commit
    plan = dependency_plan.build_plan("communication", _options(cache), root=root)
    blocked = _blocked(plan)
    assert set(blocked) == {"moonep-dedup-runtime", "npu-patch-dedup"}, blocked
    for identifier in sorted(blocked):
        item = blocked[identifier]
        assert item["cause"] == "checkout-wrong-commit", item
        assert item["expected_commit"] == dedup_commit, item
        assert item["actual_commit"] == moved, item
        assert dedup_commit in item["reason"], item
        assert "MoonEP_dev_server_dedup" in item["reason"], item
    assert [step for step in plan["steps"]
            if step["environment"] == "moonep_dedup" and step["kind"] == "install"] == []
    assert [step for step in plan["steps"]
            if step["environment"] == "moonep_npu" and step["kind"] == "install"], \
        "the healthy branch must still be installable"

    # The same decision through the CLI the installer actually calls.
    code, cli_plan, stderr = run_plan("--profile", "communication", "--offline",
                                      "--source-cache", cache, "--root", root, "--json")
    assert cli_plan is not None, stderr
    assert code == 0, stderr
    assert [step for step in cli_plan["steps"] if step["kind"] == "fetch"] == []
    assert cli_plan["source_cache"] == str(cache)
    cli_blocked = _blocked(cli_plan)
    assert "npu-patch-dedup" in cli_blocked
    assert dedup_commit in cli_blocked["npu-patch-dedup"]["reason"]


def test_offline_without_the_cache_names_the_expected_commit(manifest, planner_root,
                                                             tmp_path):
    """An empty cache is not "directory missing": it names the id and the commit wanted."""
    pins = {"npu-patch": "1" * 40, "moonep-runtime": "1" * 40,
            "npu-patch-dedup": "2" * 40, "moonep-dedup-runtime": "2" * 40}
    root = planner_root(_mini_manifest(manifest, pins))
    plan = dependency_plan.build_plan("communication", _options(tmp_path / "empty"), root=root)
    assert [step for step in plan["steps"] if step["kind"] == "fetch"] == []
    blocked = _blocked(plan)
    assert set(blocked) == set(MOONEP), sorted(blocked)
    for identifier, commit in pins.items():
        item = blocked[identifier]
        assert item["cause"] == "checkout-missing", item
        assert item["expected_commit"] == commit, item
        assert commit in item["reason"], item
    # The verification step stays in the plan so the shell fails on the same fact.
    assert {step["kind"] for step in plan["steps"]} == {"verify_cache", "environment"}
