"""``platform_support.yaml`` must not become a second dependency catalogue.

The platform-support table has to name the release it is talking about, so each row repeats
an ``upstream`` URL and a ``commit``.  That is deliberate duplication of *reference data*,
not of the catalogue: the manifest stays the authority, and this test keeps the two from
drifting.  It caught a real drift — `mega-moe` was still described by the commit upstream no
longer contains (``41d4793…``) after the manifest had moved to ``08873a62…``.

It also rejects a web URL where a git remote belongs: ``…/MoonEP/tree/dev_npu`` opens a page
and returns 403 to ``git clone``, so a row that cites it cannot be checked out.
"""
from pathlib import Path

import pytest
import yaml

from common.registry import ROOT
from common import platform_support

DEPENDENCIES = ROOT / "dependencies"


@pytest.fixture(scope="module")
def manifest():
    data = yaml.safe_load((DEPENDENCIES / "manifest.yaml").read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in data["dependencies"]}


@pytest.fixture(scope="module")
def support():
    return platform_support.load()


@pytest.fixture(scope="module")
def support_raw():
    """The file as written, including the ``upstream``/``commit`` metadata.

    ``platform_support.load()`` normalises each row down to the per-SoC statuses, so the
    two drift tests below must read the raw table -- reading the normalised one made them
    vacuous, which is how ``mega-moe`` drifted back to a commit the manifest no longer
    pinned without a failure.
    """
    data = yaml.safe_load((DEPENDENCIES / "platform_support.yaml").read_text(encoding="utf-8"))
    return (data or {}).get("dependencies") or {}


def test_every_documented_commit_matches_the_manifest(support_raw, manifest):
    drift = []
    for dependency, entry in support_raw.items():
        declared = entry.get("commit")
        if not declared:
            continue
        authority = manifest.get(dependency)
        if authority is None or not authority.get("commit"):
            continue
        if declared != authority["commit"]:
            drift.append((dependency, declared, authority["commit"]))
    assert drift == [], (
        "platform_support.yaml disagrees with dependencies/manifest.yaml "
        f"(dependency, support, manifest): {drift}")


def test_every_documented_upstream_matches_the_manifest(support_raw, manifest):
    drift = []
    for dependency, entry in support_raw.items():
        declared = entry.get("upstream")
        authority = manifest.get(dependency)
        if not declared or authority is None or not authority.get("source_url"):
            continue
        normalise = lambda url: str(url).rstrip("/").removesuffix(".git")
        if normalise(declared) != normalise(authority["source_url"]):
            drift.append((dependency, declared, authority["source_url"]))
    assert drift == [], (
        "platform_support.yaml cites an upstream the manifest does not "
        f"(dependency, support, manifest): {drift}")


def test_no_upstream_is_a_web_page_instead_of_a_git_remote(support):
    """``/tree/<branch>`` is a browser URL; a checkout needs the repository remote."""
    offenders = [f"{dependency}: {entry['upstream']}" for dependency, entry in support.items()
                 if "/tree/" in str(entry.get("upstream") or "")]
    assert offenders == [], f"a git remote is required, not a web page: {offenders}"


def test_only_the_four_states_are_used(support):
    states = {platform_support.DOCUMENTED, platform_support.UNDOCUMENTED,
              platform_support.VALIDATED, platform_support.REJECTED}
    seen = set()
    for entry in support.values():
        for key, value in entry.items():
            if isinstance(value, dict) and "status" in value:
                seen.add(value["status"])
    assert seen <= states, f"unknown platform-support status: {sorted(seen - states)}"


def test_a_rejection_always_carries_evidence(support):
    for dependency, entry in support.items():
        for soc, value in entry.items():
            if isinstance(value, dict) and value.get("status") == platform_support.REJECTED:
                assert value.get("evidence"), (
                    f"{dependency}@{soc} is rejected without evidence; a documentation gap "
                    f"is `undocumented`, never `rejected`")


def test_the_table_is_not_empty(support):
    """An empty table would silently turn every platform question into `documented`."""
    assert len(support) >= 4, sorted(support)
