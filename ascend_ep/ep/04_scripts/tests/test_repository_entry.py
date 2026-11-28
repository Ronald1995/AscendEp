"""The repository entry document must agree with the code it describes.

A README is the one artefact every reader trusts before running anything, so it is the
cheapest place for a stale claim to survive: the case counts, the EP-size list, the level
classification and the report locations all live in code, and the README restates them.
This module makes the restatement checkable.

It also guards the migration itself: the standalone repository has no `infra/` prefix, and
the Agent Skill moved to `.agents/skills/`, so a clone path or a skill path that still
points into the old layout is a defect rather than a cosmetic issue.
"""
import re

import pytest

from common.case_spec import catalog, canonical_specs
from common.registry import ROOT
from common.suites import SUITES

REPO = ROOT.parents[2]
README = REPO / "README.md"
SKILL = REPO / ".agents" / "skills" / "ascend-ep-benchmark" / "SKILL.md"


def _text():
    return README.read_text(encoding="utf-8")


def test_repository_readme_exists_and_is_not_a_stub():
    assert README.is_file(), f"missing repository README at {README}"
    text = _text()
    assert len(text.splitlines()) > 80, "the repository README is a stub"


@pytest.mark.parametrize("heading", [
    "Repository layout",
    "The L0-L4 test system",
    "Supported EP sizes",
    "Dependency preparation",
    "Running a benchmark",
    "The Agent Skill",
    "Where the reports are",
    "What \"verified\" means here",
    "Development",
])
def test_readme_has_the_required_sections(heading):
    assert heading in _text(), f"the repository README has no {heading!r} section"


def test_documented_case_counts_match_the_catalog():
    """The README's level table is a claim about ``common/case_spec.py``."""
    text = _text()
    canonical = canonical_specs()
    by_level = {}
    for case in canonical.values():
        # The README counts a level by its *identifier series* and documents the one
        # deliberate override separately, so count by the ID prefix here.
        by_level[case.id.split("-")[0]] = by_level.get(case.id.split("-")[0], 0) + 1
    documented = {"L0": 40, "L1": 12, "L2": 9, "L3": 9, "L4": 9}
    assert sum(documented.values()) == len(canonical) == 79
    for level, count in documented.items():
        assert f"| **{level}** | {count} |" in text, (
            f"the README does not document {level} as {count} cases")
    assert by_level["LAYER"] == 9, "the L4 identifier series must still hold nine cases"


def test_documented_aliases_match_the_catalog():
    text = _text()
    aliases = sorted(case_id for case_id, case in catalog().items() if case.alias_of)
    assert len(aliases) == 4, aliases
    for alias in aliases:
        assert alias in text, f"the README does not name the legacy alias {alias}"


def test_documented_level_override_matches_the_catalog():
    """LAYER-007 is measured at L3; the README must say so, and so must the code."""
    case = catalog()["LAYER-007"]
    assert case.level == "L3"
    assert case.family == "trace_replay"
    assert "LAYER-007" in _text()


def test_documented_ep_sizes_match_the_plan_matrix():
    text = _text()
    configs = sorted(path.name for path in (ROOT / "configs").glob("ep*_bf16*.yaml"))
    sizes = sorted({int(re.match(r"ep(\d+)_", name).group(1)) for name in configs})
    assert sizes == [8, 16, 32, 64, 128], sizes
    for size in sizes:
        assert f"EP{size}" in text


def test_documented_suites_exist():
    assert "hardware" in SUITES
    for name in ("collectives", "overlap", "memory", "transport"):
        assert name in SUITES, name


def test_readme_points_at_the_skill_that_exists():
    assert SKILL.is_file()
    assert ".agents/skills/ascend-ep-benchmark/SKILL.md" in _text()


def test_no_document_still_describes_the_monorepo_layout():
    """The repository was extracted from `infra/`; a clone path must not use it."""
    offenders = []
    for path in (REPO / "ascend_ep").rglob("*.md"):
        if ".git" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if re.search(r"cd\s+infra/ascend_ep", text):
            offenders.append(path.relative_to(REPO).as_posix())
    assert offenders == [], f"documents still use the monorepo clone path: {offenders}"


def test_readme_report_locations_exist_or_are_declared_defaults():
    """Every concrete path the README calls a location must resolve from the repo."""
    text = _text()
    missing = []
    for token in re.findall(r"`((?:ascend_ep|\.agents)/[A-Za-z0-9_./-]+)`", text):
        if "<" in token or "*" in token:
            continue
        if not (REPO / token.rstrip("/")).exists():
            missing.append(token)
    assert missing == [], f"the README names locations that do not exist: {missing}"
