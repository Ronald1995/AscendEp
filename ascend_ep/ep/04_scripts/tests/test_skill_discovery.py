"""The Agent Skill is discoverable from the repository root and its paths are real.

A skill is only useful if an agent can find it and if every command it names exists.  Both
had already gone wrong once: the skill lived in ``04_scripts/`` where repository-wide
discovery does not look, and a document that quotes a script path nobody checks rots the
first time the tree moves.

This module therefore checks three separate things, none of which the other tests cover:

* **location** -- ``.agents/skills/ascend-ep-benchmark/SKILL.md`` at the repository root,
  with parseable frontmatter and no second copy left behind;
* **executable references** -- every path the skill tells an agent to run resolves, both
  from the scripts root (where the commands run) and from the repository root (where the
  repository map points);
* **no dangling pointers** -- no remaining document links to the retired
  ``04_scripts/SKILL.md``.

It is a static test on purpose: it must pass on a CPU-only host with no device and no
network, because a broken skill must be caught before the first benchmark ever starts.
"""
from pathlib import Path
import re

import pytest
import yaml

from common.registry import ROOT

#: The scripts root: every command in the skill runs with this as the working directory.
SCRIPTS = ROOT
#: ``ascend_ep/ep/04_scripts`` -> ``ascend_ep`` -> repository root.
REPO = SCRIPTS.parents[2]

SKILL = REPO / ".agents" / "skills" / "ascend-ep-benchmark" / "SKILL.md"

EXPECTED_NAME = "ascend-ep-benchmark"
EXPECTED_DESCRIPTION = (
    "Run and analyze Ascend EP benchmarks, including dependency preparation, L0-L4 "
    "execution, NPU smoke tests, performance comparison and report generation."
)

#: Directory prefixes a referenced path may use, and the root it is relative to.
_ROOTS = (
    (re.compile(r"^(ascend_ep|\.agents)/"), REPO),
    (re.compile(r"^(scripts|configs|references|operators|kernels|docs|common|benchmarks|"
                r"baselines|dependencies|schemas|analysis|reporting|metrics|profiling|"
                r"launchers|tests)/"), SCRIPTS),
)

#: Paths that only exist after a run, so they cannot be checked statically.
_RUNTIME_PREFIXES = ("05_results/", "ascend_ep/ep/05_results/", "reports/",
                     "analysis/results", "<", "logs/")


def _looks_checkable(token):
    """A file (has a suffix) or an explicit directory (ends with ``/``), nothing else."""
    tail = token.rsplit("/", 1)[-1]
    return bool(tail) and ("." in tail or token.endswith("/"))


def _frontmatter(text):
    """``(mapping, body)`` for a Markdown file with a leading ``---`` YAML block."""
    if not text.startswith("---\n"):
        raise AssertionError("SKILL.md must start with a YAML frontmatter block")
    end = text.find("\n---\n", 4)
    if end < 0:
        raise AssertionError("SKILL.md frontmatter block is not closed with ---")
    header = yaml.safe_load(text[4:end])
    return header, text[end + 5:]


def _referenced_paths(body):
    """Every repository path the skill body mentions, as raw strings.

    Only concrete files (``.`` in the last segment) and explicit directories (trailing
    ``/``) are collected: a template such as ``configs/ep<N>_bf16.yaml`` describes a family
    of files and is checked by naming one real member instead.
    """
    candidates = set()
    for token in re.findall(r"[A-Za-z0-9_.<>/-]+", body):
        token = token.strip(".,;:()[]`'\"")
        if not token or "*" in token or token.startswith(_RUNTIME_PREFIXES):
            continue
        if any(mark in token for mark in "<>{}"):
            continue
        if not _looks_checkable(token):
            continue
        if any(pattern.match(token) for pattern, _ in _ROOTS):
            candidates.add(token)
    return sorted(candidates)


def _resolve(token):
    for pattern, root in _ROOTS:
        if pattern.match(token):
            return root / token.rstrip("/")
    raise AssertionError(f"{token} has no declared root")


def test_skill_lives_at_the_repository_root():
    assert SKILL.is_file(), f"the Agent Skill is missing at {SKILL}"
    relative = SKILL.relative_to(REPO).as_posix()
    assert relative == ".agents/skills/ascend-ep-benchmark/SKILL.md"


def test_skill_frontmatter_is_valid():
    header, body = _frontmatter(SKILL.read_text(encoding="utf-8"))
    assert set(header) == {"name", "description"}, sorted(header)
    assert header["name"] == EXPECTED_NAME
    assert header["description"] == EXPECTED_DESCRIPTION
    assert body.strip(), "the skill body is empty"


def test_no_second_skill_copy_remains():
    """A second copy is worse than no copy: the two disagree within one revision."""
    stale = [path.relative_to(REPO).as_posix()
             for path in (REPO / "ascend_ep").rglob("SKILL.md")]
    assert stale == [], f"retired skill copies still exist: {stale}"


def test_skill_paths_resolve():
    body = _frontmatter(SKILL.read_text(encoding="utf-8"))[1]
    missing = sorted({token for token in _referenced_paths(body)
                      if not _resolve(token).exists()})
    assert missing == [], f"the skill references paths that do not exist: {missing}"


def test_skill_commands_use_real_entry_points():
    """The four commands an agent must be able to run are present and executable."""
    body = _frontmatter(SKILL.read_text(encoding="utf-8"))[1]
    for command in ("python run_benchmark.py", "python scripts/npu_smoke.py",
                    "python scripts/benchmark_workflow.py", "python scripts/doctor.py"):
        assert command in body, f"the skill never names {command!r}"
    for script in ("run_benchmark.py", "scripts/npu_smoke.py",
                   "scripts/benchmark_workflow.py", "scripts/doctor.py",
                   "scripts/fetch_third_party.py", "scripts/install_deps.sh"):
        assert (SCRIPTS / script).is_file(), f"{script} is named but does not exist"


def test_skill_states_the_working_directory():
    """Every relative command path assumes the scripts root; the skill must say so."""
    body = _frontmatter(SKILL.read_text(encoding="utf-8"))[1]
    assert "cd <repository>/ascend_ep/ep/04_scripts" in body
    assert "L0" in body and "L4" in body
    for level in ("L0", "L1", "L2", "L3", "L4"):
        assert level in body, f"level {level} is not mentioned"
    for ep_size in ("EP8", "EP16", "EP32", "EP64", "EP128"):
        assert ep_size in body, f"{ep_size} is not mentioned"


def test_skill_forbids_the_dishonest_shortcuts():
    """The rules that make a report trustworthy must be written down, not implied."""
    body = _frontmatter(SKILL.read_text(encoding="utf-8"))[1].lower()
    for phrase in ("not_implemented", "unsupported", "blocked_topology", "npu_only",
                   "not_run", "numeric contract"):
        assert phrase in body, f"the skill never states the rule for {phrase!r}"


def test_markdown_links_in_the_skill_resolve():
    body = _frontmatter(SKILL.read_text(encoding="utf-8"))[1]
    links = re.findall(r"\]\(([^)]+)\)", body)
    assert links, "the skill has no links"
    broken = []
    for target in links:
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        path = (SKILL.parent / target.split("#")[0])
        if not path.exists():
            broken.append(target)
    assert broken == [], f"broken links in the skill: {broken}"


def test_no_document_points_at_the_retired_skill():
    """A pointer to a deleted file is worse than no pointer."""
    offenders = []
    for path in REPO.rglob("*.md"):
        if ".git" in path.parts or path == SKILL:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if re.search(r"\(04_scripts/SKILL\.md\)|\]\(SKILL\.md\)|\(/SKILL\.md\)", text):
            offenders.append(path.relative_to(REPO).as_posix())
    assert offenders == [], f"documents still link to the retired skill: {offenders}"


@pytest.mark.parametrize("relative", [
    "ascend_ep/ep/README.md",
    "ascend_ep/ep/04_scripts/README.md",
])
def test_readmes_point_at_the_new_location(relative):
    text = (REPO / relative).read_text(encoding="utf-8")
    assert ".agents/skills/ascend-ep-benchmark/SKILL.md" in text, (
        f"{relative} does not link the repository-root skill")
