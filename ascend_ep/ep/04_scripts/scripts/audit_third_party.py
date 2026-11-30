"""Audit the upstream state of every pinned third-party source. Read-only by design.

The manifest is the only place a pin is decided.  This tool answers a different question:
*where does each pin stand against upstream today* -- which branch head it is behind, which
release tag exists, whether the pinned commit still exists at all -- and it writes that down
as a report plus, optionally, an upgrade-candidate file.  It never edits the manifest, the
catalogue or a pin: accepting a candidate is a separate, validated decision.

Run it on a machine that can reach the upstreams (the A5 host cannot):

    python scripts/audit_third_party.py                      # report only
    python scripts/audit_third_party.py --deep               # + ahead/behind, dates, pin existence
    python scripts/audit_third_party.py --write-candidates   # refresh the candidate list

Outputs:

    ascend_ep/reports/dependency_audit.md
    ascend_ep/reports/dependency_audit.json
    ascend_ep/third_party/dependency_upgrade_candidates.yaml   (--write-candidates)

Rules that keep the report honest:

* a reference query that fails is ``UNKNOWN`` with the reason, never a guess;
* release tags and branch heads are compared separately -- a release pin is not "behind"
  merely because the branch moved on;
* ahead/behind needs objects, so it is only computed with ``--deep`` (a blob-less bare
  cache under ``third_party/.audit``); without it the report says ``not-measured``;
* the pinned commit is checked for existence explicitly: a pin upstream deleted is
  ``PIN_MISSING``, which is a broken baseline, not "old".
"""
import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):  # `python scripts/audit_third_party.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import source_catalog  # noqa: E402  (path bootstrap must run first)

ROOT = Path(__file__).resolve().parents[1]        # ascend_ep/ep/04_scripts
PACKAGE = ROOT.parent.parent                      # ascend_ep
REPORTS = PACKAGE / "reports"
CANDIDATES = PACKAGE / "third_party" / "dependency_upgrade_candidates.yaml"
AUDIT_CACHE = PACKAGE / "third_party" / ".audit"

FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
#: A release tag, when the catalogue does not record its own pattern.  Projects that use
#: another scheme (Megatron's ``core_v0.12.1``, MindSpeed's ``v26.1.0_core_r0.12.1``) name a
#: ``release_tag_pattern`` so the audit compares the tags that actually exist.
SEMVER = re.compile(r"^v?\d+\.\d+(?:\.\d+)?(?:[.-]?(?:rc|beta|alpha)\.?\d+)?$")
PRERELEASE = re.compile(r"(?i)(?:^|[._-])(alpha|beta|rc)(?:[._-]?\d+)?$")

#: The verdict per source.  ``unknown`` is a first-class answer: no network is not "fine".
OK = "OK"                       # pin == the release commit and == the branch head
RELEASE_PINNED = "RELEASE_PINNED"  # pin is a release commit; the branch has moved past it
LAGGING = "LAGGING"             # pin is an ancestor of the branch head
AHEAD = "AHEAD"                 # the branch head is an ancestor of the pin
DIVERGED = "DIVERGED"           # neither is an ancestor of the other
PIN_MISSING = "PIN_MISSING"     # upstream no longer has the pinned commit
PIN_UNVERIFIED = "PIN_UNVERIFIED"  # not measured (no --deep): existence unknown
UNPINNED = "UNPINNED"           # the catalogue deliberately records no commit
BRANCH_MISSING = "BRANCH_MISSING"  # the recorded branch does not exist upstream
UNKNOWN = "UNKNOWN"             # the upstream could not be queried at all


class AuditError(RuntimeError):
    """The audit cannot continue (bad catalogue, unwritable output)."""


# --------------------------------------------------------------------------- git plumbing --
class GitRunner:
    """Every git call goes through here, so a test can hand in a fake remote."""

    def __init__(self, timeout=90, cache=AUDIT_CACHE):
        self.timeout = timeout
        self.cache = Path(cache)

    def run(self, args, cwd=None, timeout=None):
        try:
            result = subprocess.run(["git", *args], cwd=str(cwd) if cwd else None,
                                    capture_output=True, text=True,
                                    timeout=timeout or self.timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            return 1, "", str(exc)
        return result.returncode, result.stdout, result.stderr

    # -- references ---------------------------------------------------------
    def heads(self, url):
        code, out, err = self.run(["ls-remote", "--heads", url])
        return _parse_refs(code, out, err, "refs/heads/")

    def tags(self, url):
        """``{tag: commit}`` with annotated tags peeled to the commit they point at."""
        code, out, err = self.run(["ls-remote", "--tags", url])
        peeled = _parse_refs(code, out, err, "refs/tags/")   # keys may end with ``^{}``
        tags = {}
        for name, sha in peeled.items():
            if name.endswith("^{}"):
                continue
            tags[name] = peeled.get(name + "^{}", sha)
        return tags

    def default_branch(self, url):
        code, out, _ = self.run(["ls-remote", "--symref", url, "HEAD"])
        if code != 0:
            return None
        for line in out.splitlines():
            if line.startswith("ref:") and line.rstrip().endswith("HEAD"):
                target = line.split("refs/heads/", 1)[-1]
                return target.replace("HEAD", "").strip() or None
        return None

    # -- objects (deep mode) ------------------------------------------------
    def mirror(self, url, name):
        """A blob-less bare cache: enough history to answer existence and ahead/behind."""
        target = self.cache / name
        if (target / "HEAD").exists():
            code, _, _ = self.run(["-C", str(target), "fetch", "--prune", "--tags", "origin"],
                                  timeout=self.timeout * 4)
            return target if code == 0 else None
        target.parent.mkdir(parents=True, exist_ok=True)
        code, _, _ = self.run(["clone", "--bare", "--filter=blob:none", url, str(target)],
                              timeout=self.timeout * 6)
        return target if code == 0 else None

    def has_commit(self, repo, sha):
        code, _, _ = self.run(["-C", str(repo), "cat-file", "-e", f"{sha}^{{commit}}"])
        return code == 0

    def commit_date(self, repo, sha):
        code, out, _ = self.run(["-C", str(repo), "show", "-s", "--format=%cI", sha])
        return out.strip() or None if code == 0 else None

    def ahead_behind(self, repo, base, head):
        code, out, _ = self.run(["-C", str(repo), "rev-list", "--left-right", "--count",
                                 f"{base}...{head}"])
        if code != 0:
            return None
        parts = out.split()
        if len(parts) != 2:
            return None
        return {"ahead": int(parts[0]), "behind": int(parts[1])}


def _parse_refs(code, out, err="", prefix=""):
    if code != 0:
        raise AuditError((err or out or "git ls-remote failed").strip().splitlines()[0])
    refs = {}
    for line in out.splitlines():
        if not line.strip():
            continue
        sha, _, name = line.partition("\t")
        if prefix and name.startswith(prefix):
            name = name[len(prefix):]
        refs[name] = sha
    return refs


# --------------------------------------------------------------------------- versions ------
def release_key(tag, pattern=None):
    """Sort key for a release tag, or ``None`` when the tag is not a release.

    A catalogue entry may name the pattern its project actually uses.  Without one,
    ``vX.Y[.Z]`` is assumed.  The key is the tuple of numbers in the tag, so
    ``core_v0.12.1`` and ``v26.1.0_core_r0.12.1`` order the way their project numbers them.
    """
    if pattern:
        if re.fullmatch(pattern, tag) is None:
            return None
    elif SEMVER.match(tag) is None:
        return None
    numbers = tuple(int(value) for value in re.findall(r"\d+", tag))
    if not numbers:
        return None
    return (numbers, 0 if PRERELEASE.search(tag) else 1)


def latest_release(tags, pattern=None):
    """The highest release tag, ignoring branches and plain commits."""
    ranked = [(release_key(tag, pattern), tag) for tag in tags]
    ranked = [(key, tag) for key, tag in ranked if key is not None]
    if not ranked:
        return None, None
    ranked.sort(key=lambda item: item[0], reverse=True)
    _, tag = ranked[0]
    return tag, tags[tag]


# --------------------------------------------------------------------------- audit --------
def audit(catalogue=None, runner=None, deep=False, only=None, now=None):
    """Audit every source of the catalogue.  Pure enough to unit-test with a fake runner."""
    catalogue = catalogue if catalogue is not None else source_catalog.build()
    runner = runner or GitRunner()
    sources = catalogue.get("sources") or {}
    rows = []
    for name in sorted(sources):
        if only and name not in only:
            continue
        rows.append(_audit_source(name, sources[name], runner, deep))
    return {
        "schema_version": 1,
        "generated_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "deep": bool(deep),
        "catalogue": {"sources": len(rows)},
        "sources": rows,
    }


def _audit_source(name, entry, runner, deep):
    url = entry.get("upstream")
    pin = entry.get("commit")
    branch = entry.get("branch")
    row = {
        "source": name,
        "dependencies": entry.get("dependencies") or [],
        "upstream": url,
        "current_pin": pin,
        "current_tag": entry.get("tag"),
        "branch": branch,
        "operators": entry.get("operators") or [],
        "status": UNKNOWN,
        "latest_upstream": {"branch": None, "commit": None, "commit_date": None},
        "latest_release": {"tag": None, "commit": None},
        "difference": {"ahead": None, "behind": None, "measured": bool(deep)},
        "pin_exists": None,
        "reason": "",
        "recommendation": "",
    }
    if not pin:
        row.update(status=UNPINNED,
                   reason="the catalogue records no commit for this source",
                   recommendation="pin a commit before the dependency is enabled")
        return row
    if not FULL_SHA.match(str(pin)):
        row.update(status=UNPINNED, reason=f"pin {pin!r} is not a full 40-hex commit",
                   recommendation="replace the short SHA with the full object id")
        return row
    if not url:
        row.update(status=UNKNOWN, reason="the catalogue names no upstream URL")
        return row

    try:
        heads = runner.heads(url)
        tags = runner.tags(url)
    except AuditError as exc:
        row.update(status=UNKNOWN, reason=str(exc))
        return row

    if not branch:
        branch = runner.default_branch(url)
        row["branch_source"] = "upstream default" if branch else None
    else:
        row["branch_source"] = "catalogue"
    row["branch"] = branch
    head = heads.get(branch) if branch else None
    row["latest_upstream"] = {"branch": branch, "commit": head, "commit_date": None}
    tag, tag_commit = latest_release(tags, entry.get("release_tag_pattern"))
    row["latest_release"] = {"tag": tag, "commit": tag_commit}

    if branch and head is None:
        row.update(status=BRANCH_MISSING,
                   reason=f"branch {branch!r} does not exist upstream",
                   recommendation="record the branch that actually carries this pin")
    repo = runner.mirror(url, name) if deep else None
    if deep:
        if repo is None:
            row["reason"] = "deep audit could not clone the upstream; commit existence unknown"
        else:
            exists = runner.has_commit(repo, pin)
            row["pin_exists"] = exists
            row["current_pin_date"] = runner.commit_date(repo, pin) if exists else None
            if head:
                row["latest_upstream"]["commit_date"] = runner.commit_date(repo, head)
            if not exists:
                row.update(status=PIN_MISSING,
                           reason=f"upstream no longer contains {pin}",
                           recommendation="pick a candidate commit and re-validate the "
                                          "operator; the current baseline cannot be rebuilt")
                return row
            if head:
                counts = runner.ahead_behind(repo, pin, head)
                row["difference"] = {"ahead": counts["ahead"], "behind": counts["behind"],
                                     "measured": True}
    else:
        row["pin_exists"] = None

    if row["status"] == BRANCH_MISSING:
        return row
    row["status"], row["reason"], row["recommendation"] = _classify(
        pin, head, tag_commit, row["difference"])
    return row


def _classify(pin, head, tag_commit, difference):
    """The verdict, with release and branch compared separately."""
    if head and pin == head:
        # The branch head is the pin: that is known from the references alone, so --deep
        # is not needed to call it current.
        return OK, "pin equals the branch head", "no action"
    if pin == tag_commit and (head is None or pin == head):
        return OK, "pin is the latest release tag and the branch head", "no action"
    if pin == tag_commit:
        return (RELEASE_PINNED,
                "pin is a release commit; the branch has moved past it",
                "no upgrade needed unless the branch carries a fix the release lacks")
    if not difference.get("measured"):
        if head and pin != head:
            return (PIN_UNVERIFIED,
                    "pin differs from the branch head; ahead/behind not measured (no --deep)",
                    "re-run with --deep to compare the pin against the branch")
        return PIN_UNVERIFIED, "pin existence not measured (no --deep)", "re-run with --deep"
    ahead, behind = difference["ahead"], difference["behind"]
    if ahead == 0 and behind == 0:
        return OK, "pin equals the branch head", "no action"
    if ahead == 0:
        return (LAGGING, f"pin is {behind} commit(s) behind the branch head",
                "evaluate the newer commits as an upgrade candidate; do not move the pin "
                "without a validated build and benchmark")
    if behind == 0:
        return (AHEAD, f"pin is {ahead} commit(s) ahead of the branch head",
                "confirm the pin is reachable from a tag or branch upstream")
    return (DIVERGED, f"pin and branch diverged (ahead {ahead}, behind {behind})",
            "compare the diverged history before choosing a candidate")


# --------------------------------------------------------------------------- rendering ----
def render_markdown(report):
    lines = ["# Third-party dependency audit", "",
             f"- generated: {report['generated_at']}",
             f"- deep (ahead/behind, commit dates): {report['deep']}",
             f"- sources audited: {report['catalogue']['sources']}",
             "- this report never changes a pin; candidates are written separately", "",
             "| dependency | current pin | branch head | latest release | diff (a/b) | pin exists | status |",
             "| --- | --- | --- | --- | --- | --- | --- |"]

    def short(sha):
        return f"`{sha[:12]}`" if sha else "-"

    for row in report["sources"]:
        diff = row["difference"]
        delta = (f"{diff['ahead']}/{diff['behind']}" if diff.get("measured")
                 else "not measured")
        release = row["latest_release"]
        release_text = (f"{release['tag']} {short(release['commit'])}"
                        if release["tag"] else "-")
        exists = {True: "yes", False: "**no**", None: "not checked"}[row["pin_exists"]]
        lines.append(f"| `{row['source']}` | {short(row['current_pin'])} | "
                     f"{short(row['latest_upstream']['commit'])} | {release_text} | {delta} | "
                     f"{exists} | **{row['status']}** |")
    lines += ["", "## Reasons", ""]
    for row in report["sources"]:
        if row["status"] in (OK,):
            continue
        lines.append(f"### `{row['source']}` - {row['status']}")
        lines.append("")
        lines.append(f"- {row['reason'] or 'no reason recorded'}")
        if row["recommendation"]:
            lines.append(f"- recommendation: {row['recommendation']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_candidates(report):
    """The candidate file: current baseline, upstream head, release, and a pending decision."""
    lines = ["# GENERATED FILE - do not edit. Regenerate with:",
             "#   python scripts/audit_third_party.py --write-candidates",
             "#",
             "# A candidate is *evidence that something moved*, not a new baseline:",
             "# `decision` stays `pending` until build, runtime and benchmark validation pass.",
             "schema_version: 1",
             f"generated_at: {report['generated_at']}",
             "candidates:"]
    for row in report["sources"]:
        # Every pinned source is emitted, including one whose pin is already the
        # upstream head.  The file is the candidate *and* the baseline snapshot: a
        # missing row would make "the current pin of this source" unknowable from it,
        # and an unchanged source with `status: OK` is still a decision (do nothing).
        upstream = row["latest_upstream"]
        release = row["latest_release"]
        lines.append(f"  {row['source']}:")
        lines.append(f"    current_pin: {row['current_pin']}")
        lines.append("    latest_upstream:")
        lines.append(f"      branch: {json.dumps(upstream['branch'])}")
        lines.append(f"      commit: {json.dumps(upstream['commit'])}")
        lines.append(f"      commit_date: {json.dumps(upstream.get('commit_date'))}")
        lines.append("    latest_release:")
        lines.append(f"      tag: {json.dumps(release['tag'])}")
        lines.append(f"      commit: {json.dumps(release['commit'])}")
        lines.append("    candidate_upgrade:")
        lines.append("      commit: null")
        lines.append(f"      reason: {json.dumps(row['recommendation'] or row['reason'])}")
        lines.append("    validation:")
        lines.append("      build: pending")
        lines.append("      runtime: pending")
        lines.append("      benchmark: pending")
        lines.append("    decision: pending")
        lines.append(f"    status: {row['status']}")
    return "\n".join(lines).rstrip() + "\n"


def write(report, out_dir=None, candidates=None):
    out = Path(out_dir) if out_dir else REPORTS
    out.mkdir(parents=True, exist_ok=True)
    markdown = out / "dependency_audit.md"
    payload = out / "dependency_audit.json"
    markdown.write_text(render_markdown(report), encoding="utf-8")
    payload.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    written = [markdown, payload]
    if candidates:
        path = Path(candidates)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_candidates(report), encoding="utf-8")
        written.append(path)
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--deep", action="store_true",
                        help="clone a blob-less cache to measure ahead/behind, commit dates and "
                             "whether the pinned commit still exists")
    parser.add_argument("--only", type=lambda value: [v.strip() for v in value.split(",") if v.strip()],
                        help="audit only these source ids (comma separated)")
    parser.add_argument("--out", type=Path, help="report directory (default ascend_ep/reports)")
    parser.add_argument("--write-candidates", action="store_true",
                        help="refresh third_party/dependency_upgrade_candidates.yaml")
    parser.add_argument("--candidates", type=Path, default=CANDIDATES,
                        help="candidate file path (with --write-candidates)")
    parser.add_argument("--timeout", type=int, default=90, help="per-git-call timeout in seconds")
    parser.add_argument("--json", action="store_true", help="print the report to stdout as JSON")
    args = parser.parse_args(argv)

    report = audit(runner=GitRunner(timeout=args.timeout), deep=args.deep, only=args.only)
    written = write(report, args.out, args.candidates if args.write_candidates else None)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        unknown = sum(1 for row in report["sources"] if row["status"] == UNKNOWN)
        print(render_markdown(report))
        for path in written:
            print(f"report: {path}")
        if unknown:
            print(f"warning: {unknown} source(s) could not be queried; see the report")
    return 0


if __name__ == "__main__":
    sys.exit(main())
