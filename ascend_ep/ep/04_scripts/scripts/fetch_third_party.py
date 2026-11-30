"""Materialise and verify the pinned third-party checkouts.

The A5 host has no route to GitHub or GitCode, so sources have to arrive as bytes and then
be *verified*.  This tool is the only supported way to do either:

    # on a machine with network (e.g. the Windows workstation)
    python scripts/fetch_third_party.py --fetch [--only shmem,deep-ep]

    # on the target host, after copying ascend_ep/third_party/
    python scripts/fetch_third_party.py --check [--json]

    # record the licence and a tree hash once a checkout is present
    python scripts/fetch_third_party.py --record-licenses

Design rules:

* **The manifest is the authority.**  The catalogue this tool acts on is derived from
  ``dependencies/manifest.yaml`` through ``scripts/source_catalog.build()``, so the pins
  here and the pins the installer uses cannot disagree.  ``third_party/sources.yaml`` is a
  generated copy: it is compared with the derived catalogue on every run, and a mismatch
  is reported as ``STALE_CATALOG`` instead of silently trusting either copy.
* **One cache.**  Checkouts live in ``ascend_ep/third_party`` (``source_catalog.root``, the
  same default ``dependency_plan.py`` and ``install_deps.sh`` use); ``--source-cache`` or
  ``$EP_SOURCE_CACHE`` overrides it for an air-gapped host.
* A short SHA is never enough.  ``--check`` reads ``git rev-parse HEAD`` and compares the
  full object id; a tag-pinned entry is resolved inside the checkout and the resolved
  commit has to equal the recorded one.
* The tool never downloads during a benchmark run: ``--fetch`` is an explicit preparation
  step, and the benchmark only ever calls ``--check``.
* Nothing is invented.  A missing checkout, an unpinned entry and an unread licence each
  get their own status instead of a guess.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):  # `python scripts/fetch_third_party.py`, not `-m scripts...`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import source_catalog  # noqa: E402  (path bootstrap must run first)

ROOT = Path(__file__).resolve().parents[1]          # ascend_ep/ep/04_scripts
PACKAGE = ROOT.parent.parent                        # ascend_ep
CATALOGUE = PACKAGE / "third_party" / "sources.yaml"

FOUND = "FOUND"
MISSING = "MISSING"
COMMIT_MISMATCH = "COMMIT_MISMATCH"
TAG_UNRESOLVED = "TAG_UNRESOLVED"
UNPINNED = "UNPINNED"
NOT_A_REPOSITORY = "NOT_A_REPOSITORY"
#: A submodule the catalogue pins is absent or at the wrong commit: the checkout is then
#: not reproducible offline, which is a different failure from a wrong parent commit.
SUBMODULE_MISSING = "SUBMODULE_MISSING"
SUBMODULE_MISMATCH = "SUBMODULE_MISMATCH"
#: The checked-in ``third_party/sources.yaml`` no longer equals what the manifest derives.
#: Neither copy is trusted: the manifest is re-derived and the file is reported as stale.
STALE_CATALOG = source_catalog.STALE_CATALOG


def load_manifest(path=None):
    """The dependency manifest, or ``None`` when this checkout has no manifest to read.

    Only a *missing* file is tolerated (the tests drive the tool from a bare catalogue); a
    manifest that exists but cannot be parsed is an error and must not be swallowed.
    """
    try:
        return source_catalog.load_manifest(path)
    except OSError:
        return None


def build_catalogue(manifest=None):
    """The catalogue derived from the manifest: the single authority for every pin."""
    return source_catalog.build(manifest)


def load_catalogue(path=None, manifest=None):
    """The catalogue this run acts on.

    ``path`` is the escape hatch used by the tests and by a user inspecting a specific
    file: it is read as-is (``schema_version`` 1).  Without it the catalogue is *derived*
    from the manifest, never read back from the generated file.
    """
    if path is not None:
        import yaml

        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if raw.get("schema_version") != 1:
            raise ValueError(f"{path}: unsupported schema_version")
        return raw
    data = load_manifest(manifest)
    if data is None:
        raise SystemExit(f"no dependency manifest at {manifest or source_catalog.MANIFEST}; "
                         f"the catalogue is derived from it")
    return build_catalogue(data)


def catalogue_state(catalogue, path=None, manifest=None):
    """Compare the derived catalogue with the checked-in one.

    ``FRESH`` when they agree, ``STALE_CATALOG`` when they do not (with the fields that
    differ), ``MISSING_CATALOG`` when the file is absent, ``UNCHECKED`` when an explicit
    catalogue path was given or there is no manifest, so the comparison is not meaningful.
    """
    if path is not None:
        return {"state": "UNCHECKED", "path": str(path),
                "diffs": ["an explicit catalogue file was given; the manifest does not "
                          "own this comparison"]}
    if manifest is None:
        return {"state": "UNCHECKED", "path": str(CATALOGUE),
                "diffs": ["no manifest next to this tool; nothing to compare against"]}
    record = source_catalog.check(manifest, CATALOGUE)
    return {"state": record["state"], "path": record["path"], "diffs": record["diffs"]}


def source_root(catalogue):
    base = catalogue.get("root") or "third_party"
    return (PACKAGE / base).resolve()


def checkout_path(catalogue, name, cache=None):
    entry = catalogue["sources"][name]
    root = Path(cache).expanduser() if cache else source_root(catalogue)
    return Path(root) / entry["directory"]


def _git(path, *args, timeout=30):
    try:
        result = subprocess.run(["git", "-C", str(path), *args], capture_output=True,
                                text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def head_commit(path):
    return _git(path, "rev-parse", "HEAD")


def tag_commit(path, tag):
    """The commit a tag holds *in this checkout*, or ``None`` when the tag is not there.

    A tag is a name; resolving it inside the checkout is what makes the pin exact.  The
    lookup is deliberately ``refs/tags/<tag>^{commit}`` so an annotated tag is peeled.
    """
    return _git(path, "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}")


def read_license(path):
    """Return ``(spdx_guess, file)`` from the checkout, or ``(None, None)``.

    Only file names are mapped, and only unambiguous ones: a COPYING file is not
    enough to claim GPL versus Apache, so the guess stays ``None`` there.
    """
    for name, guess in (("LICENSE-APACHE", "Apache-2.0"), ("LICENSE", None),
                        ("LICENSE.txt", None), ("COPYING", None), ("LICENSE.md", None)):
        candidate = Path(path) / name
        if not candidate.is_file():
            continue
        text = candidate.read_text(encoding="utf-8", errors="replace")[:4000].lower()
        if "apache license" in text:
            return "Apache-2.0", name
        if "mit license" in text:
            return "MIT", name
        if "gnu general public license" in text:
            return "GPL", name
        if "bsd" in text:
            return "BSD", name
        return guess, name
    return None, None


def inspect(catalogue, name, cache=None):
    """Status of one catalogue entry, without touching the network."""
    entry = catalogue["sources"][name]
    path = checkout_path(catalogue, name, cache)
    expected = entry.get("commit")
    tag = entry.get("tag")
    record = {"id": name, "dependency": entry.get("dependency"), "path": str(path),
              "expected_commit": expected, "expected_tag": tag,
              "dependencies": list(entry.get("dependencies") or [])}
    if entry.get("status") == "unpinned" or not (expected or tag):
        record.update(status=UNPINNED, reason="no commit and no tag in the catalogue")
        return record
    if not path.is_dir():
        record.update(status=MISSING, reason=f"{path} does not exist")
        return record
    if not (path / ".git").exists():
        record.update(status=NOT_A_REPOSITORY, reason="no .git directory")
        return record
    head = head_commit(path)
    if head is None:
        record.update(status=NOT_A_REPOSITORY, reason="git rev-parse HEAD failed")
        return record
    if tag:
        resolved = tag_commit(path, tag)
        if resolved is None:
            record.update(status=TAG_UNRESOLVED, actual_commit=head,
                          reason=f"tag {tag} is not in {path}; the checkout cannot be "
                                 f"verified against a name it does not contain")
            return record
        record["resolved_tag_commit"] = resolved
        if expected and resolved != expected:
            record.update(status=COMMIT_MISMATCH, actual_commit=head,
                          reason=f"tag {tag} resolves to {resolved}, the manifest records "
                                 f"{expected}")
            return record
        if not expected:
            expected = resolved
    if expected and head != expected:
        record.update(status=COMMIT_MISMATCH, actual_commit=head,
                      reason=f"expected {expected}, found {head}")
        return record
    record.update(status=FOUND, actual_commit=head)
    record["submodules"] = _verify_submodules(path, entry.get("submodules") or {})
    if record["submodules"]:
        for sub_path, state in record["submodules"].items():
            if state["status"] == SUBMODULE_MISSING:
                record.update(status=SUBMODULE_MISSING,
                              reason=f"submodule {sub_path} is not checked out in {path}")
                break
            if state["status"] == SUBMODULE_MISMATCH:
                record.update(status=SUBMODULE_MISMATCH,
                              reason=f"submodule {sub_path} is at {state['actual']}, the "
                                     f"catalogue pins {state['expected']}")
                break
    spdx, licence_file = read_license(path)
    record["license"] = spdx
    record["license_file"] = licence_file
    return record


def _verify_submodules(path, expected):
    """Every pinned submodule must be present at exactly the recorded commit."""
    states = {}
    for sub_path, sub_commit in expected.items():
        directory = Path(path) / sub_path
        state = {"expected": sub_commit, "actual": None}
        if not directory.is_dir() or not (directory / ".git").exists():
            state["status"] = SUBMODULE_MISSING
            states[sub_path] = state
            continue
        actual = head_commit(directory)
        state["actual"] = actual
        state["status"] = "ok" if actual == sub_commit else SUBMODULE_MISMATCH
        states[sub_path] = state
    return states


def inspect_all(catalogue, only=None, cache=None):
    names = list(catalogue["sources"])
    if only:
        unknown = [item for item in only if item not in catalogue["sources"]]
        if unknown:
            raise SystemExit(f"unknown source(s): {', '.join(unknown)}")
        names = only
    return [inspect(catalogue, name, cache) for name in names]


def resolve_ref(path, ref):
    """Turn a catalogue pin into a commit id inside the checkout.

    A bare tag such as ``v1.8.0`` is a name, not an object: resolve explicitly -- commit,
    then tag, then remote branch -- and return ``None`` when nothing matches, so the
    caller can report FETCH_FAILED with the ref it tried.
    """
    candidates = [ref, f"refs/tags/{ref}", f"origin/{ref}", f"refs/remotes/origin/{ref}"]
    for candidate in candidates:
        commit = _git(path, "rev-parse", "--verify", "--quiet", f"{candidate}^{{commit}}")
        if commit:
            return commit
    return None


def _repair_checkout(path, entry, ref):
    """Fetch the pinned ref and detach the checkout at it."""
    url = entry.get("upstream")
    print(f"{path.name}: HEAD is not {ref}, repairing from {url}", flush=True)
    for command in (
        ["git", "-C", str(path), "fetch", "--tags", "--force", url],
        ["git", "-C", str(path), "checkout", "--detach", ref],
    ):
        if subprocess.run(command, timeout=3600).returncode != 0:
            return {"id": path.name, "status": COMMIT_MISMATCH,
                    "reason": f"repair failed at {' '.join(command[3:5])}"}
    head = _git(path, "rev-parse", "HEAD")
    if head == ref or resolve_ref(path, ref) == head:
        return {"id": path.name, "status": FOUND, "actual_commit": head}
    return {"id": path.name, "status": COMMIT_MISMATCH,
            "reason": f"repaired checkout is at {head}, expected {ref}"}


def fetch(catalogue, only=None, shallow=False, cache=None, repair=False):
    """Clone the pinned checkouts.  Requires network; never called by a run.

    An existing checkout is reconciled with the catalogue: when its HEAD is not the
    pinned commit the run reports COMMIT_MISMATCH, and ``repair=True`` fetches the
    pin and checks it out instead.  Without that, a pin bump silently rebuilt the
    old tree (which is exactly how the ops-transformer v9.2.1 bump first went
    wrong): the clone stayed at the previous commit and the build read it.
    """
    names = list(catalogue["sources"])
    if only:
        names = only
        unknown = [item for item in names if item not in catalogue["sources"]]
        if unknown:
            raise SystemExit(f"unknown source(s): {', '.join(unknown)}")
    results = []
    root = Path(cache).expanduser() if cache else source_root(catalogue)
    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        entry = catalogue["sources"][name]
        path = checkout_path(catalogue, name, cache)
        ref = entry.get("commit") or entry.get("tag")
        if path.is_dir() and (path / ".git").exists() and ref:
            commit = resolve_ref(path, ref)
            if commit:
                state = inspect(catalogue, name, cache)
                if state["status"] == COMMIT_MISMATCH and repair:
                    state = _repair_checkout(path, entry, ref)
                results.append(state)
                continue
            print(f"{name}: present checkout does not contain {ref}, re-cloning", flush=True)
            shutil.rmtree(path, ignore_errors=True)
        elif path.is_dir() and (path / ".git").exists():
            results.append({"id": name, "status": "SKIPPED", "reason": "already present"})
            continue
        url = entry.get("upstream")
        if not url or not ref:
            results.append({"id": name, "status": UNPINNED, "reason": "no url or pin"})
            continue
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
        print(f"fetching {name} from {url} @ {ref}", flush=True)
        clone = ["git", "clone", "--no-checkout"]
        if shallow:
            clone += ["--depth", "1"]
        clone += [url, str(path)]
        if subprocess.run(clone, timeout=3600).returncode != 0:
            results.append({"id": name, "status": "FETCH_FAILED", "reason": "git clone"})
            continue
        commit = resolve_ref(path, ref)
        if commit is None:
            results.append({"id": name, "status": "FETCH_FAILED",
                            "reason": f"the clone does not contain {ref}"})
            continue
        checkout = ["git", "-C", str(path), "checkout", "--detach", commit]
        if subprocess.run(checkout, timeout=1800).returncode != 0:
            results.append({"id": name, "status": "FETCH_FAILED", "reason": "git checkout"})
            continue
        submodules = entry.get("submodules") or {}
        if submodules:
            update = ["git", "-C", str(path), "submodule", "update", "--init", "--recursive",
                      *submodules]
            if subprocess.run(update, timeout=3600).returncode != 0:
                results.append({"id": name, "status": "FETCH_FAILED",
                                "reason": "git submodule update"})
                continue
        results.append(inspect(catalogue, name, cache))
    return results


def summarise(records):
    counts = {}
    for record in records:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true",
                        help="verify the checkouts already on this host (no network)")
    action.add_argument("--fetch", action="store_true",
                        help="clone the pinned checkouts; needs network")
    action.add_argument("--record-licenses", action="store_true",
                        help="print the licence each checkout carries")
    parser.add_argument("--only", type=lambda value: [v.strip() for v in value.split(",") if v.strip()])
    parser.add_argument("--shallow", action="store_true", help="with --fetch: --depth 1")
    parser.add_argument("--repair", action="store_true",
                        help="with --fetch: check an existing checkout out at the pinned commit")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--catalogue", type=Path,
                        help="read this catalogue file instead of deriving it from the manifest")
    parser.add_argument("--manifest", type=Path,
                        help="dependency manifest to derive the catalogue from")
    parser.add_argument("--source-cache", type=Path,
                        help="where the checkouts live (default: the manifest's "
                             "source_catalog.root, i.e. ascend_ep/third_party; $EP_SOURCE_CACHE "
                             "also works)")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    catalogue = load_catalogue(args.catalogue, args.manifest)
    # One cache: an explicit --source-cache wins, then $EP_SOURCE_CACHE, then the
    # repository's own third_party/ (source_catalog.root).  A bare --catalogue keeps the
    # root that file declares, which is what the tests rely on.
    cache = None if args.catalogue else Path(
        source_catalog.resolve_source_cache(args.source_cache, manifest))
    state = catalogue_state(catalogue, args.catalogue, manifest)

    if args.fetch:
        records = fetch(catalogue, args.only, args.shallow, cache, repair=args.repair)
    else:
        records = inspect_all(catalogue, args.only, cache)

    if args.json:
        print(json.dumps({"catalog": state, "sources": records,
                          "counts": summarise(records)}, indent=2))
    else:
        if state["state"] == STALE_CATALOG:
            print(f"STALE_CATALOG: {state['path']} is not what the manifest derives:")
            for line in state["diffs"]:
                print(f"  {line}")
            print("  fix: python scripts/source_catalog.py --write")
        elif state["state"] == source_catalog.MISSING:
            print(f"MISSING_CATALOG: {state['path']} does not exist "
                  f"(fix: python scripts/source_catalog.py --write)")
        width = max(len(record["id"]) for record in records) + 2
        print(f"{'source':{width}s} {'status':18s} commit / reason")
        for record in records:
            detail = record.get("actual_commit") or record.get("reason") or ""
            print(f"{record['id']:{width}s} {record['status']:18s} {detail}")
        print()
        print("counts:", summarise(records))

    if args.record_licenses:
        print()
        for record in records:
            if record["status"] == FOUND:
                print(f"{record['id']}: license={record.get('license')} "
                      f"file={record.get('license_file')}")

    # A check is a gate: a missing or mismatched checkout is not a warning, and neither is
    # a generated catalogue that no longer matches the manifest it claims to come from.
    if args.check:
        ok = all(record["status"] in (FOUND, UNPINNED) for record in records)
        return 0 if ok and state["state"] in (source_catalog.FRESH, "UNCHECKED") else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
