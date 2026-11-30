"""Derive the third-party source catalogue from the dependency manifest.

``ascend_ep/third_party/sources.yaml`` used to be a *second*, hand-maintained list of the
same upstream checkouts as ``dependencies/manifest.yaml``.  Two lists of pins drift, and
both of the drifts this repository actually shipped were only visible in the gap between
them:

* four MoonEP dependencies shared one checkout directory while pinning two different
  commits, so ``pip install -e`` installed whichever branch was checked out last;
* the SHMEM pin recorded CANN release names (``8.2.RC1``, ``8.3.RC1``) as if they were
  SHMEM release tags, so the pin resolved to nothing upstream.

This module closes the gap by making the manifest the only authority:
``build()`` derives the catalogue from it, ``--write`` regenerates the file, and
``--check`` exits non-zero with a field-level diff when the checked-in copy disagrees.

```sh
python scripts/source_catalog.py --check       # exit 1 + the diff when the file is stale
python scripts/source_catalog.py --write       # regenerate third_party/sources.yaml
python scripts/source_catalog.py --json        # the same data, for automation
python scripts/source_catalog.py --check --manifest /tmp/manifest.yaml --out /tmp/sources.yaml
```

The emitted file keeps the schema ``scripts/fetch_third_party.py`` and
``scripts/native_build.py`` read (``schema_version: 1``, one mapping per source), so the
offline tooling did not have to change shape -- only its authority.

Derivation rules, each one a bug this repository already had:

* one checkout directory holds exactly one commit; a second commit needs a second
  directory (MoonEP ``dev_npu`` -> ``MoonEP_dev_npu``, ``dev_server_dedup`` ->
  ``MoonEP_dev_server_dedup``).  ``build`` refuses to emit a colliding catalogue;
* a release-tag pin is recorded together with the commit the tag resolved to, because the
  tag is only a name and the commit is what the measurement depends on;
* two dependencies installed from the same checkout are one catalogue entry that lists
  both ids (``dependency`` names it, ``dependencies`` lists them);
* a dependency whose source lives in this repository (``pin.kind: in_repo``) is not a
  checkout and is not listed: it is present by construction and verified by its build.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys

import yaml

#: ``ascend_ep/ep/04_scripts``
ROOT = Path(__file__).resolve().parents[1]
#: ``ascend_ep`` -- the repository package the manifest's paths are relative to
PACKAGE = ROOT.parent.parent
MANIFEST = ROOT / "dependencies" / "manifest.yaml"

#: The exact banner every generated catalogue must start with.
HEADER = (
    "# GENERATED FILE \u2014 do not edit. Regenerate with: "
    "python scripts/source_catalog.py --write\n"
    "# Authority: ascend_ep/ep/04_scripts/dependencies/manifest.yaml\n"
)
#: Rest of the banner, after the two mandated lines.
PREAMBLE = """\
#
# One entry per checkout.  `commit` is the full 40-hex object id `git rev-parse HEAD` must
# print in that directory; `tag` is only the name that has to resolve to it.  `dependency`
# is the dependency id that names the checkout, `dependencies` lists every id installed
# from it, so a shared checkout is visible instead of implied.
#
# Populate it from a machine with network (`python scripts/fetch_third_party.py --fetch`),
# copy `ascend_ep/third_party/` to the target host, then verify there
# (`python scripts/fetch_third_party.py --check`; `bash scripts/install_deps.sh --offline`).
"""

#: ``source_catalog`` declaration defaults: relative to the repository package (ascend_ep/).
DECLARATION = {
    "root": "third_party",
    "artifacts": "packages/native",
    "wheelhouse": "packages/wheelhouse",
    "generated": "third_party/sources.yaml",
}

SCHEMA_VERSION = 1
#: Environment variable that overrides the checkout directory for every tool.
ENV_SOURCE_CACHE = "EP_SOURCE_CACHE"

FRESH = "FRESH"
STALE_CATALOG = "STALE_CATALOG"
MISSING = "MISSING_CATALOG"

FULL_SHA = re.compile(r"^[0-9a-f]{40}$")

#: Command heads that install a package instead of building one.  The catalogue keeps the
#: two apart because "built a kernel here" and "installed a python package" are different
#: claims (``scripts/native_build.py`` reports them differently).
INSTALL_HEADS = ("pip", "pip3", "uv")


class SourceCatalogError(ValueError):
    """A manifest that cannot be turned into a coherent catalogue."""


# --------------------------------------------------------------------------- manifest --
def load_manifest(path=None):
    """Load the dependency manifest, or fail loudly.

    Deliberately not validated with ``scripts.doctor.validate_manifest``: this module is
    also the place that catches manifest *shape* errors the doctor accepts (a short SHA,
    two commits in one directory), so it must be able to read a broken manifest and say
    what is wrong with it.
    """
    path = Path(path or MANIFEST)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SourceCatalogError(f"{path}: not a mapping")
    if not isinstance(data.get("dependencies"), list):
        raise SourceCatalogError(f"{path}: no dependencies list")
    return data


def declaration(manifest=None):
    """The ``source_catalog`` block with the defaults filled in."""
    block = dict(DECLARATION)
    block.update({key: value for key, value in ((manifest or {}).get("source_catalog") or {}).items()
                  if value is not None})
    return block


def catalogue_path(manifest=None, package=None):
    """Where the generated catalogue lives, per the manifest declaration."""
    return Path(package or PACKAGE) / declaration(manifest)["generated"]


def source_root(manifest=None, package=None):
    """The one directory pinned checkouts live in: ``<package>/<source_catalog.root>``."""
    return (Path(package or PACKAGE) / declaration(manifest)["root"]).resolve()


def default_source_cache(manifest=None, package=None):
    """The default checkout directory as a string: the repository's own ``third_party/``.

    One cache, not two: ``fetch_third_party.py`` writes here, ``dependency_plan.py`` reads
    here, and ``install_deps.sh`` runs that plan.  ``$EP_SOURCE_CACHE`` still overrides it
    for an air-gapped host that mounts the cache somewhere else.
    """
    return str(source_root(manifest, package))


def resolve_source_cache(explicit=None, manifest=None, package=None):
    """``--source-cache`` -> ``$EP_SOURCE_CACHE`` -> the repository's ``third_party/``."""
    candidate = explicit or os.environ.get(ENV_SOURCE_CACHE) or None
    if candidate:
        return os.path.expanduser(os.path.expandvars(str(candidate)))
    return default_source_cache(manifest, package)


# -------------------------------------------------------------------------- derivation --
def _source_pin(entry):
    return ((entry.get("install_spec") or {}).get("source") or {}).get("pin") or {}


def _source_block(entry):
    return (entry.get("install_spec") or {}).get("source") or {}


def _is_in_repo(source):
    """True when the "checkout" is this repository (nothing to fetch, nothing to verify)."""
    source = source or {}
    url = str(source.get("url") or "").strip()
    pin_kind = (source.get("pin") or {}).get("kind")
    return url in ("", "in-repo", ".") or pin_kind == "in_repo"


def _resolved_commit(entry, manifest):
    """The commit the entry's pin resolves to, or ``None`` when it is unpinned.

    A ``commit`` pin names the object directly.  A ``release_tag`` pin names a tag, so the
    commit comes from the entry's recorded ``commit`` -- and, when that is absent, from the
    manifest's ``shmem_compatibility`` block, which is where a tag is documented together
    with the commit it resolved to.
    """
    pin = _source_pin(entry)
    kind = pin.get("kind")
    if kind == "commit":
        return pin.get("value")
    if kind == "release_tag":
        recorded = entry.get("commit")
        if recorded:
            return recorded
        tags = (manifest.get("shmem_compatibility") or {}).get("tags") or {}
        return (tags.get(pin.get("value")) or {}).get("commit")
    return None


def _resolved_tag(entry):
    pin = _source_pin(entry)
    return pin.get("value") if pin.get("kind") == "release_tag" else None


#: A shell assignment prefix (`VAR=value`) or `env VAR=value` does not change what a step
#: installs; it only says how the build is configured.
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def _strip_env_prefix(tokens):
    """Drop `env` and `VAR=value` prefixes, returning the command that actually runs."""
    index = 0
    if index < len(tokens) and tokens[index].lower() == "env":
        index += 1
    while index < len(tokens) and _ASSIGNMENT.match(tokens[index]):
        index += 1
    return tokens[index:]


def _is_install_step(command):
    tokens = _strip_env_prefix(str(command or "").strip().split())
    if not tokens:
        return False
    head = tokens[0].lower()
    if head in INSTALL_HEADS:
        return True
    if head.startswith("python") and "-m" in tokens:
        return "pip" in tokens
    return False


def _operators(entry):
    """The operator ids in ``required_by`` (``operator:<id>``), in manifest order."""
    operators = []
    for token in entry.get("required_by") or ():
        if isinstance(token, str) and token.startswith("operator:"):
            identifier = token.split(":", 1)[1]
            if identifier not in operators:
                operators.append(identifier)
    return operators


def _unique(values):
    seen = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen


def _build_source(source_id, entries, manifest):
    """One catalogue entry, derived from every dependency installed from that checkout."""
    entries = sorted(entries, key=lambda entry: entry.get("id") or "")
    primary = entries[0]
    pins = {(_resolved_commit(entry, manifest), _resolved_tag(entry)) for entry in entries}
    if len(pins) > 1:
        raise SourceCatalogError(
            f"{source_id}: the dependencies installed from this checkout disagree about "
            f"the pin {sorted(pins)}; one directory can only hold one commit")
    commit, tag = pins.pop()
    if commit is not None and not FULL_SHA.match(str(commit)):
        raise SourceCatalogError(
            f"{source_id}: commit {commit!r} is not a full 40-hex object id; a short SHA "
            f"is not a pin")
    directories = {str(_source_block(entry).get("directory") or "").strip() for entry in entries}
    if len(directories) > 1:
        raise SourceCatalogError(
            f"{source_id}: dependencies share a source id but name different directories "
            f"{sorted(directories)}")
    directory = directories.pop()
    if not directory:
        raise SourceCatalogError(f"{source_id}: install_spec.source.directory is empty")
    environments = {entry.get("environment") for entry in entries}
    if len(environments) > 1:
        raise SourceCatalogError(
            f"{source_id}: one checkout cannot be installed into several environments "
            f"{sorted(environments)}")
    submodules = {}
    for entry in entries:
        for sub_path, sub_commit in (entry.get("submodules") or {}).items():
            previous = submodules.setdefault(sub_path, sub_commit)
            if previous != sub_commit:
                raise SourceCatalogError(
                    f"{source_id}: submodule {sub_path} is pinned to two commits "
                    f"{previous} and {sub_commit}")
            if not FULL_SHA.match(str(sub_commit)):
                raise SourceCatalogError(
                    f"{source_id}: submodule {sub_path} commit {sub_commit!r} is not a full "
                    f"40-hex object id")

    # A checkout may install more than one distribution, and a module name is not a
    # distribution name.  Record the declared package identity so the catalogue (and
    # every report derived from it) can state "distribution X, module Y" instead of
    # guessing one from the other.
    packages = [(entry.get("package") or {}) for entry in entries if entry.get("package")]
    package = {}
    if packages:
        for key in ("distribution", "version", "version_kind", "version_prefix",
                    "version_contains_commit", "version_source", "directory"):
            values = {str(item.get(key)) for item in packages if item.get(key) is not None}
            if len(values) > 1:
                raise SourceCatalogError(
                    f"{source_id}: dependencies disagree about package.{key} {sorted(values)}")
            if values:
                package[key] = values.pop()
        modules = _unique(module for item in packages for module in (item.get("modules") or ()))
        if modules:
            package["modules"] = modules
    package_directories = {str(_source_block(entry).get("package_directory") or "").strip()
                           for entry in entries}
    package_directories.discard("")
    if len(package_directories) > 1:
        raise SourceCatalogError(
            f"{source_id}: dependencies share a source id but name different package "
            f"directories {sorted(package_directories)}")
    package_directory = package_directories.pop() if package_directories else None

    install, build = [], []
    for entry in entries:
        for command in (entry.get("install_spec") or {}).get("steps") or ():
            run = str((command or {}).get("run") or "").strip()
            if not run:
                continue
            (install if _is_install_step(run) else build).append(run)
    entry = {
        "dependency": primary.get("id"),
        "dependencies": [item.get("id") for item in entries],
        "upstream": _source_block(primary).get("url"),
        "commit": commit,
    }
    if tag:
        entry["tag"] = tag
    entry.update({
        "directory": directory,
        "python_modules": _unique(module for item in entries for module in (item.get("modules") or ())),
        "environment": primary.get("environment"),
        "install": _unique(install),
        "build": _unique(build),
        "operators": sorted({operator for item in entries for operator in _operators(item)}),
        "license": primary.get("license"),
        "notes": primary.get("notes"),
    })
    if submodules:
        # A submodule is part of the pinned source: without it the checkout is not the
        # revision that was built, and an offline host cannot fetch it later.
        entry["submodules"] = dict(sorted(submodules.items()))
    if package:
        entry["package"] = dict(sorted(package.items()))
    if package_directory:
        entry["package_directory"] = package_directory
    branches = {entry.get("branch") for entry in entries if entry.get("branch")}
    if len(branches) > 1:
        raise SourceCatalogError(
            f"{source_id}: one checkout cannot track several branches {sorted(branches)}")
    if branches:
        # The branch a pin belongs to is part of the pin: MoonEP ships two branches whose
        # module names collide, so "the default branch" is not an acceptable answer.
        entry["branch"] = branches.pop()
    patterns = {entry.get("release_tag_pattern") for entry in entries
                if entry.get("release_tag_pattern")}
    if len(patterns) > 1:
        raise SourceCatalogError(
            f"{source_id}: several release tag patterns {sorted(patterns)}")
    if patterns:
        entry["release_tag_pattern"] = patterns.pop()
    if not commit and not tag:
        entry["status"] = "unpinned"
    return entry


def build(manifest=None):
    """The catalogue, derived from the manifest.  Pure when ``manifest`` is passed in."""
    manifest = load_manifest() if manifest is None else manifest
    declared = declaration(manifest)
    groups = {}
    for entry in manifest.get("dependencies") or ():
        if not isinstance(entry, dict):
            continue
        source_id = entry.get("source_id")
        if not source_id:
            continue
        source = _source_block(entry)
        if _is_in_repo(source):
            continue
        groups.setdefault(str(source_id), []).append(entry)
    sources = {source_id: _build_source(source_id, groups[source_id], manifest)
               for source_id in sorted(groups)}
    collisions = checkout_collisions(manifest)
    if collisions:
        raise SourceCatalogError("; ".join(collisions))
    return {
        "schema_version": SCHEMA_VERSION,
        "root": declared["root"],
        "artifacts": declared["artifacts"],
        "wheelhouse": declared["wheelhouse"],
        "sources": sources,
        "vendored": _vendored(manifest),
        "system_provided": _system_provided(manifest),
    }


def checkout_collisions(manifest=None):
    """One checkout directory, one commit: report every dependency that breaks it.

    Two dependencies may share a directory when they pin the *same* commit -- that is one
    checkout installed twice (``deep-ep`` + ``deep-ep-experimental``).  Two different
    commits in one mutable directory is the MoonEP bug: ``pip install -e`` then points at
    whichever ``git checkout`` ran last, and nothing in the result says which.
    """
    manifest = load_manifest() if manifest is None else manifest
    by_directory = {}
    for entry in manifest.get("dependencies") or ():
        if not isinstance(entry, dict):
            continue
        source = _source_block(entry)
        if _is_in_repo(source):
            continue
        directory = str(source.get("directory") or "").strip()
        if not directory:
            continue
        pin = (_resolved_commit(entry, manifest), _resolved_tag(entry))
        by_directory.setdefault(directory, {}).setdefault(pin, []).append(entry.get("id"))
    problems = []
    for directory, pins in sorted(by_directory.items()):
        if len(pins) <= 1:
            continue
        groups = [f"{sorted(ids)} pin {pin[0] or pin[1] or 'nothing'}"
                  for pin, ids in sorted(pins.items(), key=lambda item: str(item[0]))]
        problems.append(
            f"checkout directory {directory!r} is claimed with different pins: "
            + "; ".join(groups)
            + ". Give each commit its own directory (MoonEP: MoonEP_dev_npu and "
              "MoonEP_dev_server_dedup), because `pip install -e` follows the directory, "
              "not the pin")
    return problems


def _vendored(manifest):
    vendored = {}
    for entry in manifest.get("dependencies") or ():
        if not isinstance(entry, dict) or entry.get("ownership") != "vendored":
            continue
        check = entry.get("check") or {}
        pin = entry.get("pin") or {}
        verify = list((entry.get("install_spec") or {}).get("verify") or ())
        if not verify and pin.get("verify"):
            verify = [pin["verify"]]
        vendored[entry.get("id")] = {
            "path": check.get("root"),
            "commit": pin.get("value"),
            "verify": verify,
        }
    return vendored


def _system_provided(manifest):
    """Everything the host provides: never vendored, never installed by this project."""
    return sorted(entry.get("id") for entry in manifest.get("dependencies") or ()
                  if isinstance(entry, dict) and entry.get("ownership") == "host"
                  and (entry.get("install_spec") or {}).get("mode") in ("none", "manual"))


# ---------------------------------------------------------------------------- emission --
def render(manifest=None):
    """The catalogue as the exact text ``--write`` puts on disk."""
    body = yaml.safe_dump(build(manifest), allow_unicode=True, sort_keys=False,
                          width=100, default_flow_style=False)
    return HEADER + PREAMBLE + body


def write(manifest=None, path=None, package=None):
    """Regenerate the catalogue.  Returns the path written."""
    manifest = load_manifest() if manifest is None else manifest
    path = Path(path) if path else catalogue_path(manifest, package)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = render(manifest)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


def normalise(text):
    """Compare and write in LF: the repository is checked out with CRLF on Windows."""
    return str(text).replace("\r\n", "\n").replace("\r", "\n")


def check(manifest=None, path=None, package=None):
    """Is the checked-in catalogue what the manifest says?  Returns a record, never raises.

    ``state`` is ``FRESH``, ``STALE_CATALOG`` (the file exists but disagrees) or
    ``MISSING_CATALOG``.  ``diffs`` names the field that differs, so the fix is obvious
    without diffing two 250-line YAML files by eye.
    """
    manifest = load_manifest() if manifest is None else manifest
    path = Path(path) if path else catalogue_path(manifest, package)
    expected = render(manifest)
    record = {"path": str(path), "state": FRESH, "diffs": []}
    if not path.is_file():
        record.update(state=MISSING, diffs=[f"{path} does not exist"],
                      hint="python scripts/source_catalog.py --write")
        return record
    actual = path.read_text(encoding="utf-8", errors="replace")
    if normalise(actual) == normalise(expected):
        return record
    diffs = []
    if not normalise(actual).startswith(normalise(HEADER)):
        diffs.append("the file does not start with the generated-file banner "
                     "(it was edited by hand)")
    try:
        expected_data = yaml.safe_load(normalise(expected)) or {}
        actual_data = yaml.safe_load(normalise(actual)) or {}
    except yaml.YAMLError as exc:
        diffs.append(f"the file is not valid YAML: {exc}")
        expected_data = actual_data = None
    if isinstance(expected_data, dict) and isinstance(actual_data, dict):
        diffs.extend(_differences(expected_data, actual_data))
    if not diffs:
        diffs.append("the file differs only in formatting/comments")
    record.update(state=STALE_CATALOG, diffs=diffs[:40],
                  hint="python scripts/source_catalog.py --write")
    return record


def _differences(expected, actual, path=""):
    """Field-level differences between two parsed YAML documents."""
    diffs = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in expected:
            if key not in actual:
                diffs.append(f"{path}{key}: missing on disk (the manifest declares it)")
            else:
                diffs.extend(_differences(expected[key], actual[key], f"{path}{key}."))
        for key in actual:
            if key not in expected:
                diffs.append(f"{path}{key}: on disk but not in the manifest")
        return diffs
    if isinstance(expected, list) and isinstance(actual, list):
        if expected != actual:
            diffs.append(f"{path.rstrip('.')}: manifest {expected!r} != on disk {actual!r}")
        return diffs
    if expected != actual:
        diffs.append(f"{path.rstrip('.')}: manifest {expected!r} != on disk {actual!r}")
    return diffs


# --------------------------------------------------------------------------------- cli --
def _utf8_stdout():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):  # pragma: no cover - pytest capture
            pass


def main(argv=None):
    _utf8_stdout()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true",
                        help="exit 1 (with a diff) when the checked-in catalogue is stale")
    action.add_argument("--write", action="store_true",
                        help="regenerate the catalogue from the manifest")
    action.add_argument("--json", action="store_true", help="print the derived catalogue")
    parser.add_argument("--manifest", type=Path, help="dependency manifest to read")
    parser.add_argument("--out", type=Path,
                        help="catalogue path (default: the manifest's source_catalog.generated)")
    parser.add_argument("--source", action="append",
                        help="with --json: restrict the output to one source id (repeatable)")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    path = args.out or catalogue_path(manifest)

    if args.write:
        written = write(manifest, path)
        sources = len(build(manifest)["sources"])
        print(f"wrote {written} ({sources} sources) from {args.manifest or MANIFEST}")
        return 0

    if args.json:
        data = build(manifest)
        if args.source:
            unknown = sorted(set(args.source) - set(data["sources"]))
            if unknown:
                raise SystemExit(f"unknown source id(s): {', '.join(unknown)}")
            data = {**data, "sources": {name: data["sources"][name] for name in args.source}}
        print(json.dumps(data, indent=2))
        return 0

    record = check(manifest, path)
    if record["state"] == FRESH:
        print(f"OK {record['path']} matches {args.manifest or MANIFEST}")
        return 0
    print(f"{record['state']}: {record['path']} does not match the manifest")
    for line in record["diffs"]:
        print(f"  {line}")
    print(f"  fix: {record['hint']}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
