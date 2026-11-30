"""Dependency version audit: one manifest, and every other statement must agree.

The manifest (``dependencies/manifest.yaml``) is the only authority for a dependency's
version, commit, release tag, checkout directory, environment and install recipe.  Every
other file that mentions one of those facts is a *derived* statement: the environment
files, ``environments/map.yaml``, ``operators/registry.yaml``'s
``implementation.dependencies`` block, the generated ``third_party/sources.yaml``, the
requirement files, the installers and the documentation.  Each of them has drifted at
least once in this repository:

* one ``megatron`` pin served two families that need different Megatron Core releases
  (0.20.0 for the pure-Megatron operators, 0.12.1 for MindSpeed v26.1.0_core_r0.12.1), so a run
  imported whichever revision was installed last;
* ``dependencies/README.md`` and ``dependencies/platform_support.yaml`` still quoted the
  ``mega-moe`` commit the manifest had already replaced;
* the install paths still described ``torch 2.6.0`` / ``torch_npu 2.6.0.post3`` after the
  container moved to 2.10.0 / 2.10.0.post4.

This module is the gate.  ``--check`` prints PASS / WARNING / FAIL per check and exits 0
when nothing FAILs, 1 when something does, 2 on an invalid invocation:

```sh
python scripts/dependency_audit.py                       # the same as --check
python scripts/dependency_audit.py --check --runtime     # + installed-vs-declared
python scripts/dependency_audit.py --check --strict-runtime
python scripts/dependency_audit.py --check --json /tmp/dependency_audit.json
python scripts/dependency_audit.py --check --write-report --runtime
```

Checks:

a. ``required_by`` <-> the operator registry, both ways: every ``operator:<id>`` in a
   dependency's ``required_by`` is a real operator whose environment can reach that
   dependency, and every dependency in an operator's
   ``implementation.dependencies.lock_reference`` declares that operator (and vice versa);
   the registry's declared environment must be the one ``map.yaml`` assigns.
b. every dependency's environment exists as a declared environment file, and the
   environment graph itself is coherent (schema, inheritance, symmetric ``conflicts_with``).
c. the generated ``third_party/sources.yaml`` matches the manifest -- delegated to
   :func:`scripts.source_catalog.check`, never re-implemented here.
d. one checkout directory per dependency; no two dependencies that install the same module
   name (or the same directory) at different pins land in one environment.
e. commit ids quoted in the documentation resolve to a declared pin: a full 40-hex object
   id must be a manifest pin (or a commit the operator registry declares), a 7..39-hex
   prefix must prefix one.  Lines that explicitly name a *historical* revision ("the old
   ...", "no longer", "not the pin") are skipped and counted, so a "Not the pin" table
   stays legal while a stale claim does not.
f. Megatron version strings (``core_rX.Y.Z``, ``core_vX.Y.Z``, ``Megatron Core X.Y.Z``)
   agree with the Megatron revision that runs the operator whose README states them; a
   version no pin declares -- the old ``0.12.0``-era claims -- is a FAIL, and quoting the
   *other* family's revision requires naming that family on the same line.
g. install paths contain no hard-coded ``name==version`` that contradicts the manifest
   (``scripts/install_deps.sh``, ``scripts/dependency_plan.py``, ``README.md``,
   ``docs/installation.md``, ``dependencies/python/*.txt``).
h. ``--runtime`` (optional): the current interpreter's installed distributions against the
   declared pins.  A module that is not importable is a WARNING ("not installed here"), and
   an installed version that differs is a WARNING because the audit cannot fix a host that
   is not the benchmark image; ``--strict-runtime`` promotes that mismatch to FAIL for a
   prepared image or CI.
i. the auxiliary tables that repeat a pin (``dependencies/platform_support.yaml``,
   ``dependencies/distributions.yaml``) agree with the manifest, so they cannot become a
   second catalogue.

Nothing here writes to the repository except ``--json PATH`` and ``--write-report``, and
nothing installs, fetches or imports a device library.
"""
import argparse
import importlib.metadata
import importlib.util
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]                 # ascend_ep/ep/04_scripts
PACKAGE = ROOT.parent.parent                               # ascend_ep
REPO = PACKAGE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import registry as operator_registry           # noqa: E402
from scripts import source_catalog                        # noqa: E402

PASS, WARNING, FAIL, SKIP = "PASS", "WARNING", "FAIL", "SKIP"
STATUSES = (PASS, WARNING, FAIL, SKIP)

MANIFEST = ROOT / "dependencies" / "manifest.yaml"
ENVIRONMENT_DIR = ROOT / "dependencies" / "environments"
REPORT_DIR = PACKAGE / "reports"
REPORT_MD = "dependency_version_audit.md"
REPORT_JSON = "dependency_version_audit.json"

#: Full object ids, and the short prefixes a document is allowed to quote.  The
#: lookarounds keep a decimal such as ``0.000123456`` (a formatting example in
#: ``docs/reporting.md``) from being read as a commit prefix.
FULL_SHA = re.compile(r"(?<![\d.])[0-9a-f]{40}(?![\d.])")
SHORT_SHA = re.compile(r"(?<![\d.])[0-9a-f]{7,39}(?![\d.])")
#: ``name==version`` as an install line writes it.  The version must start with a digit so
#: a shell ``[ "$a" == "$b" ]`` comparison is not mistaken for a pin.
PIP_PIN = re.compile(r"\b([A-Za-z0-9][A-Za-z0-9._-]*)==([0-9][0-9A-Za-z.+!_-]*)")
#: Megatron revision spellings the documentation uses (markdown emphasis allowed).  Group 1
#: is a ``core_vX.Y.Z`` tag, group 2 a ``core_rX.Y.Z`` branch/tag, group 3 the number after
#: ``Megatron``/``Megatron Core``.
MEGATRON_VERSION = re.compile(
    r"(core_v\d+\.\d+\.\d+)|(core_r\d+\.\d+\.\d+)|Megatron(?:\s+Core)?[\s*_`]*(\d+\.\d+\.\d+)")
PLAIN_VERSION = re.compile(r"\b(\d+\.\d+\.\d+)\b")
#: A MindSpeed release tag/branch contains a ``core_rX.Y.Z`` substring but names the
#: MindSpeed pin.  Stripped before Megatron-claim matching so "MindSpeed
#: v26.1.0_core_r0.12.1 pairs with Megatron Core 0.12.1" is one claim, not a conflict.
MINDSPEED_RELEASE = re.compile(r"v?\d+\.\d+\.\d+_core_r\d+\.\d+\.\d+")
MINDSPEED_BRANCH = re.compile(r"MindSpeed\s*(?:[：:]\s*)?(?:\*\*)?core_r\d+\.\d+\.\d+")
#: A line that names a revision in order to say it is *not* the pin.
NOT_PIN_MARKERS = (
    "not the pin", "not this pin", "no longer", "gone upstream", "is history",
    "is stale", "was stale", "older ", "the old ", "intermediate", "deprecated",
    "superseded", "obsolete", "不是", "旧",
)
#: The 0.12.0-era claims this audit exists to keep out.
LEGACY_MEGATRON_VERSIONS = ("0.12.0",)

#: Requirement files that pin build tools, not benchmark dependencies.
BUILD_TOOL_FILES = {"bootstrap.txt"}


# --------------------------------------------------------------------------- context --
@dataclass
class Context:
    """Everything a check reads, so a test can hand in its own tree."""

    root: Path = ROOT
    package: Path = PACKAGE
    manifest: dict = field(default_factory=dict)
    #: ``{operator: {"environment", "lock_reference", "commit"}}``
    operators: dict = field(default_factory=dict)
    #: ``{operator: environment}`` from ``environments/map.yaml``
    assignments: dict = field(default_factory=dict)
    #: ``{operator: closure}`` from ``environments/map.yaml``
    closures: dict = field(default_factory=dict)
    #: ``{environment: entry}`` from ``environments/*.yaml``
    environments: dict = field(default_factory=dict)
    #: The template ``operator_<id>`` environments are materialised from (``map.yaml``).
    template: str = ""
    #: Why the operator registry could not be read, or ``None``.
    registry_error: str = ""
    #: Documentation that states dependency facts.
    docs: list = field(default_factory=list)
    #: Install paths that may hard-code a version.
    install_paths: list = field(default_factory=list)
    #: Requirement files under ``dependencies/python``.
    requirement_files: list = field(default_factory=list)
    #: Auxiliary tables that repeat a pin.
    auxiliary_tables: list = field(default_factory=list)
    #: Runtime comparison requested (``--runtime``).
    runtime: bool = False
    strict_runtime: bool = False

    @property
    def dependencies(self):
        return {entry["id"]: entry for entry in self.manifest.get("dependencies") or ()
                if isinstance(entry, dict) and entry.get("id")}


def default_docs(root=ROOT, package=PACKAGE, repo=REPO):
    """The documentation that states dependency facts, in report order."""
    docs = [root / "README.md", root / "dependencies" / "README.md"]
    docs += sorted((root / "docs").glob("*.md"))
    docs += [root / "operators" / "README.md"]
    docs += sorted((root / "operators").glob("*/README.md"))
    docs += [repo / ".agents" / "skills" / "ascend-ep-benchmark" / "SKILL.md"]
    return [path for path in docs if path.is_file()]


def default_install_paths(root=ROOT):
    return [root / "scripts" / "install_deps.sh", root / "scripts" / "dependency_plan.py",
            root / "README.md", root / "docs" / "installation.md"]


def default_requirement_files(root=ROOT):
    return sorted((root / "dependencies" / "python").glob("*.txt"))


def default_auxiliary_tables(root=ROOT):
    return [root / "dependencies" / "platform_support.yaml",
            root / "dependencies" / "distributions.yaml"]


def load_context(manifest=None, root=None, package=None, repo=None, runtime=False,
                 strict_runtime=False):
    """Read the repository state the checks audit."""
    root = Path(root or ROOT)
    package = Path(package or PACKAGE)
    repo = Path(repo or REPO)
    if manifest is None:
        manifest = yaml.safe_load(
            (root / "dependencies" / "manifest.yaml").read_text(encoding="utf-8")) or {}
    environments = operator_registry.environments()
    default, assignments = operator_registry.environment_assignments()
    closures = operator_registry.environment_closures()
    operators, error = {}, ""
    try:
        for operator_id, spec in operator_registry.registry().items():
            operators[operator_id] = {
                "environment": spec.environment,
                "lock_reference": list((spec.implementation or {}).get("dependencies", {})
                                       .get("lock_reference") or ()),
                "commit": spec.commit,
            }
    except (ValueError, KeyError, yaml.YAMLError) as exc:
        # A registry that cannot be read is a finding of its own (check a), not a crash.
        error = f"{type(exc).__name__}: {exc}"
        operators = _operators_from_yaml(root / "operators" / "registry.yaml", assignments)
    return Context(root=root, package=package, manifest=manifest, operators=operators,
                   assignments=assignments, closures=closures,
                   environments=environments, template=operator_registry.environment_template() or "",
                   registry_error=error,
                   docs=default_docs(root, package, repo),
                   install_paths=default_install_paths(root),
                   requirement_files=default_requirement_files(root),
                   auxiliary_tables=default_auxiliary_tables(root),
                   runtime=runtime, strict_runtime=strict_runtime)


def _operators_from_yaml(path, assignments):
    """Fallback: read the registry rows without the validating loader."""
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    operators = {}
    for operator_id, entry in (data.get("operators") or {}).items():
        implementation = entry.get("implementation") or {}
        operators[operator_id] = {
            "environment": entry.get("environment") or assignments.get(operator_id),
            "lock_reference": list((implementation.get("dependencies") or {})
                                   .get("lock_reference") or ()),
            "commit": entry.get("commit"),
        }
    return operators


# ------------------------------------------------------------------------- helpers --
def finding(check, status, summary, details=None):
    """One check result.  ``details`` is a list of human lines, never prose paragraphs."""
    assert status in STATUSES, status
    return {"check": check, "status": status, "summary": summary,
            "details": [str(line) for line in (details or ())]}


def reachable_environments(operator_id, context):
    """The environments an operator's interpreter can see: its closure + its ancestors."""
    name = context.closures.get(operator_id) or context.assignments.get(operator_id) or "base"
    reachable = []
    while name and name not in reachable:
        reachable.append(name)
        entry = context.environments.get(name) or {}
        name = entry.get("inherits")
    return reachable


def manifest_commit_set(context):
    """Every commit id the manifest declares (pins, recorded commits, submodules)."""
    known = set()
    for entry in context.manifest.get("dependencies") or ():
        if not isinstance(entry, dict):
            continue
        for candidate in (entry.get("commit"), (entry.get("pin") or {}).get("value")):
            if isinstance(candidate, str) and FULL_SHA.fullmatch(candidate.strip()):
                known.add(candidate.strip())
        for commit in (entry.get("submodules") or {}).values():
            if isinstance(commit, str) and FULL_SHA.fullmatch(commit.strip()):
                known.add(commit.strip())
    for entry in ((context.manifest.get("shmem_compatibility") or {}).get("tags") or {}).values():
        commit = (entry or {}).get("commit")
        if isinstance(commit, str) and FULL_SHA.fullmatch(commit.strip()):
            known.add(commit.strip())
    return known


def _family_versions(entry):
    """The version spellings that name one Megatron pin."""
    forms = set()
    for value in (entry.get("version"), entry.get("release_tag"),
                  (entry.get("pin") or {}).get("value")):
        if not isinstance(value, str):
            continue
        value = value.strip()
        if re.fullmatch(r"\d+\.\d+\.\d+", value):
            forms.add(value)
        elif re.fullmatch(r"core_[vr]\d+\.\d+\.\d+", value):
            forms.add(value)
            forms.add(value.split("_", 1)[1][1:])
    return forms


def _useful_sha(token):
    """A SHA-shaped token: at least one digit, so an English word is not a commit."""
    return any(character.isdigit() for character in token)


def _is_not_pin_line(line):
    lowered = line.casefold()
    return any(marker in lowered for marker in NOT_PIN_MARKERS)


def normalise_distribution(name):
    """PEP 503 normalisation, so ``PyYAML``/``pyyaml`` and ``torch-npu``/``torch_npu`` match."""
    return re.sub(r"[-_.]+", "-", str(name or "").strip()).lower()


def distribution_owners(context):
    """``{normalised distribution or module: dependency id}`` from the manifest ``check``."""
    owners = {}
    for identifier, entry in context.dependencies.items():
        check = entry.get("check") or {}
        for name in (check.get("distribution"), check.get("module")):
            if name:
                owners.setdefault(normalise_distribution(name), identifier)
    return owners


def declared_distribution_version(entry):
    """The version a runtime comparison must observe, or ``None`` when not a distribution."""
    explicit = entry.get("distribution_version")
    if explicit:
        return str(explicit)
    version = str(entry.get("version") or "").strip()
    if version.startswith("==") and re.match(r"\d", version[2:]):
        return version[2:]
    return None


def runnable_checks():
    """The check functions in report order."""
    return (
        ("a. required_by <-> operator registry", check_required_by),
        ("b. dependency environments", check_environments),
        ("c. generated source catalogue", check_source_catalog),
        ("d. one checkout, one pin", check_checkouts),
        ("e. documentation commit pins", check_doc_commits),
        ("f. Megatron revision claims", check_megatron_versions),
        ("g. install paths", check_install_paths),
        ("h. installed vs declared (runtime)", check_runtime),
        ("i. auxiliary pin tables", check_auxiliary_tables),
    )


# --------------------------------------------------------------- a. required_by --
def check_required_by(context):
    """``required_by`` and the registry must state the same operator/dependency graph."""
    details, failures = [], 0
    if context.registry_error:
        return finding("a. required_by <-> operator registry", FAIL,
                       "the operator registry could not be read",
                       [context.registry_error,
                        "fix operators/registry.yaml (environment + lock_reference) before "
                        "the rest of the audit can mean anything"])
    declared_for = {}
    for identifier, entry in context.dependencies.items():
        for token in entry.get("required_by") or ():
            if isinstance(token, str) and token.startswith("operator:"):
                declared_for.setdefault(token.split(":", 1)[1], set()).add(identifier)
    links = 0
    for identifier, entry in context.dependencies.items():
        for token in entry.get("required_by") or ():
            if not (isinstance(token, str) and token.startswith("operator:")):
                continue
            links += 1
            operator_id = token.split(":", 1)[1]
            if operator_id not in context.operators:
                failures += 1
                details.append(f"{identifier}: required_by names unknown operator {operator_id!r}")
                continue
            if entry.get("environment") not in reachable_environments(operator_id, context):
                failures += 1
                details.append(
                    f"{identifier} is installed in {entry.get('environment')!r}, which "
                    f"{operator_id} cannot reach "
                    f"({' -> '.join(reachable_environments(operator_id, context))})")
    for operator_id, spec in context.operators.items():
        lock = set(spec.get("lock_reference") or ())
        declared = declared_for.get(operator_id, set())
        mapped = context.assignments.get(operator_id)
        if mapped and spec.get("environment") and mapped != spec.get("environment"):
            failures += 1
            details.append(
                f"{operator_id}: registry environment {spec.get('environment')!r} != "
                f"map.yaml {mapped!r}")
        for identifier in sorted(lock - declared):
            failures += 1
            details.append(f"{operator_id}: lock_reference names {identifier!r}, which does "
                           f"not list operator:{operator_id} in required_by")
        for identifier in sorted(declared - lock):
            failures += 1
            details.append(f"{operator_id}: required_by names {identifier!r}, which is "
                           f"missing from lock_reference")
        for identifier in sorted(lock | declared):
            entry = context.dependencies.get(identifier)
            if entry is None:
                failures += 1
                details.append(f"{operator_id}: unknown dependency {identifier!r}")
                continue
            if entry.get("environment") not in reachable_environments(operator_id, context):
                failures += 1
                details.append(
                    f"{operator_id}: {identifier} lives in {entry.get('environment')!r}, "
                    f"which this operator's interpreter cannot see")
    summary = (f"{len(context.dependencies)} dependencies, {len(context.operators)} operators, "
               f"{links} operator links")
    if failures:
        return finding("a. required_by <-> operator registry", FAIL,
                       f"{failures} disagreement(s); {summary}", details)
    return finding("a. required_by <-> operator registry", PASS, f"two-way consistent; {summary}")


# --------------------------------------------------------------- b. environments --
ENVIRONMENT_REQUIRED = ("schema_version", "id", "title", "isolated", "python")
ENVIRONMENT_FLAGS = ("isolated",)


def check_environments(context):
    """Every dependency sits in a declared environment, and the graph is coherent."""
    details, failures = [], 0
    for name, entry in sorted(context.environments.items()):
        for key in ENVIRONMENT_REQUIRED:
            if key not in entry:
                failures += 1
                details.append(f"{name}: environment file is missing {key!r}")
        if entry.get("schema_version") != 1:
            failures += 1
            details.append(f"{name}: unsupported environment schema_version "
                           f"{entry.get('schema_version')!r}")
        if entry.get("id") != name:
            failures += 1
            details.append(f"{name}: id {entry.get('id')!r} does not match the file name")
        if not isinstance(entry.get("isolated"), bool):
            failures += 1
            details.append(f"{name}: isolated must be a boolean")
        if entry.get("isolated") and not entry.get("inherits"):
            failures += 1
            details.append(f"{name}: an isolated environment must name what it inherits")
        if entry.get("inherits") and entry["inherits"] not in context.environments:
            failures += 1
            details.append(f"{name}: inherits unknown environment {entry['inherits']!r}")
        for other in entry.get("conflicts_with") or ():
            if other not in context.environments:
                failures += 1
                details.append(f"{name}: conflicts with unknown environment {other!r}")
            elif name not in (context.environments[other].get("conflicts_with") or ()):
                failures += 1
                details.append(f"{name}: conflicts_with {other!r} is not reciprocal")
        for requirement in entry.get("requirements") or ():
            if not (context.root / "dependencies" / requirement).is_file() \
                    and not (context.root / requirement).is_file():
                failures += 1
                details.append(f"{name}: requirement file {requirement} does not exist")
    used = set()
    for identifier, entry in sorted(context.dependencies.items()):
        name = entry.get("environment")
        if not name:
            failures += 1
            details.append(f"{identifier}: no environment declared")
            continue
        used.add(name)
        if name not in context.environments:
            failures += 1
            details.append(f"{identifier}: unknown environment {name!r}")
    for operator_id, name in sorted(context.assignments.items()):
        if name in context.environments:
            used.add(name)
            continue
        entry = operator_registry.declared_environment(name, context.environments)
        if entry is None:
            failures += 1
            details.append(f"{operator_id}: map.yaml names unknown environment {name!r}")
            continue
        used.add(name)
        if entry.get("implicit") and context.template:
            # `operator_<id>` is the template materialised, not a file of its own.
            used.add(context.template)
    for name in sorted(set(context.environments) - used):
        details.append(f"{name}: declared but no dependency or operator uses it")
    summary = f"{len(context.environments)} environments, {len(used)} in use"
    if failures:
        return finding("b. dependency environments", FAIL,
                       f"{failures} problem(s); {summary}", details)
    if any("declared but no dependency" in line for line in details):
        return finding("b. dependency environments", WARNING,
                       f"an unused environment is declared; {summary}", details)
    return finding("b. dependency environments", PASS, f"declared and reachable; {summary}")


# ------------------------------------------------------------ c. source catalogue --
def check_source_catalog(context):
    """The generated catalogue is derived from the manifest -- reuse the real checker."""
    path = source_catalog.catalogue_path(context.manifest, context.package)
    try:
        record = source_catalog.check(context.manifest, path)
    except source_catalog.SourceCatalogError as exc:
        return finding("c. generated source catalogue", FAIL,
                       "the manifest cannot be turned into a catalogue", [str(exc)])
    if record["state"] == source_catalog.FRESH:
        try:
            sources = len(source_catalog.build(context.manifest)["sources"])
        except source_catalog.SourceCatalogError as exc:
            return finding("c. generated source catalogue", FAIL,
                           "the generated catalogue is inconsistent", [str(exc)])
        return finding("c. generated source catalogue", PASS,
                       f"{path.name} matches the manifest ({sources} sources)")
    return finding("c. generated source catalogue", FAIL,
                   f"{record['state'].lower().replace('_', ' ')}: {path}",
                   list(record["diffs"]) + [f"fix: {record.get('hint') or ''}"])


# --------------------------------------------------------------- d. checkouts --
def check_checkouts(context):
    """One directory per commit, and a colliding module never shares an environment."""
    details, failures = [], 0
    try:
        collisions = source_catalog.checkout_collisions(context.manifest)
    except source_catalog.SourceCatalogError as exc:  # pragma: no cover - defensive
        collisions = [str(exc)]
    for line in collisions:
        failures += 1
        details.append(line)
    by_module = {}
    for identifier, entry in context.dependencies.items():
        source = ((entry.get("install_spec") or {}).get("source") or {})
        if source and str(source.get("url") or "") not in ("", "in-repo", ".") \
                and (source.get("pin") or {}).get("kind") != "in_repo":
            if not str(source.get("directory") or "").strip():
                failures += 1
                details.append(f"{identifier}: source dependency without a checkout directory")
        for module in entry.get("modules") or ():
            by_module.setdefault(module, []).append(identifier)
    for module, owners in sorted(by_module.items()):
        if len(owners) < 2:
            continue
        environments = {context.dependencies[owner].get("environment") for owner in owners}
        pins = {str(context.dependencies[owner].get("commit") or "") for owner in owners}
        if len(environments) < len(owners):
            failures += 1
            details.append(f"module {module!r} is installed by {sorted(owners)} into "
                           f"{sorted(filter(None, environments))}: same interpreter, "
                           f"different revisions")
        if len(pins) > 1 and len(environments) == 1:
            failures += 1
            details.append(f"module {module!r}: one environment, {len(pins)} commits")
        for owner in owners:
            missing = sorted(set(owners) - {owner}
                             - set(context.dependencies[owner].get("conflicts") or ()))
            if missing:
                failures += 1
                details.append(f"{owner}: conflicts does not name {missing} although they "
                               f"install the same module {module!r}")
    summary = f"{len(by_module)} modules, " \
              f"{sum(1 for owners in by_module.values() if len(owners) > 1)} shared"
    if failures:
        return finding("d. one checkout, one pin", FAIL,
                       f"{failures} problem(s); {summary}", details)
    return finding("d. one checkout, one pin", PASS,
                   f"one directory per commit, no cross-revision sharing; {summary}")


# ------------------------------------------------------------ e. documented pins --
def check_doc_commits(context):
    """Every commit id a document quotes is a declared pin (or a declared operator commit)."""
    known = manifest_commit_set(context)
    known |= {str(spec.get("commit")) for spec in context.operators.values()
              if isinstance(spec.get("commit"), str)}
    known = {commit for commit in known if FULL_SHA.fullmatch(commit)}
    details, failures, skipped, checked = [], 0, 0, 0
    for path in context.docs:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:  # pragma: no cover - unreadable file
            failures += 1
            details.append(f"{path}: cannot be read ({exc})")
            continue
        for number, line in enumerate(text.splitlines(), 1):
            tokens = [match.group(0) for match in FULL_SHA.finditer(line)]
            tokens += [match.group(0) for match in SHORT_SHA.finditer(line)
                       if _useful_sha(match.group(0))]
            if not tokens:
                continue
            if _is_not_pin_line(line):
                skipped += 1
                continue
            for token in sorted(set(tokens)):
                checked += 1
                if FULL_SHA.fullmatch(token):
                    if token not in known:
                        failures += 1
                        details.append(f"{_relative(path, context)}:{number}: commit {token} "
                                       f"is not a declared pin")
                elif not any(commit.startswith(token) for commit in known):
                    failures += 1
                    details.append(f"{_relative(path, context)}:{number}: prefix {token} "
                                   f"matches no declared pin")
    summary = f"{checked} commit reference(s) in {len(context.docs)} document(s)"
    if skipped:
        summary += f", {skipped} line(s) explicitly naming a historical revision"
    if failures:
        return finding("e. documentation commit pins", FAIL,
                       f"{failures} unknown commit id(s); {summary}", details)
    return finding("e. documentation commit pins", PASS, summary)


def _relative(path, context):
    try:
        return str(Path(path).resolve().relative_to(Path(context.package).resolve().parent))
    except ValueError:
        return str(path)


# ------------------------------------------------------ f. Megatron version claims --
def _megatron_families(context):
    """``{dependency id: version forms}`` for the Megatron dependencies."""
    return {identifier: _family_versions(entry)
            for identifier, entry in context.dependencies.items()
            if "megatron" in (entry.get("modules") or ())}


def _megatron_claims(line):
    """The Megatron revision claims on one line, normalised to its declared form.

    A MindSpeed release tag or branch (``v26.1.0_core_r0.12.1``, ``core_r0.12.1``)
    contains the substring ``core_rX.Y.Z`` but names the MindSpeed pin, not a Megatron
    Core revision.  Those are removed before matching, so a correct sentence such as
    "MindSpeed v26.1.0_core_r0.12.1 is built against Megatron Core 0.12.1" yields one
    Megatron claim (0.12.1), not a spurious one (0.12.1 / 0.12.1 from the tag).
    """
    text = MINDSPEED_RELEASE.sub("", line)
    text = MINDSPEED_BRANCH.sub("", text)
    claims = []
    for match in MEGATRON_VERSION.finditer(text):
        if match.group(1):
            claims.append(match.group(1))
        elif match.group(2):
            claims.append(match.group(2))
        else:
            claims.append(match.group(3))
    if "megatron" in text.casefold():
        # "Megatron：Core 0.12.1" and "Megatron Core **0.12.1**" are claims too.
        claims.extend(PLAIN_VERSION.findall(text))
    return sorted(set(claims))


def _qualifier_names(identifier, context):
    """The names a line may use to attribute a claim to another family."""
    entry = context.dependencies.get(identifier) or {}
    names = {identifier, identifier.replace("-", "_")}
    if entry.get("environment"):
        names.add(entry["environment"])
        names.add(str(entry["environment"]).replace("_", "-"))
    return names


def check_megatron_versions(context):
    """A Megatron version claim must be the revision the operator's environment runs."""
    families = _megatron_families(context)
    if not families:
        return finding("f. Megatron revision claims", SKIP,
                       "the manifest declares no Megatron dependency")
    details, failures, checked, warnings = [], 0, 0, 0
    operators_running_megatron = _megatron_operators(context, families)
    stated = set()
    for path in context.docs:
        path = Path(path)
        operator_id = (path.parent.name if path.parent.parent.name == "operators" else None)
        text = path.read_text(encoding="utf-8", errors="replace")
        own = operators_running_megatron.get(operator_id)
        for number, line in enumerate(text.splitlines(), 1):
            claims = _megatron_claims(line)
            if not claims or _is_not_pin_line(line):
                continue
            if operator_id and own:
                stated.add(operator_id)
            for claim in claims:
                checked += 1
                if claim in LEGACY_MEGATRON_VERSIONS:
                    failures += 1
                    details.append(f"{_relative(path, context)}:{number}: {claim} is a "
                                   f"pre-split Megatron claim; no pin declares it")
                    continue
                owners = {identifier for identifier, forms in families.items()
                          if claim in forms}
                if not owners:
                    failures += 1
                    details.append(f"{_relative(path, context)}:{number}: {claim} names no "
                                   f"declared Megatron pin {sorted(families)}")
                    continue
                if own and own not in owners:
                    qualified = any(name in line
                                    for identifier in owners
                                    for name in _qualifier_names(identifier, context))
                    if not qualified:
                        failures += 1
                        details.append(
                            f"{_relative(path, context)}:{number}: {claim} belongs to "
                            f"{sorted(owners)}, but {operator_id} runs {own!r}; name the other "
                            f"family on the same line if the mention is context")
    for operator_id, own in sorted(operators_running_megatron.items()):
        if operator_id not in stated:
            warnings += 1
            details.append(f"{operator_id}: README states no Megatron revision, although "
                           f"{own!r} is what runs it")
    summary = f"{checked} claim(s) across {len(families)} Megatron pin(s)"
    if failures:
        return finding("f. Megatron revision claims", FAIL,
                       f"{failures} inconsistent claim(s); {summary}", details)
    if warnings:
        return finding("f. Megatron revision claims", WARNING,
                       f"{warnings} README(s) do not state their revision; {summary}", details)
    return finding("f. Megatron revision claims", PASS, summary)


def _megatron_operators(context, families):
    """Operators that run one of the Megatron dependencies, with the id of that dependency."""
    owners = {}
    for operator_id in context.operators:
        reachable = reachable_environments(operator_id, context)
        for identifier, entry in context.dependencies.items():
            if identifier in families and entry.get("environment") in reachable:
                owners[operator_id] = identifier
    return owners


# -------------------------------------------------------------- g. install paths --
def check_install_paths(context):
    """An install path may quote a version only when it equals the manifest's."""
    owners = distribution_owners(context)
    details, failures, warnings, checked = [], 0, 0, 0
    for path in list(context.install_paths) + list(context.requirement_files):
        path = Path(path)
        if not path.is_file():
            continue
        if path.name in BUILD_TOOL_FILES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            for match in PIP_PIN.finditer(line):
                name, version = match.group(1), match.group(2)
                identifier = owners.get(normalise_distribution(name))
                checked += 1
                if identifier is None:
                    warnings += 1
                    details.append(f"{_relative(path, context)}:{number}: {name}=={version} "
                                   f"has no manifest entry")
                    continue
                declared = declared_distribution_version(context.dependencies[identifier])
                if declared is None:
                    continue
                if version != declared:
                    failures += 1
                    details.append(f"{_relative(path, context)}:{number}: {name}=={version} "
                                   f"contradicts {identifier} ({declared})")
    summary = f"{checked} hard-coded pin(s) checked in " \
              f"{len(context.install_paths) + len(context.requirement_files)} file(s)"
    if failures:
        return finding("g. install paths", FAIL,
                       f"{failures} contradiction(s); {summary}", details)
    if warnings:
        return finding("g. install paths", WARNING,
                       f"{warnings} pin(s) with no manifest entry; {summary}", details)
    return finding("g. install paths", PASS, summary)


# ------------------------------------------------------------------- h. runtime --
def check_runtime(context):
    """Installed distributions against the declared pins (opt-in: ``--runtime``)."""
    if not context.runtime:
        item = finding("h. installed vs declared (runtime)", SKIP,
                       "not requested; pass --runtime to compare the current interpreter")
        item["observed"] = {}
        return item
    details, failures, warnings, matches = [], 0, 0, 0
    observed = {}
    for identifier, entry in sorted(context.dependencies.items()):
        check = entry.get("check") or {}
        if check.get("type") != "python_module" or not check.get("module"):
            continue
        module = check["module"]
        declared = declared_distribution_version(entry)
        record = {"module": module, "declared": declared,
                  "version": entry.get("version"), "installed": None, "status": "missing"}
        try:
            spec = importlib.util.find_spec(module)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            warnings += 1
            record["status"] = "missing"
            details.append(f"{identifier}: {module} is not importable here "
                           f"(declared {declared or entry.get('version')})")
            observed[identifier] = record
            continue
        if declared is None:
            record["status"] = "no-distribution-pin"
            observed[identifier] = record
            continue
        distribution = check.get("distribution") or module
        try:
            installed = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            warnings += 1
            record["status"] = "no-metadata"
            details.append(f"{identifier}: {module} imports but no distribution "
                           f"{distribution!r} is installed")
            observed[identifier] = record
            continue
        record["installed"] = installed
        record["distribution"] = distribution
        if _same_version(installed, declared):
            matches += 1
            record["status"] = "match"
            observed[identifier] = record
            continue
        record["status"] = "mismatch"
        message = f"{identifier}: installed {distribution} {installed} != declared {declared}"
        if context.strict_runtime:
            failures += 1
            details.append(message)
        else:
            warnings += 1
            details.append(message + " (host fact, not a repository fix; "
                                     "--strict-runtime makes it a FAIL)")
        observed[identifier] = record
    summary = f"{matches} match, {warnings} unverifiable/mismatched, {failures} mismatch(es)"
    status = FAIL if failures else WARNING if warnings else PASS
    item = finding("h. installed vs declared (runtime)", status, summary, details)
    item["observed"] = observed
    return item


def _same_version(installed, declared):
    """PEP 440 local tags (``+cpu``) do not change the declared release."""
    installed = str(installed).strip()
    declared = str(declared).strip()
    return installed == declared or installed.split("+", 1)[0] == declared


# --------------------------------------------------------- i. auxiliary tables --
def check_auxiliary_tables(context):
    """Tables that repeat a pin must repeat the manifest's pin."""
    details, failures, warnings, checked = [], 0, 0, 0
    dependencies = context.dependencies
    for path in context.auxiliary_tables:
        path = Path(path)
        if not path.is_file():
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        # Dispatch on the shape, not the file name: a test (or a future table) may use any
        # path, and a check that only fires for one filename is a check that can be bypassed.
        if isinstance(data.get("distributions"), dict):
            table = data["distributions"]
            for identifier, row in sorted(table.items()):
                entry = dependencies.get(identifier)
                if entry is None:
                    failures += 1
                    details.append(f"{path.name}: {identifier} is not a manifest dependency")
                    continue
                checked += 1
                modules = set((row or {}).get("import_modules") or ())
                missing = set(entry.get("modules") or ()) - modules
                if missing:
                    failures += 1
                    details.append(f"{path.name}: {identifier} declares module(s) "
                                   f"{sorted(missing)} the manifest does not list for it")
                distribution = (entry.get("check") or {}).get("distribution")
                package = (row or {}).get("package_name")
                if distribution and package and \
                        normalise_distribution(package) != normalise_distribution(distribution):
                    failures += 1
                    details.append(f"{path.name}: {identifier}.package_name {package!r} != "
                                   f"manifest distribution {distribution!r}")
            for identifier, entry in sorted(dependencies.items()):
                # Only a *pip* pin is a PyPI distribution whose name could be substituted; a
                # source build's distribution name is whatever its own build produces.
                if (entry.get("pin") or {}).get("kind") != "pip":
                    continue
                distribution = (entry.get("check") or {}).get("distribution")
                if not distribution or identifier in table:
                    continue
                failures += 1
                details.append(f"{path.name}: {identifier} is a distribution "
                               f"({distribution}) with no row")
        elif isinstance(data.get("dependencies"), dict):
            for identifier, row in (data.get("dependencies") or {}).items():
                if not isinstance(row, dict):
                    continue
                entry = dependencies.get(identifier)
                if entry is None:
                    # Reference data for a source the manifest models elsewhere (for example
                    # `sgl-kernel-npu`, which the sglang adapters get from their wheel).
                    warnings += 1
                    details.append(f"{path.name}: {identifier} is not a manifest dependency "
                                   f"(reference data, not a pin)")
                    continue
                for key, manifest_key in (("commit", "commit"), ("upstream", "source_url")):
                    recorded, authority = row.get(key), entry.get(manifest_key)
                    if not recorded or not authority:
                        continue
                    checked += 1
                    normalise = lambda value: str(value).rstrip("/").removesuffix(".git")
                    if normalise(recorded) != normalise(authority):
                        failures += 1
                        details.append(f"{path.name}: {identifier}.{key} {recorded!r} != "
                                       f"manifest {authority!r}")
    summary = f"{checked} repeated fact(s) in {len(context.auxiliary_tables)} table(s)"
    if failures:
        return finding("i. auxiliary pin tables", FAIL,
                       f"{failures} disagreement(s); {summary}", details)
    if warnings:
        return finding("i. auxiliary pin tables", WARNING,
                       f"{warnings} reference-data row(s); {summary}", details)
    return finding("i. auxiliary pin tables", PASS, summary)


# ------------------------------------------------------------------------ audit --
def audit(context):
    """Run every check; return the machine-readable result."""
    results = [function(context) for _name, function in runnable_checks()]
    counts = {status: sum(1 for item in results if item["status"] == status)
              for status in STATUSES}
    verdict = (FAIL if counts[FAIL] else WARNING if counts[WARNING] else PASS)
    return {
        "schema_version": 1,
        "verdict": verdict,
        "counts": counts,
        "checks": results,
        "manifest": str(context.root / "dependencies" / "manifest.yaml"),
        "runtime": bool(context.runtime),
    }


def render_console(result):
    """One line per check, details indented, then the summary."""
    lines = []
    for item in result["checks"]:
        lines.append(f"{item['status']:<7} {item['check']}: {item['summary']}")
        if item["status"] in (FAIL, WARNING):
            lines.extend(f"        {line}" for line in item["details"])
    counts = result["counts"]
    lines.append(f"summary: {len(result['checks'])} checks, "
                 f"{counts[PASS]} PASS, {counts[WARNING]} WARNING, "
                 f"{counts[FAIL]} FAIL, {counts[SKIP]} SKIP -> {result['verdict']}")
    return "\n".join(lines)


# ----------------------------------------------------------------------- report --
#: The narrative sections of the audit report.  They are data, not prose the code invents:
#: the fix log and the "cannot verify" list are evidence statements, and a computed table
#: cannot know why a pin moved.
FIX_LOG = (
    {"before": "megatron = baf94af3 (Megatron Core 0.8.0, environment base)",
     "after": "megatron = core_v0.20.0 / 685fb8bd (Megatron Core 0.20.0, environment megatron_core)",
     "reason": "one pin served two families: the pure-Megatron operators must run Megatron "
               "Core 0.20.0, while the MindSpeed operators need the Megatron revision their "
               "Adapters are built against.  The pure pin keeps 0.20.0; the MindSpeed revision "
               "gets its own id below.",
     "verification": "megatron/core/package_info.py at 685fb8bd declares VERSION (0, 20, 0); "
                     "`git ls-remote --tags` resolves refs/tags/core_v0.20.0 to it",
     "operators": ["allgather_megatron", "alltoall_megatron"], "commit": "685fb8bd"},
    {"before": "(no such dependency; megatron 0.8.0 was shared with the pure-Megatron operators)",
     "after": "megatron-mindspeed = core_v0.12.1 / a845aa7e (Megatron Core 0.12.1, environment mindspeed)",
     "reason": "MindSpeed v26.1.0_core_r0.12.1 is built against Megatron Core 0.12.1, and the "
               "vendor adapters pass `moe_permute_fusion=False`, a field 0.8.0 does not define; "
               "the revision needs its own id so it can be required and verified separately",
     "verification": "megatron/core/package_info.py at a845aa7e declares VERSION (0, 12, 1); "
                     "refs/tags/core_v0.12.1 resolves to a845aa7e",
     "operators": ["allgather_overlap_mindspeed", "hierarchical_alltoallv_mindspeed"],
     "commit": "a845aa7e"},
    {"before": "mindspeed = 3f2fb370 (commit on the core_r0.8.0 branch, environment base)",
     "after": "mindspeed = 81570f17 (release tag v26.1.0_core_r0.12.1, environment mindspeed)",
     "reason": "the MindSpeed family moved to its release pair: the tag is a verifiable release, "
               "the branch commit was a moving master.  The environment split is unchanged.",
     "verification": "`git ls-remote --tags https://gitcode.com/Ascend/MindSpeed` resolves "
                     "v26.1.0_core_r0.12.1 to 81570f17ee091e783fa68428c04fa536da122dc1",
     "operators": ["allgather_overlap_mindspeed", "hierarchical_alltoallv_mindspeed"],
     "commit": "81570f17"},
    {"before": "map.yaml: *_megatron and *_mindspeed -> operator_<id> venv, closure base",
     "after": "map.yaml: *_megatron -> megatron_core (2 operators); *_mindspeed -> mindspeed (2)",
     "reason": "the closure must install the family's Megatron revision, and the two families "
               "cannot share an interpreter",
     "verification": "tests/dependencies/test_operator_environment_isolation.py; "
                     "test_dependency_environments.py; scripts/dependency_audit.py check a/b/d",
     "operators": ["allgather_megatron", "alltoall_megatron",
                   "allgather_overlap_mindspeed", "hierarchical_alltoallv_mindspeed"],
     "commit": "n/a (map.yaml)"},
    {"before": "dependencies/README.md + platform_support.yaml: mega-moe = 08873a62",
     "after": "mega-moe = ce559af3 (both files)",
     "reason": "documentation drift: the manifest moved to ce559af3 (the commit ascendep names) "
               "and the two derived files were left behind",
     "verification": "manifest notes cite ascendep/ep/README.md; audit check i now compares "
                     "the table fields",
     "operators": ["megamoe_td"], "commit": "ce559af3"},
    {"before": "install-path text: torch 2.6.0 / torch_npu 2.6.0.post3",
     "after": "no version quoted in the prose; the manifest pins ==2.10.0 / ==2.10.0.post4",
     "reason": "the container moved to 2.10.0/2.10.0.post4 and the duplicated prose was stale",
     "verification": "no version change; audit check g plus "
                     "tests/dependencies/test_manifest_consistency.py",
     "operators": [], "commit": "n/a (documentation)"},
)

CANNOT_VERIFY = (
    ("NPU execution", "this host has no Ascend device (`torch.npu` is unavailable and there "
                      "is no /dev/davinci*), so no operator was executed and no latency, "
                      "correctness or overlap result exists. NOT a pass."),
    ("torch_npu / CANN", "torch_npu is not importable and no CANN toolkit is installed, so "
                         "the declared torch_npu 2.10.0.post4 / CANN pairing was never "
                         "resolved on this host. The audit reports the declared pin only."),
    ("isolated venv installations", "no `megatron_core` / `mindspeed` venv was created "
                                    "(`python scripts/env_manager.py --create` refuses without "
                                    "a usable NPU stack), so `pip install -e .` of the pinned "
                                    "Megatron 0.20.0 / 0.12.1 checkouts and of MindSpeed was "
                                    "not run. The pins are verified against `git ls-remote` "
                                    "and the checkout's own `package_info.py`, not by import."),
    ("Megatron API compatibility", "the 0.20.0 adapters were not compiled or run against "
                                   "Megatron Core 0.20.0 here; the split is justified by the "
                                   "declared pin and the operator's own recorded pairing, not "
                                   "by a new upstream-API test."),
    ("container image", "the benchmark image (liurong_vllm) is not available on this host; "
                        "this CPU interpreter has torch 2.7.1+cpu, numpy 2.5.4, PyYAML 6.0.3, "
                        "jsonschema 4.26.0 and matplotlib 3.11.2 (no pandas), so `--runtime` "
                        "compares a dev box, not the benchmark stack (declared: torch "
                        "2.10.0, numpy 2.2.6, PyYAML 6.0.4, jsonschema 4.26.0, matplotlib "
                        "3.10.9). The differences are reported, not fixed: the audit cannot "
                        "turn a host into the image."),
)


def build_report(result, context):
    """The audit report as data: dependency table, conflicts, fix log, cannot-verify."""
    dependencies = context.dependencies
    runtime = {item["check"]: item for item in result["checks"]}
    observed = (runtime.get("h. installed vs declared (runtime)") or {}).get("observed") or {}
    rows = []
    for identifier, entry in sorted(dependencies.items()):
        operators = sorted(token.split(":", 1)[1] for token in entry.get("required_by") or ()
                           if isinstance(token, str) and token.startswith("operator:"))
        declared = declared_distribution_version(entry) or str(entry.get("version") or "")
        pin = entry.get("pin") or {}
        actual = _actual(identifier, entry, observed)
        rows.append({
            "dependency": identifier,
            "operators": operators,
            "declared_version": declared,
            "release_tag": entry.get("release_tag"),
            "distribution_version": entry.get("distribution_version"),
            "actual_version": actual,
            "commit": entry.get("commit"),
            "pin_kind": pin.get("kind"),
            "environment": entry.get("environment"),
            "category": entry.get("category"),
            "kind": entry.get("kind"),
            "ownership": entry.get("ownership"),
            "status": _dependency_status(entry, actual, observed),
        })
    return {
        "schema_version": 1,
        "verdict": result["verdict"],
        "counts": result["counts"],
        "checks": result["checks"],
        "dependencies": rows,
        "conflicts": _conflict_rows(result, context),
        "fix_log": list(FIX_LOG),
        "cannot_verify": [{"area": area, "why": why} for area, why in CANNOT_VERIFY],
        "environment_table": [
            {"environment": "megatron_core", "operators": ["allgather_megatron", "alltoall_megatron"],
             "members": ["megatron"], "checkout": "Megatron-LM-0.20.0",
             "pin": "core_v0.20.0 = 685fb8bd970185e9ac3283fe32a5d6667bf4b268"},
            {"environment": "mindspeed", "operators": ["allgather_overlap_mindspeed",
                                                       "hierarchical_alltoallv_mindspeed"],
             "members": ["mindspeed", "megatron-mindspeed"],
             "checkout": "MindSpeed, Megatron-LM-r0.12.1",
             "pin": "mindspeed 81570f17ee091e783fa68428c04fa536da122dc1 + Megatron "
                    "core_v0.12.1 = a845aa7e12b3a117e24c2352b9e3e60bad2e3a17"},
        ],
    }


def _actual(identifier, entry, observed):
    """What this host actually has, from the runtime observation when it ran."""
    record = (observed or {}).get(identifier) or {}
    if record.get("installed"):
        return f"installed {record['installed']}"
    if record.get("status") == "missing":
        return "not installed on this host"
    if record.get("status") == "no-metadata":
        return "importable, no distribution metadata"
    check = entry.get("check") or {}
    if check.get("type") == "python_version":
        return f"this interpreter ({sys.version.split()[0]})"
    if entry.get("ownership") in ("vendored", "in_repo"):
        return "present in this repository (no checkout)"
    if entry.get("provisioned_by"):
        return f"container-provided; not probed ({entry.get('provisioned_by')})"
    return "not probed (run --runtime)"


def _dependency_status(entry, actual, observed=None):
    record = (observed or {}).get(entry.get("id")) or {}
    if record.get("status") == "mismatch":
        return "MISMATCH (host)"
    if record.get("status") == "match":
        return "matches declared"
    if entry.get("provisioned_by"):
        return "declared (container)"
    if entry.get("ownership") in ("host", "vendored", "in_repo"):
        return f"declared ({entry.get('ownership')})"
    if entry.get("installable"):
        return "declared (not installed here)"
    return "declared"


def _conflict_rows(result, context):
    """The version-conflict table: every cross-check that can disagree, before and after."""
    by_check = {item["check"]: item for item in result["checks"]}
    return [
        {"conflict": "README / docs vs manifest",
         "before": "dependencies/README.md quoted mega-moe 08873a6 and torch 2.6.0; the "
                   "Megatron operators' READMEs stated no pin at all",
         "after": "every doc statement resolves to a manifest pin (checks e, f)",
         "status": by_check["e. documentation commit pins"]["status"]},
        {"conflict": "manifest vs generated catalogue",
         "before": "sources.yaml carried the single Megatron-LM checkout at 0.8.0",
         "after": "two sources: megatron-lm (685fb8bd, Megatron-LM-0.20.0) and "
                  "megatron-lm-mindspeed (a845aa7e, Megatron-LM-r0.12.1)",
         "status": by_check["c. generated source catalogue"]["status"]},
        {"conflict": "environment vs manifest",
         "before": "megatron and mindspeed both lived in `base`; map.yaml gave the four "
                   "operators a per-operator venv with closure base",
         "after": "megatron -> megatron_core (2 operators), megatron-mindspeed + mindspeed "
                  "-> mindspeed (2 operators); base installs no `megatron` module",
         "status": by_check["b. dependency environments"]["status"]},
        {"conflict": "install script / requirement files vs manifest",
         "before": "base.txt and dependencies/README.md pinned torch 2.6.0 in prose while the "
                   "manifest pinned ==2.10.0",
         "after": "no install path quotes a version the manifest does not declare (check g)",
         "status": by_check["g. install paths"]["status"]},
        {"conflict": "actual vs declared",
         "before": "unknown: nothing compared the interpreter to the manifest",
         "after": "check h compares installed distributions with the declared pins; on this "
                  "CPU host torch is 2.7.1+cpu against a declared 2.10.0 (WARNING: host fact, "
                  "the benchmark image is not this box)",
         "status": by_check["h. installed vs declared (runtime)"]["status"]},
        {"conflict": "upstream API incompatibility",
         "before": "one Megatron pin had to satisfy the MindSpeed adapter and the pure-Megatron "
                   "adapter: `megatron` imported whichever revision was installed last, so an API "
                   "change in either direction was invisible.  The revisions are not "
                   "interchangeable: the vendor adapters pass `moe_permute_fusion=False` to "
                   "TransformerConfig, which Megatron Core 0.12.1 defines "
                   "(transformer_config.py:449) and the older 0.8.0 pairing did not, while the "
                   "pure-Megatron adapter drives the 0.20 six-step dispatch/combine pipeline "
                   "(`dispatch_preprocess`/`token_dispatch`/`dispatch_postprocess`) that 0.12.1 "
                   "does not have, and 0.20.0's pyproject.toml declares requires-python >=3.12",
         "after": "the families are two dependencies, two environments and two checkouts; an "
                  "API mismatch is now confined to one family and visible in its pin.  NOT "
                  "executed here (no NPU) -- see the cannot-verify list",
         "status": "NOT VERIFIED"},
        {"conflict": "cross-operator (Megatron vs MindSpeed split)",
         "before": "allgather_megatron / alltoall_megatron required Megatron 0.8.0 because the "
                   "MindSpeed operators did",
         "after": "allgather_megatron / alltoall_megatron -> Megatron Core 0.20.0 "
                  "(megatron_core); allgather_overlap_mindspeed / "
                  "hierarchical_alltoallv_mindspeed -> Megatron Core 0.12.1 (mindspeed)",
         "status": by_check["a. required_by <-> operator registry"]["status"]},
    ]


def render_report(report):
    """The markdown audit report."""
    lines = ["# Dependency version audit", ""]
    lines += [f"- verdict: **{report['verdict']}**",
              f"- checks: {report['counts'][PASS]} PASS, "
              f"{report['counts'][WARNING]} WARNING, {report['counts'][FAIL]} FAIL, "
              f"{report['counts'][SKIP]} SKIP",
              "- authority: `dependencies/manifest.yaml` (regenerate this file with "
              "`python scripts/dependency_audit.py --check --write-report --runtime`)", ""]
    lines += ["## Checks", "", "| check | status | summary |", "|---|---|---|"]
    for item in report["checks"]:
        lines.append(f"| {item['check']} | {item['status']} | {item['summary']} |")
    details = [item for item in report["checks"] if item["details"]]
    if details:
        lines += ["", "### Open findings", ""]
        for item in details:
            lines.append(f"**{item['check']}** ({item['status']})")
            lines += [f"- {line}" for line in item["details"]]
            lines.append("")
    lines += ["## A. Dependency table", "",
              "| Dependency | Operator(s) | Declared version | Actual / pinned version | Commit "
              "| Environment | Status |",
              "|---|---|---|---|---|---|---|"]
    for row in report["dependencies"]:
        operators = ", ".join(f"`{name}`" for name in row["operators"]) or "(none)"
        declared = row["declared_version"] or "(host range)"
        if row["release_tag"]:
            declared += f" (tag `{row['release_tag']}`)"
        actual = row["actual_version"]
        if row["pin_kind"] in ("commit", "release_tag") and row["commit"]:
            actual = f"pin `{row['commit'][:10]}`"
        lines.append(f"| `{row['dependency']}` | {operators} | {declared} | {actual} | "
                     f"`{(row['commit'] or '—')[:12]}` | `{row['environment']}` | "
                     f"{row['status']} |")
    lines += ["", "## B. Version-conflict table (before / after)", "",
              "| Conflict class | Before | After | Status |", "|---|---|---|---|"]
    for row in report["conflicts"]:
        lines.append(f"| {row['conflict']} | {row['before']} | {row['after']} | {row['status']} |")
    lines += ["", "### The Megatron / MindSpeed split", "",
              "| environment | operators | members | checkout | pin |", "|---|---|---|---|---|"]
    for row in report["environment_table"]:
        lines.append(f"| `{row['environment']}` | "
                     f"{', '.join(f'`{name}`' for name in row['operators'])} | "
                     f"{', '.join(f'`{name}`' for name in row['members'])} | "
                     f"{row['checkout']} | {row['pin']} |")
    lines += ["", "## C. Fix log", "",
              "| Before | After | Reason | Compatibility verification | Affected operator | Commit |",
              "|---|---|---|---|---|---|"]
    for row in report["fix_log"]:
        operators = ", ".join(f"`{name}`" for name in row["operators"]) or "—"
        lines.append(f"| {row['before']} | {row['after']} | {row['reason']} | "
                     f"{row['verification']} | {operators} | `{row['commit']}` |")
    lines += ["", "## D. Cannot verify on this host", "",
              "Nothing below is marked as passing: it was **not runnable** here.", ""]
    lines += [f"- **{row['area']}** — {row['why']}" for row in report["cannot_verify"]]
    lines.append("")
    return "\n".join(lines)


def write_report(report, directory=None):
    """Write ``dependency_version_audit.{md,json}``; returns both paths."""
    directory = Path(directory or REPORT_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    markdown = directory / REPORT_MD
    machine = directory / REPORT_JSON
    markdown.write_text(render_report(report), encoding="utf-8", newline="\n")
    machine.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8", newline="\n")
    return markdown, machine


# --------------------------------------------------------------------------- cli --
def _utf8_stdout():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):  # pragma: no cover - pytest capture
            pass


def main(argv=None):
    """Run the audit.  Exit 0 = no FAIL, 1 = FAIL, 2 = invalid invocation."""
    _utf8_stdout()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="run the audit and exit non-zero on FAIL (the default)")
    parser.add_argument("--runtime", action="store_true",
                        help="also compare the installed distributions with the declared pins")
    parser.add_argument("--strict-runtime", action="store_true",
                        help="promote an installed-vs-declared mismatch to FAIL "
                             "(a prepared image or CI); implies --runtime")
    parser.add_argument("--json", type=Path, metavar="PATH",
                        help="write the machine-readable result to PATH")
    parser.add_argument("--write-report", action="store_true",
                        help="write ascend_ep/reports/dependency_version_audit.{md,json}")
    parser.add_argument("--manifest", type=Path, help="catalog path (default: dependencies/manifest.yaml)")
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="tree to audit (default: the scripts root of this checkout)")
    args = parser.parse_args(argv)

    if args.json and args.json.parent and not args.json.parent.exists():
        try:
            args.json.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            parser.error(f"--json {args.json}: {exc}")   # exits 2
    runtime = bool(args.runtime or args.strict_runtime)
    try:
        manifest = yaml.safe_load(
            Path(args.manifest or args.root / "dependencies" / "manifest.yaml")
            .read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        parser.error(f"cannot read the manifest: {exc}")   # exits 2
    context = load_context(manifest=manifest, root=args.root, runtime=runtime,
                           strict_runtime=args.strict_runtime)
    result = audit(context)
    print(render_console(result))
    report = build_report(result, context)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8", newline="\n")
        print(f"wrote {args.json}")
    if args.write_report:
        markdown, machine = write_report(report)
        print(f"wrote {markdown}")
        print(f"wrote {machine}")
    return 1 if result["counts"][FAIL] else 0


if __name__ == "__main__":
    sys.exit(main())
