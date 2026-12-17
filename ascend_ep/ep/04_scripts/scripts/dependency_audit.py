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

This module is the gate.  Every finding carries a stable check id (``DEP-001`` ..
``DEP-012``) next to its status, so a report line and a test can name the same check
even when the prose changes.  ``--check`` prints PASS / WARNING / FAIL / SKIP /
BLOCKED per check and exits 0 when nothing FAILs, 1 when something does, 2 on an
invalid invocation:

```sh
python scripts/dependency_audit.py                       # the same as --check
python scripts/dependency_audit.py --check --runtime     # + installed-vs-declared
python scripts/dependency_audit.py --check --runtime-all # + every dependency environment
python scripts/dependency_audit.py --check --strict-runtime
python scripts/dependency_audit.py --check --json /tmp/dependency_audit.json
python scripts/dependency_audit.py --check --write-report --runtime
```

``SKIP`` and ``BLOCKED`` are not passes: ``SKIP`` means the check is opt-in or has
nothing to inspect, ``BLOCKED`` means it was *supposed* to run but could not (no
interpreter for an environment, a dependency not installed here, a runtime-only check
without ``--runtime``).  Neither ever turns into ``PASS``, and both are listed in the
report's "not verified here" section with their reason.

Checks (ids are part of the report):

DEP-001 manifest/source alignment   required_by <-> operator registry, the generated
                                    ``third_party/sources.yaml`` matches the manifest, and
                                    the auxiliary pin tables repeat the same pins.
DEP-002 operator environment map    environment files are coherent, and every operator's
                                    ``implementation.dependencies.{environment,lock_reference}``
                                    agrees with ``environments/map.yaml``.
DEP-003 checkout pin                one directory per commit, the catalogue's commit is
                                    the manifest's pin, and no directory is claimed twice.
DEP-004 distribution declaration    every Python module declares the *distribution* that
                                    provides it; ``module: deep_ep`` with
                                    ``distribution: deep_ep`` must be an explicit claim,
                                    not a fallback (the real wheel is ``ascend-deepep``).
DEP-005 module path (runtime)       the module resolves inside the declared checkout or
                                    the environment's own site-packages; no interpreter
                                    means BLOCKED, never PASS.
DEP-006 API compatibility           static: every ``check.api`` statement/attribute is
                                    valid and names a declared module, and every
                                    ``native_api_references`` row is complete; runtime:
                                    execute the probe (a declared surface without a
                                    runtime is BLOCKED).
DEP-007 README versions             documentation commit ids resolve to a declared pin,
                                    Megatron version claims match the running family, and
                                    install paths/report files quote no contradicting pin.
DEP-008 candidate current_pin       ``third_party/dependency_upgrade_candidates.yaml``
                                    pins the same commit as ``sources.yaml`` for every
                                    source, and no source is missing a row.
DEP-009 environment conflicts       a module installed by two dependencies is named in
                                    each ``conflicts`` list and the environments are
                                    reciprocal ``conflicts_with``.
DEP-010 runtime stack               installed distributions against the declared pins,
                                    per interpreter (``--runtime`` = this one,
                                    ``--runtime-all`` = every declared environment).
DEP-011 submodule pins              every ``submodules:`` entry is a full 40-hex object
                                    id and appears, unchanged, in ``sources.yaml``.
DEP-012 CANN compatibility          manifest ``supported_cann``, the platform-support
                                    status/notes and the container triples agree; a
                                    ``validated``/``verified``/``tested`` claim without
                                    a citation is FAIL, an undocumented SoC is WARNING.

Nothing here writes to the repository except ``--json PATH`` and ``--write-report``, and
nothing installs, fetches or imports a device library: the runtime probes run in a
subprocess and only import what a manifest explicitly opted into (``check.import`` /
``EP_RUNTIME_PROBE=1``).
"""
import argparse
import ast
import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]                 # ascend_ep/ep/04_scripts
PACKAGE = ROOT.parent.parent                               # ascend_ep
REPO = PACKAGE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import distributions as distribution_table     # noqa: E402
from common import operator_environments                   # noqa: E402
from common import registry as operator_registry           # noqa: E402
from scripts import source_catalog                        # noqa: E402

PASS, WARNING, FAIL, SKIP, BLOCKED = "PASS", "WARNING", "FAIL", "SKIP", "BLOCKED"
STATUSES = (PASS, WARNING, FAIL, SKIP, BLOCKED)
#: How bad a status is when two findings are merged into one check id.
SEVERITY = {PASS: 0, SKIP: 1, BLOCKED: 2, WARNING: 3, FAIL: 4}

MANIFEST = ROOT / "dependencies" / "manifest.yaml"
ENVIRONMENT_DIR = ROOT / "dependencies" / "environments"
PLATFORM_SUPPORT = ROOT / "dependencies" / "platform_support.yaml"
CANDIDATES = "third_party/dependency_upgrade_candidates.yaml"
REPORT_DIR = PACKAGE / "reports"
REPORT_MD = "dependency_version_audit.md"
REPORT_JSON = "dependency_version_audit.json"

#: Full object ids, and the short prefixes a document is allowed to quote.  The
#: lookarounds keep a decimal such as ``0.000123456`` (a formatting example in
#: ``docs/reporting.md``) from being read as a commit prefix.
FULL_SHA = re.compile(r"(?<![0-9a-fA-F.])[0-9a-f]{40}(?![0-9a-fA-F.])")
SHORT_SHA = re.compile(r"(?<![0-9a-fA-F.])[0-9a-f]{7,39}(?![0-9a-fA-F.])")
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

#: A dotted attribute expression: ``Buffer.fused_deep_moe``.  The audit parses it, it
#: never evaluates it.
ATTRIBUTE_EXPRESSION = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+")

#: The interpreter probe.  It runs in the *judged* interpreter, reads one JSON spec on
#: stdin and prints one JSON record on stdout; it imports only what the spec marks as
#: opted in, so the audit process itself never loads a device runtime.
PROBE_SCRIPT = r'''
import ast
import importlib
import importlib.metadata
import importlib.util
import json
import sys
import sysconfig

try:
    SPEC = json.load(sys.stdin)
except Exception:
    SPEC = {}


def module_record(module):
    record = {"found": False, "origin": None, "locations": [], "error": None}
    if not module:
        record["error"] = "no module declared"
        return record
    try:
        spec = importlib.util.find_spec(module)
    except BaseException as exc:                      # a broken extension can raise anything
        record["error"] = "%s: %s" % (type(exc).__name__, exc)
        return record
    if spec is None:
        return record
    record["found"] = True
    record["origin"] = getattr(spec, "origin", None)
    locations = []
    for raw in (spec.submodule_search_locations or []):
        text = str(raw)
        resolved = []
        if text.startswith("__editable__.") and text.endswith(".__path_hook__"):
            for mod in list(sys.modules.values()):
                if getattr(mod, "PATH_PLACEHOLDER", None) != text:
                    continue
                mapping = getattr(mod, "MAPPING", None) or {}
                for key, value in mapping.items():
                    if key == module or key.startswith(module + "."):
                        resolved.append(str(value))
                namespaces = getattr(mod, "NAMESPACES", None) or {}
                for key, values in namespaces.items():
                    if key == module or key.startswith(module + "."):
                        resolved.extend(str(item) for item in (values or ()))
        if resolved:
            locations.extend(resolved)
        else:
            locations.append(text)
    record["locations"] = sorted(set(locations))
    return record


def distribution_version(distribution):
    if not distribution:
        return None
    try:
        return importlib.metadata.version(distribution)
    except BaseException:
        return None


def api_record(dep, module):
    api = dep.get("api") or {}
    imports = api.get("imports") or []
    attributes = api.get("attributes") or []
    record = {"executed": False, "imports": list(imports), "attributes": list(attributes),
              "missing": [], "reason": None}
    if not imports and not attributes:
        record["reason"] = "no API surface declared"
        return record
    if not module_record(module).get("found"):
        record["reason"] = "%s is not installed in this interpreter" % (module,)
        return record
    if not dep.get("import"):
        record["reason"] = "importing is not requested (check.import is false / EP_RUNTIME_PROBE unset)"
        return record
    namespace = {}
    missing = []

    def note(symbol, error):
        missing.append({"symbol": symbol, "error": str(error)[:300]})

    for statement in imports:
        try:
            tree = ast.parse(str(statement), mode="exec")
        except BaseException as exc:
            note(str(statement), "SyntaxError: %s" % (exc,))
            continue
        if not tree.body:
            note(str(statement), "empty statement")
            continue
        node = tree.body[0]
        if isinstance(node, ast.ImportFrom):
            if node.level:
                note(str(statement), "relative imports are not probeable")
                continue
            name = node.module or ""
            try:
                imported = importlib.import_module(name)
            except BaseException as exc:
                note(name, "%s: %s" % (type(exc).__name__, exc))
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                if not hasattr(imported, alias.name):
                    note("%s.%s" % (name, alias.name),
                         "%s has no attribute %r" % (name, alias.name))
                    continue
                namespace[alias.asname or alias.name] = getattr(imported, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                try:
                    namespace[alias.asname or alias.name.split(".")[0]] = \
                        importlib.import_module(alias.name)
                except BaseException as exc:
                    note(alias.name, "%s: %s" % (type(exc).__name__, exc))
        else:
            note(str(statement), "not an import statement")
    for expression in attributes:
        parts = str(expression).split(".")
        if len(parts) < 2 or not all(part.isidentifier() for part in parts):
            note(str(expression), "not a dotted attribute expression")
            continue
        head = parts[0]
        if head in namespace:
            current = namespace[head]
        else:
            try:
                current = importlib.import_module(head)
            except BaseException as exc:
                note(head, "%s: %s" % (type(exc).__name__, exc))
                continue
        walked = head
        for part in parts[1:]:
            if not hasattr(current, part):
                note("%s.%s" % (walked, part), "%s has no attribute %r" % (walked, part))
                break
            current = getattr(current, part)
            walked = "%s.%s" % (walked, part)
    record["executed"] = True
    record["missing"] = missing
    return record


paths = sysconfig.get_paths()
OUT = {"schema_version": 1, "environment": SPEC.get("environment"),
       "python": sys.version.split()[0], "executable": sys.executable,
       "prefix": sys.prefix,
       "site_packages": sorted({path for path in (paths.get("purelib"), paths.get("platlib"))
                                if path}),
       "modules": {}, "distributions": {}, "api": {}, "errors": []}
for dep in SPEC.get("dependencies") or []:
    module = dep.get("module")
    OUT["modules"][module] = module_record(module)
    distribution = dep.get("distribution")
    OUT["distributions"][distribution] = distribution_version(distribution)
    OUT["api"][dep.get("dependency")] = api_record(dep, module)
sys.stdout.write(json.dumps(OUT))
'''


def _import_allowed(check):
    """Importing is opt-in, exactly like the doctor: ``check.import`` or ``EP_RUNTIME_PROBE``."""
    declared = check.get("import")
    if declared is True or str(declared).strip().lower() in ("true", "1", "yes"):
        return True
    return os.getenv("EP_RUNTIME_PROBE", "").strip() in ("1", "true", "TRUE", "yes")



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
    #: Every declared environment requested (``--runtime-all``).
    runtime_all: bool = False
    #: ``{environment: probe record}`` from :func:`probe_all_environments`; empty when no
    #: runtime probe ran, which is why DEP-005/006/010 are BLOCKED rather than PASS.
    probes: dict = field(default_factory=dict)
    #: Candidate file (``--candidates`` / a test fixture); default is the package's.
    candidates: object = None
    #: Platform-support table (a test fixture); default is ``dependencies/platform_support.yaml``.
    platform_support: object = None
    #: Environment root override (``--env-root`` / a test fixture).
    env_root: object = None

    @property
    def dependencies(self):
        return {entry["id"]: entry for entry in self.manifest.get("dependencies") or ()
                if isinstance(entry, dict) and entry.get("id")}

    @property
    def candidates_path(self):
        return Path(self.candidates) if self.candidates else \
            Path(self.package) / CANDIDATES

    @property
    def platform_support_path(self):
        return Path(self.platform_support) if self.platform_support else \
            Path(self.root) / "dependencies" / "platform_support.yaml"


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
                 strict_runtime=False, runtime_all=False, candidates=None,
                 platform_support=None, env_root=None):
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
            implementation = spec.implementation or {}
            operators[operator_id] = {
                "environment": spec.environment,
                "lock_reference": list((implementation.get("dependencies") or {})
                                       .get("lock_reference") or ()),
                "implementation_environment": (implementation.get("dependencies") or {})
                .get("environment"),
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
                   runtime=runtime, strict_runtime=strict_runtime, runtime_all=runtime_all,
                   candidates=candidates, platform_support=platform_support,
                   env_root=env_root)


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
            "implementation_environment": (implementation.get("dependencies") or {})
            .get("environment"),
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
    for block in (entry.get("package") or {}, entry.get("check") or {}):
        if not isinstance(block, dict):
            continue
        version = block.get("version")
        if isinstance(version, str) and version not in ("", "dynamic"):
            return version
    explicit = entry.get("distribution_version")
    if isinstance(explicit, str) and explicit and explicit != "dynamic":
        return explicit
    version = str(entry.get("version") or "").strip()
    if version.startswith("==") and re.match(r"\d", version[2:]):
        return version[2:]
    return None


# ------------------------------------------------------------------ names/refs --
def package_block(entry):
    """``entry.package`` as a mapping (the manifest's real-distribution declaration)."""
    package = entry.get("package")
    return package if isinstance(package, dict) else {}


def declared_distribution(entry):
    """The distribution that provides this dependency, or ``None`` when undeclared.

    ``check.distribution`` (what the probe asks ``importlib.metadata``) and
    ``package.distribution`` (what the build actually emits) must agree when both exist;
    a caller that needs one value uses this precedence.
    """
    check = entry.get("check") or {}
    return check.get("distribution") or package_block(entry).get("distribution")


def version_declaration(entry):
    """How the declared version is compared: kind, prefix, commit and the value itself."""
    check = entry.get("check") or {}
    package = package_block(entry)
    version = check.get("version") or package.get("version")
    if version in (None, "", "dynamic"):
        version = entry.get("distribution_version")
    if version in (None, "", "dynamic"):
        raw = str(entry.get("version") or "").strip()
        if raw.startswith("==") and re.match(r"\d", raw[2:]):
            version = raw[2:]
    kind = check.get("version_kind") or package.get("version_kind") or "exact"
    contains = (check.get("version_contains_commit")
                or package.get("version_contains_commit"))
    if kind == "scm" and not contains:
        # setuptools_scm names the commit it built from; the manifest already pins it.
        contains = str(entry.get("commit") or "").strip()[:7] or None
    return {
        "distribution": declared_distribution(entry),
        "version": None if version in (None, "", "dynamic") else str(version),
        "kind": kind,
        "prefix": check.get("version_prefix") or package.get("version_prefix"),
        "contains_commit": contains,
    }


def _is_relative_to(path, root):
    try:
        return Path(path).resolve().is_relative_to(Path(root).resolve())
    except AttributeError:  # Python < 3.9
        return str(Path(path).resolve()).startswith(str(Path(root).resolve()))


def _line_of(path, needle, occurrence=1):
    """1-based line number of the ``occurrence``-th literal ``needle`` in ``path``, or 0."""
    path = Path(path)
    if not path.is_file():
        return 0
    seen = 0
    for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace")
                                  .splitlines(), 1):
        if needle in line:
            seen += 1
            if seen == occurrence:
                return number
    return 0


def _reference(path, needle=None, occurrence=1, base=None):
    """``file:line`` for a finding, relative to ``base`` when it is inside it."""
    path = Path(path)
    if base is not None:
        try:
            text = str(path.resolve().relative_to(Path(base).resolve()))
        except ValueError:
            text = str(path)
    else:
        text = str(path)
    if needle:
        line = _line_of(path, needle, occurrence)
        if line:
            return f"{text}:{line}"
    return text


def _path_line(path, line, base=None):
    """``file:line`` (or just ``file`` when the line is unknown)."""
    text = _reference(path, None, base=base)
    return f"{text}:{line}" if line else text


def _dep_ref(context, entry, key=None):
    """``dependencies/manifest.yaml:<line>`` for one dependency (entry id or a sub-key)."""
    identifier = entry.get("id") if isinstance(entry, dict) else entry
    path = Path(context.root) / "dependencies" / "manifest.yaml"
    if key:
        return _reference(path, key, base=context.package.parent)
    if identifier:
        for needle in (f"- id: {identifier}", f"id: {identifier}"):
            line = _line_of(path, needle)
            if line:
                return _reference(path, needle, base=context.package.parent)
    return _reference(path, base=context.package.parent)


def _section_line(path, section, child):
    """Line of ``child`` inside the block that starts with ``section`` (both literal)."""
    path = Path(path)
    if not path.is_file():
        return 0
    start = _line_of(path, section)
    if not start:
        return 0
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for index in range(start, len(lines)):
        line = lines[index]
        if re.match(r"^  \S", line) and child not in line:
            break                    # the next dependency's block starts here
        if child in line:
            return index + 1
    return 0


def checkout_directory(context, entry):
    """The pinned checkout a source dependency is installed from, or ``None``."""
    source = ((entry.get("install_spec") or {}).get("source") or {})
    directory = str(source.get("directory") or "").strip()
    if not directory or directory in ("in-repo", "."):
        return None
    override = os.environ.get("EP_SOURCE_CACHE", "").strip()
    if override:
        return Path(override).expanduser() / directory
    try:
        root = source_catalog.source_root(context.manifest, context.package)
    except source_catalog.SourceCatalogError:  # pragma: no cover - defensive
        return None
    return Path(root) / directory


def environment_root(context):
    """Where isolated environments live (``--env-root`` / ``$EP_ENV_ROOT`` / the default)."""
    return operator_environments.env_root(context.env_root)


def dependency_environment(entry):
    return entry.get("environment") or "base"


def _merge(check_id, title, items):
    """Merge several findings into one DEP id; the worst status wins, details concatenated."""
    items = [item for item in items if item]
    if not items:
        return {"check": check_id, "title": title, "status": PASS,
                "summary": "nothing to compare", "details": []}
    worst = max(items, key=lambda item: SEVERITY[item["status"]])
    merged = {
        "check": check_id,
        "title": title,
        "status": worst["status"],
        "summary": "; ".join(item["summary"] for item in items if item.get("summary")),
        "details": [line for item in items for line in item.get("details") or ()],
    }
    for key in ("observed", "environments"):
        for item in items:
            if key in item:
                merged[key] = item[key]
                break
    return merged


def _assigned(check_id, title, item):
    """Give one finding its stable DEP id (and keep any extra fields it carries)."""
    item = dict(item)
    item["check"] = check_id
    item["title"] = title
    return item


# --------------------------------------------------------------- runtime probes --
def probe_dependencies(context, environment, dependencies):
    """The probe spec for the ``python_module`` dependencies installed in one environment."""
    records = []
    for entry in dependencies:
        check = entry.get("check") or {}
        if check.get("type") != "python_module" or not check.get("module"):
            continue
        declaration = version_declaration(entry)
        api = check.get("api") if isinstance(check.get("api"), dict) else {}
        records.append({
            "dependency": entry["id"],
            "module": check.get("module"),
            "distribution": declaration["distribution"],
            "version": declaration["version"],
            "version_kind": declaration["kind"],
            "version_prefix": declaration["prefix"],
            "version_contains_commit": declaration["contains_commit"],
            "import": _import_allowed(check),
            "api": {"imports": list(api.get("imports") or []),
                    "attributes": list(api.get("attributes") or [])},
        })
    return {"schema_version": 1, "environment": environment, "dependencies": records}


def probe_environment(interpreter, spec, environment=None, timeout=180, env=None):
    """Run :data:`PROBE_SCRIPT` in ``interpreter`` and return its record.

    ``status`` is ``PROBED`` only when the subprocess ran and printed JSON; every other
    outcome is ``BLOCKED`` with the reason (no interpreter, exit code, timeout, unparsable
    output).  A probe that crashed is not a pass.
    """
    record = {"schema_version": 1, "environment": environment or spec.get("environment"),
              "status": BLOCKED, "reason": "", "python": None,
              "executable": str(interpreter) if interpreter else None,
              "prefix": None, "site_packages": [], "modules": {}, "distributions": {},
              "api": {}, "errors": []}
    if not interpreter:
        record["reason"] = "environment has no interpreter"
        return record
    command = [str(interpreter), "-c", PROBE_SCRIPT]
    try:
        completed = subprocess.run(command, input=json.dumps(spec), capture_output=True,
                                   text=True, errors="replace", timeout=timeout, check=False,
                                   env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        record["reason"] = f"probe could not run: {type(exc).__name__}: {exc}"
        return record
    returncode = getattr(completed, "returncode", None)
    stdout = getattr(completed, "stdout", "") or ""
    stderr = getattr(completed, "stderr", "") or ""
    if returncode not in (0,):
        tail = " / ".join(line for line in stderr.strip().splitlines()[-3:] if line)
        record["reason"] = (f"probe exited {returncode}"
                            + (f": {tail}" if tail else " with no error output"))
        return record
    if not stdout.strip():
        record["reason"] = "probe printed no output"
        return record
    try:
        payload = json.loads(stdout)
    except ValueError as exc:
        record["reason"] = f"probe output is not JSON: {exc}"
        return record
    if not isinstance(payload, dict):
        record["reason"] = "probe output is not a mapping"
        return record
    record.update(payload)
    record["status"] = "PROBED"
    record["reason"] = ""
    return record


def _probe_environment_record(context, name, entry, implicit=False, operator_id=None):
    """One environment's probe record: interpreter, declared dependencies and status."""
    deps = [dep for dep in context.dependencies.values()
            if dependency_environment(dep) == name]
    for member in entry.get("members") or ():
        if member in context.dependencies and context.dependencies[member] not in deps:
            deps.append(context.dependencies[member])
    record = {
        "environment": name,
        "implicit": bool(implicit),
        "operator": operator_id,
        "isolated": bool(entry.get("isolated")) and name != "base",
        "root": str(environment_root(context) / name) if name != "base" else None,
        "interpreter": str(sys.executable) if name == "base" else None,
        "dependencies": [dep["id"] for dep in deps],
        "status": SKIP,
        "reason": "",
        "python": None,
        "prefix": None,
        "site_packages": [],
        "modules": {},
        "distributions": {},
        "api": {},
        "errors": [],
    }
    if name == "base" or not record["isolated"]:
        record["interpreter"] = str(sys.executable)
    else:
        python = operator_environments.venv_python(environment_root(context) / name)
        record["interpreter"] = str(python) if python else None
    if not deps:
        record["reason"] = ("no dependency is assigned to this environment; its closure is "
                            "probed under that closure's environment")
        return record
    if not record["interpreter"]:
        record["status"] = BLOCKED
        record["reason"] = ("no environment root" if not record["root"]
                            else "environment has no interpreter")
        return record
    spec = probe_dependencies(context, name, deps)
    probe_env = None
    if record["isolated"] and record["root"]:
        site_dirs = operator_environments.venv_site_packages(record["root"])
        if site_dirs:
            probe_env = dict(os.environ)
            existing = [p for p in (probe_env.get("PYTHONPATH") or "").split(os.pathsep)
                        if p and p not in site_dirs]
            probe_env["PYTHONPATH"] = os.pathsep.join([*site_dirs, *existing])
    probed = probe_environment(record["interpreter"], spec, name, env=probe_env)
    for key in ("status", "reason", "python", "prefix", "site_packages", "modules",
                "distributions", "api", "errors", "executable"):
        if key in probed:
            record[key] = probed[key]
    return record


def environment_records(context):
    """Every declared environment, plus every operator assignment ``map.yaml`` names.

    An implicit ``operator_<id>`` environment is materialised from the template and has
    the same standing as a file: it either has an interpreter or it does not, and the
    report must say which.
    """
    records, seen = [], set()
    for name, entry in sorted(context.environments.items(),
                              key=lambda item: (item[0] != "base", item[0])):
        records.append(_probe_environment_record(context, name, entry))
        seen.add(name)
    for operator_id in sorted(context.operators):
        name = context.assignments.get(operator_id) or "base"
        if name in seen:
            continue
        seen.add(name)
        entry = context.environments.get(name)
        implicit = entry is None
        if implicit:
            entry = operator_registry.declared_environment(name, context.environments) or {}
        records.append(_probe_environment_record(context, name, entry,
                                                 implicit=implicit, operator_id=operator_id))
    return records


def probe_all_environments(context):
    """Probe every environment; returns ``{environment: record}``.

    ``environment_records`` resolves each operator's interpreter through the same rules as
    ``common.operator_environments.resolve`` (base runs here; an isolated environment with
    no ``bin/python`` is missing, never silently replaced by the invoking interpreter).
    """
    return {record["environment"]: record for record in environment_records(context)}


def probe_current_interpreter(context):
    """Probe the invoking interpreter as the ``base`` environment (``--runtime``)."""
    entry = context.environments.get("base") or {"isolated": False}
    record = _probe_environment_record(context, "base", entry)
    return {"base": record}



# ----------------------------------------------------------- DEP-004 distribution --
def check_distribution_declarations(context):
    """Every Python module must name the distribution that provides it, explicitly."""
    details, failures, warnings, checked = [], 0, 0, 0
    for identifier, entry in sorted(context.dependencies.items()):
        check = entry.get("check") or {}
        modules = [module for module in entry.get("modules") or () if isinstance(module, str)]
        if not modules:
            continue
        if check.get("type") != "python_module":
            # `modules` on a cann_home/toolchain/vendored entry is the import name the
            # host component exposes, not a PyPI distribution; metadata cannot verify it.
            continue
        checked += 1
        package = package_block(entry)
        declared = check.get("distribution")
        real = package.get("distribution")
        reference = _dep_ref(context, entry)
        if not declared and not real:
            failures += 1
            details.append(
                f"{reference}: {identifier} declares module(s) {modules} but no "
                f"check.distribution/package.distribution; current None, expected the "
                f"distribution that provides {modules[0]!r} (e.g. `ascend-deepep` for "
                f"`deep_ep`).  Falling back to the module name is how a lookalike PyPI "
                f"package gets installed; fix: add package.distribution")
            continue
        if declared and real and normalise_distribution(declared) != normalise_distribution(real):
            failures += 1
            details.append(
                f"{reference}: {identifier}.check.distribution {declared!r} != "
                f"package.distribution {real!r}; exactly one of them is the real wheel "
                f"(module used as distribution); fix: make both name the distribution")
            continue
        package_modules = [module for module in package.get("modules") or ()
                           if isinstance(module, str)]
        if package_modules and {normalise_distribution(module) for module in package_modules} \
                != {normalise_distribution(module) for module in modules}:
            failures += 1
            details.append(
                f"{reference}: {identifier}.package.modules {package_modules} != modules "
                f"{modules}; one entry, two answers")
            continue
        distribution = declared or real
        source_build = bool(entry.get("source_id")) \
            or (entry.get("install_spec") or {}).get("mode") == "source"
        if source_build and not real \
                and normalise_distribution(distribution) in \
                {normalise_distribution(module) for module in modules}:
            warnings += 1
            details.append(
                f"{reference}: {identifier} uses the module name {distribution!r} as the "
                f"distribution without declaring package.distribution; state the real wheel "
                f"name explicitly (`deep_ep` -> `ascend-deepep` is the class of bug this "
                f"catches)")
    summary = f"{checked} python_module declaration(s)"
    if failures:
        return finding("DEP-004", FAIL,
                       f"{failures} undeclared/contradictory distribution(s); {summary}", details)
    if warnings:
        return finding("DEP-004", WARNING,
                       f"{warnings} module-as-distribution declaration(s); {summary}", details)
    return finding("DEP-004", PASS, summary)


# ---------------------------------------------------------------- DEP-005 module path --
def check_module_path(context):
    """The imported module must live in the declared checkout or environment (runtime)."""
    dependencies = [entry for entry in context.dependencies.values()
                    if entry.get("modules")
                    and (entry.get("check") or {}).get("type") == "python_module"]
    if not dependencies:
        return finding("DEP-005", SKIP, "no python_module dependency declares an import module")
    if not context.probes:
        return finding("DEP-005", BLOCKED,
                       "module origins were not inspected: --runtime / --runtime-all is "
                       "required",
                       ["runtime-only check: an unexecuted probe is never PASS",
                        "fix: python scripts/dependency_audit.py --check --runtime-all"])
    details, failures, blocked, matched = [], 0, 0, 0
    for entry in sorted(dependencies, key=lambda item: item["id"]):
        environment = dependency_environment(entry)
        record = context.probes.get(environment) or {}
        reference = _dep_ref(context, entry)
        isolated = bool(record.get("isolated")) if record else bool(
            (context.environments.get(environment) or {}).get("isolated"))
        if record.get("status") != "PROBED":
            blocked += 1
            reason = record.get("reason") or f"environment {environment!r} was not probed"
            if isolated:
                details.append(
                    f"{reference}: {entry['id']} in isolated environment "
                    f"{environment!r}: {reason}; module origin unverified "
                    f"(BLOCKED, not PASS)")
            else:
                details.append(
                    f"{reference}: base interpreter probe: {entry['id']} was not probed in "
                    f"{environment!r} ({reason}); module origin unverified (BLOCKED, not PASS)")
            continue
        roots = [path for path in (record.get("site_packages") or ()) if path]
        for key in ("prefix", "root"):
            if record.get(key):
                roots.append(record[key])
        checkout = checkout_directory(context, entry)
        if checkout:
            roots.append(str(checkout))
        if not isolated and entry.get("category") == "B":
            ascend_home = os.environ.get("ASCEND_HOME_PATH", "").strip()
            if ascend_home:
                cann_site = Path(ascend_home) / "python" / "site-packages"
                if cann_site.is_dir():
                    roots.append(str(cann_site))
        for module in entry.get("modules") or ():
            found = (record.get("modules") or {}).get(module) or {}
            if not found.get("found"):
                blocked += 1
                if isolated:
                    details.append(
                        f"{reference}: {module} is not installed in isolated environment "
                        f"{environment!r} ({found.get('error') or 'not found'}); origin "
                        f"unverified (BLOCKED)")
                else:
                    details.append(
                        f"{reference}: base interpreter probe: {module} is not installed "
                        f"(host fact, not an isolation gap); origin unverified (BLOCKED)")
                continue
            paths = [path for path in ([found.get("origin")] + list(found.get("locations") or ()))
                     if path]
            if not paths:
                blocked += 1
                details.append(f"{reference}: {module} has no origin/location; cannot verify")
                continue
            if not roots:
                blocked += 1
                details.append(
                    f"{reference}: {module} resolves to {paths[0]} but no expected root is "
                    f"known for {environment!r}")
                continue
            outside = [path for path in paths
                       if not any(_is_relative_to(path, root) for root in roots)]
            if outside:
                failures += 1
                details.append(
                    f"{reference}: {module} resolves to {outside} outside the declared "
                    f"environment/checkout {sorted(set(root for root in roots if root))}; a "
                    f"lookalike distribution won the import race")
            else:
                matched += 1
    summary = f"{matched} module(s) inside, {blocked} unverified, {failures} outside"
    if failures:
        return finding("DEP-005", FAIL,
                       f"{failures} module(s) resolve outside the declaration; {summary}",
                       details)
    if blocked:
        return finding("DEP-005", BLOCKED, f"origin unverified for {blocked}; {summary}",
                       details)
    return finding("DEP-005", PASS, summary)


# -------------------------------------------------------------- DEP-006 API compat --
def parse_import_statement(statement):
    """Static parse of one ``check.api.imports`` entry.  Returns ``{module, names, error}``."""
    try:
        tree = ast.parse(str(statement), mode="exec")
    except SyntaxError as exc:
        return {"module": None, "names": [], "error": f"SyntaxError: {exc}"}
    if not tree.body:
        return {"module": None, "names": [], "error": "empty statement"}
    node = tree.body[0]
    if isinstance(node, ast.ImportFrom):
        if node.level:
            return {"module": node.module, "names": [alias.name for alias in node.names],
                    "error": "relative import"}
        return {"module": node.module,
                "names": [alias.name for alias in node.names if alias.name != "*"],
                "error": None}
    if isinstance(node, ast.Import):
        names = [alias.name.split(".")[0] for alias in node.names]
        return {"module": node.names[0].name if node.names else None, "names": names,
                "error": None}
    return {"module": None, "names": [], "error": "not an import statement"}


def _declared_module_matches(module, declared):
    return any(module == name or str(module).startswith(f"{name}.")
               for name in declared if name)


def _check_native_api_references(context):
    """Static validation of the manifest's ``native_api_references`` list."""
    details, failures, checked = [], 0, 0
    rows = context.manifest.get("native_api_references")
    if rows is None:
        return details, failures, checked
    if not isinstance(rows, list):
        return ([f"{_reference(Path(context.root) / 'dependencies' / 'manifest.yaml', 'native_api_references', base=context.package.parent)}: "
                 "native_api_references must be a list"], 1, 0)
    for index, row in enumerate(rows, 1):
        checked += 1
        if not isinstance(row, dict):
            failures += 1
            details.append(f"native_api_references[{index}]: entry must be a mapping")
            continue
        operator_id = row.get("operator")
        if operator_id not in context.operators:
            failures += 1
            details.append(f"native_api_references[{index}]: operator {operator_id!r} is not "
                           f"in operators/registry.yaml")
        if not str(row.get("api") or "").strip():
            failures += 1
            details.append(f"native_api_references[{index}]: api is empty")
        repository = str(row.get("repository") or "").strip()
        if repository and not re.match(r"https?://", repository):
            failures += 1
            details.append(f"native_api_references[{index}]: repository {repository!r} is not "
                           f"a URL")
        commit = row.get("commit")
        if commit is not None and not (isinstance(commit, str)
                                       and FULL_SHA.fullmatch(commit.strip())):
            failures += 1
            details.append(f"native_api_references[{index}]: commit {commit!r} is not a full "
                           f"40-hex object id")
        if not str(row.get("note") or "").strip():
            failures += 1
            details.append(f"native_api_references[{index}]: note is empty (say why the "
                           f"reference exists)")
    return details, failures, checked


def check_api_compatibility(context):
    """Declared API surfaces are valid and, when a runtime exists, actually present."""
    details, failures, blocked, verified, checked = [], 0, 0, 0, 0
    native_details, native_failures, native_checked = _check_native_api_references(context)
    details.extend(native_details)
    failures += native_failures
    checked += native_checked
    api_dependencies = [entry for entry in context.dependencies.values()
                        if isinstance((entry.get("check") or {}).get("api"), dict)]
    for entry in sorted(api_dependencies, key=lambda item: item["id"]):
        api = (entry.get("check") or {}).get("api") or {}
        declared = [module for module in entry.get("modules") or () if isinstance(module, str)]
        reference = _dep_ref(context, entry)
        imports = api.get("imports")
        attributes = api.get("attributes")
        if not isinstance(imports, list) or not isinstance(attributes, list):
            failures += 1
            details.append(f"{reference}: {entry['id']}.check.api imports/attributes must be "
                           f"lists")
            continue
        if not imports and not attributes:
            failures += 1
            details.append(f"{reference}: {entry['id']}.check.api declares no import or "
                           f"attribute")
            continue
        imported_heads = set()
        for statement in imports:
            checked += 1
            parsed = parse_import_statement(statement)
            if parsed["error"]:
                failures += 1
                details.append(f"{reference}: {entry['id']}.check.api.imports "
                               f"{statement!r}: {parsed['error']}")
                continue
            imported_heads.update(parsed["names"])
            if parsed["module"] and not _declared_module_matches(parsed["module"], declared):
                failures += 1
                details.append(
                    f"{reference}: {entry['id']}.check.api.imports {statement!r} imports "
                    f"{parsed['module']!r}, which is not one of the declared modules "
                    f"{declared}")
        for expression in attributes:
            checked += 1
            text = str(expression)
            if not ATTRIBUTE_EXPRESSION.fullmatch(text):
                failures += 1
                details.append(f"{reference}: {entry['id']}.check.api.attributes {text!r} is "
                               f"not a dotted attribute expression")
                continue
            head = text.split(".", 1)[0]
            if head not in imported_heads and not _declared_module_matches(head, declared):
                failures += 1
                details.append(
                    f"{reference}: {entry['id']}.check.api.attributes {text!r}: {head!r} is "
                    f"neither imported by check.api.imports nor a declared module")
    if api_dependencies:
        if not context.probes:
            details.append("runtime API compatibility was not executed: --runtime / "
                           "--runtime-all is required (BLOCKED, never PASS)")
        for entry in sorted(api_dependencies, key=lambda item: item["id"]):
            environment = dependency_environment(entry)
            record = context.probes.get(environment) or {}
            reference = _dep_ref(context, entry)
            if record.get("status") != "PROBED":
                blocked += 1
                details.append(
                    f"{reference}: {entry['id']} in {environment!r}: "
                    f"{record.get('reason') or 'environment was not probed'}; API unverified "
                    f"(BLOCKED)")
                continue
            result = (record.get("api") or {}).get(entry["id"]) or {}
            if not result.get("executed"):
                blocked += 1
                details.append(
                    f"{reference}: {entry['id']} in {environment!r}: API probe did not run "
                    f"({result.get('reason') or 'importing is not requested'}); BLOCKED")
                continue
            verified += 1
            for missing in result.get("missing") or ():
                failures += 1
                details.append(
                    f"{reference}: {entry['id']} dependency_missing: "
                    f"{missing.get('symbol')} ({missing.get('error')}) in {environment!r}")
    summary = (f"{checked} declared API item(s), {verified} probe(s) executed, "
               f"{blocked} blocked, {failures} problem(s)")
    if failures:
        return finding("DEP-006", FAIL, f"{failures} API problem(s); {summary}", details)
    if blocked:
        return finding("DEP-006", BLOCKED,
                       f"API compatibility not executed for {blocked} declaration(s); {summary}",
                       details)
    if not api_dependencies and not native_checked:
        return finding("DEP-006", SKIP, "no check.api/native_api_references declared")
    return finding("DEP-006", PASS, summary)


# -------------------------------------------------------------- DEP-008 candidates --
def check_candidate_pins(context):
    """The upgrade-candidate file must pin the same commit as the catalogue, for every source."""
    path = context.candidates_path
    details = []
    try:
        catalogue = source_catalog.build(context.manifest)
    except source_catalog.SourceCatalogError as exc:
        return finding("DEP-008", FAIL, "the manifest cannot be turned into a catalogue",
                       [str(exc)])
    sources = catalogue.get("sources") or {}
    if not path.is_file():
        return finding("DEP-008", FAIL, f"{path} does not exist",
                       [f"{path}: expected one candidate row per pinned source; fix: python "
                        f"scripts/audit_third_party.py --write-candidates"])
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rows = data.get("candidates") if isinstance(data, dict) else None
    if not isinstance(rows, dict):
        return finding("DEP-008", FAIL, f"{path} has no candidates mapping",
                       [f"{_reference(path, 'candidates')}: expected a mapping of source id to "
                        f"row"])
    failures = checked = 0
    for source_id, source in sorted(sources.items()):
        commit = str(source.get("commit") or "").strip()
        if not commit:
            continue                     # an unpinned source has no pin to compare
        checked += 1
        row = rows.get(source_id)
        reference = _reference(path, f"  {source_id}:", base=context.package.parent)
        if not isinstance(row, dict):
            failures += 1
            details.append(
                f"{reference}: no candidate row for source {source_id!r} (sources.yaml pins "
                f"{commit}); expected current_pin {commit}; fix: python "
                f"scripts/audit_third_party.py --write-candidates")
            continue
        current = str(row.get("current_pin") or "").strip()
        sources_reference = _reference(
            source_catalog.catalogue_path(context.manifest, context.package),
            f"  {source_id}:", base=context.package.parent)
        if not FULL_SHA.fullmatch(current):
            failures += 1
            details.append(f"{reference}: {source_id}.current_pin {current!r} is not a full "
                           f"40-hex commit")
        elif current != commit:
            failures += 1
            details.append(
                f"{reference}: {source_id}.current_pin {current} != the pin {commit} at "
                f"{sources_reference}; expected {commit}; fix: regenerate the candidate file "
                f"from the manifest")
    known = set(sources)
    for source_id in sorted(set(rows) - known):
        failures += 1
        details.append(f"{_reference(path, f'  {source_id}:', base=context.package.parent)}: "
                       f"candidate row {source_id!r} names no source in sources.yaml")
    summary = f"{checked} pinned source(s) compared with {path.name}"
    if failures:
        return finding("DEP-008", FAIL, f"{failures} missing/stale candidate row(s); {summary}",
                       details)
    return finding("DEP-008", PASS, summary)


# --------------------------------------------------------------- DEP-009 conflicts --
def module_collisions(context):
    """``{module: [dependency entries]}`` for module names installed by more than one entry."""
    by_module = {}
    for entry in context.dependencies.values():
        for module in entry.get("modules") or ():
            by_module.setdefault(module, []).append(entry)
    return {module: owners for module, owners in by_module.items() if len(owners) > 1}


def check_environment_conflicts(context):
    """A shadowed module needs both ``conflicts`` lists and reciprocal environments."""
    details, failures, checked = [], 0, 0
    for module, owners in sorted(module_collisions(context).items()):
        checked += 1
        environments = {dependency_environment(owner) for owner in owners}
        if len(environments) < len(owners):
            failures += 1
            details.append(
                f"module {module!r} is installed by "
                f"{sorted(owner['id'] for owner in owners)} into "
                f"{sorted(environments)}: same interpreter, different revisions; give each "
                f"its own environment")
        else:
            for name in sorted(environments):
                declared = set((context.environments.get(name) or {}).get("conflicts_with") or ())
                missing = sorted(environments - {name} - declared)
                if missing:
                    failures += 1
                    reference = _reference(ENVIRONMENT_DIR / f"{name}.yaml",
                                           "conflicts_with", base=context.package.parent)
                    details.append(
                        f"{reference}: environment {name!r} (module {module!r}) does not "
                        f"declare conflicts_with {missing}; they install the same module "
                        f"name, so an interpreter holding both is ambiguous")
        for owner in owners:
            missing = sorted({other["id"] for other in owners if other["id"] != owner["id"]}
                             - set(owner.get("conflicts") or ()))
            if missing:
                failures += 1
                details.append(
                    f"{_dep_ref(context, owner)}: {owner['id']}.conflicts does not name "
                    f"{missing}, although they install the same module {module!r}")
    summary = f"{checked} shared module name(s)"
    if failures:
        return finding("DEP-009", FAIL, f"{failures} conflict declaration(s) missing; {summary}",
                       details)
    return finding("DEP-009", PASS, summary)


# ------------------------------------------------------------- DEP-011 submodules --
def check_submodule_pins(context):
    """Every ``submodules:`` entry is a full 40-hex commit that is in ``sources.yaml``."""
    details, failures, checked = [], 0, 0
    try:
        catalogue = source_catalog.build(context.manifest)
    except source_catalog.SourceCatalogError as exc:
        return finding("DEP-011", FAIL, "the manifest cannot be turned into a catalogue",
                       [str(exc)])
    sources = catalogue.get("sources") or {}
    for identifier, entry in sorted(context.dependencies.items()):
        submodules = entry.get("submodules")
        if submodules is None:
            continue
        reference = _dep_ref(context, entry)
        if not isinstance(submodules, dict):
            failures += 1
            details.append(f"{reference}: {identifier}.submodules must be a mapping of path to "
                           f"commit")
            continue
        source_id = entry.get("source_id") or identifier
        source = sources.get(source_id) or {}
        for path, commit in sorted(submodules.items()):
            checked += 1
            commit = str(commit or "").strip()
            if not FULL_SHA.fullmatch(commit):
                failures += 1
                details.append(f"{reference}: {identifier}.submodules[{path!r}] = {commit!r} is "
                               f"not a full 40-hex object id; a short SHA is not a pin")
                continue
            recorded = (source.get("submodules") or {}).get(path)
            sources_reference = _reference(
                source_catalog.catalogue_path(context.manifest, context.package),
                f"  {source_id}:", base=context.package.parent)
            if recorded is None:
                failures += 1
                details.append(
                    f"{reference}: {identifier}.submodules[{path!r}] is missing from "
                    f"{sources_reference} (source {source_id!r}); expected {commit}")
            elif str(recorded) != commit:
                failures += 1
                details.append(
                    f"{reference}: {identifier}.submodules[{path!r}] = {commit} != "
                    f"{recorded} at {sources_reference}")
    summary = f"{checked} submodule pin(s)"
    if failures:
        return finding("DEP-011", FAIL, f"{failures} submodule pin problem(s); {summary}",
                       details)
    return finding("DEP-011", PASS, summary)


# ---------------------------------------------------------------- DEP-012 CANN/SOC --
PLATFORM_STATUSES = ("documented", "undocumented", "validated", "verified", "rejected")
#: Statuses that assert a run happened (or a vendor proved a negative): they need a citation.
EVIDENCED_PLATFORM_STATUSES = ("validated", "verified", "rejected")
COMPATIBILITY_STATUSES = ("documented", "probed", "validated", "verified", "rejected")
EVIDENCED_COMPATIBILITY_STATUSES = ("probed", "validated", "verified", "rejected")


def check_cann_compatibility(context):
    """Manifest CANN ranges, the platform-support table and the container triples must agree."""
    path = context.platform_support_path
    details, failures, warnings = [], 0, 0
    documented = undocumented = validated = 0
    dependencies = context.dependencies
    canonical_soc = set()
    declared_cann = set()
    for entry in dependencies.values():
        canonical_soc.update(str(soc) for soc in entry.get("supported_soc") or ()
                             if soc and soc != "*")
        declared_cann.update(str(cann) for cann in entry.get("supported_cann") or ()
                             if cann and cann != "*")
    if path.is_file():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        table = data.get("dependencies") if isinstance(data, dict) else None
        if table is not None and not isinstance(table, dict):
            failures += 1
            details.append(f"{_reference(path, 'dependencies')}: dependencies must be a mapping")
            table = {}
        for identifier, row in sorted((table or {}).items()):
            entry = dependencies.get(identifier)
            if entry is None or not isinstance(row, dict):
                continue             # reference data for a source modelled elsewhere
            reference = _reference(path, f"  {identifier}:", base=context.package.parent)
            manifest_cann = [str(cann) for cann in entry.get("supported_cann") or ()
                             if cann and cann != "*"]
            declared = [str(cann) for cann in row.get("declared_cann") or ()]
            tested = [str(cann) for cann in row.get("repository_tested_cann") or ()]
            evidence = row.get("repository_evidence")
            if tested and not evidence:
                failures += 1
                details.append(
                    f"{reference}: {identifier}.repository_tested_cann {tested} has no "
                    f"repository_evidence citation; a tested claim with no run is FAIL, not a "
                    f"silent promotion")
            if declared and manifest_cann and not set(declared) & set(manifest_cann):
                warnings += 1
                details.append(
                    f"{reference}: {identifier}.declared_cann {declared} does not intersect "
                    f"the manifest supported_cann {manifest_cann}; one of them is stale")
            manifest_soc = {str(soc) for soc in entry.get("supported_soc") or () if soc}
            for soc, value in sorted(row.items()):
                if not isinstance(value, dict) or "status" not in value:
                    continue
                status = str(value.get("status"))
                soc_reference = _path_line(
                    path, _section_line(path, f"  {identifier}:", f"    {soc}:"),
                    base=context.package.parent)
                if status not in PLATFORM_STATUSES:
                    failures += 1
                    details.append(f"{soc_reference}: unknown platform status {status!r}; choose "
                                   f"from {list(PLATFORM_STATUSES)}")
                    continue
                if status in EVIDENCED_PLATFORM_STATUSES and not value.get("evidence"):
                    failures += 1
                    details.append(
                        f"{soc_reference}: {identifier}@{soc} claims {status!r} without an "
                        f"evidence citation; expected a run/report reference")
                if status == "documented":
                    documented += 1
                    if manifest_soc and soc not in manifest_soc and "*" not in manifest_soc:
                        warnings += 1
                        details.append(
                            f"{soc_reference}: {identifier} is documented for {soc}, but the "
                            f"manifest supported_soc is {sorted(manifest_soc)}")
                    if declared and manifest_cann and not set(declared) & set(manifest_cann):
                        warnings += 1
                        details.append(
                            f"{soc_reference}: {identifier}@{soc} is documented for CANN "
                            f"{declared} while the manifest declares {manifest_cann}; "
                            f"documentation is not validation")
                elif status == "undocumented":
                    undocumented += 1
                    warnings += 1
                    details.append(
                        f"{soc_reference}: {identifier}@{soc} is undocumented: prepare it and "
                        f"classify it with a real run; WARNING, never promoted to supported")
                elif status in ("validated", "verified"):
                    validated += 1
                    if status not in platform_support_statuses():
                        warnings += 1
                        details.append(
                            f"{soc_reference}: status {status!r} is not in "
                            f"common/platform_support.py's vocabulary ({list(platform_support_statuses())}); "
                            f"the resolver would reject this table")
    else:
        details.append(f"{path}: no platform-support table; every platform verdict is "
                       f"documentation-only")
    rows = (context.manifest.get("compatibility") or {}).get("rows") or ()
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            failures += 1
            continue
        identifier = str(row.get("id") or "")
        if not identifier:
            failures += 1
            details.append("compatibility.rows: a row has no id")
            continue
        if identifier in seen:
            failures += 1
            details.append(f"compatibility.rows: duplicate id {identifier!r}")
        seen.add(identifier)
        status = row.get("status")
        if status not in COMPATIBILITY_STATUSES:
            failures += 1
            details.append(f"compatibility.rows[{identifier}]: unknown status {status!r}; "
                           f"choose from {list(COMPATIBILITY_STATUSES)}")
        elif status in EVIDENCED_COMPATIBILITY_STATUSES and not row.get("evidence"):
            failures += 1
            details.append(
                f"compatibility.rows[{identifier}]: status {status!r} has no evidence "
                f"citation; a tested triple must cite the run that tested it")
        for soc in row.get("soc") or ():
            soc = str(soc)
            if canonical_soc and soc not in canonical_soc:
                warnings += 1
                details.append(
                    f"compatibility.rows[{identifier}]: SoC {soc!r} is not declared by any "
                    f"dependency (known: {sorted(canonical_soc)})")
        cann = row.get("cann")
        if cann and declared_cann and str(cann) not in declared_cann:
            warnings += 1
            details.append(
                f"compatibility.rows[{identifier}]: CANN {cann!r} is not in any dependency's "
                f"supported_cann {sorted(declared_cann)}")
    summary = (f"{documented} documented, {undocumented} undocumented (unproven), "
               f"{validated} validated; {len(rows)} container triple(s)")
    if failures:
        return finding("DEP-012", FAIL, f"{failures} unevidenced/unknown claim(s); {summary}",
                       details)
    if warnings:
        return finding("DEP-012", WARNING, f"{warnings} documentation gap(s); {summary}",
                       details)
    return finding("DEP-012", PASS, summary)


def platform_support_statuses():
    """The status vocabulary ``common.platform_support`` actually accepts."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from common import platform_support

    return tuple(platform_support.STATUSES)


# ------------------------------------------------------------------ DEP-002 mapping --
def check_operator_environment_mapping(context):
    """Registry ``implementation.dependencies`` and ``map.yaml`` must name the same place."""
    details, failures = [], 0
    for operator_id, spec in sorted(context.operators.items()):
        implementation = spec.get("implementation_environment")
        assigned = context.assignments.get(operator_id)
        if not implementation:
            failures += 1
            details.append(f"operators/registry.yaml: {operator_id} has no "
                           f"implementation.dependencies.environment")
            continue
        if assigned and implementation != assigned:
            failures += 1
            details.append(
                f"operators/registry.yaml: {operator_id}.implementation.dependencies."
                f"environment {implementation!r} != environments/map.yaml {assigned!r}")
        entry = context.environments.get(implementation)
        if entry is None:
            entry = operator_registry.declared_environment(implementation, context.environments)
        if entry is None:
            failures += 1
            details.append(f"{operator_id}: registry environment {implementation!r} is not "
                           f"declared in dependencies/environments/")
        for identifier in spec.get("lock_reference") or ():
            dependency = context.dependencies.get(identifier)
            if dependency is None:
                failures += 1
                details.append(f"{operator_id}: lock_reference names {identifier!r}, which is "
                               f"not a manifest dependency")
            elif dependency_environment(dependency) not in \
                    reachable_environments(operator_id, context):
                failures += 1
                details.append(
                    f"{operator_id}: lock_reference names {identifier!r} in "
                    f"{dependency_environment(dependency)!r}, which this operator's "
                    f"environment cannot reach")
    summary = f"{len(context.operators)} operator(s), {len(context.assignments)} assignment(s)"
    if failures:
        item = finding("DEP-002", FAIL,
                       f"{failures} registry/environment disagreement(s); {summary}", details)
    else:
        item = finding("DEP-002", PASS, f"registry and map.yaml agree; {summary}")
    return _merge("DEP-002", "operator environment mapping", [check_environments(context), item])


# ------------------------------------------------------------------- DEP-003 pins --
def check_checkout_pins(context):
    """One directory per commit, and ``sources.yaml`` pins exactly the manifest's commits."""
    parts = [check_checkouts(context, include_modules=False)]
    details, failures = [], 0
    try:
        catalogue = source_catalog.build(context.manifest)
    except source_catalog.SourceCatalogError as exc:
        return _merge("DEP-003", "checkout pin", parts + [
            finding("DEP-003", FAIL, "the manifest cannot be turned into a catalogue",
                    [str(exc)])])
    path = source_catalog.catalogue_path(context.manifest, context.package)
    on_disk = {}
    if path.is_file():
        on_disk = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("sources") or {}
    directories = {}
    for source_id, source in sorted(catalogue.get("sources", {}).items()):
        commit = str(source.get("commit") or "").strip()
        reference = _reference(path, f"  {source_id}:", base=context.package.parent)
        directory = source.get("directory")
        if directory:
            directories.setdefault(directory, []).append(source_id)
        recorded = (on_disk.get(source_id) or {}).get("commit")
        if commit and not recorded:
            failures += 1
            details.append(f"{reference}: source {source_id!r} is missing from {path.name}")
        elif commit and str(recorded) != commit:
            failures += 1
            details.append(
                f"{reference}: {source_id} commit {recorded!r} != the manifest pin {commit}; "
                f"fix: python scripts/source_catalog.py --write")
    for directory, owners in sorted(directories.items()):
        if len(owners) > 1:
            failures += 1
            details.append(f"checkout directory {directory!r} is claimed by {sorted(owners)}; "
                           f"one directory holds exactly one commit")
    if failures:
        parts.append(finding("DEP-003", FAIL, f"{failures} checkout/catalogue problem(s)",
                             details))
    else:
        parts.append(finding("DEP-003", PASS,
                             f"{len(catalogue.get('sources', {}))} source(s), one directory "
                             f"each"))
    return _merge("DEP-003", "checkout pin", parts)


# ---------------------------------------------------------------- DEP-010 runtime --
def _runtime_environment_rows(context):
    """Per-environment runtime comparisons for DEP-010 and the report matrix."""
    rows = []
    for name, record in sorted(context.probes.items()):
        row = {"environment": name, "status": record.get("status"),
               "interpreter": record.get("executable") or record.get("interpreter"),
               "reason": record.get("reason") or "", "checks": []}
        if record.get("status") != "PROBED":
            row["status"] = record.get("status") if record.get("status") in (SKIP, BLOCKED) \
                else BLOCKED
            row["reason"] = record.get("reason") or "environment was not probed"
            rows.append(row)
            continue
        for identifier in record.get("dependencies") or ():
            entry = context.dependencies.get(identifier)
            if entry is None:
                continue
            declaration = version_declaration(entry)
            distribution = declaration["distribution"] or \
                (entry.get("check") or {}).get("module")
            observed = (record.get("distributions") or {}).get(distribution)
            table = {identifier: {"package_name": distribution,
                                  "import_modules": list(entry.get("modules") or ())}}
            result = distribution_table.check_distribution(
                table, identifier, version=declaration["version"],
                version_kind=declaration["kind"], prefix=declaration["prefix"],
                contains_commit=declaration["contains_commit"], observed=observed,
                commit=entry.get("commit"))
            status = {distribution_table.PASS: PASS, distribution_table.FAIL: FAIL,
                      distribution_table.WARNING: BLOCKED,
                      distribution_table.SKIP: SKIP}[result["status"]]
            if status == FAIL and not context.strict_runtime:
                status = WARNING     # a host fact, not a repository fix
            row["checks"].append({
                "dependency": identifier, "distribution": distribution,
                "observed": observed, "declared": declaration["version"],
                "version_kind": declaration["kind"], "status": status,
                "summary": result["reason"],
            })
        statuses = [check["status"] for check in row["checks"]]
        if FAIL in statuses:
            row["status"] = FAIL
        elif WARNING in statuses:
            row["status"] = WARNING
        elif BLOCKED in statuses:
            row["status"] = BLOCKED
        elif statuses:
            row["status"] = PASS
        else:
            row["status"] = SKIP
        rows.append(row)
    return rows


def _probe_status_counts(names, context):
    """``1 probed, 6 blocked, 1 skipped`` for a set of environment names."""
    counts = {"PROBED": 0, BLOCKED: 0, SKIP: 0}
    for name in names:
        status = (context.probes.get(name) or {}).get("status") or BLOCKED
        counts[status if status in counts else BLOCKED] += 1
    return (f"{counts['PROBED']} probed, {counts[BLOCKED]} blocked, {counts[SKIP]} skipped")


def check_runtime_stack(context):
    """DEP-010: installed distributions per interpreter, against the declared pins."""
    base = check_runtime(context)
    environments = _runtime_environment_rows(context)
    if not environments:
        return _assigned("DEP-010", "runtime stack", base)
    details = list(base.get("details") or ())
    status = base["status"]
    for row in environments:
        if row["environment"] == "base" and context.runtime:
            continue             # already compared in-process by check_runtime
        if row["status"] in (FAIL, WARNING, BLOCKED):
            details.append(f"{row['environment']}: {row['status']} "
                           f"({row['reason'] or 'see the runtime matrix'})")
        for check in row["checks"]:
            if check["status"] in (FAIL, WARNING):
                details.append(f"{row['environment']}/{check['dependency']}: "
                               f"{check['summary']}")
        status = max((status, row["status"]), key=lambda item: SEVERITY[item])
    declared = [row["environment"] for row in environments
                if not (context.probes.get(row["environment"]) or {}).get("implicit")]
    implicit = [row["environment"] for row in environments
                if (context.probes.get(row["environment"]) or {}).get("implicit")]
    summary = f"{len(declared)} declared environment(s) [{_probe_status_counts(declared, context)}]"
    if implicit:
        summary += (f"; {len(implicit)} operator environment(s) "
                    f"[{_probe_status_counts(implicit, context)}]")
    summary += f"; dependency probes: {base['summary']}"
    item = finding("DEP-010", status, summary, details)
    item["observed"] = base.get("observed") or {}
    item["environments"] = environments
    return item


# ------------------------------------------------------------- merged check ids --
def check_manifest_alignment(context):
    """DEP-001: the operator graph, the generated catalogue and every pin table."""
    return _merge("DEP-001", "manifest/source alignment",
                  [check_required_by(context), check_source_catalog(context),
                   check_auxiliary_tables(context)])


def check_readme_versions(context):
    """DEP-007: documented commit ids, Megatron claims and install-path pins."""
    return _merge("DEP-007", "README / install-path versions",
                  [check_doc_commits(context), check_megatron_versions(context),
                   check_install_paths(context)])


#: The final check set: stable ids, human titles and the function that produces each one.
DEP_CHECKS = (
    ("DEP-001", "manifest/source alignment", check_manifest_alignment),
    ("DEP-002", "operator environment mapping", check_operator_environment_mapping),
    ("DEP-003", "checkout pin", check_checkout_pins),
    ("DEP-004", "distribution declaration", check_distribution_declarations),
    ("DEP-005", "module path (runtime)", check_module_path),
    ("DEP-006", "API compatibility", check_api_compatibility),
    ("DEP-007", "README / install-path versions", check_readme_versions),
    ("DEP-008", "candidate current_pin", check_candidate_pins),
    ("DEP-009", "environment conflicts", check_environment_conflicts),
    ("DEP-010", "runtime stack", check_runtime_stack),
    ("DEP-011", "submodule pins", check_submodule_pins),
    ("DEP-012", "CANN compatibility", check_cann_compatibility),
)


def runnable_checks():
    """The checks in report order: ``(id, title, function)``."""
    return DEP_CHECKS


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
def check_checkouts(context, include_modules=True):
    """One directory per commit, and a colliding module never shares an environment.

    ``include_modules=False`` keeps the checkout/directory half only: DEP-009 owns the
    module-collision and ``conflicts`` half, and one finding should not be reported twice.
    """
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
    if include_modules:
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
    results = []
    for check_id, title, function in runnable_checks():
        item = dict(function(context))
        item["check"] = check_id
        item["title"] = title
        results.append(item)
    counts = {status: sum(1 for item in results if item["status"] == status)
              for status in STATUSES}
    if counts[FAIL]:
        verdict = FAIL
    elif counts[WARNING]:
        verdict = WARNING
    elif counts[BLOCKED]:
        verdict = BLOCKED
    else:
        verdict = PASS
    return {
        "schema_version": 1,
        "verdict": verdict,
        "counts": counts,
        "checks": results,
        "manifest": str(context.root / "dependencies" / "manifest.yaml"),
        "runtime": bool(context.runtime),
        "runtime_all": bool(context.runtime_all),
    }


def render_console(result):
    """One line per check, details indented, then the summary."""
    lines = []
    for item in result["checks"]:
        lines.append(f"{item['status']:<7} {item['check']} {item.get('title') or ''}: "
                     f"{item['summary']}")
        if item["status"] in (FAIL, WARNING, BLOCKED):
            lines.extend(f"        {line}" for line in item["details"])
    counts = result["counts"]
    lines.append(f"summary: {len(result['checks'])} checks, "
                 + ", ".join(f"{counts[status]} {status}" for status in STATUSES)
                 + f" -> {result['verdict']}")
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
    """The audit report as data: DEP table, dependency table, conflicts, runtime, not-verified."""
    dependencies = context.dependencies
    by_id = {item["check"]: item for item in result["checks"]}
    observed = (by_id.get("DEP-010") or {}).get("observed") or {}
    rows = []
    for identifier, entry in sorted(dependencies.items()):
        operators = sorted(token.split(":", 1)[1] for token in entry.get("required_by") or ()
                           if isinstance(token, str) and token.startswith("operator:"))
        declaration = version_declaration(entry)
        declared = declaration["version"] or declared_distribution_version(entry) \
            or str(entry.get("version") or "")
        if declaration["kind"] == "git_suffix" and declaration["prefix"]:
            declared = f"{declaration['prefix']}*{declaration['contains_commit'] or ''}"
        pin = entry.get("pin") or {}
        actual = _actual(identifier, entry, observed)
        rows.append({
            "dependency": identifier,
            "operators": operators,
            "declared_version": declared,
            "declared_distribution": declaration["distribution"],
            "version_kind": declaration["kind"],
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
        "dep_table": [
            {"id": item["check"],
             "title": item.get("title") or "",
             "status": item["status"],
             "summary": item["summary"],
             "details": len(item.get("details") or ())}
            for item in result["checks"]
        ],
        "checks": result["checks"],
        "dependencies": rows,
        "conflicts": _conflict_rows(result, context),
        "runtime_matrix": runtime_matrix(context),
        "not_verified": not_verified(context, result),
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


def _status_of(result, check_id):
    for item in result["checks"]:
        if item["check"] == check_id:
            return item["status"]
    return "NOT RUN"


def _conflict_rows(result, context):
    """The version-conflict table: every cross-check that can disagree, before and after."""
    def status(check_id):
        return _status_of(result, check_id)

    return [
        {"conflict": "README / docs vs manifest",
         "before": "dependencies/README.md quoted mega-moe 08873a6 and torch 2.6.0; the "
                   "Megatron operators' READMEs stated no pin at all",
         "after": "every doc statement resolves to a manifest pin (DEP-007)",
         "status": status("DEP-007")},
        {"conflict": "manifest vs generated catalogue",
         "before": "sources.yaml carried the single Megatron-LM checkout at 0.8.0",
         "after": "two sources: megatron-lm (685fb8bd, Megatron-LM-0.20.0) and "
                  "megatron-lm-mindspeed (a845aa7e, Megatron-LM-r0.12.1) (DEP-001)",
         "status": status("DEP-001")},
        {"conflict": "environment vs manifest",
         "before": "megatron and mindspeed both lived in `base`; map.yaml gave the four "
                   "operators a per-operator venv with closure base",
         "after": "megatron -> megatron_core (2 operators), megatron-mindspeed + mindspeed "
                  "-> mindspeed (2 operators); base installs no `megatron` module (DEP-002)",
         "status": status("DEP-002")},
        {"conflict": "install script / requirement files vs manifest",
         "before": "base.txt and dependencies/README.md pinned torch 2.6.0 in prose while the "
                   "manifest pinned ==2.10.0",
         "after": "no install path quotes a version the manifest does not declare (DEP-007)",
         "status": status("DEP-007")},
        {"conflict": "module name used as distribution",
         "before": "deep_ep was asked for as distribution `deep_ep`; the wheel is "
                   "`ascend-deepep`, so `importlib.metadata.version` could only lie or raise.  "
                   "The same module name is installed by the SGLang build in `deep_ep_sglang`.",
         "after": "package.distribution/check.distribution name the real wheel for every "
                  "python_module dependency, and the two `deep_ep` providers are reciprocal "
                  "`conflicts` in two environments (DEP-004, DEP-009)",
         "status": status("DEP-004") if status("DEP-004") == FAIL else status("DEP-009")},
        {"conflict": "actual vs declared",
         "before": "unknown: nothing compared the interpreter to the manifest",
         "after": "DEP-010 compares installed distributions with the declared pins per "
                  "interpreter; on this CPU host torch is 2.7.1+cpu against a declared 2.10.0 "
                  "(WARNING: host fact, the benchmark image is not this box)",
         "status": status("DEP-010")},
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
                  "API mismatch is now confined to one family and visible in its pin.  The "
                  "declared API surface is checked statically always and executed only when a "
                  "runtime exists (DEP-006); it is NOT executed here (no NPU) -- see the "
                  "not-verified list",
         "status": status("DEP-006")},
        {"conflict": "cross-operator (Megatron vs MindSpeed split)",
         "before": "allgather_megatron / alltoall_megatron required Megatron 0.8.0 because the "
                   "MindSpeed operators did",
         "after": "allgather_megatron / alltoall_megatron -> Megatron Core 0.20.0 "
                  "(megatron_core); allgather_overlap_mindspeed / "
                  "hierarchical_alltoallv_mindspeed -> Megatron Core 0.12.1 (mindspeed)",
         "status": status("DEP-002")},
    ]


def runtime_matrix(context):
    """One row per probed environment: interpreter, status and why it is not PROBED."""
    rows = []
    for name, record in sorted(context.probes.items()):
        status = record.get("status") or BLOCKED
        if status not in ("PROBED", BLOCKED, SKIP):
            status = BLOCKED
        rows.append({
            "environment": name,
            "interpreter": record.get("executable") or record.get("interpreter"),
            "status": status,
            "reason": record.get("reason") or "",
            "implicit": bool(record.get("implicit")),
            "dependencies": list(record.get("dependencies") or ()),
        })
    return rows


def not_verified(context, result):
    """Everything that did NOT run here, with the concrete reason (never a pass)."""
    items = []
    for row in runtime_matrix(context):
        if row["status"] != "PROBED":
            items.append({"area": f"environment {row['environment']}",
                          "status": row["status"],
                          "why": row["reason"] or "environment was not probed"})
    for item in result["checks"]:
        if item["status"] in (BLOCKED, SKIP):
            why = item["summary"]
            if item.get("details"):
                why += " -- " + "; ".join(item["details"][:3])
            items.append({"area": f"{item['check']} {item.get('title') or ''}".strip(),
                          "status": item["status"], "why": why})
    for area, why in CANNOT_VERIFY:
        items.append({"area": area, "status": "NOT VERIFIED", "why": why})
    return items


def _cell(text):
    """Escape a markdown table cell: a summary may contain ``|``."""
    return str(text).replace("|", "\\|")


def render_report(report):
    """The markdown audit report."""
    lines = ["# Dependency version audit", ""]
    counts = report["counts"]
    lines += [f"- verdict: **{report['verdict']}**",
              "- checks: " + ", ".join(f"{counts[status]} {status}" for status in STATUSES),
              "- authority: `dependencies/manifest.yaml` (regenerate this file with "
              "`python scripts/dependency_audit.py --check --write-report --runtime-all`)", ""]
    lines += ["## Checks (DEP-001 .. DEP-012)", "",
              "| id | title | status | summary | details |", "|---|---|---|---|---|"]
    for item in report["dep_table"]:
        lines.append(f"| {item['id']} | {_cell(item['title'])} | {item['status']} | "
                     f"{_cell(item['summary'])} | {item['details']} |")
    details = [item for item in report["checks"] if item["details"]]
    if details:
        lines += ["", "### Open findings", ""]
        for item in details:
            lines.append(f"**{item['check']}** ({item['status']}) {item.get('title') or ''}")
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
        lines.append(f"| {_cell(row['conflict'])} | {_cell(row['before'])} | "
                     f"{_cell(row['after'])} | {row['status']} |")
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
    lines += ["", "## D. Cannot verify on this host (not verified here)", "",
              "Nothing below is marked as passing: it was **not runnable** here.", ""]
    lines += [f"- **{row['area']}** — {row['why']}" for row in report["cannot_verify"]]
    lines += ["", "## E. Runtime matrix (per environment)", ""]
    matrix = report.get("runtime_matrix") or []
    if not matrix:
        lines += ["No runtime probe ran (`--runtime` / `--runtime-all`): every runtime check "
                  "is **BLOCKED**, not PASS.", ""]
    else:
        lines += ["| environment | interpreter | status | dependencies | reason |",
                  "|---|---|---|---|---|"]
        for row in matrix:
            lines.append(f"| `{row['environment']}` | {_cell(row['interpreter'] or '—')} | "
                         f"{row['status']} | "
                         f"{_cell(', '.join(row['dependencies']) or '—')} | "
                         f"{_cell(row['reason'] or 'probed')} |")
        lines.append("")
    lines += ["## F. Not verified here", "",
              "Every BLOCKED/SKIPPED item that this report is **not** claiming as verified:", ""]
    for row in report["not_verified"]:
        lines.append(f"- **{row['area']}** ({row['status']}) — {row['why']}")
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
                        help="also compare the installed distributions with the declared pins "
                             "in the current interpreter")
    parser.add_argument("--runtime-all", action="store_true",
                        help="probe every declared dependency environment with its own "
                             "interpreter (an environment with no interpreter is BLOCKED, "
                             "never PASS); implies --runtime")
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
    parser.add_argument("--env-root", type=Path, default=None,
                        help="where the isolated environments live (default $EP_ENV_ROOT or "
                             "third_party/packages/envs)")
    parser.add_argument("--candidates", type=Path, default=None,
                        help="upgrade-candidate file (default "
                             "third_party/dependency_upgrade_candidates.yaml)")
    parser.add_argument("--platform-support", type=Path, default=None,
                        help="platform-support table (default dependencies/platform_support.yaml)")
    args = parser.parse_args(argv)

    if args.json and args.json.parent and not args.json.parent.exists():
        try:
            args.json.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            parser.error(f"--json {args.json}: {exc}")   # exits 2
    runtime = bool(args.runtime or args.strict_runtime or args.runtime_all)
    try:
        manifest = yaml.safe_load(
            Path(args.manifest or args.root / "dependencies" / "manifest.yaml")
            .read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        parser.error(f"cannot read the manifest: {exc}")   # exits 2
    context = load_context(manifest=manifest, root=args.root, runtime=runtime,
                           strict_runtime=args.strict_runtime,
                           runtime_all=args.runtime_all, candidates=args.candidates,
                           platform_support=args.platform_support, env_root=args.env_root)
    if args.runtime_all:
        context.probes = probe_all_environments(context)
    elif runtime:
        context.probes = probe_current_interpreter(context)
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
