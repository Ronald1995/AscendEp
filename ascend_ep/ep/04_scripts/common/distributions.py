"""Distribution names versus import modules, and when a PyPI substitute is a lie.

Four dependencies here shadow an unrelated PyPI project name (see
``dependencies/distributions.yaml``).  ``pip install deep-gemm`` can succeed while
the code that runs is not DeepGEMM-Ascend at all, so the installer and the doctor
must answer two separate questions:

* which distribution provides this dependency (``package_name``),
* which module names it must expose (``import_modules``).

The two are *not* interchangeable, and a manifest that writes
``module: deep_ep, distribution: deep_ep`` has silently answered the second question
with the first: the real wheel is ``ascend-deepep`` (setup.py), and asking
``importlib.metadata.version("deep_ep")`` for it can only raise.  :func:`declares_mapping`
and :func:`check_distribution` make that explicit instead of inferred.

:func:`check_module_origin` closes the loop: after an install it verifies that the
imported module really lives inside the checkout (or the interpreter's own
environment) the manifest pinned, instead of accepting "the import worked".

Nothing in this module imports a device runtime: ``importlib.util.find_spec`` only
locates a spec, and the version check reads distribution metadata.  A caller that
needs to *import* a module (the API probe) runs it in a subprocess.
"""
from pathlib import Path
import re

# Imported as modules (not names) so a test can monkeypatch ``importlib.metadata`` /
# ``importlib.util`` output without touching a real installation.
import importlib.metadata as importlib_metadata
import importlib.util as importlib_util

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "dependencies" / "distributions.yaml"

#: How an installed version is compared with the declared one.
#:
#: ``exact``      installed == declared (PEP 440 local tags ignored: ``2.10.0+cpu``);
#: ``file``       installed == the version the checkout's ``VERSION`` file names;
#: ``git_suffix`` installed starts with ``version_prefix`` and contains
#:                ``version_contains_commit`` (SGLang's dynamic ``1.0.0+458e72ca``);
#: ``scm``        a setuptools_scm version derived from ``git describe``: without a
#:                declared ``version_contains_commit`` nothing can prove which commit it
#:                names, so the comparison is "not comparable", never a pass.
VERSION_KINDS = ("exact", "file", "git_suffix", "scm")

PASS, WARNING, FAIL, SKIP = "PASS", "WARNING", "FAIL", "SKIP"
STATUSES = (PASS, WARNING, FAIL, SKIP)


class DistributionError(ValueError):
    """The distribution table is malformed."""


def normalise(name):
    """PEP 503 normalisation, so ``PyYAML``/``pyyaml`` and ``torch-npu``/``torch_npu`` match."""
    return re.sub(r"[-_.]+", "-", str(name or "").strip()).lower()


def load(path=None):
    path = Path(path) if path else DEFAULT_PATH
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if raw.get("schema_version") != 1:
        raise DistributionError(f"{path.name}: unsupported schema_version")
    table = {}
    for dep_id, entry in (raw.get("distributions") or {}).items():
        if not isinstance(entry, dict):
            raise DistributionError(f"{path.name}:{dep_id}: entry must be a mapping")
        modules = entry.get("import_modules") or []
        if not isinstance(modules, list) or not all(isinstance(m, str) for m in modules):
            raise DistributionError(f"{path.name}:{dep_id}: import_modules must be a list")
        table[dep_id] = {
            "package_name": entry.get("package_name"),
            "import_modules": list(modules),
            "pypi_same_name": entry.get("pypi_same_name"),
            "substitutable": bool(entry.get("substitutable", False)),
            "reason": (entry.get("reason") or "").strip(),
        }
    return table


def package_for(table, dep_id):
    """The distribution to ask pip for, or ``None`` when only a checkout will do."""
    entry = table.get(dep_id) or {}
    return entry.get("package_name")


def modules_for(table, dep_id):
    entry = table.get(dep_id) or {}
    return tuple(entry.get("import_modules") or ())


def declares_mapping(table, dep_id):
    """True when the table names a distribution *and* the module(s) it provides.

    ``False`` means "no PyPI distribution": the dependency is installed from its
    pinned checkout (or is host state), and a version read from metadata would be
    measuring something else.
    """
    entry = table.get(dep_id) or {}
    return bool(entry.get("package_name")) and bool(entry.get("import_modules"))


def substitution_hazard(table, dep_id):
    """A one-line warning when PyPI has a lookalike that must not be used.

    Returns ``None`` when the name is safe (a real PyPI dependency, or no lookalike
    exists at all).
    """
    entry = table.get(dep_id) or {}
    lookalike = entry.get("pypi_same_name")
    if not lookalike or entry.get("substitutable"):
        return None
    return (f"{dep_id}: PyPI '{lookalike}' is a different project and must not be "
            f"substituted ({entry.get('reason') or 'pinned checkout required'})")


# ------------------------------------------------------------------- versions --
def installed_version(distribution):
    """``importlib.metadata.version(distribution)``, or ``None`` when not installed.

    Deliberately tolerant: a broken metadata directory raises ``ValueError`` or
    ``OSError`` on some hosts, and "cannot read" is reported as absent metadata, never
    as a version.
    """
    if not distribution:
        return None
    try:
        return importlib_metadata.version(str(distribution))
    except importlib_metadata.PackageNotFoundError:
        return None
    except (OSError, ValueError):
        return None


def resolve_origin(module):
    """Where ``module`` would be imported from, or ``None`` when it is not importable.

    ``find_spec`` does not execute the module, so this is safe for device runtimes.
    """
    try:
        spec = importlib_util.find_spec(module)
    except (ImportError, AttributeError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    return spec.origin


def module_origin(dep_id, module):
    """Where ``module`` was imported from, or ``None`` when it is not importable.

    ``dep_id`` is accepted for backward compatibility; the lookup is by module name.
    """
    return resolve_origin(module)


def _release_core(version):
    """The release part of a PEP 440 version: ``2.10.0+cpu`` -> ``2.10.0``."""
    return str(version).strip().split("+", 1)[0]


def version_matches(observed, version_kind="exact", declared=None, prefix=None,
                    contains_commit=None):
    """Compare an installed version with the declared one.  Returns ``(bool|None, reason)``.

    ``None`` means "not comparable" (no version observed, no declaration, or a
    ``git_suffix`` check missing its prefix/commit); a caller must report that as
    unverified, never as a pass.
    """
    if version_kind not in VERSION_KINDS:
        return None, f"unknown version_kind {version_kind!r}; choose from {list(VERSION_KINDS)}"
    observed = None if observed is None else str(observed).strip()
    if not observed:
        return None, "no installed version was observed"
    if version_kind == "git_suffix":
        if not prefix or not contains_commit:
            return None, ("a git_suffix version needs version_prefix and "
                          "version_contains_commit")
        if not observed.startswith(str(prefix)):
            return False, (f"installed version {observed!r} does not start with "
                           f"{prefix!r}")
        if str(contains_commit) not in observed:
            return False, (f"installed version {observed!r} does not contain the commit "
                           f"{contains_commit!r}")
        return True, (f"installed version {observed!r} starts with {prefix!r} and contains "
                      f"{contains_commit!r}")
    if version_kind == "scm":
        # setuptools_scm: `0.1.dev12+g0f63cfa` / `0.0.0+g0f63cfa.d20260101`.  Only the
        # commit substring is provable, and only when the manifest declares which commit
        # the build is supposed to come from.
        if not contains_commit:
            return None, ("an scm version needs version_contains_commit to prove which "
                          "commit it was built from")
        if str(contains_commit) in observed or f"g{contains_commit}" in observed:
            return True, f"installed version {observed!r} names commit {contains_commit!r}"
        return False, (f"installed version {observed!r} does not name the pinned commit "
                       f"{contains_commit!r}")
    declared = None if declared is None else str(declared).strip()
    if not declared:
        return None, "no declared version to compare"
    if observed == declared or _release_core(observed) == _release_core(declared):
        return True, f"installed {observed!r} == declared {declared!r}"
    return False, f"installed {observed!r} != declared {declared!r}"


def check_distribution(table, dep_id, version=None, version_kind="exact", prefix=None,
                       contains_commit=None, observed=None, metadata=None, commit=None):
    """Does the installed distribution satisfy the declaration?  Pure, never imports.

    ``version`` is the declared version (the checkout's ``VERSION``, a ``==`` pin, or
    the expected ``prefix+commit`` for a dynamic build); ``observed`` lets a caller
    pass a version it already read, and ``metadata`` is an injectable
    ``name -> version|None`` reader (defaults to :func:`installed_version`).  ``commit``
    is the manifest pin, used to verify an ``scm`` version when the declaration does not
    repeat the short commit itself.

    Returns ``{dependency, distribution, modules, module_differs, version_kind,
    declared, observed, status, reason}`` with ``status`` in PASS/WARNING/FAIL/SKIP:

    * SKIP -- no PyPI distribution declared (checkout install), so metadata cannot speak;
    * WARNING -- the distribution is not installed, or there is no version to compare;
    * PASS / FAIL -- the comparison decided.
    """
    entry = table.get(dep_id) or {}
    distribution = entry.get("package_name")
    modules = list(entry.get("import_modules") or ())
    reader = metadata or installed_version
    record = {
        "dependency": dep_id,
        "distribution": distribution,
        "modules": modules,
        "module_differs": bool(distribution) and modules
                          and normalise(distribution) not in {normalise(m) for m in modules},
        "version_kind": version_kind or "exact",
        "declared": version,
        "observed": None,
        "status": SKIP,
        "reason": "",
    }
    if not distribution:
        record["reason"] = ("no PyPI distribution declared: this dependency comes from its "
                            "pinned checkout, so importlib.metadata has nothing to verify")
        return record
    observed = observed if observed is not None else reader(distribution)
    record["observed"] = observed
    if observed is None:
        record["status"] = WARNING
        record["reason"] = f"distribution {distribution!r} is not installed in this interpreter"
        return record
    if record["version_kind"] == "scm" and not contains_commit and commit:
        # setuptools_scm names the commit it was built from; the manifest already pins it,
        # so the short object id is the one verifiable fact without repeating it.
        contains_commit = str(commit).strip()[:7]
    matched, reason = version_matches(observed, record["version_kind"], declared=version,
                                      prefix=prefix, contains_commit=contains_commit)
    if matched is None:
        record["status"] = WARNING
        record["reason"] = reason
        return record
    record["status"] = PASS if matched else FAIL
    record["reason"] = reason
    return record


# -------------------------------------------------------------------- origins --
def check_module_origin(table, dep_id, checkout=None, environment_root=None, origins=None):
    """Verify the imported modules resolve inside the expected checkout/environment.

    ``checkout`` is the pinned source directory and ``environment_root`` the
    interpreter/venv the dependency is declared in; either alone is enough.  Both are
    the *declared* locations, so a module that resolves somewhere else is exactly the
    signal that a similarly named PyPI package won the import race.

    ``origins`` is an injectable ``module -> origin`` mapping so the check is pure in a
    test (the doctor passes the origins its subprocess probe observed).  Returns
    ``{"ok", "modules", "outside", "roots", "reasons"}``.
    """
    entry = table.get(dep_id) or {}
    modules = list(entry.get("import_modules") or [])
    roots = []
    for root in (checkout, environment_root):
        if root:
            roots.append(Path(root).resolve())
    result = {"ok": True, "modules": {}, "outside": [], "roots": [str(r) for r in roots],
              "reasons": []}
    for module in modules:
        origin = origins.get(module) if origins is not None else resolve_origin(module)
        result["modules"][module] = origin
        if origin is None:
            result["ok"] = False
            result["outside"].append(module)
            result["reasons"].append(f"{module}: not importable")
            continue
        if not roots:
            continue
        resolved = Path(origin).resolve()
        inside = any(_is_relative_to(resolved, root) for root in roots)
        if not inside:
            result["ok"] = False
            result["outside"].append(module)
            result["reasons"].append(
                f"{module}: resolves to {resolved}, outside {[str(r) for r in roots]}")
    return result


def _is_relative_to(path, root):
    try:
        return path.is_relative_to(root)
    except AttributeError:  # Python < 3.9
        return str(path).startswith(str(root))


def resolve(table, dep_id):
    """Everything an installer needs for one dependency."""
    entry = table.get(dep_id) or {}
    return {
        "dependency": dep_id,
        "package_name": entry.get("package_name"),
        "import_modules": list(entry.get("import_modules") or ()),
        "module_differs": declares_mapping(table, dep_id)
                          and normalise(entry.get("package_name"))
                          not in {normalise(m) for m in entry.get("import_modules") or ()},
        "declares_mapping": declares_mapping(table, dep_id),
        "substitutable": bool(entry.get("substitutable")),
        "hazard": substitution_hazard(table, dep_id),
        "reason": entry.get("reason"),
    }
