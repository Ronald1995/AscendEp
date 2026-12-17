"""Resolve an operator to the interpreter that must run it.

The dependency catalog says *what* an operator needs; ``dependencies/environments/map.yaml``
says *where* it runs (schema_version 2).  This module is the one place that turns the two
into an executable decision, so the planner, the doctor and the runner cannot disagree:

    operator_id -> environment -> env_root/<environment>/bin/python

Rules:

* an isolated environment that has no interpreter yet is *not* silently replaced by the
  current process: ``resolve()`` reports ``present: false`` and the caller decides (a run
  refuses, ``--install`` creates it).  Falling back to ``sys.executable`` would make a
  benchmark run look isolated while it is not;
* ``base`` and any non-isolated environment run in the invoking interpreter;
* the closure (which dependency family is installed into the venv) is reported next to the
  environment, because "which interpreter" and "which packages" are different questions;
* the environment root is ``ascend_ep/third_party/packages/envs`` by default and
  ``$EP_ENV_ROOT`` when set, so an offline host can carry the environments with the cache.
"""
import os
import sys
from pathlib import Path

from common import registry

ROOT = Path(__file__).resolve().parents[1]                 # ascend_ep/ep/04_scripts
PACKAGE = ROOT.parent.parent                               # ascend_ep
DEFAULT_ENV_ROOT = PACKAGE / "third_party" / "packages" / "envs"


def env_root(explicit=None):
    """Where the operator environments live.

    ``--root`` / ``$EP_ENV_ROOT`` win; otherwise ``third_party/packages/envs`` (so the
    environments travel with the offline cache).  A host that already has the legacy
    ``.envs`` directory keeps it until the new location exists, so the rename does not
    silently orphan every created environment.
    """
    if explicit or os.environ.get("EP_ENV_ROOT"):
        return Path(explicit or os.environ["EP_ENV_ROOT"]).expanduser()
    legacy = ROOT / ".envs"
    if legacy.is_dir() and not DEFAULT_ENV_ROOT.is_dir():
        return legacy
    return DEFAULT_ENV_ROOT


def venv_python(path):
    """``<venv>/bin/python`` or ``<venv>/Scripts/python.exe``, whichever exists."""
    path = Path(path)
    for candidate in (path / "bin" / "python", path / "bin" / "python3",
                      path / "Scripts" / "python.exe"):
        if candidate.exists():
            return candidate
    return None


def venv_site_packages(path):
    """Existing ``site-packages`` directories inside ``path``, in deterministic order."""
    if not path:
        return []
    root = Path(path)
    candidates = []
    for lib_dir in (root / "lib", root / "lib64"):
        if lib_dir.is_dir():
            for match in sorted(lib_dir.glob("python*/site-packages")):
                if match.is_dir():
                    candidates.append(str(match))
    win_site = root / "Lib" / "site-packages"
    if win_site.is_dir():
        candidates.append(str(win_site))
    seen, ordered = set(), []
    for item in candidates:
        resolved = str(Path(item).resolve())
        if resolved not in seen:
            seen.add(resolved)
            ordered.append(item)
    return ordered


def resolve(operator_id, root=None):
    """Everything the caller needs to know about where ``operator_id`` runs.

    ``status`` is ``base`` (runs here), ``ready`` (its venv exists), ``missing`` (its venv
    was declared but never created) or ``unmapped`` (no environment assignment at all).
    """
    default, assigned = registry.environment_assignments()
    closures = registry.environment_closures()
    declared = registry.environments()
    name = assigned.get(operator_id) or default
    entry = registry.declared_environment(name, declared)
    record = {
        "operator": operator_id,
        "environment": name,
        "closure": closures.get(operator_id) or name,
        "implicit": bool((entry or {}).get("implicit")),
        "isolated": bool((entry or {}).get("isolated")) and name != "base",
        "python_requirement": (entry or {}).get("python"),
        "runtime": (entry or {}).get("runtime") or {},
        "path": None,
        "interpreter": None,
        "present": False,
        "status": "unmapped",
    }
    if entry is None:
        return record
    if not record["isolated"]:
        record.update(status="base", interpreter=sys.executable, present=True)
        return record
    path = env_root(root) / name
    interpreter = venv_python(path)
    record.update(path=str(path), interpreter=str(interpreter) if interpreter else None,
                  present=bool(interpreter),
                  status="ready" if interpreter else "missing")
    return record


def interpreter(operator_id, root=None, default=None):
    """The interpreter that must run ``operator_id``.

    ``default`` is returned only for an environment that is not isolated; an isolated
    environment with no venv yields ``None`` so the caller can refuse instead of pretending.
    """
    record = resolve(operator_id, root)
    if record["status"] == "base":
        return record["interpreter"] or default or sys.executable
    return record["interpreter"] or default


def describe(operator_ids=None):
    """A report-ready list of ``(operator, environment, closure, interpreter, status)``."""
    operator_ids = operator_ids or sorted(registry.registry())
    return [resolve(operator_id) for operator_id in operator_ids]
