"""Turn the dependency manifest into an executable installation plan.

The manifest is the single source of truth. This module reads it and answers one
question: *for this profile, on this machine, what exactly must be fetched, built,
installed and verified?* It never downloads, builds or installs anything itself --
``scripts/install_deps.sh`` executes the plan -- which is what makes the plan reviewable
(dry run), testable (offline unit tests) and safe (the shell has no URLs or pins of its
own).

```sh
python scripts/dependency_plan.py --profile all                 # human summary
python scripts/dependency_plan.py --profile all --json          # the plan
python scripts/dependency_plan.py --profile all --script        # the bash to execute
python scripts/dependency_plan.py --profile all --offline \
    --source-cache /data/ep-sources --wheelhouse /data/ep-wheels
```

Plan rules:

* a dependency is selected when its category is in the profile;
* every step of an isolated environment runs with that environment's interpreter, so
  two packages that install the same module name never share a site-packages directory;
* there is **one** source cache: ``ascend_ep/third_party`` (the manifest's
  ``source_catalog.root``), the same directory ``fetch_third_party.py`` populates.
  ``--source-cache`` / ``$EP_SOURCE_CACHE`` override it, and this module is the only
  place that decides what the default is;
* ``offline`` forbids fetch steps: a source cache without the pinned checkout is a
  blocker with the dependency id and the expected commit, not a reason to clone;
* a commit pin is compared as the full 40-hex object id ``git rev-parse HEAD`` prints.  A
  ``release_tag`` pin is resolved inside the checkout first (``refs/tags/<tag>^{commit}``)
  and then compared, so an existing-but-wrong checkout can never pass;
* a dependency that resolves its pin from the installed CANN release (SHMEM) is gated on
  that mapping: an unmapped or null CANN release is *blocked* here, never resolved to the
  newest release tag;
* ``check_only`` keeps only the verify steps;
* a host-provided dependency is never a step: it becomes a blocker with its manual step;
* a source dependency is only installable when the manifest pins it. An unpinned entry is
  reported as a blocker, never resolved to a branch head.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.registry import ROOT                       # noqa: E402
from scripts import doctor                             # noqa: E402
from scripts import source_catalog                     # noqa: E402

MANIFEST = ROOT / "dependencies" / "manifest.yaml"
PYTHON = "python"
FULL_SHA = re.compile(r"^[0-9a-f]{40}$")

#: Blockers that mean the catalog itself is unusable for this machine (an entry the profile
#: needs that is marked not installable).  A missing wheel source or an unprepared offline
#: cache is *advisory*: it is printed with the exact manual step, the rest of the plan still
#: runs, and the doctor's verdict decides.  Only these make the planner exit non-zero.
ACTIONABLE_BLOCKERS = ("not-installable",)


class PlanError(ValueError):
    """A plan that cannot be built from the catalog."""


def load(root=None):
    root = Path(root or ROOT)
    data = doctor.load_manifest(Path(root) / "dependencies" / "manifest.yaml")
    environments = doctor.load_environments(root)
    return data, environments


def default_source_cache(manifest=None):
    """The one default checkout directory: ``ascend_ep/third_party``."""
    return source_catalog.default_source_cache(manifest)


def resolve_source_cache(explicit=None, manifest=None):
    """``--source-cache`` -> ``$EP_SOURCE_CACHE`` -> ``ascend_ep/third_party``."""
    return source_catalog.resolve_source_cache(explicit, manifest)


def selected_entries(data, profile, environments, only_environments=None):
    """Entries of the profile, grouped by environment in installation order."""
    if profile not in doctor.PROFILES:
        raise PlanError(f"unknown profile {profile!r}; choose from {sorted(doctor.PROFILES)}")
    categories = set(doctor.PROFILES[profile])
    entries = [entry for entry in data["dependencies"] if entry["category"] in categories]
    if only_environments:
        unknown = set(only_environments) - set(environments)
        if unknown:
            raise PlanError(f"unknown environment(s) {sorted(unknown)}")
        entries = [entry for entry in entries if entry["environment"] in only_environments]
    grouped = defaultdict(list)
    for entry in entries:
        grouped[entry["environment"]].append(entry)
    order = ["base"] + sorted(name for name in grouped if name != "base")
    return [(name, grouped[name]) for name in order if grouped[name]]


def _interpreter(environment, environments):
    """The interpreter a step runs with: base uses the current venv, isolated ones a copy."""
    if environment == "base" or not environments.get(environment, {}).get("isolated"):
        return PYTHON
    return f"$EP_ENV_ROOT/{environment}/bin/python"


#: Where ordinary Python packages come from when the plan has to use the network.
#: The A5 host reaches TUNA but not pypi.org or github, so TUNA is the default and
#: `--index-url` / `$EP_PIP_INDEX_URL` is the only override.  A wheelhouse keeps
#: precedence over this (offline install, `--no-index`).
DEFAULT_INDEX_URL = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"


def _pip_step(entry, environment, options, environments):
    spec = entry["install_spec"]
    python = _interpreter(environment, environments)
    packages = " ".join(spec.get("packages") or ())
    requirements = spec.get("requirements")
    wheel_source = spec.get("wheel_source") or {}
    flags = []
    if options["wheelhouse"]:
        flags += ["--no-index", f"--find-links {options['wheelhouse']}"]
    elif wheel_source.get("required") and wheel_source.get("env_var"):
        flags += ["--extra-index-url", f"\"${wheel_source['env_var']}\""]
    elif not options.get("offline"):
        # Mirror-first: name the index explicitly instead of relying on whatever
        # pip.conf the host inherited (this container's default is an unreachable
        # aliyun mirror, which fails with "no matching distribution").
        index_url = options.get("index_url") or DEFAULT_INDEX_URL
        flags += ["--index-url", f"\"{index_url}\""]
    index = " ".join(flags)
    if requirements:
        # The catalog writes requirement files relative to `dependencies/` (its own
        # directory), while the generated script runs from the SCRIPTS root.
        requirement_path = Path(requirements)
        if not requirement_path.is_absolute():
            requirement_path = Path("dependencies") / requirement_path
        target = f"-r {requirement_path.as_posix()}"
    else:
        target = packages
    command = f"{python} -m pip install {index} {target}".replace("  ", " ").strip()
    steps = [{"kind": "pip", "dependency": entry["id"], "environment": environment,
              "command": command, "requires_wheelhouse": bool(wheel_source.get("required")),
              "wheel_source": wheel_source,
              "key": (environment, requirements or packages,
                      tuple(spec.get("packages") or ()))}]
    return steps


# ---------------------------------------------------------------------------
# Pins: what commit a source dependency must end at, and how it is proven
# ---------------------------------------------------------------------------
def cann_version():
    """The installed CANN release, read the same way the doctor reads it."""
    try:
        return doctor._cann_installation()[1]
    except (OSError, ValueError):  # pragma: no cover - the doctor never raises in practice
        return None


def _match_cann(by_cann, cann):
    """Find the key of ``by_cann`` that names ``cann`` (exact, then numeric)."""
    if cann is None:
        return None
    for key in by_cann:
        if str(key).strip() == str(cann).strip():
            return key
    wanted = doctor.numeric_version(cann)
    if wanted is None:
        return None
    for key in by_cann:
        if doctor.numeric_version(key) == wanted:
            return key
    return None


def resolve_cann_tag(entry, data, cann=None):
    """Map the installed CANN release to the release tag the manifest documents for it.

    ``status`` is one of:

    ``ok``            a documented tag, and the commit the manifest records for it;
    ``cann-unknown``  CANN is not installed / not detectable here;
    ``cann-unmapped`` the installed CANN is not in ``by_cann`` -- an explicit decision is
                      needed, so this is a blocker, not a fallback;
    ``blocked``       ``by_cann`` maps this CANN release to ``null``: the manifest says
                      there is no supported release, so never resolve to the newest tag;
    ``incomplete``    the mapped tag has no recorded commit.

    The mapping is named by the entry (``cann_tag_source: shmem_compatibility``), so the
    planner has no SHMEM-specific branch in it.
    """
    block_name = entry.get("cann_tag_source")
    if not block_name:
        return {"status": "not-mapped", "tag": None, "commit": None}
    block = data.get(block_name) or {}
    tags = block.get("tags") or {}
    by_cann = block.get("by_cann") or {}
    observed = cann if cann is not None else cann_version()
    if not observed:
        return {"status": "cann-unknown", "cann": None, "tag": None, "commit": None,
                "reason": (f"{entry['id']}: the installed CANN release is unknown, so the "
                           f"{block_name} mapping cannot choose a release tag; install or "
                           f"source the CANN toolkit first")}
    key = _match_cann(by_cann, observed)
    if key is None:
        documented = ", ".join(str(item) for item in by_cann)
        return {"status": "cann-unmapped", "cann": str(observed), "tag": None, "commit": None,
                "reason": (f"{entry['id']}: CANN {observed} is not in {block_name}.by_cann "
                           f"(documented: {documented}); record the pairing with upstream "
                           f"evidence before installing, do not assume the newest tag")}
    tag = by_cann[key]
    if tag is None:
        return {"status": "blocked", "cann": str(key), "tag": None, "commit": None,
                "reason": (f"{entry['id']}: CANN {key} maps to no release tag in "
                           f"{block_name}.by_cann -- no released {entry['id']} version is "
                           f"documented for CANN {key}")}
    meta = tags.get(tag) or {}
    commit = meta.get("commit")
    if not commit or not FULL_SHA.match(str(commit)):
        return {"status": "incomplete", "cann": str(key), "tag": tag, "commit": commit,
                "reason": (f"{entry['id']}: {block_name}.tags.{tag} records no full 40-hex "
                           f"commit, so the tag cannot be verified")}
    return {"status": "ok", "cann": str(key), "tag": tag, "commit": commit,
            "cann_min": meta.get("cann_min"), "evidence": meta.get("evidence")}


def expected_commit(entry):
    """The commit the manifest records for a source dependency, or ``None``.

    A ``commit`` pin names it; a ``release_tag`` pin carries the resolved commit in
    ``install_spec.source.pin.commit`` (written down when the tag was resolved) or, failing
    that, in the entry's ``commit``.
    """
    pin = (entry.get("install_spec", {}).get("source") or {}).get("pin") or {}
    if pin.get("kind") == "commit":
        return pin.get("value")
    if pin.get("kind") == "release_tag":
        return pin.get("commit") or entry.get("commit")
    return None


def _git(path, *args, timeout=30):
    import subprocess

    try:
        result = subprocess.run(["git", "-C", str(path), *args], capture_output=True,
                                text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def verify_checkout(entry, cache, pin=None):
    """Prove one checkout is at the pinned commit.  No network, no mutation.

    ``status``: ``ok``, ``in-repo``, ``unpinned``, ``invalid-pin`` (a short SHA or a tag
    with no recorded commit), ``missing``, ``not-a-repository``, ``tag-unresolved``,
    ``wrong-tag`` (the tag resolves to a different commit than the manifest records) or
    ``wrong-commit`` (HEAD is not the pinned commit).  Only ``ok``/``in-repo`` pass.
    """
    source = entry["install_spec"]["source"]
    pin = dict(pin or source.get("pin") or {})
    directory = source.get("directory")
    target = Path(cache) / directory
    record = {"dependency": entry["id"], "directory": directory, "path": str(target),
              "pin_kind": pin.get("kind"), "pin_value": pin.get("value"),
              "expected_commit": pin.get("commit") or expected_commit(entry)}
    kind = pin.get("kind")
    if kind == "in_repo":
        return {**record, "status": "in-repo",
                "reason": "in-repo source: it is present by construction, nothing to verify "
                          "in the cache"}
    if kind not in ("commit", "release_tag"):
        return {**record, "status": "unpinned",
                "reason": f"{entry['id']}: the manifest pins no revision for {directory}"}
    expected = record["expected_commit"]
    if not expected:
        return {**record, "status": "invalid-pin",
                "reason": (f"{entry['id']}: pin {pin.get('kind')} {pin.get('value')!r} has no "
                           f"recorded commit to compare against")}
    if not FULL_SHA.match(str(expected)):
        return {**record, "status": "invalid-pin",
                "reason": (f"{entry['id']}: {expected!r} is not a full 40-hex commit id; a "
                           f"short SHA is not a pin")}
    if not (target / ".git").exists():
        return {**record, "status": "missing",
                "reason": f"no checkout at {target}; the manifest pins {expected}"}
    head = _git(target, "rev-parse", "HEAD")
    if head is None:
        return {**record, "status": "not-a-repository",
                "reason": f"`git rev-parse HEAD` failed in {target}"}
    record["actual_commit"] = head
    if kind == "release_tag":
        tag = pin.get("value")
        resolved = _git(target, "rev-parse", "--verify", "--quiet",
                        f"refs/tags/{tag}^{{commit}}")
        record["tag"] = tag
        record["resolved_tag_commit"] = resolved
        if resolved is None:
            return {**record, "status": "tag-unresolved",
                    "reason": f"tag {tag} is not in {target}; the manifest records {expected}"}
        if resolved != expected:
            return {**record, "status": "wrong-tag",
                    "reason": (f"tag {tag} in {target} resolves to {resolved}, the manifest "
                               f"records {expected}")}
    if head != expected:
        return {**record, "status": "wrong-commit",
                "reason": f"{target} is at {head}, the manifest pins {expected}"}
    return {**record, "status": "ok", "reason": f"{target} is at {head}"}


def _effective_pin(entry, data):
    """The pin the plan enforces, plus how it was resolved.

    A dependency that names ``cann_tag_source`` resolves its release tag from the installed
    CANN release first; everything else uses the manifest pin unchanged.
    """
    pin = dict((entry["install_spec"].get("source") or {}).get("pin") or {})
    mapping = resolve_cann_tag(entry, data) if entry.get("cann_tag_source") else None
    if mapping and mapping["status"] == "ok":
        pin = {**pin, "value": mapping["tag"], "commit": mapping["commit"],
               "cann": mapping["cann"]}
    return pin, mapping


def _source_steps(entry, environment, options, environments, data):
    spec = entry["install_spec"]
    source = spec["source"]
    pin, mapping = _effective_pin(entry, data)
    directory = source["directory"]
    target = (str(ROOT) if pin.get("kind") == "in_repo"
              else f"{options['source_cache']}/{directory}")
    python = _interpreter(environment, environments)
    steps = []
    if pin.get("kind") == "commit":
        fetch = (f"fetch_git {entry['id']} {source['url']} {target} {pin['value']}")
    elif pin.get("kind") == "release_tag":
        fetch = (f"fetch_tag {entry['id']} {source['url']} {target} {pin['value']} "
                 f"{pin.get('commit') or expected_commit(entry) or ''}").strip()
    elif pin.get("kind") == "in_repo":
        fetch = None
    else:
        raise PlanError(f"{entry['id']}: source dependency without a pin")
    if fetch:
        step = {"kind": "fetch", "dependency": entry["id"], "environment": environment,
                "command": fetch, "offline": bool(options["offline"]),
                "url": source["url"], "target": target, "pin": pin}
        if mapping:
            step["cann_mapping"] = {key: mapping.get(key)
                                    for key in ("status", "cann", "tag", "commit", "reason")}
        steps.append(step)
    for subdirectory in spec.get("subdirectories") or ():
        steps.append({"kind": "check_path", "dependency": entry["id"],
                      "environment": environment,
                      "command": f"require_path {entry['id']} {target}/{subdirectory}",
                      "path": f"{target}/{subdirectory}"})
    build_env = entry.get("build_env") or {}
    for command in spec.get("steps") or ():
        raw = command["run"]
        if raw.startswith(("pip ", "pip3 ")):
            raw = f"{python} -m {raw}"
        if build_env:
            # A source build may need to be told which SoC it targets; the value belongs to
            # the catalog entry, not to each operator's environment.
            assignments = " ".join(f"{key}={value}" for key, value in sorted(build_env.items()))
            raw = f"env {assignments} {raw}"
        steps.append({"kind": "install", "dependency": entry["id"],
                      "environment": environment,
                      "command": f"run_in {target} {raw}",
                      "raw": command["run"], "target": target})
    return steps


def _verify_steps(entry, environment, options, environments):
    python = _interpreter(environment, environments)
    steps = []
    for command in entry["install_spec"].get("verify") or ():
        if command.strip().startswith("python "):
            command = command.replace("python ", f"{python} ", 1)
        steps.append({"kind": "verify", "dependency": entry["id"],
                      "environment": environment, "command": f"verify {entry['id']} {command}",
                      "raw": command})
    return steps


def build_plan(profile, options, root=None):
    """The full, ordered plan for one profile."""
    data, environments = load(root)
    source_cache = resolve_source_cache(options.get("source_cache"), data)
    # Every step below must name the *resolved* cache: `--source-cache`, then
    # $EP_SOURCE_CACHE, then the repository's third_party/.  Passing the raw option on
    # would emit `None/<directory>` when the caller relied on the default.
    options = {**options, "source_cache": source_cache}
    plan = {"schema_version": 1, "profile": profile,
            "mode": "offline" if options["offline"] else "online",
            "check_only": bool(options["check_only"]),
            "source_cache": source_cache, "wheelhouse": options["wheelhouse"],
            "index_url": options.get("index_url") or DEFAULT_INDEX_URL,
            "cann": cann_version(),
            "environments": {name: {"isolated": bool(entry.get("isolated")),
                                    "inherits": entry.get("inherits"),
                                    "requirements": entry.get("requirements") or []}
                             for name, entry in environments.items()},
            "steps": [], "blocked": [], "skipped": [], "verify_only": []}
    seen_pip = set()
    for environment, entries in selected_entries(data, profile, environments,
                                                 options["environments"]):
        if environments.get(environment, {}).get("isolated") and not options["check_only"]:
            plan["steps"].append({
                "kind": "environment", "dependency": None, "environment": environment,
                "command": f"make_env {environment} "
                           f"{environments[environment].get('inherits') or 'base'}",
                "requirements": environments[environment].get("requirements") or [],
            })
        for entry in sorted(entries, key=lambda item: item["id"]):
            spec = entry["install_spec"]
            mode = spec["mode"]
            if mode in ("manual", "none"):
                if mode == "none" and (entry["ownership"] in ("vendored", "in_repo")
                                       or entry.get("provisioned_by")):
                    # Nothing to install: the source is here, it only has to be verified.
                    plan["verify_only"].append({
                        "dependency": entry["id"], "environment": environment,
                        "ownership": entry["ownership"],
                        "provisioned_by": entry.get("provisioned_by"),
                        "reason": (entry.get("install_reason")
                                   or ("provisioned by the %s" % entry["provisioned_by"]
                                       if entry.get("provisioned_by")
                                       else "already present in this repository")),
                    })
                    plan["steps"].extend(
                        _verify_steps(entry, environment, options, environments))
                else:
                    plan["blocked"].append(blocker(entry, "manual"))
                continue
            if not entry.get("installable"):
                plan["blocked"].append(blocker(entry, "not-installable"))
                continue
            if mode == "system":
                plan["blocked"].append(blocker(entry, "system"))
                continue
            if mode == "pip":
                wheel_source = spec.get("wheel_source") or {}
                offline_ok = bool(options["wheelhouse"]) or not wheel_source.get("required")
                if options["offline"] and not offline_ok:
                    plan["blocked"].append(blocker(entry, "wheelhouse"))
                    continue
                if wheel_source.get("required") and not (
                        options["wheelhouse"] or os.environ.get(
                            wheel_source.get("env_var") or "")):
                    plan["blocked"].append(blocker(entry, "wheel_source"))
                    continue
                steps = _pip_step(entry, environment, options, environments)
                if steps and steps[0]["key"] in seen_pip:
                    # One `pip install -r` per requirements file and environment; the
                    # per-dependency verify steps still run.
                    steps = []
                else:
                    seen_pip.update(step["key"] for step in steps)
            elif mode == "source":
                pin, mapping = _effective_pin(entry, data)
                if mapping is not None and mapping["status"] != "ok":
                    # SHMEM and friends: the CANN release decides which tag is legal, and
                    # an unmapped/null/unknown release is a blocker -- never the newest tag.
                    plan["blocked"].append(source_blocker(
                        entry, f"cann-{mapping['status']}", mapping.get("reason"),
                        expected=(mapping.get("commit") or expected_commit(entry)),
                        directory=spec["source"].get("directory"), cann=mapping.get("cann"),
                        tag=mapping.get("tag")))
                    continue
                if mapping is not None:
                    entry = {**entry,
                             "install_spec": {**spec,
                                              "source": {**spec["source"], "pin": pin}}}
                    spec = entry["install_spec"]
                if options["offline"]:
                    # The cache is inspected here, at plan time: "the directory is missing"
                    # is not an answer, the operator needs the id and the commit it wanted.
                    state = verify_checkout(entry, source_cache, pin)
                    if state["status"] not in ("ok", "in-repo"):
                        plan["blocked"].append(source_blocker(
                            entry, f"checkout-{state['status']}", state["reason"],
                            expected=state.get("expected_commit"),
                            actual=state.get("actual_commit"),
                            directory=state.get("directory")))
                    plan["steps"].extend(_offline_source_steps(
                        entry, environment, options, environments, pin, state))
                    continue
                steps = _source_steps(entry, environment, options, environments, data)
            else:  # pragma: no cover - validated by the catalog
                raise PlanError(f"{entry['id']}: unsupported install mode {mode!r}")
            if not options["check_only"]:
                plan["steps"].extend(steps)
            plan["steps"].extend(_verify_steps(entry, environment, options, environments))
    plan["counts"] = {
        "dependencies": len(plan["steps"]),
        "fetch": sum(1 for step in plan["steps"] if step["kind"] == "fetch"),
        "install": sum(1 for step in plan["steps"] if step["kind"] in ("pip", "install")),
        "verify": sum(1 for step in plan["steps"] if step["kind"] == "verify"),
        "blocked": len(plan["blocked"]),
        "verify_only": len(plan["verify_only"]),
    }
    return plan


def _offline_source_steps(entry, environment, options, environments, pin=None, state=None):
    """Offline: the checkout must already be in the source cache at the pinned commit.

    The verification step is always emitted so the shell re-proves the pin at execution
    time.  The install steps are only emitted when the cache *already* verifies: a wrong
    checkout must not be installed merely because a later step still runs.
    """
    source = entry["install_spec"]["source"]
    pin = dict(pin or source.get("pin") or {})
    state = state or {"status": "unchecked"}
    target = (str(ROOT) if pin.get("kind") == "in_repo"
              else f"{options['source_cache']}/{source['directory']}")
    steps = []
    expected = pin.get("commit") or expected_commit(entry)
    if pin.get("kind") == "commit":
        steps.append({"kind": "verify_cache", "dependency": entry["id"],
                      "environment": environment,
                      "command": f"require_checkout {entry['id']} {target} "
                                 f"{pin.get('value') or ''}".strip(),
                      "target": target, "pin": pin})
    elif pin.get("kind") == "release_tag":
        steps.append({"kind": "verify_cache", "dependency": entry["id"],
                      "environment": environment,
                      "command": f"require_tag {entry['id']} {target} {pin.get('value')} "
                                 f"{expected or ''}".strip(),
                      "target": target, "pin": pin})
    # An in-repo build (l0-native-bridges) needs no cache: its source is in the tree.
    if state.get("status") not in ("ok", "in-repo", "unchecked"):
        # Blocked: the verify step above is the only thing that should run.
        return steps
    python = _interpreter(environment, environments)
    build_env = entry.get("build_env") or {}
    for command in entry["install_spec"].get("steps") or ():
        raw = command["run"]
        if raw.startswith(("pip ", "pip3 ")):
            raw = f"{python} -m {raw}"
        if build_env:
            assignments = " ".join(f"{key}={value}" for key, value in sorted(build_env.items()))
            raw = f"env {assignments} {raw}"
        steps.append({"kind": "install", "dependency": entry["id"],
                      "environment": environment,
                      "command": f"run_in {target} {raw}",
                      "raw": command["run"], "target": target})
    steps.extend(_verify_steps(entry, environment, options, environments))
    return steps


def blocker(entry, reason):
    """One dependency the plan cannot install here, with the exact reason."""
    spec = entry["install_spec"]
    reasons = {
        "manual": "the dependency is provided by the deployment, not by this repository",
        "in-repo": "the dependency is already in this repository; verify it, do not install it",
        "not-installable": "the catalog marks this dependency as not installable here",
        "system": "installing it needs root (system package); run the command yourself",
        "wheelhouse": "offline install needs a wheelhouse for this wheel",
        "wheel_source": "the wheel is not on PyPI: set the index variable or pass --wheelhouse",
    }
    detail = {
        "dependency": entry["id"],
        "environment": entry["environment"],
        "kind": entry["kind"],
        "ownership": entry["ownership"],
        "reason": entry.get("install_reason") or reasons.get(reason, reason),
        "cause": reason,
        "manual_step": entry.get("manual_step") or spec.get("manual"),
    }
    if reason == "wheel_source" and not detail["manual_step"]:
        variable = (spec.get("wheel_source") or {}).get("env_var") or "EP_ASCEND_WHEEL_INDEX"
        detail["manual_step"] = (
            f"Pass --wheelhouse <directory with the Ascend wheels>, or export {variable} "
            f"pointing at the index that serves {entry['id']} for this CANN/torch triple.")
    if reason == "wheelhouse" and not detail["manual_step"]:
        detail["manual_step"] = (
            "An offline install can only use a local wheelhouse: pass --wheelhouse with the "
            "Ascend wheels, or run once with --allow-network and the index variable set.")
    if reason == "system" and spec.get("system"):
        detail["system"] = spec["system"]
    if reason == "wheel_source":
        detail["wheel_source"] = spec.get("wheel_source")
    return detail


def source_blocker(entry, cause, reason, expected=None, actual=None, directory=None,
                   cann=None, tag=None):
    """A source dependency the plan cannot schedule, with the pin that is missing.

    The point of the extra fields is that "directory missing" is not an answer: the
    operator needs the dependency id, the commit that was expected, the commit that was
    found and the CANN release that decided the tag.
    """
    detail = blocker(entry, cause)
    detail.update({"cause": cause, "reason": reason or cause})
    if expected:
        detail["expected_commit"] = expected
    if actual:
        detail["actual_commit"] = actual
    if directory:
        detail["directory"] = directory
    if cann:
        detail["cann"] = cann
    if tag:
        detail["tag"] = tag
    return detail


# ------------------------------------------------------------------ rendering --
#: pip requirement files the container already satisfies.  An operator venv created with
#: --system-site-packages inherits them, so reinstalling them per operator is duplication,
#: not isolation.
INHERITED_REQUIREMENTS = ("dependencies/python/base.txt", "dependencies/python/npu.txt")


def operator_closure(operator_id, root=None):
    """The dependency ids that name ``operator:<id>`` in their ``required_by``.

    An operator env installs its own closure, not the whole profile: a `closure: base`
    operator must not pull every base dependency into its venv.
    """
    data, _environments = load(root)
    wanted = f"operator:{operator_id}"
    identifiers = set()
    for entry in data.get("dependencies") or ():
        if wanted in (entry.get("required_by") or ()):
            identifiers.add(entry.get("id"))
    return identifiers


def restrict_plan(plan, identifiers):
    """Keep only the steps and blockers of ``identifiers`` (an operator's closure)."""
    keep = set(identifiers)
    steps = [step for step in plan["steps"] if step.get("dependency") in keep]
    blocked = [item for item in plan["blocked"] if item.get("dependency") in keep]
    return {**plan, "steps": steps, "blocked": blocked,
            "closure_dependencies": sorted(keep)}


def retarget_plan(plan, target):
    """Move a closure plan into the operator's own environment.

    ``target`` is a record from ``common.operator_environments.resolve()``.  The step
    commands keep their meaning; what changes is *where* they land -- the closure
    environment's interpreter becomes the operator environment's interpreter, and the pip
    steps that only reinstall the inherited base/npu stack are dropped because the venv
    already sees them through ``--system-site-packages``.
    """
    closure = target["closure"]
    environment = target["environment"]
    steps, dropped = [], []
    for step in plan["steps"]:
        if step.get("environment") != closure:
            steps.append(step)
            continue
        step = {**step, "environment": environment}
        if step.get("command"):
            step["command"] = step["command"].replace(
                f"$EP_ENV_ROOT/{closure}/bin/python",
                f"$EP_ENV_ROOT/{environment}/bin/python")
        if step.get("kind") == "pip" and any(
                requirement in step.get("command", "") for requirement in INHERITED_REQUIREMENTS):
            dropped.append(step)
            continue
        steps.append(step)
    inherited = dict(plan.get("environments") or {})
    out = {**plan, "steps": steps, "operator": target["operator"],
           "environment": environment, "closure": closure,
           "inherited_requirements": list(INHERITED_REQUIREMENTS),
           "environments": {**inherited,
                            environment: inherited.get(closure, {})}}
    if dropped:
        out["dropped_steps"] = [
            {"kind": step["kind"], "dependency": step.get("dependency"),
             "reason": "inherited through --system-site-packages"}
            for step in dropped]
    return out


def render_summary(plan):
    lines = [f"profile {plan['profile']} ({plan['mode']}"
             + (", check-only" if plan["check_only"] else "") + ")",
             f"source cache: {plan['source_cache']}",
             f"cann: {plan.get('cann') or '(not detected)'}",
             f"wheelhouse: {plan['wheelhouse'] or '(none)'}"]
    for step in plan["steps"]:
        prefix = step["kind"]
        environment = f" [{step['environment']}]" if step.get("environment") else ""
        lines.append(f"  {prefix:<12} {step.get('dependency') or step['environment'] or ''}"
                     f"{environment}: {step['command']}")
    if plan.get("verify_only"):
        lines.append("verify only (already in this repository):")
        for item in plan["verify_only"]:
            lines.append(f"  {item['dependency']}: {item['reason']}")
    if plan["blocked"]:
        lines.append("blocked:")
        for item in plan["blocked"]:
            step = f"; manual: {item['manual_step']}" if item.get("manual_step") else ""
            lines.append(f"  {item['dependency']}: {item['reason']}{step}")
    counts = plan["counts"]
    lines.append(f"plan: {counts['fetch']} fetch, {counts['install']} install, "
                 f"{counts['verify']} verify, {counts['blocked']} blocked")
    return "\n".join(lines)


def render_script(plan):
    """The bash the installer executes. Every step keeps its own exit code and log."""
    lines = ["#!/usr/bin/env bash",
             "# Generated by scripts/dependency_plan.py -- do not edit, edit the manifest.",
             "set -uo pipefail",
             "# Mirror-first: this host reaches TUNA but not pypi.org.  A wheelhouse still",
             "# wins, because those steps carry --no-index --find-links themselves.",
             "export PIP_DISABLE_PIP_VERSION_CHECK=1",
             f'export EP_PIP_INDEX_URL="${{EP_PIP_INDEX_URL:-{plan.get("index_url") or DEFAULT_INDEX_URL}}}"',
             'export PIP_INDEX_URL="$EP_PIP_INDEX_URL"',
             'EP_STEP_LOG="${EP_STEP_LOG:-$PWD/.install-steps.log}"',
             'printf "" >"$EP_STEP_LOG"',
             "",
             'run_in() { local dir="$1"; shift; ( cd "$dir" && "$@" ); }',
             "",
             'verify() { local what="$1"; shift; echo "verifying: $what"; "$@"; }',
             "",
             '# A pin is the full 40-hex object id and nothing else: a short sha is not a pin.',
             'is_full_sha() { case "$1" in *[!0-9a-f]*) return 1 ;; esac; [ "${#1}" -eq 40 ]; }',
             "",
             'require_path() { local what="$1" path="$2";'
             ' if [ ! -e "$path" ]; then'
             ' echo "BLOCKED: $what: $path is missing (the pinned checkout does not contain it)" >&2;'
             ' return 1; fi; }',
             "",
             'require_checkout() { local what="$1" dir="$2" want="$3";'
             ' if ! is_full_sha "$want"; then'
             ' echo "BLOCKED: $what: the pinned commit $want is not a full 40-hex object id" >&2;'
             ' return 1; fi;'
             ' if [ ! -d "$dir/.git" ]; then'
             ' echo "BLOCKED: $what: no checkout at $dir; the manifest pins $want, so run once'
             ' with the network (fetch_third_party.py --fetch) and copy the cache" >&2; return 1; fi;'
             ' local have; have="$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)";'
             ' if [ "$want" != "$have" ]; then'
             ' echo "BLOCKED: $what: checkout at $dir is $have, the manifest pins $want" >&2; return 1; fi;'
             ' echo "verified: $what at $have"; }',
             "",
             'require_tag() { local what="$1" dir="$2" tag="$3" want="${4:-}";'
             ' if [ ! -d "$dir/.git" ]; then'
             ' echo "BLOCKED: $what: no checkout at $dir; tag $tag is not there, so run once'
             ' with the network and copy the cache" >&2; return 1; fi;'
             ' local commit; commit="$(git -C "$dir" rev-parse "refs/tags/$tag^{commit}" 2>/dev/null || true)";'
             ' if [ -z "$commit" ]; then'
             ' echo "BLOCKED: $what: tag $tag is not in $dir, so the pin cannot be verified" >&2; return 1; fi;'
             ' if [ -n "$want" ] && [ "$want" != "$commit" ]; then'
             ' echo "BLOCKED: $what: tag $tag resolves to $commit, the manifest records $want" >&2; return 1; fi;'
             ' local have; have="$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)";'
             ' if [ "$commit" != "$have" ]; then'
             ' echo "BLOCKED: $what: tag $tag is $commit but the checkout is at $have" >&2; return 1; fi;'
             ' echo "verified: $what tag $tag resolves to $commit"; }',
             "",
             'fetch_git() { local what="$1" url="$2" dir="$3" commit="$4";'
             ' if ! is_full_sha "$commit"; then'
             ' echo "BLOCKED: $what: refusing to fetch a non-40-hex pin $commit" >&2; return 1; fi;'
             ' if [ -d "$dir/.git" ]; then'
             ' have="$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)";'
             ' if [ "$have" = "$commit" ]; then echo "cached: $what at $commit"; return 0; fi;'
             ' git -C "$dir" fetch --tags origin || return 1;'
             ' else mkdir -p "$(dirname "$dir")";'
             ' git clone --no-checkout "$url" "$dir" || return 1; fi;'
             ' git -C "$dir" checkout --quiet "$commit" || return 1;'
             ' have="$(git -C "$dir" rev-parse HEAD)";'
             ' if [ "$have" != "$commit" ]; then'
             ' echo "BLOCKED: $what: checked out $have, expected $commit" >&2; return 1; fi;'
             ' echo "fetched: $what at $have"; }',
             "",
             'fetch_tag() { local what="$1" url="$2" dir="$3" tag="$4" want="${5:-}";'
             ' if [ -d "$dir/.git" ]; then'
             ' have="$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)";'
             ' resolved="$(git -C "$dir" rev-parse "refs/tags/$tag^{commit}" 2>/dev/null || true)";'
             ' if [ -n "$resolved" ] && [ "$have" = "$resolved" ]'
             ' && { [ -z "$want" ] || [ "$want" = "$resolved" ]; }; then'
             ' echo "cached: $what tag $tag at $have"; return 0; fi;'
             ' git -C "$dir" fetch --tags origin || return 1;'
             ' else mkdir -p "$(dirname "$dir")";'
             ' git clone --no-checkout "$url" "$dir" || return 1; fi;'
             ' resolved="$(git -C "$dir" rev-parse "refs/tags/$tag^{commit}" 2>/dev/null || true)";'
             ' if [ -z "$resolved" ]; then'
             ' echo "BLOCKED: $what: tag $tag is not in the checkout" >&2; return 1; fi;'
             ' if [ -n "$want" ] && [ "$want" != "$resolved" ]; then'
             ' echo "BLOCKED: $what: tag $tag resolves to $resolved, the manifest records $want" >&2;'
             ' return 1; fi;'
             ' git -C "$dir" checkout --quiet "tags/$tag" || return 1;'
             ' have="$(git -C "$dir" rev-parse HEAD)";'
             ' if [ "$have" != "$resolved" ]; then'
             ' echo "BLOCKED: $what: checked out $have, tag $tag is $resolved" >&2; return 1; fi;'
             ' echo "fetched: $what tag $tag at $have"; }',
             "",
             'make_env() { local name="$1" base="$2";'
             ' local dir="$EP_ENV_ROOT/$name";'
             ' if [ ! -x "$dir/bin/python" ]; then'
             ' echo "creating environment $name from $base";'
             # One operator, one interpreter: the venv inherits the container's
             # torch/torch_npu/CANN stack, exactly like env_manager.create() does.
             ' "${EP_BASE_PYTHON:-python}" -m venv --system-site-packages "$dir" || return 1;'
             ' fi;'
             # Build tools are a precondition, not a creation artefact: an environment
             # created by an older installer is repaired here too.
             ' if ! "$dir/bin/python" -c "import setuptools, wheel, packaging, pybind11"'
             ' >/dev/null 2>&1; then'
             ' if [ -n "${EP_WHEELHOUSE:-}" ]; then'
             ' "$dir/bin/python" -m pip install -q --no-index --find-links "$EP_WHEELHOUSE"'
             ' -r dependencies/python/bootstrap.txt || return 1;'
             ' else'
             ' "$dir/bin/python" -m pip install -q --index-url "$EP_PIP_INDEX_URL"'
             ' -r dependencies/python/bootstrap.txt || return 1;'
             ' fi; fi;'
             ' echo "environment: $name at $dir"; }',
             "",
             'record() { printf "%s\\t%s\\t%s\\n" "$1" "$2" "$3" >>"$EP_STEP_LOG"; }',
             "",
             'step() { local what="$1"; shift;'
             ' echo "+ $what";'
             ' "$@"; local status=$?;'
             ' record "$what" "$status" "$*";'
             ' if [ "$status" -ne 0 ]; then echo "BLOCKED: $what (exit $status)" >&2; return $status; fi; }',
             "",
             # pip/install/verify steps run through `bash -c`, which starts a fresh shell
             # without the helpers above; without the export every one of them exits 127.
             'export -f run_in verify require_path require_checkout require_tag fetch_git fetch_tag make_env is_full_sha',
             ""]
    for step in plan["steps"]:
        kind = step["kind"]
        dependency = step.get("dependency") or step.get("environment") or kind
        command = step["command"]
        if kind == "environment":
            lines.append(f'step "environment {step["environment"]}" make_env '
                         f'{step["environment"]} {step.get("requirements") and "base" or "base"}')
        elif kind in ("fetch", "verify_cache"):
            lines.append(f'step "{kind} {dependency}" {command}')
        elif kind == "check_path":
            lines.append(f'step "check {dependency}" {command}')
        elif kind in ("pip", "install"):
            lines.append(f'step "{kind} {dependency}" bash -c {shell_quote(command)}')
        elif kind == "verify":
            lines.append(f'step "verify {dependency}" bash -c {shell_quote(command)}')
        else:  # pragma: no cover
            raise PlanError(f"unsupported step kind {kind!r}")
    lines.append("")
    lines.append('echo "plan finished; run: bash scripts/install_deps.sh --check-only '
                 f'--profile {plan["profile"]}"')
    return "\n".join(lines)


def shell_quote(command):
    return "'" + str(command).replace("'", "'\\''") + "'"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", default="all", choices=sorted(doctor.PROFILES))
    parser.add_argument("--offline", action="store_true",
                        help="never fetch: require the pinned checkouts in --source-cache")
    parser.add_argument("--source-cache",
                        help="where the pinned checkouts live (default: ascend_ep/third_party, "
                             "also settable with $EP_SOURCE_CACHE)")
    parser.add_argument("--wheelhouse")
    parser.add_argument("--environment", action="append", dest="environments",
                        help="restrict the plan to one dependency environment")
    parser.add_argument("--operator", metavar="ID",
                        help="plan the environment that runs this operator: the operator's "
                             "environment is the destination, its `closure` is what gets "
                             "installed (dependencies/environments/map.yaml, schema 2)")
    parser.add_argument("--root", type=Path,
                        help="read dependencies/manifest.yaml from this tree instead of the "
                             "repository (tests and dry runs of a candidate catalog)")
    parser.add_argument("--dry-run", action="store_true",
                        help="accepted for symmetry with install_deps.sh: this command only "
                             "ever prints a plan, it never installs")
    parser.add_argument("--check-only", action="store_true", help="only verify")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--script", action="store_true", help="print the bash to execute")
    parser.add_argument("--out", type=Path, help="write the plan JSON here")
    parser.add_argument("--no-fail", action="store_true",
                        help="exit 0 even when the plan has actionable blockers")
    args = parser.parse_args(argv)
    target = None
    if args.operator:
        from common import operator_environments   # noqa: PLC0415 (CLI-only import)

        target = operator_environments.resolve(args.operator, args.root)
        if target["status"] == "unmapped":
            raise SystemExit(f"{args.operator}: no environment mapping in map.yaml")
    options = {"offline": args.offline, "source_cache": args.source_cache,
               "wheelhouse": args.wheelhouse, "check_only": args.check_only,
               "environments": [target["closure"]] if target else args.environments}
    plan = build_plan(args.profile, options, root=args.root)
    if target:
        plan = restrict_plan(plan, operator_closure(args.operator, args.root))
        plan = retarget_plan(plan, target)
    if args.out:
        args.out.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(plan, indent=2))
    elif args.script:
        print(render_script(plan))
    else:
        print(render_summary(plan))
    # A host-provided blocker is expected on a machine without CANN; an actionable one
    # (missing wheelhouse, unpinned installable package) means the plan cannot be run.
    actionable = [item for item in plan["blocked"]
                  if item["cause"] in ACTIONABLE_BLOCKERS]
    if actionable and not args.no_fail:
        print("BLOCKED: " + "; ".join(f"{item['dependency']} ({item['cause']})"
                                      for item in actionable), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
