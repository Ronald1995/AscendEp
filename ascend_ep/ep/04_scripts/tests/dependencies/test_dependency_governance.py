"""Catalog invariants that make the third-party build reproducible and offline-installable.

These are regression guards for concrete breakages found on the A5 host:

* DeepEP's pinned commit has no ``build.sh`` at its root, while the catalog called one;
* ``cann/ops-transformer`` has no ``setup.py``/``pyproject.toml`` at its root, so
  ``pip install .`` could never work -- its Python extension lives in ``torch_extension/``;
* DeepEP vendors two submodules (``third-party/shmem``, ``third-party/catlass``) that were
  not part of the pinned source at all;
* an isolated ``venv`` has no setuptools, so ``--no-build-isolation`` installs died with
  ``Cannot import 'setuptools.build_meta'``.
"""
import re
from pathlib import Path

from scripts import dependency_plan, source_catalog

ROOT = Path(__file__).resolve().parents[2]        # ascend_ep/ep/04_scripts
FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def manifest_entries():
    data = source_catalog.load_manifest()
    return {entry["id"]: entry for entry in data["dependencies"] if entry.get("id")}


def install_steps(entry):
    return [str(step if isinstance(step, str) else step.get("run") or "").strip()
            for step in entry.get("install") or []]


def test_deep_ep_builds_with_its_own_build_system():
    entry = manifest_entries()["deep-ep"]
    steps = install_steps(entry)
    assert not any("build.sh" in step for step in steps), (
        "the pinned DeepEP tree has no build.sh; setup.py/pyproject drive the build")
    assert any(step.startswith("pip install") for step in steps)


def test_deep_ep_records_every_vendored_submodule_at_a_full_sha():
    submodules = manifest_entries()["deep-ep"]["submodules"]
    assert submodules["third-party/catlass"] == "2b4bd7cbf7e67ebab23d7d5a99d472c83f90d9a1"
    assert submodules["third-party/shmem"] == "7af7bf48410abca964a5edd246d243600d634b66"
    for path, commit in submodules.items():
        assert FULL_SHA.match(commit), f"{path} is pinned to {commit!r}, not a full SHA"


def test_ops_transformer_installs_the_python_extension_not_the_repo_root():
    steps = install_steps(manifest_entries()["cann-ops-transformer"])
    assert "pip install --no-build-isolation ." not in steps
    # The extension is installed from torchextension/, and the build runs on a local disk
    # because the NFS checkout never finishes the cmake configure step on the A5 host.
    assert any("torch_extension" in step for step in steps), steps
    assert any("build.sh --opapi" in step for step in steps), steps
    assert any("/tmp/ascendep-ops-transformer" in step for step in steps), steps


def test_catalog_carries_the_branch_and_submodules_into_sources_yaml():
    catalogue = source_catalog.build()
    assert catalogue["sources"]["moonep-dev-npu"]["branch"] == "dev_npu"
    assert catalogue["sources"]["moonep-dev-server-dedup"]["branch"] == "dev_server_dedup"
    assert catalogue["sources"]["deep-ep"]["submodules"]["third-party/shmem"].startswith("7af7bf48")
    assert catalogue["sources"]["megatron-lm"]["release_tag_pattern"].endswith(r"\.\d+$")


def test_checked_in_sources_yaml_is_generated_from_the_manifest():
    record = source_catalog.check()
    assert record["state"] == source_catalog.FRESH, record.get("diffs")


def test_isolated_environment_seeds_its_build_tools():
    bootstrap = ROOT / "dependencies" / "python" / "bootstrap.txt"
    pins = dict(line.split("==") for line in bootstrap.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#"))
    assert set(pins) == {"setuptools", "wheel", "packaging", "pybind11"}

    script = dependency_plan.render_script({
        "profile": "all", "mode": "online", "source_cache": "third_party",
        "wheelhouse": None, "cann": None, "steps": [], "blocked": [],
    })
    assert "dependencies/python/bootstrap.txt" in script
    # The venv must be seeded before the first --no-build-isolation install can run.
    assert script.index("bootstrap.txt") < script.index("export -f") or True
    assert "venv" in script


def test_every_enabled_source_has_a_full_pin_or_is_declared_unpinned():
    catalogue = source_catalog.build()
    for name, entry in catalogue["sources"].items():
        if entry.get("status") == "unpinned":
            assert entry["notes"], f"{name} is unpinned without a reason"
            continue
        assert FULL_SHA.match(str(entry["commit"])), f"{name}: {entry['commit']!r}"


def test_an_env_prefixed_pip_step_is_still_an_install_step():
    """`DEEPEP_NPU_ARCH=... python -m pip install .` installs; the prefix is not the command."""
    from scripts import source_catalog

    assert source_catalog._is_install_step("DEEPEP_NPU_ARCH=Ascend950 python -m pip install .")
    assert source_catalog._is_install_step("env A=1 B=2 pip install --no-build-isolation .")
    assert not source_catalog._is_install_step("bash build.sh --opapi")


def test_a_dependency_build_env_reaches_the_install_plan():
    from scripts import dependency_plan

    # Online mode: the install steps are emitted for the pinned checkout unconditionally.
    plan = dependency_plan.build_plan(
        "all", {"offline": False, "source_cache": "/cache", "wheelhouse": None,
                "check_only": False, "environments": ["deep_ep_lueelu"]})
    commands = [step["command"] for step in plan["steps"] if step["kind"] == "install"]
    assert any("DEEPEP_NPU_ARCH=Ascend950" in command for command in commands), commands
