"""Runtime verification that never claims an unexecuted check passed.

Three layers are tested here, and the split is the point:

* ``common.distributions`` -- the pure version/origin rules (``git_suffix`` dynamic
  versions, ``file`` versions, local tags, not-installed distributions), with
  ``importlib.metadata`` / ``importlib.util`` faked through monkeypatch so no package
  has to be installed;
* ``scripts.doctor`` -- a ``python_module`` check honours ``check.version_kind`` and a
  declared ``check.api`` surface is skipped/BLOCKED when the module is absent or the
  probe is not opted in, and names the exact missing symbol when it is;
* ``scripts.dependency_audit`` -- DEP-005/006 execute their probe *in a subprocess*
  (faked here) and report BLOCKED when there is no interpreter or no runtime, never
  PASS.

Nothing here imports torch_npu, CANN or DeepEP, and nothing touches the network.
"""
from pathlib import Path
import json
import sys
import types

import pytest

SCRIPTS = Path(__file__).resolve().parents[2]
PACKAGE = SCRIPTS.parent.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from common import distributions                        # noqa: E402
from scripts import dependency_audit as audit           # noqa: E402
from scripts import doctor                              # noqa: E402


# ------------------------------------------------------------------------- helpers --
def simple_spec(origin, locations=()):
    return types.SimpleNamespace(origin=origin,
                                 submodule_search_locations=list(locations))


def distribution_table(package="deep_ep", modules=("deep_ep",), dep="sgl"):
    return {dep: {"package_name": package, "import_modules": list(modules)}}


class Completed:
    """The ``subprocess.run`` result shape the probe reads."""

    def __init__(self, stdout="", returncode=0, stderr=""):
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr


def register_probe(monkeypatch, payload):
    """Make ``subprocess.run`` answer with one registered probe JSON document."""
    calls = []

    def fake_run(command, **kwargs):
        calls.append({"command": command, "input": kwargs.get("input")})
        return Completed(json.dumps(payload))

    monkeypatch.setattr(audit.subprocess, "run", fake_run)
    return calls


def probe_payload(**overrides):
    payload = {
        "schema_version": 1,
        "environment": "base",
        "python": "3.12.10",
        "executable": sys.executable,
        "prefix": "/fake/env",
        "site_packages": ["/fake/env/lib/python3.12/site-packages"],
        "modules": {},
        "distributions": {},
        "api": {},
        "errors": [],
    }
    payload.update(overrides)
    return payload


def module_record(origin, found=True):
    return {"found": found, "origin": origin, "locations": [], "error": None}


# ------------------------------------------------ distributions: version kinds --
def test_git_suffix_accepts_the_dynamic_version(monkeypatch):
    monkeypatch.setattr(distributions.importlib_metadata, "version",
                        lambda name: "1.0.0+458e72ca.cann9.0.0.b001")
    record = distributions.check_distribution(
        distribution_table(), "sgl", version=None, version_kind="git_suffix",
        prefix="1.0.0+", contains_commit="458e72ca")
    assert record["status"] == distributions.PASS
    assert record["observed"] == "1.0.0+458e72ca.cann9.0.0.b001"
    assert record["module_differs"] is False


def test_git_suffix_fails_on_the_wrong_commit(monkeypatch):
    monkeypatch.setattr(distributions.importlib_metadata, "version",
                        lambda name: "1.0.0+deadbeef.cann9.0.0")
    record = distributions.check_distribution(
        distribution_table(), "sgl", version_kind="git_suffix", prefix="1.0.0+",
        contains_commit="458e72ca")
    assert record["status"] == distributions.FAIL
    assert "458e72ca" in record["reason"]


def test_git_suffix_fails_on_the_wrong_prefix(monkeypatch):
    monkeypatch.setattr(distributions.importlib_metadata, "version",
                        lambda name: "0.9.0+458e72ca")
    record = distributions.check_distribution(
        distribution_table(), "sgl", version_kind="git_suffix", prefix="1.0.0+",
        contains_commit="458e72ca")
    assert record["status"] == distributions.FAIL
    assert "does not start with" in record["reason"]


def test_an_exact_pin_ignores_the_pep440_local_tag():
    record = distributions.check_distribution(
        distribution_table("torch", ("torch",), "torch"), "torch", version="2.10.0",
        observed="2.10.0+cpu")
    assert record["status"] == distributions.PASS


def test_a_file_version_must_match_the_declared_release():
    table = distribution_table("ascend-deepep", ("deep_ep",), "deep-ep")
    good = distributions.check_distribution(table, "deep-ep", version="0.1.0.dev5",
                                            version_kind="file", observed="0.1.0.dev5")
    assert good["status"] == distributions.PASS
    bad = distributions.check_distribution(table, "deep-ep", version="0.1.0.dev5",
                                           version_kind="file", observed="0.1.0.dev4")
    assert bad["status"] == distributions.FAIL
    assert bad["module_differs"] is True


def test_an_absent_distribution_is_a_warning_not_a_pass(monkeypatch):
    def missing(name):
        raise distributions.importlib_metadata.PackageNotFoundError(name)

    monkeypatch.setattr(distributions.importlib_metadata, "version", missing)
    record = distributions.check_distribution(distribution_table(), "sgl",
                                              version="1.0.0", version_kind="exact")
    assert record["status"] == distributions.WARNING
    assert record["observed"] is None
    assert "not installed" in record["reason"]


def test_no_distribution_means_metadata_cannot_speak():
    record = distributions.check_distribution({}, "checkout-only", version="0.1.0")
    assert record["status"] == distributions.SKIP
    assert "pinned checkout" in record["reason"]


def test_an_unknown_version_kind_is_not_comparable():
    matched, reason = distributions.version_matches("1.0.0", "semver", declared="1.0.0")
    assert matched is None
    assert "version_kind" in reason


def test_an_scm_version_is_verified_against_the_pinned_commit():
    table = distribution_table("vllm_ascend", ("vllm_ascend",), "vllm")
    named = distributions.check_distribution(
        table, "vllm", version_kind="scm", observed="0.33.0.dev3+g0f63cfa",
        commit="0f63cfa1a52225f301ffd4a335b8daa3028c283f")
    assert named["status"] == distributions.PASS
    wrong = distributions.check_distribution(
        table, "vllm", version_kind="scm", observed="0.33.0.dev3+gdeadbee",
        commit="0f63cfa1a52225f301ffd4a335b8daa3028c283f")
    assert wrong["status"] == distributions.FAIL


def test_an_scm_version_with_nothing_to_prove_is_not_comparable():
    table = distribution_table("vllm_ascend", ("vllm_ascend",), "vllm")
    record = distributions.check_distribution(
        table, "vllm", version_kind="scm", observed="0.33.0.dev3+g0f63cfa")
    assert record["status"] == distributions.WARNING
    assert "version_contains_commit" in record["reason"]


# -------------------------------------------- distributions: module locations --
def test_module_origin_accepts_the_declared_checkout(monkeypatch, tmp_path):
    checkout = tmp_path / "checkout"
    (checkout / "deep_ep").mkdir(parents=True)
    (checkout / "deep_ep" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(
        distributions.importlib_util, "find_spec",
        lambda module: simple_spec(str(checkout / "deep_ep" / "__init__.py")))
    table = distribution_table("ascend-deepep", ("deep_ep",), "deep-ep")
    inside = distributions.check_module_origin(table, "deep-ep", checkout=checkout)
    assert inside["ok"] is True and inside["outside"] == []


def test_module_origin_outside_the_environment_is_a_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(
        distributions.importlib_util, "find_spec",
        lambda module: simple_spec(str(tmp_path / "other" / "deep_ep" / "__init__.py")))
    table = distribution_table("ascend-deepep", ("deep_ep",), "deep-ep")
    result = distributions.check_module_origin(table, "deep-ep",
                                               environment_root=tmp_path / "env")
    assert result["ok"] is False
    assert result["outside"] == ["deep_ep"]
    assert "outside" in result["reasons"][0]


def test_module_origin_reports_an_unimportable_module(monkeypatch):
    monkeypatch.setattr(distributions.importlib_util, "find_spec", lambda module: None)
    table = distribution_table("deep_ep", ("deep_ep",), "sgl")
    result = distributions.check_module_origin(table, "sgl", origins={})
    assert result["ok"] is False
    assert result["reasons"] == ["deep_ep: not importable"]


def test_a_distribution_that_differs_from_its_module_is_explicit():
    table = distribution_table("ascend-deepep", ("deep_ep",), "deep-ep")
    assert distributions.declares_mapping(table, "deep-ep") is True
    assert distributions.resolve(table, "deep-ep")["module_differs"] is True
    same = distribution_table("numpy", ("numpy",), "numpy")
    assert distributions.resolve(same, "numpy")["module_differs"] is False


# ------------------------------------------------------ doctor: version_kind --
def doctor_context(tmp_path):
    return doctor.Context(root=tmp_path, manifest=tmp_path / "manifest.yaml")


def sgl_entry(**check_overrides):
    entry = {
        "id": "sgl-kernel-npu-deep-ep",
        "category": "C",
        "kind": "native_build",
        "required_by": ["operator:fused_deep_moe_sglang"],
        "version": "dynamic",
        "optional": False,
        "package": {"distribution": "deep_ep", "version": "dynamic",
                    "version_kind": "git_suffix", "version_prefix": "1.0.0+",
                    "version_contains_commit": "458e72ca", "directory": "python/deep_ep"},
        "check": {"type": "python_module", "module": "deep_ep", "distribution": "deep_ep",
                  "version_kind": "git_suffix", "version_prefix": "1.0.0+",
                  "version_contains_commit": "458e72ca", "import": False},
    }
    entry["check"].update(check_overrides)
    return entry


def test_doctor_records_the_full_dynamic_version(monkeypatch, tmp_path):
    monkeypatch.setattr(doctor, "installed_version",
                        lambda name: "1.0.0+458e72ca.cann9.0.0.b001")
    monkeypatch.setattr(
        doctor, "_find_spec",
        lambda module: (simple_spec(str(tmp_path / "deep_ep" / "__init__.py")), None))
    entry = sgl_entry()
    result = doctor.probe_python_module(entry, entry["check"], doctor_context(tmp_path))
    assert result.status == "pass"
    assert result.evidence["distribution_version"] == "1.0.0+458e72ca.cann9.0.0.b001"
    assert result.evidence["version_kind"] == "git_suffix"
    assert result.evidence["distribution"] == "deep_ep"
    assert result.evidence["version_satisfies"] is True


def test_doctor_warns_when_the_dynamic_version_names_another_commit(monkeypatch, tmp_path):
    monkeypatch.setattr(doctor, "installed_version", lambda name: "1.0.0+deadbeef")
    monkeypatch.setattr(
        doctor, "_find_spec",
        lambda module: (simple_spec(str(tmp_path / "deep_ep" / "__init__.py")), None))
    entry = sgl_entry()
    result = doctor.probe_python_module(entry, entry["check"], doctor_context(tmp_path))
    assert result.status == "warn"
    assert "458e72ca" in result.detail


def test_doctor_compares_a_file_version_with_the_checkout_version(monkeypatch, tmp_path):
    entry = {
        "id": "deep-ep", "category": "C", "kind": "native_build",
        "required_by": ["operator:deepep_lueelu"], "version": "83252a5",
        "optional": False,
        "package": {"distribution": "ascend-deepep", "version": "0.1.0.dev5",
                    "version_kind": "file", "version_source": "VERSION"},
        "check": {"type": "python_module", "module": "deep_ep",
                  "distribution": "ascend-deepep", "version_kind": "file",
                  "import": False},
    }
    monkeypatch.setattr(
        doctor, "_find_spec",
        lambda module: (simple_spec(str(tmp_path / "deep_ep" / "__init__.py")), None))
    monkeypatch.setattr(doctor, "installed_version", lambda name: "0.1.0.dev5")
    matched = doctor.probe_python_module(entry, entry["check"], doctor_context(tmp_path))
    assert matched.status == "pass"
    assert matched.evidence["declared_version"] == "0.1.0.dev5"

    monkeypatch.setattr(doctor, "installed_version", lambda name: "0.1.0.dev4")
    mismatched = doctor.probe_python_module(entry, entry["check"],
                                            doctor_context(tmp_path))
    assert mismatched.status == "warn"
    assert "does not satisfy 0.1.0.dev5" in mismatched.detail


def test_doctor_accepts_an_scm_version_that_names_the_pinned_commit(monkeypatch, tmp_path):
    entry = {"id": "vllm-ascend", "category": "C", "kind": "python_import",
             "required_by": ["operator:dispatch_ffn_combine_vllm_ascend"],
             "version": "dynamic", "optional": False,
             "commit": "0f63cfa1a52225f301ffd4a335b8daa3028c283f",
             "package": {"distribution": "vllm_ascend", "version": "dynamic",
                         "version_kind": "scm"},
             "check": {"type": "python_module", "module": "vllm_ascend",
                       "distribution": "vllm_ascend", "version_kind": "scm",
                       "import": False}}
    monkeypatch.setattr(
        doctor, "_find_spec",
        lambda module: (simple_spec(str(tmp_path / "vllm_ascend" / "__init__.py")), None))
    monkeypatch.setattr(doctor, "installed_version",
                        lambda name: "0.33.0.dev3+g0f63cfa")
    named = doctor.probe_python_module(entry, entry["check"], doctor_context(tmp_path))
    assert named.status == "pass"
    assert named.evidence["version_kind"] == "scm"

    monkeypatch.setattr(doctor, "installed_version",
                        lambda name: "0.33.0.dev3+gdeadbee")
    wrong = doctor.probe_python_module(entry, entry["check"], doctor_context(tmp_path))
    assert wrong.status == "warn"
    assert "0f63cfa" in wrong.detail


# ----------------------------------------------------------- doctor: API probe --
@pytest.fixture
def demo_package(tmp_path, monkeypatch):
    """A tiny importable package with the exact API shape a manifest can declare."""
    package = tmp_path / "demo_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "buffer.py").write_text(
        "class Buffer:\n"
        "    fused_deep_moe = staticmethod(lambda *a, **k: None)\n\n"
        "class FuseMode:\n"
        "    DISPATCH_FFN_COMBINE = 1\n"
        "    FUSED_DEEP_MOE = 2\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    return "demo_pkg"


def api_entry(imports=("from demo_pkg.buffer import Buffer, FuseMode",),
              attributes=("Buffer.fused_deep_moe", "FuseMode.DISPATCH_FFN_COMBINE")):
    return {
        "id": "demo-api", "category": "C", "kind": "python_import",
        "required_by": ["operator:demo"], "version": "dynamic", "optional": False,
        "check": {"type": "python_module", "module": "demo_pkg",
                  "distribution": "demo-pkg", "import": False,
                  "api": {"imports": list(imports), "attributes": list(attributes)}},
    }


def test_an_api_surface_is_skipped_until_the_probe_is_opted_in(demo_package, tmp_path):
    monkeypatch_entry = api_entry()
    result = doctor.probe_python_module(monkeypatch_entry, monkeypatch_entry["check"],
                                        doctor_context(tmp_path))
    assert result.status == "skip"
    assert "EP_RUNTIME_PROBE" in result.detail
    assert result.evidence["api"]["executed"] is False


def test_an_api_surface_passes_when_it_is_executed(demo_package, tmp_path, monkeypatch):
    monkeypatch.setenv("EP_RUNTIME_PROBE", "1")
    entry = api_entry()
    result = doctor.probe_python_module(entry, entry["check"], doctor_context(tmp_path))
    assert result.status == "pass"
    assert result.evidence["api"]["executed"] is True
    assert result.evidence["api"]["missing"] == []


def test_a_missing_api_attribute_names_the_exact_symbol(demo_package, tmp_path,
                                                       monkeypatch):
    monkeypatch.setenv("EP_RUNTIME_PROBE", "1")
    entry = api_entry(attributes=("Buffer.fused_deep_moe", "Buffer.does_not_exist"))
    result = doctor.probe_python_module(entry, entry["check"], doctor_context(tmp_path))
    assert result.status == "fail"
    assert "dependency_missing: Buffer.does_not_exist" in result.detail
    assert "import failed" not in result.detail


def test_a_missing_import_statement_names_the_module(demo_package, tmp_path, monkeypatch):
    monkeypatch.setenv("EP_RUNTIME_PROBE", "1")
    entry = api_entry(imports=("from demo_pkg.missing import Nothing",), attributes=())
    result = doctor.probe_python_module(entry, entry["check"], doctor_context(tmp_path))
    assert result.status == "fail"
    assert "dependency_missing: demo_pkg.missing" in result.detail


def test_an_api_for_an_absent_module_is_blocked_not_failed(demo_package, tmp_path,
                                                           monkeypatch):
    monkeypatch.setenv("EP_RUNTIME_PROBE", "1")
    entry = api_entry()
    entry["check"]["module"] = "not_installed_anywhere"
    result = doctor.probe_python_module(entry, entry["check"], doctor_context(tmp_path))
    assert result.status == "fail"        # the module probe owns "not importable"
    assert "not importable" in result.detail
    assert result.evidence["api"]["executed"] is False


# ------------------------------------------------------- audit: interpreter probe --
def test_probe_environment_parses_registered_json(monkeypatch):
    calls = register_probe(monkeypatch, probe_payload(python="3.12.10"))
    record = audit.probe_environment(sys.executable,
                                     {"schema_version": 1, "environment": "base",
                                      "dependencies": []}, "base")
    assert record["status"] == "PROBED"
    assert record["python"] == "3.12.10"
    assert calls and calls[0]["command"][1] == "-c"


def test_a_crashing_probe_is_blocked_with_the_exit_code(monkeypatch):
    monkeypatch.setattr(audit.subprocess, "run",
                        lambda *args, **kwargs: Completed(returncode=3,
                                                          stderr="boom"))
    record = audit.probe_environment(sys.executable, {"dependencies": []}, "base")
    assert record["status"] == audit.BLOCKED
    assert "exited 3" in record["reason"]


def test_a_probe_without_output_is_blocked(monkeypatch):
    monkeypatch.setattr(audit.subprocess, "run",
                        lambda *args, **kwargs: Completed(stdout=""))
    record = audit.probe_environment(sys.executable, {"dependencies": []}, "base")
    assert record["status"] == audit.BLOCKED
    assert "no output" in record["reason"]


def test_an_environment_without_an_interpreter_is_blocked(tmp_path, monkeypatch):
    manifest = {"dependencies": [
        {"id": "deep-ep", "environment": "deep_ep_lueelu", "modules": ["deep_ep"],
         "check": {"type": "python_module", "module": "deep_ep",
                   "distribution": "ascend-deepep"}}]}
    context = audit.load_context(manifest=manifest, runtime=True, runtime_all=True,
                                 env_root=tmp_path / "envs")
    monkeypatch.setattr(audit.subprocess, "run",
                        lambda *args, **kwargs: Completed(stdout=json.dumps(probe_payload())))
    probes = audit.probe_all_environments(context)
    assert probes["deep_ep_lueelu"]["status"] == audit.BLOCKED
    assert "interpreter" in probes["deep_ep_lueelu"]["reason"]


# ---------------------------------------------------- audit: DEP-005 module path --
def module_context(manifest, probes):
    context = audit.load_context(manifest=manifest, runtime=True, runtime_all=True)
    context.probes = probes
    return context


def base_probe(modules, site_packages=("/fake/env/lib/python3.12/site-packages",)):
    return {"base": {"environment": "base", "status": "PROBED", "reason": "",
                     "executable": sys.executable, "prefix": "/fake/env",
                     "site_packages": list(site_packages), "modules": modules,
                     "distributions": {}, "api": {}, "dependencies": ["demo"]}}


TORCH_DEP = {"id": "demo", "environment": "base", "modules": ["demo"],
             "check": {"type": "python_module", "module": "demo",
                       "distribution": "demo"}}


def test_dep005_passes_when_the_module_lives_in_the_environment():
    origin = "/fake/env/lib/python3.12/site-packages/demo/__init__.py"
    context = module_context({"dependencies": [TORCH_DEP]},
                             base_probe({"demo": module_record(origin)}))
    item = audit.check_module_path(context)
    assert item["status"] == audit.PASS


def test_dep005_fails_when_the_module_resolves_outside_the_declaration():
    origin = "/somewhere/else/demo/__init__.py"
    context = module_context({"dependencies": [TORCH_DEP]},
                             base_probe({"demo": module_record(origin)}))
    item = audit.check_module_path(context)
    assert item["status"] == audit.FAIL
    assert any("outside" in line for line in item["details"])


def test_dep005_is_blocked_when_the_module_is_not_installed():
    context = module_context({"dependencies": [TORCH_DEP]},
                             base_probe({"demo": module_record(None, found=False)}))
    item = audit.check_module_path(context)
    assert item["status"] == audit.BLOCKED
    assert any("not installed" in line for line in item["details"])


def test_dep005_is_blocked_without_a_runtime():
    context = module_context({"dependencies": [TORCH_DEP]}, {})
    item = audit.check_module_path(context)
    assert item["status"] == audit.BLOCKED
    assert "--runtime" in item["summary"]


# -------------------------------------------------------- audit: DEP-006 API compat --
def api_manifest():
    return {"dependencies": [{
        "id": "sgl", "environment": "base", "modules": ["deep_ep"], "kind": "native_build",
        "check": {"type": "python_module", "module": "deep_ep",
                  "distribution": "deep_ep", "import": True,
                  "version_kind": "git_suffix", "version_prefix": "1.0.0+",
                  "version_contains_commit": "458e72ca",
                  "api": {"imports": ["from deep_ep.buffer import Buffer, FuseMode"],
                          "attributes": ["Buffer.fused_deep_moe",
                                         "FuseMode.DISPATCH_FFN_COMBINE"]}}}]}


def test_dep006_validates_the_declarations_statically():
    context = module_context(api_manifest(), {})
    item = audit.check_api_compatibility(context)
    assert item["status"] == audit.BLOCKED
    assert not [line for line in item["details"] if "is not a dotted" in line]


def test_dep006_rejects_a_broken_import_statement():
    manifest = api_manifest()
    manifest["dependencies"][0]["check"]["api"]["imports"] = ["from deep_ep.buffer import"]
    context = module_context(manifest, {})
    item = audit.check_api_compatibility(context)
    assert item["status"] == audit.FAIL
    assert any("SyntaxError" in line for line in item["details"])


def test_dep006_rejects_an_import_outside_the_declared_modules():
    manifest = api_manifest()
    manifest["dependencies"][0]["check"]["api"]["imports"] = ["import numpy"]
    context = module_context(manifest, {})
    item = audit.check_api_compatibility(context)
    assert item["status"] == audit.FAIL
    assert any("not one of the declared modules" in line for line in item["details"])


def api_probe(executed=True, missing=()):
    return {"base": {"environment": "base", "status": "PROBED", "reason": "",
                     "executable": sys.executable, "prefix": "/fake/env",
                     "site_packages": ["/fake/env/lib/python3.12/site-packages"],
                     "modules": {"deep_ep": module_record(
                         "/fake/env/lib/python3.12/site-packages/deep_ep/__init__.py")},
                     "distributions": {"deep_ep": "1.0.0+458e72ca"},
                     "api": {"sgl": {"executed": executed, "missing": list(missing),
                                     "reason": None}},
                     "dependencies": ["sgl"]}}


def test_dep006_passes_when_the_probe_resolved_every_symbol():
    context = module_context(api_manifest(), api_probe())
    item = audit.check_api_compatibility(context)
    assert item["status"] == audit.PASS


def test_dep006_fails_and_names_the_missing_symbol():
    context = module_context(api_manifest(), api_probe(
        missing=[{"symbol": "Buffer.fused_deep_moe",
                  "error": "Buffer has no attribute 'fused_deep_moe'"}]))
    item = audit.check_api_compatibility(context)
    assert item["status"] == audit.FAIL
    assert any("dependency_missing: Buffer.fused_deep_moe" in line
               for line in item["details"])


def test_dep006_is_blocked_when_the_probe_did_not_run():
    context = module_context(api_manifest(), api_probe(executed=False))
    item = audit.check_api_compatibility(context)
    assert item["status"] == audit.BLOCKED
    assert any("did not run" in line for line in item["details"])


def test_dep005_and_dep006_end_to_end_through_a_registered_probe(monkeypatch, tmp_path):
    """The real path: ``probe_all_environments`` -> subprocess JSON -> DEP-005/DEP-006."""
    payload = probe_payload(
        modules={"deep_ep": module_record(
            "/fake/env/lib/python3.12/site-packages/deep_ep/__init__.py")},
        distributions={"deep_ep": "1.0.0+458e72ca"},
        api={"sgl": {"executed": True, "reason": None,
                     "missing": [{"symbol": "Buffer.fused_deep_moe",
                                  "error": "Buffer has no attribute 'fused_deep_moe'"}]}})
    register_probe(monkeypatch, payload)
    manifest = {"dependencies": [{
        "id": "sgl", "environment": "base", "modules": ["deep_ep"], "kind": "native_build",
        "commit": "458e72caf6cdfb5b9c06711e6f84d134d15e3f97",
        "package": {"distribution": "deep_ep", "version": "dynamic",
                    "version_kind": "git_suffix", "version_prefix": "1.0.0+",
                    "version_contains_commit": "458e72ca"},
        "check": {"type": "python_module", "module": "deep_ep",
                  "distribution": "deep_ep", "version_kind": "git_suffix",
                  "version_prefix": "1.0.0+", "version_contains_commit": "458e72ca",
                  "import": True,
                  "api": {"imports": ["from deep_ep.buffer import Buffer, FuseMode"],
                          "attributes": ["Buffer.fused_deep_moe"]}}}]}
    context = audit.load_context(manifest=manifest, runtime=True, runtime_all=True,
                                 env_root=tmp_path / "envs")
    context.probes = audit.probe_all_environments(context)
    assert context.probes["base"]["status"] == "PROBED"
    assert audit.check_module_path(context)["status"] == audit.PASS
    api = audit.check_api_compatibility(context)
    assert api["status"] == audit.FAIL
    assert any("dependency_missing: Buffer.fused_deep_moe" in line
               for line in api["details"])


# ------------------------------------------------------------ the CLI contract --
def test_runtime_all_reports_blocked_not_pass(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("EP_ENV_ROOT", str(tmp_path / "empty-envs"))
    machine = tmp_path / "audit.json"
    code = audit.main(["--check", "--runtime-all", "--json", str(machine)])
    payload = json.loads(machine.read_text(encoding="utf-8"))
    assert code in (0, 1)
    statuses = {row["id"]: row["status"] for row in payload["dep_table"]}
    assert statuses["DEP-005"] == audit.BLOCKED
    assert statuses["DEP-006"] == audit.BLOCKED
    assert payload["runtime_matrix"], "every environment must appear in the matrix"
    assert all(row["status"] in (audit.BLOCKED, audit.SKIP, "PROBED")
               for row in payload["runtime_matrix"])
    # On this host no isolated environment has an interpreter: none may be PROBED.
    # A template-materialised operator environment that installs no python_module
    # dependency is SKIPPED (nothing to probe), not BLOCKED.
    isolated = [row for row in payload["runtime_matrix"]
                if row["environment"] != "base"]
    assert isolated, "every declared/assigned environment must appear"
    assert all(row["status"] in (audit.BLOCKED, audit.SKIP) for row in isolated)
    assert any(row["status"] == audit.BLOCKED for row in isolated)
    assert any(row["area"].startswith("environment ")
               for row in payload["not_verified"])
    # DEP-010 counts environments, not dependency probes: the declared environment files
    # and the template-materialised operator environments are reported separately.
    runtime_stack = next(row for row in payload["dep_table"] if row["id"] == "DEP-010")
    assert "declared environment(s)" in runtime_stack["summary"]
    assert "operator environment(s)" in runtime_stack["summary"]
    assert "dependency probes:" in runtime_stack["summary"]
