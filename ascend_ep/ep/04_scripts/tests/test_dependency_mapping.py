"""The two DeepEP families, the two Megatron revisions, and where each operator runs.

These are data-contract tests: they read the authority files directly and fail when the
mapping drifts.  They run on CPU and never import a device library.
"""
from pathlib import Path

import yaml

from common.registry import registry

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT


def _manifest():
    return yaml.safe_load((SCRIPTS / "dependencies" / "manifest.yaml").read_text(encoding="utf-8"))


def _dependencies():
    return {entry["id"]: entry for entry in _manifest()["dependencies"]}


def _environments():
    return {path.stem: yaml.safe_load(path.read_text(encoding="utf-8"))
            for path in (SCRIPTS / "dependencies" / "environments").glob("*.yaml")
            if path.name != "map.yaml"}


def _sources():
    return yaml.safe_load((SCRIPTS.parent.parent / "third_party" / "sources.yaml").read_text(
        encoding="utf-8"))["sources"]


def test_lueelu_deep_ep_distribution_is_not_the_module_name():
    dependencies = _dependencies()
    for identifier in ("deep-ep", "deep-ep-experimental"):
        entry = dependencies[identifier]
        assert entry["package"]["distribution"] == "ascend-deepep", identifier
        assert entry["package"]["version"] == "0.1.0.dev5", identifier
        assert entry["check"]["distribution"] == "ascend-deepep", identifier
        assert entry["commit"] == "83252a54d2363734a706a7dd8368bebc3094af5a"
    assert dependencies["deep-ep"]["modules"] == ["deep_ep"]
    assert dependencies["deep-ep-experimental"]["modules"] == ["deep_ep_experimental"]


def test_sglang_deep_ep_is_a_separate_source_with_a_dynamic_version():
    entry = _dependencies()["sgl-kernel-npu-deep-ep"]
    assert entry["commit"] == "458e72caf6cdfb5b9c06711e6f84d134d15e3f97"
    assert entry["package"]["distribution"] == "deep_ep"
    assert entry["package"]["version"] == "dynamic"
    assert entry["package"]["version_kind"] == "git_suffix"
    assert entry["package"]["version_contains_commit"] == "458e72ca"
    assert entry["package"]["directory"] == "python/deep_ep"
    assert entry["modules"] == ["deep_ep"]
    assert entry["environment"] == "deep_ep_sglang"
    assert entry["install_spec"]["source"]["package_directory"] == "python/deep_ep"
    assert entry["check"]["api"]["imports"] == ["from deep_ep.buffer import Buffer, FuseMode"]
    assert "Buffer.fused_deep_moe" in entry["check"]["api"]["attributes"]


def test_the_two_deep_ep_dependencies_conflict():
    dependencies = _dependencies()
    assert "sgl-kernel-npu-deep-ep" in dependencies["deep-ep"]["conflicts"]
    assert "sgl-kernel-npu-deep-ep" in dependencies["deep-ep-experimental"]["conflicts"]
    assert "deep-ep" in dependencies["sgl-kernel-npu-deep-ep"]["conflicts"]
    environments = _environments()
    assert "deep_ep_sglang" in environments["deep_ep_lueelu"]["conflicts_with"]
    assert "deep_ep_lueelu" in environments["deep_ep_sglang"]["conflicts_with"]


def test_the_sglang_operators_use_the_sglang_environment():
    specs = registry()
    for operator in ("dispatch_ffn_combine_sglang", "fused_deep_moe_sglang"):
        assert specs[operator].environment == "deep_ep_sglang"
        locks = specs[operator].implementation["dependencies"]["lock_reference"]
        assert "sgl-kernel-npu-deep-ep" in locks
        assert "deep-ep" not in locks
    # The training operator with a similar name keeps the lueelu fork.
    assert specs["deepep_sglang"].environment == "deep_ep_lueelu"


def test_the_catalog_records_the_package_identity():
    sources = _sources()
    lueelu = sources["deep-ep"]
    assert lueelu["package"]["distribution"] == "ascend-deepep"
    assert lueelu["environment"] == "deep_ep_lueelu"
    sgl = sources["sgl-kernel-npu"]
    assert sgl["commit"] == "458e72caf6cdfb5b9c06711e6f84d134d15e3f97"
    assert sgl["package"]["distribution"] == "deep_ep"
    assert sgl["package"]["version"] == "dynamic"
    assert sgl["package_directory"] == "python/deep_ep"
    assert sgl["environment"] == "deep_ep_sglang"
    assert set(sgl["operators"]) == {"dispatch_ffn_combine_sglang", "fused_deep_moe_sglang"}


def test_the_megatron_revisions_stay_separate():
    dependencies = _dependencies()
    assert dependencies["megatron"]["package"] == {
        "distribution": "megatron-core", "version": "0.20.0", "version_kind": "exact",
        "modules": ["megatron"]}
    assert dependencies["megatron-mindspeed"]["package"]["version"] == "0.12.1"
    assert dependencies["megatron"]["environment"] == "megatron_core"
    assert dependencies["megatron-mindspeed"]["environment"] == "mindspeed"
    assert dependencies["megatron"]["commit"] == "685fb8bd970185e9ac3283fe32a5d6667bf4b268"
    assert dependencies["megatron-mindspeed"]["commit"] == (
        "a845aa7e12b3a117e24c2352b9e3e60bad2e3a17")
    assert dependencies["mindspeed"]["package"] == {
        "distribution": "mindspeed", "version": "0.12.1", "version_kind": "exact",
        "modules": ["mindspeed"]}


def test_a_native_api_reference_is_not_a_dependency():
    references = _manifest().get("native_api_references") or []
    assert references, "the op-plugin source references are missing"
    dependency_ids = set(_dependencies())
    for reference in references:
        assert reference["repository"] == "https://github.com/Ascend/op-plugin"
        assert len(reference["commit"]) == 40
        # The API source is a reference, not an installable dependency.
        assert reference["operator"] in registry()
        assert reference["api"] not in dependency_ids
