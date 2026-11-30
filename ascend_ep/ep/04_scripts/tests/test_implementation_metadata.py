"""The implementation metadata every operator must declare.

A benchmark result is only meaningful with the implementation that produced it: a
native framework E2E latency, a native-communication + shared-GMM latency and a
native fused operator latency are three different measurements.  The registry is the
single declaration point, so this module pins its contract:

* every operator declares an implementation block with the required sub-blocks;
* the vocabularies are closed (a typo is an error, not a string in a report);
* the declared dependency environment is the one the environment map resolves;
* every lock reference is a real dependency in ``dependencies/manifest.yaml``;
* the declared compute implementation agrees with the execution type.
"""
import json

import pytest
import yaml

from common import docgen
from common.registry import (COMMUNICATION_IMPLEMENTATIONS, COMPUTE_IMPLEMENTATIONS,
                             IMPLEMENTATION_TYPES, OVERLAP_MEASUREMENT_METHODS, ROOT,
                             registry)


@pytest.fixture(scope="module")
def specs():
    return registry()


@pytest.fixture(scope="module")
def manifest():
    return yaml.safe_load((ROOT / "dependencies" / "manifest.yaml").read_text(encoding="utf-8"))


def test_every_operator_declares_the_required_blocks(specs):
    for operator, spec in specs.items():
        implementation = spec.implementation
        assert implementation, f"{operator}: no implementation block"
        assert set(implementation) >= {"type", "communication", "compute", "overlap",
                                       "dependencies", "validation"}, operator
        assert implementation["type"] in IMPLEMENTATION_TYPES, operator
        assert implementation["communication"]["implementation"] in COMMUNICATION_IMPLEMENTATIONS
        assert implementation["compute"]["implementation"] in COMPUTE_IMPLEMENTATIONS
        overlap = implementation["overlap"]
        assert overlap["measurement_method"] in OVERLAP_MEASUREMENT_METHODS
        assert isinstance(overlap["capability"], bool)
        assert set(implementation["validation"]) >= {"forward", "backward",
                                                     "router_weight_grad", "expert_weight_grad"}
        assert all(isinstance(value, bool)
                   for value in implementation["validation"].values()), operator


def test_the_environment_in_the_metadata_is_the_resolved_environment(specs):
    for operator, spec in specs.items():
        declared = spec.implementation["dependencies"]["environment"]
        assert declared == spec.environment, (
            f"{operator}: implementation names {declared!r} but the environment map "
            f"resolves {spec.environment!r}")


def test_every_lock_reference_is_a_manifest_dependency(specs, manifest):
    known = {dependency["id"] for dependency in manifest["dependencies"]}
    for operator, spec in specs.items():
        references = spec.implementation["dependencies"]["lock_reference"]
        assert references, f"{operator}: no dependency lock reference"
        unknown = sorted(set(references) - known)
        assert not unknown, f"{operator}: lock_reference names unknown dependencies {unknown}"


def test_the_compute_implementation_agrees_with_the_execution_type(specs):
    for operator, spec in specs.items():
        kind = spec.implementation["type"]
        compute = spec.implementation["compute"]["implementation"]
        if kind == "native_fused":
            assert compute in {"fused_native", "fused_epilogue"}, operator
        elif kind == "communication_plus_gmm":
            assert compute == "shared_gmm", operator
            assert spec.implementation["compute"].get("module") == "baselines.reference.experts"
            assert spec.implementation["compute"].get("api") == "torch_npu.npu_grouped_matmul"
        elif kind == "native_communication":
            assert compute == "none", operator
        elif kind == "native_framework":
            assert compute in {"native_experts", "none"}, operator


def test_a_shared_gmm_operator_cannot_be_native_fused(specs):
    for operator, spec in specs.items():
        assert not (spec.implementation["type"] == "native_fused"
                    and spec.implementation["compute"]["implementation"] == "shared_gmm"), operator


def test_overlap_capability_and_method_are_consistent(specs):
    for operator, spec in specs.items():
        overlap = spec.implementation["overlap"]
        assert overlap["reason"], f"{operator}: an overlap capability needs a reason"
        if overlap["capability"]:
            assert overlap["measurement_method"] in {"serial_vs_overlap", "profiler_timeline"}
        else:
            assert overlap["measurement_method"] == "none"


def test_validation_flags_cannot_exceed_the_declared_capabilities(specs):
    """A gradient check the registry does not declare cannot be claimed as validated."""
    for operator, spec in specs.items():
        validation = spec.implementation["validation"]
        capabilities = set(spec.capabilities)
        if validation["backward"]:
            assert "moe_backward" in capabilities, operator
        if validation["router_weight_grad"]:
            assert "router_weight_grad" in capabilities, operator
        if validation["expert_weight_grad"]:
            assert "expert_weight_grad" in capabilities, operator


def test_the_generated_matrix_exposes_the_implementation(specs):
    plan = {operator: {name: (None, None) for name in ()} for operator in specs}
    row = docgen.implementation_cell(specs["deepep_ascend"])
    assert "communication_plus_gmm" in row and "shared_gmm" in row
    assert docgen.overlap_cell(specs["deepep_lueelu"]).startswith("是")
    assert docgen.overlap_cell(specs["deepep_ascend"]) == "无（不适用）"
    assert docgen.overlap_cell(specs["mc2_dispatch_cann"]) == "无（不适用）"
    # The matrix is generated from the same specs; it must not need a hand table.
    assert plan  # keeps the fixture intent explicit for future row-level checks


def test_registry_and_metadata_json_stay_in_sync(specs):
    """The audit JSON is derived data: if it exists it must name every operator."""
    path = ROOT.parent.parent / "reports" / "operator_implementation_audit.json"
    if not path.is_file():
        pytest.skip("the audit report has not been generated in this checkout")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload["operators"]) == set(specs)
    for operator, entry in payload["operators"].items():
        assert entry["execution_type"] == specs[operator].implementation["type"]
