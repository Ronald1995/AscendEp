"""The numeric contract through the whole chain: plan -> record -> analysis.

A benchmark that multiplies MXFP8 activations against MXFP4 weights is not a faster
or slower version of one that multiplies int8 by int8: it is a different numeric
experiment.  These tests follow the contract from the adapter declaration, through
the planned manifest task and the result record, into the comparability dimensions
that decide whether two rows may be put side by side.
"""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from analysis import comparability
from common import runner
from common.registry import registry
from common.scheduler import make_plan
from schemas import result

#: The four adapters that declare a structured numeric contract, and the path class
#: the declaration must carry.
QUANTIZED = {
    "alltoallv_quant_gmm_cann": "mxfp8",
    "megamoe_cann": "mxfp8",
    "megamoe_lueelu": "mxfp8",
    "megamoe_deepgemm_ascend": "mxfp8_mxfp4",
    "dispatch_ffn_combine_sglang": "w8a8",
    "fused_deep_moe_sglang": "mxfp8",
}


def _contract(operator):
    return registry()[operator].constraints["numeric_contract"]


def _task(operator, config_for, cases=("MOE-001",)):
    config = config_for(device="cpu", ep_size=2)
    tasks = make_plan([config], operators=[operator], cases=list(cases))
    return next(item for item in tasks if item["backend_id"] == operator)


def _row(manifest, task, p50=1.0, **overrides):
    """A record that passes the eligibility gate, with the planned contract."""
    record = result(manifest, task, "passed")
    record["correctness"] = {"passed": True}
    record["latency"] = {"unit": "ms", "scope": "per_iteration_rank_max", "p50": p50}
    record["source"] = "measured"
    record["completion"] = {"level": "remote_visible"}
    record.update(overrides)
    return record


@pytest.mark.parametrize("operator", sorted(QUANTIZED))
def test_numeric_contract_propagation(operator, config_for, manifest_for):
    expected = _contract(operator)
    assert expected["path_class"] == QUANTIZED[operator]

    # 1. the planned manifest task carries the adapter's structured contract.
    task = _task(operator, config_for)
    assert task["numeric_contract"] == expected

    # 2. the result record describes the planned contract (schemas.result writes it,
    #    so an unexecuted or failed point keeps the arithmetic it stood for).
    manifest = manifest_for([task], run_id=f"numeric-{operator}")
    record = result(manifest, task)
    assert record["numeric_contract"] == expected

    # 3. the runner reads the plan; the adapter constraint is only a legacy fallback.
    assert runner.numeric_contract(task) == expected
    legacy = {key: value for key, value in task.items() if key != "numeric_contract"}
    backend = SimpleNamespace(spec=SimpleNamespace(constraints={"numeric_contract": expected}))
    assert runner.numeric_contract(legacy, backend) == expected
    assert runner.numeric_contract(legacy) is None

    # 4. the analysis sees the same contract as a comparison dimension.
    dimensions = comparability.numeric_dimensions(record)
    for key in ("path_class", "activation_dtype", "weight_dtype"):
        assert dimensions[key] == expected[key]
    # Provenance prose is not a comparison condition.
    assert "evidence" not in dimensions and "reference" not in dimensions


def test_no_declared_contract_is_recorded_as_none(config_for, manifest_for):
    hardware = make_plan([config_for(device="cpu", ep_size=2)], cases=["LINK-001"])[0]
    assert hardware["level"] == "L0"
    assert hardware["numeric_contract"] is None
    l0_record = result(manifest_for([hardware], run_id="numeric-l0"), hardware)
    assert l0_record["numeric_contract"] is None
    assert comparability.numeric_dimensions(l0_record) is None

    plain = _task("alltoall_hccl", config_for)
    assert plain["numeric_contract"] is None
    plain_record = result(manifest_for([plain], run_id="numeric-plain"), plain)
    assert plain_record["numeric_contract"] is None
    assert comparability.numeric_dimensions(plain_record) is None


def test_numeric_contract_comparability(task_for, manifest_for):
    base = task_for("MOE-001", backend_id="alltoall_hccl", index=0)
    other = task_for("MOE-001", backend_id="fused_deep_moe_sglang", index=1)
    manifest = manifest_for([base, other], run_id="numeric-comparability")

    mxfp8 = _contract("alltoallv_quant_gmm_cann")
    w8a8 = _contract("dispatch_ffn_combine_sglang")
    bf16 = _row(manifest, base)
    quantized_a = _row(manifest, other, p50=2.0, numeric_contract=mxfp8)
    quantized_b = _row(manifest, {**other, "backend_id": "megamoe_deepgemm_ascend"},
                       p50=3.0, numeric_contract=mxfp8)
    int8 = _row(manifest, {**other, "backend_id": "dispatch_ffn_combine_sglang"},
                p50=4.0, numeric_contract=w8a8)

    # A concrete path and an undeclared one are different measurements.
    compatible, reasons = comparability.compatibility(bf16, quantized_a)
    assert compatible is False
    assert any("numeric contract" in reason for reason in reasons)
    assert comparability.numeric_path_diff(bf16, quantized_a)
    assert (comparability.backend_comparison_key(bf16)
            != comparability.backend_comparison_key(quantized_a))
    assert comparability.scaling_key(bf16) != comparability.scaling_key(quantized_a)

    # Two MXFP8 paths are the same condition even though the adapters differ, and the
    # provenance prose does not split them.
    assert mxfp8["evidence"] != _contract("fused_deep_moe_sglang")["evidence"]
    assert comparability.incompatibility(quantized_a, quantized_b) == []
    assert (comparability.backend_comparison_key(quantized_a)
            == comparability.backend_comparison_key(quantized_b))

    # MXFP8 and W8A8 are not: different arithmetic, different comparison groups.
    compatible, reasons = comparability.compatibility(quantized_a, int8)
    assert compatible is False
    assert any("numeric contract" in reason for reason in reasons)
    assert comparability.numeric_path_diff(quantized_a, int8)
    assert (comparability.backend_comparison_key(quantized_a)
            != comparability.backend_comparison_key(int8))
    assert comparability.scaling_key(quantized_a) != comparability.scaling_key(int8)


def test_cross_numeric_groups_are_the_only_way_side_by_side(task_for, manifest_for):
    base = task_for("MOE-001", backend_id="alltoall_hccl", index=0)
    other = task_for("MOE-001", backend_id="fused_deep_moe_sglang", index=1)
    manifest = manifest_for([base, other], run_id="numeric-cross")
    mxfp8 = _row(manifest, other, p50=2.0,
                 numeric_contract=_contract("alltoallv_quant_gmm_cann"))
    int8 = _row(manifest, {**other, "backend_id": "dispatch_ffn_combine_sglang"}, p50=4.0,
                numeric_contract=_contract("dispatch_ffn_combine_sglang"))

    # The strict key keeps them apart ...
    assert len({comparability.backend_comparison_key(mxfp8),
                comparability.backend_comparison_key(int8)}) == 2
    # ... and the sanctioned non-strict view puts them together, marked as such.
    groups = comparability.cross_numeric_groups([mxfp8, int8])
    assert len(groups) == 1
    group = groups[0]
    assert group["strict"] is False
    assert group["case_id"] == "MOE-001"
    assert group["numeric_paths"] == ["mxfp8", "w8a8"]
    assert group["reason"].startswith("cross-numeric-path comparison:")
    assert "not a same-condition comparison" in group["reason"]
    assert "activation mxfp8_e4m3 vs int8" in group["reason"]
    assert {member["task_id"] for member in group["members"]} == {mxfp8["task_id"],
                                                                 int8["task_id"]}

    # Same numeric path: nothing is being crossed, so no non-strict group exists.
    twin = deepcopy(mxfp8)
    twin["task_id"] = twin["task_id"] + "-twin"
    twin["backend_id"] = "megamoe_deepgemm_ascend"
    assert comparability.cross_numeric_groups([mxfp8, twin]) == []

    # A record that is not an accepted measurement never enters a cross group.
    assert comparability.cross_numeric_groups([mxfp8, {**int8, "status": "runtime_failed"}]) == []


def test_the_report_shows_the_numeric_path_and_the_non_strict_marker(
        run_report, task_for, manifest_for, record_for):
    """The report names each row's numeric path and marks a non-strict group."""
    tasks = [task_for("MOE-001", backend_id="alltoall_hccl", index=0),
             task_for("MOE-001", backend_id="fused_deep_moe_sglang", index=1)]
    manifest = manifest_for(tasks, run_id="numeric-report")
    rows = []
    for task, operator in zip(tasks, ("alltoallv_quant_gmm_cann",
                                      "dispatch_ffn_combine_sglang")):
        record = record_for(manifest, task)
        record["numeric_contract"] = _contract(operator)
        rows.append(record)
    rendered = run_report(tasks, rows, run_id="numeric-report").text
    comparison = rendered[rendered.index("## 5. Backend Comparison"):
                          rendered.index("## 6. EP Scalability")]
    assert "[mxfp8]" in comparison
    assert "[w8a8]" in comparison
    assert "Non-strict cross-numeric-path comparisons" in comparison
    assert "not a same-condition comparison" in comparison
    # Both rows are required to be in the section; the strict groups stay separate.
    assert comparison.count("Single Measurement") >= 2
