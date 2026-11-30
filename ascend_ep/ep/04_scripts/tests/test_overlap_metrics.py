"""The unified overlap metric layer: formulas, validation, rank merge and schema.

Nothing here needs a device: the numbers are synthetic and the point of the file is the
*contract* -- which formula, which verdict, which field, and that a missing measurement is
stated rather than invented.
"""
import json
from types import SimpleNamespace

import jsonschema
import pytest

from analysis import overlap as overlap_analysis
from common.registry import ROOT
from metrics import overlap
from schemas import result


def _schema():
    return json.loads((ROOT / "schemas/result-v1.json").read_text(encoding="utf-8"))


def _spec(**implementation):
    return SimpleNamespace(implementation=implementation)


# ------------------------------------------------------------------ formulas --

def test_formulas_are_the_spec():
    block = overlap.measured(8.0, 4.0, 12.0, 9.0)
    assert block["applicable"] is True
    assert block["status"] == "measured"
    assert block["measurement_method"] == "serial_vs_overlap"
    assert block["comm_only_ms"] == 8.0
    assert block["compute_only_ms"] == 4.0
    assert block["serial_ms"] == 12.0
    assert block["overlap_ms"] == 9.0
    # T_saved = T_serial - T_overlap
    assert block["saved_ms"] == 3.0
    # hiding ratio = saved / T_comm * 100
    assert block["communication_hiding_ratio"] == pytest.approx(3.0 / 8.0 * 100)
    # ideal overlap = min(T_comm, T_compute); efficiency = saved / ideal * 100
    assert block["overlap_efficiency"] == pytest.approx(3.0 / 4.0 * 100)
    # exposed communication = max(0, T_comm - saved)
    assert block["exposed_comm_ms"] == pytest.approx(5.0)
    # speedup = T_serial / T_overlap
    assert block["overlap_speedup"] == pytest.approx(12.0 / 9.0)
    assert block["timeline_overlap_ratio"] is None
    assert block["validation"] == "pass"
    assert block["reason"] is None


def test_serial_defaults_to_the_measured_phase_sum():
    block = overlap.measured(8.0, 4.0, overlap_ms=9.0)
    assert block["serial_ms"] == 12.0
    assert block["saved_ms"] == 3.0


def test_block_carries_exactly_the_spec_fields():
    timeline = overlap.timeline([(0, 10)], [(5, 15)])
    blocks = [
        overlap.measured(8.0, 4.0, 12.0, 9.0),
        overlap.timeline_only(timeline=timeline),
        overlap.not_measured("nothing measured"),
        overlap.not_exposed("fused, no timeline"),
        overlap.unsupported("no device"),
        overlap.not_applicable("no communication"),
    ]
    for block in blocks:
        assert set(overlap.BLOCK_FIELDS) <= set(block)
        assert set(block) - set(overlap.BLOCK_FIELDS) <= set(overlap.OPTIONAL_FIELDS)
        assert block["status"] in overlap.OVERLAP_STATUSES
        assert block["measurement_method"] in overlap.MEASUREMENT_METHODS
        assert block["validation"] in overlap.VALIDATIONS
    assert timeline["timeline_overlap_ratio"] == pytest.approx(50.0)


# ------------------------------------------------------- saved time / verdict --

def test_negative_saved_time_is_kept_raw():
    block = overlap.measured(10.0, 10.0, 20.0, 23.0)
    assert block["saved_ms"] == -3.0
    assert block["communication_hiding_ratio"] == pytest.approx(-30.0)
    assert block["overlap_efficiency"] == pytest.approx(-30.0)
    # exposed communication follows max(0, T_comm - saved) exactly, even with a negative
    # saving: the formula is not redefined for the sad case.
    assert block["exposed_comm_ms"] == pytest.approx(13.0)
    assert block["overlap_speedup"] == pytest.approx(20.0 / 23.0)
    assert block["validation"] == "no_overlap"
    assert "no communication time was hidden" in block["reason"]
    # the negative value survives into the schema-shaped record too
    assert json.loads(json.dumps(block))["saved_ms"] == -3.0


def test_zero_saving_is_no_overlap_with_a_zero_ratio():
    block = overlap.measured(10.0, 10.0, 20.0, 20.0)
    assert block["saved_ms"] == 0.0
    assert block["communication_hiding_ratio"] == 0.0
    assert block["validation"] == "no_overlap"


def test_hiding_beyond_the_theoretical_bound_is_an_anomaly():
    block = overlap.measured(10.0, 10.0, 20.0, 2.0)
    assert block["saved_ms"] == 18.0  # kept, not clamped to the bound
    assert block["validation"] == "anomaly"
    assert "theoretical bound" in block["reason"]
    assert block["communication_hiding_ratio"] == pytest.approx(180.0)
    assert block["overlap_efficiency"] == pytest.approx(180.0)
    assert block["exposed_comm_ms"] == 0.0


def test_a_tiny_bound_violation_within_tolerance_still_passes():
    block = overlap.measured(1000.0, 1000.0, 2000.0, 999.9999995)
    assert block["saved_ms"] > 1000.0
    assert block["validation"] == "pass"


@pytest.mark.parametrize("inputs", [
    (float("nan"), 10.0, 20.0, 15.0),
    (10.0, float("inf"), 20.0, 15.0),
    (10.0, 10.0, 20.0, -1.0),
    (0.0, 10.0, 10.0, 5.0),
])
def test_unusable_inputs_are_an_anomaly(inputs):
    block = overlap.measured(*inputs)
    assert block["validation"] == "anomaly"
    assert block["saved_ms"] is None
    assert block["reason"]


def test_missing_inputs_are_stated_never_invented():
    block = overlap.measured(comm_only_ms=10.0)
    assert block["status"] == "not_measured"
    assert block["measurement_method"] == "none"
    assert block["validation"] == "not_measured"
    assert block["comm_only_ms"] == 10.0  # what was measured is kept
    assert block["saved_ms"] is None
    assert block["communication_hiding_ratio"] is None
    assert "compute_only_ms was not measured" in block["reason"]
    assert overlap.measured()["saved_ms"] is None


def test_serial_below_overlap_is_named_in_the_reason():
    block = overlap.measured(10.0, 10.0, 20.0, 24.0)
    assert block["validation"] == "no_overlap"
    assert "T_serial" in block["reason"] and "below T_overlap" in block["reason"]
    assert block["saved_ms"] == -4.0


# -------------------------------------------------------------- constructors --

@pytest.mark.parametrize(("factory", "status", "applicable"), [
    (overlap.not_measured, "not_measured", True),
    (overlap.not_exposed, "not_exposed", True),
    (overlap.unsupported, "unsupported", False),
    (overlap.not_applicable, "not_measured", False),
])
def test_status_constructors(factory, status, applicable):
    block = factory("the recorded reason")
    assert block["status"] == status
    assert block["applicable"] is applicable
    assert block["measurement_method"] == "none"
    assert block["validation"] == "not_measured"
    assert block["reason"] == "the recorded reason"
    assert block["per_rank"] == []
    for field in (*overlap.INPUT_FIELDS, *overlap.DERIVED_FIELDS,
                  "timeline_overlap_ratio"):
        assert block[field] is None, field


def test_not_applicable_is_not_a_zero_measurement():
    block = overlap.not_applicable("a memory case runs no communication")
    assert block["applicable"] is False
    assert block["saved_ms"] is None
    assert block["communication_hiding_ratio"] is None


def test_timeline_only_has_no_phase_pair():
    detail = overlap.timeline([(0, 10), (5, 15)], [(8, 25), (30, 40)])
    block = overlap.timeline_only(timeline=detail)
    assert block["status"] == "measured"
    assert block["measurement_method"] == "profiler_timeline"
    assert block["timeline_overlap_ratio"] == pytest.approx(7.0 / 15.0 * 100)
    assert block["saved_ms"] is None
    assert block["profiler_trace"] == detail
    assert overlap.timeline_only()["status"] == "not_measured"


def test_per_rank_is_filled_from_the_rank_that_measured():
    block = overlap.measured(8.0, 4.0, 12.0, 9.0, rank=3)
    assert [entry["rank"] for entry in block["per_rank"]] == [3]
    assert block["per_rank"][0]["saved_ms"] == 3.0
    assert "rank" not in block


# ------------------------------------------------------------------ timeline --

def test_timeline_counts_overlapping_kernels_once():
    # Two communication kernels covering 0-10 and 5-15: the union is 0-15 (15), not the
    # 20 the two durations sum to.
    detail = overlap.timeline([(0, 10), (5, 15)], [(8, 25), (30, 40)])
    assert detail["comm_busy_ms"] == pytest.approx(15 / 1e6)
    assert detail["compute_busy_ms"] == pytest.approx((17 + 10) / 1e6)
    assert detail["overlap_ms"] == pytest.approx(7 / 1e6)
    assert detail["timeline_overlap_ratio"] == pytest.approx(7 / 15 * 100)
    assert detail["device_busy_ms"] == pytest.approx(35 / 1e6)
    assert detail["source"] == "profiler_timeline" and detail["unit"] == "ms"


def test_timeline_ratio_is_not_a_sum_of_durations():
    # Both communication kernels span the same 10 units: summing their durations would
    # give 20 and a 25% ratio, the union gives 10 and 50%.
    detail = overlap.timeline([(0, 10), (0, 10)], [(5, 15)])
    assert detail["comm_busy_ms"] == pytest.approx(10 / 1e6)
    assert detail["timeline_overlap_ratio"] == pytest.approx(50.0)
    assert detail["timeline_overlap_ratio"] != pytest.approx(5 / 20 * 100)


def test_timeline_without_communication_has_no_ratio():
    detail = overlap.timeline([], [(0, 10)])
    assert detail["timeline_overlap_ratio"] is None
    assert detail["overlap_ms"] == 0.0


def test_timeline_rejects_an_unknown_unit():
    with pytest.raises(ValueError):
        overlap.timeline([], [], unit="fortnights")


# ---------------------------------------------------------------- rank merge --

def test_merge_ranks_uses_the_rank_maximum_for_the_critical_path():
    blocks = {0: overlap.measured(10.0, 20.0, 30.0, 24.0),
              2: overlap.measured(12.0, 24.0, 36.0, 30.0)}
    merged = overlap.merge_ranks(blocks)
    assert merged["status"] == "measured"
    # the maximum of each measured input, not the mean (11 / 22 / 33 / 27)
    assert merged["comm_only_ms"] == 12.0
    assert merged["compute_only_ms"] == 24.0
    assert merged["serial_ms"] == 36.0
    assert merged["overlap_ms"] == 30.0
    assert merged["saved_ms"] == 6.0
    assert merged["communication_hiding_ratio"] == pytest.approx(50.0)
    assert merged["validation"] == "pass"
    # the average is reported next to it, per metric, so an imbalance stays visible
    assert merged["rank_max"]["comm_only_ms"] == 12.0
    assert merged["rank_average"]["comm_only_ms"] == pytest.approx(11.0)
    assert merged["rank_average"]["saved_ms"] == pytest.approx(6.0)
    assert [entry["rank"] for entry in merged["per_rank"]] == [0, 2]
    assert merged["per_rank"][0]["communication_hiding_ratio"] == pytest.approx(60.0)
    assert merged["per_rank"][1]["communication_hiding_ratio"] == pytest.approx(50.0)


def test_merge_ranks_excludes_and_names_a_rank_that_did_not_measure():
    blocks = {0: overlap.measured(10.0, 20.0, 30.0, 24.0),
              1: overlap.not_measured("rank 1 collected no timeline"),
              2: overlap.measured(12.0, 24.0, 36.0, 30.0)}
    merged = overlap.merge_ranks(blocks)
    assert merged["comm_only_ms"] == 12.0  # rank 1 contributes nothing, not 0
    assert merged["rank_max"]["comm_only_ms"] == 12.0
    assert "1 did not measure" in merged["reason"]
    assert len(merged["per_rank"]) == 3
    assert merged["per_rank"][1]["status"] == "not_measured"


def test_merge_ranks_without_any_measurement_states_it():
    merged = overlap.merge_ranks({0: overlap.not_measured("nothing"),
                                  1: overlap.not_exposed("no timeline")})
    assert merged["status"] == "not_measured"
    assert merged["saved_ms"] is None
    assert "per-rank status" in merged["reason"]
    empty = overlap.merge_ranks({})
    assert empty["status"] == "not_measured"
    assert "no per-rank overlap block" in empty["reason"]


def test_merge_ranks_accepts_pairs_and_ranked_blocks():
    first = overlap.measured(10.0, 20.0, 30.0, 24.0)
    second = overlap.measured(12.0, 24.0, 36.0, 30.0)
    by_pairs = overlap.merge_ranks([(1, second), (0, first)])
    by_rank = overlap.merge_ranks([{"rank": 0, **first}, {"rank": 1, **second}])
    assert by_pairs["comm_only_ms"] == by_rank["comm_only_ms"] == 12.0
    with pytest.raises(TypeError):
        overlap.merge_ranks([first])


def test_merge_ranks_keeps_the_per_rank_timeline_ratios():
    left = overlap.measured(10.0, 10.0, 20.0, 15.0,
                            timeline=overlap.timeline([(0, 10)], [(0, 5)]))
    right = overlap.measured(10.0, 10.0, 20.0, 15.0,
                             timeline=overlap.timeline([(0, 10)], [(0, 8)]))
    merged = overlap.merge_ranks({0: left, 1: right})
    assert merged["timeline_overlap_ratio"] == pytest.approx(80.0)  # the rank max
    assert merged["rank_average"]["timeline_overlap_ratio"] == pytest.approx(65.0)


# ------------------------------------------------------ declared vocabulary ----

def test_execution_type_and_overlap_mode_come_from_the_implementation_block():
    assert overlap.execution_type(_spec(type="native_fused")) == "native_fused"
    assert overlap.execution_type(_spec(type="made_up")) is None
    assert overlap.execution_type(SimpleNamespace()) is None
    assert overlap.execution_type(None) is None
    assert overlap.overlap_capability(_spec(
        overlap={"capability": True, "measurement_method": "serial_vs_overlap"})) is True
    assert overlap.overlap_capability(_spec(
        overlap={"capability": False, "measurement_method": "none"})) is False
    assert overlap.overlap_capability(SimpleNamespace()) is None
    assert overlap.overlap_mode(None) is None
    assert overlap.overlap_mode(_spec(type="native_framework")) == "none"
    assert overlap.overlap_mode(_spec(
        type="x", overlap={"overlap_mode": "serial"})) == "serial"
    assert overlap.overlap_mode(_spec(
        type="x", overlap={"capability": False, "measurement_method": "none"})) == "none"
    assert overlap.overlap_mode(_spec(
        type="x", overlap={"capability": True,
                           "measurement_method": "profiler_timeline"})) == "timeline_only"
    # `overlapped` needs a case that measures the serial/fused pair; without one the
    # operator's overlap can only be observed on a timeline.
    pair_spec = _spec(type="x", overlap={"capability": True,
                                         "measurement_method": "serial_vs_overlap"})
    pair_case = SimpleNamespace(id="FUSE-002")
    other_case = SimpleNamespace(id="FUSE-005")
    assert overlap.overlap_mode(pair_spec) == "timeline_only"
    assert overlap.overlap_mode(pair_spec, case=pair_case,
                                pair_cases={"FUSE-002"}) == "overlapped"
    assert overlap.overlap_mode(pair_spec, case=other_case,
                                pair_cases={"FUSE-002"}) == "timeline_only"


def test_runner_writes_the_implementation_block_defensively():
    """The record fields are built from the spec and never raise without one."""
    from common import runner
    from common.cases import catalog

    class Declared:
        spec = SimpleNamespace(implementation={
            "type": "native_fused",
            "overlap": {"capability": True, "measurement_method": "serial_vs_overlap"}})

    class NoOverlap:
        spec = SimpleNamespace(implementation={
            "type": "native_framework",
            "overlap": {"capability": False, "measurement_method": "none"}})

    class TimelineOnly:
        spec = SimpleNamespace(implementation={
            "type": "native_fused",
            "overlap": {"capability": True, "measurement_method": "profiler_timeline"}})

    class NoBlock:
        spec = SimpleNamespace()

    pair_case = catalog()["FUSE-002"]
    other_case = catalog()["FUSE-005"]
    overlap_case = catalog()["OVERLAP-001"]
    memory_case = catalog()["MEM-001"]

    assert runner._implementation(Declared())["type"] == "native_fused"
    assert runner._implementation(NoBlock()) is None
    assert runner._implementation(None) is None
    assert overlap.execution_type(Declared().spec) == "native_fused"
    assert runner._overlap_mode(Declared(), pair_case) == "overlapped"
    assert runner._overlap_mode(Declared(), other_case) == "timeline_only"
    assert runner._overlap_mode(NoOverlap(), pair_case) == "none"
    assert runner._overlap_mode(NoBlock(), pair_case) == "none"
    # a hardware baseline has no operator spec: only its overlap family claims a mode
    assert runner._overlap_mode(None, overlap_case) == "overlapped"
    assert runner._overlap_mode(None, memory_case) is None
    # the default block states the case instead of inventing a ratio
    assert runner._default_overlap(Declared(), pair_case)["status"] == "not_measured"
    assert runner._default_overlap(NoOverlap(), pair_case)["applicable"] is False
    # an operator whose overlap only exists on a timeline says exactly that
    assert runner._default_overlap(TimelineOnly(), pair_case)["status"] == "not_exposed"
    assert "timeline" in runner._default_overlap(TimelineOnly(), pair_case)["reason"]
    assert runner._default_overlap(None, overlap_case)["status"] == "not_measured"
    assert runner._default_overlap(None, memory_case)["applicable"] is False
    assert runner._default_overlap(None, memory_case)["saved_ms"] is None
    assert overlap.declared_measurement_method(Declared().spec) == "serial_vs_overlap"
    assert overlap.declared_measurement_method(TimelineOnly().spec) == "profiler_timeline"
    assert overlap.declared_measurement_method(NoBlock()) is None


def test_vocabularies_match_the_schema():
    properties = _schema()["properties"]
    block = properties["overlap"]
    assert set(overlap.BLOCK_FIELDS) == set(block["required"])
    assert set(overlap.OVERLAP_STATUSES) == set(block["properties"]["status"]["enum"])
    assert set(overlap.MEASUREMENT_METHODS) == set(
        block["properties"]["measurement_method"]["enum"])
    assert set(overlap.VALIDATIONS) == set(block["properties"]["validation"]["enum"])
    assert set(overlap.EXECUTION_TYPES) == set(properties["execution_type"]["enum"]) - {None}
    assert set(overlap.OVERLAP_MODES) == set(properties["overlap_mode"]["enum"]) - {None}


# ------------------------------------------------------------ analysis join ----

def test_analysis_points_only_measure_when_the_phases_exist(
        task_for, record_for, manifest_for):
    tasks = [task_for("FUSE-001", backend_id="alltoall_hccl", ep_size=8, device="npu", index=0),
             task_for("FUSE-002", backend_id="alltoall_hccl", ep_size=8, device="npu", index=1)]
    manifest = manifest_for(tasks, run_id="overlap-join")
    rows = [record_for(manifest, tasks[0], "passed", p50=12.0),
            record_for(manifest, tasks[1], "passed", p50=9.0)]

    withheld = overlap_analysis.points(rows)
    assert len(withheld) == 1
    assert withheld[0]["serial_latency_ms"] == 12.0
    assert withheld[0]["fused_latency_ms"] == 9.0
    assert withheld[0]["overlap"]["status"] == "not_measured"
    assert "no communication-only" in withheld[0]["overlap"]["reason"]
    assert withheld[0]["overlap"]["saved_ms"] is None

    rows[0]["overlap"] = overlap.measured(4.0, 8.0, 12.0, 9.0)
    measured = overlap_analysis.points(rows)
    block = measured[0]["overlap"]
    assert measured[0]["phase_task"] == tasks[0]["task_id"]
    assert block["status"] == "measured"
    assert block["comm_only_ms"] == 4.0 and block["compute_only_ms"] == 8.0
    assert block["serial_ms"] == 12.0 and block["overlap_ms"] == 9.0
    assert block["saved_ms"] == 3.0
    assert block["validation"] == "pass"


def test_analysis_points_reuses_the_fusion_join(task_for, record_for, manifest_for):
    """The detail list is exactly the fusion join: no pair, no overlap point."""
    tasks = [task_for("FUSE-001", backend_id="alltoall_hccl", ep_size=8, device="npu", index=0)]
    manifest = manifest_for(tasks, run_id="overlap-single")
    rows = [record_for(manifest, tasks[0], "passed", p50=12.0)]
    assert overlap_analysis.points(rows) == []


# ------------------------------------------------------------------- schema --

@pytest.fixture
def record(task_for, manifest_for):
    """A real result record, built without the operator registry (no spec needed)."""
    tasks = [task_for("COMM-001", index=0)]
    manifest = manifest_for(tasks, run_id="overlap-schema")
    return result(manifest, tasks[0], "passed")


def test_schema_validates_a_record_with_the_new_block(record):
    schema = _schema()
    record["overlap"] = overlap.measured(4.0, 8.0, 12.0, 9.0, rank=0)
    record["implementation"] = {
        "type": "communication_plus_gmm",
        "communication": {"implementation": "framework"},
        "compute": {"implementation": "shared_gmm"},
        "overlap": {"capability": True, "measurement_method": "serial_vs_overlap"},
        "dependencies": {"environment": "base", "lock_reference": ["torch"]},
        "validation": {"forward": True, "backward": True,
                       "router_weight_grad": True, "expert_weight_grad": True},
    }
    record["execution_type"] = "communication_plus_gmm"
    record["overlap_mode"] = "overlapped"
    jsonschema.validate(record, schema)
    # the block's own required keys are enforced, and every number may be null
    for block in (overlap.not_measured("nothing measured"),
                  overlap.not_exposed("no timeline"),
                  overlap.unsupported("no device"),
                  overlap.not_applicable("no communication"),
                  overlap.timeline_only(timeline=overlap.timeline([(0, 10)], [(4, 9)]))):
        jsonschema.validate({**record, "overlap": block}, schema)
    jsonschema.validate({**record, "overlap": None}, schema)
    # a hardware baseline carries no implementation block at all
    jsonschema.validate({**record, "implementation": None, "execution_type": None,
                         "overlap_mode": None}, schema)


def test_schema_rejects_an_unknown_status_or_mode(record):
    schema = _schema()
    guessed = {**record, "overlap": {**overlap.measured(4.0, 8.0, 12.0, 9.0),
                                     "status": "guessed"}}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(guessed, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**record, "overlap_mode": "sometimes"}, schema)


def test_schema_requires_the_derived_fields(record):
    schema = _schema()
    incomplete = overlap.measured(4.0, 8.0, 12.0, 9.0)
    incomplete.pop("saved_ms")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**record, "overlap": incomplete}, schema)


# ------------------------------------------------------------------- report --

def test_report_renders_the_unified_table_and_the_reasons(
        run_report, task_for, record_for, manifest_for):
    tasks = [task_for("FUSE-001", backend_id="alltoall_hccl", ep_size=8, device="npu", index=0),
             task_for("FUSE-002", backend_id="alltoall_hccl", ep_size=8, device="npu", index=1),
             task_for("COMM-001", backend_id="alltoall_hccl", ep_size=8, device="npu", index=2)]
    manifest = manifest_for(tasks, run_id="overlap-report")
    withheld = overlap.not_measured("no serial/overlap pair and no profiler timeline")
    rows = [record_for(manifest, tasks[0], "passed", p50=12.0,
                       extra={"overlap": overlap.measured(4.0, 8.0, 12.0, 9.0)}),
            record_for(manifest, tasks[1], "passed", p50=9.0),
            record_for(manifest, tasks[2], "passed", p50=1.0, extra={"overlap": withheld})]
    run = run_report(tasks, rows, run_id="overlap-report")
    section = run.text[run.text.index("## 7. Communication and Compute Overlap"):
                       run.text.index("## 8. Load Balance")]
    assert "### Unified overlap metrics" in section
    assert "Hiding ratio" in section and "Timeline ratio" in section
    assert "### Not measurable" in section
    assert "no serial/overlap pair and no profiler timeline" in section
    assert "different metrics" in section
    specialty = (run.destination / "overlap_analysis.md").read_text(encoding="utf-8")
    assert "## Not measurable, per task" in specialty
    assert "COMM-001" in specialty


def test_report_turns_a_parsed_timeline_into_a_profiler_timeline_row(
        run_report, task_for, record_for, manifest_for, tmp_path):
    from pathlib import Path

    tasks = [task_for("COMM-001", backend_id="alltoall_hccl", ep_size=8, device="npu", index=0)]
    manifest = manifest_for(tasks, run_id="overlap-timeline")
    task_id = tasks[0]["task_id"]
    folder = Path(tmp_path) / "overlap-timeline" / "profiling" / task_id
    (folder / "rank-0").mkdir(parents=True)
    (folder / "profile_manifest.json").write_text("{}", encoding="utf-8")
    # 10 us of communication (0-10) and 20 us of compute (5-25): the union/intersection is
    # 10 us of communication busy time with 5 us overlapping -> 50%.
    (folder / "rank-0" / "kernel_details.csv").write_text(
        "Kernel Name,Stream ID,Task Start Time(us),Task Duration(us)\n"
        "HcclSend,1,0,10\nMatMul,2,5,20\n", encoding="utf-8")
    rows = [record_for(manifest, tasks[0], "passed", p50=1.0, extra={
        "profiling_artifacts": [{"manifest": f"profiling/{task_id}/profile_manifest.json",
                                 "status": "passed"}]})]
    run = run_report(tasks, rows, run_id="overlap-timeline")
    section = run.text[run.text.index("## 7. Communication and Compute Overlap"):
                       run.text.index("## 8. Load Balance")]
    assert "### Unified overlap metrics" in section
    assert "profiler_timeline" in section
    assert "(rank 0, timeline)" in section
    assert "50%" in section  # 5 us intersection over 10 us communication busy time
    # a timeline row is measured evidence: it is not listed as withheld
    withheld = section[section.index("### Not measurable"):section.index("### Profiler evidence")]
    assert "timeline" not in withheld
