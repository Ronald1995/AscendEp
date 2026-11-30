"""Section 7: Communication and Compute Overlap.

Three different kinds of evidence are never merged here:

1. the unified :mod:`metrics.overlap` block -- a measured serial/fused phase pair and the
   derived saving metrics (``saved_ms``, hiding ratio, efficiency, exposed communication,
   speedup);
2. what a parsed profiler artifact says about the device timeline (visible communication
   time, visible compute time, their interval intersection, and idle time), which is a
   *different* ratio from the phase-pair one.  It is exposed in the unified table as a
   ``profiler_timeline`` block of its own, so the two ratios sit side by side under
   different ``Measurement method`` values instead of being substituted for each other;
3. the latency ratio between a serial composition and a fused entry point.

The third is a benchmark-level gain.  It is **not** a measured overlap percentage, and
the report says so next to the number.  The second is a device-timeline measurement and
only exists when a profiler artifact was parsed.
"""
import math

from metrics import overlap as overlap_metrics
from reporting import empty
from reporting import formatting as F

#: A profiler-derived overlap needs at least this much visible communication time.
MIN_VISIBLE_NS = 1


TITLE = "Communication and Compute Overlap"

INTRO = ("Profiler evidence and latency-derived fusion gains are reported separately. "
         "`internal_overlap_ratio` stays `-` unless instrumentation measures it; the visible "
         "overlap is an interval intersection on the parsed device timeline, which is evidence "
         "only when the profiler actually recorded concurrent streams.")

#: The hard rule the report has to keep: two ratios, two questions.
SEPARATION = (
    "`Timeline ratio` and `Communication hiding ratio` are **different metrics** and are never "
    "merged or substituted. `Timeline ratio` = intersection(communication, compute) / "
    "communication busy time x 100, computed from interval unions and intersections -- never by "
    "summing kernel durations, so concurrent kernels are counted once. `Communication hiding "
    "ratio` = saved time / communication-only time x 100, from two separate phase measurements. "
    "The first exists only where a profiler timeline was parsed; the second only where a "
    "serial/overlap pair was measured. Where neither exists the cell is `-`, never `0`.")

#: How every number in the unified table is derived.
DEFINITIONS = (
    "`Saved` = T_serial - T_overlap, kept raw (a negative saving means the fused run was "
    "slower). `Hiding ratio` = saved / T_comm x 100. `Efficiency` = saved / "
    "min(T_comm, T_compute) x 100. `Exposed comm` = max(0, T_comm - saved). `Speedup` = "
    "T_serial / T_overlap. A saving above `min(T_comm, T_compute)` is kept and marked "
    "`anomaly`; a non-positive saving is `no_overlap`, with the ratio reported as computed.")


def render(ctx):
    return [f"## 7. {TITLE}", "", *body(ctx)]


def body(ctx):
    lines = [INTRO, ""]
    lines += ["### Unified overlap metrics", ""]
    lines += metrics_table(ctx)
    lines += validation_findings(ctx)
    lines += ["### Not measurable", ""]
    lines += not_measurable_summary(ctx)
    lines += ["### Profiler evidence", ""]
    lines += _profiler(ctx)
    lines += ["### Serial vs fused benchmark", ""]
    lines += _fusion(ctx)
    return lines


# ------------------------------------------------------------------ entries --

def _entries(ctx):
    """Every unified overlap block this run produced, in a stable order.

    Three sources, kept apart by their ``measurement_method``: the per-record block (a
    task that measured a serial/overlap pair itself, e.g. the L0 concurrency baseline),
    the ``analysis.overlap.points`` join of a serial/fused operator pair, and one
    ``profiler_timeline`` block per profiled rank that has a communication timeline.
    """
    entries = []
    for row in ctx.rows:
        block = row.get("overlap")
        if not isinstance(block, dict) or "status" not in block:
            continue
        entries.append({
            "label": str(row.get("task_id") or row.get("case_id") or F.MISSING),
            "case": row.get("case_id"), "backend": row.get("backend_id"),
            "block": block,
        })
    for point in ctx.analysis.get("overlap_details") or ():
        if not isinstance(point, dict):
            continue
        block = point.get("overlap")
        if not isinstance(block, dict) or "status" not in block:
            continue
        entries.append({
            "label": f"{point.get('fused_task') or F.MISSING} (serial "
                     f"{point.get('serial_task') or F.MISSING})",
            "case": point.get("case_id"), "backend": point.get("fused_backend"),
            "block": block,
        })
    entries += _timeline_entries(ctx)
    entries.sort(key=lambda entry: entry["label"])
    return entries


def _timeline_entries(ctx):
    """One ``profiler_timeline`` block per profiled rank that has a communication timeline.

    The numbers come from :func:`profiling.analyze_overlap.analyze`, which **unions** the
    communication and compute intervals per rank and **intersects** the two unions -- the
    ``visible_*_ns`` values are those union/intersection lengths, not summed kernel
    durations.  The unified block is built from them here so the timeline ratio appears in
    the same table as the phase-pair ratios, under its own measurement method.
    """
    entries = []
    for task, profiles in sorted((ctx.analysis.get("profiles") or {}).items()):
        for entry in profiles:
            manifest = entry.get("manifest")
            for rank, profile in sorted((entry.get("ranks") or {}).items()):
                block = _timeline_block(profile, manifest, rank)
                if block is None:
                    continue
                entries.append({"label": f"{task} (rank {rank}, timeline)", "case": None,
                                "backend": None, "block": block})
    return entries


def _timeline_block(profile, manifest, rank):
    """A ``profiler_timeline`` block for one parsed rank profile, or ``None``."""
    if not isinstance(profile, dict):
        return None
    comm_ns = _number(profile.get("visible_communication_ns"))
    if comm_ns is None or comm_ns <= 0:
        return None
    compute_ns = _number(profile.get("visible_compute_ns"))
    overlap_ns = _number(profile.get("visible_overlap_ns"))
    detail = {
        "source": "profiler_timeline", "unit": "ms", "manifest": manifest, "rank": rank,
        "comm_busy_ms": comm_ns / 1e6,
        "compute_busy_ms": compute_ns / 1e6 if compute_ns is not None else None,
        "overlap_ms": overlap_ns / 1e6 if overlap_ns is not None else None,
        "timeline_overlap_ratio": (overlap_ns / comm_ns * 100)
        if overlap_ns is not None else None,
    }
    return overlap_metrics.timeline_only(
        timeline=detail, rank=rank,
        reason=(f"parsed profiler artifact {manifest}: the communication and compute "
                f"intervals are unioned per rank and the two unions intersected"))


def _percent(value):
    """A metric already expressed in percent points (``40.0`` -> ``40%``)."""
    return F.MISSING if value is None else f"{F.number(value)}%"


def _number(value):
    """A finite float, or ``None``: a profiler cell that is not a number is not a value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _rank_value(block, key):
    """The ``saved_ms`` of ``rank_max`` / ``rank_average``, or the single rank's value."""
    aggregate = block.get(key)
    if isinstance(aggregate, dict):
        return aggregate.get("saved_ms")
    ranks = block.get("per_rank") or []
    if len(ranks) == 1 and isinstance(ranks[0], dict):
        return ranks[0].get("saved_ms")
    return None


def _trace(value):
    if isinstance(value, dict):
        return F.text(value.get("manifest") or value.get("artifact") or value.get("source"))
    return F.text(value)


# ------------------------------------------------------------------- tables --

def metrics_table(ctx):
    """The unified metric table: one row per block that actually measured something."""
    entries = [entry for entry in _entries(ctx) if entry["block"].get("status") == "measured"]
    if not entries:
        return ["_No task measured a serial/overlap phase pair or a parsed profiler timeline, "
                "so no overlap metric is reported here._", "", DEFINITIONS, ""]
    rows = []
    for entry in entries:
        block = entry["block"]
        rows.append([
            F.text(entry["label"]), F.text(block.get("measurement_method")),
            F.text(block.get("status")),
            F.number(block.get("comm_only_ms")), F.number(block.get("compute_only_ms")),
            F.number(block.get("serial_ms")), F.number(block.get("overlap_ms")),
            F.number(block.get("saved_ms")), _percent(block.get("communication_hiding_ratio")),
            _percent(block.get("overlap_efficiency")), F.number(block.get("exposed_comm_ms")),
            F.number(block.get("overlap_speedup")), _percent(block.get("timeline_overlap_ratio")),
            F.number(_rank_value(block, "rank_max")),
            F.number(_rank_value(block, "rank_average")),
            _trace(block.get("profiler_trace")),
        ])
    lines = F.table(("Operator / task", "Method", "Status", "T_comm ms", "T_compute ms",
                     "T_serial ms", "T_overlap ms", "Saved ms", "Hiding ratio",
                     "Efficiency", "Exposed comm ms", "Speedup", "Timeline ratio",
                     "Rank max saved ms", "Rank avg saved ms", "Profiler trace"), rows)
    lines += [DEFINITIONS, ""]
    lines += [SEPARATION, ""]
    return lines


def validation_findings(ctx):
    """Every measured block whose own validation is not a plain pass."""
    findings = [entry for entry in _entries(ctx)
                if entry["block"].get("status") == "measured"
                and entry["block"].get("validation") in {"anomaly", "no_overlap"}]
    if not findings:
        return []
    rows = [[F.text(entry["label"]), F.text(entry["block"].get("validation")),
             F.text(entry["block"].get("reason"))] for entry in findings]
    return ["### Overlap validation findings", "",
            *F.table(("Operator / task", "Validation", "Reason"), rows)]


def not_measurable_entries(ctx):
    """Blocks that carry no measurement, for the "not measurable" section."""
    return [entry for entry in _entries(ctx)
            if entry["block"].get("status") != "measured"]


def not_measurable_summary(ctx):
    """The reason table: *why* an overlap number is missing, grouped by reason."""
    entries = _entries(ctx)
    skipped = not_measurable_entries(ctx)
    if not entries:
        return ["_No result record carries an overlap block in this run, so there is neither a "
                "measured overlap nor a recorded reason for its absence._", ""]
    if not skipped:
        return ["_Every overlap point in this run was measured; no overlap number was "
                "withheld._", ""]
    groups = {}
    for entry in skipped:
        block = entry["block"]
        key = (str(block.get("status")), F.boolean(block.get("applicable")),
               str(block.get("reason") or F.MISSING))
        groups.setdefault(key, []).append(entry)
    rows = []
    for (status, applicable, reason), items in sorted(groups.items()):
        examples = F.join([item["label"] for item in items[:3]], separator=", ")
        if len(items) > 3:
            examples += f" (+{len(items) - 3} more)"
        rows.append([status, applicable, F.count(len(items)), reason, examples])
    lines = F.table(("Status", "Applicable", "Tasks", "Reason", "Examples"), rows)
    lines += ["`not_measured` means the capability exists but nothing in this run measured it; "
              "`not_exposed` means fused execution exists but no timeline can be observed; "
              "`unsupported` means the dependency or hardware cannot measure it. A case with "
              "no overlap capability at all is listed with `Applicable: no`. Neither a "
              "withheld status nor `Applicable: no` is a zero, and neither is a failed "
              "attempt.", ""]
    return lines


# ----------------------------------------------------------------- profiler --

def _profiler(ctx):
    profiles = ctx.analysis.get("profiles") or {}
    rows = []
    for task, entries in sorted(profiles.items()):
        for entry in entries:
            for rank, profile in sorted(entry["ranks"].items()):
                rows.append([
                    task, F.text(rank), F.text(entry["manifest"]),
                    _ns(profile.get("visible_communication_ns")),
                    _ns(profile.get("visible_compute_ns")),
                    _ns(profile.get("visible_overlap_ns")),
                    F.percent(profile.get("visible_overlap_ratio")),
                    _ns(profile.get("device_idle_ns")),
                    F.percent(profile.get("device_idle_ratio")),
                    _ns(profile.get("unoverlapped_communication_ns")),
                    F.text(profile.get("internal_overlap_ratio")),
                ])
    if not rows:
        return _no_profiler(ctx)
    lines = F.table(("Task", "Rank", "Artifact", "Visible comm ms", "Visible compute ms",
                     "Visible overlap ms", "Visible overlap ratio", "Device idle ms",
                     "Device idle ratio", "Unoverlapped comm ms", "Internal overlap ratio"),
                    rows)
    parse_errors = ctx.analysis.get("profile_parse_errors") or []
    if parse_errors:
        lines += [f"{len(parse_errors)} profiler artifact(s) could not be parsed: "
                  + F.join([f"{item['artifact']} ({item['reason']})" for item in parse_errors[:5]])
                  + ".", ""]
    lines += ["`Visible overlap ratio` = intersection(communication, compute) / visible "
              "communication time on that rank. `Device idle ratio` = idle time / observed span. "
              "Both are per rank: an aggregate would hide the rank that gates the step. This "
              "ratio is the timeline quantity of the hard rule above, not the phase-pair hiding "
              "ratio of the unified table.", ""]
    return lines


def _no_profiler(ctx):
    profiling_enabled = any(
        (((row.get("config") or {}).get("profiling") or {}).get("enabled"))
        for row in ctx.rows)
    artifacts = [artifact for row in ctx.rows for artifact in (row.get("profiling_artifacts") or ())]
    causes = ["No successful profiling artifact was parsed for this run."]
    causes.append("Profiling was " + ("enabled" if profiling_enabled else "not enabled")
                  + " in the task configuration"
                  + (" and the `profile` stage did not produce a parsable artifact."
                     if profiling_enabled else "; the profile stage was not executed."))
    if artifacts:
        failed = [item for item in artifacts if item.get("status") != "passed"]
        causes.append(f"{len(artifacts)} artifact record(s) exist, {len(failed)} of them from a "
                      f"non-passing attempt.")
    required = ["Enable profiling in the configuration (`benchmark.profiling.enabled: true`).",
                "Execute `python run_benchmark.py profile --run-id <RUN_ID> --cases <CASES>` after "
                "a passing measurement exists.",
                "Make sure the collected trace can be parsed (`kernel_details.csv` or the "
                "supported export formats)."]
    alternatives = []
    fusion = ctx.analysis.get("fusion") or []
    if fusion:
        alternatives.append(f"{len(fusion)} serial/fused latency comparison(s) are available and "
                            f"are reported in section 7.2.")
    else:
        alternatives.append("No serial/fused pair was measured either.")
    latencies = [row for row in ctx.rows if (row.get("latency") or {}).get("p50")]
    if latencies:
        alternatives.append(f"{len(latencies)} task(s) carry measured P50/P95 latencies; they "
                            f"describe duration, not concurrency.")
    return empty.section(
        "Why Device-Level Overlap Is Not Reported",
        level=4,
        findings="No profiler artifact was collected or parsed, so no claim is made about "
                 "device-level communication/compute overlap.",
        causes=causes, required=required, alternatives=alternatives,
        conclusion="The report cannot state that communication and compute overlap in this run. "
                   "A fused-latency gain, where present, is reported separately and is not the "
                   "same quantity.")


def _fusion(ctx):
    fusion = ctx.analysis.get("fusion") or []
    if not fusion:
        return ["_No serial/fused pair was measured under the same conditions, so no fusion gain "
                "is reported._", ""]
    rows = []
    for point in fusion:
        rows.append([F.text(point["fused_task"]), F.text(point["serial_task"]),
                     F.text(point["baseline_type"]),
                     F.number(point["serial_latency_ms"]), F.number(point["fused_latency_ms"]),
                     F.number(point["fusion_speedup"]),
                     F.percent(point["total_time_saving_ratio"]),
                     F.text(point.get("internal_overlap_ratio"))])
    lines = F.table(("Fused task", "Serial reference", "Baseline type", "Serial P50 ms",
                     "Fused P50 ms", "Fusion speedup", "Total time saving",
                     "Internal overlap ratio"), rows)
    lines += ["`Fusion speedup` = serial P50 / fused P50. It is a latency-derived benchmark "
              "result: a 1.5x speedup does **not** mean 33% of device time overlapped, because "
              "the serial reference and the fused point are two separate measurements.", ""]
    return lines


def _ns(value):
    if value is None:
        return F.MISSING
    return F.number(value / 1e6)
