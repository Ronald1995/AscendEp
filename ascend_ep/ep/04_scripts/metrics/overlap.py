"""The one definition of communication/compute overlap metrics.

## Four measured inputs, everything else derived

Every overlap block is built from at most four *measured* millisecond values:

============  ================  =================================================
field         symbol            meaning
============  ================  =================================================
``T_comm``    ``comm_only_ms``  the communication phase measured on its own
``T_compute`` ``compute_only_ms``  the compute phase measured on its own
``T_serial``  ``serial_ms``     the serial composition of the same two phases
``T_overlap`` ``overlap_ms``    the same work executed as one fused/concurrent phase
============  ================  =================================================

Nothing else is accepted as an input, and a value that was not measured stays
``None``: an absent measurement is never rendered as ``0`` and never guessed from a
latency ratio.  ``measured()`` degrades to a ``not_measured`` block -- naming exactly
which input is missing -- instead of inventing the missing number.

The formulas (all implemented once, in :func:`_derive`):

    saved_ms                   = T_serial - T_overlap
    communication_hiding_ratio = saved_ms / T_comm * 100
    ideal_overlap_ms           = min(T_comm, T_compute)
    overlap_efficiency         = saved_ms / ideal_overlap_ms * 100
    exposed_comm_ms            = max(0, T_comm - saved_ms)
    overlap_speedup            = T_serial / T_overlap
    timeline_overlap_ratio     = overlap(comm, compute) / comm_busy * 100

``saved_ms`` is kept **raw**: a fused run that is slower than the serial composition
reports a negative saved time, and neither the sign nor the value is ever clamped or
dropped.  The two ratios are expressed in percent points (``40.0`` means 40%).

## Two ratios that must never be merged

``communication_hiding_ratio`` compares two *phases* -- a serial run and a fused run --
and answers "how much of the communication-only time did the fused schedule hide".

``timeline_overlap_ratio`` comes from the device timeline: the union of the communication
kernels, the union of the compute kernels and their interval **intersection**
(:func:`timeline`, reusing :mod:`profiling.analyze_overlap`).  It is computed from
interval arithmetic, never by summing kernel durations, so two kernels that overlap each
other are counted once.  The two numbers answer different questions and a report must
never substitute one for the other.

## Status model

``applicable``
    ``True`` when the operator can overlap communication and compute at all.  A case
    that moves no communication, or runs no compute, has no overlap capability and is
    reported with ``applicable=False`` (``not_applicable``).
``status``
    ``measured``      a serial/overlap pair -- or a parsed profiler timeline -- exists;
    ``not_measured``  the capability exists but nothing measured it in this run;
    ``not_exposed``   fused execution exists but no timeline can be observed;
    ``unsupported``   the dependency or hardware cannot measure it.
``measurement_method``
    ``serial_vs_overlap`` for the phase pair, ``profiler_timeline`` for the interval
    timeline, ``none`` when nothing was measured.
``validation``
    ``pass``          the pair agrees with the theoretical bound;
    ``anomaly``       the pair contradicts itself: hiding beyond ``min(T_comm, T_compute)``,
                      or an input that is not a finite positive number;
    ``no_overlap``    ``saved_ms <= 0``: the fused run hid no communication time, and the
                      ratio is reported as computed (near zero, possibly negative);
    ``not_measured``  there is no serial/overlap pair to judge.

``no_overlap`` is the verdict for *any* non-positive saved time, including a negative
one: a fused run that is slower than the serial composition is a real measurement, not
an anomaly.  Such a pair also has ``T_serial < T_overlap``; the contradiction is named in
``reason`` rather than reclassified, because that is the honest reading of the
measurement.  ``anomaly`` is reserved for a value that violates the theoretical bound or
that is not a finite positive number.

## Rank critical path

A per-rank block is never averaged into a global one silently.  :func:`merge_ranks`
builds the global block from the **rank maximum** of each measured input (the rank that
gates the step) and recomputes the derived metrics from those maxima; the rank average is
kept next to it in ``rank_average`` and every rank's own numbers stay in ``per_rank``.
"""
import math

from profiling.analyze_overlap import intersection, length, union

#: ``status`` vocabulary.
OVERLAP_STATUSES = ("measured", "not_measured", "not_exposed", "unsupported")
#: ``measurement_method`` vocabulary.
MEASUREMENT_METHODS = ("serial_vs_overlap", "profiler_timeline", "none")
#: ``validation`` vocabulary.  ``not_measured`` means "there is no pair to judge".
VALIDATIONS = ("pass", "anomaly", "no_overlap", "not_measured")
#: ``implementation.type`` vocabulary (mirrored by ``schemas/result-v1.json``).
EXECUTION_TYPES = ("native_framework", "communication_plus_gmm", "native_fused",
                   "native_communication")
#: ``overlap_mode`` vocabulary (mirrored by ``schemas/result-v1.json``).
OVERLAP_MODES = ("none", "serial", "overlapped", "timeline_only")

#: The four measured inputs, in reading order.
INPUT_FIELDS = ("comm_only_ms", "compute_only_ms", "serial_ms", "overlap_ms")
#: Derived metrics, in reading order.
DERIVED_FIELDS = ("saved_ms", "communication_hiding_ratio", "overlap_efficiency",
                  "exposed_comm_ms", "overlap_speedup")
#: Every required field of an overlap block, in the order the spec lists them.
BLOCK_FIELDS = ("applicable", "status", "measurement_method", *INPUT_FIELDS,
                *DERIVED_FIELDS, "timeline_overlap_ratio", "per_rank", "profiler_trace",
                "validation")
#: Fields a block may carry in addition to :data:`BLOCK_FIELDS`.
OPTIONAL_FIELDS = ("reason", "rank_max", "rank_average")

#: Relative tolerance on the theoretical bound: a saving may not exceed
#: ``min(T_comm, T_compute)`` by more than this fraction before it is an anomaly.
BOUND_RELATIVE_TOLERANCE = 1e-6
#: Absolute floor of the same tolerance, so a tiny bound does not overflow the check.
BOUND_ABSOLUTE_TOLERANCE = 1e-9

#: Interval length per unit, relative to milliseconds.
_UNIT_PER_MS = {"ns": 1e6, "us": 1e3, "ms": 1.0}


# ----------------------------------------------------------------- helpers ----

def _number(value):
    """A finite float, or ``None``.

    Booleans and strings are not measurements: ``True`` is not ``1.0 ms`` and
    ``"1.5"`` was never read off a timer, so both are treated as absent.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) else None


def _usable(value):
    """A finite, strictly positive number -- the only kind of duration there is."""
    numeric = _number(value)
    return numeric is not None and numeric > 0


def _reason(*parts):
    """Join the non-empty parts of a reason into one sentence, or ``None``."""
    items = [str(part).strip() for part in parts if part and str(part).strip()]
    return "; ".join(items) if items else None


def _derive(comm_only_ms, compute_only_ms, serial_ms, overlap_ms):
    """Every derived metric plus the validation verdict for one measured pair.

    The four inputs must already be finite, positive numbers; :func:`measured` guarantees
    that, and ``merge_ranks`` checks it for the per-rank blocks it merges.  The formulas
    are the module's contract and are implemented only here.
    """
    saved = serial_ms - overlap_ms
    ideal = min(comm_only_ms, compute_only_ms)
    metrics = {
        "saved_ms": saved,
        "communication_hiding_ratio": (saved / comm_only_ms * 100) if comm_only_ms else None,
        "overlap_efficiency": (saved / ideal * 100) if ideal else None,
        "exposed_comm_ms": max(0.0, comm_only_ms - saved),
        "overlap_speedup": (serial_ms / overlap_ms) if overlap_ms else None,
    }
    tolerance = max(abs(ideal) * BOUND_RELATIVE_TOLERANCE, BOUND_ABSOLUTE_TOLERANCE)
    if saved > ideal + tolerance:
        reason = (f"saved time {saved:.6g} ms exceeds the theoretical bound "
                  f"min(T_comm, T_compute) = {ideal:.6g} ms: hiding beyond the bound")
        return {"metrics": metrics, "validation": "anomaly", "reason": reason}
    if saved <= 0:
        if serial_ms < overlap_ms:
            reason = (f"T_serial {serial_ms:.6g} ms is below T_overlap {overlap_ms:.6g} ms: "
                      f"the fused run was slower, so no communication time was hidden "
                      f"(saved_ms {saved:.6g} ms is kept as measured)")
        else:
            reason = (f"saved time is {saved:.6g} ms: the fused run hid no communication "
                      f"time, and no hiding ratio is claimed")
        return {"metrics": metrics, "validation": "no_overlap", "reason": reason}
    return {"metrics": metrics, "validation": "pass", "reason": None}


def _block(*, applicable, status, measurement_method, values=None, per_rank=None,
           profiler_trace=None, validation="not_measured", reason=None, rank_max=None,
           rank_average=None, rank=None):
    """Build one block with exactly :data:`BLOCK_FIELDS` (plus the optional fields).

    Every constructor funnels through this function, so a block can never be missing a
    required field and can never grow a field the schema does not describe.  ``rank``
    fills ``per_rank`` with this rank's own values; it is not stored as a block key.
    """
    if status not in OVERLAP_STATUSES:
        raise ValueError(f"unknown overlap status {status!r}")
    if measurement_method not in MEASUREMENT_METHODS:
        raise ValueError(f"unknown overlap measurement method {measurement_method!r}")
    if validation not in VALIDATIONS:
        raise ValueError(f"unknown overlap validation {validation!r}")
    block = {
        "applicable": bool(applicable),
        "status": status,
        "measurement_method": measurement_method,
        "comm_only_ms": None,
        "compute_only_ms": None,
        "serial_ms": None,
        "overlap_ms": None,
        "saved_ms": None,
        "communication_hiding_ratio": None,
        "overlap_efficiency": None,
        "exposed_comm_ms": None,
        "overlap_speedup": None,
        "timeline_overlap_ratio": None,
        "per_rank": list(per_rank or ()),
        "profiler_trace": profiler_trace,
        "validation": validation,
        "reason": reason,
    }
    for field in (*INPUT_FIELDS, *DERIVED_FIELDS, "timeline_overlap_ratio"):
        if isinstance(values, dict) and field in values:
            block[field] = values[field]
    if rank is not None and not block["per_rank"]:
        block["per_rank"] = [_rank_entry(rank, block)]
    if rank_max is not None:
        block["rank_max"] = dict(rank_max)
    if rank_average is not None:
        block["rank_average"] = dict(rank_average)
    return block


# ---------------------------------------------------------------- timeline ----

def timeline(comm_intervals=(), compute_intervals=(), unit="ns"):
    """Union/intersection arithmetic for one rank's device timeline.

    ``comm_intervals`` / ``compute_intervals`` are ``(start, end)`` pairs in ``unit``
    (the profiler's native unit is nanoseconds).  Each side is **unioned** first, so two
    kernels of the same category that overlap each other are counted once, and the
    intersection is then computed between the two disjoint interval lists.

    Returns the detail dict ``profiler_trace`` is made of, in milliseconds:

    ``comm_busy_ms``            length of the communication union
    ``compute_busy_ms``         length of the compute union
    ``overlap_ms``              interval intersection of the two unions
    ``device_busy_ms``          length of the union of both (device busy time)
    ``timeline_overlap_ratio``  ``overlap_ms / comm_busy_ms * 100``

    A missing communication timeline yields ``timeline_overlap_ratio=None``: there is no
    denominator, so the ratio is not 0.
    """
    factor = _UNIT_PER_MS.get(unit)
    if factor is None:
        raise ValueError(f"unsupported timeline unit {unit!r}")
    comm = union(list(comm_intervals or ()))
    compute = union(list(compute_intervals or ()))
    overlap = intersection(comm, compute)
    comm_busy = length(comm)
    compute_busy = length(compute)
    busy = length(union([*comm, *compute]))
    return {
        "source": "profiler_timeline",
        "unit": "ms",
        "comm_busy_ms": comm_busy / factor,
        "compute_busy_ms": compute_busy / factor,
        "overlap_ms": overlap / factor,
        "device_busy_ms": busy / factor,
        "timeline_overlap_ratio": (overlap / comm_busy * 100) if comm_busy else None,
    }


# ------------------------------------------------------------ constructors ----

def measured(comm_only_ms=None, compute_only_ms=None, serial_ms=None, overlap_ms=None, *,
             timeline=None, timeline_overlap_ratio=None, profiler_trace=None,
             per_rank=None, reason=None, rank=None):
    """A block backed by a measured serial/fused pair.

    ``T_serial`` is derived as ``T_comm + T_compute`` **only** when the caller measured
    the two phases separately and did not pass a serial measurement -- that composition
    is what the L0 overlap baseline measures.  If any of the three remaining inputs is
    absent the block degrades to ``not_measured`` and says which one is missing; the
    values that *were* measured are kept so nothing is dropped.

    ``timeline`` is the detail dict returned by :func:`timeline`; when it is supplied its
    ``timeline_overlap_ratio`` becomes the block's interval ratio and the dict itself is
    kept as ``profiler_trace``.

    ``rank`` names the rank that produced the numbers; it fills ``per_rank`` with this
    rank's own values (the shape :func:`merge_ranks` consumes) without adding a key to
    the block itself.
    """
    values, invalid = {}, []
    for name, raw in zip(INPUT_FIELDS, (comm_only_ms, compute_only_ms, serial_ms, overlap_ms)):
        value = _number(raw)
        if value is None and raw is not None:
            invalid.append(f"{name} is not a finite number")
        elif value is not None and value <= 0:
            # Every input is a duration: a zero or negative one was not measured.
            invalid.append(f"{name} must be a positive number of milliseconds")
            value = None
        values[name] = value
    if values["serial_ms"] is None and values["comm_only_ms"] is not None \
            and values["compute_only_ms"] is not None:
        values["serial_ms"] = values["comm_only_ms"] + values["compute_only_ms"]
    missing = [name for name in INPUT_FIELDS if values[name] is None]
    detail = dict(timeline or {})
    trace = profiler_trace if profiler_trace is not None else (detail or None)
    if invalid or missing:
        return _block(
            applicable=True, status="not_measured", measurement_method="none",
            values=values, per_rank=per_rank, profiler_trace=trace,
            # An input that exists but is not a usable duration is an anomaly, not a
            # missing measurement: the block keeps the reason and flags the data.
            validation="anomaly" if invalid else "not_measured",
            reason=_reason(*invalid, *(f"{name} was not measured" for name in missing),
                           reason,
                           "no serial/overlap pair exists, so no hiding ratio is claimed"),
            rank=rank)
    derived = _derive(values["comm_only_ms"], values["compute_only_ms"],
                      values["serial_ms"], values["overlap_ms"])
    ratio = timeline_overlap_ratio
    if ratio is None:
        ratio = detail.get("timeline_overlap_ratio")
    return _block(
        applicable=True, status="measured", measurement_method="serial_vs_overlap",
        values={**values, **derived["metrics"], "timeline_overlap_ratio": _number(ratio)},
        per_rank=per_rank, profiler_trace=trace,
        validation=derived["validation"], reason=_reason(derived["reason"], reason),
        rank=rank)


def timeline_only(*, timeline=None, timeline_overlap_ratio=None, profiler_trace=None,
                  per_rank=None, reason=None, rank=None):
    """A block backed only by a parsed profiler timeline (``profiler_timeline``).

    No serial/overlap pair was measured, so the four phase inputs stay ``None``: the only
    number is the interval intersection ratio.  ``validation`` is ``not_measured``
    because there is no pair to judge.
    """
    detail = dict(timeline or {})
    ratio = timeline_overlap_ratio
    if ratio is None:
        ratio = detail.get("timeline_overlap_ratio")
    ratio = _number(ratio)
    trace = profiler_trace if profiler_trace is not None else (detail or None)
    if ratio is None:
        return not_measured(_reason("no communication/compute interval timeline was "
                                    "supplied, so no timeline ratio exists", reason))
    return _block(
        applicable=True, status="measured", measurement_method="profiler_timeline",
        values={"timeline_overlap_ratio": ratio}, per_rank=per_rank, profiler_trace=trace,
        validation="not_measured",
        reason=_reason("serial/overlap phases were not measured: only the interval "
                       "timeline is reported", reason),
        rank=rank)


def not_measured(reason, *, applicable=True):
    """The capability exists, but nothing in this run measured it."""
    return _block(applicable=applicable, status="not_measured", measurement_method="none",
                  reason=str(reason))


def not_exposed(reason, *, applicable=True):
    """Fused execution exists, but no timeline can be observed."""
    return _block(applicable=applicable, status="not_exposed", measurement_method="none",
                  reason=str(reason))


def unsupported(reason, *, applicable=False):
    """The dependency or the hardware cannot measure overlap for this operator."""
    return _block(applicable=applicable, status="unsupported", measurement_method="none",
                  reason=str(reason))


def not_applicable(reason, *, applicable=False):
    """The operator has no communication/compute overlap capability at all."""
    return _block(applicable=applicable, status="not_measured", measurement_method="none",
                  reason=str(reason))


# -------------------------------------------------------------- rank merge ----

def _ranked(blocks):
    """``[(rank, block)]`` sorted by rank from a mapping, pairs or ranked blocks."""
    if blocks is None:
        return []
    if hasattr(blocks, "items"):
        items = list(blocks.items())
    else:
        items = []
        for item in blocks:
            if hasattr(item, "items"):
                if "rank" not in item:
                    raise TypeError("a per-rank overlap block must carry its 'rank'")
                items.append((item.get("rank"), item))
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                items.append((item[0], item[1]))
            else:
                raise TypeError("merge_ranks accepts {rank: block}, (rank, block) pairs "
                                "or blocks carrying a 'rank' key")
    pairs = [(rank, block) for rank, block in items if hasattr(block, "items")]
    return sorted(pairs, key=lambda pair: _rank_key(pair[0]))


def _rank_key(rank):
    try:
        return (0, int(rank), "")
    except (TypeError, ValueError):
        return (1, 0, str(rank))


def _status_summary(ranked):
    return ", ".join(f"rank {rank}: {block.get('status')}" for rank, block in ranked)


def _representative_status(ranked):
    statuses = {str(block.get("status")) for _rank, block in ranked
                if block.get("status") in OVERLAP_STATUSES}
    return statuses.pop() if len(statuses) == 1 else "not_measured"


def _rank_entry(rank, block):
    entry = {"rank": rank, "status": block.get("status"),
             "validation": block.get("validation")}
    for field in (*INPUT_FIELDS, *DERIVED_FIELDS, "timeline_overlap_ratio"):
        entry[field] = block.get(field)
    return entry


def _trace(ranked):
    """The first profiler detail a rank recorded, or ``None``."""
    for _rank, block in ranked:
        if block.get("profiler_trace") is not None:
            return block.get("profiler_trace")
    return None


def _mean(values):
    return sum(values) / len(values) if values else None


def merge_ranks(blocks):
    """Build the global block from per-rank blocks, keeping the rank critical path.

    ``blocks`` is ``{rank: block}``, a sequence of ``(rank, block)`` pairs, or a sequence
    of blocks carrying a ``rank`` key.  The global values are the **maximum** of each
    measured input over the ranks that measured it -- the rank that gates the step --
    and the derived metrics are recomputed from those maxima.  ``rank_average`` holds the
    mean of every per-rank metric and ``per_rank`` keeps every rank's own numbers, so an
    imbalance is visible instead of being averaged away.  A rank that did not measure is
    named in ``reason`` and excluded from the maxima, never treated as 0.
    """
    ranked = _ranked(blocks)
    if not ranked:
        return not_measured("no per-rank overlap block was supplied, so no rank critical "
                            "path can be merged")
    per_rank = [_rank_entry(rank, block) for rank, block in ranked]
    applicable = any(bool(block.get("applicable")) for _rank, block in ranked)
    measured_blocks = [(rank, block) for rank, block in ranked
                       if block.get("status") == "measured"]
    if not measured_blocks:
        return _block(
            applicable=applicable, status=_representative_status(ranked),
            measurement_method="none", per_rank=per_rank, profiler_trace=_trace(ranked),
            reason=(f"no rank measured overlap (per-rank status: {_status_summary(ranked)}); "
                    f"no global block is claimed"))
    incomplete = [rank for rank, block in measured_blocks
                  if not all(_usable(block.get(field)) for field in INPUT_FIELDS)]
    if incomplete:
        return _block(
            applicable=applicable, status="not_measured", measurement_method="none",
            per_rank=per_rank, profiler_trace=_trace(ranked),
            reason=(f"rank(s) {', '.join(str(rank) for rank in incomplete)} measured no "
                    f"complete serial/overlap pair, so no global block is derived; the "
                    f"per-rank values are kept"))
    maxima = {field: max(_number(block[field]) for _rank, block in measured_blocks)
              for field in INPUT_FIELDS}
    derived = _derive(maxima["comm_only_ms"], maxima["compute_only_ms"],
                      maxima["serial_ms"], maxima["overlap_ms"])
    ratios = [_number(block.get("timeline_overlap_ratio")) for _rank, block in measured_blocks]
    ratios = [ratio for ratio in ratios if ratio is not None]
    rank_max = {"comm_only_ms": maxima["comm_only_ms"],
                "compute_only_ms": maxima["compute_only_ms"],
                "serial_ms": maxima["serial_ms"], "overlap_ms": maxima["overlap_ms"],
                **derived["metrics"],
                "timeline_overlap_ratio": max(ratios) if ratios else None}
    rank_average = {}
    for field in (*INPUT_FIELDS, *DERIVED_FIELDS, "timeline_overlap_ratio"):
        values = [_number(block.get(field)) for _rank, block in measured_blocks]
        values = [value for value in values if value is not None]
        rank_average[field] = _mean(values)
    skipped = [rank for rank, block in ranked if block.get("status") != "measured"]
    return _block(
        applicable=applicable, status="measured", measurement_method="serial_vs_overlap",
        values={**maxima, **derived["metrics"],
                "timeline_overlap_ratio": rank_max["timeline_overlap_ratio"]},
        per_rank=per_rank, profiler_trace=_trace(ranked),
        validation=derived["validation"],
        reason=_reason(derived["reason"],
                       (f"rank(s) {', '.join(str(rank) for rank in skipped)} did not measure "
                        f"overlap and are excluded from the rank maximum")
                       if skipped else None),
        rank_max=rank_max, rank_average=rank_average)


# ------------------------------------------------------ declared vocabulary ----

def _implementation(spec):
    """The operator's ``implementation`` block, defensively, or ``{}``."""
    block = getattr(spec, "implementation", None)
    return block if isinstance(block, dict) else {}


def execution_type(spec):
    """``implementation.type`` of an operator spec, or ``None`` when undeclared."""
    value = _implementation(spec).get("type")
    return value if value in EXECUTION_TYPES else None


def overlap_capability(spec):
    """``implementation.overlap.capability``: ``True``/``False``, or ``None``."""
    mapping = _implementation(spec).get("overlap")
    if not isinstance(mapping, dict):
        return None
    value = mapping.get("capability")
    return value if isinstance(value, bool) else None


def declared_measurement_method(spec):
    """``implementation.overlap.measurement_method``, or ``None`` when undeclared.

    Only the three values of :data:`MEASUREMENT_METHODS` are returned: anything else is
    treated as undeclared rather than copied into a report.
    """
    mapping = _implementation(spec).get("overlap")
    method = mapping.get("measurement_method") if isinstance(mapping, dict) else None
    return method if method in MEASUREMENT_METHODS else None


def overlap_mode(spec, case=None, pair_cases=()):
    """The overlap mode a record of ``spec`` may claim, or ``None`` without a spec.

    The declaration wins: ``implementation.overlap.overlap_mode`` (or the legacy ``mode``
    key) when present, else the declared overlap capability.  An operator that declares
    the capability can only be reported as ``overlapped`` on a case that measures the
    serial composition *and* the fused entry point -- ``pair_cases`` names those cases and
    ``case`` is the one being recorded.  On any other case the operator's overlap can only
    be observed on a timeline, so the derived mode is ``timeline_only``.  Without a
    capability flag the derivation only ever produces ``timeline_only`` (a declared
    timeline hook) or ``none``: a richer mode is never invented.
    """
    if spec is None:
        return None
    implementation = _implementation(spec)
    mapping = implementation.get("overlap")
    declared = None
    if isinstance(mapping, dict):
        declared = mapping.get("overlap_mode") or mapping.get("mode")
    elif isinstance(mapping, str):
        declared = mapping
    if declared in OVERLAP_MODES:
        return declared
    capability = mapping.get("capability") if isinstance(mapping, dict) else None
    method = mapping.get("measurement_method") if isinstance(mapping, dict) else None
    if capability is True:
        if case is not None and getattr(case, "id", None) in set(pair_cases):
            return "overlapped"
        return "timeline_only"
    if capability is False:
        return "none"
    if method == "profiler_timeline":
        return "timeline_only"
    if isinstance(mapping, dict) and mapping.get("timeline"):
        return "timeline_only"
    if implementation.get("timeline"):
        return "timeline_only"
    return "none"
