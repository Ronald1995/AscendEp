"""Overlap details for the report: the serial/fused join, one point at a time.

The join itself lives in :func:`analysis.comparison.fusion` -- the same conditions, the
same ``FUSE-001``/``FUSE-002`` (and ``FUSE-003``/``FUSE-004``) pairing rule, the same
comparability gate.  This module only adds what a *unified* overlap block needs and the
fusion verdict does not carry: the communication-only and compute-only phases.

Those two numbers are the whole point: a serial latency and a fused latency alone give a
speedup, not a hiding ratio.  When no record of the pair measured a communication-only
and a compute-only phase -- which is the normal case for an operator-level fused case --
the point is reported as ``not_measured`` with the reason stated.  Nothing is guessed
from the latency ratio.
"""
from analysis.comparison import fusion
from metrics import overlap as overlap_metrics


def _measured_phases(row):
    """``(comm_only_ms, compute_only_ms)`` a record genuinely measured, else ``(None, None)``.

    The unified block is read first; the ``latency`` block is the legacy home of the same
    two numbers in an older overlap record, so it is accepted as a fallback.
    """
    if not isinstance(row, dict):
        return None, None
    block = row.get("overlap")
    if isinstance(block, dict):
        comm, compute = block.get("comm_only_ms"), block.get("compute_only_ms")
        if comm is not None and compute is not None:
            return comm, compute
    latency = row.get("latency") or {}
    if isinstance(latency, dict):
        comm, compute = latency.get("comm_only_ms"), latency.get("compute_only_ms")
        if comm is not None and compute is not None:
            return comm, compute
    return None, None


def _phases_for_pair(serial_row, fused_row):
    """``(comm_only_ms, compute_only_ms, task_id)`` for a pair, preferring the reference.

    The serial reference is asked first: its own ``comm_only_ms``/``compute_only_ms`` are
    the phases whose sum is the serial latency the fusion join uses, so the four inputs of
    the block come from one measurement whenever that measurement exists.  The fused
    record is only consulted when the reference measured no phases at all, and the task
    the numbers came from is recorded with the point.
    """
    for row in (serial_row, fused_row):
        comm, compute = _measured_phases(row)
        if comm is not None and compute is not None:
            return comm, compute, (row or {}).get("task_id")
    return None, None, None


def _missing_reason(point):
    return (f"the '{point.get('serial_task')}' / '{point.get('fused_task')}' pair measured "
            f"a serial and a fused latency, but no communication-only and compute-only "
            f"phase: the time a fused schedule hides cannot be separated from the latency "
            f"ratio, so no hiding ratio is claimed")


def points(rows):
    """One overlap detail per measured serial/fused pair.

    Each entry is the fusion point extended with:

    ``overlap``
        a :mod:`metrics.overlap` block -- ``measured`` only when the pair (or the serial
        reference) really measured ``comm_only_ms`` and ``compute_only_ms``, otherwise a
        ``not_measured`` block naming that missing input;
    ``case_id`` / ``serial_case_id``
        the case identity of each side of the pair, so a report row is readable without
        re-reading the result records;
    ``phase_task``
        the task whose record supplied ``comm_only_ms``/``compute_only_ms`` (``None`` when
        no record of the pair measured them);
    ``execution_type`` / ``overlap_mode``
        the operator's declared implementation, copied from the result records when the
        run recorded them.
    """
    rows = [row for row in (rows or ()) if isinstance(row, dict)]
    by_task = {row.get("task_id"): row for row in rows if row.get("task_id")}
    output = []
    for point in fusion(rows):
        serial_row = by_task.get(point.get("serial_task"))
        fused_row = by_task.get(point.get("fused_task"))
        comm_only, compute_only, phase_task = _phases_for_pair(serial_row, fused_row)
        serial_ms = point.get("serial_latency_ms")
        fused_ms = point.get("fused_latency_ms")
        if comm_only is not None and compute_only is not None \
                and serial_ms is not None and fused_ms is not None:
            block = overlap_metrics.measured(
                comm_only, compute_only, serial_ms, fused_ms,
                reason=(f"serial reference '{point.get('serial_task')}' and fused "
                        f"'{point.get('fused_task')}' joined by analysis.comparison.fusion "
                        f"({point.get('baseline_type')}); T_comm/T_compute measured on "
                        f"'{phase_task}'"))
        else:
            block = overlap_metrics.not_measured(_missing_reason(point))
        record = fused_row or serial_row or {}
        output.append({
            **point,
            "case_id": record.get("case_id"),
            "serial_case_id": (serial_row or {}).get("case_id"),
            "execution_type": record.get("execution_type"),
            "overlap_mode": record.get("overlap_mode"),
            "phase_task": phase_task,
            "overlap": block,
        })
    return output
