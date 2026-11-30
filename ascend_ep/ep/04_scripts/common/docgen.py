"""Generate every capability statement from the registry and the case catalog.

A README that repeats the capability matrix by hand drifts the moment a case or an
adapter changes.  This module is the single generator: it asks the scheduler what
each (operator, case) point actually is, then renders

* the per-operator ``## Benchmark contract`` bullets,
* the L1 / L2-serial / L2-native / L3 / L4 summary matrix,
* the full operator x case support table and the unsupported-reason table.

Nothing here decides support.  ``scheduler.status_for`` does; this only formats its
answer, so a README cannot disagree with the plan.
"""
from pathlib import Path

from common import scheduler
from common.case_spec import catalog
from common.registry import environment_assignments, hardware_family, registry

ROOT = Path(__file__).resolve().parents[1]

#: The configuration the documentation describes.  EP8 BF16 is the reference point
#: the READMEs already quote, so a reader can reproduce any row with
#: `python run_benchmark.py --config configs/ep8_bf16.yaml`.
REFERENCE_CONFIG = ROOT / "configs" / "ep8_bf16.yaml"

#: Statuses that mean "this point will be measured".
EXECUTABLE = ("not_run", "conditional", "executed", "running", "completed", "passed",
              "failed")

#: Documentation only: when a case is `not_applicable` purely because the reference
#: configuration does not select its scenario, re-evaluate it under a configuration
#: that does and report it as *conditional*.  This is what stops a dedup case from
#: looking unsupported on the operator that exists to run it.
CONDITION_PATCHES = {
    "dedup_mode": {"dedup": {"mode": "rank"}},
    "layer_dedup_mode": None,                     # resolved per case below
    "planner_enabled": {"load_balance": {"enabled": True}},
    "trace_replay_workload": {"workload": {"routing": "real_trace_replay"}},
}

_DEDUP_LAYER = {"rank_dedup_layer": "rank", "server_dedup_layer": "server"}


def _patch_for(case, spec):
    for name in case.applicability:
        if name == "layer_dedup_mode":
            layer = _DEDUP_LAYER.get(case.operation)
            return {"dedup": {"mode": layer}} if layer else None
        if name == "dedup_mode":
            # Re-evaluate under the mode this adapter actually implements, so a
            # server-dedup operator is documented against server dedup.
            capabilities = set(spec.capabilities)
            for mode in ("server", "rank"):
                if f"{mode}_dedup" in capabilities:
                    return {"dedup": {"mode": mode}}
            return {"dedup": {"mode": "rank"}}
        if name in CONDITION_PATCHES and CONDITION_PATCHES[name]:
            return CONDITION_PATCHES[name]
    return None


def _configs():
    from common.config import load_configs

    return load_configs(REFERENCE_CONFIG)


_PROFILE_CACHE = {}


def _configs_for(operator):
    """The configuration the documentation describes for one operator.

    The operator's own smoke profile wins: it is the configuration the adapter is
    *declared* to run with, so the matrix describes a real measurement instead of a
    generic EP8 workload the adapter rejects on capacity grounds (``mc2_dispatch_cann_v3``
    documents a 512-token ceiling, so against the reference workload every one of its
    rows would read "tokens per rank exceeds adapter capacity" and the matrix would claim
    nothing about it).  The table is loaded once per process; the reference config stays
    the fallback, and a broken profile table must never stop documentation generation.
    """
    if "table" not in _PROFILE_CACHE:
        try:
            from common import smoke_profile

            _PROFILE_CACHE["table"] = smoke_profile.load()
        except Exception:  # noqa: BLE001 - documentation must not crash on a bad profile
            _PROFILE_CACHE["table"] = None
    table = _PROFILE_CACHE["table"]
    profile = table.get(operator) if table is not None else None
    if profile is not None:
        return [profile.config]
    return _configs()


def _merge(base, patch):
    merged = dict(base)
    for key, value in patch.items():
        current = merged.get(key)
        merged[key] = {**current, **value} if isinstance(current, dict) else value
    return merged


def plan_for(operator, configs=None):
    """Every case for one operator, as ``{case_id: (status, reason)}``."""
    configs = configs or _configs_for(operator)
    base = configs[0]
    spec = registry()[operator]
    planned = {}
    for case_id, case in catalog().items():
        if case.alias_of is not None:
            continue
        cfg = scheduler.prepare_case(base, case)
        status, reason = scheduler.status_for(spec, case, cfg)
        if status == "not_applicable":
            patch = _patch_for(case, spec)
            if patch:
                patched = scheduler.prepare_case(_merge(base, patch), case)
                retry, retry_reason = scheduler.status_for(spec, case, patched)
                if retry in EXECUTABLE:
                    status, reason = "conditional", retry_reason or (
                        "only when " + ", ".join(f"{key}={value}"
                                                 for key, value in patch.items()))
        planned[case_id] = (status, reason)
    return planned


def plan_all(configs=None):
    """``{operator: {case_id: (status, reason)}}`` for every registered operator."""
    configs = configs or _configs()
    return {operator: plan_for(operator, configs) for operator in registry()}


BUCKETS = (
    ("L1", "L1 独立通信", lambda case: case.level == "L1"),
    ("L2S", "L2 串行组合", lambda case: case.level == "L2" and case.baseline_reference),
    ("L2N", "L2 原生融合", lambda case: case.level == "L2" and not case.baseline_reference),
    ("L3", "L3 完整 MoE", lambda case: case.level == "L3"),
    ("L4", "L4 路由器/规划/去重", lambda case: case.level == "L4"),
)

_ORDER = ("HW", "LINK", "EXEC", "MEM", "OVERLAP", "COMM", "FUSE", "MOE", "LAYER")


def _case_order(case_id):
    prefix, _, number = case_id.partition("-")
    return (_ORDER.index(prefix) if prefix in _ORDER else 99,
            int(number) if number.isdigit() else 0)


def _bucket_cases(bucket):
    return [case_id for case_id in sorted(catalog(), key=_case_order)
            if bucket(catalog()[case_id]) and catalog()[case_id].alias_of is None]


def runnable(planned, bucket):
    return [case_id for case_id in _bucket_cases(bucket)
            if planned.get(case_id, ("unsupported", None))[0] in EXECUTABLE
            and planned.get(case_id, ("", None))[0] != "conditional"]


def conditional(planned, bucket):
    return [case_id for case_id in _bucket_cases(bucket)
            if planned.get(case_id, ("", None))[0] == "conditional"]


def blocked(planned, bucket):
    return [(case_id, planned.get(case_id, ("unsupported", "not planned"))[1])
            for case_id in _bucket_cases(bucket)
            if planned.get(case_id, ("unsupported", None))[0] not in EXECUTABLE]


def summary_row(operator, planned):
    row = {"operator": operator}
    for key, _, bucket in BUCKETS:
        row[key] = runnable(planned, bucket)
        row[key + "_conditional"] = conditional(planned, bucket)
    return row


def _levels(case_ids):
    """``COMM-001, COMM-003`` or ``COMM-001..003`` only for a real run of three."""
    if not case_ids:
        return "—"
    groups = {}
    for case_id in case_ids:
        prefix, _, number = case_id.partition("-")
        groups.setdefault(prefix, []).append(int(number))
    parts = []
    for prefix in sorted(groups, key=lambda item: _ORDER.index(item) if item in _ORDER else 99):
        numbers = sorted(groups[prefix])
        run = [numbers[0]]
        pieces = []
        for number in numbers[1:]:
            if number == run[-1] + 1:
                run.append(number)
            else:
                pieces.append(run)
                run = [number]
        pieces.append(run)
        for piece in pieces:
            if len(piece) >= 3:
                parts.append(f"{prefix}-{piece[0]:03d}..{piece[-1]:03d}")
            else:
                parts.extend(f"{prefix}-{number:03d}" for number in piece)
    return ", ".join(parts)


def contract_bullets(operator, spec, planned):
    """The generated part of an operator README's benchmark contract."""
    bullets = []
    can = {key: runnable(planned, bucket) for key, _, bucket in BUCKETS}
    lines = [f"{label} {_levels(can[key])}" for key, label, _ in BUCKETS if can[key]]
    bullets.append("- **Cases it can run** (capability-level): "
                   + ("; ".join(lines) if lines else "none") + ".")

    cond = []
    for key, label, bucket in BUCKETS:
        for case_id in conditional(planned, bucket):
            reason = planned.get(case_id, (None, None))[1]
            cond.append(f"{case_id} ({label}): {reason}" if reason else f"{case_id} ({label})")
    if cond:
        bullets.append("- **Conditional cases** (runnable only under a matching "
                       "configuration): " + "; ".join(cond) + ".")

    gaps = []
    for key, label, bucket in BUCKETS:
        entries = blocked(planned, bucket)
        if entries:
            gaps.append(f"{label} " + ", ".join(case_id for case_id, _ in entries))
    bullets.append("- **Cases it cannot run**: " + ("; ".join(gaps) if gaps else "none") + ".")

    reasons = sorted({reason for key, _, bucket in BUCKETS
                      for _, reason in blocked(planned, bucket) if reason})
    if reasons:
        bullets.append("- **Why not**: " + "; ".join(reasons[:6])
                       + (" …" if len(reasons) > 6 else "") + ".")
    return bullets


#: Labels whose bullet is generated, and therefore replaced on every run.
GENERATED_LABELS = ("**Cases it can run**", "**Cases it cannot run**",
                    "**Conditional cases**", "**Why not**")


def contract_section(operator, spec, planned):
    return ["## Benchmark contract", ""] + contract_bullets(operator, spec, planned) + [""]


def _section_bounds(lines, heading):
    """``(start, end)`` line indices of ``heading``'s section, or ``(None, None)``.

    ``start`` is the heading line itself and ``end`` is the next top-level ``##`` heading
    (a ``###`` subsection never closes its parent), so the section owns everything up to
    the next section regardless of what it contains.
    """
    try:
        start = lines.index(heading)
    except ValueError:
        return None, None
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("## "):
            return start, index
    return start, len(lines)


def splice_section(text, lines, heading, keep=None):
    """Replace the generated section under ``heading``; leave the rest of the file alone.

    ``lines`` is the complete section, heading included.  A README that has the heading
    gets its body replaced (the section is *generated*, so a stale copy is dropped, not
    merged); a README that does not have it gets the section appended.  ``keep`` is the
    escape hatch used by the benchmark contract: every line it accepts survives inside the
    section, which is how hand-written correctness/timing prose stays put.

    Running the same splice twice is a no-op, and a section followed by more sections keeps
    exactly one blank line between them.
    """
    lines = list(lines)
    if lines and lines[0] == heading:              # the heading is ours, not content
        lines = lines[1:]
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    raw = text.splitlines()
    start, end = _section_bounds(raw, heading)
    if start is None:
        return text.rstrip() + "\n\n" + "\n".join([heading, ""] + lines) + "\n"
    kept = ([] if keep is None
            else [line for line in raw[start + 1:end] if keep(line)])
    while kept and not kept[0].strip():
        kept.pop(0)
    merged = [""] + lines + [""] + kept
    return "\n".join(raw[:start + 1] + merged + raw[end:]).rstrip() + "\n"


def splice_contract(text, section_lines):
    """Replace the generated bullets of ``## Benchmark contract``, keep the rest.

    Operator-specific prose (correctness, timing, registry constraints, source) is
    hand-written and stays; only the capability statements are generated.
    """
    return splice_section(
        text, section_lines, "## Benchmark contract",
        keep=lambda line: not (line.startswith("- ")
                               and any(label in line for label in GENERATED_LABELS)))


def splice_dependency(text, section_lines):
    """Replace (or append) the fully generated ``## Dependency Versions`` section."""
    return splice_section(text, section_lines, "## Dependency Versions")


def render_matrix(plans):
    """The operator x level summary table."""
    lines = ["| Operator | L1 | L2 Serial | L2 Native | L3 | L4 |",
             "|---|---|---|---|---|---|"]
    for operator in sorted(plans):
        row = summary_row(operator, plans[operator])
        cells = []
        for key in ("L1", "L2S", "L2N", "L3", "L4"):
            cell = _levels(row[key])
            if row[key + "_conditional"]:
                extra = _levels(row[key + "_conditional"])
                cell = f"{cell}（条件：{extra}）" if cell != "—" else f"（条件：{extra}）"
            cells.append(cell)
        lines.append(f"| `{operator}` | " + " | ".join(cells) + " |")
    return lines


def render_case_matrix(plans):
    """The full operator x case table with the support verdict."""
    lines = ["| Operator | Case | Level | Requires | Setup | Conditional | Support |",
             "|---|---|---|---|---|---|---|"]
    cases = catalog()
    for operator in sorted(plans):
        planned = plans[operator]
        for case_id in sorted(cases, key=_case_order):
            case = cases[case_id]
            if case.alias_of is not None or case.level == "L0":
                continue
            status, reason = planned.get(case_id, ("unsupported", "not planned"))
            support = ("yes" if status in EXECUTABLE and status != "conditional"
                       else "conditional" if status == "conditional" else
                       "no" if status == "unsupported" else status)
            requires = ", ".join(case.requires) or "—"
            setup = ", ".join(case.setup_requires) or "—"
            conditional = "; ".join(f"{cond} → {cap}"
                                    for cond, cap in case.conditional_requires) or "—"
            detail = support + (f"（{reason}）" if reason and support != "yes" else "")
            lines.append(f"| `{operator}` | {case_id} | {case.level} | {requires} | "
                         f"{setup} | {conditional} | {detail} |")
    return lines


def render_unsupported(plans):
    lines = ["| Operator | Case | Level | Reason |", "|---|---|---|---|"]
    cases = catalog()
    for operator in sorted(plans):
        for case_id in sorted(plans[operator], key=_case_order):
            case = cases.get(case_id)
            if case is None or case.level == "L0":
                continue
            status, reason = plans[operator][case_id]
            if status in EXECUTABLE:
                continue
            lines.append(f"| `{operator}` | {case_id} | {case.level} | {reason or '—'} |")
    return lines


# ---------------------------------------------------------------------------
# the operator matrix
# ---------------------------------------------------------------------------
#
# `operators/README.md` used to be a hand-written table of operator + API + level.
# That is not enough to decide whether a row may be quoted as evidence, so the
# generated matrix now also carries the backend family, the SoC/EP-size/dtype range
# the adapter declares, its numeric contract, its isolated Python environment, the
# dependencies that must be installed for it, and — separately — the *evidence class*
# behind its status.

#: Dependency ids each operator needs, from the manifest's own ``required_by``.
MANIFEST = ROOT / "dependencies" / "manifest.yaml"
#: The backend family an operator belongs to is declared once, by its smoke profile.
SMOKE_PROFILES = ROOT / "operators" / "smoke_profiles.yaml"

#: Where smoke runs write their reports; the latest one is the only NPU evidence
#: class a generated document can cite without a device.
SMOKE_ROOT = ROOT / "05_results" / "smoke"


def backend_families(path=None):
    """``{operator: backend family}`` from the smoke profile table."""
    import yaml

    path = Path(path) if path else SMOKE_PROFILES
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {operator: (entry or {}).get("family") or operator
            for operator, entry in (data.get("operators") or {}).items()}


def dependency_map(path=None):
    """``{operator: sorted dependency ids}`` derived from the manifest."""
    import yaml

    path = Path(path) if path else MANIFEST
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    mapping = {}
    for entry in data.get("dependencies") or ():
        for consumer in entry.get("required_by") or ():
            if isinstance(consumer, str) and consumer.startswith("operator:"):
                mapping.setdefault(consumer.split(":", 1)[1], set()).add(entry["id"])
    return {operator: sorted(ids) for operator, ids in mapping.items()}


def smoke_verdicts(root=None):
    """``{operator: {...}}`` from the newest ``smoke_report.json`` on disk, if any.

    Only a **real** smoke run leaves one of these files, so the evidence column can
    distinguish "an NPU run passed this operator" from "the registry says it is
    integrated".  A missing file yields an empty mapping, never a synthetic pass.
    """
    import json

    root = Path(root) if root else SMOKE_ROOT
    if not root.is_dir():
        return {}
    reports = sorted(root.glob("*/smoke_report.json"), key=lambda item: item.stat().st_mtime)
    if not reports:
        return {}
    path = reports[-1]
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    verdicts = {}
    for row in ((report.get("coverage") or {}).get("operators") or ()):
        operator = row.get("operator")
        if operator:
            verdicts[operator] = {"run_id": report.get("run_id") or path.parent.name,
                                  "bucket": row.get("bucket"),
                                  "case": row.get("case"),
                                  "at": report.get("finished_at") or report.get("started_at")}
    return verdicts


#: Evidence classes, weakest first.  A document must never let a stronger class be
#: implied by a weaker one: a static declaration is not a CPU run, a CPU run is not
#: an NPU run, and a historical report is not evidence for this revision.
EVIDENCE_CLASSES = ("none", "static", "historical", "npu_smoke", "npu_benchmark")


def evidence_for(operator, spec, smoke=None):
    """The strongest evidence class available for one operator in this revision."""
    smoke = smoke if smoke is not None else {}
    verdict = smoke.get(operator)
    if verdict and verdict.get("bucket") == "PASSED":
        return "npu_smoke", f"{verdict.get('run_id')} {verdict.get('case') or ''}".strip()
    if verdict:
        return "npu_smoke", (f"{verdict.get('run_id')}: {verdict.get('bucket')}")
    if spec.status == "historical_verified":
        return "historical", "ascendep reference revision; not re-run here"
    return "static", "declaration only"


def _declared(value, fallback="—"):
    if not value:
        return fallback
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value) or fallback
    return str(value)


#: Human labels for the level buckets.  The bucket keys are internal (`L2S`/`L2N`
#: distinguish the serial composition from the native fused API); a reader needs
#: that distinction spelled out.
LEVEL_LABELS = {"L1": "L1", "L2S": "L2 串行", "L2N": "L2 原生", "L3": "L3", "L4": "L4"}


def _soc_range(spec):
    """The SoC range an adapter declares, without inventing one it did not state."""
    families = sorted(spec.hardware_overrides())
    hardware = (spec.constraints or {}).get("hardware")
    parts = []
    if families:
        parts.append("按 SoC 细分：" + ", ".join(families))
    if hardware:
        parts.append("; ".join(str(item) for item in hardware))
    return "；".join(parts) if parts else "未声明（跟随依赖支持的 SoC）"


def _numeric(spec):
    contract = (spec.constraints or {}).get("numeric_contract")
    if not contract:
        return "bf16（默认路径）"
    if isinstance(contract, str):                      # a pre-refactor string claim
        return contract
    parts = [contract.get("path_class") or "custom"]
    for key in ("activation_dtype", "weight_dtype", "scale_format"):
        if contract.get(key):
            parts.append(f"{key.replace('_dtype', '')}={contract[key]}")
    return ", ".join(parts)


def _levels_for(planned):
    can = {key: runnable(planned, bucket) for key, _, bucket in BUCKETS}
    labels = [LEVEL_LABELS[key] for key, _, _ in BUCKETS if can[key]]
    return ", ".join(labels) if labels else "—"


def _l2_split(planned):
    serial = _levels(runnable(planned, BUCKETS[1][2]))
    native = _levels(runnable(planned, BUCKETS[2][2]))
    return f"串行 {serial} / 原生 {native}"


def implementation_cell(spec):
    """How the measured path is built: execution type / compute implementation."""
    block = spec.implementation or {}
    kind = block.get("type") or "未声明"
    compute = (block.get("compute") or {}).get("implementation") or "未声明"
    return f"`{kind}` / `{compute}`"


def overlap_cell(spec):
    """The declared overlap capability and how it is measured."""
    overlap = (spec.implementation or {}).get("overlap") or {}
    if not overlap:
        return "未声明"
    if not overlap.get("capability"):
        return "无（不适用）"
    return f"是 / `{overlap.get('measurement_method')}`"


def render_operator_matrix(specs, plans, dependencies=None, smoke=None, families=None):
    """The operator matrix: one row per adapter, with its evidence class."""
    dependencies = dependencies or {}
    families = families or {}
    lines = ["| 算子 | Backend | 入口 API | 执行类型 / 计算实现 | 重叠能力 / 测量方式 | 可执行层次 | "
             "L2 串行 / 原生 | SoC 范围 | EP Size | Dtype | 数值契约 | Python 环境 | 依赖 | "
             "实现状态 | 证据 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for operator in sorted(plans):
        spec = specs[operator]
        planned = plans[operator]
        level, detail = evidence_for(operator, spec, smoke)
        limits = spec.constraints or {}
        cells = [
            f"[`{operator}`]({operator}/README.md)",
            families.get(operator, "—"),
            f"`{spec.api}`",
            implementation_cell(spec),
            overlap_cell(spec),
            _levels_for(planned),
            _l2_split(planned),
            _soc_range(spec),
            _declared(limits.get("ep_sizes"), "every planned EP size"),
            _declared(limits.get("dtypes"), "bfloat16"),
            _numeric(spec),
            f"`{spec.environment}`",
            _declared(dependencies.get(operator)),
            f"`{spec.status}`",
            f"`{level}`" + (f" ({detail})" if detail else ""),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


#: The legend the generated matrix must carry: it is what makes the evidence column
#: readable, and what stops "integrated" from being read as "verified on this commit".
EVIDENCE_LEGEND = [
    "| 证据等级 | 含义 |",
    "|---|---|",
    "| `none` | 没有任何证据；只在注册表里出现。 |",
    "| `static` | 只有静态声明：YAML/Python 结构存在，计划可展开，**不含任何执行**。 |",
    "| `historical` | 继承 ascendep 参考版本的实测结论；**不是本 commit 的证据**。 |",
    "| `npu_smoke` | 本仓库在真实 NPU 上跑过该算子的 Smoke 用例（`05_results/smoke/*/smoke_report.json`）。 |",
    "| `npu_benchmark` | 本仓库在真实 NPU 上跑过完整 Benchmark 矩阵（`05_results/raw/*/`）。 |",
    "",
    "CPU/Gloo 双卡测试只证明框架接线，**不等于** NPU 算子测试通过；历史报告不能作为本次代码版本的实测证据。",
]


# ---------------------------------------------------------------------------
# the per-operator dependency section
# ---------------------------------------------------------------------------
#
# Every operator README used to carry its own prose copy of the pinned revisions, and it
# drifted the moment the manifest moved.  `## Dependency Versions` is generated from the
# manifest's `required_by` closure for the operator plus the operator's registry entry, so
# a README cannot claim a dependency (or a version) the installer does not use.
#
# Four rules decide the cells, because each one is a way the old prose lied:
#
# * the distribution and the import module are different things -- `deep-ep` installs the
#   distribution `ascend-deepep`, and `deep_ep` is only the module it exposes;
# * a version nobody declared is printed as `-` with the reason, never inferred from the
#   module name, the commit or the newest upstream release;
# * a dynamically versioned wheel says `dynamic (<scheme>)` and is never given a number;
# * container/host components are separated from dependencies this repository installs,
#   because "the image has torch 2.10.0" is verification, not an install step.

#: Dependencies the benchmark image provides even though the manifest marks them ``pip``:
#: the image defines their version and this repository only verifies what it observes.
CONTAINER_DEPENDENCIES = ("torch", "torch-npu")

#: The vendored ascendep adapter tree a README may call "vendored".
VENDOR_ROOT = ROOT / "operators" / "vendor" / "ascendep"

#: Platform-support verdicts; only the one-line compatibility note may quote this file.
PLATFORM_SUPPORT = ROOT / "dependencies" / "platform_support.yaml"


def _load_yaml(path):
    """The parsed YAML document, or ``{}`` when the file is absent."""
    import yaml

    path = Path(path)
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def manifest_document(path=None):
    """The parsed ``dependencies/manifest.yaml`` (empty when it is absent)."""
    return _load_yaml(path or MANIFEST)


def manifest_dependencies(path=None):
    """``{id: entry}`` for every dependency the manifest declares."""
    return {entry["id"]: entry
            for entry in (manifest_document(path).get("dependencies") or ())
            if isinstance(entry, dict) and entry.get("id")}


def native_api_rows(path=None):
    """The optional ``native_api_references`` block, as a list of rows.

    It records APIs that are a *source reference* rather than a pip dependency -- the
    op-plugin bindings reached through ``torch_npu`` -- and is empty until the manifest
    declares them, so the generator must not require it.
    """
    rows = manifest_document(path).get("native_api_references") or []
    return [row for row in rows if isinstance(row, dict)]


def required_dependencies(operator, entries=None):
    """The manifest entries whose ``required_by`` names ``operator:<id>``, sorted by id."""
    entries = manifest_dependencies() if entries is None else entries
    marker = f"operator:{operator}"
    required = [entry for entry in entries.values()
                if marker in (entry.get("required_by") or ())]
    return sorted(required, key=lambda entry: entry["id"])


def is_container_dependency(entry):
    """Whether the benchmark image or the host provides the dependency, not this repo."""
    return (entry.get("kind") == "host_provided"
            or entry.get("id") in CONTAINER_DEPENDENCIES)


def _short(commit, length=8):
    """An abbreviated object id, long enough to be greppable, short enough for a cell."""
    text = str(commit)
    return text if len(text) <= length else text[:length] + "…"


def distribution_cell(entry):
    """The installed distribution, which is NOT the import module unless declared so.

    A vendored tree is explicitly *not* presented as a distribution: it is adapter
    provenance that this repository verifies in place, and no pip command installs it.
    """
    package = entry.get("package") or {}
    check = entry.get("check") or {}
    name = package.get("distribution") or check.get("distribution")
    if name:
        return f"`{name}`"
    modules = package.get("modules") or entry.get("modules") or []
    listed = ", ".join(f"`{module}`" for module in modules)
    if entry.get("ownership") == "vendored":
        if listed:
            return (f"- (vendored adapter tree; module {listed}; "
                    f"not a runtime package)")
        return "- (vendored adapter tree; not a runtime package)"
    if modules:
        return f"- (no distribution declared; module {listed})"
    return "- (no distribution declared)"


def _dynamic_version_cell(package, check, entry):
    """``dynamic (<scheme>) ... (verify after install)`` -- never a guessed number."""
    scheme = (package.get("version_kind") or package.get("scheme")
              or check.get("version_kind") or check.get("scheme"))
    prefix = package.get("version_prefix") or ""
    commit = package.get("version_contains_commit") or entry.get("commit")
    expected = ""
    if prefix or commit:
        expected = f"; expect {prefix}{str(commit)[:8] if commit else '<commit>'}"
    return (f"dynamic ({scheme or 'scheme not declared'}{expected}) "
            f"(verify after install)")


def version_cell(entry):
    """The declared version; the installed distribution's version wins over the pin."""
    package = entry.get("package") or {}
    check = entry.get("check") or {}
    for declared in (package.get("version"), entry.get("version")):
        if declared is None or not str(declared).strip():
            continue
        if str(declared).strip().lower() == "dynamic":
            return _dynamic_version_cell(package, check, entry)
        return f"`{declared}`"
    return "- (no version declared)"


def commit_cell(entry):
    """The pinned source revision, with the release tag that named it when there is one."""
    commit = entry.get("commit")
    tag = entry.get("release_tag")
    if commit:
        cell = f"`{_short(commit)}`"
        return f"{cell} (tag `{tag}`)" if tag else cell
    if tag:
        return f"- (tag `{tag}`, no commit pinned)"
    return "- (no source commit declared)"


def environment_cell(entry, fallback=None):
    """The environment that installs the dependency, or the operator's own environment."""
    name = entry.get("environment") or fallback
    return f"`{name}`" if name else "- (no environment declared)"


def provider_cell(entry):
    """Who provides a container dependency: the image or the host deployment."""
    install = entry.get("install_spec") or {}
    provisioned = install.get("provisioned_by") or entry.get("provisioned_by")
    if provisioned:
        return {"container": "container image", "deployment": "deployment"}.get(
            provisioned, str(provisioned))
    owner = entry.get("manual_step_owner")
    if owner == "deployment":
        return "deployment"
    return "host image"


def platform_support(path=None):
    """``{dependency: {soc: verdict}}`` from ``dependencies/platform_support.yaml``."""
    return _load_yaml(path or PLATFORM_SUPPORT).get("dependencies") or {}


def _platform_note(spec, entries, support=None):
    """One line of platform-compatibility context; never a copy of the support table."""
    support = platform_support() if support is None else support
    parts = []
    hardware = (spec.constraints or {}).get("hardware") or ()
    if isinstance(hardware, str):
        hardware = (hardware,)
    families = []
    for declared in hardware:
        family = hardware_family(declared)
        if family and family not in families:
            families.append(family)
    if families:
        parts.append("adapter declares SoC "
                     + ", ".join(f"`{item}`" for item in families))
    grouped = {}
    for entry in entries:
        declared = support.get(entry["id"]) or support.get(entry.get("source_id")) or {}
        for soc, verdict in declared.items():
            if not isinstance(verdict, dict) or not verdict.get("status"):
                continue                      # `upstream` / `commit`: metadata, not a verdict
            key = (entry["id"], str(verdict["status"]),
                   bool(verdict.get("validation_required")))
            grouped.setdefault(key, []).append(soc)
    for (dependency, status, validation), socs in grouped.items():
        suffix = " (validate with a real run; not a blocker)" if validation else ""
        parts.append(f"`{dependency}` is `{status}` on {', '.join(socs)}{suffix}")
    if not parts:
        return ("- Platform compatibility: no per-SoC verdict recorded for this "
                "operator's dependencies. See `dependencies/platform_support.yaml`.")
    return ("- Platform compatibility: " + "; ".join(parts)
            + ". See `dependencies/platform_support.yaml`.")


def _operator_environment(spec):
    """The environment the operator runs in, resolved through the environment map."""
    try:
        _, assigned = environment_assignments()
    except (OSError, ValueError):
        return spec.environment or "-"
    return assigned.get(spec.id) or spec.environment or "-"


def _is_in_repo_adapter(operator, spec):
    """Whether this repository's adapter code calls a native API or dependency.

    The registry ``source`` then names the *native implementation* (op-plugin,
    ops-transformer, sgl-kernel-npu, ...), not an adapter artifact: the adapter is
    ``operators/<id>/backend.py``.  Two kinds of adapter keep the upstream URL as their
    own source instead: the vendored ascendep tree (the adapter *is* that tree) and a
    framework bridge (``communication.implementation == "framework"``, where the upstream
    is torch/distributed and the adapter is a thin binding).
    """
    implementation = spec.implementation or {}
    if implementation.get("type") not in ("native_fused", "communication_plus_gmm"):
        return False
    communication = implementation.get("communication") or {}
    if communication.get("implementation") == "framework":
        return False
    if "ascendep" in (spec.source or "") and VENDOR_ROOT.is_dir():
        return False
    return (ROOT / "operators" / operator / "backend.py").is_file()


def _native_source_bullet(row):
    """One native-API source reference (not a pip dependency)."""
    api = row.get("api") or "-"
    repository = row.get("repository")
    commit = row.get("commit")
    if repository and commit:
        text = f"- `{api}` — source reference `{repository}` at `{_short(commit)}`"
    elif repository:
        text = f"- `{api}` — source reference `{repository}` (commit not pinned)"
    elif commit:
        text = f"- `{api}` — source reference at `{_short(commit)}`"
    else:
        text = f"- `{api}` — source reference not declared"
    text += " (not a pip dependency)"
    note = (row.get("note") or "").strip().rstrip(".。")
    if note:
        text += f" — {note}"
    return text + "."


def verification_line(operator, spec, smoke=None):
    """One sentence of evidence class; a historical report never becomes a current run."""
    level, detail = evidence_for(operator, spec, smoke)
    status = f"registry status `{spec.status}`"
    if str(spec.status).startswith("blocked"):
        return (f"- `blocked` — {status}; "
                f"{spec.reason or 'the registry blocks this adapter'}. No execution is "
                f"planned for it.")
    if level == "historical":
        return (f"- `historical` — {status}; inherited from the ascendep reference "
                f"revision and **not** re-run on this commit.")
    if level == "npu_smoke":
        return (f"- `npu_smoke` — {status}; the newest local smoke report recorded "
                f"`{detail}`. A smoke pass is not a benchmark result.")
    if level == "npu_benchmark":
        return (f"- `npu_benchmark` — {status}; the newest local benchmark report "
                f"recorded `{detail}`.")
    if level in ("none", ""):
        return f"- `unverified` — {status}; no evidence class is recorded."
    return (f"- `static` — {status}; declaration only, no execution recorded for this "
            f"revision.")


def dependency_section(operator, spec, entries=None, native_rows=None, support=None,
                       smoke=None):
    """The generated ``## Dependency Versions`` section for one operator.

    Only ``dependencies/manifest.yaml`` (the pins), ``operators/registry.yaml`` (the
    adapter header) and the one-line platform note may contribute; nothing here is
    inferred from a module name or from a commit that the manifest does not declare.
    """
    entries = manifest_dependencies() if entries is None else entries
    required = required_dependencies(operator, entries)
    runtime = [entry for entry in required if not is_container_dependency(entry)]
    container = [entry for entry in required if is_container_dependency(entry)]
    rows = native_api_rows() if native_rows is None else native_rows
    references = [row for row in rows if row.get("operator") == operator]
    operator_environment = _operator_environment(spec)

    lines = [
        "## Dependency Versions",
        "",
        "_Generated by `python scripts/docgen.py --write`; edit `dependencies/manifest.yaml` "
        "or `operators/registry.yaml`, never this table._",
        "",
        "_This table is the normative dependency list for this operator; version prose "
        "elsewhere in this README is context, not the pin._",
        "",
        "### Adapter source",
    ]
    source = spec.source or ""
    vendor_path = VENDOR_ROOT.relative_to(ROOT).as_posix()
    vendored = bool(source and "ascendep" in source and VENDOR_ROOT.is_dir())
    in_repo_adapter = _is_in_repo_adapter(operator, spec)
    if in_repo_adapter:
        native_impl = f"`{source}`" if source else "not declared"
        native_pin = f"at `{spec.commit}`" if spec.commit else "(commit not pinned)"
        lines.append(
            f"- Source: in this repository: `operators/{operator}/backend.py`; the native "
            f"implementation is {native_impl} {native_pin} (see Runtime dependencies / "
            f"Native API source).")
    elif source and spec.commit:
        lines.append(f"- Source: `{source}` at commit `{spec.commit}`.")
    elif source:
        lines.append(f"- Source: `{source}` (commit not pinned).")
    elif spec.commit:
        lines.append(f"- Source: - (no upstream source declared); commit `{spec.commit}`.")
    else:
        lines.append("- Source: - (no upstream source declared).")
    if vendored:
        lines.append(f"- Vendored: yes (`{vendor_path}/`).")
    elif in_repo_adapter:
        lines.append("- Vendored: no (the adapter is implemented in this repository; the "
                     "upstream URL above is the native implementation, not an adapter "
                     "revision).")
    else:
        lines.append("- Vendored: no (the adapter source is upstream, not the vendored "
                     "ascendep tree).")
    lines.append("- Adapter revision is NOT a runtime dependency version.")

    lines += ["", "### Runtime dependencies"]
    if runtime:
        lines += ["| Dependency | Distribution | Version | Source commit | Environment |",
                  "|---|---|---|---|---|"]
        for entry in runtime:
            lines.append(f"| `{entry['id']}` | {distribution_cell(entry)} | "
                         f"{version_cell(entry)} | {commit_cell(entry)} | "
                         f"{environment_cell(entry, operator_environment)} |")
    else:
        lines.append("_No runtime dependency is declared for this operator._")
    lines += ["", f"Operator environment: `{operator_environment}` "
                  "(`dependencies/environments/map.yaml`).", ""]
    lines.append(_platform_note(spec, required, support))

    lines += ["", "### Container dependencies"]
    if container:
        lines += ["| Component | Provided by | Declared version |", "|---|---|---|"]
        for entry in container:
            lines.append(f"| `{entry['id']}` | {provider_cell(entry)} | "
                         f"{version_cell(entry)} |")
    else:
        lines.append("_No container-provided dependency is declared for this operator._")

    lines += ["", "### Native API source"]
    if references:
        lines += [_native_source_bullet(row) for row in references]
    else:
        lines.append(f"- Adapter API: `{spec.api or '-'}` (no separate native source "
                     f"revision declared).")

    lines += ["", "### Verification status", verification_line(operator, spec, smoke)]
    return lines + [""]

