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
from common.registry import registry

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


def splice_contract(text, section_lines):
    """Replace the generated bullets of ``## Benchmark contract``, keep the rest.

    Operator-specific prose (correctness, timing, registry constraints, source) is
    hand-written and stays; only the capability statements are generated.
    """
    lines = text.splitlines()
    try:
        start = lines.index("## Benchmark contract")
    except ValueError:
        return text.rstrip() + "\n\n" + "\n".join(section_lines) + "\n"
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("## "):
            end = index
            break
    kept = [line for line in lines[start + 1:end]
            if not (line.startswith("- ") and any(label in line for label in GENERATED_LABELS))]
    block = section_lines[1:]                     # drop the heading, it already exists
    while block and not block[-1].strip():
        block.pop()
    while kept and not kept[0].strip():
        kept.pop(0)
    merged = block + [""] + kept
    return "\n".join(lines[:start + 1] + merged + lines[end:]).rstrip() + "\n"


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

