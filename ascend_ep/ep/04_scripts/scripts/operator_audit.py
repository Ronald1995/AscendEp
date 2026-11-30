"""Audit every operator's *measured* implementation path, from the code.

    python scripts/operator_audit.py                 # write both reports
    python scripts/operator_audit.py --check         # fail when the audit is stale
    python scripts/operator_audit.py --json PATH     # also write the machine form

The registry says what an operator *claims*: execution type, communication
implementation, compute implementation, overlap capability.  This script reads the
adapter (and, when the adapter delegates to the vendored upstream demo, that demo) and
checks the claim against the code that actually runs in the timed block.  It answers
three questions the capability matrix cannot:

* does the measured path still contain a per-expert ``F.linear`` loop?
* does a ``shared_gmm`` claim really reach ``torch_npu.npu_grouped_matmul``?
* does a ``native_experts`` claim really call the framework's own expert module?

Nothing here executes a device operation: the evidence class stays whatever the
registry/result files support.  A static PASS means "the code path is the declared
kind", never "the operator was measured on an NPU".
"""
import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml                                                          # noqa: E402

from common.registry import registry                                  # noqa: E402

OPERATORS = ROOT / "operators"
VENDORED = OPERATORS / "vendor" / "ascendep"
REPORTS = ROOT.parent.parent / "reports"

#: A call is a matmul on an expert's weight when the callee ends in one of these names.
LINEAR_NAMES = ("linear", "Linear")
#: Calls that prove the shared standard GMM is reached.
GMM_NAMES = ("npu_grouped_matmul", "grouped_matmul", "grouped_linear", "expert_forward",
             "gmm1", "gmm2")
#: Calls/attributes that prove a native expert module is reached.
NATIVE_EXPERT_NAMES = ("TEGroupedMLP", "GroupedMLP", "SequentialMLP", "InferenceGroupedMLP")
#: Modules/symbols that are a framework's own expert implementation even when the
#: class name differs from Megatron's (MindSpeed's overlap layer is the example).
NATIVE_EXPERT_TOKENS = NATIVE_EXPERT_NAMES + (
    "MoELayerOverlap", "group_mlp_forward", "MindSpeedMOE", "mindspeed.megatron_adaptor")
#: Calls that prove a fused native operator is reached.
FUSED_NAMES = ("npu_alltoallv_gmm", "npu_alltoallv_quant_gmm", "npu_gmm_alltoallv",
               "moe_distribute", "dispatch_ffn_combine", "fused_deep_moe",
               "mega_moe", "fp8_fp4_mega_moe", "ep_gmm_fused", "all2all_experts_forward_fn",
               "chunkmoe_experts_forward_fn", "get_domino_experts_forward_fn",
               "combine_add_rms_norm", "DispatchLinear", "CombineLinear", "MegaMoE")
#: The CPU FP32 oracle may use a plain per-expert Linear: it is not a performance path.
ORACLE_FILES = ("baselines/reference/experts.py",)
#: Pre-flight checks may sweep the experts with a plain Linear outside the timed block
#: (an activation-range pre-check is the documented case).  They are reported, never
#: counted as a performance-path loop.
PRECHECK_PREFIXES = ("check_", "validate_", "precheck_", "reference_")


def _dotted(node):
    """Dotted spelling of an attribute/name expression, or ``None``."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


class Scan(ast.NodeVisitor):
    """Collect the calls that decide how an operator's measured path is built."""

    def __init__(self):
        self.function = "<module>"
        self.loop_depth = 0
        self.linear = []            # (line, dotted callee, function, in_loop)
        self.gmm = []               # (line, dotted callee)
        self.native_experts = []    # (line, name)
        self.fused = []             # (line, dotted callee)
        self.demo_methods = []      # (line, dotted callee)  demo.forward / expanded_forward
        self.ops = []               # (line, dotted name)    torch.ops.* / getattr op names
        self.classes = {}           # class name -> set(method names)
        self._class = None

    def visit_ClassDef(self, node):
        previous, self._class = self._class, node.name
        self.classes.setdefault(node.name, set())
        self.generic_visit(node)
        self._class = previous

    def visit_FunctionDef(self, node):
        if self._class is not None:
            self.classes.setdefault(self._class, set()).add(node.name)
        previous, self.function = self.function, f"{self._class + '.' if self._class else ''}{node.name}"
        self.generic_visit(node)
        self.function = previous

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_For(self, node):
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1

    visit_AsyncFor = visit_For

    def visit_ImportFrom(self, node):
        module = node.module or ""
        names = [alias.name for alias in node.names]
        if any(token in module or token in name
               for token in NATIVE_EXPERT_TOKENS for name in names + [module]):
            self.native_experts.append((getattr(node, "lineno", 0),
                                        f"from {module} import {', '.join(names)}"))
        self.generic_visit(node)

    def visit_Import(self, node):
        for alias in node.names:
            if any(token in alias.name for token in NATIVE_EXPERT_TOKENS):
                self.native_experts.append((getattr(node, "lineno", 0), f"import {alias.name}"))
        self.generic_visit(node)

    def visit_Call(self, node):
        name = _dotted(node.func) or ""
        tail = name.rsplit(".", 1)[-1]
        line = getattr(node, "lineno", 0)
        if tail in LINEAR_NAMES:
            self.linear.append((line, name, self.function, self.loop_depth > 0))
        if any(part in name for part in GMM_NAMES):
            self.gmm.append((line, name))
        if any(part in name for part in NATIVE_EXPERT_NAMES):
            self.native_experts.append((line, name))
        if any(part in name for part in FUSED_NAMES):
            self.fused.append((line, name))
        if name.startswith("demo.") or name.startswith("self.demo."):
            self.demo_methods.append((line, name))
        if tail == "getattr":
            for argument in node.args[1:]:
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    if any(part in argument.value for part in FUSED_NAMES):
                        self.ops.append((line, f"getattr(..., {argument.value!r})"))
                    if argument.value in NATIVE_EXPERT_NAMES:
                        self.native_experts.append(
                            (line, f"getattr(..., {argument.value!r})"))
        self.generic_visit(node)

    def visit_Attribute(self, node):
        # Class references such as `experts.TEGroupedMLP` are attributes, not calls.
        name = _dotted(node) or ""
        if name.rsplit(".", 1)[-1] in NATIVE_EXPERT_NAMES:
            self.native_experts.append((getattr(node, "lineno", 0), name))
        if name.startswith("torch.ops"):
            self.ops.append((getattr(node, "lineno", 0), name))
        self.generic_visit(node)


def scan_module(path):
    """``Scan`` result for one Python file, or ``None`` when it cannot be parsed."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None
    scan = Scan()
    scan.visit(tree)
    return scan


def _adapter_path(operator):
    return OPERATORS / operator / "backend.py"


def _vendored_demo(operator, spec):
    candidates = [VENDORED / "ep" / (spec.upstream or operator) / "demo.py",
                  VENDORED / "ep" / operator / "demo.py"]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _local_imports(path):
    """Project modules a file imports, so a shared helper is scanned too.

    Only the project's own packages are followed: the benchmark's measured path is
    allowed to live in a shared adapter base (``operators.ascendep``) or in the
    reference collective backend (``baselines.reference.collectives``), and the audit
    must read both.  Third-party imports are never followed.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return []
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and (
                node.module.startswith("operators.") or node.module.startswith("baselines.")):
            names.append(node.module)
    return names


def _module_path(dotted):
    path = ROOT / (dotted.replace(".", "/") + ".py")
    return path if path.is_file() else None


def analyse(operator, spec):
    """One operator's measured-path facts, derived from the registry and the code."""
    adapter = _adapter_path(operator)
    adapter_scan = scan_module(adapter) if adapter.is_file() else None
    demo = _vendored_demo(operator, spec)
    demo_scan = scan_module(demo) if demo is not None else None
    helpers = []
    for name in (_local_imports(adapter) if adapter.is_file() else []):
        path = _module_path(name)
        if path is not None and path != adapter:
            helpers.append((name, path, scan_module(path)))

    helper_scans = [(path, scanned) for _name, path, scanned in helpers if scanned]
    project_scans = [(adapter, adapter_scan)] + helper_scans
    adapter_methods = set()
    if adapter_scan:
        for methods in adapter_scan.classes.values():
            adapter_methods |= methods
    project_methods = set()
    for _path, scanned in project_scans:
        if scanned:
            project_methods |= {method for methods in scanned.classes.values()
                                for method in methods}
    moe_override = "moe_forward" in project_methods

    def collect(attr, scans):
        rows = []
        for path, scanned in scans:
            for entry in getattr(scanned, attr) if scanned else []:
                rows.append((path, entry))
        return rows

    # The vendored demo is the measured path only when the adapter itself does not
    # implement `moe_forward`: then it inherits the ascendep base, whose forward calls
    # `demo.forward`.  When the adapter (or a shared helper dedicated to this family)
    # implements `moe_forward`, a `demo.forward` call in an *unrelated* base class is
    # not on this operator's path -- treating it as measurable re-introduced the very
    # per-expert loop the adapter replaced.
    demo_delegated = any(entry[1].endswith(("demo.forward", "demo.expanded_forward",
                                            "self.demo.forward", "self.demo.expanded_forward"))
                         for _path, entry in collect("demo_methods", [(adapter, adapter_scan)]))
    measured = list(project_scans)
    if demo_scan is not None and (demo_delegated or not moe_override):
        measured.append((demo, demo_scan))

    def rel(path):
        return path.relative_to(ROOT).as_posix()

    linear = [item for item in collect("linear", measured)
              if rel(item[0]) not in ORACLE_FILES]
    oracle_linear = [item for item in collect("linear", measured)
                     if rel(item[0]) in ORACLE_FILES]

    def in_precheck(entry):
        function = entry[2].rsplit(".", 1)[-1]
        return function.startswith(PRECHECK_PREFIXES)

    loops = [(path, entry) for path, entry in linear if entry[3] and not in_precheck(entry)]
    precheck = [(path, entry) for path, entry in linear if entry[3] and in_precheck(entry)]
    gmm = collect("gmm", measured)
    native_experts = collect("native_experts", measured)
    fused = collect("fused", measured)
    demos = collect("demo_methods", measured) + [(path, entry) for path, entry in collect("ops", measured)]
    implementation = spec.implementation or {}
    compute = (implementation.get("compute") or {}).get("implementation")
    kind = implementation.get("type")

    evidence = {
        "adapter": rel(adapter) if adapter.is_file() else None,
        "adapter_overrides_moe_forward": "moe_forward" in adapter_methods,
        "moe_forward_overridden": moe_override,
        "measured_files": [rel(path) for path, _ in measured],
        "vendored_demo": rel(demo) if demo is not None else None,
        "helper_modules": [rel(path) for _name, path, _scanned in helpers],
        "per_expert_linear": [
            {"file": rel(path), "line": entry[0], "call": entry[1]}
            for path, entry in loops],
        "precheck_linear": [
            {"file": rel(path), "line": entry[0], "call": entry[1], "function": entry[2]}
            for path, entry in precheck],
        "any_linear_calls": [
            {"file": rel(path), "line": entry[0], "call": entry[1], "function": entry[2],
             "inside_loop": entry[3]}
            for path, entry in linear + oracle_linear],
        "oracle_linear_calls": [
            {"file": rel(path), "line": entry[0], "call": entry[1]}
            for path, entry in oracle_linear],
        "grouped_matmul": [
            {"file": rel(path), "line": entry[0], "call": entry[1]} for path, entry in gmm],
        "native_experts": [
            {"file": rel(path), "line": entry[0], "call": entry[1]}
            for path, entry in native_experts],
        "fused_calls": [
            {"file": rel(path), "line": entry[0], "call": entry[1]} for path, entry in fused],
        "demo_calls": [
            {"file": rel(path), "line": entry[0], "call": entry[1]} for path, entry in demos],
    }
    evidence["verdict"] = _verdict(kind, compute, evidence, spec)
    return evidence


def _verdict(kind, compute, evidence, spec=None):
    """Compare the declared compute implementation with the scanned measured path.

    The upstream framework's own per-expert math inside a vendored implementation is
    not a defect: it *is* the native implementation.  What is a defect is our adapter
    re-implementing the experts with a hand-written loop while claiming a native
    backend, or claiming the shared GMM without ever reaching it.
    """
    loops = evidence["per_expert_linear"]
    gmm = evidence["grouped_matmul"]
    native = evidence["native_experts"]
    demo = evidence["demo_calls"]
    environment = getattr(spec, "environment", "") or ""
    api = (getattr(spec, "api", "") or "").casefold()
    framework_experts = ("megatron" in environment.casefold()
                         or "mindspeed" in environment.casefold()
                         or "megatron" in api or "mindspeed" in api)
    if kind == "native_communication" or compute == "none":
        if evidence["adapter_overrides_moe_forward"]:
            return "WARN: a communication-only operator implements moe_forward"
        return "PASS: communication-only adapter runs no expert compute"
    if compute == "shared_gmm":
        if loops:
            return ("FAIL: a shared_gmm operator still runs a per-expert Linear loop in the "
                    "measured path")
        if not gmm:
            return "FAIL: shared_gmm declared but no grouped-matmul call found"
        return "PASS: measured path reaches the shared grouped matmul"
    if compute == "native_experts":
        if loops:
            return ("FAIL: native_experts declared but the measured path still runs a "
                    "per-expert Linear loop")
        if native:
            return "PASS: measured path reaches a native expert module"
        if demo:
            # The vendored upstream demo *is* the framework's own implementation (its
            # native dispatcher, experts and combine), so delegating to it is native
            # framework execution even when the module name is not Megatron's.
            return "PASS: measured path delegates to the vendored upstream implementation"
        if framework_experts:
            return ("WARN: native_experts declared but no Megatron/MindSpeed native expert "
                    "module is referenced yet")
        return "WARN: native_experts declared but no native implementation is referenced"
    if compute in ("fused_native", "fused_epilogue"):
        if loops:
            return "WARN: a native fused operator also carries a per-expert Linear loop"
        if not evidence["fused_calls"] and not demo:
            return "WARN: no fused native call was found in the measured path"
        return "PASS: measured path calls the native fused operator"
    return "WARN: compute implementation is not classifiable"


def build():
    specs = registry()
    rows = {}
    for operator in sorted(specs):
        rows[operator] = analyse(operator, specs[operator])
    return specs, rows


def _status_counts(rows):
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for _operator, evidence in rows.items():
        counts[evidence["verdict"].split(":", 1)[0]] += 1
    return counts


def overlap_matrix(specs):
    """The Overlap Capability Matrix: one row per operator, from the registry."""
    rows = []
    for operator in sorted(specs):
        implementation = specs[operator].implementation or {}
        overlap = implementation.get("overlap") or {}
        rows.append({
            "operator": operator,
            "execution_type": implementation.get("type"),
            "capability": bool(overlap.get("capability")),
            "measurement_method": overlap.get("measurement_method") or "none",
            "reason": overlap.get("reason") or "",
        })
    return rows


def markdown(specs, rows):
    counts = _status_counts(rows)
    lines = [
        "# Operator implementation audit",
        "",
        "Generated by `python scripts/operator_audit.py`.  It compares the **declared**",
        "implementation in `operators/registry.yaml` with the **measured code path**: the",
        "adapter's own `moe_forward` when it overrides one, otherwise the vendored upstream",
        "demo it delegates to.",
        "",
        "A `PASS` here means \"the measured code path is the declared kind\".  It is **not**",
        "NPU evidence: this host is CPU-only, so every operator keeps the evidence class of",
        "the last real run (see `operators/README.md`).",
        "",
        f"- Verdicts: **PASS {counts['PASS']}**, **WARN {counts['WARN']}**, "
        f"**FAIL {counts['FAIL']}** (of {len(rows)} operators).",
        "",
        "## 1. Implementation matrix",
        "",
        "| Operator | Execution type | Communication | Compute | Overlap | Environment | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for operator in sorted(specs):
        implementation = specs[operator].implementation or {}
        communication = implementation.get("communication") or {}
        compute = implementation.get("compute") or {}
        overlap = implementation.get("overlap") or {}
        overlap_text = ("`" + str(overlap.get("measurement_method")) + "`"
                        if overlap.get("capability") else "no")
        lines.append(
            f"| `{operator}` | `{implementation.get('type')}` | "
            f"`{communication.get('implementation')}` | `{compute.get('implementation')}` | "
            f"{overlap_text} | `{specs[operator].environment}` | "
            f"{rows[operator]['verdict']} |")
    lines += [
        "",
        "## 2. Measured-path evidence",
        "",
        "The call sites below are the ones that decide what the timed block executes.",
        "",
    ]
    for operator in sorted(specs):
        evidence = rows[operator]
        lines.append(f"### `{operator}`")
        lines.append("")
        lines.append(f"- Adapter: `{evidence['adapter']}`"
                     + (" (overrides `moe_forward`)" if evidence["adapter_overrides_moe_forward"]
                        else " (delegates to the vendored demo)"))
        lines.append(f"- Measured file(s): "
                     + ", ".join(f"`{item}`" for item in evidence["measured_files"]))
        if evidence["helper_modules"]:
            lines.append("- Shared helpers in scope: "
                         + ", ".join(f"`{item}`" for item in evidence["helper_modules"]))
        if evidence["per_expert_linear"]:
            sites = ", ".join(f"`{site['file']}:{site['line']}` ({site['call']})"
                              for site in evidence["per_expert_linear"])
            lines.append(f"- **Per-expert Linear loop in the measured path**: {sites}")
        else:
            lines.append("- Per-expert Linear loop in the measured path: none")
        if evidence["precheck_linear"]:
            sites = ", ".join(f"`{site['file']}:{site['line']}` ({site['function']})"
                              for site in evidence["precheck_linear"])
            lines.append(f"- Pre-flight Linear sweep (outside the timed block): {sites}")
        if evidence["grouped_matmul"]:
            lines.append("- Grouped matmul call sites: "
                         + ", ".join(f"`{site['file']}:{site['line']}`"
                                     for site in evidence["grouped_matmul"]))
        if evidence["native_experts"]:
            lines.append("- Native expert module references: "
                         + ", ".join(f"`{site['call']}`" for site in evidence["native_experts"][:4]))
        if evidence["fused_calls"]:
            lines.append("- Native fused call sites: "
                         + ", ".join(f"`{site['call']}`" for site in evidence["fused_calls"][:4]))
        lines.append(f"- Verdict: {evidence['verdict']}")
        lines.append("")
    lines += [
        "## 3. Overlap Capability Matrix",
        "",
        "`capability=false` means the operator has no communication/compute overlap to",
        "hide; `serial_vs_overlap` means a serial control and an overlapped run of the same",
        "implementation exist (or are constructible from the native API);",
        "`profiler_timeline` means the fusion is internal and only a trace can attribute",
        "communication vs compute time.  A declared capability is not a measured one:",
        "`status=not_exposed` stays in every result until a serial/overlap pair or a parsed",
        "timeline exists.",
        "",
        "| Operator | Execution type | Overlap capability | Measurement method | Why |",
        "|---|---|---|---|---|",
    ]
    for row in overlap_matrix(specs):
        lines.append(f"| `{row['operator']}` | `{row['execution_type']}` | "
                     f"{'yes' if row['capability'] else 'no'} | `{row['measurement_method']}` | "
                     f"{row['reason']} |")
    lines += [
        "",
        "## 4. Findings",
        "",
    ]
    failures = [(operator, rows[operator]["verdict"]) for operator in sorted(rows)
                if rows[operator]["verdict"].startswith("FAIL")]
    warnings = [(operator, rows[operator]["verdict"]) for operator in sorted(rows)
                if rows[operator]["verdict"].startswith("WARN")]
    if not failures:
        lines.append("- No measured path contradicts its declared compute implementation.")
    for operator, verdict in failures:
        lines.append(f"- **FAIL** `{operator}`: {verdict.split(':', 1)[1].strip()}.")
    for operator, verdict in warnings:
        lines.append(f"- WARN `{operator}`: {verdict.split(':', 1)[1].strip()}.")
    native_comm = [operator for operator, spec in specs.items()
                   if (spec.implementation or {}).get("type") == "native_communication"]
    lines += [
        "",
        "## 5. Scope and blockers",
        "",
        "- The audit is static: it never runs an NPU kernel.  Forward/backward correctness,",
        "  router/expert weight gradients and every overlap number remain blocked on a real",
        "  Ascend host; the reports record them as `not_run`/`not_measured`, never as pass.",
        "- `native_framework` operators are checked for a native expert module reference.  A",
        "  framework version whose native module is missing is a recorded",
        "  `dependency_missing`, not a silent fallback to a hand-written loop.",
        "- Communication-only adapters have no expert compute by design: "
        + (", ".join(f"`{item}`" for item in native_comm) if native_comm else "none") + ".",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path, default=REPORTS / "operator_implementation_audit.json")
    parser.add_argument("--md", type=Path, default=REPORTS / "operator_implementation_audit.md")
    parser.add_argument("--matrix", type=Path, default=REPORTS / "overlap_capability_matrix.md")
    parser.add_argument("--check", action="store_true",
                        help="exit 1 when a measured path contradicts its declaration")
    args = parser.parse_args(argv)

    specs, rows = build()
    text = markdown(specs, rows)
    counts = _status_counts(rows)
    payload = {
        "schema_version": 1,
        "source": "operators/registry.yaml + static scan of the measured adapter path",
        "evidence_class": "static",
        "verdict_counts": counts,
        "operators": {operator: {
            "execution_type": (specs[operator].implementation or {}).get("type"),
            "environment": specs[operator].environment,
            "status": specs[operator].status,
            "evidence": rows[operator],
        } for operator in sorted(rows)},
        "overlap_capability_matrix": overlap_matrix(specs),
    }
    matrix = ["# Overlap capability matrix", "",
              "Generated by `python scripts/operator_audit.py`.  A declared capability is",
              "not a measurement: the result records `not_exposed` until a serial/overlap",
              "pair or a parsed profiler timeline exists.", "",
              "| Operator | Execution type | Capability | Measurement method | Why |",
              "|---|---|---|---|---|"]
    matrix += [f"| `{row['operator']}` | `{row['execution_type']}` | "
               f"{'yes' if row['capability'] else 'no'} | `{row['measurement_method']}` | "
               f"{row['reason']} |" for row in payload["overlap_capability_matrix"]]
    matrix_text = "\n".join(matrix) + "\n"

    if args.check:
        for path, content in ((args.md, text), (args.matrix, matrix_text)):
            current = path.read_text(encoding="utf-8") if path.is_file() else ""
            if current != content:
                print(f"STALE: {path}; run python scripts/operator_audit.py", file=sys.stderr)
                return 1
        if counts["FAIL"]:
            print(f"{counts['FAIL']} operator(s) contradict their declared implementation",
                  file=sys.stderr)
            return 1
        print("operator implementation audit is up to date")
        return 0

    for path, content in ((args.md, text), (args.matrix, matrix_text)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    args.json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    print(f"written {args.md}, {args.matrix}, {args.json}")
    print(f"verdicts: PASS {counts['PASS']}, WARN {counts['WARN']}, FAIL {counts['FAIL']}")
    return 0 if not counts["FAIL"] else 1


if __name__ == "__main__":
    sys.exit(main())
