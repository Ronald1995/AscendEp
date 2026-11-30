"""Read the operator catalog without importing any device libraries.

## Capability resolution is per hardware family

A single global capability list cannot describe an adapter whose ability changes with
the silicon: ``mc2_dispatch_cann_v3`` dispatches on both Ascend 950DT and Atlas A3, but
only A3 implements combine and the full MoE forward.  Declaring ``combine`` globally
made 950DT schedule a case it cannot run and discover that at execution time.

The declaration therefore has two levels:

``capabilities``
    the *baseline*: what every SoC family this adapter supports provides.  It is the
    effective set for a family that ``capabilities_by_hardware`` does not mention.
``capabilities_by_hardware``
    ``{soc family: complete capability set}`` for a family that provides more.

:func:`capabilities_for` is the only reader, and :mod:`common.scheduler`,
:mod:`common.smoke_profile` and ``scripts/npu_smoke.py`` all call it, so the Full
Benchmark plan and the NPU Smoke plan cannot disagree about what a host can run.
"""
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OPERATORS = ROOT / "operators"
ENVIRONMENT_MAP = ROOT / "dependencies" / "environments" / "map.yaml"
ENVIRONMENTS = ROOT / "dependencies" / "environments"

#: Canonical SoC family names, matching ``dependencies/manifest.yaml``'s
#: ``supported_soc`` vocabulary so the registry and the dependency manifest use one
#: taxonomy.
SOC_FAMILIES = ("Ascend950", "Ascend910_93", "Ascend910B")

#: Spellings a declaration may use for a family.  Only these are aliases: a model
#: number such as ``Ascend950DT_9582`` is normalised by
#: :func:`common.readiness.normalise_soc` first.
_FAMILY_ALIASES = {
    "ascend950": "Ascend950", "ascend950dt": "Ascend950", "950dt": "Ascend950",
    "a5": "Ascend950", "atlas950": "Ascend950",
    "ascend910_93": "Ascend910_93", "atlasa3": "Ascend910_93", "a3": "Ascend910_93",
    "atlas a3": "Ascend910_93", "ascend91093": "Ascend910_93",
    "ascend910b": "Ascend910B", "atlasa2": "Ascend910B", "a2": "Ascend910B",
    "atlas a2": "Ascend910B", "ascend910b4": "Ascend910B",
}

#: How an operator is actually implemented.  This is a *classification of the
#: measured path*, not a capability: `native_framework` runs the upstream framework's
#: complete MoE (dispatcher + experts + combine), `communication_plus_gmm` runs a
#: native communication backend with the shared standard GMM, `native_fused` calls an
#: upstream fused communication+compute operator, and `native_communication` measures
#: communication only and runs no expert compute at all.  A result must record this
#: value because a native-E2E latency and a communication+GMM latency are not the
#: same measurement and must never be compared as if they were.
IMPLEMENTATION_TYPES = ("native_framework", "communication_plus_gmm", "native_fused",
                        "native_communication")
COMMUNICATION_IMPLEMENTATIONS = ("native", "framework", "fused_native", "none")
COMPUTE_IMPLEMENTATIONS = ("shared_gmm", "native_experts", "fused_native",
                           "fused_epilogue", "none")
OVERLAP_MEASUREMENT_METHODS = ("serial_vs_overlap", "profiler_timeline", "none")

CAPABILITIES = (
    "dispatch", "combine", "cached_dispatch", "async_dispatch", "async_combine",
    "moe_forward", "moe_backward", "router_weight_grad", "expert_weight_grad",
    "dispatch_gmm", "gmm_combine", "chunk_pipeline", "tile_schedule", "comm_resources",
    "quantized_dispatch", "quantized_fusion", "fused_backward", "rank_dedup",
    "server_dedup", "dynamic_planner", "recompute", "concurrent", "router_layer", "combine_add_rmsnorm",
    "dynamic_shapes", "planned_dispatch", "dedup_training",
)


@dataclass(frozen=True)
class Operator:
    id: str
    status: str
    source: str
    commit: str | None
    api: str
    capabilities: tuple[str, ...]
    constraints: dict
    reason: str = ""
    traffic_model: str | None = None
    upstream: str | None = None
    dependencies: tuple[str, ...] = ()
    #: Which isolated dependency environment runs this operator
    #: (``dependencies/environments/``).  Two dependency families that install the same
    #: module name cannot share an interpreter, so the environment is part of the
    #: operator's contract, not an installation detail.
    environment: str = "base"
    #: ``{soc family: complete capability set}``; empty means "the baseline applies".
    capabilities_by_hardware: tuple = ()
    #: How the measured path is built (see :data:`IMPLEMENTATION_TYPES`): the
    #: communication implementation, the compute implementation, the declared overlap
    #: capability and measurement method, the dependency environment this operator is
    #: pinned to, and which correctness/gradient checks the adapter claims.  Written by
    #: the registry and copied into every result, so a latency can never be read without
    #: knowing which implementation produced it.
    implementation: dict = field(default_factory=dict)

    def execution_type(self):
        """The declared implementation type, or ``None`` when the registry omits it."""
        return (self.implementation or {}).get("type")

    def hardware_overrides(self):
        """``{soc family: frozenset(capabilities)}`` declared in the registry."""
        return dict(self.capabilities_by_hardware)

    def create(self):
        module = import_module(f"operators.{self.id}.backend")
        return module.create(self)


def environments():
    """The declared dependency environments, keyed by id."""
    data = {}
    for path in sorted(ENVIRONMENTS.glob("*.yaml")):
        if path.name == "map.yaml":
            continue
        entry = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        identifier = entry.get("id") or path.stem
        data[identifier] = {**entry, "id": identifier, "file": path.name}
    return data


def environment_map():
    """The raw ``environments/map.yaml`` declaration."""
    return yaml.safe_load(ENVIRONMENT_MAP.read_text(encoding="utf-8")) or {}


def environment_assignments():
    """``(default, {operator: environment})`` from ``environments/map.yaml``.

    schema_version 2 makes the assignment the authority for *where an operator runs*; the
    entry may be a plain string (schema 1 style) or a mapping with an ``environment`` key.
    """
    data = environment_map()
    version = data.get("schema_version")
    operators = data.get("operators") or {}
    if version == 1:
        assigned = {op: (value.get("environment") if isinstance(value, dict) else value)
                    for op, value in operators.items()}
        return data.get("default") or "base", assigned
    if version == 2:
        assigned = {op: (value.get("environment") if isinstance(value, dict) else value)
                    for op, value in operators.items()}
        if any(not name for name in assigned.values()):
            raise ValueError("environments/map.yaml: an operator names no environment")
        return data.get("default") or "operator_default", assigned
    raise ValueError("unsupported dependency environment map version")


def environment_closures():
    """``{operator: closure environment}`` -- which dependency family a venv installs.

    An operator-level environment is a fresh interpreter; the *closure* is the dependency
    family whose packages land in it.  Keeping the two separate is what allows two
    operators to share a closure without sharing an interpreter.
    """
    data = environment_map()
    if data.get("schema_version") != 2:
        return {}
    closures = {}
    for operator_id, value in (data.get("operators") or {}).items():
        if isinstance(value, dict):
            closures[operator_id] = value.get("closure") or "base"
        else:
            closures[operator_id] = value or "base"
    return closures


def environment_template():
    """The environment file an implicit ``operator_<id>`` environment is materialised from."""
    data = environment_map()
    return data.get("template") if data.get("schema_version") == 2 else None


def declared_environment(name, declared=None):
    """The environment entry for ``name``, materialising the template when needed.

    ``operator_<id>`` has no file of its own; it is the template with its id replaced.
    Returning the materialised entry (instead of failing) is what makes "one operator, one
    interpreter" the default without 35 near-identical YAML files.
    """
    declared = environments() if declared is None else declared
    if name in declared:
        return declared[name]
    template = environment_template()
    if template and name.startswith("operator_") and template in declared:
        return {**declared[template], "id": name, "file": template, "implicit": True}
    return None


def hardware_family(soc):
    """Canonical SoC family for ``soc``, or ``None`` when it cannot be resolved.

    ``None`` means "this host's family is unknown".  It is deliberately *not* an
    error: a plan generated on a CPU-only host has no SoC, and capability resolution
    then falls back to the baseline set instead of inventing a family.
    """
    if not soc:
        return None
    if soc in SOC_FAMILIES:
        return soc
    text = str(soc).strip()
    key = text.casefold().replace("_", "_")
    if key in _FAMILY_ALIASES:
        return _FAMILY_ALIASES[key]
    if "910_93" in text or text.startswith("Ascend910_9"):
        return "Ascend910_93"
    if "950" in text:
        return "Ascend950"
    if text.startswith("Ascend910"):
        return "Ascend910B"
    return None


def declared_hardware_families(spec):
    """SoC families whose capability set this adapter declares separately."""
    return tuple(spec.hardware_overrides())


def capabilities_for(spec, hardware=None):
    """The capability set ``spec`` has on ``hardware`` (a SoC model or family).

    An adapter with no ``capabilities_by_hardware`` declaration is identical on every
    SoC, so its baseline list is returned for any hardware -- including ``None``,
    which keeps a CPU plan generable.
    """
    overrides = spec.hardware_overrides()
    if not overrides:
        return tuple(spec.capabilities)
    family = hardware_family(hardware)
    if family is None:
        # Unknown host: keep only what every family provides, so an unresolved plan
        # can never claim a capability that exists on one board only.
        common = None
        for values in overrides.values():
            values = set(values)
            common = values if common is None else (common & values)
        baseline = set(spec.capabilities)
        return tuple(spec.capabilities if common is None else sorted(baseline & common))
    for key, values in overrides.items():
        if hardware_family(key) == family:
            return tuple(values)
    return tuple(spec.capabilities)


def soc_of(config):
    """The SoC a configuration was planned for, or ``None``.

    Kept in one place because a plan, a smoke profile and a manifest task all have to
    read the same field; duplicating the lookup is how the two plans drifted apart.
    """
    if not isinstance(config, dict):
        return None
    hardware = config.get("hardware")
    if isinstance(hardware, dict) and hardware.get("soc"):
        return hardware["soc"]
    device = config.get("device")
    if isinstance(device, dict) and device.get("soc"):
        return device["soc"]
    return None


def _hardware_capabilities(operator_id, entry):
    """Validate and normalise ``capabilities_by_hardware`` for one registry entry."""
    declared = entry.get("capabilities_by_hardware") or {}
    if not isinstance(declared, dict):
        raise ValueError(f"{operator_id}: capabilities_by_hardware must be a mapping")
    baseline = set(entry.get("capabilities") or ())
    normalised = {}
    for key, values in declared.items():
        family = hardware_family(key)
        if family is None:
            raise ValueError(f"{operator_id}: unknown SoC family {key!r} in "
                             f"capabilities_by_hardware (known: {SOC_FAMILIES})")
        values = tuple(values or ())
        invalid = set(values) - set(CAPABILITIES)
        if invalid:
            raise ValueError(f"{operator_id}: invalid capability {sorted(invalid)} "
                             f"for {family}")
        # The baseline is what *every* family provides, so a per-family set that
        # drops one of them contradicts the declaration above it.
        missing = baseline - set(values)
        if missing:
            raise ValueError(f"{operator_id}: capabilities_by_hardware[{family}] omits "
                             f"baseline capabilit(ies) {sorted(missing)}; declare them "
                             f"in the per-family set as well")
        normalised[family] = values
    return tuple(sorted(normalised.items()))


def _implementation(operator_id, entry):
    """Validate and normalise one operator's ``implementation`` declaration.

    The block is required: a benchmark result that cannot say whether it measured a
    native framework E2E path, a native communication + shared GMM path or a native
    fused operator cannot be compared with anything.  Every vocabulary is checked at
    load time so a typo is a hard error instead of a value that silently reaches a
    report.
    """
    declared = entry.get("implementation")
    if not isinstance(declared, dict):
        raise ValueError(f"{operator_id}: registry entry has no implementation block")
    kind = declared.get("type")
    if kind not in IMPLEMENTATION_TYPES:
        raise ValueError(f"{operator_id}: implementation.type {kind!r} is not one of "
                         f"{IMPLEMENTATION_TYPES}")
    communication = declared.get("communication") or {}
    compute = declared.get("compute") or {}
    overlap = declared.get("overlap") or {}
    dependencies = declared.get("dependencies") or {}
    validation = declared.get("validation") or {}
    for name, value, vocabulary in (
        ("communication.implementation", communication.get("implementation"),
         COMMUNICATION_IMPLEMENTATIONS),
        ("compute.implementation", compute.get("implementation"), COMPUTE_IMPLEMENTATIONS),
    ):
        if value not in vocabulary:
            raise ValueError(f"{operator_id}: {name} {value!r} is not one of {vocabulary}")
    method = overlap.get("measurement_method")
    if method not in OVERLAP_MEASUREMENT_METHODS:
        raise ValueError(f"{operator_id}: overlap.measurement_method {method!r} is not one "
                         f"of {OVERLAP_MEASUREMENT_METHODS}")
    if not isinstance(overlap.get("capability"), bool):
        raise ValueError(f"{operator_id}: overlap.capability must be a boolean")
    if not overlap.get("capability") and method != "none":
        raise ValueError(f"{operator_id}: an operator without overlap capability cannot "
                         f"declare measurement_method {method!r}")
    if overlap.get("capability") and method == "none":
        raise ValueError(f"{operator_id}: an overlap-capable operator must declare how the "
                         f"overlap is measured")
    for key, value in validation.items():
        if not isinstance(value, bool):
            raise ValueError(f"{operator_id}: implementation.validation.{key} must be a boolean")
    for key in ("forward", "backward", "router_weight_grad", "expert_weight_grad"):
        if key not in validation:
            raise ValueError(f"{operator_id}: implementation.validation.{key} is required")
    if not dependencies.get("environment"):
        raise ValueError(f"{operator_id}: implementation.dependencies.environment is required")
    if not isinstance(dependencies.get("lock_reference"), list):
        raise ValueError(f"{operator_id}: implementation.dependencies.lock_reference must be a list")
    return {
        "type": kind,
        "communication": communication,
        "compute": compute,
        "overlap": overlap,
        "dependencies": dependencies,
        "validation": validation,
    }


def registry():
    data = yaml.safe_load((OPERATORS / "registry.yaml").read_text(encoding="utf-8"))
    if data["schema_version"] != 1:
        raise ValueError("unsupported operator registry version")
    declared = environments()
    default, assigned = environment_assignments()
    operators = {}
    for operator_id, entry in data["operators"].items():
        environment = entry.get("environment") or assigned.get(operator_id) or default
        if declared and declared_environment(environment, declared) is None:
            raise ValueError(f"{operator_id}: unknown dependency environment {environment!r}")
        # Capability declarations are validated first: a per-family capability set is
        # the older, independent contract, and its errors must not be masked by a
        # missing implementation block in a synthetic registry.
        capabilities_by_hardware = _hardware_capabilities(operator_id, entry)
        implementation = _implementation(operator_id, entry)
        if implementation["dependencies"]["environment"] != environment:
            raise ValueError(
                f"{operator_id}: implementation.dependencies.environment "
                f"{implementation['dependencies']['environment']!r} disagrees with the "
                f"environment map {environment!r}")
        spec = Operator(id=operator_id, **{
            **entry, "environment": environment,
            "implementation": implementation,
            "capabilities": tuple(entry.get("capabilities", ())),
            "capabilities_by_hardware": capabilities_by_hardware,
            "dependencies": tuple(entry.get("dependencies", ())),
        })
        if set(spec.capabilities) - set(CAPABILITIES):
            raise ValueError(f"{operator_id}: invalid capability")
        operators[operator_id] = spec
    return operators


def check_constraints(spec, config):
    d, w, m = (config[k] for k in ("distributed", "workload", "model"))
    limits = spec.constraints
    if config["device"] not in limits.get("devices", ["npu"]):
        return f"{spec.id} requires {limits.get('devices', ['npu'])}"
    if limits.get("hierarchical"):
        inner = d.get("hierarchical_inner_size", 0)
        if type(inner) is not int or inner < 2 or d["ep_size"] % inner or d["ep_size"] // inner < 2:
            return "native hierarchy requires at least two outer ranks, each with at least two inner ranks"
        if not config["topology"].get("server_ids"):
            return "native hierarchy requires an explicit rank-to-server map"
    if m["dtype"] not in limits.get("dtypes", [m["dtype"]]):
        return f"dtype {m['dtype']} outside adapter's supported dtypes {limits['dtypes']}"
    sizes = limits.get("ep_sizes")
    if sizes and d["ep_size"] not in sizes:
        return f"EP{d['ep_size']} outside adapter's supported EP sizes {sizes}"
    for key in ("top_k", "num_experts", "hidden_size", "swiglu_limit"):
        if key in limits and m[key] != limits[key]:
            return f"{key}={m[key]} differs from adapter constraint {limits[key]}"
    tokens = w["tokens_per_rank"]
    counts = tokens if isinstance(tokens, list) else [tokens]
    if min(counts) < limits.get("min_tokens", 0):
        return "zero-token ranks are outside this adapter's contract"
    if limits.get("equal_tokens") and len(set(counts)) != 1:
        return "adapter requires equal tokens per rank"
    if max(counts) > limits.get("max_tokens", float("inf")):
        return f"tokens per rank exceeds adapter capacity {limits['max_tokens']}"
    if limits.get("contiguous_placement") and w.get("expert_placement") is not None:
        return "adapter requires default contiguous expert placement"
    for key in ("hidden_size", "top_k", "num_experts"):
        lower, upper = limits.get(f"{key}_range", (None, None))
        if lower is not None and not lower <= m[key] <= upper:
            return f"{key}={m[key]} is outside the inclusive range [{lower}, {upper}]"
    routes = limits.get("routing")
    if routes and w["routing"] not in routes:
        return f"adapter requires routing from {routes}"
    if config["dedup"]["mode"] != "none" and f"{config['dedup']['mode']}_dedup" not in spec.capabilities:
        return "requested dedup mode has no adapter implementation"
    if config["load_balance"]["enabled"] and not set(spec.capabilities) & {"dynamic_planner", "planned_dispatch"}:
        return "requested planner has no adapter implementation"
    return None
