"""The correctness contract: a case may only claim what its handler proves.

``CaseSpec.correctness`` used to be prose: the L4 table declared a
``router_weight_gradient`` for ``LAYER-001`` while its handler builds no gradient at
all, and the planner cases declared only their planner stages while their validator
also checked the whole MoE block.  These tests make the declaration machine-checked:

1. every catalog case is *executed* through its real handler on CPU torch objects and
   its ``metadata["correctness"]`` must equal what the catalog declares for that
   variant -- in both directions;
2. the shared MoE validator's own emitted check fields must equal the same token set,
   so the declaration cannot drift from the code that does the checking;
3. the runner must refuse to report a task as passed when its handler produced fewer
   tokens than the task requires.

Only the L0 baselines are skipped: they execute through the native Ascend bridge and
cannot be constructed on a CPU-only host.  The skip list is asserted against a fixed
expected count and against the catalog itself, so a new case cannot be skipped
silently.
"""
import pytest
import torch

from benchmarks.cases import known_handlers
from baselines.reference.collectives import CollectiveBackend
from common import runner
from common.backend import EPBackend
from common.case_spec import FIXED_OWNER, alias_map, canonical_cases, spec
from common.distributed import ExecutionContext
from common.routing import summarize, summarize_local
from common.workload import make_workload

#: Canonical L0 cases (40).  The four legacy L0 aliases reuse exactly these specs, so
#: the catalog's 44 L0 entries are covered by the same skip decision.  A new L0 case
#: makes this assertion fail, which forces the author to decide how it gets checked.
EXPECTED_L0_SKIPS = 40

#: The L0 families that cannot be built without an Ascend device.  Named explicitly
#: so the skip reason says *what* is missing instead of "skipped".
L0_SKIP_REASON = (
    "L0 baselines execute through the Ascend native bridge and device memory paths "
    "(baselines.l0.transport.channel, baselines.l0.shmem, baselines.l0.memory.device, "
    "baselines.l0.collectives.native_hccl) and need an Ascend device; this host is "
    "CPU-only")


class _Spec:
    """Minimal adapter spec for the stub backend."""

    id = "stub"
    api = "stub_backend"
    capabilities = frozenset()
    constraints = {}
    traffic_model = None
    status = "integrated"
    reason = None
    source = "test"
    commit = "0" * 40


class StubBackend(EPBackend):
    """A stand-in adapter that is the reference collective plus prepare-time hooks.

    The handlers only *prepare* a case here (their timed block is not entered), so
    the stub has to answer exactly the calls a handler makes at prepare time and
    what the validator uses to build its output.
    """

    COMPLETION = ("local_complete", "stub completion for the correctness contract test")

    def __init__(self, context):
        super().__init__(_Spec())
        self.context = context
        self.reference = CollectiveBackend(None, "alltoall")
        self.reference.initialize(context)

    def prepare(self, workload):
        return None

    def prepare_communication(self, workload):
        return None

    def prepare_training(self, workload):
        return None

    def prepare_concurrent(self):
        """CPU stand-in: the reference has no second HCCL group to create."""
        return None

    def planned_dispatch(self, work):
        # The planner handler only destructures the plan at prepare time; the
        # native buffer is never touched before the timed block.
        return None, None, torch.zeros(len(work.route.placement), dtype=torch.long), None

    def tuned_dispatch(self, work, variant):
        """The tuning hook: a callable that runs the reference dispatch + GMM-1."""
        from baselines.reference.experts import gmm1

        def run(value):
            layout = self.reference.dispatch(value)
            return gmm1(value, layout.expert_input, layout.expert_token_counts, self.context)

        return run

    def dispatch(self, work, cached=None):
        return self.reference.dispatch(work, cached)

    def wait_until_ready(self, result):
        return result

    def combine(self, work, dispatched, rows):
        return self.reference.combine(work, dispatched, rows)

    def issue_dispatch(self, work):
        return self.reference.issue_dispatch(work)

    def issue_combine(self, work, dispatched, rows):
        return self.reference.issue_combine(work, dispatched, rows)

    def moe_forward(self, work):
        return self.reference.moe_forward(work)


def declaration_mismatches(declared, produced):
    """Why a correctness declaration disagrees with what the handler produced.

    This is the reusable comparison the positive test runs for every case and the
    negative test feeds a deliberately wrong declaration into.  Both directions are
    reported: a token the handler does not produce is a false claim, and a token it
    produces without declaring it hides evidence from the report.
    """
    declared = set(declared or ())
    produced = set(produced or ())
    problems = []
    overclaim = sorted(declared - produced)
    undeclared = sorted(produced - declared)
    if overclaim:
        problems.append(f"declares token(s) the handler never produces: {overclaim}")
    if undeclared:
        problems.append(f"handler produces undeclared token(s): {undeclared}")
    return problems


@pytest.fixture(scope="module")
def cpu_context():
    """One single-rank CPU execution context, shared by every prepared case."""
    from common.config import DEFAULT, merge, validate

    config = validate(merge(DEFAULT, {
        "device": "cpu",
        "distributed": {"ep_size": 1, "tp_size": 1},
        "model": {"dtype": "bfloat16", "num_experts": 8, "top_k": 2,
                  "hidden_size": 128, "intermediate_size": 64},
        "workload": {"tokens_per_rank": 8, "routing": "balanced", "seed": 42},
        "benchmark": {"timing": "output_ready"},
    }))
    return ExecutionContext(config=config, torch=torch, dist=None,
                            device=torch.device("cpu"), rank=0, size=1, local_rank=0,
                            ep_group=None, tp_group=None, metadata_group=None)


def _request(case, variant, context):
    """Build a real :class:`CaseRequest` with CPU torch work objects."""
    from benchmarks.cases import CaseRequest

    work = make_workload(context, 0, allocate_weights=True)
    route = work.route
    trace = summarize(route, context.gather(
        summarize_local(route, context.rank, context.config["topology"].get("server_ids"))),
        context.config)
    parameters = {"variant": variant, "message_bytes": None}
    return CaseRequest(ctx=context, case=case, backend=StubBackend(context),
                       works=[work], traces=[trace], parameters=parameters)


def _prepared(case, variant, context):
    """Run the case's real handler from the handler table on a prepared request."""
    return known_handlers()[case.handler](_request(case, variant, context))


# ------------------------------------------------------------------ positive --

#: Every catalog case that is not a legacy alias, for the per-case contract check.
CONTRACT_CASES = tuple(sorted(canonical_cases().items()))


@pytest.mark.parametrize("case_id,case", CONTRACT_CASES, ids=[item[0] for item in CONTRACT_CASES])
def test_correctness_contract(case_id, case, cpu_context):
    """A case declares exactly the tokens its handler's validator produces."""
    if case.level == "L0":
        # Stated limitation, named: the L0 baselines need an Ascend device.
        pytest.skip(L0_SKIP_REASON)
    for variant in case.declared_variants():
        prepared = _prepared(case, variant, cpu_context)
        produced = prepared.metadata.get("correctness")
        assert produced, (f"{case_id} variant {variant!r}: the handler records no "
                          f"correctness tokens")
        problems = declaration_mismatches(case.correctness_for(variant), produced)
        assert not problems, f"{case_id} variant {variant!r}: {problems}"


def test_the_skip_list_is_exactly_the_l0_table():
    """Never drop a case silently: the skips are the L0 table and nothing else.

    The count is pinned, so adding a case cannot quietly add a skip: the author has
    to decide whether the new case is checkable on a CPU-only host.
    """
    skipped = [case.id for case in canonical_cases().values() if case.level == "L0"]
    assert len(skipped) == EXPECTED_L0_SKIPS, (
        f"{len(skipped)} L0 cases are skipped, expected {EXPECTED_L0_SKIPS}: a new case "
        f"needs an explicit decision here")
    # The four legacy L0 aliases reuse these specs, so the catalog's whole L0 table
    # (44 entries) is accounted for.
    aliases = [alias for alias, canonical in alias_map().items()
               if canonical_cases()[canonical].level == "L0"]
    assert len(skipped) + len(aliases) == 44, (skipped, aliases)
    assert "Ascend" in L0_SKIP_REASON and "baselines.l0" in L0_SKIP_REASON
    assert canonical_cases()["LINK-001"].level == "L0"


#: How a field of the shared MoE validator names a correctness token.  The routing
#: weight gradient is deliberately absent: the vocabulary has no token for the
#: top-k weight gradient, which is *not* the router matrix gradient.
MOE_FIELD_TOKENS = {
    "output": "moe_forward_output",
    "input_grad": "input_gradient",
    "router_grad": "router_weight_gradient",
    "gate_grad": "expert_weight_gradient",
    "up_grad": "expert_weight_gradient",
    "down_grad": "expert_weight_gradient",
}
EXTRA_FIELD_TOKENS = {
    "recompute_gradient_relative_l2": "recompute_gradient",
    "two_layer_relative_l2": "multilayer_output",
    # The validator records the router gate it proved; it is not a numeric check but
    # it is exactly what the `router_forward` token claims.
    "router_gate": "router_forward",
}

#: Cases whose validator is the shared MoE block (``moe_case``), i.e. what the
#: planner-only handlers are excluded from: they need the native MoonEP buffer.
MOE_HANDLERS = {"l3.forward", "l3.backward", "l3.forward_backward", "l3.recompute",
                "l3.imbalanced", "l3.dtype", "l3.multilayer", "l3.dynamic_tokens",
                "l4.router_forward", "l4.router_training", "l4.trace_replay",
                "l4.router_large_training"}


def _moe_cases():
    """The (case, variant) pairs whose validator is the shared MoE block."""
    pairs = []
    for case_id, case in sorted(canonical_cases().items()):
        if case.handler in MOE_HANDLERS:
            pairs.extend((case, variant) for variant in case.declared_variants())
        elif case.handler.startswith("l4.") and case.owner is not None:
            # The fixed-owner variant is routed to the plain MoE path on purpose.
            pairs.append((case, FIXED_OWNER))
    return pairs


def test_the_moe_validator_emits_the_declared_tokens(cpu_context):
    """Run the real validator: its check fields are exactly the declared tokens."""
    pairs = _moe_cases()
    assert len(pairs) >= 14, "the MoE validator coverage collapsed"
    for case, variant in pairs:
        prepared = _prepared(case, variant, cpu_context)
        checks = prepared.validate()
        step = checks["steps"][0]
        emitted = sorted({MOE_FIELD_TOKENS[name] for name in step.get("relative_l2") or {}
                          if name in MOE_FIELD_TOKENS}
                         | {token for field, token in EXTRA_FIELD_TOKENS.items() if field in step})
        declared = case.correctness_for(variant)
        assert emitted == sorted(declared), (
            f"{case.id} variant {variant!r}: the validator checked {emitted}, the catalog "
            f"declares {sorted(declared)}")
        assert set(prepared.metadata["correctness"]) == set(declared)


# ------------------------------------------------------------------ negative --

def test_a_wrong_declaration_is_caught(cpu_context):
    """The comparison catches the LAYER-001 defect this refactor fixes."""
    case = spec("LAYER-001")
    prepared = _prepared(case, "default", cpu_context)
    produced = prepared.metadata["correctness"]
    assert set(produced) == {"moe_forward_output", "router_forward"}
    # The declaration this case carried before the fix:
    problems = declaration_mismatches(("moe_forward_output", "router_weight_gradient"),
                                      produced)
    assert problems
    assert "router_weight_gradient" in problems[0]
    # And the current declaration is clean, in both directions.
    assert declaration_mismatches(case.correctness_for("default"), produced) == []
    # A handler that proves *more* than it declares is reported too.
    assert declaration_mismatches(("moe_forward_output",), produced)
    assert "router_forward" in declaration_mismatches(("moe_forward_output",), produced)[0]


# -------------------------------------------------------------------- runner --

def test_the_runner_refuses_a_task_that_proved_fewer_tokens():
    case = spec("COMM-001")
    task = {"correctness_requirements": list(case.correctness)}
    required = runner.correctness_requirements(task, case, "default")
    assert required == ["dispatch_rows", "dispatch_counts"]
    short = runner.correctness_summary(required, ["dispatch_rows"])
    assert short["passed"] is False
    assert short["missing"] == ["dispatch_counts"]
    assert "dispatch_counts" in runner.correctness_failure(short)
    full = runner.correctness_summary(required, ["dispatch_rows", "dispatch_counts"])
    assert full["passed"] is True
    assert full["missing"] == []
    assert runner.correctness_failure(full) is None


def test_the_runner_requires_nothing_of_an_undeclared_handler():
    """An L0 baseline has no token list, and is neither failed nor silently passed."""
    case = spec("LINK-001")
    task = {"correctness_requirements": list(case.correctness)}
    required = runner.correctness_requirements(task, case, "default")
    summary = runner.correctness_summary(required, None)
    assert summary["declared"] == ["payload_bytes"]
    assert summary["required"] == []
    assert summary["checked"] == []
    assert summary["token_source"] == "undeclared"
    assert summary["passed"] is True
    assert runner.correctness_failure(summary) is None


def test_the_runner_narrows_the_requirement_to_the_variant():
    """A fixed-owner planner case cannot be required to prove the planner stages."""
    case = spec("LAYER-003")
    task = {"correctness_requirements": list(case.correctness)}
    planner = runner.correctness_requirements(task, case, "fresh_plan")
    plain = runner.correctness_requirements(task, case, FIXED_OWNER)
    assert "planner_stages" in planner
    assert "planner_stages" not in plain
    assert set(plain) < set(planner)
    summary = runner.correctness_summary(plain, plain)
    assert summary["passed"] is True
    # The union alone would fail the fixed-owner variant of a correct handler.
    union = runner.correctness_summary(task["correctness_requirements"], plain)
    assert union["passed"] is False
    assert union["missing"] == ["planner_stages"]


class _FakeOperator:
    """A registry entry that builds the stub backend the runner will use."""

    id = "stub_backend"
    status = "integrated"
    reason = None
    capabilities = frozenset({"dispatch"})
    constraints = {}
    traffic_model = None
    api = "stub_backend"
    source = "test"
    commit = "0" * 40

    def __init__(self, context):
        self.context = context

    def create(self):
        return StubBackend(self.context)


def test_the_runner_marks_an_under_proved_task_as_correctness_failed(
        cpu_context, tmp_path, monkeypatch):
    """A handler that proves fewer tokens than required fails the real run_task."""
    from benchmarks.cases import l1_communication
    from common.validation import CorrectnessError
    from schemas import result

    real = l1_communication.HANDLERS["l1.dispatch"]

    def under_proved(request):
        """The defect the gate exists for: the handler checks less than it declares."""
        prepared = real(request)
        prepared.metadata["correctness"] = ["dispatch_rows"]
        return prepared

    monkeypatch.setitem(l1_communication.HANDLERS, "l1.dispatch", under_proved)
    task = {
        "task_id": "COMM-001-stub-1-000", "case_id": "COMM-001", "level": "L1",
        "operation": "dispatch", "backend_id": "stub_backend",
        "config": {**cpu_context.config, "suite_id": "test"},
        "parameters": {"variant": "default", "message_bytes": None},
        "source_versions": {"adapter_commit": "0" * 40}, "baseline": False, "ep_size": 1,
        "suite_ids": ["test"], "case_category": "operator",
        # The declaration says the dispatch proves both row content and counts.
        "correctness_requirements": ["dispatch_rows", "dispatch_counts"],
    }
    manifest = {"run_id": "correctness-gate", "environment": {}, "tasks": [task]}
    record = result(manifest, task)
    monkeypatch.setattr(runner, "registry", lambda: {"stub_backend": _FakeOperator(cpu_context)})

    with pytest.raises(CorrectnessError) as raised:
        runner.run_task(cpu_context, task, record, tmp_path, profile=False)

    assert record["status"] == "correctness_failed"
    assert "dispatch_counts" in record["error_reason"]
    assert "dispatch_counts" in str(raised.value)
    assert record["correctness"]["passed"] is False
    assert record["correctness"]["required"] == ["dispatch_rows", "dispatch_counts"]
    assert record["correctness"]["checked"] == ["dispatch_rows"]
    assert record["correctness"]["missing"] == ["dispatch_counts"]
