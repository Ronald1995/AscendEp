"""Native backend contract, adapter capability declaration and execution outcomes.

## A capability is declared by the adapter, never copied from the registry

``capabilities()`` used to return ``self.spec.capabilities``, and
``operator_checks.check_capabilities`` then asserted that the two were equal.  That
assertion compared the registry with itself: an adapter whose code implemented
nothing still "reported" every capability the registry claimed, so a registry entry
that over-declared an operation could never be caught.

The declaration therefore has two independent levels, and the contract is the
*comparison* between them:

``EPBackend.CAPABILITIES``
    what **this adapter's code** implements, declared by the adapter class itself.
    It is never read from, defaulted to, or merged with the registry.
``spec.capabilities``
    what the **registry claims**.  :meth:`EPBackend.declared_capabilities` exposes
    that claim so a check can compare it; nothing in this module trusts it.

:data:`CAPABILITY_ENTRY_POINTS` resolves every capability in
:data:`common.registry.CAPABILITIES` to the method(s) that constitute a real
implementation entry point, and :meth:`EPBackend.implemented_capabilities` refuses
to report a declared capability whose entry point the concrete class does not
override.  A defective declaration is reported as
:class:`CapabilityContractError`, never silently trimmed: an over-declaring adapter
is a bug to fix, not a set to normalise.

## Where a run-time capability question is answered

Planning asks the *registry* (:func:`common.registry.capabilities_for`).
A running adapter answers for itself through
:meth:`EPBackend.capabilities_for_hardware`, which intersects the registry's
per-hardware set with the adapter's implementation.  That is the only place a
run-time capability query belongs: an adapter must not import the planner to answer
what it can do on the board it is running on.
"""
from dataclasses import dataclass
from typing import Any

from common.registry import CAPABILITIES, capabilities_for


class BenchmarkUnavailable(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


class CapabilityContractError(RuntimeError):
    """A declared capability that the adapter's own code cannot back.

    Raised by :meth:`EPBackend.implemented_capabilities` instead of dropping the
    capability, so a wrong declaration surfaces as a contract failure that names the
    operator, the capability and the method(s) that would have to be implemented.
    """


@dataclass
class DispatchResult:
    expert_input: Any
    expert_token_counts: tuple[int, ...]
    routing_handle: Any
    layout: str
    expert_ids: Any = None
    route_slots: Any = None
    completion: Any = None


@dataclass
class CombineResult:
    output: Any
    completion: Any = None


#: Capability -> the method name(s) on :class:`EPBackend` that constitute a real
#: implementation.  A tuple is a *disjunction*: the capability is implemented when
#: the concrete adapter overrides at least one of the named methods.
#:
#: The table exists because a capability name is not always a method name.  Where both
#: spellings are plausible, the adapter may implement either: its own capability-worded
#: entry point (declared on :class:`EPBackend` for exactly this reason) or the concrete
#: method the case handler calls.
#:
#: * the gradients (``moe_backward``, ``router_weight_grad``, ``expert_weight_grad``)
#:   and the replay graph (``recompute``, ``router_layer``) come out of the forward
#:   pass, so the forward entry point is what proves them.  A planner-managed or
#:   dedup training adapter differentiates its own planned/dedup dispatch instead, so
#:   those entry points count for the same capabilities;
#: * ``fused_backward`` differentiates the same fused forward graph, unless the
#:   adapter exposes an explicit fused backward call;
#: * ``chunk_pipeline`` is driven through ``chunk_forward``;
#: * ``tile_schedule`` and ``comm_resources`` are both measured through
#:   ``tuned_dispatch`` -- the L2 tile/resource cases call that one method with a
#:   different variant;
#: * ``cached_dispatch`` reuses a route handle through ``dispatch()``'s ``cached``
#:   argument, while ``async_dispatch``/``async_combine`` submit through
#:   ``issue_dispatch``/``issue_combine`` -- exactly what the L1 async handlers call;
#: * ``combine_add_rmsnorm`` has two accepted spellings: the canonical name and the
#:   legacy ``rmsnorm_combine`` the current CANN adapter implements;
#: * ``dedup_training`` prepares a training buffer, and ``rank_dedup``/``server_dedup``
#:   dispatch through ``deduplicated_dispatch``.
#:
#: Every one of the 27 names in :data:`common.registry.CAPABILITIES` must appear here;
#: :func:`_check_entry_point_table` enforces that at import time.
CAPABILITY_ENTRY_POINTS: dict[str, tuple[str, ...]] = {
    # -- communication --------------------------------------------------------
    "dispatch": ("dispatch",),
    "cached_dispatch": ("dispatch",),
    "async_dispatch": ("issue_dispatch",),
    "combine": ("combine",),
    "async_combine": ("issue_combine",),
    "combine_add_rmsnorm": ("combine_add_rmsnorm", "rmsnorm_combine"),
    "quantized_dispatch": ("quantized_dispatch",),
    "planned_dispatch": ("planned_dispatch",),
    # -- expert compute -------------------------------------------------------
    "moe_forward": ("moe_forward",),
    "moe_backward": ("moe_forward", "planned_dispatch", "deduplicated_dispatch"),
    "router_weight_grad": ("moe_forward", "planned_dispatch", "deduplicated_dispatch"),
    "expert_weight_grad": ("moe_forward", "planned_dispatch", "deduplicated_dispatch"),
    "fused_backward": ("fused_backward", "moe_forward", "dispatch_gmm", "gmm_combine"),
    "recompute": ("moe_forward",),
    "router_layer": ("moe_forward",),
    "dynamic_shapes": ("dispatch", "moe_forward"),
    # -- fusion ---------------------------------------------------------------
    "dispatch_gmm": ("dispatch_gmm",),
    "gmm_combine": ("gmm_combine",),
    "quantized_fusion": ("quantized_fusion",),
    "chunk_pipeline": ("chunk_pipeline", "chunk_forward"),
    "tile_schedule": ("tile_schedule", "tuned_dispatch"),
    "comm_resources": ("comm_resources", "tuned_dispatch"),
    # -- overlap --------------------------------------------------------------
    "concurrent": ("concurrent_forward",),
    # -- planner / dedup / training -------------------------------------------
    "dynamic_planner": ("planned_dispatch",),
    "rank_dedup": ("deduplicated_dispatch",),
    "server_dedup": ("deduplicated_dispatch",),
    "dedup_training": ("prepare_training",),
}


def _unimplemented(backend, name):
    """Name the entry point a backend does not implement."""
    raise NotImplementedError(
        f"{type(backend).__name__} implements no {name}() entry point")


def _overrides(cls, name):
    """True when ``cls`` -- the concrete adapter class -- defines ``name`` itself.

    Compares the attribute the adapter resolves against the one :class:`EPBackend`
    provides: identity of the function object is the proof that the concrete class
    (or a base adapter between it and :class:`EPBackend`) really implements the
    entry point rather than inheriting the contract's own stub.
    """
    return getattr(cls, name, None) is not getattr(EPBackend, name, None)


class EPBackend:
    """Contract every EP operator adapter implements.

    ``completion_semantics`` is part of the contract, not documentation: the
    runner records the guarantee a measurement actually has, so a submit-only
    adapter can never be reported as a completed transfer.
    """

    #: What **this adapter's code** implements, declared by the adapter class itself
    #: and never copied from ``spec.capabilities``.  The registry's claim lives in
    #: :meth:`declared_capabilities`; the contract is the comparison between the two.
    #: Declaring a capability here is a promise that the entry point named in
    #: :data:`CAPABILITY_ENTRY_POINTS` is overridden by this class.
    CAPABILITIES: tuple[str, ...] = ()

    #: Strongest completion guarantee this adapter provides after ``wait``.
    COMPLETION = ("local_complete", "the adapter's completion handle is waited")
    #: Native API names this adapter calls; recorded as the result's `actual_api`.
    ACTUAL_API = None

    def __init__(self, spec):
        self.spec = spec
        self.context = None

    # -- capability declaration ------------------------------------------------

    def capabilities(self):
        """The capabilities this adapter's **code** implements.

        Returns :meth:`implemented_capabilities`; it deliberately does not read
        ``self.spec.capabilities``, so a registry entry cannot make an adapter
        report an operation it never implemented.
        """
        return self.implemented_capabilities()

    def declared_capabilities(self):
        """The capabilities the **registry** claims for this operator.

        Exposed so a check can compare it with :meth:`implemented_capabilities`
        instead of echoing it back as the implementation.
        """
        return tuple(self.spec.capabilities)

    def implemented_capabilities(self):
        """``CAPABILITIES``, after proving every declared capability has an entry point.

        For each declared capability at least one of the methods named by
        :data:`CAPABILITY_ENTRY_POINTS` must be overridden by the concrete adapter
        class.  A capability that fails that check raises
        :class:`CapabilityContractError` naming the operator, the capability and the
        missing method(s); it is never silently dropped from the returned set.
        """
        operator = getattr(self.spec, "id", type(self).__name__)
        declared = tuple(self.CAPABILITIES)
        unknown = sorted(set(declared) - set(CAPABILITIES))
        if unknown:
            raise CapabilityContractError(
                f"{operator}: {type(self).__name__} declares {unknown}, which "
                f"common.registry.CAPABILITIES does not define")
        for capability in declared:
            names = CAPABILITY_ENTRY_POINTS.get(capability, ())
            if not names:
                raise CapabilityContractError(
                    f"{operator}: capability {capability!r} has no entry point in "
                    f"CAPABILITY_ENTRY_POINTS, so it cannot be verified")
            if not any(_overrides(type(self), name) for name in names):
                raise CapabilityContractError(
                    f"{operator}: {type(self).__name__} declares capability "
                    f"{capability!r} but implements none of its entry point(s) "
                    f"{', '.join(f'{name}()' for name in names)}")
        return declared

    def capabilities_for_hardware(self, hardware):
        """Capabilities of this adapter on ``hardware``: registry set ∩ implementation.

        The registry knows what a SoC family provides
        (``capabilities``/``capabilities_by_hardware``); the adapter knows what its
        code implements.  The answer is the intersection, so neither side can claim a
        capability on its own, and a hardware-specific question is answered at run
        time without importing the planner.
        """
        claim = set(capabilities_for(self.spec, hardware))
        return frozenset(claim & set(self.implemented_capabilities()))

    def completion_semantics(self):
        """``(level, detail)`` describing what ``wait_until_ready`` proves."""
        return self.COMPLETION

    def actual_api(self):
        """The API identity a result may report, or ``None`` when it is unknown."""
        return self.ACTUAL_API or self.spec.api

    # -- lifecycle -------------------------------------------------------------

    def initialize(self, context):
        self.context = context

    def prepare(self, workload):
        return None

    def prepare_communication(self, workload):
        return None

    def prepare_training(self, workload):
        return None

    def wait_until_ready(self, result):
        completion = getattr(result, "completion", None)
        if completion is not None:
            completion.wait()
        return result

    def finalize(self):
        pass

    # -- entry-point surface ---------------------------------------------------
    #
    # Every method an adapter may implement as a *capability entry point*, declared
    # here so :meth:`implemented_capabilities` can prove an override instead of
    # trusting a name.  Both spellings are declared where both are real: the concrete
    # method the case handlers in ``benchmarks/cases`` call (``chunk_forward``,
    # ``tuned_dispatch``, ``rmsnorm_combine``) and the capability-worded name
    # (``chunk_pipeline``, ``tile_schedule``/``comm_resources``,
    # ``combine_add_rmsnorm``) an adapter may implement instead.  The
    # ``validate_*`` methods are optional correctness hooks rather than capability
    # entry points, so they stay out of this surface.

    def dispatch(self, work, cached=None):
        """Submit one dispatch; ``cached`` reuses a previous route layout."""
        _unimplemented(self, "dispatch")

    def issue_dispatch(self, work):
        """Submit a dispatch without waiting and return the wait callable."""
        _unimplemented(self, "issue_dispatch")

    def planned_dispatch(self, work):
        """Dispatch through a planner that decides the expert layout itself."""
        _unimplemented(self, "planned_dispatch")

    def deduplicated_dispatch(self, work):
        """Dispatch with rank or server deduplication of the routed tokens."""
        _unimplemented(self, "deduplicated_dispatch")

    def quantized_dispatch(self, work):
        """Dispatch that returns quantized rows (and their scales)."""
        _unimplemented(self, "quantized_dispatch")

    def combine(self, work, dispatched, rows):
        """Combine expert outputs back onto the routing slots."""
        _unimplemented(self, "combine")

    def issue_combine(self, work, dispatched, rows):
        """Submit a combine without waiting and return the wait callable."""
        _unimplemented(self, "issue_combine")

    def combine_add_rmsnorm(self, work, dispatched, rows, residual, gamma):
        """Canonical name of the fused combine + residual add + RMSNorm."""
        _unimplemented(self, "combine_add_rmsnorm")

    def rmsnorm_combine(self, work, dispatched, rows, residual, gamma):
        """Legacy spelling of :meth:`combine_add_rmsnorm` (kept for the L1 handler)."""
        _unimplemented(self, "rmsnorm_combine")

    def dispatch_gmm(self, work):
        """One fused entry point: dispatch followed by the first grouped matmul."""
        _unimplemented(self, "dispatch_gmm")

    def gmm_combine(self, work, activation):
        """One fused entry point: the second grouped matmul followed by combine."""
        _unimplemented(self, "gmm_combine")

    def fused_backward(self, work, output):
        """An explicit fused backward pass, when the adapter has one of its own.

        Most adapters differentiate ``moe_forward`` (or the fused ``dispatch_gmm`` /
        ``gmm_combine`` pair) with autograd and therefore implement the capability
        without this method; it exists for an adapter whose backward is a separate
        native call.
        """
        _unimplemented(self, "fused_backward")

    def moe_forward(self, work):
        """The whole MoE forward; its autograd graph carries the training gradients."""
        _unimplemented(self, "moe_forward")

    def tuned_dispatch(self, work, variant):
        """Return a dispatch callable for one tile/resource variant of the case."""
        _unimplemented(self, "tuned_dispatch")

    def tile_schedule(self, work, variant):
        """Capability-worded spelling of :meth:`tuned_dispatch`'s tile variant."""
        _unimplemented(self, "tile_schedule")

    def comm_resources(self, work, variant):
        """Capability-worded spelling of :meth:`tuned_dispatch`'s resource variant."""
        _unimplemented(self, "comm_resources")

    def chunk_forward(self, work, chunks):
        """The chunked MoE forward: the overlap schedule is the ``chunks`` parameter."""
        _unimplemented(self, "chunk_forward")

    def chunk_pipeline(self, work, chunks):
        """Capability-worded spelling of :meth:`chunk_forward`."""
        _unimplemented(self, "chunk_pipeline")

    def quantized_fusion(self, work):
        """The quantized fused dispatch + GMM path (MXFP8/INT8)."""
        _unimplemented(self, "quantized_fusion")

    def prepare_concurrent(self):
        """Allocate the second communication lane ``concurrent_forward`` uses."""
        _unimplemented(self, "prepare_concurrent")

    def concurrent_forward(self, work, other):
        """Drive two MoE forwards on overlapping communication lanes."""
        _unimplemented(self, "concurrent_forward")


class UnavailableBackend(EPBackend):
    def initialize(self, context):
        raise BenchmarkUnavailable(self.spec.status, self.spec.reason)


def _check_entry_point_table():
    """The entry-point table must cover the vocabulary and name real base methods."""
    missing = sorted(set(CAPABILITIES) - set(CAPABILITY_ENTRY_POINTS))
    if missing:
        raise RuntimeError(
            f"CAPABILITY_ENTRY_POINTS does not cover the capability vocabulary: {missing}")
    unknown = sorted(set(CAPABILITY_ENTRY_POINTS) - set(CAPABILITIES))
    if unknown:
        raise RuntimeError(
            f"CAPABILITY_ENTRY_POINTS names capabilit(ies) the vocabulary does not "
            f"define: {unknown}")
    absent = sorted({name for names in CAPABILITY_ENTRY_POINTS.values() for name in names
                     if not callable(getattr(EPBackend, name, None))})
    if absent:
        raise RuntimeError(
            f"CAPABILITY_ENTRY_POINTS names methods EPBackend does not define: {absent}")


_check_entry_point_table()
