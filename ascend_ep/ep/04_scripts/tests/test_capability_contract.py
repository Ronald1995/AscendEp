"""The adapter capability contract: declared by the adapter, compared with the registry.

``operator_checks.check_capabilities`` used to assert
``backend.capabilities() == spec.capabilities`` while ``capabilities()`` returned
``self.spec.capabilities``.  The assertion compared the registry with itself, so no
registry entry could ever be caught over-declaring an operation.

These tests exercise the two independent declarations instead:

* :func:`test_capability_implementation` -- what each executable adapter implements
  is exactly what the registry claims, and ``capabilities()`` reports the adapter's
  own set rather than echoing the spec.  It also pins the failure behaviour with two
  stub adapters: one declares a capability it has no entry point for (must raise
  :class:`~common.backend.CapabilityContractError`), one declares nothing (must
  report nothing rather than the spec's claim).
* :func:`test_registry_does_not_overdeclare_capabilities` -- every capability the
  registry claims is backed by an entry point the adapter class overrides.  This is
  the test that fails when the registry over-declares.
"""
from types import SimpleNamespace

import pytest

from common.backend import CAPABILITY_ENTRY_POINTS, CapabilityContractError, EPBackend
from common.registry import CAPABILITIES, capabilities_for, registry

from operator_checks import registry_claim

#: Adapter statuses that may execute a case (``common.scheduler.EXECUTABLE_STATUSES``).
EXECUTABLE = ("integrated", "historical_verified")

#: Hardware spellings a run-time capability question may use: a family name, a model
#: number and ``None`` (a host whose SoC is unknown).
HARDWARE = (None, "Ascend910_93", "Ascend950", "Ascend910B4")


def executable_specs():
    """The registry entries that claim to be runnable, in declaration order."""
    return {name: spec for name, spec in registry().items() if spec.status in EXECUTABLE}


def unbacked_capabilities(cls, capabilities):
    """``[(capability, entry_points)]`` for claims ``cls`` has no entry point for."""
    return [(capability, CAPABILITY_ENTRY_POINTS[capability])
            for capability in sorted(capabilities)
            if not any(getattr(cls, name, None) is not getattr(EPBackend, name, None)
                       for name in CAPABILITY_ENTRY_POINTS[capability])]


def test_capability_implementation():
    """Each executable adapter implements exactly the registry's claim, by itself."""
    specs = executable_specs()
    assert specs, "the registry marks no operator as executable"
    for operator_id, spec in specs.items():
        backend = spec.create()
        assert isinstance(backend, EPBackend), operator_id
        implemented = backend.implemented_capabilities()
        claim = registry_claim(spec)
        assert set(implemented) == claim, (
            f"{operator_id}: {type(backend).__name__} implements {sorted(implemented)} "
            f"but the registry claims {sorted(claim)} "
            f"(claimed without an implementation: {sorted(claim - set(implemented))}; "
            f"implemented without a claim: {sorted(set(implemented) - claim)})")
        # The baseline list is what every supported SoC family provides, so the
        # implementation must cover it even when the claim is a per-hardware union.
        assert set(spec.capabilities) <= set(implemented), (
            f"{operator_id}: baseline capabilities "
            f"{sorted(set(spec.capabilities) - set(implemented))} are not implemented")
        assert backend.capabilities() == implemented
        assert backend.capabilities() is not spec.capabilities, (
            f"{operator_id}: capabilities() must not hand back the registry's object")
        assert backend.declared_capabilities() == spec.capabilities
        # A concrete adapter may not be a bare EPBackend: that would make the
        # capability declaration meaningless.
        assert type(backend) is not EPBackend, operator_id

    class UnderDeclaring(EPBackend):
        """Declares two capabilities but implements only the dispatch entry point."""

        CAPABILITIES = ("dispatch", "chunk_pipeline")

        def dispatch(self, work, cached=None):
            return work

    spec = SimpleNamespace(id="stub_operator", capabilities=("dispatch", "chunk_pipeline"))
    stub = UnderDeclaring(spec)
    with pytest.raises(CapabilityContractError) as error:
        stub.implemented_capabilities()
    message = str(error.value)
    assert "stub_operator" in message, message
    assert "chunk_pipeline" in message, message
    assert "chunk_forward" in message, message
    assert "dispatch" not in message.split("chunk_pipeline", 1)[1], (
        f"the failure must name only the unbacked capability: {message}")

    class Silent(EPBackend):
        """Declares nothing at all."""

    silent = Silent(SimpleNamespace(id="silent", capabilities=("dispatch", "moe_forward")))
    assert silent.implemented_capabilities() == ()
    assert silent.capabilities() == (), "a silent stub must not report the spec's claim"
    assert silent.declared_capabilities() == ("dispatch", "moe_forward")


def test_registry_does_not_overdeclare_capabilities():
    """Every claim is backed by an entry point the concrete adapter class overrides."""
    problems = []
    for operator_id, spec in registry().items():
        backend = spec.create()
        cls = type(backend)
        claim = registry_claim(spec)
        for capability, names in unbacked_capabilities(cls, claim):
            problems.append(
                f"{operator_id}: the registry claims {capability!r} but {cls.__name__} "
                f"overrides none of {', '.join(f'{name}()' for name in names)}")
        missing_claim = sorted(claim - set(backend.CAPABILITIES))
        if missing_claim:
            problems.append(
                f"{operator_id}: the registry claims {missing_claim} but "
                f"{cls.__name__}.CAPABILITIES does not declare "
                f"{'them' if len(missing_claim) > 1 else 'it'}")
    assert not problems, "the registry over-declares capabilities:\n  " + "\n  ".join(problems)

    # Negative control: the check above must reject a claim nothing implements, so a
    # passing run means every claim was really verified.
    only_forward = registry()["megamoe_cann"]  # implements moe_forward and nothing else
    cls = type(only_forward.create())
    assert unbacked_capabilities(cls, {"moe_forward"}) == []
    assert unbacked_capabilities(cls, {"moe_forward", "quantized_fusion"}) == [
        ("quantized_fusion", ("quantized_fusion",))]


def test_the_entry_point_table_covers_the_vocabulary():
    """Every capability in the governed vocabulary resolves to a real base method."""
    assert set(CAPABILITY_ENTRY_POINTS) == set(CAPABILITIES)
    assert len(CAPABILITIES) == 27, (
        "the capability vocabulary is governed by common.registry.CAPABILITIES; a new "
        "name needs an entry in CAPABILITY_ENTRY_POINTS and an adapter that implements it")
    assert len(set(CAPABILITIES)) == len(CAPABILITIES), "duplicate capability name"
    for capability, names in CAPABILITY_ENTRY_POINTS.items():
        assert names, f"{capability} has no entry point"
        for name in names:
            method = getattr(EPBackend, name, None)
            assert callable(method), (
                f"{capability} is resolved through {name}(), which EPBackend does not define")


def test_capabilities_no_longer_reads_the_registry_spec():
    """``capabilities()`` answers from the adapter, even if the spec claim changes."""
    backend = registry()["megamoe_cann"].create()
    backend.spec = SimpleNamespace(id="megamoe_cann", capabilities=("moe_forward", "combine",
                                                                    "quantized_fusion"))
    assert backend.capabilities() == ("moe_forward",)
    assert backend.declared_capabilities() == ("moe_forward", "combine", "quantized_fusion")


def test_capabilities_for_hardware_is_the_intersection():
    """A run-time hardware query is registry claim ∩ adapter implementation."""
    for operator_id, spec in registry().items():
        backend = spec.create()
        implemented = set(backend.implemented_capabilities())
        for hardware in HARDWARE:
            answered = backend.capabilities_for_hardware(hardware)
            assert answered == set(capabilities_for(spec, hardware)) & implemented, (
                f"{operator_id} on {hardware!r}: expected the registry's set intersected "
                f"with the implementation")
            assert answered <= implemented
            assert answered <= set(capabilities_for(spec, hardware))
    # Where the registry declares a hardware split, some family must really provide
    # less than the adapter's full set -- otherwise the intersection would be a
    # no-op and the split would be meaningless.
    split = {name: spec for name, spec in registry().items() if spec.hardware_overrides()}
    if split:
        narrowed = [name for name, spec in split.items()
                    if any(set(capabilities_for(spec, hardware)) < registry_claim(spec)
                           for hardware in HARDWARE)]
        assert narrowed, (
            "capabilities_by_hardware is declared but no family narrows the set: "
            f"{sorted(split)}")
