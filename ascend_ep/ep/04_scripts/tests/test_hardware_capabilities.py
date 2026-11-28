"""Capability resolution is per hardware family, and the verdict is per host.

These tests pin the two properties the governance refactor exists for:

* ``capabilities`` is the *baseline* every supported SoC family provides, and
  ``capabilities_by_hardware`` is the complete set for a named family; an
  unlisted or unknown host falls back to the baseline instead of a guess.
* the scheduler resolves a case's requirement against that set, so a 950DT plan
  records an ``unsupported`` verdict with a reason naming the hardware instead of
  scheduling a case the adapter cannot run there.

The smoke path and the Full-Benchmark path are compared through their real public
entry points (``scripts.npu_smoke.build_plan`` / ``common.scheduler.make_plan``),
never by re-deriving the rule in the test.
"""
from dataclasses import replace

import pytest
import yaml

from common import smoke_profile
from common.case_spec import canonical_specs, catalog
from common.config import apply_hardware
from common.registry import (SOC_FAMILIES, capabilities_for, hardware_family, registry,
                             soc_of)
from common.scheduler import (available_capabilities, make_plan, required_capabilities,
                              setup_capabilities)
from scripts import npu_smoke

MC2 = "mc2_dispatch_cann_v3"


# ---------------------------------------------------------------------------
# capabilities_for semantics
# ---------------------------------------------------------------------------

def test_hardware_capabilities():
    spec = registry()[MC2]
    overrides = spec.hardware_overrides()
    baseline = frozenset(spec.capabilities)
    assert baseline, "the adapter must declare what every supported family provides"
    # A listed family resolves *its complete declared set*, not the baseline.
    assert "Ascend910_93" in overrides
    assert {"combine", "moe_forward"} <= set(overrides["Ascend910_93"])
    assert set(capabilities_for(spec, "Ascend910_93")) == set(overrides["Ascend910_93"])
    # A known family without a per-family declaration falls back to the baseline.
    unlisted = [family for family in SOC_FAMILIES if family not in overrides]
    assert unlisted, "expected at least one family with no per-family declaration"
    for family in unlisted:
        assert set(capabilities_for(spec, family)) == baseline
    # An unknown / absent host cannot be resolved, so it resolves the baseline
    # rather than guessing a family.
    assert hardware_family(None) is None
    assert set(capabilities_for(spec, None)) == baseline
    assert set(capabilities_for(spec, "some-future-board")) == baseline
    # A model string resolves exactly like its family (listed or not).
    for family, model in (("Ascend950", "Ascend950DT_9582"),
                          ("Ascend910_93", "Ascend910_93"),
                          ("Ascend910B", "Ascend910B4")):
        assert hardware_family(model) == family
        assert set(capabilities_for(spec, model)) == set(capabilities_for(spec, family))
    # An adapter with no per-family declaration is identical on every host.
    plain = registry()["alltoall_hccl"]
    assert capabilities_for(plain, "Ascend950") == tuple(plain.capabilities)
    assert capabilities_for(plain, None) == tuple(plain.capabilities)


def _fake_registry(tmp_path, entry):
    """A registry tree with one adapter entry, for validation tests."""
    root = tmp_path / "operators"
    root.mkdir(parents=True)
    (root / "registry.yaml").write_text(yaml.safe_dump({
        "schema_version": 1,
        "operators": {"fake_adapter": {
            "status": "integrated", "source": "test", "commit": None, "api": "test",
            "constraints": {}, **entry}},
    }), encoding="utf-8")
    environments = tmp_path / "environments"
    environments.mkdir(parents=True)
    (environments / "map.yaml").write_text(yaml.safe_dump({
        "schema_version": 1, "default": "base", "operators": {}}), encoding="utf-8")
    return root, environments, environments / "map.yaml"


def test_registry_rejects_a_per_family_set_that_drops_a_baseline_capability(
        tmp_path, monkeypatch):
    from common import registry as registry_module

    root, environments, map_path = _fake_registry(tmp_path, {
        "capabilities": ["dispatch"],
        # A per-family set is the *complete* set for that family, so it may not
        # silently drop the baseline it claims every family provides.
        "capabilities_by_hardware": {"Ascend910_93": []},
    })
    monkeypatch.setattr(registry_module, "OPERATORS", root)
    monkeypatch.setattr(registry_module, "ENVIRONMENTS", environments)
    monkeypatch.setattr(registry_module, "ENVIRONMENT_MAP", map_path)
    with pytest.raises(ValueError, match="omits baseline"):
        registry_module.registry()

    # An unknown family key is refused too: a typo must not create a silent family.
    root, environments, map_path = _fake_registry(tmp_path / "typo", {
        "capabilities": ["dispatch"],
        "capabilities_by_hardware": {"Ascend9999": ["dispatch"]},
    })
    monkeypatch.setattr(registry_module, "OPERATORS", root)
    monkeypatch.setattr(registry_module, "ENVIRONMENTS", environments)
    monkeypatch.setattr(registry_module, "ENVIRONMENT_MAP", map_path)
    with pytest.raises(ValueError, match="unknown SoC family"):
        registry_module.registry()


# ---------------------------------------------------------------------------
# mc2_dispatch_cann_v3: 950DT vs A3
# ---------------------------------------------------------------------------

def _mc2_config(soc):
    """The committed smoke profile's configuration for one host."""
    profile = smoke_profile.load().get(MC2)
    return apply_hardware(profile.config, {"soc": soc})


def _plan(config, cases):
    return make_plan([config], operators=[MC2], cases=list(cases))


def _statuses(tasks, case_id):
    selected = [task for task in tasks if task["case_id"] == case_id]
    assert selected, case_id
    return {(task["status"], task["reason"]) for task in selected}


def test_mc2_v3_950dt_capabilities():
    config = _mc2_config("Ascend950")
    # COMM-001 is a dispatch case: the baseline capability is present.
    tasks = _plan(config, ["COMM-001", "MOE-001", "COMM-003"])
    assert _statuses(tasks, "COMM-001") == {("not_run", None)}
    # MOE-001 needs moe_forward and COMM-003 (combine) needs combine.  Both are
    # declared for A3 only, so on 950 they are `unsupported`, named as such.
    for case_id, capability in (("MOE-001", "moe_forward"), ("COMM-003", "combine")):
        verdicts = _statuses(tasks, case_id)
        assert len(verdicts) == 1, verdicts
        status, reason = next(iter(verdicts))
        assert status == "unsupported", (case_id, verdicts)
        assert capability in reason and "Ascend950" in reason, reason
        assert "Ascend910_93" in reason, reason

    # The invariant: nothing is left `not_run` while a capability it needs is
    # absent on this host.  Planned over the whole L1-L4 catalog so a new case
    # cannot quietly break it.
    cases = sorted(case.id for case in canonical_specs().values() if case.level != "L0")
    every = make_plan([config], operators=[MC2], levels=None, cases=cases)
    assert every
    spec = registry()[MC2]
    effective = available_capabilities(spec, config)
    # The host resolves its own family's declaration, not the other family's.
    assert set(effective) == set(capabilities_for(spec, "Ascend950"))
    assert "combine" not in effective and "moe_forward" not in effective
    declared_elsewhere = set().union(*spec.hardware_overrides().values())
    for task in every:
        case = catalog()[task["case_id"]]
        needed = (set(required_capabilities(case, MC2))
                  | set(setup_capabilities(case, MC2)))
        missing = needed - set(effective)
        if task["status"] == "not_run":
            assert not missing, (task["case_id"], missing)
        elif (missing and missing <= declared_elsewhere
              and task["reason"].startswith(("operation requires",
                                             "case preparation requires"))):
            # A gap the adapter declares for another family must be explained by
            # the hardware, not left as a generic "requires X".
            families = [family for family, capabilities in spec.hardware_overrides().items()
                        if missing <= set(capabilities)]
            assert families, (task["case_id"], missing)
            assert any(family in task["reason"] for family in families), \
                (task["case_id"], task["reason"])


def test_mc2_v3_a3_capabilities():
    config = _mc2_config("Ascend910_93")
    tasks = _plan(config, ["COMM-001", "MOE-001"])
    assert _statuses(tasks, "COMM-001") == {("not_run", None)}
    assert _statuses(tasks, "MOE-001") == {("not_run", None)}
    # The override really took effect: combine is available only through it.
    assert "combine" in available_capabilities(registry()[MC2], config)


# ---------------------------------------------------------------------------
# smoke plan == full-benchmark plan
# ---------------------------------------------------------------------------

def _smoke_verdicts(table, hardware):
    tasks, _owners = npu_smoke.build_plan(table, "operators", direction="both",
                                          hardware=hardware)
    return {(task["case_id"], task["backend_id"]): (task["status"], task["reason"])
            for task in tasks}


def _full_verdicts(profiles):
    """The Full-Benchmark path: ``make_plan`` over each profile's own config."""
    planned = {}
    for profile in profiles:
        for case_id in (profile.case, profile.backward_case):
            if case_id is None:
                continue
            for task in make_plan([profile.config], operators=[profile.operator],
                                  cases=[case_id]):
                planned[(task["case_id"], task["backend_id"])] = (task["status"],
                                                                  task["reason"])
    return planned


@pytest.mark.parametrize("soc", ["Ascend950", "Ascend910_93", None])
def test_smoke_and_full_plan_capability_consistency(soc):
    hardware = {"soc": soc}
    table = smoke_profile.load(hardware=hardware)
    assert _smoke_verdicts(table, hardware) == _full_verdicts(table)
    # The smoke tasks really carry the host the verdict was resolved for, which is
    # what makes the equality above meaningful rather than accidental.
    tasks, _owners = npu_smoke.build_plan(table, "operators", hardware=hardware)
    assert tasks
    assert {soc_of(task["config"]) for task in tasks} == {soc}


def test_both_paths_agree_on_a_hardware_sensitive_case():
    """A case the profile cannot choose still gets the same verdict from both paths."""
    profile = smoke_profile.load().get(MC2)
    expected = {"Ascend950": "unsupported", "Ascend910_93": "not_run", None: "unsupported"}
    for soc, status in expected.items():
        config = apply_hardware(profile.config, {"soc": soc})
        sensitive = replace(profile, case="MOE-001", level="L3", direction="forward",
                            backward_case=None, backward_level=None,
                            hardware={"soc": soc} if soc else {}, config=config)
        table = smoke_profile.ProfileTable(
            profiles={sensitive.operator: sensitive})
        smoke = _smoke_verdicts(table, {"soc": soc})
        full = {(task["case_id"], task["backend_id"]): (task["status"], task["reason"])
                for task in make_plan([config], operators=[MC2], cases=["MOE-001"])}
        assert smoke == full, (soc, smoke, full)
        assert smoke[("MOE-001", MC2)][0] == status, (soc, smoke)
