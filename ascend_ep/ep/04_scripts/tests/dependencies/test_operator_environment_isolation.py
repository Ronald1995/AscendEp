"""One operator, one interpreter: the operator-level environment mapping is executable.

These tests cover the decision layer (which environment an operator resolves to, which
closure fills it, and what happens when the venv does not exist), not the creation of a
venv, which needs a real host.
"""
from pathlib import Path

import pytest

from common import operator_environments, registry
from scripts import dependency_plan


def test_every_operator_has_its_own_environment_or_its_own_closure():
    """Own venv by default; a shared one is only legal when it is the operator's closure."""
    default, assigned = registry.environment_assignments()
    closures = registry.environment_closures()
    operators = registry.registry()
    assert set(assigned) == set(operators)
    shared = 0
    for operator_id, environment in assigned.items():
        if environment == f"operator_{operator_id}":
            continue
        shared += 1
        assert environment == closures[operator_id], (operator_id, environment,
                                                      closures[operator_id])
    # The validated families are the only shared environments: deep_ep_lueelu (9 operators),
    # moonep_npu (2), moonep_dedup (1), plus the two Megatron families added when the single
    # `megatron` pin was split -- megatron_core (2 operators, Core 0.20.0) and mindspeed
    # (2 operators, Core 0.12.1), and mc2_v3_legacy (1 operator, the V3 context dispatch,
    # whose tiling window contract needs ops-transformer 68a67e1 instead of the CANN 9.2.1
    # build).  A Megatron operator that is *not* in these counts would be running against a
    # revision nobody validated.
    assert shared == 17, shared
    for operator_id in ("allgather_megatron", "alltoall_megatron"):
        assert assigned[operator_id] == closures[operator_id] == "megatron_core", operator_id
    for operator_id in ("allgather_overlap_mindspeed", "hierarchical_alltoallv_mindspeed"):
        assert assigned[operator_id] == closures[operator_id] == "mindspeed", operator_id


def test_the_operator_environment_materialises_from_the_template():
    declared = registry.environments()
    entry = registry.declared_environment("operator_allgather_hccl", declared)
    assert entry is not None
    assert entry["implicit"] is True
    assert entry["isolated"] is True
    assert entry["inherits"] == "base"
    assert entry["runtime"]["inherit_system_site_packages"] is True


def test_the_closure_is_the_dependency_family_not_the_operator():
    closures = registry.environment_closures()
    assert closures["deepep_lueelu"] == "deep_ep_lueelu"
    assert closures["moonep_server_dedup"] == "moonep_dedup"
    assert closures["allgather_hccl"] == "base"


def test_resolve_reports_a_missing_venv_instead_of_falling_back(tmp_path):
    record = operator_environments.resolve("alltoall_hccl", root=tmp_path)
    assert record["environment"] == "operator_alltoall_hccl"
    assert record["closure"] == "base"
    assert record["status"] == "missing"
    assert record["present"] is False
    # No silent substitution by the current interpreter.
    assert operator_environments.interpreter("alltoall_hccl", root=tmp_path) is None


def test_resolve_finds_a_created_venv(tmp_path):
    venv = tmp_path / "operator_alltoall_hccl" / "bin"
    venv.mkdir(parents=True)
    python = venv / "python"
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    record = operator_environments.resolve("alltoall_hccl", root=tmp_path)
    assert record["status"] == "ready"
    assert Path(record["interpreter"]) == python


def test_a_base_environment_runs_in_the_invoking_interpreter(tmp_path, monkeypatch):
    # An operator may still be mapped to a shared, non-isolated environment on purpose.
    monkeypatch.setattr(registry, "environment_assignments",
                        lambda: ("base", {"allgather_hccl": "base"}))
    monkeypatch.setattr(registry, "environment_closures", lambda: {"allgather_hccl": "base"})
    record = operator_environments.resolve("allgather_hccl", root=tmp_path)
    assert record["status"] == "base"
    assert record["isolated"] is False
    assert record["interpreter"]


def test_a_plan_for_one_operator_lands_in_its_own_environment(tmp_path):
    plan = dependency_plan.build_plan(
        "all", {"offline": True, "source_cache": str(tmp_path), "wheelhouse": None,
                "check_only": False, "environments": ["deep_ep_lueelu"]})
    target = operator_environments.resolve("deepep_lueelu", root=tmp_path)
    moved = dependency_plan.retarget_plan(plan, target)
    assert moved["operator"] == "deepep_lueelu"
    assert moved["environment"] == target["environment"]
    assert moved["closure"] == "deep_ep_lueelu"
    environments = {step.get("environment") for step in moved["steps"]}
    # deepep_lueelu now runs in its validated family env, so every step lands there.
    assert environments <= {target["environment"]}
    # The base/npu requirement files are inherited, so their pip steps must not be repeated.
    for step in moved["steps"]:
        for requirement in dependency_plan.INHERITED_REQUIREMENTS:
            assert requirement not in step.get("command", ""), step


def test_the_deep_ep_family_shares_the_validated_environment(tmp_path):
    """The family installs one colliding module name, so sharing *is* the isolation."""
    left = operator_environments.resolve("deepep_lueelu", root=tmp_path)
    right = operator_environments.resolve("megamoe_lueelu", root=tmp_path)
    assert left["closure"] == right["closure"] == "deep_ep_lueelu"
    assert left["environment"] == right["environment"] == "deep_ep_lueelu"


def test_the_creator_and_the_resolver_share_one_environment_root():
    """A venv created by env_manager must be the one the resolver finds."""
    from scripts import env_manager

    assert Path(env_manager.DEFAULT_ENVS_ROOT) == operator_environments.env_root()
