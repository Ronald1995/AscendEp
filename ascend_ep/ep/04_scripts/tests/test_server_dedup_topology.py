"""One server-dedup topology rule, shared by the Smoke and the Full Benchmark.

``operators/moonep_server_dedup/backend.py`` refuses to run server dedup unless the
EP group is whole eight-rank boards, one board per server id.  That rule is applied
at planning time by ``common.topology.server_map`` (which ``common.scheduler`` calls)
and the composed topology comes from the same ``common.plan.compose_topology`` in
both paths, so a Full-Benchmark plan and a smoke plan cannot disagree about whether
a declared layout is legal.
"""
from copy import deepcopy
from dataclasses import replace

from common import smoke_profile
from common.case_spec import catalog
from common.plan import compose_topology
from common.scheduler import make_plan
from common.topology import BLOCKED_TOPOLOGY, RANKS_PER_SERVER, server_map

OPERATOR = "moonep_server_dedup"
CASE = "COMM-010"


def _profile():
    return smoke_profile.load().get(OPERATOR)


def _verdict(config):
    tasks = make_plan([config], operators=[OPERATOR], cases=[CASE])
    assert tasks, "the planner must expand the case"
    return {(task["status"], task["reason"]) for task in tasks}


def test_server_dedup_topology():
    # A whole board at EP8 and two whole boards at EP16.
    one_board = {"server_ids": [0] * RANKS_PER_SERVER}
    two_boards = {"server_ids": [0] * RANKS_PER_SERVER + [1] * RANKS_PER_SERVER}
    assert server_map({"distributed": {"ep_size": 8}, "topology": one_board}) == (
        [0] * 8, None)
    assert server_map({"distributed": {"ep_size": 16}, "topology": two_boards}) == (
        [0] * 8 + [1] * 8, None)

    rejected = {
        "missing map": ({"distributed": {"ep_size": 8}, "topology": {}}, "declares none"),
        "wrong length": ({"distributed": {"ep_size": 8},
                          "topology": {"server_ids": [0] * 7}}, "7 entries"),
        "split board": ({"distributed": {"ep_size": 16},
                         "topology": {"server_ids": [0] * 4 + [1] * 4 + [1] * 8}},
                        "must be one physical board"),
        "server count": ({"distributed": {"ep_size": 16},
                          "topology": {"server_ids": [0] * 16}}, "needs exactly 2"),
        "not whole boards": ({"distributed": {"ep_size": 4},
                              "topology": {"server_ids": [0] * 4}}, "multiple of 8"),
    }
    for label, (config, expected) in rejected.items():
        server_ids, reason = server_map(config)
        assert server_ids is None, label
        assert reason and reason.startswith(BLOCKED_TOPOLOGY), (label, reason)
        assert expected in reason, (label, reason)

    # The scheduler turns the same rule into a planning verdict, so the task is
    # never launched.  A declared map leaves it runnable.
    profile = _profile()
    undeclared = deepcopy(profile.config)
    undeclared["topology"] = {}
    verdicts = _verdict(undeclared)
    assert len(verdicts) == 1, verdicts
    status, reason = next(iter(verdicts))
    assert status == BLOCKED_TOPOLOGY, verdicts
    assert reason.startswith(BLOCKED_TOPOLOGY), reason
    assert _verdict(profile.config) == {("not_run", None)}


def test_smoke_full_topology_consistency():
    profile = _profile()
    assert profile.ep_size == 8
    # The smoke profile composes its `topology:` block through the same normaliser
    # the benchmark plan uses.  The plan declaration of the same layout is the
    # explicit rank-to-server form; the composed result must be identical.
    declared = compose_topology({**profile.config, "topology": {}}, profile.ep_size,
                                {"rank_to_server": [0] * profile.ep_size})
    assert declared["topology"] == profile.config["topology"]
    assert profile.config["topology"]["source"] == "user_provided"
    assert profile.config["topology"]["server_ids"] == [0] * profile.ep_size
    assert len(set(profile.config["topology"]["server_ids"])) == profile.ep_size // RANKS_PER_SERVER

    # The two paths agree on the server-dedup verdict, both when the map is
    # declared and when it is absent.
    plan = make_plan([profile.config], operators=[OPERATOR], cases=[CASE])
    smoke = profile.forward_tasks()
    assert {(task["task_id"], task["status"], task["reason"]) for task in plan} == \
        {(task["task_id"], task["status"], task["reason"]) for task in smoke}
    assert {task["status"] for task in smoke} == {"not_run"}

    broken = {**profile.config, "topology": {}}
    broken_profile = replace(profile, config=broken)
    assert _verdict(broken) == {(BLOCKED_TOPOLOGY, server_map(broken)[1])}
    # The smoke profile re-planned against the broken layout records the same
    # blocked verdict as the planner does for the identical configuration.
    assert {(task["status"], task["reason"]) for task in broken_profile.forward_tasks()} \
        == _verdict(broken)
    assert catalog()[CASE].level == profile.level
