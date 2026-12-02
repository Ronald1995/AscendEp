"""An environment may declare loader-time variables for its child processes.

The SGLang DeepEP custom ops register their tiling functions through
``ASCEND_CUSTOM_OPP_PATH``, which CANN reads during initialisation; setting it
inside the process is too late.  ``runtime.env`` / ``runtime.lib_paths`` in an
environment YAML are overlaid by ``controller.environment_for``.
"""
import os

from common import controller


def _task(config=None, backend_id="deepep_sglang"):
    return {"backend_id": backend_id, "config": config or {"device": "npu"}}


def _resolved(runtime):
    return {"status": "ready", "environment": "deep_ep_sglang",
            "interpreter": "/tmp/envs/deep_ep_sglang/bin/python", "runtime": runtime}


def test_runtime_env_replaces_and_expands(monkeypatch):
    resolved = _resolved({"env": {"ASCEND_CUSTOM_OPP_PATH": "{env_root}/vendors"}})
    monkeypatch.setattr(controller.operator_environments, "resolve", lambda backend: resolved)
    monkeypatch.setattr(controller.operator_environments, "env_root", lambda: "/envs")
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/old")
    _, env = controller.environment_for(_task())
    assert env["ASCEND_CUSTOM_OPP_PATH"] == "/envs/vendors"


def test_runtime_lib_paths_prepend(monkeypatch):
    resolved = _resolved({"lib_paths": ["{env_root}/a", "/abs/b"]})
    monkeypatch.setattr(controller.operator_environments, "resolve", lambda backend: resolved)
    monkeypatch.setattr(controller.operator_environments, "env_root", lambda: "/envs")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing")
    _, env = controller.environment_for(_task())
    assert env["LD_LIBRARY_PATH"] == os.pathsep.join(["/envs/a", "/abs/b", "/existing"])


def test_no_runtime_block_leaves_the_environment_alone(monkeypatch):
    resolved = _resolved({})
    monkeypatch.setattr(controller.operator_environments, "resolve", lambda backend: resolved)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing")
    _, env = controller.environment_for(_task())
    assert env["LD_LIBRARY_PATH"] == "/existing"
