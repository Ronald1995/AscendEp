"""``expert_model_parallel_rank`` must not crash before the state is built.

The native Megatron adapter checks the expert-parallel rank in ``prepare`` and
builds the layer (which initialises Megatron's model-parallel state) afterwards,
so the getter runs against an initialised-but-expert-less state on the first
call and raised "expert model parallel group is not initialized".
"""
from operators import megatron_native


class _ParallelWithoutExpertGroup:
    def get_expert_model_parallel_rank(self):
        raise AssertionError("expert model parallel group is not initialized")


def test_uninitialised_expert_group_reads_as_no_opinion(monkeypatch):
    monkeypatch.setattr(megatron_native, "_optional",
                        lambda module: _ParallelWithoutExpertGroup())
    assert megatron_native.expert_model_parallel_rank() is None


def test_initialised_expert_group_still_reports_its_rank(monkeypatch):
    class _Parallel:
        def get_expert_model_parallel_rank(self):
            return 3

    monkeypatch.setattr(megatron_native, "_optional", lambda module: _Parallel())
    assert megatron_native.expert_model_parallel_rank() == 3
