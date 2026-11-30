"""SequentialMLP needs an MLP container, not the MoE container.

A layer spec's ``submodules`` can be ``MoESubmodules`` (experts/shared_experts);
Megatron 0.20's ``SequentialMLP`` wants ``MLPSubmodules`` (linear_fc1/linear_fc2).
Passing the former raised "'MoESubmodules' object has no attribute 'linear_fc1'"
and left both megatron operators without an expert backend.
"""
from types import SimpleNamespace

from operators import megatron_native


def test_moe_container_is_rejected_and_mlp_container_accepted():
    moe = SimpleNamespace()
    mlp = SimpleNamespace(linear_fc1=object, linear_fc2=object)

    assert megatron_native._is_mlp_submodules(mlp) is True
    assert megatron_native._is_mlp_submodules(moe) is False
    assert megatron_native._is_mlp_submodules(None) is False


def test_layer_spec_container_falls_back_to_the_default_mlp(monkeypatch):
    moe = SimpleNamespace()
    spec = SimpleNamespace(submodules=moe)
    fake_specs = SimpleNamespace(_get_mlp_module_spec=lambda **kwargs: spec)
    fallback = SimpleNamespace(linear_fc1=object, linear_fc2=object)

    monkeypatch.setattr(megatron_native, "_optional",
                        lambda module: fake_specs if module == megatron_native.GPT_LAYER_SPECS_MODULE else None)
    monkeypatch.setattr(megatron_native, "_default_submodules", lambda: fallback)
    monkeypatch.setattr(megatron_native, "_te_available", lambda: False)

    assert megatron_native._legacy_submodules(8, False) is fallback
