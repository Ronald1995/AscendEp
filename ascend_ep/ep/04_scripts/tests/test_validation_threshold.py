"""A case may pass the numerical budget its operator's format allows.

The MXFP8 kernel cannot reproduce a BF16 reference at the BF16 tolerance; the
case declares the budget and validate_moe must honour it, while every caller
that passes nothing keeps the dtype-derived default.
"""
import torch
from types import SimpleNamespace

from common import validation


def _ctx(dtype="bfloat16"):
    return SimpleNamespace(config={"model": {"hidden_size": 8, "intermediate_size": 4,
                                             "num_experts": 2, "dtype": dtype}})


def _work():
    return SimpleNamespace(route=SimpleNamespace(tokens=[2]),
                           hidden_states=torch.zeros(2, 8))


def test_declared_threshold_is_reported_and_used(monkeypatch):
    output = torch.zeros(2, 8)
    monkeypatch.setattr(validation, "cpu_oracle", lambda *args, **kwargs: [output])
    result = validation.validate_moe(_ctx(), _work(), output, None, threshold=0.1)
    assert result["threshold"] == 0.1


def test_default_threshold_is_unchanged(monkeypatch):
    output = torch.zeros(2, 8)
    monkeypatch.setattr(validation, "cpu_oracle", lambda *args, **kwargs: [output])
    result = validation.validate_moe(_ctx(), _work(), output, None)
    assert result["threshold"] == 0.04
