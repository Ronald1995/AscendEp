"""The third-party shims patch exactly what is missing and never twice."""
import sys
import types

import pytest
import torch

from operators import compat


def test_install_is_idempotent():
    assert compat.install() is True
    assert compat.install() is True


def test_accelerator_stream_is_filled_when_missing(monkeypatch):
    accelerator = types.SimpleNamespace()
    npu = types.SimpleNamespace(Stream=object())
    monkeypatch.setattr(torch, "accelerator", accelerator, raising=False)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    compat._accelerator_stream()
    assert accelerator.Stream is npu.Stream
    compat._accelerator_stream()  # idempotent
    assert accelerator.Stream is npu.Stream


def test_grouped_matmul_casts_an_int32_group_list(monkeypatch):
    seen = {}
    torch_npu = types.ModuleType("torch_npu")

    def original(x, weight, group_list=None, *args, **kwargs):
        seen["dtype"] = getattr(group_list, "dtype", None)
        return "ok"

    torch_npu.npu_grouped_matmul = original
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)

    compat._grouped_matmul_group_list()
    group_list = torch.zeros(3, dtype=torch.int32)
    assert torch_npu.npu_grouped_matmul(torch.zeros(2), torch.zeros(2), group_list) == "ok"
    assert seen["dtype"] == torch.int64

    # A second install must not wrap the wrapper.
    compat._grouped_matmul_group_list()
    assert getattr(torch_npu.npu_grouped_matmul, "_ascendep_compat", False)
