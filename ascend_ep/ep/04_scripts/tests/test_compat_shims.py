"""The third-party shims patch exactly what is missing, keep the call shape, and never wrap twice."""
import sys
import types

import torch

from operators import compat


def test_install_is_idempotent():
    assert compat.install() is True
    assert compat.install() is True


def test_accelerator_stream_aliases_both_names(monkeypatch):
    accelerator = types.SimpleNamespace()
    npu = types.SimpleNamespace(Stream=object(), stream=object())
    monkeypatch.setattr(torch, "accelerator", accelerator, raising=False)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    compat._accelerator_stream()
    assert accelerator.Stream is npu.Stream      # FSDPTurbo
    assert accelerator.stream is npu.stream      # MindSpeed
    compat._accelerator_stream()                 # idempotent
    assert accelerator.Stream is npu.Stream


def test_grouped_matmul_casts_without_changing_the_call_shape(monkeypatch):
    seen = {}
    torch_npu = types.ModuleType("torch_npu")

    def original(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        return "ok"

    torch_npu.npu_grouped_matmul = original
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)
    compat._grouped_matmul_group_list()

    group_list = torch.zeros(3, dtype=torch.int32)
    assert torch_npu.npu_grouped_matmul(torch.zeros(2), torch.zeros(2), group_list, 1) == "ok"
    # The op is schema-dispatched: arity and order have to survive the cast.
    assert len(seen["args"]) == 4
    assert seen["args"][2].dtype == torch.int64
    assert seen["args"][3] == 1

    assert torch_npu.npu_grouped_matmul(torch.zeros(2), torch.zeros(2), group_list=group_list) == "ok"
    assert seen["kwargs"]["group_list"].dtype == torch.int64

    compat._grouped_matmul_group_list()
    assert getattr(torch_npu.npu_grouped_matmul, "_ascendep_compat", False)
