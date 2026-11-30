"""The split-K weight gradient must reach the kernel as the transposed *view*.

Pre-merge the reference backward passed ``gradient.T`` straight to
``npu_grouped_matmul``; the refactor wrapped it in ``.contiguous()`` and every
backward task then failed inside aclnnGroupedMatmulV5 with EZ1001
("when groupType == 2(split-K) ... tensor in [x] should be transposed").
These tests pin the layout contract without needing an NPU.
"""
from types import SimpleNamespace

import torch

from baselines.reference import experts


def _context():
    return SimpleNamespace(device=torch.device("cpu"))


def test_weight_gradient_keeps_the_transposed_view(monkeypatch):
    seen = {}

    def fake_native(rows, weights, counts, group_type):
        seen["rows"], seen["group_type"] = rows, group_type
        return rows.new_zeros((rows.shape[1], weights.shape[1]))

    monkeypatch.setattr(experts, "_native_grouped_matmul", fake_native)
    monkeypatch.setattr(experts, "_device_kind", lambda rows, context: "npu")

    gradient = torch.randn(8, 16)
    packed = torch.randn(8, 8)
    experts.grouped_matmul(gradient.T, packed, [4, 4], _context(),
                           group_type=experts.WEIGHT_GRADIENT)

    assert seen["group_type"] == experts.WEIGHT_GRADIENT
    assert not seen["rows"].is_contiguous()
    assert seen["rows"].stride() == (1, 16)


def test_forward_form_still_takes_a_contiguous_operand(monkeypatch):
    seen = {}

    def fake_native(rows, weights, counts, group_type):
        seen["rows"] = rows
        return torch.zeros(len(rows), len(counts), weights.shape[-1])

    monkeypatch.setattr(experts, "_native_grouped_matmul", fake_native)
    monkeypatch.setattr(experts, "_device_kind", lambda rows, context: "npu")

    rows = torch.randn(8, 4)
    experts.grouped_matmul(rows, torch.randn(2, 4, 16), [4, 4], _context())
    assert seen["rows"].is_contiguous()
