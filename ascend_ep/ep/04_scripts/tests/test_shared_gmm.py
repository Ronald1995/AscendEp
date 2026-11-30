"""The shared standard GMM: the CPU oracle, its autograd and its validation.

The Ascend kernel cannot run on this host, so every test here exercises the CPU
branch of :func:`baselines.reference.experts.grouped_matmul` -- the same formula the
device kernel computes -- against a naive per-expert reference, and the validation
that keeps a malformed group list away from either branch.  What a CPU run can prove
is the math and the argument contract; it proves nothing about the native call.

The dtype tests matter because the benchmark's expert parameters are BF16: the shared
GMM must keep the input dtype (no silent FP32 upcast) and still agree with a float
reference to BF16 precision.
"""
from types import SimpleNamespace

import pytest
import torch

from baselines.reference.experts import (
    NativeGroupedLinear, NativeGroupedMatmul, activate, expert_forward,
    expert_forward_rows, gmm1, gmm2, grouped_linear, grouped_linear_gradient,
    grouped_matmul, validate_counts)
from common.backend import DispatchResult

#: A CPU execution context just wide enough for the shared GMM (it reads ``device``).
CTX = SimpleNamespace(device=torch.device("cpu"), torch=torch)


def naive_grouped_linear(rows, weights, counts):
    """The reference formula: each group's own linear map, concatenated."""
    return torch.cat([torch.nn.functional.linear(piece, weight)
                      for piece, weight in zip(rows.split(list(counts)), weights)])


def make_work(groups, features, outputs, *, dtype=torch.float64, limit=10.0):
    """A workload stand-in carrying only what the shared expert block reads."""
    return SimpleNamespace(
        w_gate=torch.randn(groups, outputs, features, dtype=dtype, requires_grad=True),
        w_up=torch.randn(groups, outputs, features, dtype=dtype, requires_grad=True),
        w_down=torch.randn(groups, features, outputs, dtype=dtype, requires_grad=True),
        limit=limit,
    )


@pytest.mark.parametrize("counts", [
    (5,),                      # one expert
    (2, 0, 3),                 # a zero-count expert in the middle
    (0, 0, 5),                 # zero-count experts before the used one
    (1, 2, 3, 4),              # uneven, multi-expert
    (9, 0),                    # one expert owns every row
])
def test_forward_matches_the_naive_per_expert_reference(counts):
    torch.manual_seed(7)
    features, outputs = 6, 4
    rows = torch.randn(sum(counts), features, dtype=torch.float64)
    weights = torch.randn(len(counts), outputs, features, dtype=torch.float64)

    got = grouped_linear(rows, weights, counts, CTX)

    expected = naive_grouped_linear(rows, weights, counts)
    assert got.shape == (sum(counts), outputs)
    assert torch.equal(got, expected), "the CPU oracle must be the formula, not an approximation"


def test_an_empty_dispatch_is_not_sent_to_a_kernel_and_stays_differentiable():
    features, outputs, groups = 6, 4, 3
    weights = torch.randn(groups, outputs, features, dtype=torch.float64, requires_grad=True)
    rows = torch.empty(0, features, dtype=torch.float64, requires_grad=True)

    empty = grouped_linear(rows, weights, (0, 0, 0), CTX)
    assert empty.shape == (0, outputs) and empty.dtype == torch.float64
    assert grouped_linear(rows, weights[:0], (), CTX).shape == (0, outputs)
    assert grouped_matmul(rows, weights.transpose(-1, -2), (0, 0, 0), CTX).shape == (0, outputs)

    # An all-zero group set still has full-size weight gradients (zeros, not "no graph").
    empty.sum().backward()
    assert rows.grad is not None and rows.grad.shape == (0, features)
    assert weights.grad is not None and weights.grad.shape == (groups, outputs, features)
    assert not weights.grad.any()


def test_the_weight_gradient_form_of_the_base_op_has_a_zero_matrix_per_group():
    features, outputs, groups = 6, 4, 3
    activation = torch.empty(0, features, dtype=torch.float64)
    left = torch.empty(outputs, 0, dtype=torch.float64)

    got = grouped_matmul(left, activation, (0, 0, 0), CTX, group_type=2)

    assert got.shape == (groups, outputs, features)
    assert not got.any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_input_dtype_is_kept_and_matches_a_float_reference(dtype):
    torch.manual_seed(11)
    features, outputs, counts = 16, 8, (3, 0, 5)
    rows = torch.randn(sum(counts), features, dtype=dtype)
    weights = torch.randn(len(counts), outputs, features, dtype=dtype)

    got = grouped_linear(rows, weights, counts, CTX)

    reference = naive_grouped_linear(rows.float(), weights.float(), counts)
    assert got.dtype == dtype, "the shared GMM must never cast the expert math"
    tolerance = 2e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(got.float(), reference, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("counts", [(2, 0, 3), (1, 2, 3, 4)])
def test_forward_and_both_derivatives_match_autograd_of_the_formula(counts):
    torch.manual_seed(3)
    features, outputs = 5, 4
    rows = torch.randn(sum(counts), features, dtype=torch.float64, requires_grad=True)
    weights = torch.randn(len(counts), outputs, features, dtype=torch.float64,
                          requires_grad=True)
    upstream = torch.randn(sum(counts), outputs, dtype=torch.float64)

    got = grouped_linear(rows, weights, counts, CTX)
    d_rows, d_weights = torch.autograd.grad(got, (rows, weights), upstream)

    reference = rows.detach().clone().requires_grad_()
    reference_weights = weights.detach().clone().requires_grad_()
    expected = naive_grouped_linear(reference, reference_weights, counts)
    expected_rows, expected_weights = torch.autograd.grad(
        expected, (reference, reference_weights), upstream)

    assert torch.allclose(d_rows, expected_rows, atol=1e-12)
    assert torch.allclose(d_weights, expected_weights, atol=1e-12)
    assert d_weights.shape == weights.shape
    # The isolated derivatives are the same matrices the autograd graph produced.
    assert torch.allclose(grouped_linear_gradient(rows.detach(), weights.detach(), counts,
                                                  upstream, "dgrad", CTX), d_rows, atol=1e-12)
    assert torch.allclose(grouped_linear_gradient(rows.detach(), weights.detach(), counts,
                                                  upstream, "wgrad", CTX), d_weights, atol=1e-12)


def test_gradients_reach_every_expert_parameter_and_the_rows():
    torch.manual_seed(5)
    counts = (2, 1, 3)
    work = make_work(len(counts), features=6, outputs=3)
    rows = torch.randn(sum(counts), 6, dtype=torch.float64, requires_grad=True)

    expert_forward_rows(work, rows, counts, CTX).sum().backward()

    for name in ("w_gate", "w_up", "w_down"):
        gradient = getattr(work, name).grad
        assert gradient is not None and gradient.shape == getattr(work, name).shape
        assert gradient.any(), f"{name} received no gradient"
    assert rows.grad is not None and rows.grad.shape == rows.shape
    assert rows.grad.any()


def test_expert_forward_reads_the_dispatch_result_fields():
    torch.manual_seed(13)
    counts = (2, 1)
    work = make_work(len(counts), features=6, outputs=3)
    rows = torch.randn(sum(counts), 6, dtype=torch.float64)
    packed = DispatchResult(rows, counts, None, "local_expert_contiguous")

    from_dispatch = expert_forward(work, packed, CTX)
    from_rows = expert_forward_rows(work, rows, counts, CTX)

    assert from_dispatch.shape == (sum(counts), 6)
    assert torch.equal(from_dispatch, from_rows)


def test_gmm1_activate_gmm2_compose_the_same_expert_block():
    torch.manual_seed(17)
    counts = (1, 3)
    work = make_work(len(counts), features=6, outputs=4)
    rows = torch.randn(sum(counts), 6, dtype=torch.float64)

    gate_up = gmm1(work, rows, counts, CTX)
    composed = gmm2(work, activate(gate_up, work.limit), counts, CTX)

    assert gate_up.shape == (sum(counts), 8)
    assert torch.equal(composed, expert_forward_rows(work, rows, counts, CTX))


def test_activate_applies_the_workload_clamp():
    gate_up = torch.tensor([[100.0, 100.0, 1.0, -100.0]], dtype=torch.float64)
    limit = 10.0

    activation = activate(gate_up, limit)

    gate, up = gate_up.chunk(2, dim=-1)
    expected = (torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit))
    assert torch.equal(activation, expected)
    assert float(activation[0, 1]) == pytest.approx(float(torch.nn.functional.silu(
        torch.tensor(limit, dtype=torch.float64))) * -limit, rel=1e-12)


def test_the_profiler_ranges_are_named_as_the_report_expects():
    torch.manual_seed(19)
    counts = (2, 1)
    work = make_work(len(counts), features=6, outputs=3)
    rows = torch.randn(sum(counts), 6, dtype=torch.float64)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        expert_forward_rows(work, rows, counts, CTX)

    names = {entry.key for entry in profile.key_averages()}
    assert {"ep_gmm1", "ep_swiglu", "ep_gmm2"} <= names


@pytest.mark.parametrize(("counts", "rows", "message"), [
    ((2, -1), 5, "non-negative"),
    ((-1,), 0, "non-negative"),
    ((2, 2), 5, "sum to 4"),
    ((0, 0), 3, "sum to 0"),
    ((2.0, 3.0), 5, "must be integers"),
    ((2, None), 5, "must be integers"),
])
def test_counts_that_do_not_describe_the_rows_are_rejected(counts, rows, message):
    with pytest.raises(ValueError) as failure:
        validate_counts(counts, rows)
    assert message in str(failure.value)


def test_a_count_without_a_weight_matrix_is_rejected():
    rows = torch.randn(5, 4, dtype=torch.float64)
    weights = torch.randn(3, 2, 4, dtype=torch.float64)

    with pytest.raises(ValueError, match="3 expert weight"):
        grouped_linear(rows, weights, (2, 3), CTX)
    with pytest.raises(ValueError, match="3 expert weight"):
        grouped_matmul(rows, weights.transpose(-1, -2), (2, 3), CTX)


def test_an_unsupported_group_type_is_rejected():
    rows = torch.randn(2, 4, dtype=torch.float64)
    weights = torch.randn(1, 5, 4, dtype=torch.float64)

    with pytest.raises(ValueError, match="group_type 1"):
        grouped_matmul(rows, weights.transpose(-1, -2), (2,), CTX, group_type=1)


def test_a_tensor_of_counts_is_validated_like_a_sequence():
    rows = torch.randn(5, 4, dtype=torch.float64)
    weights = torch.randn(3, 2, 4, dtype=torch.float64)
    counts = torch.tensor([2, 0, 3], dtype=torch.int64)

    assert validate_counts(counts, rows) == (2, 0, 3)
    assert torch.equal(grouped_linear(rows, weights, counts, CTX),
                       grouped_linear(rows, weights, (2, 0, 3), CTX))
    with pytest.raises(ValueError, match="1-D tensor"):
        validate_counts(torch.tensor([[2, 2]]), rows)
    with pytest.raises(ValueError, match="sum to 4"):
        validate_counts(torch.tensor([2, 2], dtype=torch.int64), rows)


def test_both_gmm_entry_points_are_the_same_autograd_function():
    assert NativeGroupedLinear is NativeGroupedMatmul
    assert issubclass(NativeGroupedMatmul, torch.autograd.Function)


def test_a_missing_torch_npu_raises_instead_of_falling_back_to_the_cpu_oracle():
    """No silent CPU fallback: the failure names the missing native library."""
    import importlib.util

    if importlib.util.find_spec("torch_npu") is not None:  # pragma: no cover - device host
        pytest.skip("this host has torch_npu; the missing-library path cannot be exercised")
    from baselines.reference.experts import _native_grouped_matmul

    rows = torch.randn(2, 4, dtype=torch.float64)
    weights = torch.randn(1, 5, 4, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="torch_npu"):
        _native_grouped_matmul(rows, weights, (2,), 0)
