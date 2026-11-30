"""Unit tests for the shared "native communication + standard GMM" helpers.

Two kinds of proof live here:

* the helper functions themselves -- expert counts from a native handle, the equal
  split, the route scaling and the delegation to the shared expert block -- on CPU
  objects, so a wrong count derivation is caught without a device;
* a static guard over the adapters this refactor touched.  The measured expert path
  must contain no ``nn.Linear``/``F.linear``, no call into the vendored per-expert
  loop, and no native import at module import time.  The guard reads the AST rather
  than the text, so a comment or a docstring that mentions ``F.linear`` cannot make
  it fail and a real call cannot hide.
"""
import ast
import importlib
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from common.backend import BenchmarkUnavailable
from common.registry import ROOT
from operators.communication_gmm import (
    ExpandedCommunicationGMMBackend, counts_from_handle, equal_counts, route_scale,
    shared_expert_forward)
from operators.expanded_deepep import ExpandedDeepEPBackend

#: Every adapter this refactor moved onto the shared GMM.
ADAPTERS = ("deepep_ascend", "deepep_lueelu", "deepep_direct_lueelu", "deepep_cann",
            "deepep_sglang", "moonep", "mc2_dispatch_cann")

#: The shared modules that carry the composition, scanned with the adapters.
SHARED_MODULES = ("operators/communication_gmm.py", "operators/expanded_deepep.py")

#: Names whose *tail* is a per-expert linear map.  ``grouped_linear`` is not one:
#: the check compares the last dotted component, exactly like the operator audit.
LINEAR_NAMES = ("linear", "Linear")

#: Calls into the vendored per-expert forward loop this refactor replaces.
VENDORED_LOOP_NAMES = ("demo.forward", "self.demo.forward", "expanded_forward")

#: Import roots that only exist on an Ascend host (or in the vendored adapter tree).
NATIVE_ROOTS = {"torch_npu", "deep_ep", "deep_ep_experimental", "npu_patch", "moonep",
                "cann_ops_transformer", "vllm_ascend", "ep"}

CTX = SimpleNamespace(device=torch.device("cpu"), torch=torch)


# -- the helpers ------------------------------------------------------------

def test_counts_from_handle_differences_the_cumulative_offsets():
    # DeepEP publishes the running total of received rows per expert; the counts are
    # the consecutive differences, including a zero-count expert.
    handle = SimpleNamespace(psum_num_recv_tokens_per_expert=torch.tensor([2, 5, 5, 9]))
    rows = torch.empty(9, 4)

    assert counts_from_handle(handle, rows) == (2, 3, 0, 4)


def test_counts_from_handle_accepts_a_plain_sequence_and_a_named_attribute():
    handle = SimpleNamespace(recv_offsets=[1, 1, 4])

    assert counts_from_handle(handle, torch.empty(4, 2), attribute="recv_offsets") == (1, 0, 3)


def test_counts_from_handle_rejects_a_handle_that_does_not_describe_the_rows():
    rows = torch.empty(9, 4)
    with pytest.raises(ValueError, match="exposes no psum_num_recv_tokens_per_expert"):
        counts_from_handle(SimpleNamespace(other=torch.tensor([9])), rows)
    with pytest.raises(ValueError, match="sum to 8"):
        counts_from_handle(
            SimpleNamespace(psum_num_recv_tokens_per_expert=torch.tensor([2, 8])), rows)
    # A non-monotonic prefix sum is a negative count.
    with pytest.raises(ValueError, match="non-negative"):
        counts_from_handle(
            SimpleNamespace(psum_num_recv_tokens_per_expert=torch.tensor([5, 2, 9])), rows)


def test_equal_counts_splits_the_rows_over_the_local_experts():
    assert equal_counts(torch.empty(6, 8), 3) == (2, 2, 2)
    assert equal_counts(6, 3) == (2, 2, 2)
    assert equal_counts(0, 0) == ()


@pytest.mark.parametrize(("rows", "groups"), [(5, 2), (1, 2), (7, 3)])
def test_equal_counts_refuses_an_uneven_trace(rows, groups):
    with pytest.raises(BenchmarkUnavailable) as failure:
        equal_counts(rows, groups)
    assert failure.value.status == "unsupported"
    assert "equal expert receive counts" in str(failure.value)


def test_route_scale_weighs_each_row_and_restores_the_value_dtype():
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16, requires_grad=True)
    probabilities = torch.tensor([0.5, 2.0], dtype=torch.float32, requires_grad=True)

    scaled = route_scale(values, probabilities)

    assert scaled.dtype == torch.bfloat16
    torch.testing.assert_close(scaled.float(), torch.tensor([[0.5, 1.0], [6.0, 8.0]]),
                               atol=1e-2, rtol=1e-2)
    d_values, d_probabilities = torch.autograd.grad(scaled.float().sum(),
                                                    (values, probabilities))
    torch.testing.assert_close(d_values.float(), probabilities[:, None].expand(2, 2),
                               atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(d_probabilities, values.detach().float().sum(1))


def test_shared_expert_forward_is_the_shared_rows_entry_point():
    from baselines.reference.experts import expert_forward_rows

    counts = (2, 1)
    work = SimpleNamespace(
        w_gate=torch.randn(2, 3, 6, dtype=torch.float64),
        w_up=torch.randn(2, 3, 6, dtype=torch.float64),
        w_down=torch.randn(2, 6, 3, dtype=torch.float64),
        limit=10.0,
    )
    rows = torch.randn(sum(counts), 6, dtype=torch.float64)

    assert torch.equal(shared_expert_forward(work, rows, counts, CTX),
                       expert_forward_rows(work, rows, counts, CTX))


# -- the shared backend ------------------------------------------------------

def test_the_shared_backend_is_the_expanded_deepep_backend():
    assert issubclass(ExpandedCommunicationGMMBackend, ExpandedDeepEPBackend)
    assert (ExpandedCommunicationGMMBackend.moe_forward
            is not ExpandedDeepEPBackend.moe_forward)


def test_every_changed_adapter_runs_its_moe_forward_through_the_shared_gmm():
    for name in ADAPTERS:
        module = importlib.import_module(f"operators.{name}.backend")
        spec = SimpleNamespace(id=name, capabilities=(), status="integrated", reason=None,
                               api="api", constraints={}, traffic_model=None, source="s",
                               commit="0" * 40, environment="base", implementation={})
        source = inspect.getsource(type(module.create(spec)).moe_forward)
        assert "shared_expert_forward" in source, name


def test_the_deepep_family_shares_one_backend_class():
    from operators.deepep_ascend.backend import DeepEPAscendBackend
    from operators.deepep_direct_lueelu.backend import DeepEPDirectLueELUBackend
    from operators.deepep_lueelu.backend import DeepEPLueELUBackend

    for backend in (DeepEPAscendBackend, DeepEPLueELUBackend, DeepEPDirectLueELUBackend):
        assert issubclass(backend, ExpandedCommunicationGMMBackend)
        assert "shared_expert_forward" in inspect.getsource(backend.moe_forward)


# -- the static guard -------------------------------------------------------

def scanned_files():
    """The adapter modules and shared modules this refactor changed."""
    paths = [ROOT / "operators" / name / "backend.py" for name in ADAPTERS]
    paths += [ROOT / module for module in SHARED_MODULES]
    missing = [str(path) for path in paths if not path.is_file()]
    assert not missing, missing
    return paths


def dotted(node):
    """Dotted spelling of an attribute/name expression, or ``None``."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def parse(path):
    return ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))


def linear_calls(tree):
    """Calls/attribute references that are a per-expert linear map (de-duplicated)."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = dotted(node.func) or ""
        elif isinstance(node, ast.Attribute):
            name = dotted(node) or ""
        else:
            continue
        if name.rsplit(".", 1)[-1] in LINEAR_NAMES:
            found.add((getattr(node, "lineno", 0), name))
    return sorted(found)


def test_no_changed_module_contains_a_per_expert_linear_call():
    offenders = {}
    for path in scanned_files():
        found = linear_calls(parse(path))
        if found:
            offenders[str(path.relative_to(ROOT))] = found
    assert not offenders, (
        "the measured expert path must use the shared grouped matmul, not a per-expert "
        f"linear map: {offenders}")


def test_no_changed_module_calls_the_vendored_per_expert_forward():
    offenders = {}
    for path in scanned_files():
        names = [(getattr(node, "lineno", 0), dotted(node.func) or "")
                 for node in ast.walk(parse(path)) if isinstance(node, ast.Call)]
        found = [(line, name) for line, name in names
                 if any(name.endswith(tail) for tail in VENDORED_LOOP_NAMES)]
        if found:
            offenders[str(path.relative_to(ROOT))] = found
    assert not offenders, (
        "the vendored per-expert loop must not be part of the measured path: "
        f"{offenders}")


def test_every_changed_module_still_reaches_a_shared_gmm_entry_point():
    reachable = ("shared_expert_forward", "expert_forward_rows", "expert_forward", "gmm1",
                 "gmm2", "grouped_linear", "grouped_matmul")
    closures = {name: [ROOT / "operators" / name / "backend.py"] for name in ADAPTERS}
    for name in ("deepep_ascend", "deepep_lueelu", "deepep_direct_lueelu"):
        closures[name].append(ROOT / "operators/communication_gmm.py")
    for name, paths in closures.items():
        names = {dotted(node.func) or "" for path in paths for node in ast.walk(parse(path))
                 if isinstance(node, ast.Call)}
        assert any(entry.rsplit(".", 1)[-1] in reachable for entry in names), name


def test_native_libraries_are_imported_inside_methods_only():
    """A module-level native import would break ``import`` on a CPU-only host."""

    class Audit(ast.NodeVisitor):
        def __init__(self):
            self.in_function = 0
            self.offenders = []

        def visit_FunctionDef(self, node):
            self.in_function += 1
            self.generic_visit(node)
            self.in_function -= 1

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Import(self, node):
            self._record([alias.name for alias in node.names], node.lineno)

        def visit_ImportFrom(self, node):
            self._record([node.module or ""], node.lineno)

        def _record(self, modules, lineno):
            if self.in_function:
                return
            for module in modules:
                if module.split(".")[0] in NATIVE_ROOTS:
                    self.offenders.append((lineno, module))

    offenders = {}
    for path in scanned_files():
        audit = Audit()
        audit.visit(parse(path))
        if audit.offenders:
            offenders[str(path.relative_to(ROOT))] = audit.offenders
    assert not offenders, f"native imports must be lazy: {offenders}"


def test_the_guards_would_catch_a_real_violation():
    """The guard is not vacuous: it sees a linear call and a module-level native import."""
    tree = ast.parse("import torch_npu\n"
                     "\ndef f(x):\n"
                     "    return torch.nn.functional.linear(x, x)\n")
    assert [name for _line, name in linear_calls(tree)] == ["torch.nn.functional.linear"]

    class Audit(ast.NodeVisitor):
        in_function = 0
        offenders = []

        def visit_Import(self, node):
            if not self.in_function:
                self.offenders.extend(alias.name for alias in node.names)

    audit = Audit()
    audit.visit(tree)
    assert audit.offenders == ["torch_npu"]
