"""Numerical and structural checks independent of measured operations."""
from dataclasses import replace

import numpy as np
import torch

from baselines.reference.collectives import CollectiveBackend
from common.routing import generate
from common.workload import activation_inputs, expert_parameters, router, router_bias


class CorrectnessError(Exception):
    pass


def error(actual, expected, threshold):
    if actual is None or expected is None or actual.shape != expected.shape:
        raise CorrectnessError("missing tensor or tensor shape mismatch")
    left = actual.detach().reshape(-1).cpu()
    right = expected.detach().reshape(-1).cpu()
    delta = sum((a.float() - b.float()).double().square().sum().item()
                for a, b in zip(left.split(1 << 20), right.split(1 << 20)))
    scale = sum(b.double().square().sum().item() for b in right.split(1 << 20))
    relative = delta**0.5 / max(1e-9, scale**0.5)
    if not np.isfinite(relative) or relative > threshold:
        raise CorrectnessError(f"relative L2 {relative:.6g} exceeds {threshold:g}")
    return relative


def opaque_row_order(rows, counts):
    """Canonicalize row order within each expert independently of an opaque handle."""
    indices = []
    offset = 0
    for part in rows.split(counts):
        data = part.detach().float().cpu().numpy()
        indices.append(np.lexsort(data.T[::-1]) + offset)
        offset += len(part)
    order = np.concatenate(indices) if indices else np.empty(0, dtype=np.int64)
    return torch.from_numpy(order).to(rows.device)


def validate_dispatch(work, result, ctx, trace, threshold=0):
    expected = tuple(trace["expert_counts"][e] for e in work.local_experts)
    if result.expert_token_counts != expected or len(result.expert_input) != sum(expected):
        raise CorrectnessError(f"expert counts differ: {result.expert_token_counts} vs {expected}")
    if result.expert_ids is None:
        raise CorrectnessError("dispatch adapter must expose expert IDs")
    if result.routing_handle is None:
        raise CorrectnessError("dispatch did not supply a combine handle")
    # The reference exchanges activation rows only for the same logical routes.
    ref_backend = CollectiveBackend(None, "alltoall")
    ref_backend.initialize(ctx)
    ref = ref_backend.dispatch(work)
    if result.route_slots is None:
        if result.layout != "local_expert_contiguous_opaque_reverse_route":
            raise CorrectnessError("dispatch adapter must expose inverse route slots")
        if not torch.equal(result.expert_ids, ref.expert_ids):
            raise CorrectnessError("expert boundaries disagree with reference")

        actual = result.expert_input[opaque_row_order(result.expert_input, expected)]
        wanted = ref.expert_input[opaque_row_order(ref.expert_input, expected)]
        return {"dispatch_relative_l2": error(actual, wanted, threshold),
                "route_validation": "per_expert_token_multiset"}
    observed = result.route_slots.argsort()
    wanted = ref.route_slots.argsort()
    if not torch.equal(result.route_slots[observed], ref.route_slots[wanted]) or not torch.equal(
        result.expert_ids[observed], ref.expert_ids[wanted]
    ):
        raise CorrectnessError("native dispatch route slots/expert IDs disagree with the reference")
    return {"dispatch_relative_l2": error(result.expert_input[observed], ref.expert_input[wanted], threshold)}


def operation_gradients(work, output, use_router=False):
    values = (work.hidden_states, work.router_weight if use_router else work.topk_weights,
              work.w_gate, work.w_up, work.w_down)
    return torch.autograd.grad(output, values, work.grad_output, allow_unused=True)


#: How each check field of :func:`validate_moe` names a vocabulary token.  The
#: token names live in ``common.case_spec.CORRECTNESS_TOKENS``; this table is the
#: only place that says which field proves which token, so a case declaration can
#: never be a guess about what the validator checks.
_CHECK_TOKENS = {
    "output": "moe_forward_output",
    "input_grad": "input_gradient",
    "router_grad": "router_weight_gradient",
    "gate_grad": "expert_weight_gradient",
    "up_grad": "expert_weight_gradient",
    "down_grad": "expert_weight_gradient",
}


def moe_check_names(*, use_router: bool, backward: bool) -> tuple[str, ...]:
    """The check fields :func:`validate_moe` emits for one (router, gradient) shape.

    ``validate_moe`` compares a fixed list of tensors; this function returns the
    names of exactly the entries that are compared, so ``zip(names, actual)`` in the
    validator and the token declaration below cannot disagree about the shape.
    """
    names = ["output"]
    if backward:
        names.extend(["input_grad",
                      "router_grad" if use_router else "routing_weight_grad",
                      "gate_grad", "up_grad", "down_grad"])
    return tuple(names)


def moe_correctness_tokens(*, use_router: bool, backward: bool) -> tuple[str, ...]:
    """Exactly the correctness tokens :func:`validate_moe` produces for a shape.

    This is the single source of truth shared by the validator and the handlers:

    * the forward output is always checked;
    * ``router_forward`` means the input was actually gated through the router layer
      (``use_router``) and the result checked -- a forward-only router case proves
      the gate, never a router *gradient*;
    * ``input_gradient`` / ``expert_weight_gradient`` need a backward pass;
    * ``router_weight_gradient`` needs a backward pass *through the router*: the
      non-router path differentiates the routing weights, not the router matrix.
    """
    tokens = [_CHECK_TOKENS["output"]]
    if use_router:
        tokens.append("router_forward")
    if backward:
        tokens.extend([_CHECK_TOKENS["input_grad"], _CHECK_TOKENS["gate_grad"]])
        if use_router:
            tokens.append(_CHECK_TOKENS["router_grad"])
    return tuple(tokens)


def cpu_oracle(ctx, work, step, use_router, training):
    cfg = ctx.config
    dtype = work.hidden_states.dtype
    inputs = [activation_inputs(torch, cfg, r, step, n) for r, n in enumerate(work.route.tokens)]
    x = torch.cat([pair[0] for pair in inputs]).to(dtype).float().requires_grad_()
    dy = torch.cat([pair[1] for pair in inputs]).to(dtype).float()
    params = [expert_parameters(torch, cfg, e) for e in range(len(work.route.placement))]
    gate, up, down = [torch.stack(items).to(dtype).float().requires_grad_() for items in zip(*params)]
    routing = [generate(cfg, rank, step) for rank in range(ctx.size)]
    ids = torch.from_numpy(np.concatenate([r.ids for r in routing]))
    weights = torch.from_numpy(np.concatenate([r.weights for r in routing])).to(dtype).float().requires_grad_()
    router_weight = work.router_weight.detach().cpu().float().requires_grad_()
    if use_router:
        # The router is replicated. Its local gradient is measured before any
        # optimizer-level replica reduction, while experts see all source ranks.
        rank_logits = []
        for rank, part in enumerate(x.split(work.route.tokens)):
            weight = router_weight if rank == ctx.rank else router_weight.detach()
            scores = (part @ weight.T).to(dtype)
            bias = router_bias(torch, cfg, work.route.placement, rank, step)
            rank_logits.append(scores if bias is None else scores + bias.to(dtype))
        logits = torch.cat(rank_logits).float()
        logits, ids = logits.topk(ids.shape[-1])
        weights = logits.softmax(-1).to(dtype).float()
    output = torch.zeros_like(x)
    for expert in range(len(params)):
        rows, cols = torch.where(ids == expert)
        g = torch.nn.functional.linear(x[rows], gate[expert])
        u = torch.nn.functional.linear(x[rows], up[expert])
        out = torch.nn.functional.linear(
            torch.nn.functional.silu(g.clamp(max=work.limit)) * u.clamp(-work.limit, work.limit),
            down[expert],
        )
        output = output.index_add(0, rows, out * weights[rows, cols, None])
    start = sum(work.route.tokens[:ctx.rank])
    stop = start + work.route.tokens[ctx.rank]
    result = [output[start:stop]]
    if training:
        grad = torch.autograd.grad(output, (x, router_weight if use_router else weights, gate, up, down), dy)
        result.extend((grad[0][start:stop], grad[1] if use_router else grad[1][start:stop]))
        result.extend(value[list(work.local_experts)] for value in grad[2:])
    return result


def validate_moe(ctx, work, output, grads, step=0, use_router=False, threshold=None):
    """Compare a MoE result with the reference within the case's numerical budget.

    ``threshold`` lets a case pass the budget its operator's numeric format allows
    (an MXFP8 kernel cannot match a BF16 reference at the BF16 level).  It stays
    ``None`` for every other caller, which then gets the dtype-derived value that
    has always been used here.
    """
    shape = ctx.config["model"]
    elements = (sum(work.route.tokens) * shape["hidden_size"] +
                3 * shape["hidden_size"] * shape["intermediate_size"] * shape["num_experts"])
    if elements <= 2_000_000:
        expected = cpu_oracle(ctx, work, step, use_router, grads is not None)
        scope = "cpu_fp32_oracle"
    else:
        ref = CollectiveBackend(None, "alltoall")
        ref.initialize(ctx)
        ref_work = router(work) if use_router else work
        ref_output = ref.moe_forward(ref_work)
        expected = [ref_output]
        if grads is not None:
            expected.extend(operation_gradients(work, ref_output, use_router))
        scope = "target_shape_collective_reference"
    names = list(moe_check_names(use_router=use_router, backward=grads is not None))
    if threshold is None:
        threshold = (0.04 if shape["dtype"] == "bfloat16"
                     else 0.012 if shape["dtype"] == "float16" else 2e-5)
    actual = [output, *(grads if grads is not None else ())]
    errors = {}
    for name, got, want in zip(names, actual, expected):
        try:
            errors[name] = error(got, want, threshold)
        except CorrectnessError as exc:
            raise CorrectnessError(f"{name}: {exc}") from exc
    result = {"scope": scope, "relative_l2": errors, "threshold": threshold,
              # The tokens this run proved, derived from the same table the handlers
              # declare against.  A caller can therefore report *what* was checked.
              "correctness_tokens": list(moe_correctness_tokens(
                  use_router=use_router, backward=grads is not None))}
    if use_router:
        # Recorded explicitly: the oracle re-derives the routing from the router
        # matrix, so "the input was gated and checked" is a claim this run supports.
        result["router_gate"] = "input gated through the router layer before the MoE block"
    return result
