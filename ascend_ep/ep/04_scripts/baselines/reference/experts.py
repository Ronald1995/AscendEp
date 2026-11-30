"""The shared standard Grouped Matmul (GMM) and the expert math built on it.

Every adapter that declares ``compute.implementation: shared_gmm`` reaches expert
compute through this module, and it reaches the *same* code on both devices:

:func:`grouped_matmul`
    the one base op.  On an Ascend device it is exactly one
    ``torch_npu.npu_grouped_matmul`` call; on CPU it is the per-group
    ``torch.nn.functional.linear`` oracle the device kernel is checked against.
:func:`grouped_linear`, :func:`gmm1`, :func:`activate`, :func:`gmm2`
    the public expert math: the gate+up projection, SwiGLU with the workload clamp,
    and the down projection.
:func:`expert_forward_rows`, :func:`expert_forward`
    the whole expert block, either from rows+counts a caller already holds or from a
    :class:`common.backend.DispatchResult` (``expert_input``/``expert_token_counts``).

## Why the two directions are not the same call

The expert parameters keep the ``torch.nn.Linear`` layout ``[E, N, K]`` (``N``
outputs, ``K`` inputs) because that is the shape of ``w_gate``/``w_up``/``w_down``.
``npu_grouped_matmul`` takes the contraction dimension first, ``[E, K, N]``, so:

* the forward op is called with ``weights.transpose(-1, -2)``;
* the dgrad op is called with the stored ``[E, N, K]`` weight unchanged, because
  there the contraction dimension *is* ``N``;
* the weight gradient is the same op with ``group_type=2`` on the transposed
  upstream gradient, and returns one ``[N, K]`` matrix per group.

## What this module refuses to do

It does not fall back: an Ascend tensor with no importable ``torch_npu`` raises
instead of quietly running the CPU oracle, which is not the measured
implementation.  It does not cast -- both paths run in the input dtype -- and it
does not loop over experts on the device path: one base op covers the forward, the
dgrad and the wgrad through the kernel's own ``group_type``.
"""
import operator

import torch

#: ``group_type`` of the plain grouped matmul: forward and dgrad.
FORWARD_LIKE = 0
#: ``group_type`` of the weight-gradient form: one ``[N, K]`` matrix per group.
WEIGHT_GRADIENT = 2


def validate_counts(counts, rows):
    """``counts`` as a validated ``tuple[int, ...]`` covering ``rows``.

    ``rows`` is the grouped operand -- a tensor, or the number of rows itself.  Every
    count must be a non-negative integer and the counts must add up to the number of
    rows in that operand.  Anything else is a caller bug that would otherwise split
    the rows silently wrong (a truncated list, a prefix sum, an off-by-one dispatch),
    so it raises :class:`ValueError` naming the mismatch.
    """
    total = rows if isinstance(rows, int) else len(rows)
    if isinstance(counts, torch.Tensor):
        if counts.dim() != 1:
            raise ValueError(
                f"expert counts must be a 1-D tensor of per-group row counts, got shape "
                f"{tuple(counts.shape)}")
        counts = counts.tolist()
    try:
        values = tuple(operator.index(value) for value in counts)
    except TypeError as exc:
        raise ValueError(
            f"expert counts must be integers, got {counts!r} ({exc})") from exc
    negative = [index for index, value in enumerate(values) if value < 0]
    if negative:
        raise ValueError(
            f"expert counts must be non-negative; group(s) {negative} are negative in "
            f"{values}")
    if sum(values) != total:
        raise ValueError(
            f"expert counts sum to {sum(values)} but {total} row(s) were dispatched; "
            f"counts={values}")
    return values


def _device_kind(rows, context):
    """The device family the grouped operand lives on.

    Read from the operand itself: whether a kernel exists is a property of where the
    data is, not of what the caller believes.  ``context.device`` is only the
    fallback for a caller whose operand is not a tensor.
    """
    kind = getattr(getattr(rows, "device", None), "type", None)
    if not kind:
        kind = getattr(getattr(context, "device", None), "type", None)
    return kind or "cpu"


def _native_grouped_matmul(rows, weights, counts, group_type):
    """One ``npu_grouped_matmul`` call: the measured expert matmul on an Ascend device."""
    try:
        import torch_npu
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "the shared grouped matmul is running on an Ascend device but torch_npu is "
            f"not importable ({exc}); refusing to fall back to the CPU oracle, which is "
            "not the measured implementation") from exc
    group_list = torch.as_tensor(counts, dtype=torch.int64, device=rows.device)
    return torch_npu.npu_grouped_matmul(
        [rows], [weights], group_list=group_list, group_list_type=1,
        split_item=3, group_type=group_type,
    )[0]


def _empty_grouped(rows, weights, counts, group_type):
    """The zero-work result: right shape and dtype, still attached to the graph.

    A dispatch that received no rows (or a group set whose counts are all zero) must
    not reach the device kernel: it would be asked to process a zero-row operand.
    The ``* 0`` term keeps ``rows`` and ``weights`` on the autograd path, so a
    backward through an empty group set gives a zero gradient instead of "the output
    has no grad_fn".
    """
    width = weights.shape[-1]
    if group_type == WEIGHT_GRADIENT:
        # One [N, K] matrix per group: without rows a group's weight gradient is the
        # zero matrix, which has a full-size shape and is not an empty tensor.
        result = rows.new_zeros((len(counts), rows.shape[0], width))
    else:
        result = rows.new_empty((0, width))
    return result + (rows.sum() + weights.sum()) * 0


def _reference_group(piece, weight):
    """One group of the CPU oracle: ``piece @ weight`` for a native ``[K, N]`` weight."""
    return torch.nn.functional.linear(piece, weight.transpose(-1, -2))


def _reference_grouped_matmul(rows, weights, counts, group_type):
    """The CPU oracle: the same per-group matmul, executed group by group.

    ``torch.nn.functional.linear`` is used deliberately here: on CPU it is the
    reference formula (``nn.Linear`` semantics, input dtype preserved), never a
    performance path, and it is the oracle the native kernel is compared against.
    """
    if group_type == WEIGHT_GRADIENT:
        # The weight-gradient form splits the token axis of the transposed left
        # operand and the row axis of the packed activation.
        pieces = zip(rows.split(list(counts), dim=1), weights.split(list(counts)))
        return torch.stack([_reference_group(piece, weight) for piece, weight in pieces])
    pieces = zip(rows.split(list(counts)), weights)
    return torch.cat([_reference_group(piece, weight) for piece, weight in pieces])


def grouped_matmul(rows, weights, counts, context, group_type=FORWARD_LIKE):
    """One grouped matmul over ``rows``, grouped by ``counts``.

    ``weights`` is in the native grouped-matmul layout ``[E, K, N]``: ``K`` is the
    contraction dimension, so group ``g`` computes ``rows[g] @ weights[g]``.  The one
    exception is ``group_type=2``, the weight-gradient form, whose right operand is
    the *packed* activation ``[sum(counts), K]`` that the kernel splits itself.

    ``rows`` / ``weights`` / ``counts`` are validated first, both paths compute the
    same formula in the input dtype, and a zero-row or all-zero-count request returns
    the correctly shaped empty (or zero) result without touching the device.
    """
    if group_type not in (FORWARD_LIKE, WEIGHT_GRADIENT):
        raise ValueError(f"unsupported group_type {group_type!r}; expected 0 or 2")
    if group_type == WEIGHT_GRADIENT:
        if rows.dim() != 2:
            raise ValueError(
                "the weight-gradient grouped matmul needs a 2-D left operand "
                f"(the transposed upstream gradient), got shape {tuple(rows.shape)}")
        total = rows.shape[1]
    else:
        total = len(rows)
    counts = validate_counts(counts, total)
    if group_type == FORWARD_LIKE and len(weights) != len(counts):
        raise ValueError(
            f"{len(counts)} expert count(s) but {len(weights)} expert weight matrix/matrices; "
            "every group needs exactly one weight")
    if group_type == WEIGHT_GRADIENT and weights.shape[0] != total:
        raise ValueError(
            f"the weight-gradient right operand packs {weights.shape[0]} token row(s) but "
            f"the counts describe {total}")
    if not len(counts) or not total:
        return _empty_grouped(rows, weights, counts, group_type)
    if _device_kind(rows, context) == "npu":
        # group_type=2 (split-K weight gradient) only accepts the *transposed view* of the
        # upstream gradient.  A .contiguous() copy of it is a different layout to CANN and
        # aclnnGroupedMatmulV5 rejects it with EZ1001 "tensor in [x] should be transposed",
        # which failed every backward task.  The forward form still takes a contiguous copy.
        x = rows if group_type == WEIGHT_GRADIENT else rows.contiguous()
        return _native_grouped_matmul(x, weights.contiguous(), counts, group_type)
    return _reference_grouped_matmul(rows, weights, counts, group_type)


class NativeGroupedMatmul(torch.autograd.Function):
    """The native grouped matmul as one differentiable op.

    ``forward`` is the base op on the ``[E, N, K]`` expert weight; ``backward`` runs
    the two derivatives as the *same* base op -- the dgrad on the upstream gradient
    with the stored weight, the wgrad with ``group_type=2`` -- so neither direction
    loops over experts in Python.
    """

    @staticmethod
    def forward(ctx, rows, weights, counts, context):
        ctx.counts, ctx.context = counts, context
        ctx.save_for_backward(rows, weights)
        return grouped_matmul(rows, weights.transpose(-1, -2), counts, context)

    @staticmethod
    def backward(ctx, gradient):
        rows, weights = ctx.saved_tensors
        counts, context = ctx.counts, ctx.context
        gradient = gradient.contiguous()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = grouped_matmul(gradient, weights, counts, context)
        if ctx.needs_input_grad[1]:
            dw = grouped_matmul(gradient.transpose(0, 1), rows, counts, context,
                                group_type=WEIGHT_GRADIENT)
        return dx, dw, None, None


# Compatibility alias: the autograd function used to be called ``NativeGroupedLinear``
# and adapters outside this module may still name it.
NativeGroupedLinear = NativeGroupedMatmul


def grouped_linear(rows, weights, counts, context):
    """Expert rows through per-expert weights in the ``torch.nn.Linear`` layout.

    ``weights`` is ``[E, N, K]`` -- ``N`` outputs and ``K`` inputs per expert, the
    shape of ``w_gate``/``w_up``/``w_down`` -- and the result is the concatenation of
    each group's linear map, ``[sum(counts), N]``.  One Ascend device sees that
    formula as one ``npu_grouped_matmul`` call whose backward is the native dgrad and
    wgrad; CPU runs the same formula group by group as the oracle.
    """
    counts = validate_counts(counts, len(rows))
    if _device_kind(rows, context) == "npu":
        return NativeGroupedMatmul.apply(rows, weights, counts, context)
    return grouped_matmul(rows, weights.transpose(-1, -2), counts, context)


def grouped_linear_gradient(rows, weights, counts, gradient, variant, context):
    """Issue an isolated Dgrad or Wgrad without executing the other derivative."""
    counts = validate_counts(counts, len(rows))
    if variant == "dgrad":
        return grouped_matmul(gradient, weights, counts, context)
    return grouped_matmul(gradient.transpose(0, 1), rows, counts, context,
                          group_type=WEIGHT_GRADIENT)


def gmm1(work, rows, counts, context):
    """Gate+up projection: one grouped matmul over the packed ``[E, 2I, H]`` weight."""
    weights = torch.cat((work.w_gate, work.w_up), dim=1)
    with torch.profiler.record_function("ep_gmm1"):
        return grouped_linear(rows, weights, counts, context)


def activate(gate_up, limit):
    """SwiGLU with the workload clamp: ``silu(gate) * clamp(up)``."""
    gate, up = gate_up.chunk(2, dim=-1)
    with torch.profiler.record_function("ep_swiglu"):
        return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)


def gmm2(work, rows, counts, context):
    """Down projection: one grouped matmul over the ``[E, H, I]`` weight."""
    with torch.profiler.record_function("ep_gmm2"):
        return grouped_linear(rows, work.w_down, counts, context)


def expert_forward_rows(work, rows, counts, context):
    """The expert block over rows and counts a caller already holds."""
    counts = validate_counts(counts, len(rows))
    gate_up = gmm1(work, rows, counts, context)
    return gmm2(work, activate(gate_up, work.limit), counts, context)


def expert_forward(work, dispatched, context):
    """The expert block over a dispatch result (``expert_input``/``expert_token_counts``)."""
    return expert_forward_rows(
        work, dispatched.expert_input, dispatched.expert_token_counts, context)


__all__ = [
    "FORWARD_LIKE", "NativeGroupedLinear", "NativeGroupedMatmul", "WEIGHT_GRADIENT",
    "activate", "expert_forward", "expert_forward_rows", "gmm1", "gmm2", "grouped_linear",
    "grouped_linear_gradient", "grouped_matmul", "validate_counts",
]
