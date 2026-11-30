"""Native communication plus the shared standard GMM: the reusable composition.

The DeepEP family, MoonEP and the chunked MC2 V2 path all measure the same thing: a
native dispatch, one expert block, then a native combine --

    rows, probabilities = native dispatch(x, ids, weights)
    values              = shared_expert_forward(work, rows, counts, context)
    output              = native combine(route_scale(values, probabilities))

The vendored demos express the expert block with a per-expert ``F.linear`` loop.
This module carries the shared replacement, so every adapter supplies only what is
genuinely its own: the native dispatch/combine Functions (imported from the vendored
demo, lazily), the expert counts its own trace documents, and the route scaling its
own trace applies.  The expert math itself is
:func:`baselines.reference.experts.expert_forward_rows`, i.e. one
``torch_npu.npu_grouped_matmul`` per projection on a device and the same formula on
CPU.

Nothing here imports a device library at module import time: the native modules are
imported inside the methods that call them, so importing an adapter stays CPU-safe.
"""
from baselines.reference.experts import expert_forward_rows, validate_counts
from common.backend import BenchmarkUnavailable
from operators.expanded_deepep import ExpandedDeepEPBackend


def counts_from_handle(handle, rows, attribute="psum_num_recv_tokens_per_expert"):
    """The per-expert receive counts of one native dispatch handle.

    The DeepEP/SHMEM handles publish *cumulative* ("psum") per-expert offsets, so the
    per-expert counts are the consecutive differences -- the derivation every adapter
    has always used -- and they must add up to the rows the dispatch returned.  That
    last check is the one that matters: a handle whose last offset disagrees with the
    row count would otherwise feed a truncated or over-long group list to the grouped
    matmul.

    Returns a ``tuple[int, ...]``; raises :class:`ValueError` when the attribute is
    missing or the counts do not describe ``rows``.
    """
    values = getattr(handle, attribute, None)
    if values is None:
        raise ValueError(
            f"the native dispatch handle {type(handle).__name__} exposes no {attribute} "
            "attribute, so the expert counts cannot be derived from it")
    listed = getattr(values, "tolist", None)
    prefix = [0, *(listed() if callable(listed) else values)]
    counts = tuple(stop - start for start, stop in zip(prefix, prefix[1:]))
    return validate_counts(counts, rows)


def equal_counts(rows, groups):
    """The equal per-expert split a native trace documents, validated.

    ``rows`` is the dispatched row tensor (or its row count) and ``groups`` the number
    of local experts.  A trace that cannot be split evenly is refused instead of
    silently assigning a different number of rows to the last group -- ``chunk``, which
    the vendored demos used, does exactly that.
    """
    total = rows if isinstance(rows, int) else len(rows)
    groups = int(groups)
    if groups < 0 or (groups == 0 and total):
        raise BenchmarkUnavailable(
            "unsupported",
            f"cannot split {total} received expert row(s) over {groups} local expert(s)")
    if not groups:
        return ()
    if total % groups:
        raise BenchmarkUnavailable(
            "unsupported",
            "the native trace requires equal expert receive counts: "
            f"{total} received row(s) over {groups} local expert(s) is not an integer split")
    return (total // groups,) * groups


def route_scale(values, probabilities):
    """Weigh each expert row by its routing probability, in the value's own dtype."""
    return (values * probabilities[:, None]).to(values.dtype)


def shared_expert_forward(work, rows, counts, context):
    """The shared standard GMM expert block over rows a native dispatch returned."""
    return expert_forward_rows(work, rows, counts, context)


class ExpandedCommunicationGMMBackend(ExpandedDeepEPBackend):
    """Native expanded DeepEP dispatch/combine around the shared standard GMM.

    ``moe_forward`` is the vendored ``expanded_forward`` composition with the expert
    loop replaced: the native ``Dispatch``/``Combine`` autograd Functions, the buffer
    ``prepare`` builds (``self.layer.buffer``) and the reverse-communication backward
    are exactly the vendored ones, while gate+up, SwiGLU, down and the route scaling
    run through the shared GMM.  ``dispatch``/``combine`` and their async spellings are
    inherited unchanged, so the standalone communication cases keep their own path.
    """

    def moe_forward(self, work):
        from ep.deepep_ascend import demo

        buffer = self.layer.buffer
        handles = []
        rows, probabilities = demo.Dispatch.apply(
            work.hidden_states, work.topk_weights, work.topk_ids, buffer, handles)
        counts = counts_from_handle(handles[0], rows)
        values = shared_expert_forward(work, rows, counts, self.context)
        scaled = route_scale(values, probabilities)
        return demo.Combine.apply(scaled, buffer, handles[0])


__all__ = [
    "ExpandedCommunicationGMMBackend", "counts_from_handle", "equal_counts", "route_scale",
    "shared_expert_forward",
]
