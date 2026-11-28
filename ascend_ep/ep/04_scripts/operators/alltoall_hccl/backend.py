"""Native benchmark adapter for alltoall_hccl."""
from baselines.reference.collectives import CollectiveBackend


class AllToAllHCCLBackend(CollectiveBackend):
    """The torch.distributed AllToAll path of the EP collective.

    Entry points: ``dispatch`` (the ``cached`` argument reuses a route handle),
    ``issue_dispatch``/``issue_combine`` (the submit-only path the async cases
    measure), ``combine``, ``moe_forward`` (whose autograd graph carries the
    training gradients and the replay path), and ``prepare_concurrent``/
    ``concurrent_forward`` for the two-lane overlap case.
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad", "dispatch", "combine", "router_layer",
                    "recompute", "cached_dispatch", "async_dispatch", "async_combine",
                    "dynamic_shapes", "concurrent")


def create(spec):
    return AllToAllHCCLBackend(spec, "alltoall")
