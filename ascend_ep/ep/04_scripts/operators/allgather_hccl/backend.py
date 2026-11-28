"""Native benchmark adapter for allgather_hccl."""
from baselines.reference.collectives import CollectiveBackend


class AllGatherHCCLBackend(CollectiveBackend):
    """The torch.distributed AllGather path of the EP collective.

    Entry points: ``dispatch``/``combine`` (one AllGather and the matching
    reduce-scatter), ``moe_forward`` (whose autograd graph carries the training
    gradients and the replay path), and ``prepare_concurrent``/
    ``concurrent_forward`` for the two-lane overlap case.
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad", "dispatch", "combine", "router_layer",
                    "recompute", "dynamic_shapes", "concurrent")


def create(spec):
    return AllGatherHCCLBackend(spec, "allgather")
