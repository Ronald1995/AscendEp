"""Native benchmark adapter for alltoallv_gmm_cann."""
from operators.ascendep import FusedGMMBackend


class AllToAllVGMMCANNBackend(FusedGMMBackend):
    """The fused GMM pair on the CANN AllToAllV path.

    Entry points: ``dispatch_gmm``/``gmm_combine`` (the two fused halves) and the
    inherited ``moe_forward``; ``fused_backward`` is that forward's autograd
    graph, so it has no separate method.
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad", "dispatch_gmm", "gmm_combine",
                    "fused_backward")


def create(spec):
    return AllToAllVGMMCANNBackend(spec)
