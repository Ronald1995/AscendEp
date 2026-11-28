"""Native benchmark adapter for alltoall_fsdpturbo."""
from operators.ascendep import AscendEPBackend


class FSDPTurboAllToAllBackend(AscendEPBackend):
    """The vendored ascendep forward on the FSDPTurbo AllToAll path.

    ``moe_forward`` is the only entry point; ``moe_backward``, ``router_weight_grad``
    and ``expert_weight_grad`` are that forward's autograd graph.
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad")


def create(spec):
    return FSDPTurboAllToAllBackend(spec)
