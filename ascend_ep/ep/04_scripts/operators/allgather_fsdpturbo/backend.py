"""Native benchmark adapter for allgather_fsdpturbo."""
from operators import compat
from operators.ascendep import AscendEPBackend


class FSDPTurboAllGatherBackend(AscendEPBackend):
    """The vendored ascendep forward on the FSDPTurbo AllGather path.

    ``moe_forward`` is the only entry point; ``moe_backward``, ``router_weight_grad``
    and ``expert_weight_grad`` are that forward's autograd graph.
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad")


def create(spec):
    compat.install()
    return FSDPTurboAllGatherBackend(spec)
