"""Native benchmark adapter for fused_fsdpturbo."""
from operators.ascendep import AscendEPBackend


class FSDPTurboFusedBackend(AscendEPBackend):
    """The vendored ascendep fused forward on the FSDPTurbo path.

    ``moe_forward`` is the only entry point; ``moe_backward``, ``router_weight_grad``
    and ``expert_weight_grad`` are that forward's autograd graph.
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad")


def create(spec):
    return FSDPTurboFusedBackend(spec)
