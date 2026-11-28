"""Native benchmark adapter for deepep_cann."""
from operators.ascendep import AscendEPBackend


class DeepEPCANBackend(AscendEPBackend):
    """The vendored ascendep forward on the CANN DeepEP path.

    ``moe_forward`` is the only entry point; ``moe_backward``, ``router_weight_grad``
    and ``expert_weight_grad`` are that forward's autograd graph.
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad")


def create(spec):
    return DeepEPCANBackend(spec)
