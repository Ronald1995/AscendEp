"""Native benchmark adapter for mc2_dispatch_cann."""
from operators.ascendep import MC2V2Backend


class MC2V2CANNBackend(MC2V2Backend):
    """The CANN V2 exchange path.

    Entry points: ``dispatch`` (V2 exchange + Dispatch), ``combine`` (Combine),
    ``quantized_dispatch`` (the INT8 quant mode) and ``moe_forward`` (the
    vendored forward whose autograd graph carries the gradients).
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad", "dispatch", "combine", "quantized_dispatch")


def create(spec):
    return MC2V2CANNBackend(spec)
