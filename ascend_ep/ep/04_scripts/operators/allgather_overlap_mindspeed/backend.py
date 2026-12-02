"""Native benchmark adapter for allgather_overlap_mindspeed."""
from operators.ascendep import AscendEPBackend


class MindSpeedOverlapAllGatherBackend(AscendEPBackend):
    """The vendored ascendep forward on the MindSpeed overlapped AllGather path.

    ``moe_forward`` is the only entry point; ``moe_backward``, ``router_weight_grad``
    and ``expert_weight_grad`` are that forward's autograd graph.
    """

    # MindSpeed's MoELayerOverlapAllGather.apply(x, cfg, native) owns the expert
    # computation: the expert weights and the router weights are captured by its
    # closures, not passed as tensor inputs, so its autograd graph has no place to
    # attach parameter gradients.  Only the forward is measurable; declaring the
    # backward capabilities would promise grads that can never be produced.
    CAPABILITIES = ("moe_forward",)


def create(spec):
    return MindSpeedOverlapAllGatherBackend(spec)
