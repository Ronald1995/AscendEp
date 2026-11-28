"""Expanded native communication and expert backend for deepep_direct_lueelu."""
from operators.expanded_deepep import ExpandedDeepEPBackend


class DeepEPDirectLueELUBackend(ExpandedDeepEPBackend):
    """The expanded DeepEP forward and communication pair.

    Entry points: ``dispatch`` (plus ``issue_dispatch`` for the async case),
    ``combine`` (plus ``issue_combine``) and ``moe_forward`` (whose autograd graph
    carries the gradients).
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad", "dispatch", "combine", "cached_dispatch",
                    "async_dispatch", "async_combine")


def create(spec):
    return DeepEPDirectLueELUBackend(spec)
