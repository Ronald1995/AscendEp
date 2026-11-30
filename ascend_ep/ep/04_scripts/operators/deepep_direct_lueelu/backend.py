"""Expanded native communication and shared-GMM expert backend for deepep_direct_lueelu."""
from operators.communication_gmm import ExpandedCommunicationGMMBackend


class DeepEPDirectLueELUBackend(ExpandedCommunicationGMMBackend):
    """The expanded DeepEP forward and communication pair.

    Entry points: ``dispatch`` (plus ``issue_dispatch`` for the async case),
    ``combine`` (plus ``issue_combine``) and ``moe_forward`` (whose autograd graph
    carries the gradients: the native ``Dispatch``/``Combine`` around the shared
    standard GMM).
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad", "dispatch", "combine", "cached_dispatch",
                    "async_dispatch", "async_combine")


def create(spec):
    return DeepEPDirectLueELUBackend(spec)
