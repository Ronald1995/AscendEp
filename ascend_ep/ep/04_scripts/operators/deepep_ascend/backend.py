"""Expanded native communication and shared-GMM expert backend for deepep_ascend."""
from operators.communication_gmm import ExpandedCommunicationGMMBackend


class DeepEPAscendBackend(ExpandedCommunicationGMMBackend):
    """The expanded DeepEP forward and communication pair.

    Entry points: ``dispatch`` (the ``cached`` argument reuses a native handle),
    ``combine`` and ``moe_forward`` (the expanded forward whose autograd graph
    carries the gradients: the native ``Dispatch``/``Combine`` around the shared
    standard GMM).  The shared expanded backend also exposes
    ``issue_dispatch``/``issue_combine``, but no async case is measured for this
    operator, so neither async capability is declared.
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad", "dispatch", "combine", "cached_dispatch")


def create(spec):
    return DeepEPAscendBackend(spec)
