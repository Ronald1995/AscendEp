"""Native benchmark adapter for ep_gmm_fused_lueelu."""
from operators.ascendep import FusedGMMBackend


class EPGMMFusedLueELUBackend(FusedGMMBackend):
    """The fused GMM pair on the lueelu EP path.

    Entry points: ``dispatch_gmm``/``gmm_combine``, the inherited ``moe_forward``
    (``fused_backward`` is its autograd graph), and ``tuned_dispatch``, which is
    what the L2 ``tile_schedule`` and ``comm_resources`` variants both drive.
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad", "dispatch_gmm", "gmm_combine",
                    "fused_backward", "tile_schedule", "comm_resources")


def create(spec):
    return EPGMMFusedLueELUBackend(spec)
