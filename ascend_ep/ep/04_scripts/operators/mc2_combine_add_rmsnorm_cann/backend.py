"""CANN fused combine, residual add and RMSNorm."""
from operators.cann_special import CombineRMSNormBackend


class CombineAddRMSNormCANNBackend(CombineRMSNormBackend):
    """The CANN fused combine + residual add + RMSNorm.

    Entry points: ``rmsnorm_combine`` (the fused call the L1 case times) and the
    inherited ``dispatch`` that builds the layout it consumes.
    """

    CAPABILITIES = ("dispatch", "combine_add_rmsnorm")


def create(spec):
    return CombineAddRMSNormCANNBackend(spec)
