"""CANN V1 dispatch and combine with an opaque reverse route."""
from operators.cann_special import MC2V1Backend


class MC2V1CANNBackend(MC2V1Backend):
    """The CANN V1 dispatch and combine pair.

    Entry points: ``dispatch``, ``combine`` and ``moe_forward`` (the V1 dispatch
    and combine driven around the reference expert compute).
    """

    CAPABILITIES = ("dispatch", "combine", "moe_forward")


def create(spec):
    return MC2V1CANNBackend(spec)
