"""Native benchmark adapter for alltoall_megatron.

The measured path is Megatron Core's **own** AllToAll token dispatcher, its **own**
expert module and its **own** unpermutation, with the benchmark's weights injected as
that module's parameters -- see :mod:`operators.megatron_native`. The vendor's
per-expert ``F.linear`` loop (``operators/vendor/ascendep/ep/megatron.py:23-26``) is
not on this path.

``initialize`` is inherited from :class:`operators.ascendep.AscendEPBackend`, so the
vendored-tree and pinned-commit provenance checks still gate every result; the vendored
``demo.forward`` itself is never called.
"""
from operators.megatron_native import ALLTOALL, MegatronNativeBackend


class MegatronAllToAllBackend(MegatronNativeBackend):
    """Megatron's AllToAll MoE path: native dispatcher, native experts, native combine.

    ``moe_forward`` is the only entry point; ``moe_backward``, ``router_weight_grad``
    and ``expert_weight_grad`` are that forward's autograd graph, which reaches the
    benchmark's tensors because the native expert module runs through
    ``torch.func.functional_call``.
    """

    KIND = ALLTOALL
    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad")


def create(spec):
    return MegatronAllToAllBackend(spec)
