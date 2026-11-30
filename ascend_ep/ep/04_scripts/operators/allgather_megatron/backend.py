"""Native benchmark adapter for allgather_megatron.

The measured path is Megatron Core's **own** AllGather token dispatcher, its **own**
expert module and its **own** unpermutation, with the benchmark's weights injected as
that module's parameters -- see :mod:`operators.megatron_native`. The vendor's
per-expert ``F.linear`` loop (``operators/vendor/ascendep/ep/megatron.py:23-26``) is
not on this path.

``initialize`` is inherited from :class:`operators.ascendep.AscendEPBackend`, so the
vendored-tree and pinned-commit provenance checks still gate every result; the vendored
``demo.forward`` itself is never called.
"""
from operators.megatron_native import ALLGATHER, MegatronNativeBackend


class MegatronAllGatherBackend(MegatronNativeBackend):
    """Megatron's AllGather MoE path: native dispatcher, native experts, native combine.

    ``moe_forward`` is the only entry point; ``moe_backward``, ``router_weight_grad``
    and ``expert_weight_grad`` are that forward's autograd graph, which reaches the
    benchmark's tensors because the native expert module runs through
    ``torch.func.functional_call``.
    """

    KIND = ALLGATHER
    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad")


def create(spec):
    return MegatronAllGatherBackend(spec)
