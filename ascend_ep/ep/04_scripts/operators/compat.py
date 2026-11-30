"""Compatibility shims for third-party API drift on the A5 toolchain.

The pinned FSDPTurbo build predates torch 2.10 / torch_npu 2.10, and two of its calls no
longer match the runtime:

* ``domino_dispatcher.py`` builds ``torch.accelerator.Stream()``; on this stack the device
  stream is ``torch.npu.Stream``.
* ``grouped_matmul.py`` passes an ``int32`` ``group_list`` to ``npu_grouped_matmul`` while
  ``aclnnGroupedMatmulV5`` refuses anything but ``int64``
  (``AclNN_Parameter_Error(EZ1001): Invalid dtype: Only int64 is supported for groupList``).

Both are shims over the third-party tree, not edits inside it: the pinned checkout stays
byte-identical, and a future FSDPTurbo/torch release makes them no-ops.
"""
import torch


def install():
    """Idempotently install the shims; safe on hosts without torch_npu."""
    _accelerator_stream()
    _grouped_matmul_group_list()
    _megamoe_bf16_alias()
    _symm_buffer_kwargs()
    return True


def _megamoe_bf16_alias():
    """The fork names its BF16 MegaMoE entry `mega_moe`; the adapter asks for `bf16_mega_moe`."""
    try:
        from deep_ep_experimental import megamoe
    except ImportError:  # pragma: no cover - only when the experiment wheel is absent
        return
    if not hasattr(megamoe, "bf16_mega_moe") and hasattr(megamoe, "mega_moe"):
        megamoe.bf16_mega_moe = megamoe.mega_moe


def _accelerator_stream():
    """FSDPTurbo asks for `Stream`, MindSpeed for the `stream` context manager."""
    accelerator = getattr(torch, "accelerator", None)
    npu = getattr(torch, "npu", None)
    if accelerator is None or npu is None:
        return
    if not hasattr(accelerator, "Stream") and hasattr(npu, "Stream"):
        accelerator.Stream = npu.Stream
    if not hasattr(accelerator, "stream") and hasattr(npu, "stream"):
        accelerator.stream = npu.stream


def _grouped_matmul_group_list():
    try:
        import torch_npu
    except ImportError:  # pragma: no cover - only on an NPU host
        return
    original = getattr(torch_npu, "npu_grouped_matmul", None)
    if original is None or getattr(original, "_ascendep_compat", False):
        return

    def npu_grouped_matmul(*args, **kwargs):
        # Forward the original call shape untouched: the op is schema-dispatched, so
        # reordering or dropping an argument turns it into "failed to match any schema".
        if "group_list" in kwargs:
            group_list = kwargs["group_list"]
            if getattr(group_list, "dtype", None) is not None and group_list.dtype != torch.int64:
                kwargs["group_list"] = group_list.to(torch.int64)
        elif len(args) > 2:
            group_list = args[2]
            if getattr(group_list, "dtype", None) is not None and group_list.dtype != torch.int64:
                args = (*args[:2], group_list.to(torch.int64), *args[3:])
        return original(*args, **kwargs)

    npu_grouped_matmul._ascendep_compat = True
    torch_npu.npu_grouped_matmul = npu_grouped_matmul


def _symm_buffer_kwargs():
    """Drop keywords the fork's SymmBuffer no longer takes.

    The vendored adapter passes need_grad/gmm1_save_type/max_recv_tokens from an
    older DeepEP; the pinned wheel's SymmBuffer.__init__ has neither, so the call
    raised "unexpected keyword argument 'need_grad'".  The eliminated keywords only
    tuned the training path, which this benchmark does not drive.
    """
    try:
        from deep_ep_experimental.megamoe import SymmBuffer
    except ImportError:  # pragma: no cover - only when the experiment wheel is absent
        return
    if getattr(SymmBuffer, "_ascendep_compat", False):
        return
    import inspect

    original = SymmBuffer.__init__
    accepted = set(inspect.signature(original).parameters)

    def __init__(self, *args, **kwargs):
        return original(self, *args, **{key: value for key, value in kwargs.items()
                                        if key in accepted})

    SymmBuffer.__init__ = __init__
    SymmBuffer._ascendep_compat = True
