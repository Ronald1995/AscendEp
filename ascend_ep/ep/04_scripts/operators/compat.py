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
    return True


def _accelerator_stream():
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is None or hasattr(accelerator, "Stream"):
        return
    npu = getattr(torch, "npu", None)
    if npu is None or not hasattr(npu, "Stream"):
        return
    accelerator.Stream = npu.Stream


def _grouped_matmul_group_list():
    try:
        import torch_npu
    except ImportError:  # pragma: no cover - only on an NPU host
        return
    original = getattr(torch_npu, "npu_grouped_matmul", None)
    if original is None or getattr(original, "_ascendep_compat", False):
        return

    def npu_grouped_matmul(x, weight, group_list=None, *args, **kwargs):
        if group_list is not None and getattr(group_list, "dtype", None) is not None \
                and group_list.dtype != torch.int64:
            group_list = group_list.to(torch.int64)
        return original(x, weight, group_list, *args, **kwargs)

    npu_grouped_matmul._ascendep_compat = True
    torch_npu.npu_grouped_matmul = npu_grouped_matmul
