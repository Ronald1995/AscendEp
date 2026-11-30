"""The sglang backend must build the fork's mesh-clos Buffer with documented options.

The fork raises NotImplementedError("Buffer supports only the single-domain MTE
resource runtime") unless num_qps_per_rank keeps its default 24 and
explicitly_destroy is True; the adapter used num_qps_per_rank=1.
"""
import sys
import types

import torch

from operators.deepep_sglang import backend as sglang


class _FakeBuffer:
    calls = []

    def __init__(self, group, num_bytes, **kwargs):
        type(self).calls.append({"group": group, "bytes": num_bytes, "kwargs": kwargs})


def test_sglang_buffer_uses_the_supported_runtime_options(monkeypatch):
    module = types.ModuleType("deep_ep")
    module.Buffer = _FakeBuffer
    monkeypatch.setitem(sys.modules, "deep_ep", module)

    dist = types.SimpleNamespace(new_group=lambda backend: "group", destroy_process_group=lambda g: None)
    context = types.SimpleNamespace(dist=dist)
    fake = types.SimpleNamespace(layer=types.SimpleNamespace(), context=context)

    _FakeBuffer.calls.clear()
    buffer = sglang.DeepEPSGLangBackend.sglang_buffer(fake, types.SimpleNamespace())

    assert isinstance(buffer, _FakeBuffer)
    assert _FakeBuffer.calls[0]["kwargs"] == {"explicitly_destroy": True}
    capacity = _FakeBuffer.calls[0]["bytes"]
    assert capacity % (2 << 20) == 0, "the mesh-clos runtime requires 2 MiB alignment"
