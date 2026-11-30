"""The sglang backend builds the DeepEP Buffer of whichever build is installed.

Two builds expose this operator's API:

* the lueelu fork's mesh-clos ``Buffer`` -- it rejects anything but its defaults,
  requires ``explicitly_destroy=True`` and a 2 MiB-aligned capacity;
* the sgl-kernel-npu ``Buffer`` -- it has no ``explicitly_destroy`` parameter.

The adapter therefore asks the class what it accepts instead of hard-coding one
build's contract, and this test pins both branches.
"""
import sys
import types

from operators.deepep_sglang import backend as sglang


class _MeshClosBuffer:
    calls = []

    def __init__(self, group, num_bytes, explicitly_destroy=False):
        type(self).calls.append({"bytes": num_bytes,
                                 "kwargs": {"explicitly_destroy": explicitly_destroy}})


class _SglKernelBuffer:
    calls = []

    def __init__(self, group, num_num_bytes, num_rdma_bytes=0, low_latency_mode=False):
        type(self).calls.append({"bytes": num_num_bytes,
                                 "kwargs": {"num_rdma_bytes": num_rdma_bytes}})


def _build(monkeypatch, buffer_class):
    module = types.ModuleType("deep_ep")
    module.Buffer = buffer_class
    monkeypatch.setitem(sys.modules, "deep_ep", module)

    dist = types.SimpleNamespace(new_group=lambda backend: "group",
                                 destroy_process_group=lambda group: None)
    fake = types.SimpleNamespace(layer=types.SimpleNamespace(),
                                 context=types.SimpleNamespace(dist=dist))
    buffer_class.calls.clear()
    return sglang.DeepEPSGLangBackend.sglang_buffer(fake, types.SimpleNamespace())


def test_mesh_clos_buffer_gets_its_documented_options(monkeypatch):
    buffer = _build(monkeypatch, _MeshClosBuffer)
    assert isinstance(buffer, _MeshClosBuffer)
    assert _MeshClosBuffer.calls[0]["kwargs"] == {"explicitly_destroy": True}
    capacity = _MeshClosBuffer.calls[0]["bytes"]
    assert capacity % (2 << 20) == 0, "the mesh-clos runtime requires 2 MiB alignment"


def test_sgl_kernel_buffer_is_not_given_foreign_keywords(monkeypatch):
    buffer = _build(monkeypatch, _SglKernelBuffer)
    assert isinstance(buffer, _SglKernelBuffer)
    assert _SglKernelBuffer.calls[0]["kwargs"] == {"num_rdma_bytes": 0}
