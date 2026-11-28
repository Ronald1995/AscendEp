"""SGLang FuseEP DispatchFFNCombine W8A8."""
from operators.sglang_fused import SGLangFusedBackend


class SGLangDispatchFFNCombineBackend(SGLangFusedBackend):
    """The SGLang FuseEP DispatchFFNCombine W8A8 kernel.

    Entry point: ``moe_forward``, one fused native call, so it is the only one.
    """

    CAPABILITIES = ("moe_forward",)


def create(spec):
    return SGLangDispatchFFNCombineBackend(spec, "int8")
