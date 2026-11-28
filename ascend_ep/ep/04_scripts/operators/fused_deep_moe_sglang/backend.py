"""SGLang FuseEP FusedDeepMoe MXFP8."""
from operators.sglang_fused import SGLangFusedBackend


class SGLangFusedDeepMoeBackend(SGLangFusedBackend):
    """The SGLang FuseEP FusedDeepMoe MXFP8 kernel.

    Entry point: ``moe_forward``, one fused native call, so it is the only one.
    """

    CAPABILITIES = ("moe_forward",)


def create(spec):
    return SGLangFusedDeepMoeBackend(spec, "mxfp8")
