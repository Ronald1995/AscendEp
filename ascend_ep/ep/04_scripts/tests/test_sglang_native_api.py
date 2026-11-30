"""The SGLang fused adapter must reject the *other* DeepEP build, not just a missing one.

Both DeepEP sources install the module name ``deep_ep``.  A plain ``import deep_ep``
succeeds for either, so the adapter checks the symbols the pinned sgl-kernel-npu build
exposes (``FuseMode`` members, ``Buffer.fused_deep_moe`` and its call signature).
These tests use fake classes; no device or ``torch_npu`` import is involved.
"""
import pytest

from common.backend import BenchmarkUnavailable
from operators.sglang_fused import (REQUIRED_FUSE_MODES, REQUIRED_FUSED_PARAMETERS,
                                    validate_native_api)


class FuseMode:
    FUSED_DEEP_MOE = 1
    DISPATCH_FFN_COMBINE = 2


class Buffer:
    def fused_deep_moe(self, x, topk_idx, topk_weights, *weights,
                       num_max_dispatch_tokens_per_rank, num_experts, quant_mode=1,
                       fuse_mode=None, activation="swiglu"):
        return None


class LueeluBuffer:
    def dispatch(self, *args, **kwargs):
        return None

    def combine(self, *args, **kwargs):
        return None


class PartialFuseMode:
    FUSED_DEEP_MOE = 1


class WrongSignatureBuffer:
    def fused_deep_moe(self, x):
        return None


def test_the_pinned_api_is_accepted():
    validate_native_api(Buffer, FuseMode)


def test_the_lueelu_buffer_is_refused_by_name():
    with pytest.raises(BenchmarkUnavailable) as error:
        validate_native_api(LueeluBuffer, FuseMode)
    assert error.value.status == "dependency_missing"
    assert "fused_deep_moe" in str(error.value)


def test_a_missing_fuse_mode_names_the_symbol():
    with pytest.raises(BenchmarkUnavailable) as error:
        validate_native_api(Buffer, PartialFuseMode)
    assert "DISPATCH_FFN_COMBINE" in str(error.value)


def test_an_incompatible_signature_names_the_parameters():
    with pytest.raises(BenchmarkUnavailable) as error:
        validate_native_api(WrongSignatureBuffer, FuseMode)
    message = str(error.value)
    for name in ("fuse_mode", "activation"):
        assert name in message


def test_the_required_sets_cover_what_the_backend_calls():
    assert set(REQUIRED_FUSE_MODES) == {"FUSED_DEEP_MOE", "DISPATCH_FFN_COMBINE"}
    assert {"fuse_mode", "activation"} <= set(REQUIRED_FUSED_PARAMETERS)
