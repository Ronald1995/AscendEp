"""CANN MegaMoE A8W8-FP (MXFP8) forward on the versioned symmetric-buffer API.

The installed CANN extension only ships the MXFP quantization mode: the A16W16
path is absent ("dispatch_quant_mode only supports 4 (MXFP...)").  The adapter
therefore quantizes the expert weights to E4M3 with one E8M0 scale per 32
elements in ``prepare`` (outside the timed call), creates the symmetric buffer
with ``dispatch_quant_mode=4`` and runs the single fused kernel.
"""
import torch

from common.backend import BenchmarkUnavailable, EPBackend
from operators.mxfp import validate_mxfp8_moe_forward


class CANNMegaMoEBackend(EPBackend):
    """The CANN ``mega_moe`` A8W8-FP kernel on a symmetric buffer."""

    CAPABILITIES = ("moe_forward",)

    def initialize(self, context):
        super().initialize(context)
        from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe, mega_moe

        self.allocate = get_symm_buffer_for_mega_moe
        self.native = mega_moe
        self.buffer = None

    @staticmethod
    def _mxfp8(tensor):
        """[E,N,K] -> (E4M3 [E,N,K], E8M0 scales [E,N,K/64,2])."""
        import torch_npu

        values, scales = torch_npu.npu_dynamic_mx_quant(
            tensor, axis=-1, dst_type=torch.float8_e4m3fn)
        # The operator requires the scale tensor to carry one dimension more than the
        # weight: npu_dynamic_mx_quant returns exactly that [E,N,K/64,2] E8M0 layout
        # (one factor per 32 consecutive elements), so it is passed unchanged.
        return values, scales.view(torch.float8_e8m0fnu).contiguous()

    def prepare(self, work):
        torch = self.context.torch
        _, hidden = work.hidden_states.shape
        intermediate = work.w_down.shape[-1]
        gate_up = torch.cat((work.w_gate, work.w_up), dim=1).detach().contiguous()
        down = work.w_down.detach().contiguous()
        gate_fp8, gate_sf = self._mxfp8(gate_up)
        down_fp8, down_sf = self._mxfp8(down)
        self.l1_weights, self.l1_weights_sf = [gate_fp8], [gate_sf]
        self.l2_weights, self.l2_weights_sf = [down_fp8], [down_sf]
        try:
            self.buffer = self.allocate(
                self.context.ep_group, num_experts=len(work.route.placement),
                num_max_tokens_per_rank=max(work.route.tokens), num_topk=work.topk_ids.shape[1],
                hidden=hidden, intermediate_hidden=intermediate, dispatch_quant_mode=4,
                dispatch_quant_out_dtype=torch.float8_e4m3fn, combine_quant_mode=0,
            )
        except ValueError as exc:
            if "dispatch_quant_mode" in str(exc):
                raise BenchmarkUnavailable(
                    "unsupported",
                    f"installed CANN extension exposes neither A16W16 nor MXFP8: {exc}") from exc
            raise

    def moe_forward(self, work):
        output, _ = self.native(
            x=work.hidden_states.detach().contiguous(), topk_ids=work.topk_ids.int().contiguous(),
            topk_weights=work.topk_weights.detach().float().contiguous(),
            l1_weights=self.l1_weights, l2_weights=self.l2_weights,
            l1_weights_sf=self.l1_weights_sf, l2_weights_sf=self.l2_weights_sf,
            sym_buffer=self.buffer, activation="swiglu", activation_clamp=work.limit,
        )
        return output

    def validate_forward(self, work, output):
        return validate_mxfp8_moe_forward(
            self.context, work, output,
            (self.l1_weights[0], self.l1_weights_sf[0]),
            (self.l2_weights[0], self.l2_weights_sf[0]),
            clamp=True, scope="cann_megamoe_mxfp8_unfused_fp32_reference",
        )

    def finalize(self):
        if getattr(self, "buffer", None) is not None:
            self.buffer.destroy()


def create(spec):
    return CANNMegaMoEBackend(spec)
