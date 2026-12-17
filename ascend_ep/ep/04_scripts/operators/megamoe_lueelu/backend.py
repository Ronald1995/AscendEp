"""Native benchmark adapter for megamoe_lueelu (FP8 MX MegaMoE path).

The pinned fork's MegaMoE implements only the quantized SwiGLU paths
(FP8xFP4 / FP8xFP8); its BF16 route is rejected at configuration time
("Only SwiGLU with FP8xFP4/FP8xFP8 is implemented").  The adapter therefore
quantizes the expert weights to MXFP8 (E4M3 values with one E8M0 scale per 32
elements) in ``prepare``, which is outside the timed call, and runs the fused
forward through ``fp8_fp4_mega_moe`` with a BF16 activation that the kernel
quantizes internally.
"""
import torch

from operators import compat
from operators.ascendep import AscendEPBackend
from operators.mxfp import validate_mxfp8_moe_forward


class MegaMoELueELUBackend(AscendEPBackend):
    """The lueelu fork's fused MegaMoE operator, run in its MXFP8 mode."""

    CAPABILITIES = ("moe_forward",)

    def prepare(self, work):
        super().prepare(work)
        import torch_npu
        from deep_ep_experimental.megamoe import SymmBuffer, transform_weights_for_mega_moe

        torch = self.context.torch
        local = len(work.local_experts)
        hidden = int(work.hidden_states.shape[1])
        intermediate = int(work.w_down.shape[-1])
        # l1: [E, 2*inter, h] (gate|up fused), l2: [E, h, inter]; quantize the K axis.
        gate_up = torch.cat((work.w_gate, work.w_up), dim=1).detach().contiguous().requires_grad_(False)
        down = work.w_down.detach().contiguous().requires_grad_(False)
        gate_fp8, gate_scale = torch_npu.npu_dynamic_mx_quant(
            gate_up, axis=-1, dst_type=torch.float8_e4m3fn)
        down_fp8, down_scale = torch_npu.npu_dynamic_mx_quant(
            down, axis=-1, dst_type=torch.float8_e4m3fn)
        self.quantized_weights = (
            (gate_fp8, gate_scale.view(torch.float8_e8m0fnu)),
            (down_fp8, down_scale.view(torch.float8_e8m0fnu)),
        )
        self.w1, self.w2 = transform_weights_for_mega_moe(
            self.quantized_weights[0],
            self.quantized_weights[1],
            "swiglu",
        )
        # The kernel's MXFP8 mode is an inference path: every tensor it receives must
        # have requires_grad=False ("MegaMoE Beta is inference-only").
        for pair in (self.w1, self.w2):
            for tensor in pair:
                tensor.requires_grad_(False)
        self.buffer = SymmBuffer(
            self.context.dist.group.WORLD,
            num_experts=len(work.route.placement),
            num_max_tokens_per_rank=len(work.hidden_states),
            num_topk=int(work.topk_ids.shape[1]),
            hidden=hidden,
            intermediate_hidden=intermediate,
            mma_type="fp8xfp8",
            activation="swiglu",
        )
        self.tokens = local

    def moe_forward(self, work):
        from deep_ep_experimental.megamoe import fp8_fp4_mega_moe

        torch = self.context.torch
        with torch.no_grad():
            x = work.hidden_states.detach().to(torch.bfloat16).contiguous().requires_grad_(False)
            buffer = self.buffer
            buffer.topk_idx.copy_(work.topk_ids.int())
            buffer.topk_weights.copy_(work.topk_weights.to(torch.float32))
            y = torch.empty_like(x).requires_grad_(False)
            # The kernel's MXFP8 mode accepts only its default math: no clamp, no grads.
            fp8_fp4_mega_moe(y, self.w1, self.w2, buffer, x=x)
            return y

    def validate_forward(self, work, output):
        return validate_mxfp8_moe_forward(
            self.context, work, output,
            self.quantized_weights[0], self.quantized_weights[1],
            clamp=False, scope="lueelu_megamoe_mxfp8_unfused_fp32_reference",
        )

    def finalize(self):
        buffer = getattr(self, "buffer", None)
        if buffer is not None:
            buffer.destroy()


def create(spec):
    compat.install()
    return MegaMoELueELUBackend(spec)
