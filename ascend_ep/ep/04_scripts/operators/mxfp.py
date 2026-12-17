"""Source-layout MX scale and low-precision payload decoding for correctness references."""
from dataclasses import replace


def dequantize(torch, value, scale, axis=-1, fp4=False):
    axis %= value.ndim
    if fp4:
        # OCP E2M1 packs the earlier element into the low nibble.
        data = value.view(torch.uint8)
        lookup = torch.tensor((0, .5, 1, 1.5, 2, 3, 4, 6), dtype=torch.float32, device=data.device)
        nibbles = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
        payload = lookup[(nibbles & 7).long()] * torch.where(nibbles < 8, 1, -1)
    else:
        payload = value.view(torch.uint8).view(torch.float8_e4m3fn).float()
    exponents = scale.view(torch.uint8).movedim(axis, -2).flatten(-2)
    exponents = exponents.repeat_interleave(32, dim=-1)[..., :payload.shape[axis]]
    return torch.ldexp(payload.movedim(axis, -1), exponents.int() - 127).movedim(-1, axis)


def validate_mxfp8_moe_forward(ctx, work, output, gate_up_q, down_q, *,
                               clamp=True, scope="mxfp8_unfused_fp32_reference",
                               threshold=0.06):
    """Compare an MXFP8 MoE forward against the unfused dequantized MXFP8 reference."""
    import torch_npu

    from baselines.reference.collectives import CollectiveBackend
    from baselines.reference.experts import activate
    from common.validation import error

    torch = ctx.torch

    def decode(value, scale):
        return dequantize(torch, value.cpu(), scale.cpu(), axis=-1).to(ctx.device)

    def quant_dequant(tensor):
        q, sf = torch_npu.npu_dynamic_mx_quant(
            tensor.detach().contiguous(), axis=-1, dst_type=torch.float8_e4m3fn)
        return decode(q, sf)

    with torch.no_grad():
        x = quant_dequant(work.hidden_states)
        w1 = decode(*gate_up_q)
        w2 = decode(*down_q)
        ref = CollectiveBackend(None, "alltoall")
        ref.initialize(ctx)
        layout = ref.dispatch(replace(work, hidden_states=x))
        counts = layout.expert_token_counts
        projected = torch.cat([
            rows @ weight.T for rows, weight in zip(layout.expert_input.split(counts), w1)
        ])
        if clamp:
            hidden = activate(projected, work.limit)
        else:
            gate, up = projected.chunk(2, dim=-1)
            hidden = torch.nn.functional.silu(gate) * up
        hidden = quant_dequant(hidden.bfloat16())
        rows = torch.cat([
            part @ weight.T for part, weight in zip(hidden.split(counts), w2)
        ])
        expected = ref.combine(work, layout, rows.bfloat16()).output
    return {"scope": scope, "relative_l2": error(output, expected, threshold)}
