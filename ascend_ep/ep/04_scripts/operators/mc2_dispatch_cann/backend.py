"""Native benchmark adapter for mc2_dispatch_cann."""
from baselines.reference.experts import validate_counts
from operators.ascendep import MC2V2Backend
from operators.communication_gmm import route_scale, shared_expert_forward


class MC2V2CANNBackend(MC2V2Backend):
    """The CANN V2 exchange path.

    Entry points: ``dispatch`` (V2 exchange + Dispatch), ``combine`` (Combine),
    ``quantized_dispatch`` (the INT8 quant mode) and ``moe_forward`` (the forward
    whose autograd graph carries the gradients).

    ``moe_forward`` keeps the vendored ``ep.mc2_dispatch_cann.demo`` structure --
    one ``Exchange`` per 512-token block, the ``Dispatch``/``Combine`` chunking, the
    route label/slot mapping and the ``Gather`` route scaling -- and replaces only
    its per-expert ``F.linear`` loop with the shared standard GMM, run per chunk over
    that chunk's ``exchange.sizes`` counts.  ``exchange``/``dispatch``/``combine``/
    ``quantized_dispatch`` are inherited unchanged.
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad", "dispatch", "combine", "quantized_dispatch")

    def moe_forward(self, work):
        from ep.allgather_hccl.demo import Gather
        from ep.mc2_dispatch_cann import demo

        torch, dist = self.context.torch, self.context.dist
        if not hasattr(self.layer, "mc2_group"):
            self.layer.mc2_group = dist.new_group(backend="hccl")

            def release():
                dist.destroy_process_group(self.layer.mc2_group)

            self.layer.release_buffer = release
        outputs = []
        for tokens, routes, weights in zip(work.hidden_states.split(512),
                                           work.topk_ids.split(512),
                                           work.topk_weights.split(512)):
            exchange = demo.Exchange(routes, self.layer.num_global_experts, self.layer.mc2_group)
            packed = demo.Dispatch.apply(tokens, exchange)
            counts = validate_counts(exchange.sizes, len(packed))
            values = shared_expert_forward(work, packed, counts, self.context)
            scales = Gather.apply(weights).flatten()[exchange.slots]
            outputs.append(demo.Combine.apply(route_scale(values, scales), exchange))
        return torch.cat(outputs)


def create(spec):
    return MC2V2CANNBackend(spec)
