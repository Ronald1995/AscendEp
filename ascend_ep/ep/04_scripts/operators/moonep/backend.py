"""Native benchmark adapter for moonep."""
from operators.ascendep import AscendEPBackend
from operators.communication_gmm import equal_counts, route_scale, shared_expert_forward


class MoonEPBackend(AscendEPBackend):
    """The vendored MoonEP UDMA dispatch/combine around the shared standard GMM.

    The MoonEP buffer, ``ShmemRuntime``/UDMA initialisation, ``fixed_layout``'s
    ``MoonEPCommPlan``, the ``Dispatch``/``Combine`` autograd Functions and the
    reverse communication in their backward are the vendored ``ep.moonep.demo`` ones;
    only its per-expert ``F.linear`` loop is replaced by the shared GMM.  The demo
    documents this trace as assigning equal counts to every expert, so the expert
    counts are that equal split, validated instead of assumed.

    ``moe_forward`` is the only entry point; ``moe_backward``, ``router_weight_grad``
    and ``expert_weight_grad`` are that forward's autograd graph.
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad")

    def moe_forward(self, work):
        from ep.moonep import demo

        buffer = self.moonep_buffer(work)
        plan = demo.fixed_layout(work.topk_ids, self.layer.num_global_experts)
        rows, probabilities = demo.Dispatch.apply(
            work.hidden_states, work.topk_weights, buffer, plan)
        counts = equal_counts(rows, len(work.local_experts))
        values = shared_expert_forward(work, rows, counts, self.context)
        return demo.Combine.apply(route_scale(values, probabilities), buffer, plan)

    def moonep_buffer(self, work):
        """The MoonEP buffer and its UDMA runtime, exactly as the demo builds them."""
        buffer = getattr(self.layer, "buffer", None)
        if buffer is not None:
            return buffer
        from npu_patch import Buffer, ShmemRuntime

        experts, dist = self.layer.num_global_experts, self.context.dist
        buffer = Buffer(
            len(work.hidden_states), work.hidden_states.shape[1], work.topk_ids.shape[1],
            experts, self.context.size, B=experts // self.context.size,
            group=dist.group.WORLD, explicitly_destroy=True, use_udma=True,
        )
        ShmemRuntime.init_with_buffer(group=dist.group.WORLD, enable_udma=True, qp_count=2)
        self.layer.buffer = buffer

        def release():
            ShmemRuntime.finalize()
            buffer.destroy()

        self.layer.release_buffer = release
        return buffer


def create(spec):
    return MoonEPBackend(spec)
