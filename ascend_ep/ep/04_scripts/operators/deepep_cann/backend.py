"""Native benchmark adapter for deepep_cann."""
from operators.ascendep import AscendEPBackend
from operators.communication_gmm import equal_counts, route_scale, shared_expert_forward


class DeepEPCANBackend(AscendEPBackend):
    """The vendored CANN DeepEP dispatch/combine around the shared standard GMM.

    The CANN ElasticBuffer dispatch, the ``Dispatch``/``Combine`` autograd Functions
    and the reverse communication in their backward are the vendored
    ``ep.deepep_cann.demo`` ones; only its per-expert ``F.linear`` loop is replaced
    by the shared GMM.  The demo documents this trace as "exactly the same number of
    received rows per expert", so the expert counts are that equal split, validated
    instead of assumed.

    ``moe_forward`` is the only entry point; ``moe_backward``, ``router_weight_grad``
    and ``expert_weight_grad`` are that forward's autograd graph.
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad")

    def moe_forward(self, work):
        from ep.deepep_cann import demo

        buffer = self.elastic_buffer(work)
        handles = []
        rows, probabilities = demo.Dispatch.apply(
            work.hidden_states, work.topk_ids, work.topk_weights, buffer, handles)
        counts = equal_counts(rows, len(work.local_experts))
        values = shared_expert_forward(work, rows, counts, self.context)
        return demo.Combine.apply(route_scale(values, probabilities), buffer, handles[0])

    def elastic_buffer(self, work):
        """The CANN ElasticBuffer on its own HCCL group, exactly as the demo builds it."""
        buffer = getattr(self.layer, "buffer", None)
        if buffer is not None:
            return buffer
        from cann_ops_transformer.ops.mc2.common.elastic_buffer import ElasticBuffer

        dist = self.context.dist
        group = dist.new_group(backend="hccl")
        buffer = ElasticBuffer(
            group, num_max_tokens_per_rank=len(work.hidden_states),
            hidden=work.hidden_states.shape[1], num_topk=work.topk_ids.shape[1],
            explicitly_destroy=True,
        )
        self.layer.buffer = buffer

        def release():
            buffer.destroy()
            dist.destroy_process_group(group)

        self.layer.release_buffer = release
        return buffer


def create(spec):
    return DeepEPCANBackend(spec)
