"""Native benchmark adapter for deepep_sglang."""
from baselines.reference.experts import validate_counts
from operators.ascendep import AscendEPBackend
from operators.communication_gmm import route_scale, shared_expert_forward


class DeepEPSGLangBackend(AscendEPBackend):
    """The vendored SGLang DeepEP dispatch/combine around the shared standard GMM.

    The DeepEP buffer, ``Route``/``Dispatch``/``Combine``, the ``Gather``-based
    per-route probability gather and the reverse communication in the backward are
    the vendored ``ep.deepep_sglang.demo`` ones; only its per-expert ``F.linear`` loop
    is replaced by the shared GMM.  ``Route.counts`` already holds the per-expert
    receive count of this dispatch (unlike the DeepEP handle's cumulative
    ``psum_num_recv_tokens_per_expert``), so it is validated as-is.

    ``moe_forward`` is the only entry point; ``moe_backward``, ``router_weight_grad``
    and ``expert_weight_grad`` are that forward's autograd graph.
    """

    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad")

    def moe_forward(self, work):
        from ep.allgather_hccl.demo import Gather
        from ep.deepep_sglang import demo

        buffer = self.sglang_buffer(work)
        route = demo.Route(buffer, work.topk_ids, self.layer.num_global_experts)
        rows = demo.Dispatch.apply(work.hidden_states, route)
        rank, token, slot = route.handle[3].reshape(-1, 3).long().unbind(1)
        gathered = Gather.apply(work.topk_weights)
        probabilities = gathered[rank * len(work.hidden_states) + token, slot]
        counts = validate_counts(route.counts, len(rows))
        values = shared_expert_forward(work, rows, counts, self.context)
        return demo.Combine.apply(route_scale(values, probabilities), route)

    def sglang_buffer(self, work):
        """The DeepEP buffer on its own HCCL group, exactly as the demo builds it."""
        buffer = getattr(self.layer, "buffer", None)
        if buffer is not None:
            return buffer
        from deep_ep import Buffer

        dist = self.context.dist
        # The native kernels use the group's communication window as scratch; the
        # runner's barriers and gradient collectives stay on WORLD.
        group = dist.new_group(backend="hccl")
        # The fork's mesh-clos Buffer is an explicit-size MTE runtime: it accepts only the
        # documented defaults, so num_qps_per_rank stays 24 and the runtime must be told to
        # release explicitly -- otherwise __init__ raises NotImplementedError
        # ("Buffer supports only the single-domain MTE resource runtime").
        # The mesh-clos runtime requires the capacity to be a multiple of 2 MiB;
        # int(2e9) is not (2e9 % 2 MiB != 0) and __init__ rejects it.
        buffer = Buffer(group, 2 * 1024 ** 3, explicitly_destroy=True)
        self.layer.sgl_group = group
        self.layer.buffer = buffer

        def release():
            del self.layer.buffer
            dist.destroy_process_group(group)

        self.layer.release_buffer = release
        return buffer


def create(spec):
    return DeepEPSGLangBackend(spec)
