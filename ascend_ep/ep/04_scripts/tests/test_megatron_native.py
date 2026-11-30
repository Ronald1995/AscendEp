"""CPU-only proof that the Megatron adapters run Megatron's own native MoE path.

Nothing here needs Megatron, an NPU or a device: the adapter resolves every native
name lazily, so the tests install *fake* ``megatron.core.*`` modules in ``sys.modules``
and drive the production code with them. The fakes are the only place in this file
that calls ``torch.nn.functional.linear`` -- that is the fake's own expert math, not
the adapter's.

What is proven here (and what is not):

* the dispatcher class is selected by operator kind, and the constructor gets exactly
  the arguments the installed Megatron Core's signature takes -- ``pg_collection`` on
  0.20, nothing extra on 0.8;
* both dispatcher families are driven correctly: the 0.8 ``token_permutation`` pair
  (two-value return, top-k routing arguments, probabilities applied by the
  unpermutation) and the 0.20 ``dispatch_preprocess``/``token_dispatch``/
  ``dispatch_postprocess`` + ``combine_*`` pipeline (three-value return, dense routing
  map, probabilities applied by the experts);
* the expert backend is taken from Megatron's own spec provider, grouped GEMM first,
  ``SequentialMLP`` second, and ``BenchmarkUnavailable("dependency_missing")`` when
  neither exists;
* the benchmark weights are injected as the expert module's parameters in that
  module's own orientation (``fc1 = cat(gate, up)``, stacked for ``GroupedMLP``), and
  ``torch.autograd.grad`` reaches the original tensors;
* the numerical result of each family equals a hand-computed reference;
* the production adapter contains no ``F.linear``/``nn.Linear`` and never imports the
  shared reference GMM.

Not proven here, and not claimable from this file: a real Megatron Core, Transformer
Engine's grouped GEMM, or any NPU execution.
"""
import ast
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from common.backend import BenchmarkUnavailable  # noqa: E402
from operators import megatron_native  # noqa: E402

ADAPTER = SCRIPTS / "operators" / "megatron_native.py"
BACKENDS = (SCRIPTS / "operators" / "allgather_megatron" / "backend.py",
            SCRIPTS / "operators" / "alltoall_megatron" / "backend.py")

HIDDEN = 8
FFN = 6
EXPERTS = 4
TOP_K = 2
LIMIT = 10.0


# ---------------------------------------------------------------------------
# A fake Megatron Core
# ---------------------------------------------------------------------------

class Recorder:
    """Every constructor/forward call the production adapter makes into the fakes."""

    def __init__(self):
        self.inits = []
        self.calls = []
        self.grouped_requests = []
        self.mode = "te"
        self.broken = set()


def _fake_config_class(fields_present):
    """A ``TransformerConfig`` look-alike with only the named fields."""
    namespace = {}
    for name in fields_present:
        namespace[name] = None
    namespace["__annotations__"] = {name: object for name in fields_present}
    return dataclass(type("TransformerConfig", (), namespace))


MODERN_CONFIG_FIELDS = (
    "num_layers", "hidden_size", "ffn_hidden_size", "moe_ffn_hidden_size",
    "num_attention_heads", "num_moe_experts", "moe_router_topk",
    "expert_model_parallel_size", "tensor_model_parallel_size", "add_bias_linear",
    "gated_linear_unit", "activation_func", "moe_grouped_gemm",
    "moe_token_dispatcher_type", "moe_permute_fusion", "moe_pad_expert_input_to_capacity",
    "moe_apply_probs_on_input", "moe_aux_loss_coeff", "use_cpu_initialization",
    "perform_initialization", "params_dtype", "bf16", "fp16",
    # 0.20 only: the SwiGLU clamp Megatron applies inside its own glu.
    "activation_func_clamp_value",
)

LEGACY_CONFIG_FIELDS = ("num_layers", "hidden_size", "ffn_hidden_size", "num_attention_heads",
                        "num_moe_experts", "moe_router_topk", "expert_model_parallel_size",
                        "tensor_model_parallel_size", "add_bias_linear", "gated_linear_unit",
                        "activation_func", "moe_grouped_gemm", "moe_token_dispatcher_type",
                        "moe_permute_fusion", "moe_pad_expert_input_to_capacity",
                        "moe_aux_loss_coeff", "use_cpu_initialization",
                        "perform_initialization", "params_dtype", "bf16", "fp16")


def _install(monkeypatch, modules):
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def _module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


def _expert_container(torch):
    """A tiny container module so parameters are named like Megatron's."""

    class _Container(torch.nn.Module):
        pass

    return _Container()


class FakeExpertMath:
    """Mixin providing the fake's own expert math (``F.linear`` lives only here)."""

    def _expert(self, tokens, first, second, probs):
        if tokens.shape[0] == 0:
            return tokens.new_zeros((0, second.weight.shape[0]))
        gate_up = torch.nn.functional.linear(tokens, first.weight)
        gate, up = gate_up.chunk(2, dim=-1)
        active = torch.nn.functional.silu(gate) * up
        output = torch.nn.functional.linear(active, second.weight)
        return output if probs is None else output * probs.unsqueeze(-1)


def _modern_experts(torch, recorder):
    """TEGroupedMLP (per-expert ``linear_fc1.weight{i}``) and SequentialMLP -- 0.20 shape."""

    class TEGroupedMLP(torch.nn.Module):
        def __init__(self, num_local_experts, config, submodules=None,
                     pg_collection=None, name=None):
            super().__init__()
            self.num_local_experts = num_local_experts
            ffn = int(config.ffn_hidden_size)
            hidden = int(config.hidden_size)
            self.linear_fc1 = _expert_container(torch)
            self.linear_fc2 = _expert_container(torch)
            for index in range(num_local_experts):
                self.linear_fc1.register_parameter(
                    f"weight{index}", torch.nn.Parameter(torch.empty(2 * ffn, hidden)))
                self.linear_fc2.register_parameter(
                    f"weight{index}", torch.nn.Parameter(torch.empty(hidden, ffn)))
            recorder.calls.append(("TEGroupedMLP.__init__", num_local_experts,
                                   pg_collection is not None))

        def forward(self, hidden, tokens_per_expert, permuted_probs):
            pieces = hidden.split(tokens_per_expert.tolist())
            outputs = []
            for index, piece in enumerate(pieces):
                first = getattr(self.linear_fc1, f"weight{index}")
                second = getattr(self.linear_fc2, f"weight{index}")
                probs = permuted_probs.split(tokens_per_expert.tolist())[index]
                if piece.shape[0] == 0:
                    outputs.append(piece.new_zeros((0, second.shape[0])))
                    continue
                gate_up = torch.nn.functional.linear(piece, first)
                gate, up = gate_up.chunk(2, dim=-1)
                active = torch.nn.functional.silu(gate) * up
                outputs.append(torch.nn.functional.linear(active, second) * probs.unsqueeze(-1))
            return torch.cat(outputs), None

    class SequentialMLP(torch.nn.Module):
        def __init__(self, num_local_experts, config, submodules=None,
                     pg_collection=None, name=None):
            super().__init__()
            self.num_local_experts = num_local_experts
            ffn = int(config.ffn_hidden_size)
            hidden = int(config.hidden_size)
            self.local_experts = torch.nn.ModuleList()
            for _ in range(num_local_experts):
                expert = _expert_container(torch)
                expert.linear_fc1 = torch.nn.Linear(hidden, 2 * ffn, bias=False)
                expert.linear_fc2 = torch.nn.Linear(ffn, hidden, bias=False)
                self.local_experts.append(expert)
            recorder.calls.append(("SequentialMLP.__init__", num_local_experts,
                                   pg_collection is not None))

        def forward(self, hidden, tokens_per_expert, permuted_probs):
            pieces = hidden.split(tokens_per_expert.tolist())
            probs = permuted_probs.split(tokens_per_expert.tolist())
            outputs = []
            for expert, piece, part in zip(self.local_experts, pieces, probs):
                gate_up = torch.nn.functional.linear(piece, expert.linear_fc1.weight)
                gate, up = gate_up.chunk(2, dim=-1)
                active = torch.nn.functional.silu(gate) * up
                outputs.append(torch.nn.functional.linear(
                    active, expert.linear_fc2.weight) * part.unsqueeze(-1))
            return torch.cat(outputs), None

    return TEGroupedMLP, SequentialMLP


def _legacy_experts(torch, recorder):
    """GroupedMLP (stacked ``weight1``/``weight2``), TEGroupedMLP and SequentialMLP."""
    def container():
        return _expert_container(torch)

    class GroupedMLP(torch.nn.Module):
        def __init__(self, num_local_experts, config):
            super().__init__()
            self.num_local_experts = num_local_experts
            ffn = int(config.ffn_hidden_size)
            hidden = int(config.hidden_size)
            self.weight1 = torch.nn.Parameter(torch.empty(hidden, num_local_experts * 2 * ffn))
            self.weight2 = torch.nn.Parameter(torch.empty(num_local_experts * ffn, hidden))
            recorder.calls.append(("GroupedMLP.__init__", num_local_experts))

        def forward(self, hidden, tokens_per_expert):
            ffn = self.weight2.shape[0] // self.num_local_experts
            hidden_size = self.weight1.shape[0]
            w1 = self.weight1.view(hidden_size, self.num_local_experts, 2 * ffn)
            w2 = self.weight2.view(self.num_local_experts, ffn, hidden_size)
            outputs = []
            for index, piece in enumerate(hidden.split(tokens_per_expert.tolist())):
                gate_up = piece @ w1[:, index, :]
                gate, up = gate_up.chunk(2, dim=-1)
                outputs.append((torch.nn.functional.silu(gate) * up) @ w2[index])
            return torch.cat(outputs), None

    class TEGroupedMLP(torch.nn.Module):
        def __init__(self, num_local_experts, config, submodules=None):
            super().__init__()
            self.num_local_experts = num_local_experts
            ffn = int(config.ffn_hidden_size)
            hidden = int(config.hidden_size)
            self.linear_fc1 = container()
            self.linear_fc2 = container()
            for index in range(num_local_experts):
                self.linear_fc1.register_parameter(
                    f"weight{index}", torch.nn.Parameter(torch.empty(2 * ffn, hidden)))
                self.linear_fc2.register_parameter(
                    f"weight{index}", torch.nn.Parameter(torch.empty(hidden, ffn)))
            recorder.calls.append(("TEGroupedMLP.__init__", num_local_experts))

        def forward(self, hidden, tokens_per_expert):
            pieces = hidden.split(tokens_per_expert.tolist())
            outputs = []
            for index, piece in enumerate(pieces):
                first = getattr(self.linear_fc1, f"weight{index}")
                second = getattr(self.linear_fc2, f"weight{index}")
                gate_up = torch.nn.functional.linear(piece, first)
                gate, up = gate_up.chunk(2, dim=-1)
                outputs.append(torch.nn.functional.linear(
                    torch.nn.functional.silu(gate) * up, second))
            return torch.cat(outputs), None

    class SequentialMLP(torch.nn.Module):
        def __init__(self, num_local_experts, config, submodules=None):
            super().__init__()
            self.num_local_experts = num_local_experts
            ffn = int(config.ffn_hidden_size)
            hidden = int(config.hidden_size)
            self.local_experts = torch.nn.ModuleList()
            for _ in range(num_local_experts):
                expert = _expert_container(torch)
                expert.linear_fc1 = torch.nn.Linear(hidden, 2 * ffn, bias=False)
                expert.linear_fc2 = torch.nn.Linear(ffn, hidden, bias=False)
                self.local_experts.append(expert)
            recorder.calls.append(("SequentialMLP.__init__", num_local_experts))

        def forward(self, hidden, tokens_per_expert):
            pieces = hidden.split(tokens_per_expert.tolist())
            outputs = []
            for expert, piece in zip(self.local_experts, pieces):
                gate_up = torch.nn.functional.linear(piece, expert.linear_fc1.weight)
                gate, up = gate_up.chunk(2, dim=-1)
                active = torch.nn.functional.silu(gate) * up
                outputs.append(torch.nn.functional.linear(active, expert.linear_fc2.weight))
            return torch.cat(outputs), None

    return {"TEGroupedMLP": TEGroupedMLP, "GroupedMLP": GroupedMLP,
            "SequentialMLP": SequentialMLP}


def _modern_dispatchers(torch, recorder):
    """The 0.20 six-step pipeline, with real routing arithmetic."""

    class _Base(torch.nn.Module):
        def __init__(self, num_local_experts, local_expert_indices, config,
                     pg_collection=None):
            super().__init__()
            self.num_local_experts = num_local_experts
            self.local_expert_indices = list(local_expert_indices)
            self.config = config
            self.pg_collection = pg_collection
            recorder.inits.append(("pipeline", num_local_experts,
                                   list(local_expert_indices), pg_collection is not None))

        def dispatch_preprocess(self, hidden_states, routing_map, probs):
            recorder.calls.append((
                "dispatch_preprocess", tuple(hidden_states.shape), tuple(routing_map.shape),
                routing_map.dtype, tuple(probs.shape)))
            self.hidden_shape = hidden_states.shape
            self.routing_map = routing_map
            return hidden_states.view(-1, hidden_states.shape[-1]), probs

        def token_dispatch(self, hidden_states, probs):
            recorder.calls.append(("token_dispatch", tuple(hidden_states.shape),
                                   tuple(probs.shape)))
            return hidden_states, probs

        def dispatch_postprocess(self, hidden_states, probs):
            low = self.local_expert_indices[0]
            high = self.local_expert_indices[-1] + 1
            local_map = self.routing_map[:, low:high]
            local_probs = probs[:, low:high]
            rows, experts = local_map.nonzero(as_tuple=True)
            order = torch.argsort(experts, stable=True)
            self.order = order
            self.token_of_row = rows[order]
            counts = torch.bincount(experts, minlength=local_map.shape[1]).long()
            permuted = hidden_states.index_select(0, self.token_of_row)
            permuted_probs = local_probs[rows, experts][order]
            recorder.calls.append(("dispatch_postprocess", tuple(permuted.shape),
                                   counts.tolist(), tuple(permuted_probs.shape)))
            return permuted, counts, permuted_probs

        def combine_preprocess(self, hidden_states):
            recorder.calls.append(("combine_preprocess", tuple(hidden_states.shape)))
            restored = torch.zeros((self.hidden_shape[0] * self.hidden_shape[1],
                                    hidden_states.shape[-1]),
                                   dtype=hidden_states.dtype, device=hidden_states.device)
            restored.index_add_(0, self.token_of_row, hidden_states)
            return restored

        def token_combine(self, hidden_states):
            recorder.calls.append(("token_combine", tuple(hidden_states.shape)))
            return hidden_states

        def combine_postprocess(self, hidden_states):
            recorder.calls.append(("combine_postprocess", tuple(hidden_states.shape)))
            return hidden_states.view(self.hidden_shape)

    class MoEAllGatherTokenDispatcher(_Base):
        pass

    class MoEAlltoAllTokenDispatcher(_Base):
        pass

    return MoEAllGatherTokenDispatcher, MoEAlltoAllTokenDispatcher


def _legacy_dispatchers(torch, recorder):
    """The 0.8 ``token_permutation``/``token_unpermutation`` pair, with real arithmetic."""

    class _Base(torch.nn.Module):
        def __init__(self, num_local_experts, local_expert_indices, config):
            super().__init__()
            self.num_local_experts = num_local_experts
            self.local_expert_indices = list(local_expert_indices)
            self.config = config
            recorder.inits.append(("pair", num_local_experts, list(local_expert_indices), None))

        def token_permutation(self, hidden_states, max_prob, max_ind):
            recorder.calls.append(("token_permutation", tuple(hidden_states.shape),
                                   tuple(max_prob.shape), max_ind.dtype, tuple(max_ind.shape)))
            low = self.local_expert_indices[0]
            high = self.local_expert_indices[-1] + 1
            self.hidden_shape = hidden_states.shape
            flat = hidden_states.view(-1, hidden_states.shape[-1])
            selected = (max_ind >= low) & (max_ind <= high - 1)
            rows, slots = selected.nonzero(as_tuple=True)
            experts = max_ind[rows, slots] - low
            order = torch.argsort(experts, stable=True)
            counts = torch.bincount(experts, minlength=self.num_local_experts).long()
            self.order = order
            self.tokens = rows
            self.probs = max_prob[rows, slots]
            permuted = flat.index_select(0, rows[order])
            recorder.calls.append(("token_permutation.result", tuple(permuted.shape),
                                   counts.tolist()))
            return permuted, counts

        def token_unpermutation(self, hidden_states, bias=None):
            recorder.calls.append(("token_unpermutation", tuple(hidden_states.shape), bias))
            restored = torch.empty_like(hidden_states)
            restored[self.order] = hidden_states
            scaled = restored * self.probs.unsqueeze(-1)
            output = torch.zeros((self.hidden_shape[0] * self.hidden_shape[1],
                                  hidden_states.shape[-1]),
                                 dtype=hidden_states.dtype, device=hidden_states.device)
            output.index_add_(0, self.tokens, scaled)
            return output.view(self.hidden_shape), None

    class MoEAllGatherTokenDispatcher(_Base):
        pass

    class MoEAlltoAllTokenDispatcher(_Base):
        pass

    return MoEAllGatherTokenDispatcher, MoEAlltoAllTokenDispatcher


@dataclass
class FakeMegatron:
    recorder: Recorder = field(default_factory=Recorder)

    def install(self, monkeypatch, *, version="0.20.0+685fb8bd", legacy=False,
                grouped_mode="te", omit=(), extra_te=False):
        recorder = self.recorder
        recorder.mode = grouped_mode
        import torch

        config_fields = LEGACY_CONFIG_FIELDS if legacy else MODERN_CONFIG_FIELDS
        config_class = _fake_config_class(config_fields)
        modules = {
            "megatron": _module("megatron"),
            "megatron.core": _module("megatron.core"),
            "megatron.core.package_info": _module(
                "megatron.core.package_info", __version__=version),
            "megatron.core.transformer": _module("megatron.core.transformer"),
            "megatron.core.transformer.transformer_config": _module(
                "megatron.core.transformer.transformer_config",
                TransformerConfig=config_class),
            "megatron.core.parallel_state": _module(
                "megatron.core.parallel_state",
                model_parallel_is_initialized=lambda: True,
                get_expert_model_parallel_rank=lambda: 0,
                initialize_model_parallel=lambda **kwargs: recorder.calls.append(
                    ("initialize_model_parallel", kwargs))),
            "megatron.core.transformer.moe": _module("megatron.core.transformer.moe"),
            "megatron.core.models": _module("megatron.core.models"),
        }
        dispatchers = (_legacy_dispatchers(torch, recorder) if legacy
                       else _modern_dispatchers(torch, recorder))
        modules["megatron.core.transformer.moe.token_dispatcher"] = _module(
            "megatron.core.transformer.moe.token_dispatcher",
            MoEAllGatherTokenDispatcher=dispatchers[0],
            MoEAlltoAllTokenDispatcher=dispatchers[1])
        if legacy:
            modules["megatron.core.transformer.moe.experts"] = _module(
                "megatron.core.transformer.moe.experts", **_legacy_experts(torch, recorder))
            self._install_legacy_specs(modules, extra_te)
        else:
            grouped, sequential = _modern_experts(torch, recorder)
            modules["megatron.core.transformer.moe.experts"] = _module(
                "megatron.core.transformer.moe.experts", TEGroupedMLP=grouped,
                SequentialMLP=sequential)
            # 0.20 builds its ProcessGroupCollection from parallel_state through this
            # helper (megatron/core/transformer/moe/moe_utils.py:1566).
            modules["megatron.core.transformer.moe.moe_utils"] = _module(
                "megatron.core.transformer.moe.moe_utils",
                get_default_pg_collection=lambda: SimpleNamespace(
                    ep=object, tp=object, expt_tp=object, expt_dp=object, tp_ep=object))
            self._install_modern_provider(modules, grouped, sequential)
        for name in omit:
            modules.pop(name, None)
        self.modules = modules
        _install(monkeypatch, modules)
        return modules

    def _install_legacy_specs(self, modules, extra_te):
        """0.8's canonical expert spec: ``_get_mlp_module_spec`` names the submodules."""

        class _MLPSubmodules:
            def __init__(self, linear_fc1=None, linear_fc2=None):
                self.linear_fc1 = linear_fc1
                self.linear_fc2 = linear_fc2

        def _get_mlp_module_spec(use_te=True, num_experts=None, moe_grouped_gemm=False):
            if not moe_grouped_gemm:
                return SimpleNamespace(module=object, submodules=_MLPSubmodules())
            if extra_te:
                return SimpleNamespace(module=object,
                                       submodules=_MLPSubmodules(object(), object()))
            # No Transformer Engine grouped GEMM: Megatron's own spec says
            # "no submodules", which selects GroupedMLP (moe_layer.py:73-77).
            return SimpleNamespace(module=object, submodules=None)

        modules["megatron.core.transformer.mlp"] = _module(
            "megatron.core.transformer.mlp", MLPSubmodules=_MLPSubmodules)
        modules["megatron.core.models.gpt"] = _module("megatron.core.models.gpt")
        modules["megatron.core.models.gpt.gpt_layer_specs"] = _module(
            "megatron.core.models.gpt.gpt_layer_specs",
            _get_mlp_module_spec=_get_mlp_module_spec)

    def _install_modern_provider(self, modules, grouped, sequential):
        """0.20's backend provider: ``grouped_mlp_modules`` chooses the expert class."""
        recorder = self.recorder

        class _Provider:
            def grouped_mlp_modules(self, moe_use_grouped_gemm):
                recorder.grouped_requests.append(bool(moe_use_grouped_gemm))
                if moe_use_grouped_gemm and recorder.mode == "refuse":
                    raise ImportError("no grouped GEMM backend in this fake Megatron")
                if moe_use_grouped_gemm and recorder.mode == "te":
                    return partial(grouped, submodules=object())
                return partial(sequential, submodules=object())

        modules["megatron.core.models.backends"] = _module(
            "megatron.core.models.backends", get_backend=lambda name: _Provider())


@pytest.fixture(scope="module", autouse=True)
def single_rank_process_group(tmp_path_factory):
    """A one-rank Gloo group, because ``prepare`` requires an initialised one.

    The adapter refuses to build a layer without a process group (Megatron's token
    dispatcher communicates), which is the honest production requirement. The fakes
    here perform no collective at all, so a single-rank group is enough to satisfy the
    precondition without pretending to be a real EP job.
    """
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("Gloo is unavailable in this PyTorch build")
    created = False
    if not torch.distributed.is_initialized():
        directory = tmp_path_factory.mktemp("megatron-native-dist")
        torch.distributed.init_process_group(
            "gloo", init_method=f"file://{directory / 'store'}", rank=0, world_size=1)
        created = True
    yield
    if created and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


@pytest.fixture
def megatron(monkeypatch):
    """``megatron(legacy=..., grouped_mode=...)`` installs a fake and returns it."""
    installed = []

    def build(**options):
        fake = FakeMegatron()
        fake.install(monkeypatch, **options)
        installed.append(fake)
        return fake

    return build


def _config(**overrides):
    values = dict(hidden_size=HIDDEN, ffn_hidden_size=FFN, num_experts=EXPERTS,
                  top_k=TOP_K, limit=LIMIT, dtype=torch.float32, world_size=2,
                  dispatcher_type="allgather")
    values.update(overrides)
    return megatron_native.build_config(**values)


def _weights(torch, local_experts=2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    gate = torch.randn((local_experts, FFN, HIDDEN), generator=generator) * 0.1
    up = torch.randn((local_experts, FFN, HIDDEN), generator=generator) * 0.1
    down = torch.randn((local_experts, HIDDEN, FFN), generator=generator) * 0.1
    return (torch.cat((gate, up), dim=1).requires_grad_(),
            down.requires_grad_())


def _route(torch, tokens=6, seed=1):
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn((tokens, HIDDEN), generator=generator).requires_grad_()
    ids = torch.stack([torch.arange(tokens) % EXPERTS, torch.arange(tokens) % EXPERTS + 1],
                      dim=1) % EXPERTS
    ids = torch.stack([torch.zeros(tokens, dtype=torch.long),
                       torch.ones(tokens, dtype=torch.long)], dim=1)
    weights = torch.softmax(torch.randn((tokens, TOP_K), generator=generator), dim=-1)
    weights = weights.clone().requires_grad_()
    return hidden, ids, weights


def _reference_moe(hidden, ids, weights, gate_up, down, local_experts, limit=LIMIT):
    """The oracle: per-expert linear math with the probability-weighted reduction."""
    output = torch.zeros_like(hidden)
    expert_of_local = {expert: index for index, expert in enumerate(local_experts)}
    for row in range(hidden.shape[0]):
        for slot in range(ids.shape[1]):
            expert = int(ids[row, slot])
            if expert not in expert_of_local:
                continue
            index = expert_of_local[expert]
            gate_up_row = hidden[row:row + 1] @ gate_up[index].T
            gate, up = gate_up_row.chunk(2, dim=-1)
            active = torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)
            output[row] += (active @ down[index].T).squeeze(0) * weights[row, slot]
    return output


def _layer(fake, *, kind=megatron_native.ALLGATHER, local_experts=(0, 1), tokens=6):
    hidden, ids, weights = _route(torch, tokens)
    gate_up, down = _weights(torch, len(local_experts))
    layer = megatron_native.build_layer(
        kind=kind, hidden_states=hidden, gate_up_proj=gate_up, down_proj=down,
        limit=LIMIT, num_global_experts=EXPERTS, local_experts=local_experts,
        top_k=TOP_K, world_size=2)
    return layer, hidden, ids, weights, gate_up, down


# ---------------------------------------------------------------------------
# Version observation
# ---------------------------------------------------------------------------

def test_version_comes_from_package_info_and_keeps_the_vcs_suffix(megatron):
    megatron(version="0.20.0+685fb8bd")
    assert megatron_native.megatron_version() == ("0.20.0", "685fb8bd")
    assert megatron_native.version_text() == "megatron-core 0.20.0+685fb8bd"


def test_a_release_version_has_no_commit(megatron):
    megatron(legacy=True, version="0.8.0")
    assert megatron_native.megatron_version() == ("0.8.0", None)


def test_an_absent_megatron_is_reported_as_dependency_missing():
    with pytest.raises(BenchmarkUnavailable) as error:
        megatron_native.build_config(hidden_size=HIDDEN, ffn_hidden_size=FFN,
                                    num_experts=EXPERTS, top_k=TOP_K, limit=LIMIT,
                                    dtype=torch.float32, world_size=2,
                                    dispatcher_type="allgather")
    assert error.value.status == "dependency_missing"
    assert "megatron" in str(error.value)


# ---------------------------------------------------------------------------
# Dispatcher selection and call arguments
# ---------------------------------------------------------------------------

def test_020_dispatcher_is_selected_by_kind_and_receives_the_process_groups(megatron):
    fake = megatron()
    config = _config()
    allgather = megatron_native.build_dispatcher(
        megatron_native.ALLGATHER, 2, [0, 1], config)
    alltoall = megatron_native.build_dispatcher(
        megatron_native.ALLTOALL, 2, [2, 3], config)
    assert type(allgather).__name__ == "MoEAllGatherTokenDispatcher"
    assert type(alltoall).__name__ == "MoEAlltoAllTokenDispatcher"
    assert fake.recorder.inits == [("pipeline", 2, [0, 1], True),
                                   ("pipeline", 2, [2, 3], True)]
    assert megatron_native.dispatcher_family(allgather) == (
        megatron_native.DISPATCH_COMBINE, "")


def test_020_dispatcher_without_a_process_group_collection_is_unavailable(megatron):
    """0.20 dereferences ``pg_collection`` in ``__init__``; a fake without the helper
    must be reported, never silently replaced by a fake group."""
    megatron(omit=("megatron.core.transformer.moe.moe_utils",))
    config = _config()
    with pytest.raises(BenchmarkUnavailable) as error:
        megatron_native.build_dispatcher(megatron_native.ALLGATHER, 2, [0, 1], config)
    assert error.value.status == "unsupported"
    assert "get_default_pg_collection" in str(error.value)


def test_08_dispatcher_takes_no_process_group_and_uses_the_topk_pair(megatron):
    fake = megatron(legacy=True)
    config = _config()
    # 0.8 declares no `activation_func_clamp_value`, so the adapter must not pass one:
    # the field filter is what keeps the same builder working on both versions.
    assert not hasattr(config, "activation_func_clamp_value")
    dispatcher = megatron_native.build_dispatcher(
        megatron_native.ALLGATHER, 2, [0, 1], config)
    assert fake.recorder.inits == [("pair", 2, [0, 1], None)]
    assert megatron_native.dispatcher_family(dispatcher) == (
        megatron_native.PERMUTE_PAIR, megatron_native.TOPK_ARGUMENTS)


def test_the_alltoall_dispatcher_is_found_under_either_megatron_spelling(megatron):
    """Megatron spells it ``MoEAlltoAllTokenDispatcher``; the vendor demo imported the
    capitalised name. Both are accepted, so the adapter cannot be broken by the rename.
    """
    modules = megatron().modules
    real = modules["megatron.core.transformer.moe.token_dispatcher"].MoEAlltoAllTokenDispatcher
    # Drop the real name and keep only the capitalised spelling the vendored demo used.
    delattr(modules["megatron.core.transformer.moe.token_dispatcher"],
            "MoEAlltoAllTokenDispatcher")
    modules["megatron.core.transformer.moe.token_dispatcher"].MoEAllToAllTokenDispatcher = real
    dispatcher = megatron_native.build_dispatcher(
        megatron_native.ALLTOALL, 2, [0, 1], _config())
    assert type(dispatcher).__name__ == "MoEAlltoAllTokenDispatcher"


def test_020_pipeline_is_called_with_the_dense_routing_map(megatron):
    fake = megatron()
    layer, hidden, ids, weights, gate_up, down = _layer(fake)
    result = megatron_native.native_moe_forward(layer, hidden, ids, weights,
                                                megatron_native.ALLGATHER)
    assert result.shape == hidden.shape
    pipeline = [call for call in fake.recorder.calls
                if call[0] in {"dispatch_preprocess", "token_dispatch", "dispatch_postprocess",
                               "combine_preprocess", "token_combine", "combine_postprocess"}]
    assert [call[0] for call in pipeline] == [
        "dispatch_preprocess", "token_dispatch", "dispatch_postprocess",
        "combine_preprocess", "token_combine", "combine_postprocess"]
    preprocess = pipeline[0]
    assert preprocess[1] == (hidden.shape[0], 1, HIDDEN)      # 3-D tokens, as the demo
    assert preprocess[2] == (hidden.shape[0], EXPERTS)        # dense routing map
    assert preprocess[3] is torch.bool
    assert preprocess[4] == (hidden.shape[0], EXPERTS)        # dense probabilities
    postprocess = pipeline[2]
    assert len(postprocess[2]) == 2 and sum(postprocess[2]) == ids.numel()
    assert len(postprocess[3]) == 1                            # per-route probabilities


def test_08_pair_is_called_with_the_topk_weights_and_indices(megatron):
    fake = megatron(legacy=True)
    layer, hidden, ids, weights, gate_up, down = _layer(fake)
    result = megatron_native.native_moe_forward(layer, hidden, ids, weights,
                                                megatron_native.ALLGATHER)
    assert result.shape == hidden.shape
    permutation = next(call for call in fake.recorder.calls
                       if call[0] == "token_permutation")
    assert permutation[1] == (hidden.shape[0], 1, HIDDEN)
    # 0.8 takes the top-k probability/index pair, not a dense routing map.
    assert permutation[2] == (hidden.shape[0], TOP_K)
    assert permutation[3] is torch.int64
    counts = next(call for call in fake.recorder.calls
                  if call[0] == "token_permutation.result")
    assert counts[2] == [6, 6]                                 # one segment per local expert
    unpermutation = fake.recorder.calls[-1]
    assert unpermutation[0] == "token_unpermutation" and unpermutation[2] is None


def test_both_families_produce_the_reference_result(megatron):
    """The same production forward, two Megatron APIs, the same numbers."""
    for legacy in (False, True):
        fake = FakeMegatron()
        with pytest.MonkeyPatch.context() as patch:
            fake.install(patch, legacy=legacy)
            layer, hidden, ids, weights, gate_up, down = _layer(fake)
            actual = megatron_native.native_moe_forward(
                layer, hidden, ids, weights, megatron_native.ALLGATHER)
            expected = _reference_moe(hidden, ids, weights, gate_up, down, (0, 1))
            assert torch.allclose(actual, expected, atol=1e-5), (legacy, actual, expected)


# ---------------------------------------------------------------------------
# Expert backend selection
# ---------------------------------------------------------------------------

def test_grouped_backend_is_requested_first_and_used(megatron):
    fake = megatron(grouped_mode="te")
    experts = megatron_native.build_experts(_config(), 2, None)
    assert megatron_native.expert_kind(experts) == megatron_native.TE_GROUPED
    assert fake.recorder.grouped_requests == [True]


def test_megatron_may_answer_with_sequential_mlp_and_that_is_recorded(megatron):
    fake = megatron(grouped_mode="sequential")
    experts = megatron_native.build_experts(_config(), 2, None)
    assert megatron_native.expert_kind(experts) == megatron_native.SEQUENTIAL
    assert fake.recorder.grouped_requests == [True]


def test_a_refused_grouped_backend_falls_back_to_sequential_mlp(megatron):
    fake = megatron(grouped_mode="refuse")
    experts = megatron_native.build_experts(_config(), 2, None)
    assert megatron_native.expert_kind(experts) == megatron_native.SEQUENTIAL
    assert fake.recorder.grouped_requests == [True, False]


def test_no_expert_backend_at_all_is_dependency_missing(megatron):
    megatron(omit=("megatron.core.transformer.moe.experts",))
    with pytest.raises(BenchmarkUnavailable) as error:
        megatron_native.build_experts(_config(), 2, None)
    assert error.value.status == "dependency_missing"
    assert "megatron.core.transformer.moe.experts" in str(error.value)


def test_08_grouped_gemm_backend_is_preferred_over_sequential(megatron):
    fake = megatron(legacy=True, extra_te=False)
    experts = megatron_native.build_experts(_config(), 2, None)
    # No Transformer Engine in the fake, so Megatron's own spec says "no submodules"
    # and GroupedMLP (the grouped_gemm backend) is the one that gets built.
    assert megatron_native.expert_kind(experts) == megatron_native.GROUPED_GEMM
    assert fake.recorder.calls[-1][0] == "GroupedMLP.__init__"


def test_08_te_grouped_backend_is_preferred_when_the_spec_provides_it(megatron):
    fake = megatron(legacy=True, extra_te=True)
    experts = megatron_native.build_experts(_config(), 2, None)
    assert megatron_native.expert_kind(experts) == megatron_native.TE_GROUPED
    assert fake.recorder.calls[-1][0] == "TEGroupedMLP.__init__"


# ---------------------------------------------------------------------------
# Weight injection
# ---------------------------------------------------------------------------

def test_sequential_mlp_weight_map_is_cat_gate_up_and_down(megatron):
    megatron(grouped_mode="sequential")
    experts = megatron_native.build_experts(_config(), 2, None)
    gate_up, down = _weights(torch)
    mapping = megatron_native.expert_weight_map(experts, gate_up, down)
    assert sorted(mapping) == ["local_experts.0.linear_fc1.weight",
                               "local_experts.0.linear_fc2.weight",
                               "local_experts.1.linear_fc1.weight",
                               "local_experts.1.linear_fc2.weight"]
    # fc1 is the gate/up concatenation on the output axis, exactly as the reference
    # GMM-1 builds it (baselines/reference/experts.py:56).
    assert torch.equal(mapping["local_experts.0.linear_fc1.weight"],
                       torch.cat((gate_up.narrow(1, 0, FFN), gate_up.narrow(1, FFN, FFN)), 1)[0])
    assert torch.equal(mapping["local_experts.1.linear_fc2.weight"], down[1])


def test_te_grouped_mlp_weight_map_uses_the_per_gemm_names(megatron):
    megatron(grouped_mode="te")
    experts = megatron_native.build_experts(_config(), 2, None)
    gate_up, down = _weights(torch)
    mapping = megatron_native.expert_weight_map(experts, gate_up, down)
    assert sorted(mapping) == ["linear_fc1.weight0", "linear_fc1.weight1",
                               "linear_fc2.weight0", "linear_fc2.weight1"]
    assert torch.equal(mapping["linear_fc1.weight0"], gate_up[0])
    assert torch.equal(mapping["linear_fc2.weight1"], down[1])


def test_grouped_mlp_weight_map_is_transposed_and_flattened(megatron):
    megatron(legacy=True)
    experts = megatron_native.build_experts(_config(), 2, None)
    gate_up, down = _weights(torch)
    mapping = megatron_native.expert_weight_map(experts, gate_up, down)
    assert sorted(mapping) == ["weight1", "weight2"]
    weight1, weight2 = mapping["weight1"], mapping["weight2"]
    assert weight1.shape == (HIDDEN, 2 * (2 * FFN))
    assert weight2.shape == (2 * FFN, HIDDEN)
    # GroupedMLP multiplies with trans_b=False, so expert e's block is gate_up[e].T.
    for expert in range(2):
        block = weight1.narrow(1, expert * 2 * FFN, 2 * FFN)
        assert torch.allclose(block, gate_up[expert].T)
        assert torch.allclose(weight2.narrow(0, expert * FFN, FFN), down[expert].T)


def test_a_wrong_orientation_is_an_error_not_a_silent_transpose(megatron):
    megatron(grouped_mode="sequential")
    experts = megatron_native.build_experts(_config(), 2, None)
    gate_up, down = _weights(torch)
    with pytest.raises(BenchmarkUnavailable) as error:
        megatron_native.expert_weight_map(experts, down, gate_up)
    assert error.value.status == "unsupported"
    assert "cannot be injected" in str(error.value)


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("legacy", [False, True], ids=["020", "08"])
def test_gradients_reach_the_benchmark_tensors(legacy):
    fake = FakeMegatron()
    with pytest.MonkeyPatch.context() as patch:
        fake.install(patch, legacy=legacy)
        layer, hidden, ids, weights, gate_up, down = _layer(fake)
        output = megatron_native.native_moe_forward(
            layer, hidden, ids, weights, megatron_native.ALLGATHER)
        assert output.requires_grad
        gradients = torch.autograd.grad(output, (hidden, gate_up, down),
                                        torch.ones_like(output), retain_graph=True)
        for gradient, name in zip(gradients, ("hidden", "gate_up", "down")):
            assert gradient is not None, name
            assert gradient.shape == {"hidden": hidden.shape, "gate_up": gate_up.shape,
                                      "down": down.shape}[name]
            assert torch.isfinite(gradient).all(), name
        assert float(gradients[2].abs().sum()) > 0
        # The routing weights must be differentiable too: the reference differentiates
        # them (common/validation.py:73-76).
        weight_grad = torch.autograd.grad(output, (weights,), torch.ones_like(output))[0]
        assert weight_grad is not None and torch.isfinite(weight_grad).all()
        # autograd.grad must not have written .grad on the leaves.
        assert hidden.grad is None and gate_up.grad is None


def test_the_weight_gradient_is_not_the_identity(megatron):
    """A wrong orientation would still produce a finite gradient; check the value."""
    fake = megatron(grouped_mode="sequential")
    layer, hidden, ids, weights, gate_up, down = _layer(fake)
    output = megatron_native.native_moe_forward(layer, hidden, ids, weights,
                                                megatron_native.ALLGATHER)
    gate_grad = torch.autograd.grad(output, (gate_up,), torch.ones_like(output))[0]
    # d/d(gate) passes through silu, so the gate block and the up block of the same
    # expert cannot be proportional to a single scalar.
    gate_block = gate_grad[0, :FFN]
    up_block = gate_grad[0, FFN:]
    assert not torch.allclose(gate_block, up_block)
    assert float(gate_block.abs().sum()) > 0 and float(up_block.abs().sum()) > 0


# ---------------------------------------------------------------------------
# The layer keeps the benchmark's prepare() contract
# ---------------------------------------------------------------------------

def test_the_native_layer_carries_the_benchmark_contract(megatron):
    fake = megatron(grouped_mode="sequential")
    layer, hidden, ids, weights, gate_up, down = _layer(fake)
    for attribute in ("gate_up_proj", "down_proj", "limit", "num_global_experts"):
        assert hasattr(layer, attribute), attribute
    assert layer.limit == LIMIT and layer.num_global_experts == EXPERTS
    assert layer.num_local_experts == 2
    # The version and the API record travel with the layer, so a result can cite them.
    assert layer.version == ("0.20.0", "685fb8bd")
    assert "SequentialMLP" in layer.native_api
    assert "dispatch_preprocess" in layer.native_api
    assert any(note.startswith("expert_backend=megatron_") for note in layer.notes)


def test_the_backend_reports_the_native_api_and_keeps_the_work_contract(megatron):
    from operators.allgather_megatron.backend import MegatronAllGatherBackend

    megatron(grouped_mode="sequential")
    backend = MegatronAllGatherBackend(SimpleNamespace(id="allgather_megatron",
                                                       capabilities=()))
    backend.context = SimpleNamespace(torch=torch, rank=0, size=2,
                                      device=SimpleNamespace(type="cpu"))
    hidden, ids, weights = _route(torch)
    gate_up, down = _weights(torch)
    work = SimpleNamespace(hidden_states=hidden, topk_ids=ids, topk_weights=weights,
                           w_gate=gate_up[:, :FFN], w_up=gate_up[:, FFN:], w_down=down,
                           limit=LIMIT, local_experts=(0, 1),
                           route=SimpleNamespace(placement=tuple(range(EXPERTS))))
    backend.prepare(work)
    assert backend.actual_api() == backend.native_api
    assert "SequentialMLP" in backend.actual_api()
    output = backend.moe_forward(work)
    assert output.shape == hidden.shape
    assert torch.autograd.grad(output, (hidden,), torch.ones_like(output))[0] is not None


def test_non_contiguous_local_experts_are_refused(megatron):
    from operators.allgather_megatron.backend import MegatronAllGatherBackend

    megatron(grouped_mode="sequential")
    backend = MegatronAllGatherBackend(SimpleNamespace(id="allgather_megatron",
                                                       capabilities=()))
    backend.context = SimpleNamespace(torch=torch, rank=1, size=2,
                                      device=SimpleNamespace(type="cpu"))
    hidden, ids, weights = _route(torch)
    gate_up, down = _weights(torch)
    work = SimpleNamespace(hidden_states=hidden, topk_ids=ids, topk_weights=weights,
                           w_gate=gate_up[:, :FFN], w_up=gate_up[:, FFN:], w_down=down,
                           limit=LIMIT, local_experts=(0, 1),
                           route=SimpleNamespace(placement=tuple(range(EXPERTS))))
    with pytest.raises(BenchmarkUnavailable) as error:
        backend.prepare(work)
    assert error.value.status == "unsupported"
    assert "contiguous" in str(error.value)


def test_a_rank_mismatch_between_the_benchmark_and_megatron_is_refused(megatron):
    from operators.allgather_megatron.backend import MegatronAllGatherBackend

    modules = megatron(grouped_mode="sequential").modules
    modules["megatron.core.parallel_state"].get_expert_model_parallel_rank = lambda: 1
    backend = MegatronAllGatherBackend(SimpleNamespace(id="allgather_megatron",
                                                       capabilities=()))
    backend.context = SimpleNamespace(torch=torch, rank=0, size=2,
                                      device=SimpleNamespace(type="cpu"))
    hidden, ids, weights = _route(torch)
    gate_up, down = _weights(torch)
    work = SimpleNamespace(hidden_states=hidden, topk_ids=ids, topk_weights=weights,
                           w_gate=gate_up[:, :FFN], w_up=gate_up[:, FFN:], w_down=down,
                           limit=LIMIT, local_experts=(0, 1),
                           route=SimpleNamespace(placement=tuple(range(EXPERTS))))
    with pytest.raises(BenchmarkUnavailable) as error:
        backend.prepare(work)
    assert error.value.status == "environment_unavailable"
    assert "expert-parallel rank" in str(error.value)


# ---------------------------------------------------------------------------
# The adapter itself: no hand-written expert loop, no shared GMM substitute
# ---------------------------------------------------------------------------

def _adapter_tree():
    return ast.parse(ADAPTER.read_text(encoding="utf-8"))


def test_the_adapter_contains_no_hand_written_linear_layer():
    """No ``F.linear``/``nn.Linear``/``matmul`` anywhere in the measured path."""
    tree = _adapter_tree()
    forbidden = {"linear", "Linear", "matmul", "mm", "bmm", "einsum", "addmm"}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            function = node.func
            if isinstance(function, ast.Attribute):
                if function.attr in forbidden:
                    found.append((node.lineno, function.attr))
            elif isinstance(function, ast.Name) and function.id in forbidden:
                found.append((node.lineno, function.id))
        elif isinstance(node, ast.Attribute) and node.attr in {"Linear"}:
            found.append((node.lineno, node.attr))
        elif isinstance(node, ast.ImportFrom) and node.module and "torch" in node.module:
            found.extend((node.lineno, f"from {node.module}")
                         for alias in node.names if alias.name in {"linear", "Linear"})
    assert not found, f"the adapter must not compute expert math itself: {found}"


def test_the_backend_modules_contain_no_hand_written_linear_layer():
    forbidden = {"linear", "Linear", "matmul", "mm", "bmm", "einsum", "addmm"}
    for path in BACKENDS:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found = [(node.lineno, node.func.attr) for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr in forbidden]
        assert not found, f"{path.name} must delegate to Megatron's experts: {found}"


def test_the_adapter_never_substitutes_the_shared_reference_gmm():
    """The native expert module must be Megatron's, not ``baselines.reference.experts``."""
    tree = _adapter_tree()
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert not any(name.startswith("baselines") for name in imported), imported
    referenced = [node for node in ast.walk(tree)
                  if isinstance(node, ast.Attribute)
                  and node.attr in {"gmm1", "gmm2", "grouped_linear", "expert_forward"}]
    assert not referenced, [node.attr for node in referenced]
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names & {"gmm1", "gmm2", "grouped_linear", "expert_forward"}, names


def test_the_adapter_imports_megatron_only_lazily():
    """Importing the adapter must not pull Megatron or torch into the process."""
    import subprocess

    script = "\n".join([
        "import json, sys",
        f"sys.path.insert(0, {str(SCRIPTS)!r})",
        "import operators.megatron_native as module",
        "print(json.dumps(sorted(name for name in ('torch', 'megatron')",
        "                        if name in sys.modules)))",
    ])
    completed = subprocess.run([sys.executable, "-c", script], cwd=str(SCRIPTS),
                               capture_output=True, text=True, encoding="utf-8",
                               timeout=300)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().splitlines()[-1] == "[]", completed.stdout
