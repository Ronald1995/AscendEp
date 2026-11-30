"""Megatron's *own* MoE path for the ``*_megatron`` operators, read at run time.

## Why this module exists

``operators/vendor/ascendep/ep/megatron.py`` (the byte-exact upstream adapter, never
edited here) permutes tokens with a real Megatron token dispatcher and then runs the
experts as a Python loop::

    for i, chunk in enumerate(packed.split(counts.tolist())):
        g, u = F.linear(chunk, layer.gate_up_proj[i]).chunk(2, -1)
        outputs.append(F.linear(F.silu(g.clamp(max=10)) * u.clamp(-10, 10), layer.down_proj[i]))

That loop *is* the measured expert compute, so the latency of the container being
audited is the latency of a hand-written per-expert loop. This module replaces exactly
that loop with Megatron Core's own code:

* **dispatch/permutation and unpermutation** are the native token dispatcher
  (``MoEAllGatherTokenDispatcher`` / ``MoEAlltoAllTokenDispatcher``);
* **expert compute** is Megatron's own expert module: ``TEGroupedMLP`` (Transformer
  Engine grouped GEMM) or ``GroupedMLP`` (``grouped_gemm``) when that backend is
  importable, otherwise Megatron's non-grouped ``SequentialMLP`` -- still Megatron's
  code, never a loop written here;
* **the benchmark's weights** are injected as that module's parameters through
  ``torch.func.functional_call``, so ``torch.autograd.grad(output, (x, w_gate, w_up,
  w_down))`` differentiates the same tensors the reference implementation uses and no
  weight is copied per expert.

## Version adaptivity (this is the whole difficulty)

The pinned Megatron Core releases do **not** share a dispatcher API: the current pins
are ``core_v0.12.1`` (the MindSpeed pairing) and ``core_v0.20.0`` (the pure-Megatron
pairing), and the adapter additionally keeps the pre-0.12 permutation-pair path for
forks that still expose it.

``core_r0.8.0`` (legacy permutation pair; historical reference, not a current pin,
commit ``baf94af3c667248865f23df73b9fb8e2395e6fd0``)
    ``MoEAllGatherTokenDispatcher.__init__(self, num_local_experts: int,
    local_expert_indices: List[int], config: TransformerConfig)``
    (``megatron/core/transformer/moe/token_dispatcher.py:67``) and
    ``token_permutation(self, hidden_states, max_prob, max_ind)`` returning a **2-tuple**
    ``(permuted_local_hidden_states, tokens_per_expert)``
    (``token_dispatcher.py:93``, return at ``:182``);
    ``token_unpermutation(self, hidden_states, bias=None)`` returning
    ``(output_total, output_bias_total)`` (``token_dispatcher.py:187``, return at
    ``:293``) and applying the routing probabilities *itself* (``:215``, ``:283``).
    ``MoEAlltoAllTokenDispatcher`` mirrors it: ``__init__`` at ``:301``,
    ``token_permutation`` at ``:444``, ``token_unpermutation`` at ``:524``.
    The experts are ``GroupedMLP(num_local_experts, config)``
    (``experts.py:42``), ``TEGroupedMLP(num_local_experts, config, submodules)``
    (``experts.py:351``) and ``SequentialMLP(num_local_experts, config, submodules)``
    (``experts.py:494``); all three take ``(permuted_local_hidden_states,
    tokens_per_expert)`` and return ``(output, output_bias)``.

``core_v0.20.0`` (commit ``685fb8bd970185e9ac3283fe32a5d6667bf4b268``)
    ``token_permutation``/``token_unpermutation`` **no longer exist**. The dispatcher
    exposes a six-step pipeline instead: ``dispatch_preprocess(hidden_states,
    routing_map, probs)`` (``token_dispatcher.py:277``), ``token_dispatch``
    (``:287``), ``dispatch_postprocess`` (``:311``, returns
    ``(permuted_local_hidden_states, tokens_per_expert, local_probs)`` at ``:341``),
    ``combine_preprocess`` (``:343``), ``token_combine`` (``:361``),
    ``combine_postprocess`` (``:376``). Both dispatcher ``__init__``\\ s gained a
    ``pg_collection: Optional[ProcessGroupCollection]`` parameter
    (``:245`` for allgather, ``:398`` for alltoall) that is dereferenced
    unconditionally (``:90``), so it must be supplied -- ``moe_utils.
    get_default_pg_collection()`` (``moe_utils.py:1566``) is the canonical builder
    from ``parallel_state``. ``GroupedMLP`` was **removed**; the expert classes are
    ``TEGroupedMLP`` (``experts.py:240``) and ``SequentialMLP`` (``experts.py:1656``),
    and both take ``(hidden, tokens_per_expert, permuted_probs)`` -- the routing
    probability is applied *inside* the experts (``experts.py:1727``,
    ``moe_utils.py:619``), not by the unpermutation.

So the family is detected from the object, never assumed from a version string:
``token_permutation`` present -> legacy pair (and the *argument* convention is read
from its signature: 0.8 takes the top-k ``(max_prob, max_ind)`` pair, the interim
0.9-0.13 shape -- which includes the pinned ``core_v0.12.1`` -- takes the dense
``(probs, routing_map)``), absent -> the 0.20 pipeline.
The tuple arity of the permutation result is likewise taken from the returned object
(2 for 0.8, 3 afterwards). Expert probability weighting follows the *expert module*:
a 3-argument ``forward`` receives the permuted probabilities, a 2-argument one does
not, and the caller scales the output exactly as the vendored demo did.

## Import policy

Nothing here imports ``torch`` or ``megatron`` at import time: every native import
happens inside a function and reports ``BenchmarkUnavailable`` with the precise
missing module. The module is therefore importable on a CPU host with no Megatron
installed, which is what ``tests/test_megatron_native.py`` exercises with fake
``megatron`` modules registered in ``sys.modules``.
"""
from dataclasses import dataclass, field, fields, is_dataclass
from importlib import import_module
import inspect
import re

from common.backend import BenchmarkUnavailable
from operators.ascendep import AscendEPBackend

#: Dotted module names, kept as constants so a test can install a fake under exactly
#: the name the adapter resolves and so a future rename is a one-line change.
DISPATCHER_MODULE = "megatron.core.transformer.moe.token_dispatcher"
EXPERTS_MODULE = "megatron.core.transformer.moe.experts"
MOE_UTILS_MODULE = "megatron.core.transformer.moe.moe_utils"
MLP_MODULE = "megatron.core.transformer.mlp"
SPEC_PROVIDER_MODULE = "megatron.core.models.backends"
GPT_LAYER_SPECS_MODULE = "megatron.core.models.gpt.gpt_layer_specs"
PARALLEL_STATE_MODULE = "megatron.core.parallel_state"
TRANSFORMER_CONFIG_MODULE = "megatron.core.transformer.transformer_config"
PACKAGE_INFO_MODULE = "megatron.core.package_info"
TE_MODULE = "megatron.core.extensions.transformer_engine"

#: ``kind`` selects the dispatcher: the two names are the operator ids' suffixes.
ALLGATHER = "allgather"
ALLTOALL = "alltoall"
#: Candidate class names per kind, in resolution order. Megatron spells the AllToAll
#: dispatcher ``MoEAlltoAllTokenDispatcher`` -- lowercase "allto" -- in both pinned
#: revisions (``core_r0.8.0`` token_dispatcher.py:296, ``core_v0.20.0`` :381), while
#: the vendored upstream demo imports the capitalised ``MoEAllToAllTokenDispatcher``
#: (``operators/vendor/ascendep/ep/alltoall_megatron/demo.py:2``) and would fail on
#: either. Both spellings are accepted here so a fork that fixes one of them still
#: resolves, and the resolved name is reported instead of assumed.
DISPATCHER_CLASSES = {
    ALLGATHER: ("MoEAllGatherTokenDispatcher",),
    ALLTOALL: ("MoEAlltoAllTokenDispatcher", "MoEAllToAllTokenDispatcher"),
}

#: How the dispatcher is driven. ``permute_pair`` is the pre-0.20
#: ``token_permutation``/``token_unpermutation`` pair; ``dispatch_combine`` is the
#: 0.20 six-step pipeline.
PERMUTE_PAIR = "permute_pair"
DISPATCH_COMBINE = "dispatch_combine"

#: How the routing argument reaches ``token_permutation``.
TOPK_ARGUMENTS = "topk_weights_and_ids"
ROUTING_MAP_ARGUMENT = "dense_probs_and_routing_map"

#: Expert backends, most native first. Recorded in the result so a latency can never
#: be read as "grouped GEMM" when the run actually used the non-grouped module.
TE_GROUPED = "megatron_te_grouped_mlp"
GROUPED_GEMM = "megatron_grouped_mlp"
SEQUENTIAL = "megatron_sequential_mlp"


# ---------------------------------------------------------------------------
# Lazy imports with an honest failure
# ---------------------------------------------------------------------------

def _optional(name):
    """Import ``name`` or return ``None`` when it is not installed.

    Only ``ImportError`` is swallowed: a module that exists but fails to initialise
    (a broken CUDA build, a missing shared object) must surface, not be mistaken for
    "Megatron is not installed".
    """
    try:
        return import_module(name)
    except ImportError:
        return None


def _require(name, purpose):
    """Import ``name``, naming the real blocker when that is impossible."""
    try:
        return import_module(name)
    except ImportError as exc:
        missing = getattr(exc, "name", None) or ""
        raise BenchmarkUnavailable(
            "dependency_missing",
            f"{purpose} needs {name}, which is not importable "
            f"(missing module: {missing or exc!r}): {exc}") from exc


def _torch():
    """PyTorch, imported lazily so this module stays importable without native libs."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - the suite cannot run without torch
        raise BenchmarkUnavailable(
            "dependency_missing", f"the Megatron native path needs PyTorch: {exc}") from exc
    return torch


def _signature(callable_object):
    """``inspect.signature`` of a class, function or ``functools.partial``, or None."""
    try:
        return inspect.signature(callable_object)
    except (TypeError, ValueError):  # pragma: no cover - builtins without signature
        return None


def _accepts(callable_object, *names):
    """True when ``callable_object`` accepts all of ``names`` (keyword-capable)."""
    signature = _signature(callable_object)
    if signature is None:
        return False
    parameters = signature.parameters
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD
           for parameter in parameters.values()):
        return True
    return all(name in parameters for name in names)


def _accepted_kwargs(callable_object, values):
    """``values`` restricted to the keyword arguments ``callable_object`` declares."""
    signature = _signature(callable_object)
    if signature is None:
        return {}
    parameters = signature.parameters
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD
           for parameter in parameters.values()):
        return dict(values)
    return {name: value for name, value in values.items() if name in parameters}


def _positional_arity(callable_object):
    """Number of required positional parameters of a callable (``forward``)."""
    signature = _signature(callable_object)
    if signature is None:
        return None
    return sum(1 for parameter in signature.parameters.values()
               if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                     inspect.Parameter.POSITIONAL_OR_KEYWORD)
               and parameter.default is inspect.Parameter.empty)


# ---------------------------------------------------------------------------
# Version observation
# ---------------------------------------------------------------------------

#: Distribution names a Megatron Core wheel can be installed under.
DISTRIBUTIONS = ("megatron-core", "megatron_core", "megatron")


def megatron_version():
    """``(version, source commit)`` of the Megatron Core this process imports.

    ``megatron.core.package_info`` is authoritative because it is the module the
    importable code carries; a wheel installed from a git checkout appends
    ``+<short sha>`` to ``__version__`` (``megatron/core/package_info.py:29-45`` at
    ``core_v0.20.0``), which is where the commit comes from when it is present.
    ``importlib.metadata`` is the fallback for an install that ships only
    ``dist-info``. Both values are reported; neither is guessed.
    """
    version = commit = None
    info = _optional(PACKAGE_INFO_MODULE)
    if info is not None:
        declared = getattr(info, "__version__", None)
        if isinstance(declared, str) and declared:
            version, _, suffix = declared.partition("+")
            commit = suffix or None
        else:  # pragma: no cover - only an unusual package_info layout
            parts = [getattr(info, key, None) for key in ("MAJOR", "MINOR", "PATCH")]
            if all(isinstance(part, int) for part in parts):
                version = ".".join(str(part) for part in parts)
    if not version:
        version, commit = _dist_version()
    return version, commit


def _dist_version():
    """``(version, None)`` from the installed distribution metadata, or ``(None, None)``."""
    try:
        from importlib.metadata import PackageNotFoundError, version as distribution_version
    except ImportError:  # pragma: no cover - Python < 3.8
        return None, None
    for name in DISTRIBUTIONS:
        try:
            return distribution_version(name), None
        except PackageNotFoundError:
            continue
        except Exception:  # pragma: no cover - a corrupt dist-info must not crash a run
            continue
    return None, None


def version_text():
    """Human readable version for a result observation, never a guessed number."""
    version, commit = megatron_version()
    if version is None:
        return "megatron-core (version undiscoverable)"
    return f"megatron-core {version}" + (f"+{commit}" if commit else "")


# ---------------------------------------------------------------------------
# Model-parallel state and process groups
# ---------------------------------------------------------------------------

def ensure_model_parallel(world_size):
    """Initialise ``megatron.core.parallel_state`` when it is not initialised yet.

    ``expert_model_parallel_size=world`` and ``tensor_model_parallel_size=1`` is the
    layout the vendored demo assumed (``ep/megatron.py:10-11``): the benchmark's EP
    group is the whole world. An already-initialised state is never re-initialised --
    that would destroy unrelated groups -- and its layout is accepted as-is.
    """
    torch = _torch()
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        raise BenchmarkUnavailable(
            "environment_unavailable",
            "Megatron's token dispatcher performs collective communication, so the "
            "process group must be initialised before the adapter prepares a layer")
    parallel = _require(PARALLEL_STATE_MODULE, "the Megatron token dispatcher")
    is_initialized = getattr(parallel, "model_parallel_is_initialized", None)
    if is_initialized is None:  # pragma: no cover - every Megatron Core has it
        raise BenchmarkUnavailable(
            "unsupported",
            f"{PARALLEL_STATE_MODULE} has no model_parallel_is_initialized(), so the "
            "adapter cannot tell whether it may initialise the model-parallel state")
    if is_initialized():
        return parallel
    initialize = getattr(parallel, "initialize_model_parallel", None)
    if initialize is None:  # pragma: no cover - every Megatron Core has it
        raise BenchmarkUnavailable(
            "unsupported", f"{PARALLEL_STATE_MODULE} has no initialize_model_parallel()")
    layout = dict(tensor_model_parallel_size=1, expert_model_parallel_size=int(world_size))
    initialize(**_accepted_kwargs(initialize, layout))
    return parallel


def expert_model_parallel_rank():
    """This process's expert-parallel rank according to Megatron, or ``None``.

    The adapter's own layer must be built for the expert indices Megatron thinks this
    rank owns; a mismatch means the benchmark's placement and Megatron's parallel
    state disagree, which no amount of correct expert math would fix.
    """
    parallel = _optional(PARALLEL_STATE_MODULE)
    getter = getattr(parallel, "get_expert_model_parallel_rank", None) if parallel else None
    if getter is None:
        return None
    try:
        return getter()
    except AssertionError:
        # Megatron's model-parallel state exists but carries no expert group yet.
        # prepare() runs this check before build_layer() initialises the state, so
        # "not initialised" must read as "no opinion", not as a crash.
        return None


def default_pg_collection():
    """Megatron's own ``ProcessGroupCollection`` for the current model-parallel state.

    Returns ``None`` on a Megatron Core that has no such concept (0.8): the
    dispatchers there take no ``pg_collection`` and read ``parallel_state`` directly.
    """
    utils = _optional(MOE_UTILS_MODULE)
    if utils is None:
        return None
    builder = getattr(utils, "get_default_pg_collection", None)
    if builder is None:
        return None
    try:
        return builder()
    except (AttributeError, AssertionError, KeyError, RuntimeError) as exc:
        raise BenchmarkUnavailable(
            "environment_unavailable",
            f"megatron.core.transformer.moe.moe_utils.get_default_pg_collection() "
            f"cannot describe the current model-parallel state: {exc}") from exc


# ---------------------------------------------------------------------------
# TransformerConfig
# ---------------------------------------------------------------------------

def build_config(*, hidden_size, ffn_hidden_size, num_experts, top_k, limit, dtype,
                 world_size, dispatcher_type, num_layers=1):
    """A ``TransformerConfig`` describing exactly the benchmark's MoE layer.

    Only fields the installed ``TransformerConfig`` actually declares are passed, so
    the same builder works on 0.8 (no ``activation_func_clamp_value``,
    ``moe_ffn_hidden_size``) and on 0.20 (both present, and the clamp is what makes
    Megatron's SwiGLU match the reference's ``silu(g.clamp(max=limit)) *
    u.clamp(-limit, limit)`` -- ``megatron/core/transformer/mlp.py:340-349`` at
    ``core_v0.20.0``).

    ``use_cpu_initialization``/``perform_initialization=False`` are deliberate: the
    parameters are replaced by the benchmark's tensors through ``functional_call``, so
    the module must allocate them without a device RNG or a ``torch.cuda`` call. That
    is also what lets the same builder run on a CPU host.
    """
    torch = _torch()
    module = _require(TRANSFORMER_CONFIG_MODULE, "Megatron's expert module")
    config_class = getattr(module, "TransformerConfig", None)
    if config_class is None:  # pragma: no cover - every Megatron Core has it
        raise BenchmarkUnavailable(
            "dependency_missing", f"{TRANSFORMER_CONFIG_MODULE} has no TransformerConfig")
    values = {
        "num_layers": num_layers,
        "hidden_size": int(hidden_size),
        "ffn_hidden_size": int(ffn_hidden_size),
        "moe_ffn_hidden_size": int(ffn_hidden_size),
        "num_attention_heads": 1,
        "num_moe_experts": int(num_experts),
        "moe_router_topk": int(top_k),
        "expert_model_parallel_size": int(world_size),
        "tensor_model_parallel_size": 1,
        "add_bias_linear": False,
        "gated_linear_unit": True,
        "activation_func": torch.nn.functional.silu,
        "moe_grouped_gemm": True,
        "moe_token_dispatcher_type": dispatcher_type,
        "moe_permute_fusion": False,
        "moe_pad_expert_input_to_capacity": False,
        "moe_apply_probs_on_input": False,
        "moe_aux_loss_coeff": 0,
        "use_cpu_initialization": True,
        "perform_initialization": False,
        "params_dtype": dtype,
        "bf16": dtype == torch.bfloat16,
        "fp16": dtype == torch.float16,
        "activation_func_clamp_value": float(limit) if limit else None,
    }
    supported = _config_fields(config_class)
    if supported is not None:
        values = {name: value for name, value in values.items() if name in supported}
    else:  # pragma: no cover - a non-dataclass config
        values = _accepted_kwargs(config_class, values)
    try:
        return config_class(**values)
    except (AssertionError, TypeError, ValueError) as exc:
        raise BenchmarkUnavailable(
            "unsupported",
            f"cannot build a TransformerConfig for the benchmark's MoE layer on this "
            f"Megatron Core: {exc}") from exc


def _config_fields(config_class):
    """Declared field names of a dataclass-style ``TransformerConfig``, or ``None``."""
    if is_dataclass(config_class):
        return {item.name for item in fields(config_class)}
    signature = _signature(config_class)
    if signature is None:  # pragma: no cover - defensive
        return None
    return set(signature.parameters)


# ---------------------------------------------------------------------------
# Token dispatcher
# ---------------------------------------------------------------------------

def build_dispatcher(kind, local_expert_count, local_expert_indices, config):
    """A real Megatron token dispatcher, adapted to the installed constructor.

    0.8 takes ``(num_local_experts, local_expert_indices, config)``
    (``token_dispatcher.py:67``/``:301``); 0.20 adds ``pg_collection``
    (``token_dispatcher.py:245``/``:398``) and dereferences it immediately, so it is
    built from ``parallel_state`` through Megatron's own helper.
    """
    if kind not in DISPATCHER_CLASSES:
        raise ValueError(f"unknown token dispatcher kind {kind!r}")
    module = _require(DISPATCHER_MODULE,
                      f"the Megatron {kind} token dispatcher")
    candidates = DISPATCHER_CLASSES[kind]
    dispatcher_class = None
    for name in candidates:
        dispatcher_class = getattr(module, name, None)
        if dispatcher_class is not None:
            class_name = name
            break
    if dispatcher_class is None:
        raise BenchmarkUnavailable(
            "dependency_missing",
            f"{DISPATCHER_MODULE} in the installed Megatron Core provides none of "
            f"{', '.join(candidates)}; the native {kind} path cannot be measured "
            f"without one of them")
    indices = [int(index) for index in local_expert_indices]
    arguments = {}
    if _accepts(dispatcher_class, "pg_collection"):
        groups = default_pg_collection()
        if groups is None:
            raise BenchmarkUnavailable(
                "unsupported",
                f"{class_name} requires a ProcessGroupCollection, but this Megatron "
                f"Core has no {MOE_UTILS_MODULE}.get_default_pg_collection()")
        arguments["pg_collection"] = groups
    try:
        return dispatcher_class(int(local_expert_count), indices, config, **arguments)
    except TypeError as exc:
        raise BenchmarkUnavailable(
            "unsupported",
            f"cannot construct {class_name} with this Megatron Core's signature "
            f"{_signature(dispatcher_class)}: {exc}") from exc
    except (AssertionError, RuntimeError) as exc:
        # The 0.20 alltoall dispatcher, for instance, creates a CUDA stream in its
        # constructor (token_dispatcher.py:477-478 at core_v0.20.0), so it needs a
        # device even before the first token moves.
        raise BenchmarkUnavailable(
            "environment_unavailable",
            f"constructing {class_name} failed in this environment: {exc}") from exc


def dispatcher_family(dispatcher):
    """``(family, routing_argument)`` read off the dispatcher instance."""
    if hasattr(dispatcher, "token_permutation"):
        signature = _signature(dispatcher.token_permutation)
        names = set(signature.parameters) if signature is not None else set()
        # 0.8 names the routing argument `max_ind` and takes the top-k pair
        # (token_dispatcher.py:93); 0.9-0.13 renamed it to a dense routing map.
        legacy_topk = "max_ind" in names or "max_prob" in names
        return PERMUTE_PAIR, (TOPK_ARGUMENTS if legacy_topk else ROUTING_MAP_ARGUMENT)
    pipeline = ("dispatch_preprocess", "token_dispatch", "dispatch_postprocess",
                "combine_preprocess", "token_combine", "combine_postprocess")
    absent = [name for name in pipeline if not hasattr(dispatcher, name)]
    if absent:
        raise BenchmarkUnavailable(
            "unsupported",
            f"{type(dispatcher).__name__} has neither token_permutation nor the "
            f"0.20 dispatch/combine pipeline (missing: {', '.join(absent)})")
    return DISPATCH_COMBINE, ""


def dispatcher_api(dispatcher):
    """The dispatcher method names this run actually calls."""
    family, _ = dispatcher_family(dispatcher)
    name = type(dispatcher).__name__
    if family == DISPATCH_COMBINE:
        return (f"{name}.dispatch_preprocess/token_dispatch/dispatch_postprocess then "
                f"{name}.combine_preprocess/token_combine/combine_postprocess")
    return f"{name}.token_permutation/token_unpermutation"


# ---------------------------------------------------------------------------
# Experts
# ---------------------------------------------------------------------------

def build_experts(config, num_local_experts, pg_collection=None):
    """A real Megatron expert module, grouped GEMM preferred.

    Selection order, mirroring what Megatron's own ``MoELayer`` does on each version:

    1. the grouped-GEMM expert backend (``TEGroupedMLP`` when Transformer Engine's
       grouped GEMM is importable -- 0.20 ``moe_module_specs.py:74`` ->
       ``TESpecProvider.grouped_mlp_modules`` at
       ``transformer_engine_spec_provider.py:95``; ``GroupedMLP`` when the
       ``grouped_gemm`` package is importable -- 0.8 ``moe_layer.py:73-77``);
    2. otherwise Megatron's own non-grouped ``SequentialMLP``, built through the same
       spec-provider path (``LocalSpecProvider.grouped_mlp_modules`` at
       ``models/backends.py:221`` on 0.20, ``_get_mlp_module_spec`` at
       ``gpt_layer_specs.py:111`` on 0.8);
    3. otherwise ``BenchmarkUnavailable("dependency_missing", ...)`` naming both
       failures.

    There is deliberately no third implementation: this adapter never falls back to a
    hand-written per-expert ``F.linear`` loop, and never substitutes the shared
    ``baselines.reference.experts`` grouped matmul for Megatron's expert module.
    """
    if pg_collection is None:
        pg_collection = default_pg_collection()
    failures = []
    for grouped in (True, False):
        try:
            module = _construct_experts(config, int(num_local_experts), pg_collection, grouped)
        except BenchmarkUnavailable as exc:
            failures.append(f"{'grouped' if grouped else 'sequential'}: {exc}")
            continue
        except (AssertionError, AttributeError, ImportError, RuntimeError, TypeError,
                ValueError) as exc:
            failures.append(f"{'grouped' if grouped else 'sequential'}: "
                            f"{type(exc).__name__}: {exc}")
            continue
        return module
    raise BenchmarkUnavailable(
        "dependency_missing",
        "no Megatron expert backend could be built from the installed Megatron Core; "
        "the native path needs TEGroupedMLP/GroupedMLP or at least SequentialMLP "
        f"({'; '.join(failures)})")


def _construct_experts(config, num_local_experts, pg_collection, grouped):
    """One attempt at building the expert module; ``grouped`` picks the backend."""
    experts_module = _require(EXPERTS_MODULE, "Megatron's expert module")
    provider_module = _optional(SPEC_PROVIDER_MODULE)
    builder_factory = getattr(provider_module, "get_backend", None) if provider_module else None
    if builder_factory is not None:
        return _experts_from_spec_provider(builder_factory, experts_module, config,
                                           num_local_experts, pg_collection, grouped)
    return _experts_legacy(experts_module, config, num_local_experts, grouped)


def _experts_from_spec_provider(get_backend, experts_module, config, num_local_experts,
                                pg_collection, grouped):
    """0.20 path: Megatron's own backend provider chooses the expert module."""
    provider = get_backend("transformer_engine")
    build = provider.grouped_mlp_modules(bool(grouped))
    arguments = {}
    if _accepts(build, "pg_collection"):
        if pg_collection is None:
            raise BenchmarkUnavailable(
                "environment_unavailable",
                "the expert module needs a ProcessGroupCollection, which this "
                "model-parallel state cannot provide")
        arguments["pg_collection"] = pg_collection
    # Megatron itself decides: without Transformer Engine's grouped GEMM the provider
    # returns SequentialMLP even when grouped GEMM was requested. That is a real,
    # recorded outcome (see `expert_kind`) rather than a failure to retry.
    return build(int(num_local_experts), config, **arguments)


def _experts_legacy(experts_module, config, num_local_experts, grouped):
    """0.8 path: replicate ``MoELayer.__init__`` (``moe_layer.py:73-80``) exactly."""
    submodules = _legacy_submodules(num_local_experts, grouped)
    mlp_submodules = _optional(MLP_MODULE)
    mlp_type = getattr(mlp_submodules, "MLPSubmodules", None) if mlp_submodules else None
    if grouped and mlp_type is not None and isinstance(submodules, mlp_type):
        te_grouped = getattr(experts_module, "TEGroupedMLP", None)
        if te_grouped is None:
            raise BenchmarkUnavailable(
                "dependency_missing", f"{EXPERTS_MODULE} has no TEGroupedMLP")
        return te_grouped(int(num_local_experts), config, submodules)
    if grouped:
        grouped_mlp = getattr(experts_module, "GroupedMLP", None)
        if grouped_mlp is None:
            raise BenchmarkUnavailable(
                "dependency_missing",
                f"{EXPERTS_MODULE} in this Megatron Core has no GroupedMLP")
        return grouped_mlp(int(num_local_experts), config)
    sequential = getattr(experts_module, "SequentialMLP", None)
    if sequential is None:
        raise BenchmarkUnavailable(
            "dependency_missing", f"{EXPERTS_MODULE} has no SequentialMLP")
    if submodules is None:
        raise BenchmarkUnavailable(
            "dependency_missing",
            f"cannot assemble the MLP submodules SequentialMLP needs "
            f"({GPT_LAYER_SPECS_MODULE} and {MLP_MODULE} are both unavailable)")
    return sequential(int(num_local_experts), config, submodules)


def _legacy_submodules(num_local_experts, grouped):
    """The ``MLPSubmodules`` Megatron's own layer specs would use for the experts."""
    specs = _optional(GPT_LAYER_SPECS_MODULE)
    if specs is not None:
        for name in ("_get_mlp_module_spec", "get_mlp_module_spec"):
            helper = getattr(specs, name, None)
            if helper is None:
                continue
            values = dict(use_te=_te_available(), num_experts=int(num_local_experts),
                          moe_grouped_gemm=bool(grouped))
            spec = helper(**_accepted_kwargs(helper, values))
            submodules = getattr(spec, "submodules", None)
            # A layer spec's ``submodules`` may be the MoE container (experts /
            # shared_experts) rather than the MLP container SequentialMLP expects;
            # MoESubmodules has no linear_fc1, so passing it raised
            # "'MoESubmodules' object has no attribute 'linear_fc1'".
            if _is_mlp_submodules(submodules):
                return submodules
    return _default_submodules()


def _is_mlp_submodules(value):
    """True for the container Megatron's MLP/SequentialMLP constructors accept."""
    return value is not None and hasattr(value, "linear_fc1") and hasattr(value, "linear_fc2")


def _default_submodules():
    """Fallback ``MLPSubmodules`` for a Megatron Core without ``gpt_layer_specs``."""
    mlp = _optional(MLP_MODULE)
    if mlp is None:
        return None
    submodules_type = getattr(mlp, "MLPSubmodules", None)
    if submodules_type is None:
        return None
    if _te_available():
        te = _optional(TE_MODULE)
        linear_fc1 = getattr(te, "TEColumnParallelLinear", None)
        linear_fc2 = getattr(te, "TERowParallelLinear", None)
    else:
        layers = _optional("megatron.core.tensor_parallel.layers")
        linear_fc1 = getattr(layers, "ColumnParallelLinear", None) if layers else None
        linear_fc2 = getattr(layers, "RowParallelLinear", None) if layers else None
    if linear_fc1 is None or linear_fc2 is None:
        return None
    return submodules_type(linear_fc1=linear_fc1, linear_fc2=linear_fc2)


def _te_available():
    """True when Megatron's Transformer Engine extension imported a real TE."""
    te = _optional(TE_MODULE)
    return bool(getattr(te, "HAVE_TE", False)) if te is not None else False


def expert_kind(module):
    """Which Megatron expert backend this module is, from its own class name."""
    name = type(module).__name__
    if name.startswith("TEGroupedMLP"):
        return TE_GROUPED
    if name.startswith("GroupedMLP"):
        return GROUPED_GEMM
    if name.startswith("SequentialMLP"):
        return SEQUENTIAL
    return f"megatron_{name.lower()}"


def expert_api(module):
    """Dotted class name of the expert module this run actually executes."""
    return f"{type(module).__module__}.{type(module).__name__}"


def expert_takes_probs(module):
    """True when the expert module applies the routing probabilities itself.

    Megatron 0.20 experts take ``(hidden, tokens_per_expert, permuted_probs)``
    (``experts.py:931``, ``experts.py:1707``); 0.8 experts take two arguments and the
    probability is applied by the dispatcher/caller. The arity is read from the bound
    ``module.forward`` (so ``self`` is not counted), not from a version number.
    """
    arity = _positional_arity(module.forward)
    if arity is None:  # pragma: no cover - a C-implemented forward
        return False
    return arity >= 3


# ---------------------------------------------------------------------------
# Weight injection
# ---------------------------------------------------------------------------

#: Parameter-name patterns of the expert weights, per Megatron implementation.
_STACKED = {"weight1": "fc1", "weight2": "fc2"}
_INDEXED = re.compile(r"weight(\d+)$")
_LOCAL_EXPERT = re.compile(r"local_experts\.(\d+)\.")


def expert_weight_map(module, gate_up_proj, down_proj):
    """``{parameter name: tensor}`` mapping the benchmark weights onto the module.

    The orientation is the module's, not the benchmark's: ``gate_up_proj`` is
    ``[num_local_experts, 2*ffn, hidden]`` and ``down_proj`` is
    ``[num_local_experts, hidden, ffn]`` (``common/workload.py:39-41``), while Megatron
    stores either the same ``[out, in]`` orientation (``SequentialMLP``'s
    ``linear_fc1.weight``/``linear_fc2.weight``, ``TEGroupedMLP``'s
    ``linear_fc1.weight{i}``) or the transposed ``[in, out]`` one flattened over
    experts (``GroupedMLP``'s ``weight1``/``weight2`` with ``trans_b=False`` at
    ``experts.py:169-178``). Every produced tensor is checked against the parameter's
    own shape, so a wrong orientation is an error instead of a silent transpose.
    """
    params = dict(module.named_parameters())
    mapping = {}
    for name, parameter in params.items():
        role = _weight_role(name)
        if role is None:
            continue
        tensor = _weight_tensor(role, name, gate_up_proj, down_proj, len(params))
        expected = tuple(parameter.shape)
        if tuple(tensor.shape) != expected:
            raise BenchmarkUnavailable(
                "unsupported",
                f"the benchmark weights cannot be injected into {expert_api(module)}: "
                f"parameter {name} has shape {expected} but the adapter produced "
                f"{tuple(tensor.shape)} from gate_up_proj {tuple(gate_up_proj.shape)} "
                f"and down_proj {tuple(down_proj.shape)}")
        mapping[name] = tensor
    if not mapping:
        raise BenchmarkUnavailable(
            "unsupported",
            f"{expert_api(module)} exposes no expert weight parameters "
            f"({', '.join(params) or 'no parameters at all'})")
    return mapping


def _weight_role(name):
    """``"fc1"``/``"fc2"`` for an expert weight parameter, otherwise ``None``.

    ``GroupedMLP`` names its two projections as the module's own attributes
    (``weight1``/``weight2``), while ``TEGroupedMLP`` names one parameter per expert
    *below* a projection (``linear_fc1.weight0``). The dotted-path depth therefore
    decides between the two, which matters because ``weight1`` is a legal TE parameter
    name too.
    """
    last = name.rsplit(".", 1)[-1]
    if "." not in name and last in _STACKED:
        return _STACKED[last]
    if "linear_fc1" in name and (last == "weight" or _INDEXED.search(last)):
        return "fc1"
    if "linear_fc2" in name and (last == "weight" or _INDEXED.search(last)):
        return "fc2"
    return None


def _weight_tensor(role, name, gate_up_proj, down_proj, parameter_count):
    """The tensor for one expert weight parameter, in that parameter's layout."""
    experts = int(gate_up_proj.shape[0])
    last = name.rsplit(".", 1)[-1]
    x = gate_up_proj if role == "fc1" else down_proj
    if "." not in name and last in _STACKED:
        # GroupedMLP: one [in, out] matrix per projection, experts concatenated.
        return _stack_grouped_mlp(x, role)
    indexed = _INDEXED.search(last)
    if indexed is not None and "local_experts" not in name:
        # TEGroupedMLP: linear_fc1.weight{i} / linear_fc2.weight{i}, [out, in].
        return x[int(indexed.group(1))]
    local = _LOCAL_EXPERT.search(name)
    if local is not None:
        # SequentialMLP: local_experts.{i}.linear_fc{1,2}.weight, [out, in].
        return x[int(local.group(1))]
    if experts == 1:
        return x[0]
    if parameter_count <= 1:  # pragma: no cover - a single fused expert matrix
        return x.reshape(-1, x.shape[-1])
    raise BenchmarkUnavailable(
        "unsupported",
        f"cannot tell which expert {name} belongs to in this Megatron expert module")


def _stack_grouped_mlp(weights, role):
    """Flatten per-expert ``[out, in]`` weights into GroupedMLP's ``trans_b=False`` layout."""
    experts, rows, columns = weights.shape
    if role == "fc1":
        # [E, 2*ffn, hidden] -> [hidden, E*2*ffn]
        return weights.transpose(1, 2).permute(1, 0, 2).reshape(columns, experts * rows)
    # [E, hidden, ffn] -> [E*ffn, hidden]
    return weights.transpose(1, 2).reshape(experts * columns, rows)


# ---------------------------------------------------------------------------
# The layer and the forward
# ---------------------------------------------------------------------------

@dataclass
class NativeLayer:
    """What ``native_moe_forward`` needs: the benchmark tensors plus the native modules.

    ``gate_up_proj``/``down_proj`` are the benchmark's per-expert weights (the same
    names the vendored demo used, ``operators/ascendep.py:202-219``), ``limit`` is the
    SwiGLU clamp, ``num_global_experts`` the routing width.
    """

    kind: str
    gate_up_proj: object
    down_proj: object
    limit: float
    num_global_experts: int
    num_local_experts: int
    local_expert_indices: tuple = ()
    config: object = None
    dispatcher: object = None
    experts: object = None
    hidden_size: int = 0
    ffn_hidden_size: int = 0
    top_k: int = 0
    version: tuple = ()
    native_api: str = ""
    notes: tuple = field(default_factory=tuple)

    def replace_weights(self, gate_up_proj, down_proj):
        """Repack the per-expert weights so the autograd graph stays live per call."""
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj


def build_layer(*, kind, hidden_states, gate_up_proj, down_proj, limit, num_global_experts,
                local_experts, top_k, world_size, dispatcher_type=None):
    """Build the native dispatcher + expert module for one benchmark work object."""
    local_experts = tuple(int(expert) for expert in local_experts)
    if not local_experts:
        raise BenchmarkUnavailable(
            "unsupported", "this rank owns no expert, so there is nothing to measure")
    hidden_size = int(gate_up_proj.shape[-1])
    ffn_hidden_size = int(gate_up_proj.shape[1]) // 2
    dtype = hidden_states.dtype if hidden_states is not None else gate_up_proj.dtype
    ensure_model_parallel(world_size)
    config = build_config(
        hidden_size=hidden_size, ffn_hidden_size=ffn_hidden_size,
        num_experts=int(num_global_experts), top_k=int(top_k), limit=limit, dtype=dtype,
        world_size=int(world_size),
        dispatcher_type=dispatcher_type or ("allgather" if kind == ALLGATHER else "alltoall"))
    groups = default_pg_collection()
    dispatcher = build_dispatcher(kind, len(local_experts), local_experts, config)
    experts = build_experts(config, len(local_experts), groups)
    version = megatron_version()
    layer = NativeLayer(
        kind=kind, gate_up_proj=gate_up_proj, down_proj=down_proj, limit=float(limit),
        num_global_experts=int(num_global_experts), num_local_experts=len(local_experts),
        local_expert_indices=local_experts,
        config=config, dispatcher=dispatcher, experts=experts,
        hidden_size=hidden_size, ffn_hidden_size=ffn_hidden_size, top_k=int(top_k),
        version=version,
        notes=_layer_notes(config, dtype, experts, limit))
    layer.native_api = describe(layer)
    return layer


def _layer_notes(config, dtype, experts, limit):
    """Facts the audit needs and a result may cite instead of assuming them."""
    clamp = getattr(config, "activation_func_clamp_value", None)
    return (
        f"expert_backend={expert_kind(experts)}",
        f"expert_module={expert_api(experts)}",
        f"expert_probability_weighting={'module' if expert_takes_probs(experts) else 'caller'}",
        f"params_dtype={dtype}",
        f"swiglu_clamp={'native ' + str(clamp) if clamp is not None else 'disabled'}",
        f"requested_limit={limit}",
    )


def describe(layer):
    """The native API names a result should report for this layer."""
    family = dispatcher_family(layer.dispatcher)[0]
    unpermutation = ("combine_postprocess" if family == DISPATCH_COMBINE
                     else "token_unpermutation")
    return (f"{version_text()}: {dispatcher_api(layer.dispatcher)} -> "
            f"{expert_api(layer.experts)}.forward -> {unpermutation}")


def native_moe_forward(layer, hidden_states, topk_ids, topk_weights, kind):
    """One MoE forward through Megatron's own dispatcher, experts and unpermutation.

    The probability handling follows the vendored demo's semantics exactly
    (``output * p`` before the unpermutation, ``ep/megatron.py:19-27``) but *where* it
    is applied is decided by the installed Megatron: the 0.20 experts take
    ``permuted_probs`` themselves, the 0.8 dispatcher scales inside
    ``token_unpermutation``, and the interim 0.9-0.13 dispatchers return the permuted
    probabilities for the caller to apply.
    """
    torch = _torch()
    if getattr(layer, "kind", kind) != kind:
        raise BenchmarkUnavailable(
            "unsupported",
            f"the prepared layer is a {getattr(layer, 'kind', '?')} dispatcher but the "
            f"case asked for {kind}")
    ids = topk_ids.long()
    probs = topk_weights.new_zeros((len(hidden_states), layer.num_global_experts)).scatter(
        1, ids, topk_weights)
    routing_map = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, ids, True)
    family, routing = dispatcher_family(layer.dispatcher)
    permuted, counts, permuted_probs = _dispatch(layer.dispatcher, family, routing,
                                                hidden_states[:, None], probs, routing_map,
                                                topk_weights, ids)
    expert_output = _experts_forward(layer, permuted, counts, permuted_probs)
    combined = _combine(layer.dispatcher, family, expert_output)
    return combined.reshape_as(hidden_states)


def _dispatch(dispatcher, family, routing, hidden_states, probs, routing_map,
              topk_weights, ids):
    """``(permuted tokens, tokens per expert, permuted probs or None)``."""
    if family == DISPATCH_COMBINE:
        tokens, dispatched_probs = dispatcher.dispatch_preprocess(
            hidden_states, routing_map, probs)
        tokens, dispatched_probs = dispatcher.token_dispatch(tokens, dispatched_probs)
        result = dispatcher.dispatch_postprocess(tokens, dispatched_probs)
        if not isinstance(result, tuple) or len(result) != 3:
            raise BenchmarkUnavailable(
                "unsupported",
                f"{type(dispatcher).__name__}.dispatch_postprocess returned "
                f"{type(result).__name__}, expected (hidden_states, tokens_per_expert, probs)")
        return result[0], result[1], result[2]
    arguments = ((hidden_states, topk_weights, ids) if routing == TOPK_ARGUMENTS
                 else (hidden_states, probs, routing_map))
    result = dispatcher.token_permutation(*arguments)
    if isinstance(result, tuple) and len(result) == 3:
        return result[0], result[1], result[2]
    if isinstance(result, tuple) and len(result) == 2:
        # legacy 0.8: the dispatcher keeps the routing probabilities and applies them in
        # token_unpermutation (token_dispatcher.py:207-216 at core_r0.8.0).
        return result[0], result[1], None
    raise BenchmarkUnavailable(
        "unsupported",
        f"{type(dispatcher).__name__}.token_permutation returned "
        f"{type(result).__name__} of length {len(result) if isinstance(result, tuple) else '?'}"
        f", expected (hidden_states, tokens_per_expert[, probs])")


def _experts_forward(layer, permuted, counts, permuted_probs):
    """Run the native expert module with the benchmark weights injected as parameters."""
    torch = _torch()
    weights = expert_weight_map(layer.experts, layer.gate_up_proj, layer.down_proj)
    if expert_takes_probs(layer.experts):
        if permuted_probs is None:
            permuted_probs = torch.ones(permuted.shape[0], dtype=permuted.dtype,
                                        device=permuted.device)
        arguments = (permuted, counts, permuted_probs)
        weighting = False
    else:
        arguments = (permuted, counts)
        weighting = permuted_probs is not None
    from torch.func import functional_call
    output, bias = functional_call(layer.experts, weights, arguments)
    if bias is not None:
        raise BenchmarkUnavailable(
            "unsupported",
            f"{expert_api(layer.experts)} returned an expert bias; the benchmark's "
            f"weights carry none (add_bias_linear=False)")
    if weighting:
        output = output * permuted_probs.reshape(-1, 1)
    return output


def _combine(dispatcher, family, expert_output):
    """Unpermute (and communicate) the expert output back onto the routed tokens."""
    if family == DISPATCH_COMBINE:
        combined = dispatcher.combine_preprocess(expert_output)
        combined = dispatcher.token_combine(combined)
        return dispatcher.combine_postprocess(combined)
    result = dispatcher.token_unpermutation(expert_output)
    if isinstance(result, tuple):
        return result[0]
    return result


# ---------------------------------------------------------------------------
# The benchmark backend the two Megatron operators share
# ---------------------------------------------------------------------------

class MegatronNativeBackend(AscendEPBackend):
    """Megatron's own dispatcher + expert module, driven with the benchmark weights.

    ``AscendEPBackend.initialize`` is inherited unchanged, so the vendored-tree and
    pinned-commit provenance checks still run and a result cannot come from an
    unverified adapter tree. The vendored ``demo.forward`` is **not** called: this
    class builds the native modules itself through this module, which is the whole
    point of the operator (the vendor's forward runs a per-expert ``F.linear`` loop,
    see ``operators/vendor/ascendep/ep/megatron.py:23-26``).

    ``prepare`` keeps the contract the benchmark work object defines -- the layer
    carries ``gate_up_proj``/``down_proj``/``limit``/``num_global_experts`` -- and adds
    the native dispatcher, the native expert module and the version/API record.
    """

    #: ``allgather`` or ``alltoall``: which native token dispatcher to build.
    KIND = ALLGATHER
    CAPABILITIES = ("moe_forward", "moe_backward", "router_weight_grad",
                    "expert_weight_grad")

    def initialize(self, context):
        super().initialize(context)
        self.layer = None
        self.native_api = None
        self.expert_backend = None
        self.megatron_version = None

    def prepare(self, work):
        torch = self.context.torch
        rank = int(self.context.rank)
        world = int(self.context.size)
        local = tuple(int(expert) for expert in work.local_experts)
        first = rank * len(local)
        if local != tuple(range(first, first + len(local))):
            raise BenchmarkUnavailable(
                "unsupported",
                f"Megatron's {self.KIND} dispatcher requires contiguous local expert "
                f"indices; rank {rank} owns {local} but a contiguous block starting at "
                f"{first} is required (expert_placement must be the default layout)")
        ensure_model_parallel(world)
        ep_rank = expert_model_parallel_rank()
        if ep_rank is not None and int(ep_rank) != rank:
            raise BenchmarkUnavailable(
                "environment_unavailable",
                f"Megatron's model-parallel state says this process is expert-parallel "
                f"rank {ep_rank}, but the benchmark runs it as rank {rank}; the expert "
                f"indices would belong to a different rank")
        self.layer = build_layer(
            kind=self.KIND,
            hidden_states=work.hidden_states,
            gate_up_proj=torch.cat((work.w_gate, work.w_up), dim=1),
            down_proj=work.w_down,
            limit=work.limit,
            num_global_experts=len(work.route.placement),
            local_experts=local,
            top_k=int(work.topk_ids.shape[1]),
            world_size=world,
        )
        self.native_api = self.layer.native_api
        self.expert_backend = expert_kind(self.layer.experts)
        #: ``EPBackend.ACTUAL_API`` spells the same fact; set both so a result reports
        #: the native API names whether it reads the attribute or the method.
        self.ACTUAL_API = self.native_api
        self.megatron_version = self.layer.version

    def moe_forward(self, work):
        # Repacking per call is what keeps the weight gradients' autograd graph alive
        # across iterations (the same reason the vendored adapter did it, see
        # operators/ascendep.py:215-219).
        torch = self.context.torch
        self.layer.replace_weights(torch.cat((work.w_gate, work.w_up), dim=1), work.w_down)
        return native_moe_forward(self.layer, work.hidden_states, work.topk_ids,
                                  work.topk_weights, self.KIND)

    def actual_api(self):
        return self.native_api or super().actual_api()
