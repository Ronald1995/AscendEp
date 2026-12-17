# Installing on a fresh Ascend host

This is the deployment procedure for `ascend_ep/ep/04_scripts`. It assumes a bare Ascend
server (driver and CANN may not be installed yet) and ends with a doctor run that proves
every dependency of the requested profile is present.

Two rules make the procedure reproducible:

* **the catalog is the only source of truth** -- `dependencies/manifest.yaml` declares every
  dependency, its owner, its exact pin, its build/install steps and its verification. The
  installer reads it; it has no URLs or commits of its own.
* **host state is never installed from inside the project** -- the driver, firmware, CANN
  toolkit, HCCL/HCOMM and device nodes are provisioned on the host. The project detects them,
  reports them as blocked with the exact manual step, and refuses to pretend otherwise.

---

## 0. What you need before you start

| Item | Why | Check |
|---|---|---|
| Ascend NPU + driver + firmware | the device is host state | `npu-smi info` lists the chips |
| CANN toolkit (8.2.RC1 or 8.3.RC1) | `libascendcl`, `libhccl`, `ccec`, `msprof` | `source /usr/local/Ascend/ascend-toolkit/set_env.sh && ccec --version` |
| Python 3.10-3.12 | the framework pins | `python -V` |
| git, a C++17 compiler, cmake, make | source builds (SHMEM, DeepEP, DeepGEMM, ...) | `git --version && g++ --version` |
| network access **or** a source cache + wheelhouse | step 3 | see below |
| the container image (or a wheelhouse on a bare host) | `torch_npu` is not on PyPI | `python -c "import torch_npu; print(torch_npu.__version__)"` |

Record the observed triple -- it determines every wheel and every source pin:

```sh
python -V
ls /usr/local/Ascend/ascend-toolkit/            # the CANN version directory
npu-smi info -t board -i 0 | head -20           # SoC name, chip count
python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__)"
```

The catalog's known-good triples live in `dependencies/manifest.yaml` under
`compatibility.rows` (CANN, torch, torch_npu, SoC). If your triple is not listed, the doctor
reports the pairing as `skip` -- an unknown pairing is never a pass.

## 0.5 The container-provided stack

The benchmark container image (`liurong_vllm`) provides the driver, firmware, CANN,
HCCL/HCOMM, `npu-smi`, the Ascend C toolchain and the `torch`/`torch_npu` wheels. Those
entries are declared `provisioned_by: container` in `dependencies/manifest.yaml`:

* the installer never installs or upgrades them (they are `verify_only` in the plan, and
  their requirement pins were removed from `python/base.txt` / `python/npu.txt` so a `pip
  install -r` cannot overwrite the image's stack);
* the doctor still probes them, records the observed versions and warns when the image's
  triple differs from the pairing the catalog pins. A mismatch is an image-tag problem, not
  something this repository patches.

`EP_ASCEND_WHEEL_INDEX` / `--wheelhouse` are only needed on a host that is *not* the
container (or when the image intentionally omits a wheel). ASC-COMM kernels, the
`msprof`-based profiling tools beyond the image, MPI and the multi-node env remain host
blockers with their manual step.

If HCCL itself must be rebuilt from source (for example to test a CANN patch), the
supported path is the CANN HCCL repository at the tag matching the installed CANN release,
documented in `hccl.source_install` in the catalog:

```sh
git clone https://gitcode.com/cann/hccl.git
git -C hccl checkout tags/<tag matching the installed CANN release>   # see cann/release-management
cd hccl && bash build.sh      # flags: docs/zh/build/build.md in that repository
```

### The deployment container (liurong_vllm)

`docs/container_probe.md` records what that image actually exposes: CANN 9.0.0,
`npu-smi` 25.5.1, a Debian 10 userland with only `python3.7` in `/usr/bin`, and no
`torch`/`torch_npu` reachable from the default `python3`. Before an NPU run:

1. start from an interpreter that has `torch`/`torch_npu` (the image's own venv/conda
   environment, or a wheelhouse install) and that is 3.10-3.12;
2. `source /usr/local/Ascend/ascend-toolkit/set_env.sh` explicitly (the image's
   `.bashrc` currently reports it missing at login even though the file exists);
3. run `python -m scripts.doctor --profile all` and read the observed triple. The
   catalog documents CANN 9.0.0 as a pairing it has *not* verified on that image.

## 1. Get the code

```sh
git clone <this repository>
cd ascend_ep/ep/04_scripts
python -m venv .venv && . .venv/bin/activate     # or use the host's python
python -m pip install -e '.[test,charts]'        # the framework itself (editable)
```

The framework install is separate from the dependency install: `pip install -e .` gives you
the `ep-benchmark` console script (`run_benchmark.py main`), `common/`, `operators/`,
`baselines/`, and the vendored adapter tree. Nothing else is required to run the CPU smoke
path.

**Source tree is the supported runtime.** Every resource the suite reads (`configs/`,
`dependencies/`, `operators/`, `schemas/`, `references/`, `docs/`) is resolved relative to
`common/registry.py::ROOT`, which is this directory. An editable install therefore works; a
**non-editable wheel is not a supported runtime**, because it would install the code under
`site-packages` without those directories. Build a wheel only for inspection, never as the
deployment artifact.

## 2. Look before you install

```sh
python -m scripts.doctor --profile all           # what is missing and why
python scripts/dependency_report.py              # per-operator readiness, per environment
python scripts/dependency_plan.py --profile all  # the exact plan, human readable
```

The plan is the contract. It lists, per dependency: the environment, the fetch (URL +
pinned commit/tag), the build/install steps, the verify commands, and a `blocked:` section
for everything the project may not install. `--json` gives the same as data;
`--script` gives the bash that will run.

Blockers fall into two kinds, and only one of them is yours to clear:

* **actionable** -- an installable dependency without a wheel source or without a pin. The
  plan exits non-zero and names it. Fix the catalog or supply the wheelhouse.
* **host** -- driver, firmware, CANN, HCCL/HCOMM, device nodes, system packages. Expected on
  a machine that has not been provisioned; each carries its `manual_step`.

## 3. Prepare the inputs (offline or online)

**Wheels.** `torch_npu` is not published on PyPI. Either point the installer at a wheelhouse
or set the index that serves the pinned triple:

```sh
export EP_ASCEND_WHEEL_INDEX=https://<your-ascend-wheel-index>/simple   # or:
python -m pip download -d /data/ep-wheels -r dependencies/python/base.txt \
    -r dependencies/python/npu.txt --extra-index-url "$EP_ASCEND_WHEEL_INDEX"
```

The installer refuses to fall back to PyPI for `torch_npu`: a silent substitution would
change the measurement.

**Sources.** Source builds live in **one** source cache — the repository's own
`ascend_ep/third_party/` — which is the directory `fetch_third_party.py` populates and
`dependency_plan.py` reads. `--source-cache` / `$EP_SOURCE_CACHE` overrides it, and both
tools then use the same override, so a tree prepared on a networked machine is directly
usable as the offline payload:

```sh
python scripts/fetch_third_party.py --fetch          # on a host with network
# copy ascend_ep/third_party/ to the air-gapped host, then:
export EP_SOURCE_CACHE=/data/ep-sources              # optional override, both tools honour it
ls $EP_SOURCE_CACHE      # MoonEP_dev_npu/ MoonEP_dev_server_dedup/ DeepEP/ ops-transformer/ shmem/ …
```

`--offline` never runs `git fetch` or `git clone`: a missing or drifted checkout becomes a
`BLOCKED` line naming the dependency, the expected commit and the commit actually found.
Two dependencies that pin *different* commits never share a checkout directory
(`MoonEP_dev_npu` vs `MoonEP_dev_server_dedup`), and every checkout is compared by its full
40-hex commit id — a release tag is resolved to a commit first.

## 4. Install the declared dependencies

```sh
bash scripts/install_deps.sh --profile all --dry-run                 # 1. show the plan
bash scripts/install_deps.sh --profile all --allow-network           # 2a. online
bash scripts/install_deps.sh --profile all --offline \
    --source-cache /data/ep-sources --wheelhouse /data/ep-wheels     # 2b. offline
bash scripts/install_deps.sh --check-only --profile all              # 3. verify only
```

What it does, in order:

1. builds the plan from the catalog (`scripts/dependency_plan.py`);
2. creates each isolated environment that the plan needs (`$EP_ENV_ROOT`, default
   `.envs/`) -- a venv per conflicting dependency family;
3. for every dependency: reuse the pinned checkout or fetch it, verify `HEAD` against the
   pin (or resolve the tag and record the commit), run the declared build/install steps in
   the environment's interpreter, run the declared verify commands;
4. re-runs the doctor and exits with its verdict.

What it will never do: fetch an unpinned branch, follow `latest`, install a driver, firmware,
CANN or a system package, run `sudo`, delete an existing checkout or build output, or claim
success when a step failed. Every execution is logged under `.install-logs/`.

## 5. Prove it

```sh
python -m scripts.doctor --profile all --json | python -m json.tool | head -40
python scripts/dependency_report.py --out /tmp/dependency-coverage.md
python -m pytest tests/dependencies tests/operators_vendor -q
```

The doctor's exit code is the installation verdict: `0` when every dependency the profile
needs passed. `warn` means "present but not the pinned version" (for example a newer torch);
`fail` means missing or unusable. The matrix at the end groups the failures by capability so
you can see which benchmark families are blocked and by what.

Then run the CPU smoke test, which needs no NPU:

```sh
python run_benchmark.py pipeline --config configs/smoke_cpu.yaml \
  --cases COMM-001,COMM-004,COMM-005,MOE-003,LAYER-002 --run-id install-check
```

## 6. Isolated environments

Families that install the **same** Python module name cannot share an interpreter:

| Environment | Installs | Conflicts with |
|---|---|---|
| `base` | framework, CANN extensions, SHMEM, FSDPTurbo, MegaMoE, DeepGEMM, vllm-ascend, vendored ascendep (no Megatron, no MindSpeed) | -- |
| `deep_ep_lueelu` | `deep_ep`, `deep_ep_experimental` (lueelu/DeepEP @83252a5, distribution `ascend-deepep`) | `deep_ep_sglang` |
| `deep_ep_sglang` | `deep_ep` (sgl-kernel-npu @458e72ca, `python/deep_ep`, distribution `deep_ep`) | `deep_ep_lueelu` |
| `moonep_npu` | `moonep`, `npu_patch` (MoonEP `dev_npu` @b4127ba) | `moonep_dedup` |
| `moonep_dedup` | `moonep`, `npu_patch` (MoonEP `dev_server_dedup` @d8495c4) | `moonep_npu` |
| `megatron_core` | `megatron` = Megatron Core 0.20.0 (`core_v0.20.0` @685fb8bd) for `allgather_megatron`/`alltoall_megatron` | `mindspeed` |
| `mindspeed` | `mindspeed` @81570f17 + `megatron-mindspeed` = Megatron Core 0.12.1 (`core_v0.12.1` @a845aa7e) for the MindSpeed operators | `megatron_core` |

`dependencies/environments/map.yaml` assigns every operator to an environment and
`common/registry.py` exposes it as `Operator.environment`. To run one operator family in its
own interpreter:

```sh
.envs/deep_ep_lueelu/bin/python run_benchmark.py run --plan configs/benchmark_plan.yaml \
    --operators deepep_lueelu
```

The doctor's `environment.isolation` check fails when two conflicting families are
importable in one interpreter, because that is how a run silently measures the wrong
implementation.

`dependencies/manifest.yaml` is the only version authority: the environment files name
what a venv installs, never a numeric version, and `third_party/sources.yaml` is generated
from the manifest (`python scripts/source_catalog.py --check`). After changing a pin or an
environment run

```sh
python scripts/source_catalog.py --check     # manifest -> catalogue, no drift
python scripts/dependency_audit.py --check   # manifest <-> map <-> registry <-> docs
```

and never upgrade a dependency to make an audit green: an upgrade is a version decision
that needs build + run + benchmark evidence, not a documentation fix.

## Common blockers

| Symptom | Meaning | What to do |
|---|---|---|
| `npu-driver: ... /dev/davinci* missing` | host driver not installed | install the driver + firmware on the host (never in a container) |
| `cann-toolkit: ASCEND_HOME_PATH is unset` | `set_env.sh` not sourced | `source /usr/local/Ascend/ascend-toolkit/set_env.sh` on every rank |
| `torch-npu: the wheel is not on PyPI` | no wheelhouse / index | pass `--wheelhouse` or set `EP_ASCEND_WHEEL_INDEX` |
| `fsdp-turbo: ... not recorded the commit` | upstream pin unresolved | install the FSDPTurbo revision matching your MindSpeed, then record its commit |
| `mega-moe: ... test tree is not identified` | the `mega_moe` test tree is deployment-owned | provide it on `PYTHONPATH`, or use `megamoe_cann` |
| `environment.isolation: <two dependencies install the same module name>` | two families claim one module name in the same interpreter | run each family in its own environment |
| `asc-comm-kernels: device programs are not written` | the ASC-COMM kernels are unimplemented | documented in `docs/blocked.md`; the L0 transport cases stay `dependency_missing` |

Everything that is *not* installable here is listed with its reason in
`dependencies/manifest.yaml` (`install_reason`, `manual_step`) and summarised by the doctor.

## Operator-specific builds that are not in the catalogue

A few operators need a build that exists only outside the pinned revisions above. They
are not declared as catalogue entries because neither the pin nor the checkout they need
is reachable from the default branch of the upstream repository; the recipe is written
here so the environment can be rebuilt by hand and the operator still has run evidence.

### `megamoe_fsdpturbo` (FSDPTurbo MegaMoE dispatcher + BF16 MegaMoE kernel)

`fsdp_turbo.distributed.expert_parallel.dispatcher_mega_moe` only exists on the merge
request that adds the MegaMoE dispatcher
(<https://atomgit.com/Ascend/FSDPTurbo/pull/95>, `refs/merge-requests/95/head`,
`e847d591d44a9bb11ba39987d928fa91fe734001`, not the pin); `main` and `26.2.0` do not carry the file.
The dispatcher also imports `ascend_deepep.MegaMoeBF16Train` / `ShmemInstance`, which the
pinned `deep-ep` fork does not provide; the MegaMoE BF16 training build of
<https://gitcode.com/fft__/ascend_deepep_hkq> (branch `ascend_megamoe_bf16`,
`b8cff14854d12aef77b6ae54b5890123759b4d28`, not the pin) provides both.

```sh
# 1. the merge-request FSDPTurbo, into the operator's own environment
git clone https://atomgit.com/Ascend/FSDPTurbo /mnt/share/liurong/ep-cache/third_party/FSDPTurbo-megamoe
git -C .../FSDPTurbo-megamoe fetch origin refs/merge-requests/95/head
git -C .../FSDPTurbo-megamoe checkout e847d591d44a9bb11ba39987d928fa91fe734001  # not the pin
"$EP_ENV_ROOT/operator_megamoe_fsdpturbo/bin/python" -m pip install --no-build-isolation --no-deps -e .

# 2. the BF16 MegaMoE kernel build (submodules pinned by that branch)
git clone https://gitcode.com/fft__/ascend_deepep_hkq .../ascend-megamoe
git -C .../ascend-megamoe checkout b8cff14854d12aef77b6ae54b5890123759b4d28  # not the pin
git -C .../ascend-megamoe submodule update --init 3rdparty/shmem 3rdparty/catlass
( cd .../ascend-megamoe && MEGA_MOE_BF16_PYTHON="$EP_ENV_ROOT/operator_megamoe_fsdpturbo/bin/python" \
    bash scripts/build.sh -soc_type Ascend950 )
"$EP_ENV_ROOT/operator_megamoe_fsdpturbo/bin/python" -m pip install --no-build-isolation ...

# 3. the dispatcher imports the package as `ascend_deepep`, the build installs it as
#    `ascend_megamoe`; both are the same classes, so alias it in the environment
printf '%s\n' 'from ascend_megamoe import MegaMoeBF16Train, ShmemInstance' \
  > "$(site-packages)/ascend_deepep/__init__.py"
```

`torch_npu` has to be imported before `ascend_megamoe` (`libtorch_npu.so` is resolved from
the already-loaded module), which every benchmark worker does. The controller gives the
`megamoe*` backends a `DEEPEP_SHMEM_ENDPOINT`, so no manual rendezvous variable is needed.

Evidence: `smoke-targeted-32` (operator `megamoe_fsdpturbo`, L3 MOE-001, 8 ranks,
forward + backward) passes with the environment built this way.
