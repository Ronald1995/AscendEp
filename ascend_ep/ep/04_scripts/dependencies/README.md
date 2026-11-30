# Third-party dependencies

This directory is the **single machine-readable catalog** of everything the EP
benchmark needs from outside this repository, plus the descriptors and the tools that turn
it into an executable installation plan.

**The rule this catalog exists to enforce:** `infra/ascend_ep` is an independent,
reproducible, deliverable benchmark project. Another repository may be a technical
reference, but it is never an implicit runtime dependency. Code that must be reused is
vendored here, reviewed, pinned and hash-verified; everything else is a *declared* external
dependency with an exact pin and an installation path, or explicit host state.

```
dependencies/
  manifest.yaml       the catalog: every dependency's owner, pin, install recipe,
                      verification, environment and conflicts (schema version 2). It is
                      also the authority for `ascend_ep/third_party/sources.yaml`.
  python/*.txt        pinned requirement files (base / npu / deep_ep / shmem / profiling)
  system/*.yaml       per-host-dependency descriptors: how to detect, how to install,
                      which environment variables matter, what evidence is collected
  environments/       the isolated dependency environments and the operator -> environment map
  README.md           this file
scripts/
  source_catalog.py   manifest -> ascend_ep/third_party/sources.yaml (--check / --write)
  fetch_third_party.py  materialise + verify the pinned checkouts in the source cache
  dependency_plan.py  manifest -> ordered fetch/build/install/verify plan (+ the bash to run)
  dependency_closure.py  which third-party modules an operator really imports
  dependency_report.py   per-operator dependency readiness (the coverage report)
  dependency_audit.py    the consistency gate: manifest <-> environments <-> registry
                      <-> generated catalogue <-> docs (--check / --json / --write-report)
  doctor.py           the probe: per-dependency records + availability matrix
  install_deps.sh     the executor: plan, authorize, run the steps, re-verify with the doctor
  check_cann.py / check_communication.py / check_environment.py   focused views
  vendor_ascendep.py  verify (or refresh) the vendored ascendep adapter tree
```

Start with the probe, not the installer:

```sh
cd ascend_ep/ep/04_scripts
python -m scripts.doctor --profile all          # human table + matrix, exit 1 if not ready
python -m scripts.doctor --profile all --json   # the same, machine-readable
python -m scripts.doctor --profile cpu          # what a CPU-only box is expected to have
python scripts/dependency_report.py             # per-operator readiness + environments
```

## Ownership model

Every entry declares who provides it (`ownership`), and the doctor, the installer and the
tests all agree on that one word:

| Ownership | Meaning | Installable here? |
|---|---|---|
| `in_repo` | implemented in this repository (`kernels/asc_comm`, `baselines/l0/*/native`, `launchers/`) | no: build it, never fetch it |
| `vendored` | third-party source copied here, pinned and hash-verified (`operators/vendor/ascendep`, 23 files) | no: verify it, never fetch it |
| `external` | a real third-party package or source build this repository installs | yes, from an exact pin |
| `host` | driver, firmware, CANN toolkit, HCCL/HCOMM, device nodes, deployment state | never: manual step |

`provisioned_by` refines `external`/`host` for the deployment the benchmark actually runs
on: `container` means the benchmark image provides the component (driver, firmware, CANN,
HCCL/HCOMM, `torch`/`torch_npu`, `npu-smi`, the Ascend C toolchain). Those entries are
`verify_only` in the plan — the installer never touches them, the doctor records their
observed versions, and the requirement files deliberately omit their pins so a
`pip install -r` cannot overwrite the image's stack. `deployment` is the same idea for a
component the organisation supplies outside the image (MPI, multi-node env, the
Triton-distributed build MegaMoE needs).

Two entries that used to be "unpinned, therefore not installable" now carry the exact
revisions the peer project ascendep tested, together with the install flow of their own
repositories:

| Dependency | Source | Pin | Install | Why this one |
|---|---|---|---|---|
| `fsdp-turbo` | `https://gitcode.com/Ascend/FSDPTurbo` | `474a39a4f367fd740723238ebd3e4695f8c3f26c` | `git clone` + `pip install -e .` | ascendep measured its six `fsdp_turbo` dispatch entries at this revision (with a CANN 9.2.1 patch recorded in `reports/ep2-67/fsdpturbo-cann921.patch`) |
| `mega-moe` | `https://gitcode.com/jzhoujg/Mega-MoE-TD` | `ce559af3f65adeb1ed268f7bfbc7e26d99f8821b` | `git clone` + `pip install -e . --no-deps` | the "standalone MegaMoE entry" ascendep names; provides `mega_moe` and `tests/_moe_testkit.py`, which the adapters import. The older `41d479374004696e21f69f9c72094b1d29941987` is **gone upstream** and `08873a62feb09f56dd41f5c812aec31375206a58` is history: `ce559af3` is the pin |
| `triton-distributed-ascend` | `https://gitcode.com/Ascend/Triton-distributed-ascend` | none recorded | documented build (CANN >= 9.1, AscendNPU-IR, `pip install ./python`) | MegaMoE compiles through Triton-distributed; without a recorded revision it stays a named blocker, never a guessed pin |

Pinned revisions a reader is most likely to mis-remember:

| Dependency | Pin | Not the pin |
|---|---|---|
| `mega-moe` | commit `ce559af3f65adeb1ed268f7bfbc7e26d99f8821b` | the old `41d4793…` (upstream no longer has the object) and the intermediate `08873a6…` |
| `megatron` | Megatron Core 0.20.0: release tag `core_v0.20.0` = commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, environment `megatron_core`, directory `Megatron-LM-0.20.0` | `a845aa7e…` (that is `megatron-mindspeed`, Megatron Core 0.12.1) and the newer `core_v0.20.1` tag (an upgrade, not this pin) |
| `megatron-mindspeed` | Megatron Core 0.12.1: release tag `core_v0.12.1` = commit `a845aa7e12b3a117e24c2352b9e3e60bad2e3a17`, environment `mindspeed`, directory `Megatron-LM-r0.12.1` | `685fb8bd…` (that is the pure-Megatron pin). `core_v0.12.1` is an *annotated* tag, so the installer compares `refs/tags/core_v0.12.1^{commit}`, never the tag object |
| `mindspeed` | release tag `v26.1.0_core_r0.12.1` = commit `81570f17ee091e783fa68428c04fa536da122dc1` (`pin.kind: release_tag`, environment `mindspeed`) | the moving `master` branch and the older branch pin are *candidates*; they are recorded as alternatives, never as the pin |
| `shmem` | release tag `v1.8.0` = commit `ed07fa687d1ca30e636b5a86e1e6ceba82d88535` | CANN release names such as `8.2.RC1` / `8.3.RC1` are not SHMEM tags |
| MoonEP | `dev_npu` = `b4127ba…` in `MoonEP_dev_npu` (env `moonep_npu`); `dev_server_dedup` = `d8495c4…` in `MoonEP_dev_server_dedup` (env `moonep_dedup`) | one shared `MoonEP` directory: two commits in one mutable directory is exactly the collision the two directories remove |
| DeepEP (lueelu fork) | `deep-ep` = `83252a5…` (lueelu fork, distribution `ascend-deepep`, env `deep_ep_lueelu`), also the source of `deep_ep_experimental` | a single pinned source for the training fork; the module name `deep_ep` is shared with the SGLang build, so the environments conflict |
| DeepEP (SGLang) | `sgl-kernel-npu-deep-ep` = `458e72ca…` (`python/deep_ep`, distribution `deep_ep`, env `deep_ep_sglang`) | a different source that installs the same module name as the lueelu fork; wheel version is dynamic (`1.0.0+<git8>.cann<ver>`), so the commit is the pin |

Two DeepEP sources exist and must not be confused: the lueelu fork
(`gitcode.com/Ronald1995/DeepEP` @83252a5) installs the distribution
`ascend-deepep` with modules `deep_ep` and `deep_ep_experimental`; sgl-kernel-npu
(`github.com/sgl-project/sgl-kernel-npu` @458e72ca) installs the distribution
`deep_ep` from `python/deep_ep`.  Both expose the module name `deep_ep`, so they live in
two environments (`deep_ep_lueelu` / `deep_ep_sglang`) that declare each other as
conflicts.  The SGLang wheel version is generated at build time
(`1.0.0+<git-short-8>.cann<cann-version>`), so its pin is the source commit and the
installed metadata is verified against that commit, not against a fixed version string.

Two Megatron revisions exist because the module name `megatron` (and the distribution
`megatron-core`) is the same at both commits: `megatron` serves
`allgather_megatron`/`alltoall_megatron` from environment `megatron_core`, and
`megatron-mindspeed` serves the MindSpeed operators from environment `mindspeed`, because
MindSpeed core_r0.12.1 is built against Megatron Core 0.12.1. `base` installs neither, so an
operator interpreter can only ever import its own family's revision.

`mega_moe` imports `_moe_testkit` as a top-level module, so the MegaMoE launcher must put
`<checkout>/tests` on `PYTHONPATH` (`env_vars.MEGAMOE_TESTS_PATH` in the catalog).

`penn513/ascendep` is no longer a dependency. Its adapter tree is vendored, and the
catalog records it as `vendored-ascendep` with `origin=vendored` in every result
(`operators/ascendep.py::source_info`). `EP_ASCENDEP_ROOT` survives only as a documented
development override for adapter development; nothing in the normal run or installation
path reads it.

Each entry also declares:

| Field | Meaning |
|---|---|
| `pin` | `commit` (40-hex) / `release_tag` (+ how the commit is resolved) / `pip` / `system` / `in_repo` / `none` |
| `install_spec` | `pip` (requirement file, wheel source), `source` (URL, directory, pin, steps), `system` (manager packages, sudo), `manual`, `none` |
| `source_id` | the checkout a `source` entry installs from -- the key of its entry in the generated `third_party/sources.yaml`. One id names one `(commit, directory)`; two dependencies install from the same id only when they pin the same commit (`deep-ep` + `deep-ep-experimental`), because a second commit needs a second directory |
| `modules` | the Python module names it provides (this is how the operator closure is mapped) |
| `environment` | which isolated environment installs it (`environments/*.yaml`) |
| `conflicts` | the dependencies that install the same module name |
| `check` | the doctor probe (never a claim) |

## Categories and profiles

| Category | Content | Installable here? |
|---|---|---|
| **A** `python_base` | python, torch, numpy, PyYAML, jsonschema, pandas*, matplotlib* | yes, offline |
| **B** `cann` | driver*, CANN toolkit*, torch_npu, ops-transformer, HCCL*, HCOMM*, npu-smi*, AscendC toolchain* | partly (wheels + source builds) |
| **C** `communication` | HCOMM*, SHMEM, npu_patch, DeepEP, deep_ep_experimental, MoonEP, fsdp_turbo, mega_moe, ascendep, ASC-COMM kernels, L0 bridges | partly (source builds) |
| **D** `multinode` | MPI, deployment env*, HCCL config*, device permissions* | MPI only |
| **E** `profiling` | msprof*, hccl_test*, ASC-COMM build toolchain* | no |

`*` = host-provided: see [The host boundary](#the-host-boundary-never-installed-here).
`pandas` / `matplotlib` are optional (absence degrades `reporting`, it does not fail a run).

| Profile | Categories | Use it for |
|---|---|---|
| `cpu` | A | an offline CPU-only machine; this must pass with no NPU |
| `npu` | A B | a node with CANN + torch_npu + devices |
| `communication` | A B C | SHMEM/DeepEP/MoonEP/ASC-COMM work |
| `profiling` | A B E | msprof captures and the toolchain |
| `multinode` | A B D | EP64/EP128 across servers |
| `all` | A B C D E | the full environment |

A profile only *proves* the categories it names. The doctor prints the groups it
could not evaluate under `out of scope for this profile` instead of pretending
they are available.

## The CPU / offline path

The CPU base stack is deliberately minimal so a wheelhouse can carry it.

```sh
# once, on a machine that has the network
pip download --only-binary=:all: -r dependencies/python/base.txt -d /data/wheels

# on the offline machine
bash scripts/install_deps.sh --profile cpu --wheelhouse /data/wheels
# equivalently, without the installer:
pip install --no-index --find-links /data/wheels -r dependencies/python/base.txt
```

`--offline-wheelhouse DIR` makes the doctor *prove* the wheelhouse instead of
assuming it:

```sh
python -m scripts.doctor --profile cpu --offline-wheelhouse /data/wheels
# wheelhouse:<name> pass|fail per pinned requirement, and exit 1 when a pin is missing
```

Two deliberate omissions: `python` is not a wheel (install a CPython 3.10-3.12),
and the two reporting extras (`pandas`, `matplotlib`) are marked optional in the
catalog, so a small wheelhouse still installs and the doctor reports `warning`
rather than a false failure.

## The NPU path

```sh
# CANN and the driver are host state: install them on the host first (see below).
bash scripts/install_deps.sh --profile npu --wheelhouse /data/ascend-wheels
python -m scripts.doctor --profile npu
```

`torch_npu==2.10.0.post4` must match the installed `torch==2.10.0` **and** the CANN
release. The catalog records the triples under `compatibility.rows`; the doctor
compares the observed triple and reports an unknown pairing as `skip` (never
`pass`), because "works until it silently does not" is exactly what an unlisted
pairing looks like:

```sh
python scripts/check_cann.py            # prints the pairing table + the B-category checks
python scripts/check_cann.py --json     # same, for automation
```

## Communication runtimes

```sh
bash scripts/install_deps.sh --profile communication --dry-run   # print every step first
bash scripts/install_deps.sh --profile communication --allow-network
bash scripts/install_deps.sh --profile communication --offline \
    --source-cache /data/ep-sources --wheelhouse /data/ep-wheels
python scripts/check_communication.py
```

Every C-category runtime is a **pinned source build** and the installer is
manifest-driven (`scripts/dependency_plan.py` produces the plan; the shell only runs it):

1. read `install_spec.source.url` / `install_spec.source.pin` and `source_id` from the
   catalog (a release-tag pin may first be resolved from the installed CANN release, see
   [SHMEM](#shmem-the-cann-release-chooses-the-tag));
2. reuse the checkout in the **one** source cache -- `ascend_ep/third_party`, the
   manifest's `source_catalog.root`, overridable with `--source-cache` or
   `$EP_SOURCE_CACHE` -- if it is already at the pin, otherwise `git clone` +
   `git checkout <commit>` (or `tags/<tag>`);
3. verify the resulting `HEAD` (or the tag's resolved commit) against the full 40-hex
   object id and **record it as evidence**;
4. run the declared build/install steps in the dependency's environment;
5. run the declared verify commands;
6. re-run the doctor, which decides whether the profile is satisfied.

Rules it never breaks:

* no unpinned clone, no branch head, no `latest`;
* no fetch at all with `--offline` -- no `git clone`, no `git fetch`, no `pip download`;
  a missing or drifted checkout is a `BLOCKED` line naming the dependency id and the
  expected commit, and nothing is installed from a checkout that failed verification;
* no `--clean`, no deletion of an existing checkout or build artifact;
* no sudo, no driver/firmware/CANN install: those are host blockers with a manual step;
* no URL, commit or build command in the shell: all of it comes from the catalog.

`--dry-run` prints the plan and the exact commands. It exits non-zero only when the plan has
an *actionable* blocker (an unpinned installable package, a missing wheelhouse); host
blockers are expected on a machine without CANN and are printed with their manual step.

### One source cache, from a networked machine to the offline host

There is exactly one place checkouts live, and one producer:

```
networked machine                         offline host (A5)
-----------------                         ------------------
python scripts/fetch_third_party.py --fetch
        writes ascend_ep/third_party/<directory>
        (one directory per commit, verified)
                    |
                    +--- copy ascend_ep/third_party/ --->  bash scripts/install_deps.sh --offline
                                                                    |
                                                          scripts/dependency_plan.py --offline
                                                          (verifies the cache; emits no fetch)
                                                                    |
                                                          python -m scripts.doctor --profile <p>
                                                                    |
                                                          run_benchmark.py ...
```

`ascend_ep/third_party/sources.yaml` is **generated** from the manifest
(`python scripts/source_catalog.py --write`; `--check` fails when it drifts), so the pins
`fetch_third_party.py` materialises and the pins `dependency_plan.py` verifies are the same
statement. `--source-cache <dir>` / `$EP_SOURCE_CACHE` move the cache (for example to a
mounted `/data/ep-sources`) for both tools at once; there is no `~/.cache` copy any more.

### SHMEM: the CANN release chooses the tag

SHMEM is pinned to a **release tag**, and which tag is legal depends on the installed CANN
release. The mapping is evidence, not a guess (`manifest.yaml` → `shmem_compatibility`,
from [upstream's `docs/quickstart.md` §4.3.1](https://gitcode.com/cann/shmem/blob/v1.8.0/docs/quickstart.md)):

| CANN | SHMEM release tag | HDK |
|---|---|---|
| 9.1.0+ | `v1.8.0` (`ed07fa68…`) | 25.5.6+ |
| 9.0.0+ | `v1.8.0` | 25.5.1+ |
| 8.5.0+ | `v1.8.0` | 25.5.1+ |
| 8.3.RC1+ | `v1.8.0` | 25.2.3+ |
| 8.2.RC1 | **none** -- blocked | - |

The installer resolves `installed CANN → tag → commit → checkout HEAD` and stops at the
first mismatch. A CANN release that maps to `null` (8.2.RC1: v1.8.0 needs >= 8.3.RC1) is
reported as a **blocked** dependency naming that release; a release that is not in the
table at all is also blocked (it needs an explicit, evidence-backed entry). Neither case
ever falls forward to the newest tag. `v1.8.0` is the only real tag that applies: the
`8.2.RC1` / `8.3.RC1` "tags" this catalog used to record were CANN release names.
The build is upstream's: `bash scripts/build.sh` (A2/A3), `bash scripts/build.sh -soc_type
Ascend950` (950) and `bash scripts/build.sh -python_extension` for the Python wheel
(`dist/cann_shmem-*.whl`).

### Isolated environments

Dependency families that install the **same module name** cannot share an interpreter:

| Environment | Provides | Checkout directory | Conflicts with |
|---|---|---|---|
| `base` | framework, CANN extensions, SHMEM, FSDPTurbo, MegaMoE, DeepGEMM, vllm-ascend, vendored ascendep (no Megatron, no MindSpeed) | one per source | - |
| `deep_ep_lueelu` | `deep_ep` + `deep_ep_experimental` from lueelu/DeepEP @83252a5 (distribution `ascend-deepep`) | `DeepEP` | `deep_ep_sglang` |
| `deep_ep_sglang` | `deep_ep` from sgl-kernel-npu @458e72ca (`python/deep_ep`, distribution `deep_ep`) | `sgl-kernel-npu` | `deep_ep_lueelu` |
| `moonep_npu` | `moonep` + `npu_patch` from MoonEP `dev_npu` @b4127ba | `MoonEP_dev_npu` | `moonep_dedup` |
| `moonep_dedup` | `moonep` + `npu_patch` from MoonEP `dev_server_dedup` @d8495c4 | `MoonEP_dev_server_dedup` | `moonep_npu` |
| `megatron_core` | `megatron` = Megatron Core 0.20.0 (tag `core_v0.20.0` @685fb8bd) | `Megatron-LM-0.20.0` | `mindspeed` |
| `mindspeed` | `mindspeed` @81570f17 + `megatron-mindspeed` = Megatron Core 0.12.1 (tag `core_v0.12.1` @a845aa7e) | `MindSpeed`, `Megatron-LM-r0.12.1` | `megatron_core` |

The two MoonEP branches are two *commits of the same repository*, so they are two
directories as well as two environments: with one shared `MoonEP` directory `pip install
-e` would point at whichever branch was checked out last, and the result would not say
which. `tests/dependencies/test_source_catalog.py` fails if a directory is claimed with
two different commits. The two Megatron revisions are the same story one level up: the
module name (`megatron`) *and* the distribution name (`megatron-core`) are identical at
both commits, so `megatron_core` and `mindspeed` are two venvs, two directories and two
manifest entries (`megatron`, `megatron-mindspeed`). `base` installs neither, so
`import megatron` can only be the family's own pin. Moving a MindSpeed operator into
`megatron_core` (or the reverse) silently changes which revision the case measured, which
is why `dependencies/environments/map.yaml` names the environment per operator and
`python scripts/dependency_audit.py` fails when the manifest, the map and the operator
registry disagree.

`environments/map.yaml` assigns every operator to one environment
(`common/registry.py::Operator.environment`). The installer creates an isolated
environment with its own venv under `$EP_ENV_ROOT` and installs into *that* interpreter;
the doctor's `environment.isolation` check fails when two conflicting families are
importable in one interpreter, because that is how a run silently measures the wrong
implementation.


The L0 native bridges (`libl0_transport_bridge.so`, `libl0_mem.so`,
`libep_l0_udma.so`) are built from `baselines/l0/*/native/` in this repository;
`libl0_transport_bridge.so` is what turns `LINK-001..011` from
`dependency_missing` into measurements.

### BLOCKED: ASC-COMM kernels

`kernels/asc_comm/` exists, but its data planes cannot be built here:

1. the device programs are not written (`aiv/write_nbi/kernel.cpp`,
   `ccu/dsl/kernel.cpp`); `build.sh` warns and the manifest records
   `built: false`, or fails outright with `--strict`;
2. the CANN **ASC-COMM toolchain** (toolkit headers plus the CCU DSL frontend) is
   not available on any reachable host, and `ASCEND_HOME_PATH` is unset.

That is recorded three times on purpose: in `manifest.yaml`
(`asc-comm-kernels.install_reason`), in `system/asc_comm.yaml` (`status: blocked`
plus a `blockers:` list with `clears_when` for each), and in the doctor's matrix,
where `l0_transport` and `l0_overlap` list `asc-comm-kernels` as a missing
dependency. The installer exits non-zero with the same text.

The project owns its artifact contract, and the doctor reads it rather than
guessing filenames: `build/manifest.json` (written only after the link step) names
the library per engine, `build/libasc_comm_kernels.so` is the artifact, and
`baselines/l0/transport/kernel_artifacts.py` additionally resolves the ABI symbols
from `common/abi.h` before a transport case may use it.

## Multinode

```sh
bash scripts/install_deps.sh --profile multinode --yes   # --yes allows sudo for openmpi-bin
python scripts/check_environment.py
```

MPI is a package; the rest of the D category is deployment state that this
repository must not set from an installer: `MASTER_ADDR`, `MASTER_PORT`,
`ASCEND_RT_VISIBLE_DEVICES`, `HCCL_IF_BASE_PORT`, and the `HCCL_*` configuration.
`check_environment.py` prints the environment the launcher will actually inherit
and the `LD_LIBRARY_PATH` coverage that decides whether `libhccl.so` resolves.

The doctor identifies the MPI *implementation* (`Open MPI` / `MPICH/Hydra` /
`Intel MPI`) and its version. `command -v mpirun` is not treated as evidence: the
hostfile syntax and the binding flags differ per implementation.

## Profiling

```sh
bash scripts/install_deps.sh --profile profiling
python -m scripts.doctor --profile profiling
```

`msprof` and `hccl_test` ship inside a CANN release and are **not installable from
a container**. The installer prints the exact host step and only installs the
build toolchain (`cmake`, `g++`) -- and only with `--yes` for the root step.

## The host boundary (never installed here)

A driver is kernel code; a device node is a kernel object; HCCL/HCOMM/msprof/hccl_test
are toolkit components compiled against that driver. None of them can be installed
from inside a container, and a copy inside the container shadows the host's
libraries -- which is worse than a clear failure.

| Host component | Manual step (printed by the installer, never run) |
|---|---|
| NPU driver + firmware | `Ascend-hdk-<soc>-npu-driver_<ver>_linux-<arch>.run --full`, then firmware, then reset; `npu-smi info` must list every chip |
| CANN toolkit (+ kernels package) | `Ascend-cann-toolkit_<ver>_linux-<arch>.run --install`, `source /usr/local/Ascend/ascend-toolkit/set_env.sh` |
| Device permissions | on the host: `usermod -aG HwHiAiUser <user>`; container: `--device=/dev/davinci0 --device=/dev/davinci_manager --device=/dev/devmm_svm` |
| npu-smi / ccec / msprof | come with the driver and toolkit under `/usr/local/Ascend` |
| hccl_test | build CANN oam-tools on the host, then `export EP_HCCL_TEST_BINARY=.../alltoall_test` |
| `MASTER_*` / `HCCL_*` | set per deployment in the launch script |

`LD_LIBRARY_PATH` is the only mechanism that makes `libhccl.so` and `libhcomm.so`
visible to `ctypes` and to torch. `ctypes.util.find_library` does not consult it on
every platform, which is why the doctor scans `LD_LIBRARY_PATH` explicitly and
reports the coverage rather than the value.

## Availability matrix

The doctor computes this per host. This is the **static dependency map** (who needs
what) plus the expected verdict on the CPU-only machine this module was developed
on, so a reader can tell "expected" from "broken".

| Capability group | Needs (beyond category A) | CPU-only host | On a documented Ascend node |
|---|---|---|---|
| `l0_memory` (MEM-001..004) | L0 memory bridge | **blocked** (`l0-native-bridges`) | available once `libl0_mem.so` is built |
| `l0_transport` (LINK-001..013) | driver, CANN, torch_npu, HCCL, HCOMM, AscendC, SHMEM, ASC-COMM kernels, bridges, MPI, RDMA, /dev/shm | **blocked** (13 deps) | **degraded** until the ASC-COMM toolchain exists |
| `l0_collectives` (EXEC-001..006) | driver, CANN, torch_npu, HCCL, HCOMM, hccl_test, device permissions | **blocked** | available |
| `l0_hardware` (HW-001..006) | driver, CANN, torch_npu, HCCL, device permissions | **blocked** | available |
| `l0_compute` (HW-010..011) | driver, CANN, torch_npu, device permissions | **blocked** | available |
| `l0_overlap` (OVERLAP-001..009) | as transport + msprof | **blocked** | **degraded** (ASC-COMM) |
| `l0_topology` | driver, CANN, torch_npu, npu-smi, device permissions | **blocked** | available |
| `l0_verification` | -- (category A only) | available | available |
| `profiling` | driver, CANN, torch_npu, npu-smi, msprof, device permissions | **blocked** | available |
| `reporting` | pandas*, matplotlib* | **degraded** (pandas optional) | degraded or available |
| `multinode` | as l0_collectives + MPI, deployment env, HCCL config, RDMA | **blocked** | available after the deployment exports its variables |
| `operator:allgather_hccl`, `operator:alltoall_hccl` | -- (category A only; CPU/Gloo path) | available | available |
| the other 34 `operator:*` groups | driver, CANN, torch_npu, HCCL, device permissions, plus their runtime (ascendep checkout, DeepEP fork, MoonEP, ops-transformer, sgl-kernel-npu, ...) | **blocked** | available when that runtime is installed |

Read it as: **`blocked` on the CPU-only host is the expected result**, not a
regression. `--profile cpu` is the profile that must come back green there.

## Status vocabulary

| Status | Meaning | Effect on the matrix |
|---|---|---|
| `pass` | present and usable; the evidence quotes what was read | `available` |
| `warn` | present but not ideal (version outside the pin, optional dependency absent, partial build) | `degraded` |
| `fail` | absent or unusable | `blocked` |
| `skip` | the probe cannot decide (unknown check type, or the pairing cannot be compared because nothing is installed) | `degraded` |

A missing dependency is **never** `pass` and **never** `skip`; `skip` is not a way
to be green. Matrix statuses are only `available`, `degraded` and `blocked`.

## Keeping it correct

```sh
python -m pytest tests/dependencies tests/operators_vendor -q
python scripts/source_catalog.py --check       # third_party/sources.yaml == the manifest
python scripts/fetch_third_party.py --check    # the checkouts are at the pinned commits
python scripts/vendor_ascendep.py --check
python scripts/dependency_report.py            # per-operator readiness
```

* `test_doctor.py` asserts host-independent invariants: a dependency the probe
  could not find is never `pass`, `available` means every listed dependency
  passed, the status vocabulary is closed, and the CLI JSON round-trips.
* `test_manifest_consistency.py` asserts the three representations agree: every
  requirement pin appears in the catalog with the same version, `pip` entries are
  installable while host-provided ones never are (and always carry the manual
  step), every check type has a prober, and the system descriptors only reference
  dependency ids that exist.
* `test_dependency_catalog.py` asserts the self-contained contract: the ownership model,
  an immutable pin for every installable dependency, no `ascendep-checkout`, symmetric
  conflicts across isolated environments, no undeclared module in any operator's import
  closure, an installable plan for every profile, `--offline` producing no fetch step, the
  installer owning no URL, and the vendored tree failing closed when tampered with.
* `test_source_catalog.py` proves the generated catalogue equals what the manifest derives
  (`--check` passes, a tampered copy is `STALE_CATALOG`), that no two dependencies with
  different commits share a checkout directory, and that the two MoonEP branches keep
  distinct `(source_id, commit, directory, environment)` rows.
* `test_offline_sources.py` builds a cache out of real git repositories and runs the real
  planner: no fetch/clone/download step, each MoonEP environment resolving to its own
  commit, and a cache at the wrong commit reported as a blocked dependency naming the
  expected commit.
* `test_source_verification.py` proves a pin is verified against `git rev-parse HEAD`: a
  matching full commit passes, a wrong commit and a short SHA fail, and a release tag is
  resolved inside the checkout before it is compared.
* `test_shmem_mapping.py` keeps `shmem_compatibility`, the `shmem` pin and the installer's
  decision in agreement: `v1.8.0` = `ed07fa68…`, CANN 8.2.RC1 blocked, 8.3.RC1+ scheduled.
* `test_dependency_environments.py` proves a module name owned by two dependencies never
  lands in one interpreter, and that every environment is declared under
  `dependencies/environments/`.
* `test_vendored_ascendep.py` proves the adapter tree resolves without
  `EP_ASCENDEP_ROOT`, and that the manifest digests match every vendored file.

When adding a dependency:

1. add it to `manifest.yaml` with `ownership`, `pin`, `install_spec`, `modules`,
   `environment`, `conflicts`, `check` and `required_by`, and give a source build a stable
   `source_id` naming its checkout;
2. pin a requirement in `python/*.txt` when it is a wheel, or a full commit/tag when it is
   a source build -- an unpinned installable entry is a catalog error, and a short SHA is
   refused by the generator;
3. put it in an environment: `base` if its modules are unique, a new isolated environment
   if it collides with another family (and add the operator mapping in
   `environments/map.yaml`);
4. give it its own `install_spec.source.directory` when it pins a commit that another
   dependency already holds -- one directory, one commit;
5. run `python scripts/source_catalog.py --write` so the generated catalogue and the
   manifest stay one statement, then `python scripts/dependency_plan.py --profile all` and
   the test suite; the plan is the proof that the entry is actually installable.

When adding an operator: add it to `operators/registry.yaml` **and** to
`environments/map.yaml`. The closure test then requires every module it imports to be
declared by some dependency; an undeclared import is a catalog error, not a warning.

When adding a benchmark family: add a `capability_groups` entry and list it in the
`required_by` of every dependency it needs -- an unlisted token is a catalog error that the
tests catch.
