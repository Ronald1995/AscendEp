# third_party: the one place pinned checkouts live

The A5 host cannot reach GitHub or GitCode. Everything this project needs from upstream
therefore has to be brought over and **verified**, never assumed.

This directory is also the **single source cache**: `fetch_third_party.py --fetch`
populates it, `dependency_plan.py` reads it, `install_deps.sh` executes that plan, and
`--source-cache` / `$EP_SOURCE_CACHE` overrides the location when the cache is mounted
somewhere else. There is no second `~/.cache` copy to keep in sync.

## Layout

```
ascend_ep/
├── third_party/
│   ├── sources.yaml            # GENERATED from dependencies/manifest.yaml -- do not edit
│   ├── megatron-lm/            # gitignored checkout at the pinned commit
│   ├── MoonEP_dev_npu/         # MoonEP dev_npu        (b4127ba) -> environment moonep_npu
│   ├── MoonEP_dev_server_dedup/# MoonEP dev_server_dedup (d8495c4) -> environment moonep_dedup
│   ├── shmem/                  # SHMEM v1.8.0          (ed07fa68)
│   └── …
└── packages/
    ├── envs/                   # the four isolated interpreters (env_manager.py --create)
    ├── wheelhouse/             # TUNA wheels downloaded on a networked machine
    └── native/                 # build artefacts collected for transfer
```

Only `sources.yaml`, this README and the `.gitignore` are tracked; the checkouts and the
artefacts are data.

## sources.yaml is generated

`ascend_ep/ep/04_scripts/dependencies/manifest.yaml` is the authority. The catalogue is
derived from it:

```bash
cd ascend_ep/ep/04_scripts
python scripts/source_catalog.py --check     # exit 1 + a field-level diff when stale
python scripts/source_catalog.py --write     # regenerate this file
python scripts/source_catalog.py --json      # the same data, for automation
```

Every entry carries the full commit `git rev-parse HEAD` must print, the upstream URL, the
checkout directory, the environment and the modules it provides. `dependency` names the
checkout and `dependencies` lists every dependency id installed from it, so a shared
checkout (`deep-ep` + `deep-ep-experimental`) is visible instead of implied.

The generator enforces two rules that this repository has already violated once each:

* **one directory holds one commit** -- the two MoonEP branches are `MoonEP_dev_npu`
  (dev_npu, `b4127ba`) and `MoonEP_dev_server_dedup` (dev_server_dedup, `d8495c4`),
  because `pip install -e` follows the directory, not the pin;
* **a release tag is recorded with the commit it resolved to** -- `shmem` is tag `v1.8.0`
  **and** commit `ed07fa68…`, and there is no `8.2.RC1` tag to pin (that was a CANN
  release name written down as a tag).

## Populate it

On a machine with network (the Windows workstation is fine):

```bash
cd ascend_ep/ep/04_scripts
python scripts/fetch_third_party.py --fetch                 # into ascend_ep/third_party/
python scripts/fetch_third_party.py --fetch --only shmem,deep-ep
```

Then copy `ascend_ep/third_party/` to the target host and verify there:

```bash
python scripts/fetch_third_party.py --check             # exit 1 if anything is off
python scripts/fetch_third_party.py --record-licenses   # the licence each tree carries
python scripts/source_catalog.py --check                # the catalogue still matches
```

The complete offline chain, from the networked machine to the measurement:

```
networked machine:  python scripts/fetch_third_party.py --fetch
        -> ascend_ep/third_party/            (bytes, one directory per commit)
        -> copy that directory to the A5 host
offline host:       bash scripts/install_deps.sh --offline [--source-cache <dir>]
        -> python scripts/dependency_plan.py --offline   (verifies the cache; no clone,
                                                          no fetch, no pip download)
        -> python -m scripts.doctor --profile <name>      (the verdict belongs to the doctor)
        -> benchmark
```

## What "verified" means here

* `--check` compares `git rev-parse HEAD` with the catalogue's **full** 40-hex commit. A
  short sha is not accepted anywhere in this system, and a checkout at another commit is
  `COMMIT_MISMATCH`, never "close enough".
* An entry pinned by release tag (`shmem` → `v1.8.0`) is **resolved inside the checkout**
  (`git rev-parse refs/tags/v1.8.0^{commit}`) and the resolved commit is compared with the
  commit the catalogue records (`ed07fa68…`). A tag the checkout does not contain is
  `TAG_UNRESOLVED`.
* The generated catalogue itself is verified: if `sources.yaml` no longer matches what the
  manifest derives, `fetch_third_party.py --check` reports `STALE_CATALOG` and exits 1
  rather than trusting either copy.
* `triton-distributed-ascend` has no pin yet and reports `UNPINNED` instead of pretending
  it matches.
* A missing tree is `MISSING`, a different commit is `COMMIT_MISMATCH`, and neither is
  ever reported as present.

## What must NOT be here

`hccl`, `hcomm`, the driver, CANN, `npu-smi` and the compiler toolchain come from the
host/CANN. `sources.yaml` derives its `system_provided` list from every dependency with
`ownership: host`, so nobody vendors them, and the project never reinstalls or replaces
them.

## Cross-machine rules

* Pure-Python wheels may be downloaded on Windows for the target's CPython 3.12 /
  AArch64 ABI, but a Windows `site-packages` must never be copied to A5.
* Any Ascend native extension must be built on A5. A Windows DLL is not an Ascend kernel.
* Ordinary Python dependencies do not travel through Windows: A5 reaches TUNA
  directly.
