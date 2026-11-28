# Third-party dependency audit

- generated: 2026-11-28T07:27:33+00:00
- deep (ahead/behind, commit dates): False
- sources audited: 12
- this report never changes a pin; candidates are written separately

| dependency | current pin | branch head | latest release | diff (a/b) | pin exists | status |
| --- | --- | --- | --- | --- | --- | --- |
| `cann-ops-transformer` | `68a67e130417` | `b65cef3c511b` | v9.3.0-beta.1 `bf792a315334` | not measured | not checked | **PIN_UNVERIFIED** |
| `deep-ep` | `83252a54d236` | `5eab714f8cfc` | v1.0.0-beta.1 `89e19399260c` | not measured | not checked | **PIN_UNVERIFIED** |
| `deepgemm-ascend` | `3a35326271b0` | `fd5d22d85e17` | - | not measured | not checked | **PIN_UNVERIFIED** |
| `fsdp-turbo` | `474a39a4f367` | `110f2775d224` | v26.2.0 `89ac6ef663e0` | not measured | not checked | **PIN_UNVERIFIED** |
| `mega-moe-td` | `08873a62feb0` | `08873a62feb0` | v0.2.0 `659292636539` | not measured | not checked | **PIN_UNVERIFIED** |
| `megatron-lm` | `baf94af3c667` | `345d5164429c` | core_v0.20.1 `f7aa73b2d9cd` | not measured | not checked | **PIN_UNVERIFIED** |
| `mindspeed` | `3f2fb3701ea2` | `3f2fb3701ea2` | v26.2.0_core_r0.18.0 `d0d5955ba445` | not measured | not checked | **PIN_UNVERIFIED** |
| `moonep-dev-npu` | `b4127baa1bec` | `b4127baa1bec` | - | not measured | not checked | **PIN_UNVERIFIED** |
| `moonep-dev-server-dedup` | `d8495c4745ba` | `d8495c4745ba` | - | not measured | not checked | **PIN_UNVERIFIED** |
| `shmem` | `ed07fa687d1c` | `2d49bf002728` | v1.8.0 `ed07fa687d1c` | not measured | not checked | **RELEASE_PINNED** |
| `triton-distributed-ascend` | - | - | - | not measured | not checked | **UNPINNED** |
| `vllm-ascend` | `0f63cfa1a522` | `100d6cd60edb` | v0.32.0rc1 `24487f4f48ee` | not measured | not checked | **PIN_UNVERIFIED** |

## Reasons

### `cann-ops-transformer` - PIN_UNVERIFIED

- pin differs from the branch head; ahead/behind not measured (no --deep)
- recommendation: re-run with --deep to compare the pin against the branch

### `deep-ep` - PIN_UNVERIFIED

- pin differs from the branch head; ahead/behind not measured (no --deep)
- recommendation: re-run with --deep to compare the pin against the branch

### `deepgemm-ascend` - PIN_UNVERIFIED

- pin differs from the branch head; ahead/behind not measured (no --deep)
- recommendation: re-run with --deep to compare the pin against the branch

### `fsdp-turbo` - PIN_UNVERIFIED

- pin differs from the branch head; ahead/behind not measured (no --deep)
- recommendation: re-run with --deep to compare the pin against the branch

### `mega-moe-td` - PIN_UNVERIFIED

- pin existence not measured (no --deep)
- recommendation: re-run with --deep

### `megatron-lm` - PIN_UNVERIFIED

- pin differs from the branch head; ahead/behind not measured (no --deep)
- recommendation: re-run with --deep to compare the pin against the branch

### `mindspeed` - PIN_UNVERIFIED

- pin existence not measured (no --deep)
- recommendation: re-run with --deep

### `moonep-dev-npu` - PIN_UNVERIFIED

- pin existence not measured (no --deep)
- recommendation: re-run with --deep

### `moonep-dev-server-dedup` - PIN_UNVERIFIED

- pin existence not measured (no --deep)
- recommendation: re-run with --deep

### `shmem` - RELEASE_PINNED

- pin is a release commit; the branch has moved past it
- recommendation: no upgrade needed unless the branch carries a fix the release lacks

### `triton-distributed-ascend` - UNPINNED

- the catalogue records no commit for this source
- recommendation: pin a commit before the dependency is enabled

### `vllm-ascend` - PIN_UNVERIFIED

- pin differs from the branch head; ahead/behind not measured (no --deep)
- recommendation: re-run with --deep to compare the pin against the branch
