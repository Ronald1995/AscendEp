# Third-party dependency audit

- generated: 2026-11-30T13:13:24+00:00
- deep (ahead/behind, commit dates): False
- sources audited: 14
- this report never changes a pin; candidates are written separately

| dependency | current pin | branch head | latest release | diff (a/b) | pin exists | status |
| --- | --- | --- | --- | --- | --- | --- |
| `cann-ops-transformer` | `8fbf1ffea0cf` | `f624c3e173f4` | v9.3.0-beta.1 `bf792a315334` | not measured | not checked | **PIN_UNVERIFIED** |
| `deep-ep` | `83252a54d236` | `5eab714f8cfc` | v1.0.0-beta.1 `89e19399260c` | not measured | not checked | **PIN_UNVERIFIED** |
| `deepgemm-ascend` | `3a35326271b0` | `fd5d22d85e17` | - | not measured | not checked | **PIN_UNVERIFIED** |
| `fsdp-turbo` | `474a39a4f367` | `118e5829d07e` | v26.2.0 `89ac6ef663e0` | not measured | not checked | **PIN_UNVERIFIED** |
| `mega-moe-td` | `ce559af3f65a` | `a33e6a9e45ad` | v0.2.0 `659292636539` | not measured | not checked | **PIN_UNVERIFIED** |
| `megatron-lm` | `685fb8bd9701` | `345d5164429c` | core_v0.20.1 `f7aa73b2d9cd` | not measured | not checked | **PIN_UNVERIFIED** |
| `megatron-lm-mindspeed` | `a845aa7e12b3` | `345d5164429c` | core_v0.20.1 `f7aa73b2d9cd` | not measured | not checked | **PIN_UNVERIFIED** |
| `mindspeed` | `81570f17ee09` | `3f2fb3701ea2` | v26.2.0_core_r0.18.0 `d0d5955ba445` | not measured | not checked | **PIN_UNVERIFIED** |
| `moonep-dev-npu` | `b4127baa1bec` | `b4127baa1bec` | - | not measured | not checked | **OK** |
| `moonep-dev-server-dedup` | `d8495c4745ba` | `d8495c4745ba` | - | not measured | not checked | **OK** |
| `sgl-kernel-npu` | `458e72caf6cd` | `214414c5e945` | 2026.9.8 `a5917f5472b4` | not measured | not checked | **PIN_UNVERIFIED** |
| `shmem` | `ed07fa687d1c` | `4565bf1a15a4` | v1.8.0 `ed07fa687d1c` | not measured | not checked | **RELEASE_PINNED** |
| `triton-distributed-ascend` | `a7b51aa42f40` | `50162c109cc7` | - | not measured | not checked | **PIN_UNVERIFIED** |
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

- pin differs from the branch head; ahead/behind not measured (no --deep)
- recommendation: re-run with --deep to compare the pin against the branch

### `megatron-lm` - PIN_UNVERIFIED

- pin differs from the branch head; ahead/behind not measured (no --deep)
- recommendation: re-run with --deep to compare the pin against the branch

### `megatron-lm-mindspeed` - PIN_UNVERIFIED

- pin differs from the branch head; ahead/behind not measured (no --deep)
- recommendation: re-run with --deep to compare the pin against the branch

### `mindspeed` - PIN_UNVERIFIED

- pin differs from the branch head; ahead/behind not measured (no --deep)
- recommendation: re-run with --deep to compare the pin against the branch

### `sgl-kernel-npu` - PIN_UNVERIFIED

- pin differs from the branch head; ahead/behind not measured (no --deep)
- recommendation: re-run with --deep to compare the pin against the branch

### `shmem` - RELEASE_PINNED

- pin is a release commit; the branch has moved past it
- recommendation: no upgrade needed unless the branch carries a fix the release lacks

### `triton-distributed-ascend` - PIN_UNVERIFIED

- pin differs from the branch head; ahead/behind not measured (no --deep)
- recommendation: re-run with --deep to compare the pin against the branch

### `vllm-ascend` - PIN_UNVERIFIED

- pin differs from the branch head; ahead/behind not measured (no --deep)
- recommendation: re-run with --deep to compare the pin against the branch
