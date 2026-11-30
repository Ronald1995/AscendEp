# Third-party dependency audit

- generated: 2026-11-30T16:38:10+00:00
- deep (ahead/behind, commit dates): True
- sources audited: 15
- this report never changes a pin; candidates are written separately

| dependency | current pin | branch head | latest release | diff (a/b) | pin exists | status |
| --- | --- | --- | --- | --- | --- | --- |
| `cann-ops-transformer` | `8fbf1ffea0cf` | `646907a4e60f` | v9.3.0-beta.1 `bf792a315334` | 530/3071 | yes | **DIVERGED** |
| `cann-ops-transformer-legacy` | `68a67e130417` | `646907a4e60f` | v9.3.0-beta.1 `bf792a315334` | 0/310 | yes | **LAGGING** |
| `deep-ep` | `83252a54d236` | `5eab714f8cfc` | v1.0.0-beta.1 `89e19399260c` | 0/10 | yes | **LAGGING** |
| `deepgemm-ascend` | `3a35326271b0` | `fd5d22d85e17` | - | 0/3 | yes | **LAGGING** |
| `fsdp-turbo` | `474a39a4f367` | `118e5829d07e` | v26.2.0 `89ac6ef663e0` | 0/23 | yes | **LAGGING** |
| `mega-moe-td` | `ce559af3f65a` | `a33e6a9e45ad` | v0.2.0 `659292636539` | 0/217 | yes | **LAGGING** |
| `megatron-lm` | `685fb8bd9701` | `345d5164429c` | core_v0.20.1 `f7aa73b2d9cd` | 11/493 | yes | **DIVERGED** |
| `megatron-lm-mindspeed` | `a845aa7e12b3` | `345d5164429c` | core_v0.20.1 `f7aa73b2d9cd` | 81/4512 | yes | **DIVERGED** |
| `mindspeed` | `81570f17ee09` | `3f2fb3701ea2` | v26.2.0_core_r0.18.0 `d0d5955ba445` | 19/96 | yes | **DIVERGED** |
| `moonep-dev-npu` | `b4127baa1bec` | `b4127baa1bec` | - | 0/0 | yes | **OK** |
| `moonep-dev-server-dedup` | `d8495c4745ba` | `d8495c4745ba` | - | 0/0 | yes | **OK** |
| `sgl-kernel-npu` | `458e72caf6cd` | `214414c5e945` | 2026.9.8 `a5917f5472b4` | 0/11 | yes | **LAGGING** |
| `shmem` | `ed07fa687d1c` | `246d0381f0aa` | v1.8.0 `ed07fa687d1c` | 0/55 | yes | **RELEASE_PINNED** |
| `triton-distributed-ascend` | `a7b51aa42f40` | `50162c109cc7` | - | 0/10 | yes | **LAGGING** |
| `vllm-ascend` | `0f63cfa1a522` | `100d6cd60edb` | v0.32.0rc1 `24487f4f48ee` | 0/119 | yes | **LAGGING** |

## Reasons

### `cann-ops-transformer` - DIVERGED

- pin and branch diverged (ahead 530, behind 3071)
- recommendation: compare the diverged history before choosing a candidate

### `cann-ops-transformer-legacy` - LAGGING

- pin is 310 commit(s) behind the branch head
- recommendation: evaluate the newer commits as an upgrade candidate; do not move the pin without a validated build and benchmark

### `deep-ep` - LAGGING

- pin is 10 commit(s) behind the branch head
- recommendation: evaluate the newer commits as an upgrade candidate; do not move the pin without a validated build and benchmark

### `deepgemm-ascend` - LAGGING

- pin is 3 commit(s) behind the branch head
- recommendation: evaluate the newer commits as an upgrade candidate; do not move the pin without a validated build and benchmark

### `fsdp-turbo` - LAGGING

- pin is 23 commit(s) behind the branch head
- recommendation: evaluate the newer commits as an upgrade candidate; do not move the pin without a validated build and benchmark

### `mega-moe-td` - LAGGING

- pin is 217 commit(s) behind the branch head
- recommendation: evaluate the newer commits as an upgrade candidate; do not move the pin without a validated build and benchmark

### `megatron-lm` - DIVERGED

- pin and branch diverged (ahead 11, behind 493)
- recommendation: compare the diverged history before choosing a candidate

### `megatron-lm-mindspeed` - DIVERGED

- pin and branch diverged (ahead 81, behind 4512)
- recommendation: compare the diverged history before choosing a candidate

### `mindspeed` - DIVERGED

- pin and branch diverged (ahead 19, behind 96)
- recommendation: compare the diverged history before choosing a candidate

### `sgl-kernel-npu` - LAGGING

- pin is 11 commit(s) behind the branch head
- recommendation: evaluate the newer commits as an upgrade candidate; do not move the pin without a validated build and benchmark

### `shmem` - RELEASE_PINNED

- pin is a release commit; the branch has moved past it
- recommendation: no upgrade needed unless the branch carries a fix the release lacks

### `triton-distributed-ascend` - LAGGING

- pin is 10 commit(s) behind the branch head
- recommendation: evaluate the newer commits as an upgrade candidate; do not move the pin without a validated build and benchmark

### `vllm-ascend` - LAGGING

- pin is 119 commit(s) behind the branch head
- recommendation: evaluate the newer commits as an upgrade candidate; do not move the pin without a validated build and benchmark
