"""Every source the install path fetches comes from GitCode, and every pin is a full SHA.

The A5 host cannot reach github.com, so a GitHub URL anywhere on the install path is a
deployment bug, not a preference.  Submodule URLs inside a pinned third-party checkout are
recorded explicitly: they are the one place this repository cannot rewrite, so they are
enumerated here instead of being hidden.
"""
import re

from scripts import source_catalog

FULL_SHA = re.compile(r"^[0-9a-f]{40}$")

#: Submodules whose upstream `.gitmodules` still points at github.com.  They are pinned in
#: the manifest (so the commit is reproducible) but an offline host needs the mirrors
#: staged separately; adding a name here is a conscious, reviewable exception.
GITHUB_SUBMODULES = {
    "triton-distributed-ascend": {
        "third-party/triton-ascend", "third-party/triton",
        "third-party/mori", "third-party/rocshmem",
    },
}


def test_no_source_url_points_at_github():
    catalogue = source_catalog.build()
    offenders = {name: entry["upstream"] for name, entry in catalogue["sources"].items()
                 if "github.com" in str(entry.get("upstream") or "")}
    assert offenders == {}, f"sources still fetched from GitHub: {offenders}"


def test_no_install_step_clones_from_github():
    catalogue = source_catalog.build()
    offenders = []
    for name, entry in catalogue["sources"].items():
        for command in [*(entry.get("install") or []), *(entry.get("build") or [])]:
            if "github.com" in str(command):
                offenders.append((name, command))
    assert offenders == [], f"install steps still clone from GitHub: {offenders}"


def test_every_enabled_source_has_a_full_commit_pin():
    catalogue = source_catalog.build()
    for name, entry in catalogue["sources"].items():
        if entry.get("status") == "unpinned":
            continue
        assert FULL_SHA.match(str(entry.get("commit"))), (name, entry.get("commit"))


def test_the_two_requested_pins_are_exact():
    catalogue = source_catalog.build()
    assert catalogue["sources"]["triton-distributed-ascend"]["commit"] == \
        "a7b51aa42f4000f9a47e66e66ea296431517a098"
    assert catalogue["sources"]["mega-moe-td"]["commit"] == \
        "ce559af3f65adeb1ed268f7bfbc7e26d99f8821b"


def test_submodules_are_recorded_at_full_shas():
    catalogue = source_catalog.build()
    for name, entry in catalogue["sources"].items():
        for path, commit in (entry.get("submodules") or {}).items():
            assert FULL_SHA.match(commit), (name, path, commit)


def test_github_submodules_are_declared_exceptions_only():
    catalogue = source_catalog.build()
    declared = {name: set((entry.get("submodules") or {}))
                for name, entry in catalogue["sources"].items()}
    for name, paths in GITHUB_SUBMODULES.items():
        assert paths <= declared.get(name, set()), (name, paths - declared.get(name, set()))
