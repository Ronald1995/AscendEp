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
#: Submodules that still point at github.com and are therefore *not* recorded: the
#: catalogue only pins what GitCode can serve.  They are an offline blocker, documented in
#: the entry's notes.
GITHUB_ONLY_SUBMODULES = {
    "triton-distributed-ascend": {
        "3rdparty/triton-ascend", "3rdparty/triton",
        "3rdparty/mori", "3rdparty/rocshmem",
    },
}


#: Whole checkouts whose only verified home is github.com.  A GitCode mirror was probed and
#: does not exist (both `gitcode.com/Ronald1995/sgl-kernel-npu` and
#: `gitcode.com/sgl-project/sgl-kernel-npu` answer 403 / not found), so the verified upstream
#: commit is the pin and the entry's notes must say that an offline host needs it staged.
#: Adding a name here is a conscious, reviewable exception -- not a silent GitHub fallback.
GITHUB_ONLY_SOURCES = {
    "sgl-kernel-npu": "no GitCode mirror exists; upstream GitHub commit is the verified pin",
}


def test_no_source_url_points_at_github():
    catalogue = source_catalog.build()
    offenders = {name: entry["upstream"] for name, entry in catalogue["sources"].items()
                 if "github.com" in str(entry.get("upstream") or "")
                 and name not in GITHUB_ONLY_SOURCES}
    assert offenders == {}, f"sources still fetched from GitHub: {offenders}"


def test_github_only_sources_are_documented():
    catalogue = source_catalog.build()
    for name, reason in GITHUB_ONLY_SOURCES.items():
        entry = catalogue["sources"][name]
        assert "github.com" in str(entry["upstream"]), name
        # The notes must explain the exception and the offline implication, not just exist.
        assert "GitCode" in str(entry.get("notes") or ""), (name, reason)


def test_no_install_step_clones_from_github():
    catalogue = source_catalog.build()
    offenders = []
    for name, entry in catalogue["sources"].items():
        if name in GITHUB_ONLY_SOURCES:
            continue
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


def test_github_only_submodules_are_documented_not_pinned():
    catalogue = source_catalog.build()
    entries = {name: entry for name, entry in catalogue["sources"].items()}
    for name, paths in GITHUB_ONLY_SUBMODULES.items():
        entry = entries[name]
        recorded = set(entry.get("submodules") or {})
        assert recorded.isdisjoint(paths), (name, recorded & paths)
        for path in paths:
            assert path in str(entry.get("notes") or ""), (name, path)
