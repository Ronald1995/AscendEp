"""SHMEM's version mapping: a real release tag, a real commit, and a CANN floor.

The manifest used to record CANN release names (``8.2.RC1``, ``8.3.RC1``) as if they were
SHMEM release tags.  Upstream has no such tags, so the pin resolved to nothing, and
``8.2.RC1`` was recorded as supported when SHMEM v1.8.0 needs CANN >= 8.3.RC1.

The evidence is upstream's own table (``gitcode.com/cann/shmem`` @ ``v1.8.0``,
``docs/quickstart.md`` section 4.3.1 "CANN 版本说明"), reproduced in the manifest's
``shmem_compatibility`` block.  These tests keep the block, the dependency pin and the
installer's decision in agreement.
"""
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[2]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from scripts import dependency_plan, doctor  # noqa: E402

#: The newest upstream tag and the object id it points at (git ls-remote, 2026-11-28).
V180 = "ed07fa687d1ca30e636b5a86e1e6ceba82d88535"


def _options():
    return {"offline": False, "source_cache": "/cache", "wheelhouse": None,
            "check_only": False, "environments": None}


def test_shmem_resolves_to_real_tag(manifest, entries, monkeypatch):
    compat = manifest["shmem_compatibility"]
    tags, by_cann = compat["tags"], compat["by_cann"]

    # The mapping only contains real upstream tags, and v1.8.0 is the one that resolved.
    assert set(tags) == {"v1.8.0"}
    assert tags["v1.8.0"]["commit"] == V180
    for name in tags:
        assert name.startswith("v"), f"{name} is a CANN release, not a SHMEM tag"
    assert "8.2.RC1" not in tags and "8.3.RC1" not in tags

    # by_cann and tags agree in both directions, and the CANN floor is the lowest row.
    assert set(by_cann) == {"8.2.RC1", "8.3.RC1", "8.5.0", "9.0.0", "9.1.0"}
    for cann, tag in by_cann.items():
        if tag is None:
            continue
        assert tag in tags, (cann, tag)
        assert cann in tags[tag]["cann"], (cann, tag)
    for tag, meta in tags.items():
        assert meta["cann_min"] in meta["cann"]
        assert meta["hdk_min"] == "25.2.3"
        assert "quickstart" in meta["evidence"]
        mapped = {cann for cann, value in by_cann.items() if value == tag}
        assert mapped == set(meta["cann"]), (tag, mapped)
    assert by_cann["8.2.RC1"] is None, "v1.8.0 needs CANN >= 8.3.RC1, so 8.2.RC1 is blocked"
    assert tags["v1.8.0"]["cann_min"] == "8.3.RC1"
    assert doctor.numeric_version("8.2.RC1") < doctor.numeric_version(
        tags["v1.8.0"]["cann_min"])

    # The dependency pin and the compatibility block are the same statement.
    shmem = entries["shmem"]
    assert shmem["pin"]["kind"] == "release_tag"
    assert shmem["pin"]["value"] == "v1.8.0"
    assert shmem["commit"] == V180
    assert shmem.get("commit_source") == "release_tag"
    assert shmem["supported_cann"] == tags["v1.8.0"]["cann"]
    assert "8.2.RC1" not in shmem["supported_cann"]
    # Upstream's documented build/install commands, not the invented ones.
    assert "bash scripts/build.sh -python_extension" in shmem["install"]
    assert "pip install --no-build-isolation ./dist/cann_shmem-*.whl" in shmem["install"]
    assert not any("./build/*.whl" in line for line in shmem["install"])

    # The resolver: CANN -> tag -> commit.
    def resolve(cann):
        return dependency_plan.resolve_cann_tag(shmem, manifest, cann)

    for cann in ("8.3.RC1", "8.5.0", "9.0.0", "9.1.0"):
        record = resolve(cann)
        assert record["status"] == "ok", record
        assert record["tag"] == "v1.8.0"
        assert record["commit"] == V180

    blocked = resolve("8.2.RC1")
    assert blocked["status"] == "blocked", blocked
    assert blocked["tag"] is None and blocked["commit"] is None
    assert "8.2.RC1" in blocked["reason"]

    # A CANN release the block does not know is a decision to make, not the newest tag.
    unmapped = resolve("9.2.1")
    assert unmapped["status"] == "cann-unmapped", unmapped
    assert unmapped["tag"] is None
    assert "9.2.1" in unmapped["reason"]

    unknown = resolve("")
    assert unknown["status"] == "cann-unknown", unknown
    assert unknown["tag"] is None

    # The plan applies it: blocked for 8.2.RC1 (never resolved forward), scheduled for
    # 8.3.RC1 with the tag *and* the commit it resolved to.
    monkeypatch.setattr(dependency_plan, "cann_version", lambda: "8.2.RC1")
    plan = dependency_plan.build_plan("communication", _options())
    blocked_ids = {item["dependency"]: item for item in plan["blocked"]}
    assert "shmem" in blocked_ids, "8.2.RC1 has no supported SHMEM release"
    assert blocked_ids["shmem"]["cause"] == "cann-blocked"
    assert "8.2.RC1" in blocked_ids["shmem"]["reason"]
    assert not [step for step in plan["steps"]
                if step["dependency"] == "shmem" and step["kind"] == "fetch"], \
        "a blocked mapping must not schedule a fetch"

    monkeypatch.setattr(dependency_plan, "cann_version", lambda: "8.3.RC1")
    plan = dependency_plan.build_plan("communication", _options())
    assert "shmem" not in {item["dependency"] for item in plan["blocked"]}
    fetch = [step for step in plan["steps"]
             if step["dependency"] == "shmem" and step["kind"] == "fetch"]
    assert len(fetch) == 1, fetch
    assert "v1.8.0" in fetch[0]["command"]
    assert V180 in fetch[0]["command"]
    assert fetch[0]["cann_mapping"]["tag"] == "v1.8.0"
    assert fetch[0]["pin"]["kind"] == "release_tag"
