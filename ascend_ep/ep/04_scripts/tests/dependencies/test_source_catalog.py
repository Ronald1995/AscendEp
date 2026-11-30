"""The catalogue is derived from the manifest, and one commit owns one checkout.

Two failures this file exists to prevent, both of which this repository shipped:

* ``third_party/sources.yaml`` said something different from
  ``dependencies/manifest.yaml`` and nothing noticed;
* four MoonEP dependencies shared one checkout directory while pinning two different
  commits, so ``pip install -e`` installed whichever branch had been checked out last.
"""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parents[4]
SOURCES = PACKAGE / "third_party" / "sources.yaml"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from scripts import fetch_third_party, source_catalog  # noqa: E402


def _source_pin(entry):
    return ((entry.get("install_spec") or {}).get("source") or {})


def _effective_commit(entry):
    pin = _source_pin(entry).get("pin") or {}
    if pin.get("kind") == "commit":
        return pin.get("value")
    if pin.get("kind") == "release_tag":
        return pin.get("commit") or entry.get("commit")
    return None


# --------------------------------------------------------------- generated file ---

def test_source_catalog_matches_manifest(manifest, tmp_path, monkeypatch):
    """``--check`` on the checked-in file passes; a tampered copy is STALE_CATALOG."""
    record = source_catalog.check(manifest)
    assert record["state"] == source_catalog.FRESH, record["diffs"]

    # Regenerating reproduces the checked-in file, banner and all (line endings aside:
    # this repository is checked out with CRLF on Windows and LF elsewhere).
    rendered = source_catalog.render(manifest)
    assert rendered.startswith(source_catalog.HEADER)
    on_disk = SOURCES.read_text(encoding="utf-8")
    assert source_catalog.normalise(rendered) == source_catalog.normalise(on_disk)

    # The CLI contract: exit 0 when fresh, 1 + a field-level diff when stale.
    assert source_catalog.main(["--check"]) == 0

    tampered = tmp_path / "sources.yaml"
    text = on_disk.replace("directory: MoonEP_dev_npu", "directory: MoonEP")
    assert text != on_disk, "the fixture did not tamper with anything"
    tampered.write_text(text, encoding="utf-8")
    stale = source_catalog.check(manifest, tampered)
    assert stale["state"] == source_catalog.STALE_CATALOG
    assert any("moonep-dev-npu" in line and "directory" in line for line in stale["diffs"]), \
        stale["diffs"]
    assert source_catalog.main(["--check", "--out", str(tampered)]) == 1

    assert source_catalog.check(manifest, tmp_path / "absent.yaml")["state"] == \
        source_catalog.MISSING

    # fetch_third_party.py reports the same thing instead of trusting either copy: it acts
    # on the manifest-derived catalogue and flags the on-disk file as stale.
    catalogue = fetch_third_party.build_catalogue(manifest)
    monkeypatch.setattr(fetch_third_party, "CATALOGUE", tampered)
    state = fetch_third_party.catalogue_state(catalogue, None, manifest)
    assert state["state"] == fetch_third_party.STALE_CATALOG
    assert catalogue["sources"]["moonep-dev-npu"]["directory"] == "MoonEP_dev_npu"


def test_a_short_sha_cannot_be_generated_into_the_catalogue(manifest):
    """A short SHA is not a pin, and the generator refuses to write one.

    Uses a `commit`-pinned dependency on purpose: `megatron` is a `release_tag` pin now
    (the tag resolves to the commit), so truncating its pin value would shorten a tag
    name, not a commit id.
    """
    broken = deepcopy(manifest)
    for entry in broken["dependencies"]:
        if entry["id"] == "fsdp-turbo":
            entry["install_spec"]["source"]["pin"]["value"] = entry["pin"]["value"][:7]
    with pytest.raises(source_catalog.SourceCatalogError, match="40-hex"):
        source_catalog.build(broken)


# ---------------------------------------------------- one checkout, one commit ---

def test_unique_checkout_for_conflicting_pins(manifest, entries):
    """No two dependencies with *different* commits share a checkout directory."""
    by_directory = {}
    for entry in manifest["dependencies"]:
        source = _source_pin(entry)
        directory = source.get("directory")
        if not directory or str(source.get("url") or "") in ("", "in-repo", "."):
            continue
        pin = (source.get("pin") or {}).get("kind")
        if pin == "in_repo":
            continue
        by_directory.setdefault(directory, {}).setdefault(_effective_commit(entry), []).append(
            entry["id"])
    collisions = {directory: pins for directory, pins in by_directory.items() if len(pins) > 1}
    assert collisions == {}, collisions
    assert source_catalog.checkout_collisions(manifest) == []

    # The same commit may be shared: one checkout, installed by two dependencies.
    shared = by_directory["DeepEP"]
    assert list(shared) == ["83252a54d2363734a706a7dd8368bebc3094af5a"]
    assert sorted(shared["83252a54d2363734a706a7dd8368bebc3094af5a"]) == \
        ["deep-ep", "deep-ep-experimental"]

    # The MoonEP branches: two commits, two directories, two environments.
    moonep = {identifier: entries[identifier] for identifier in
              ("npu-patch", "npu-patch-dedup", "moonep-runtime", "moonep-dedup-runtime")}
    table = {identifier: (entry["source_id"], entry["commit"],
                          _source_pin(entry)["directory"], entry["environment"])
             for identifier, entry in moonep.items()}
    assert table == {
        "npu-patch": ("moonep-dev-npu", "b4127baa1bec0bcccd49b48c2dc2a3be70da9a0f",
                      "MoonEP_dev_npu", "moonep_npu"),
        "moonep-runtime": ("moonep-dev-npu", "b4127baa1bec0bcccd49b48c2dc2a3be70da9a0f",
                           "MoonEP_dev_npu", "moonep_npu"),
        "npu-patch-dedup": ("moonep-dev-server-dedup",
                            "d8495c4745ba6310b40eddbdb9e3e9ef7b2c2b5d",
                            "MoonEP_dev_server_dedup", "moonep_dedup"),
        "moonep-dedup-runtime": ("moonep-dev-server-dedup",
                                 "d8495c4745ba6310b40eddbdb9e3e9ef7b2c2b5d",
                                 "MoonEP_dev_server_dedup", "moonep_dedup"),
    }
    assert table["npu-patch"][2] != table["npu-patch-dedup"][2]
    assert table["npu-patch"][1] != table["npu-patch-dedup"][1]

    # Every install line names the *same* directory the pin names -- no command may still
    # clone into the shared <source-cache>/MoonEP.
    for identifier, entry in moonep.items():
        directory = _source_pin(entry)["directory"]
        for line in entry["install"]:
            if "<source-cache>/" in line:
                assert f"<source-cache>/{directory}" in line, (identifier, line)
            assert not line.rstrip().endswith("<source-cache>/MoonEP"), (identifier, line)

    catalogue = source_catalog.build(manifest)
    assert catalogue["sources"]["moonep-dev-npu"]["directory"] == "MoonEP_dev_npu"
    assert catalogue["sources"]["moonep-dev-server-dedup"]["directory"] == \
        "MoonEP_dev_server_dedup"
    assert catalogue["sources"]["moonep-dev-npu"]["commit"] != \
        catalogue["sources"]["moonep-dev-server-dedup"]["commit"]


def test_source_ids_are_unique_per_checkout(manifest):
    """One ``source_id`` names one checkout; every source dependency declares one."""
    by_source_id = {}
    for entry in manifest["dependencies"]:
        if ((entry.get("install_spec") or {}).get("mode")) != "source":
            continue
        assert entry.get("source_id"), entry["id"]
        source = _source_pin(entry)
        by_source_id.setdefault(entry["source_id"], set()).add(
            (_effective_commit(entry), source.get("directory")))
    assert by_source_id
    for source_id, checkouts in by_source_id.items():
        assert len(checkouts) == 1, (source_id, checkouts)


def test_the_generator_refuses_a_colliding_manifest(manifest):
    """The old shape (two commits, one directory) cannot be generated at all."""
    broken = deepcopy(manifest)
    for entry in broken["dependencies"]:
        if entry["id"] == "npu-patch-dedup":
            entry["install_spec"]["source"]["directory"] = "MoonEP_dev_npu"
    assert source_catalog.checkout_collisions(broken), "the collision was not detected"
    with pytest.raises(source_catalog.SourceCatalogError, match="MoonEP_dev_npu"):
        source_catalog.build(broken)
