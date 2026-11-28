"""A pin is proven against the checkout, or it is a failure -- never a pass.

The verifier is the last line of defence behind "this run used revision X": if a short SHA
passes, or a checkout at the wrong commit is accepted because the directory exists, every
number the benchmark produces has an unverifiable provenance.  These tests use real git
repositories, because the thing under test is ``git rev-parse HEAD``.
"""
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[2]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from scripts import dependency_plan, fetch_third_party  # noqa: E402


def _entry(directory="checkout", pin=None, commit=None, identifier="demo"):
    """A source dependency entry, shaped like the manifest's."""
    return {
        "id": identifier,
        "environment": "base",
        "kind": "native_build",
        "ownership": "external",
        "installable": True,
        "install": ["pip install ."],
        "install_reason": None,
        "manual_step": None,
        "commit": commit,
        "install_spec": {
            "mode": "source",
            "source": {"url": "https://example.invalid/demo", "directory": directory,
                       "submodules": False,
                       "pin": pin or {"kind": "commit", "value": None}},
            "steps": [{"run": "pip install ."}],
            "verify": ["python -c 'import demo'"],
        },
    }


def _catalogue(root, name="demo", **source):
    return {"schema_version": 1, "root": str(root),
            "sources": {name: {"upstream": "https://example.invalid/demo", **source}}}


def test_source_commit_is_verified(repo_factory, tmp_path):
    """A matching full commit passes; a wrong commit, a short SHA and a lost tag do not."""
    repo = repo_factory("checkout")
    first = repo.commit("first", **{"README.md": "one\n"})
    second = repo.commit("second", **{"README.md": "two\n"})
    assert first != second
    assert len(first) == len(second) == 40

    pin = {"kind": "commit", "value": first}
    entry = _entry(pin=pin)
    repo.checkout(first)
    record = dependency_plan.verify_checkout(entry, tmp_path)
    assert record["status"] == "ok", record
    assert record["actual_commit"] == first

    # A checkout that exists but holds another commit must fail, and say both ids.
    repo.checkout(second)
    record = dependency_plan.verify_checkout(entry, tmp_path)
    assert record["status"] == "wrong-commit", record
    assert record["expected_commit"] == first
    assert record["actual_commit"] == second
    assert first in record["reason"] and second in record["reason"]

    # A short SHA is not a pin: it must not pass by prefix.
    short = _entry(pin={"kind": "commit", "value": first[:7]})
    record = dependency_plan.verify_checkout(short, tmp_path)
    assert record["status"] == "invalid-pin", record
    assert "40-hex" in record["reason"]

    # A missing directory is its own state, not a mismatch.
    absent = _entry(directory="not-fetched", pin=pin)
    assert dependency_plan.verify_checkout(absent, tmp_path)["status"] == "missing"

    # A release tag is resolved inside the checkout first, then compared with the commit
    # the manifest recorded for it.
    repo.checkout(first)
    repo.tag("v1.8.0")
    tagged = _entry(pin={"kind": "release_tag", "value": "v1.8.0", "commit": first})
    record = dependency_plan.verify_checkout(tagged, tmp_path)
    assert record["status"] == "ok", record
    assert record["resolved_tag_commit"] == first

    wrong_record = _entry(pin={"kind": "release_tag", "value": "v1.8.0", "commit": second})
    record = dependency_plan.verify_checkout(wrong_record, tmp_path)
    assert record["status"] == "wrong-tag", record
    assert first in record["reason"] and second in record["reason"]

    lost_tag = _entry(pin={"kind": "release_tag", "value": "v9.9.9", "commit": first})
    record = dependency_plan.verify_checkout(lost_tag, tmp_path)
    assert record["status"] == "tag-unresolved", record
    assert "v9.9.9" in record["reason"]

    # The other entry point (`fetch_third_party.inspect`) applies the same rules.
    catalogue = _catalogue(tmp_path, directory="checkout", commit=first)
    record = fetch_third_party.inspect(catalogue, "demo")
    assert record["status"] == fetch_third_party.FOUND, record
    assert record["actual_commit"] == first

    record = fetch_third_party.inspect(_catalogue(tmp_path, directory="checkout",
                                                  commit=second), "demo")
    assert record["status"] == fetch_third_party.COMMIT_MISMATCH, record

    record = fetch_third_party.inspect(_catalogue(tmp_path, directory="checkout",
                                                  commit=first[:7]), "demo")
    assert record["status"] == fetch_third_party.COMMIT_MISMATCH, (
        "a short sha must never be accepted as a pin")

    record = fetch_third_party.inspect(_catalogue(tmp_path, directory="checkout",
                                                  tag="v1.8.0", commit=first), "demo")
    assert record["status"] == fetch_third_party.FOUND, record
    assert record["resolved_tag_commit"] == first

    record = fetch_third_party.inspect(_catalogue(tmp_path, directory="checkout",
                                                  tag="v9.9.9"), "demo")
    assert record["status"] == fetch_third_party.TAG_UNRESOLVED, record


def test_an_unpinned_entry_is_never_reported_as_present(tmp_path):
    """No pin is UNPINNED, not a pass by default."""
    catalogue = _catalogue(tmp_path, directory="checkout", commit=None, tag=None)
    record = fetch_third_party.inspect(catalogue, "demo")
    assert record["status"] == fetch_third_party.UNPINNED
    unpinned = _entry(pin={"kind": "none", "value": None})
    assert dependency_plan.verify_checkout(unpinned, tmp_path)["status"] == "unpinned"
