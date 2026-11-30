"""A pin bump must move an existing checkout, not silently build the old tree.

source_catalog's pin and fetch_third_party's view of the clone are two places
that can disagree; the first ops-transformer v9.2.1 rebuild compiled 68a67e1
because the checkout stayed at the previous commit.
"""
import subprocess

from scripts import fetch_third_party


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True).stdout.decode().strip()


def _commit(repo, text):
    (repo / "file.txt").write_text(text)
    _git(repo, "add", "-A")
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@example.com",
                    "-c", "user.name=t", "commit", "-qm", text], check=True,
                   capture_output=True)
    return _git(repo, "rev-parse", "HEAD")


def test_repair_checkout_moves_a_stale_clone_to_the_pin(tmp_path):
    repo = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    old = _commit(repo, "old")
    new = _commit(repo, "new")
    assert old != new

    _git(repo, "checkout", "-q", "--detach", old)
    assert _git(repo, "rev-parse", "HEAD") == old

    state = fetch_third_party._repair_checkout(repo, {"upstream": str(repo)}, new)

    assert state["status"] == fetch_third_party.FOUND
    assert _git(repo, "rev-parse", "HEAD") == new
