"""Fixtures for the dependency-governance tests.

Two things are real here, deliberately:

* **git repositories** -- a checkout's commit is what a pin is compared against, so the
  tests create real repositories and record the real object ids instead of inventing
  strings that no ``git rev-parse HEAD`` would ever print;
* **the planner** -- the offline tests build a small catalog tree next to those
  repositories and call the same ``dependency_plan.build_plan`` /
  ``scripts/dependency_plan.py`` the installer calls, so a plan that passes here is the
  plan the shell would execute.

Nothing here touches the network or a device.
"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

#: ``ascend_ep/ep/04_scripts``.
SCRIPTS = Path(__file__).resolve().parents[2]
#: Repository package root: ``ascend_ep``.
PACKAGE = Path(__file__).resolve().parents[4]
MANIFEST = SCRIPTS / "dependencies" / "manifest.yaml"
SOURCES = PACKAGE / "third_party" / "sources.yaml"

#: Identity used for the throwaway commits; `-c` avoids depending on the host's git config.
GIT_IDENTITY = ("-c", "user.name=dependency tests", "-c", "user.email=deps@example.invalid",
                "-c", "commit.gpgsign=false")


class LocalRepo:
    """A real, one-branch git repository with no remote."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.run("init", "-q")

    def run(self, *args):
        return subprocess.run(["git", "-C", str(self.path), *args], check=True,
                              capture_output=True, text=True)

    def commit(self, message="commit", **files):
        """Commit (optionally writing files first) and return the new commit id."""
        for name, text in files.items():
            target = self.path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        if files:
            self.run("add", "-A")
        self.run(*GIT_IDENTITY, "commit", "-q", "--allow-empty", "-m", message)
        return self.head

    @property
    def head(self):
        return self.run("rev-parse", "HEAD").stdout.strip()

    def tag(self, name):
        self.run("tag", name)
        return self.head

    def checkout(self, ref):
        self.run("checkout", "-q", ref)
        return self.head


@pytest.fixture
def repo_factory(tmp_path):
    """``repo_factory(name)`` -> a :class:`LocalRepo` under ``tmp_path``."""

    def build(name="checkout"):
        return LocalRepo(Path(tmp_path) / name)

    return build


@pytest.fixture
def manifest():
    """The real dependency manifest, validated the way the doctor validates it."""
    from scripts import doctor

    return doctor.load_manifest(MANIFEST)


@pytest.fixture
def entries(manifest):
    return {entry["id"]: entry for entry in manifest["dependencies"]}


@pytest.fixture
def planner_root(tmp_path):
    """``planner_root(entries)`` -> a tree ``dependency_plan.load()`` can read.

    The planner resolves ``<root>/dependencies/manifest.yaml`` and
    ``<root>/dependencies/environments/*.yaml``, so a test can hand it a tiny catalog
    without touching the repository's own.
    """
    import yaml

    def build(manifest_data, environments=("moonep_npu", "moonep_dedup")):
        root = Path(tmp_path) / "catalog"
        dependencies = root / "dependencies"
        (dependencies / "environments").mkdir(parents=True, exist_ok=True)
        (dependencies / "manifest.yaml").write_text(
            yaml.safe_dump(manifest_data, allow_unicode=True, sort_keys=False, width=120),
            encoding="utf-8")
        for name in environments:
            source = SCRIPTS / "dependencies" / "environments" / f"{name}.yaml"
            (dependencies / "environments" / source.name).write_text(
                source.read_text(encoding="utf-8"), encoding="utf-8")
        return root

    return build


@pytest.fixture
def run_plan():
    """Run the planner CLI and return ``(exit_code, plan_dict, stderr)``."""

    def build(*args):
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / "scripts" / "dependency_plan.py"),
             *[str(item) for item in args]],
            cwd=str(SCRIPTS), capture_output=True, text=True)
        plan = None
        if result.stdout.strip():
            plan = json.loads(result.stdout)
        return result.returncode, plan, result.stderr

    return build
