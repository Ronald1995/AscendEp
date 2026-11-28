"""The project declares the identity and the resource layout the code actually uses.

Two separate failures are covered here:

* **identity** -- the distribution was still called ``infra-ep-benchmark`` after the
  code was extracted into its own repository, so ``pip list`` and every bug report
  carried the wrong name;
* **resource contract** -- the code resolves ``configs/``, ``dependencies/``,
  ``operators/``, ``schemas/``, ``references/`` and ``docs/`` relative to
  ``common/registry.py::ROOT``, which is the scripts root.  A packaging configuration
  that claims a wheel install works, while none of those directories travel with the
  code, is worse than one that says "run from the source tree".

The suite therefore supports: the source tree, and an editable install
(``pip install -e .``) for the ``ep-benchmark`` CLI.  A non-editable wheel is checked
here to be *explicitly* unsupported rather than silently broken.
"""
from pathlib import Path
import tomllib

import pytest

from common.registry import ROOT

PROJECT = ROOT / "pyproject.toml"

#: Directories the runtime reads from the scripts root.
RESOURCE_DIRECTORIES = ("configs", "dependencies", "operators", "schemas", "references",
                        "docs", "kernels", "baselines", "benchmarks", "common")

#: Packages that ship non-Python data and therefore need a `package-data` entry.
DATA_PACKAGES = ("operators", "schemas", "dependencies")


def _project():
    return tomllib.loads(PROJECT.read_text(encoding="utf-8"))


def test_distribution_name_matches_the_repository():
    project = _project()["project"]
    assert project["name"] == "ascend-ep-benchmark"
    assert "infra" not in project["name"]
    assert project["version"].count(".") == 2


def test_cli_entry_point_resolves():
    scripts = _project()["project"]["scripts"]
    assert scripts == {"ep-benchmark": "run_benchmark:main"}
    module_name, attribute = scripts["ep-benchmark"].split(":")
    module = __import__(module_name)
    assert callable(getattr(module, attribute))


def test_every_runtime_resource_directory_exists():
    missing = [name for name in RESOURCE_DIRECTORIES if not (ROOT / name).is_dir()]
    assert missing == [], f"the code reads these directories but they do not exist: {missing}"


def test_package_data_covers_the_data_packages():
    data = _project()["tool"]["setuptools"]["package-data"]
    missing = [name for name in DATA_PACKAGES if name not in data]
    assert missing == [], f"packages ship data but declare no package-data: {missing}"
    # The dependency manifest and the operator catalog are single files the code
    # opens directly; losing either from the declaration would silently break an
    # editable install.
    assert "*.yaml" in data["dependencies"]
    assert "registry.yaml" in data["operators"]


def test_the_supported_runtime_model_is_documented():
    """A wheel that cannot work must not be advertised as working."""
    text = PROJECT.read_text(encoding="utf-8")
    for phrase in ("source tree", "editable", "not a supported runtime"):
        assert phrase in text, f"pyproject.toml does not state the runtime model ({phrase!r})"


def test_python_floor_matches_the_syntax_the_code_uses():
    project = _project()["project"]
    assert project["requires-python"] == ">=3.10"
    # `str | None` annotations are used throughout, so 3.9 is genuinely unsupported.
    sample = (ROOT / "common" / "registry.py").read_text(encoding="utf-8")
    assert "str | None" in sample or "dict | None" in sample


@pytest.mark.parametrize("relative", [
    "dependencies/manifest.yaml",
    "operators/registry.yaml",
    "operators/smoke_profiles.yaml",
    "schemas/__init__.py",
    "configs/benchmark_plan.yaml",
])
def test_named_resources_are_present(relative):
    assert (ROOT / relative).is_file(), relative


def test_configs_directory_is_discoverable_without_a_wheel():
    """`configs/` is a resource directory, not an importable package: say so."""
    assert (ROOT / "configs").is_dir()
    assert not (ROOT / "configs" / "__init__.py").is_file()
    packages = _project()["tool"]["setuptools"]["packages"]["find"]
    assert "configs*" not in packages["include"], (
        "configs/ is not an importable package; listing it as one would make the built "
        "wheel disagree with the source tree")
