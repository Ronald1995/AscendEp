"""Isolation: a module name belongs to one interpreter, and every environment is declared.

Two dependency families that install the same module name cannot share an interpreter --
``deep_ep`` has two incompatible forks, ``npu_patch`` and ``moonep`` each have two
branches.  Sharing one would silently measure whichever was installed last, which is the
failure mode this whole workstream removes.
"""
from collections import defaultdict
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[2]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from common.registry import declared_environment, environment_assignments, registry  # noqa: E402
from scripts import doctor, source_catalog  # noqa: E402

ENVIRONMENT_ROOT = SCRIPTS / "dependencies" / "environments"


def test_dependency_environment_isolated(manifest, entries):
    environments = doctor.load_environments(SCRIPTS)
    assert environments, "no environment is declared"

    # Every environment is a real file with the fields the installer reads.
    for name, entry in environments.items():
        assert entry.get("schema_version") == 1, name
        assert entry.get("id") == name, name
        assert isinstance(entry.get("isolated"), bool), name
        assert (ENVIRONMENT_ROOT / f"{name}.yaml").is_file(), name
        if entry["isolated"]:
            assert entry.get("inherits"), name
            for other in entry.get("conflicts_with") or ():
                assert other in environments, (name, other)
                assert name in (environments[other].get("conflicts_with") or ()), (name, other)

    # Every dependency sits in a declared environment.
    for identifier, entry in entries.items():
        assert entry["environment"] in environments, identifier
        assert (ENVIRONMENT_ROOT / f"{entry['environment']}.yaml").is_file(), identifier

    # A module name installed by two dependencies never lands in one interpreter.
    owners = defaultdict(list)
    for identifier, entry in entries.items():
        for module in entry["modules"]:
            owners[module].append(identifier)
    collisions = {module: sorted(identifiers) for module, identifiers in owners.items()
                  if len(identifiers) > 1}
    # The catalog's remaining collisions are the two MoonEP branches (`npu_patch`) and
    # the planner/dedup runtimes (`moonep`).  DeepEP is a single pinned source now, so
    # `deep_ep` is deliberately absent here: it must not be installed by two
    # dependencies, and if one ever added a second DeepEP source this assertion would
    # force it into its own environment.
    assert {"npu_patch", "moonep"} <= set(collisions), sorted(collisions)
    assert "deep_ep" not in collisions, collisions.get("deep_ep")
    for module, identifiers in collisions.items():
        names = {entries[identifier]["environment"] for identifier in identifiers}
        assert len(names) == len(identifiers), (module, identifiers, names)
        shared = [name for name in names if not environments[name].get("isolated")]
        assert len(shared) <= 1, (
            f"{module} is installed by {identifiers} into more than one shared environment: "
            f"{shared}")
        for identifier in identifiers:
            assert set(identifiers) - {identifier} <= set(entries[identifier]["conflicts"]), \
                (identifier, module)

    # The operator map only names environments that exist (and covers every operator).
    default, assigned = environment_assignments()
    assert declared_environment(default) is not None
    assert set(assigned) == set(registry())
    for operator_id, name in assigned.items():
        # `operator_<id>` is the template with its id replaced, not a file on disk.
        assert declared_environment(name) is not None, (operator_id, name)

    # The generated catalogue reports the same environment as the manifest: one statement
    # about where a checkout is installed, not two.
    catalogue = source_catalog.build(manifest)
    for name, source in catalogue["sources"].items():
        for identifier in source["dependencies"]:
            assert source["environment"] == entries[identifier]["environment"], (name, identifier)
        if source["environment"]:
            assert source["environment"] in environments, name
