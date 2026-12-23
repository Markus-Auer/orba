"""Portable checks of the license collection used by the native build wrappers."""
import importlib.util
import tomllib
from email.message import Message
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def helper():
    spec = importlib.util.spec_from_file_location(
        "orba_license_notices", ROOT / "packaging/orba_license_notices.py",
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


@pytest.mark.parametrize("license_expression,license_files,valid", [
    ("CC-BY-NC-4.0", ["LICENSE", "THIRD_PARTY_NOTICES.md"], True),
    ("Apache-2.0", ["LICENSE", "THIRD_PARTY_NOTICES.md"], False),
    ("CC-BY-NC-4.0", ["LICENSE"], False),
])
def test_native_preflight_license_metadata(helper, monkeypatch, license_expression, license_files, valid):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == "CC-BY-NC-4.0"
    assert set(project["license-files"]) == {"LICENSE", "THIRD_PARTY_NOTICES.md"}
    installed = Message()
    installed["Version"] = project["version"]
    installed["License-Expression"] = license_expression
    for filename in license_files:
        installed["License-File"] = filename
    monkeypatch.setattr(helper.metadata, "metadata", lambda name: installed)
    if valid:
        helper.validate_project_metadata(project)
    else:
        with pytest.raises(ValueError, match="license metadata is stale"):
            helper.validate_project_metadata(project)


def test_collects_project_runtime_and_transitive_notices(helper, tmp_path, monkeypatch):
    python_license = tmp_path / "python-license.txt"
    python_license.write_text("Python license fixture")
    distributions = {}
    for name, requirements, filenames in (
        ("QtFixture", ["DependencyFixture"], ["QtFixture-1.dist-info/LICENSE"]),
        ("DependencyFixture", [], [
            "DependencyFixture-1.dist-info/licenses/vendor/terms.txt",
            "dependency/LICENSE.third-party.txt",
            "dependency/module.py",
        ]),
    ):
        files = [PurePosixPath(filename) for filename in filenames]
        for file in files:
            path = tmp_path / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(file))
        distributions[name] = SimpleNamespace(
            metadata={"Name": name}, requires=requirements, files=files,
            locate_file=lambda file: tmp_path / file,
        )
    monkeypatch.setattr(helper.metadata, "distribution", distributions.__getitem__)
    notices = helper.collect_license_files(ROOT, ["QtFixture"], python_license=python_license, desktop=True)
    paths = {notice["destination"]: Path(notice["source"]) for notice in notices}
    assert paths["licenses/ORBA/LICENSE"].read_bytes() == (ROOT / "LICENSE").read_bytes()
    assert paths["licenses/ORBA/LICENSE"].read_text(encoding="utf-8").startswith(
        "Attribution-NonCommercial 4.0 International\n")
    assert paths["licenses/ORBA/THIRD_PARTY_NOTICES.md"].read_bytes() == (ROOT / "THIRD_PARTY_NOTICES.md").read_bytes()
    assert paths["licenses/Python/LICENSE.txt"] == python_license
    assert paths["licenses/Qt/LGPL-3.0-only.txt"].is_file()
    assert paths["licenses/Qt/GPL-3.0-only.txt"].is_file()
    assert "licenses/QtFixture/LICENSE" in paths
    assert "licenses/DependencyFixture/licenses/vendor/terms.txt" in paths
    assert "licenses/DependencyFixture/dependency/LICENSE.third-party.txt" in paths
    assert not any(path.endswith("module.py") for path in paths)
