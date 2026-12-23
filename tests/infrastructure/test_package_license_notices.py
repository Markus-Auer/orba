"""Portable checks of the license collection used by the native build wrappers."""
import importlib.util
from pathlib import Path, PurePosixPath
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]


def test_collects_project_runtime_and_transitive_notices(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "orba_license_notices", ROOT / "packaging/orba_license_notices.py",
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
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
    assert paths["licenses/ORBA/THIRD_PARTY_NOTICES.md"].read_bytes() == (ROOT / "THIRD_PARTY_NOTICES.md").read_bytes()
    assert paths["licenses/Python/LICENSE.txt"] == python_license
    assert paths["licenses/Qt/LGPL-3.0-only.txt"].is_file()
    assert paths["licenses/Qt/GPL-3.0-only.txt"].is_file()
    assert "licenses/QtFixture/LICENSE" in paths
    assert "licenses/DependencyFixture/licenses/vendor/terms.txt" in paths
    assert "licenses/DependencyFixture/dependency/LICENSE.third-party.txt" in paths
    assert not any(path.endswith("module.py") for path in paths)
