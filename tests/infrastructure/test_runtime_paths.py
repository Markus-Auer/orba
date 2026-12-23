from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from platformdirs.unix import Unix
from platformdirs.windows import Windows

from orba.infrastructure import runtime_paths
from orba.infrastructure.runtime_paths import RuntimePaths


def test_linux_defaults_respect_xdg_and_do_not_create_files(tmp_path, monkeypatch):
    directories = Unix("DNAO-Analysis", appauthor=False, ensure_exists=False)
    paths = RuntimePaths.discover(directories=directories, platform_name="linux", frozen=False)
    monkeypatch.chdir(tmp_path)
    first = paths.default_project
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    assert RuntimePaths.discover(directories=directories).default_project == first
    assert first.database_path == tmp_path / "user-data" / "DNAO-Analysis" / "analysis.sqlite3"
    assert not first.database_path.parent.exists()


def test_windows_uses_local_application_data_without_author_directory(tmp_path, monkeypatch):
    import platformdirs.windows

    requested = []
    def get_folder(name):
        requested.append(name)
        return str(tmp_path / "Local AppData")

    monkeypatch.setattr(platformdirs.windows, "get_win_folder", get_folder)
    directories = Windows("DNAO-Analysis", appauthor=False, roaming=False, ensure_exists=False)
    paths = RuntimePaths.discover(directories=directories, platform_name="win32", frozen=True, executable=tmp_path / "install" / "desktop.exe")
    assert paths.default_project.database_path == tmp_path / "Local AppData" / "DNAO-Analysis" / "analysis.sqlite3"
    assert set(requested) == {"CSIDL_LOCAL_APPDATA"}
    assert paths.sam_server_executable == tmp_path / "install" / "server" / "dnao-sam-server.exe"
    assert paths.python_executable is None
    assert not paths.user_data_directory.exists()


@pytest.mark.parametrize("frozen", [False, True])
def test_resources_and_executable_directory_are_distinct(tmp_path, frozen):
    paths = RuntimePaths.discover(
        frozen=frozen, executable=tmp_path / "install" / "desktop",
        resource_directory=tmp_path / "resources", bundle_directory=tmp_path / "bundle",
        platform_name="linux",
    )
    assert paths.migration_directory == tmp_path / "resources" / "infrastructure" / "migrations"
    assert paths.executable_directory == tmp_path / "install"
    assert paths.python_executable == (None if frozen else tmp_path / "install" / "desktop")


def test_project_overrides_replace_only_their_own_defaults(tmp_path, monkeypatch):
    paths = RuntimePaths.discover()
    monkeypatch.chdir(tmp_path)
    database = paths.project_paths(database_path=Path("project with spaces.sqlite3"))
    assert database.database_path == tmp_path / "project with spaces.sqlite3"
    assert database.artifact_root == paths.default_project.artifact_root
    artifacts = paths.project_paths(artifact_root=Path("my artifacts"))
    assert artifacts.database_path == paths.default_project.database_path
    assert artifacts.artifact_root == tmp_path / "my artifacts"


def test_wsl_environment_does_not_change_linux_platform(monkeypatch):
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setenv("WSL_INTEROP", "/run/WSL/interop")
    paths = RuntimePaths.discover(platform_name="linux", frozen=False)
    assert paths.platform_name == "linux"
    assert paths.sam_server_executable.name == "dnao-sam-server"


def test_source_interpreter_symlink_keeps_virtual_environment_identity(tmp_path):
    target = tmp_path / "system-python"
    target.touch()
    venv = tmp_path / "venv" / "bin" / "python"
    venv.parent.mkdir(parents=True)
    venv.symlink_to(target)
    assert RuntimePaths.discover(frozen=False, executable=venv).python_executable == venv


def test_frozen_discovery_uses_bundle_package_and_user_directories(tmp_path, monkeypatch):
    executable = tmp_path / "installed desktop" / "DNAO-Analysis.exe"
    bundle = executable.parent / "_internal"
    package = bundle / "orba"
    directories = SimpleNamespace(
        user_data_path=tmp_path / "user" / "data",
        user_state_path=tmp_path / "user" / "state",
        user_log_path=tmp_path / "user" / "logs",
    )
    monkeypatch.setattr(runtime_paths.sys, "frozen", True, raising=False)
    monkeypatch.setattr(runtime_paths.sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setattr(runtime_paths.sys, "executable", str(executable))

    def package_files(name):
        assert name == "orba"
        return package

    monkeypatch.setattr(runtime_paths.resources, "files", package_files)
    outside = tmp_path / "unrelated working directory"
    outside.mkdir()
    monkeypatch.chdir(outside)

    paths = RuntimePaths.discover(directories=directories, platform_name="win32")

    assert paths.frozen is True
    assert paths.python_executable is None
    assert paths.bundle_directory == bundle
    assert paths.executable_directory == executable.parent
    assert paths.resource_directory == package
    assert paths.migration_directory == package / "infrastructure" / "migrations"
    assert paths.default_project.database_path == directories.user_data_path / "analysis.sqlite3"
    assert paths.default_project.artifact_root == directories.user_data_path / "artifacts"
    assert paths.user_state_directory == directories.user_state_path
    assert paths.user_log_directory == directories.user_log_path
    assert paths.sam_server_executable == executable.parent / "server" / "dnao-sam-server.exe"
    assert not executable.parent.exists()
    assert not directories.user_data_path.parent.exists()


def test_source_discovery_ignores_stale_bundle_information(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_paths.sys, "_MEIPASS", str(tmp_path / "stale bundle"), raising=False)
    paths = RuntimePaths.discover(frozen=False)

    assert paths.bundle_directory is None
    assert paths.python_executable is not None
    assert (paths.migration_directory / "env.py").is_file()
