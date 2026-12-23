from __future__ import annotations

import shutil
import sqlite3
from dataclasses import replace

import pytest
from PIL import Image

from orba.infrastructure import project_initialization as initialization
from orba.infrastructure.project_database import (
    EXPECTED_PROJECT_DATABASE_REVISION, ProjectDatabaseError,
    open_existing_project_database, register_image_in_existing_project,
)
from orba.infrastructure.runtime_paths import RuntimePaths


def test_bootstrap_applies_head_creates_artifacts_and_preserves_data(tmp_path):
    runtime = RuntimePaths.discover()
    paths = initialization.ensure_default_project(runtime)
    assert paths.artifact_root.is_dir()
    with sqlite3.connect(paths.database_path) as connection:
        assert connection.execute("select version_num from alembic_version").fetchone()[0] == EXPECTED_PROJECT_DATABASE_REVISION
    image_path = tmp_path / "image.png"
    Image.new("L", (16, 16)).save(image_path)
    registered = register_image_in_existing_project(paths.database_path, image_path)
    before = paths.database_path.read_bytes()
    assert initialization.ensure_default_project(runtime) == paths
    assert paths.database_path.read_bytes() == before
    project = open_existing_project_database(paths.database_path)
    try:
        assert project.list_registered_images()[0].image_id == registered.image_id
    finally:
        project.close()
    assert not list(paths.database_path.parent.glob(".analysis-*"))


@pytest.mark.parametrize("kind", ["corrupt", "empty", "directory", "broken_symlink"])
def test_existing_default_is_never_replaced_or_migrated(kind):
    runtime = RuntimePaths.discover()
    path = runtime.default_project.database_path
    path.parent.mkdir(parents=True)
    if kind == "corrupt":
        path.write_bytes(b"research data, not SQLite")
    elif kind == "empty":
        path.touch()
    elif kind == "directory":
        path.mkdir()
    else:
        path.symlink_to(path.parent / "missing.sqlite3")
    before = path.read_bytes() if path.is_file() else None
    with pytest.raises(ProjectDatabaseError):
        initialization.ensure_default_project(runtime)
    assert path.lstat()
    if before is not None:
        assert path.read_bytes() == before
    if kind == "broken_symlink":
        assert not (path.parent / "missing.sqlite3").exists()


@pytest.mark.parametrize("failure", ["migration", "validation", "publication", "directory"])
def test_failed_bootstrap_does_not_publish_partial_database(monkeypatch, failure):
    runtime = RuntimePaths.discover()
    def fail(*args, **kwargs):
        raise OSError("injected storage failure")
    if failure == "migration":
        monkeypatch.setattr(initialization, "_create_at_revision", fail)
    elif failure == "validation":
        monkeypatch.setattr(initialization, "_validate_database", fail)
    elif failure == "publication":
        monkeypatch.setattr(initialization.os, "link", fail)
    else:
        runtime.user_data_directory.parent.mkdir(parents=True)
        runtime.user_data_directory.write_bytes(b"not a directory")
    with pytest.raises(initialization.DefaultProjectInitializationError):
        initialization.ensure_default_project(runtime)
    assert not runtime.default_project.database_path.exists()
    assert not list(runtime.user_data_directory.glob(".analysis-*"))


def test_competing_bootstrap_validates_and_preserves_winning_database(tmp_path, monkeypatch):
    runtime = RuntimePaths.discover()
    winner = tmp_path / "winner.sqlite3"
    initialization.upgrade_project_database(winner)
    with sqlite3.connect(winner) as connection:
        connection.execute("create table researcher_marker (value text)")
        connection.execute("insert into researcher_marker values ('preserved')")
    def publish(source, destination):
        shutil.copyfile(winner, destination)
        raise FileExistsError()
    monkeypatch.setattr(initialization.os, "link", publish)
    paths = initialization.ensure_default_project(runtime)
    assert paths.database_path.read_bytes() == winner.read_bytes()
    assert not list(paths.database_path.parent.glob(".analysis-*"))


def test_create_project_refuses_concurrently_created_database(tmp_path, monkeypatch):
    winner = tmp_path / "winner.sqlite3"
    initialization.upgrade_project_database(winner)
    destination = tmp_path / "selected.sqlite3"

    def publish(source, target):
        shutil.copyfile(winner, target)
        raise FileExistsError()

    monkeypatch.setattr(initialization.os, "link", publish)
    with pytest.raises(initialization.DefaultProjectInitializationError, match="already exists"):
        initialization.create_project_database(destination)
    assert destination.read_bytes() == winner.read_bytes()
    assert not list(tmp_path.glob(".analysis-*"))


def test_migrations_work_from_copied_package_resources_and_unrelated_cwd(tmp_path, monkeypatch):
    runtime = RuntimePaths.discover()
    resources = tmp_path / "resources with % and spaces"
    shutil.copytree(runtime.migration_directory, resources)
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    database = tmp_path / "project % with spaces.sqlite3"
    initialization.upgrade_project_database(database, migration_directory=resources)
    connection = open_existing_project_database(database)
    connection.close()


def test_explicit_open_still_does_not_create_a_database(tmp_path):
    path = tmp_path / "missing" / "project.sqlite3"
    with pytest.raises(ProjectDatabaseError):
        open_existing_project_database(path)
    assert not path.parent.exists()


def test_frozen_managed_bootstrap_uses_copied_migrations_from_unrelated_cwd(tmp_path, monkeypatch):
    source_runtime = RuntimePaths.discover()
    install = tmp_path / "installed desktop % with spaces"
    package = install / "_internal" / "orba"
    migration_directory = package / "infrastructure" / "migrations"
    shutil.copytree(
        source_runtime.migration_directory,
        migration_directory,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    runtime = replace(
        source_runtime,
        frozen=True,
        platform_name="win32",
        python_executable=None,
        executable_directory=install,
        bundle_directory=install / "_internal",
        resource_directory=package,
    )
    outside = tmp_path / "unrelated directory"
    outside.mkdir()
    monkeypatch.chdir(outside)

    paths = initialization.ensure_default_project(runtime)

    with sqlite3.connect(paths.database_path) as connection:
        assert connection.execute("select version_num from alembic_version").fetchone()[0] == EXPECTED_PROJECT_DATABASE_REVISION
    image = tmp_path / "source.png"
    Image.new("L", (16, 16)).save(image)
    registered = register_image_in_existing_project(paths.database_path, image)
    before = paths.database_path.read_bytes()
    assert initialization.ensure_default_project(runtime) == paths
    assert paths.database_path.read_bytes() == before
    project = open_existing_project_database(paths.database_path)
    try:
        assert project.list_registered_images()[0].image_id == registered.image_id
    finally:
        project.close()
    assert not list(outside.iterdir())
    assert not (install / "analysis.sqlite3").exists()
    assert not list(paths.database_path.parent.glob(".analysis-*"))


def test_missing_frozen_migrations_do_not_publish_managed_database(tmp_path):
    runtime = replace(
        RuntimePaths.discover(frozen=True),
        resource_directory=tmp_path / "install" / "_internal" / "orba",
    )

    with pytest.raises(initialization.DefaultProjectInitializationError):
        initialization.ensure_default_project(runtime)

    assert not runtime.default_project.database_path.exists()
    assert not list(runtime.user_data_directory.glob(".analysis-*"))
