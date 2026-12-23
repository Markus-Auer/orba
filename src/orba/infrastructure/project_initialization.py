from __future__ import annotations

import os
import tempfile
from pathlib import Path

from alembic import command
from sqlalchemy import URL, create_engine

from orba.infrastructure.project_database import (
    EXPECTED_PROJECT_DATABASE_REVISION, open_existing_project_database,
)
from orba.infrastructure.runtime_paths import ProjectPaths, RuntimePaths
from orba.infrastructure.project_schema import (
    DefaultProjectInitializationError, bundled_revisions, migration_config, recovery_marker,
)
from orba.infrastructure.project_migration import (
    ProjectMigrationError, ProjectUpgrade, inspect_project, upgrade_existing_project,
)


def upgrade_project_database(
    database_path: Path, *, revision: str = "head", migration_directory: Path | None = None,
) -> None:
    """Create a database at a given revision, or safely upgrade an existing project to head."""
    database_path = database_path.expanduser().absolute()
    if not os.path.lexists(database_path) and not os.path.lexists(recovery_marker(database_path)):
        _publish_new(database_path, revision, migration_directory)
        return
    if revision not in ("head", EXPECTED_PROJECT_DATABASE_REVISION):
        raise DefaultProjectInitializationError("Only upgrades to the installed schema are supported.")
    runtime = RuntimePaths.discover()
    inspected = inspect_project(database_path, runtime, migration_directory=migration_directory)
    if isinstance(inspected, ProjectUpgrade):
        upgrade_existing_project(inspected, runtime, migration_directory=migration_directory)
    else:
        inspected.close()


def _create_at_revision(database_path: Path, revision: str, migration_directory: Path | None) -> None:
    config = migration_config(migration_directory)
    bundled_revisions(config)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(URL.create("sqlite+pysqlite", database=str(database_path)))
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, revision)
    finally:
        engine.dispose()


def _validate_database(path: Path) -> None:
    connection = open_existing_project_database(path)
    connection.close()


def ensure_default_project(runtime_paths: RuntimePaths, *, artifact_root: Path | None = None) -> ProjectPaths:
    """Prepare the managed default for use."""
    paths = runtime_paths.project_paths(artifact_root=artifact_root)
    prepare_project(paths, runtime_paths, automatic=True)
    return paths


def create_project_database(database_path: Path, *, migration_directory: Path | None = None) -> None:
    """Initialize a new project at head, refusing any existing destination."""
    database_path = database_path.expanduser().absolute()
    if os.path.lexists(recovery_marker(database_path)):
        raise DefaultProjectInitializationError("The selected path has an interrupted project update.")
    try:
        if os.path.lexists(database_path):
            raise FileExistsError(database_path)
        _publish_new(database_path, "head", migration_directory, reuse_existing=False)
    except FileExistsError as error:
        raise DefaultProjectInitializationError("A file already exists at the selected project path. Choose a new filename.") from error
    except Exception as error:
        raise DefaultProjectInitializationError(f"The new project could not be created at {database_path}.") from error


def prepare_project(paths: ProjectPaths, runtime_paths: RuntimePaths, *, automatic: bool = False) -> Path | None:
    """Intentional create-or-upgrade entry point for managed startup and CLI init."""
    if os.path.lexists(recovery_marker(paths.database_path)) and not paths.database_path.is_file():
        raise ProjectMigrationError(f"Project missing after an interrupted update. See {recovery_marker(paths.database_path)}", path=paths.database_path)
    try:
        paths.database_path.lstat()
    except FileNotFoundError:
        pass
    except OSError as error:
        raise DefaultProjectInitializationError("The default project path could not be inspected.") from error
    else:
        inspected = inspect_project(paths.database_path, runtime_paths)
        backup = None
        if isinstance(inspected, ProjectUpgrade):
            backup = upgrade_existing_project(inspected, runtime_paths, automatic=automatic)
        else:
            inspected.close()
        paths.artifact_root.mkdir(parents=True, exist_ok=True)
        return backup

    try:
        paths.artifact_root.mkdir(parents=True, exist_ok=True)
        _publish_new(paths.database_path, "head", runtime_paths.migration_directory)
        return None
    except Exception as error:
        raise DefaultProjectInitializationError("The project could not be initialized.") from error


def _publish_new(database_path: Path, revision: str, migration_directory: Path | None, *, reuse_existing: bool = True) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".analysis-", suffix=".sqlite3", dir=database_path.parent)
    os.close(descriptor)
    temporary_path = Path(name)
    try:
        _create_at_revision(temporary_path, revision, migration_directory)
        if revision in ("head", EXPECTED_PROJECT_DATABASE_REVISION):
            _validate_database(temporary_path)
        try:
            os.link(temporary_path, database_path)
        except FileExistsError:
            if not reuse_existing:
                raise
            _validate_database(database_path)
    finally:
        temporary_path.unlink(missing_ok=True)
