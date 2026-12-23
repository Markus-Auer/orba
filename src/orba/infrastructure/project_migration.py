"""Inspect and upgrade existing SQLite projects at the application opening boundary."""
from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import tempfile
import traceback
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect
from sqlalchemy.engine import Connection, Engine

from orba.infrastructure.project_database import (
    OutdatedProjectDatabaseError, ProjectDatabaseError, ProjectRecoveryRequiredError,
    RegisteredImageProjectConnection, _create_existing_writable_sqlite_engine, _read_revision, _validate_project_database,
    _validate_connection, _validate_path, open_existing_project_database,
)
from orba.infrastructure.project_schema import (
    EXPECTED_PROJECT_DATABASE_REVISION as HEAD, DefaultProjectInitializationError, bundled_revisions,
    migration_config, recovery_marker,
)
from orba.infrastructure.runtime_paths import RuntimePaths

logger = logging.getLogger(__name__)


class ProjectMigrationError(ProjectDatabaseError):
    """Actionable message suitable for both the desktop and the CLI."""


@dataclass(frozen=True)
class ProjectUpgrade:
    path: Path
    source: str
    identity: tuple[int, int]


def _identity(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino


def _sync_directory(directory: Path) -> None:
    if os.name == "posix":
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _write_record(path: Path, record: dict) -> None:
    descriptor, name = tempfile.mkstemp(dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as out:
            json.dump(record, out, ensure_ascii=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _log_failure(runtime: RuntimePaths, path: Path, stage: str, backup: Path | None) -> None:
    logger.exception("Project migration failed: %s, project=%s backup=%s", stage, path, backup)
    try:
        runtime.user_log_directory.mkdir(parents=True, exist_ok=True)
        with (runtime.user_log_directory / "project-migration.log").open("a", encoding="utf-8") as log:
            print(datetime.now(timezone.utc).isoformat(), stage, path, backup, file=log)
            traceback.print_exc(file=log)
    except OSError:
        logger.exception("Could not save project migration diagnostics")


def _check_foreign_keys(connection: Connection) -> None:
    if connection.exec_driver_sql("PRAGMA foreign_key_check").first() is not None:
        raise ValueError("The project contains broken database relationships")


def _verify_source(connection: Connection, source: str, config: Config) -> None:
    # Use the same historical DDL as the release. Do this only on the upgrade path.
    reference = create_engine("sqlite://")
    try:
        with reference.begin() as expected:
            config.attributes["connection"] = expected
            command.upgrade(config, source)
            required, actual = inspect(expected), inspect(connection)
            tables = set(actual.get_table_names())
            for table in required.get_table_names():
                columns = {col["name"] for col in required.get_columns(table)}
                if table not in tables or not columns.issubset(col["name"] for col in actual.get_columns(table)):
                    raise ValueError(f"The project lacks required historical columns in {table}")
                if required.get_pk_constraint(table)["constrained_columns"] != actual.get_pk_constraint(table)["constrained_columns"]:
                    raise ValueError(f"Unexpected primary key in {table}")
                for constraint in required.get_foreign_keys(table):
                    if constraint not in actual.get_foreign_keys(table):
                        raise ValueError(f"Missing foreign key in {table}")
                for index in required.get_indexes(table):
                    if index not in actual.get_indexes(table):
                        raise ValueError(f"Missing historical index in {table}: {index['name']}")
    finally:
        config.attributes.pop("connection", None)
        reference.dispose()
    _check_foreign_keys(connection)


def _verify_backup(path: Path, source: str) -> None:
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as check:
        if (check.execute("SELECT version_num FROM alembic_version").fetchall() != [(source,)]
                or check.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                or check.execute("PRAGMA foreign_key_check").fetchone() is not None):
            raise ValueError("Backup verification failed")


def _backup(ticket: ProjectUpgrade, connection: Connection, directory: Path) -> Path:
    path = ticket.path
    pages = connection.exec_driver_sql("PRAGMA page_count").scalar_one()
    size = pages * connection.exec_driver_sql("PRAGMA page_size").scalar_one()
    if shutil.disk_usage(directory).free < 2 * size or shutil.disk_usage(path.parent).free < size:
        raise OSError("Insufficient space for the backup and migration journal")
    temporary = directory / "backup.partial"
    backup = directory / "backup.sqlite3"
    if ticket.identity != _identity(path):
        raise ValueError("Project was replaced before backup")
    _write_record(directory / "project.json", {
        "project": str(path), "source": ticket.source, "target": HEAD, "backup": str(backup),
    })
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as reader:
        with closing(sqlite3.connect(temporary)) as writer:
            reader.backup(writer)
            writer.execute("PRAGMA journal_mode=DELETE")
    _verify_backup(temporary, ticket.source)
    with temporary.open("rb+") as stream:
        os.fsync(stream.fileno())
    # mkdir(exist_ok=False) reserved this entire attempt directory.
    temporary.rename(backup)
    _sync_directory(directory)
    return backup


def _upgrade_transaction(connection: Connection, config: Config) -> None:
    # The coordinator owns COMMIT. An Alembic autocommit block would otherwise
    # release the writer reservation before validation and marker publication.
    driver = connection.connection.driver_connection

    def authorize(action, operation, _argument, _database, _trigger):
        if action == sqlite3.SQLITE_TRANSACTION and operation in ("COMMIT", "ROLLBACK"):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    config.attributes["connection"] = connection
    driver.set_authorizer(authorize)
    try:
        command.upgrade(config, HEAD)
    finally:
        driver.set_authorizer(None)


def _reserve(connection: Connection) -> None:
    connection.exec_driver_sql("PRAGMA busy_timeout=3000")
    connection.exec_driver_sql("PRAGMA synchronous=FULL")
    connection.exec_driver_sql("BEGIN IMMEDIATE")


def _finish_locked(connection: Connection, path: Path, runtime: RuntimePaths) -> Path:
    marker = recovery_marker(path)
    record = json.loads(marker.read_text(encoding="utf-8"))
    backup = Path(record["backup"])
    if (record["project"] != str(path) or record["identity"] != list(_identity(path))
            or record["target"] != HEAD or record["stage"] != "validated"
            or _read_revision(connection, path) != HEAD):
        raise ProjectMigrationError(
            f"The project update was interrupted. Keep the original. Copy the saved database at {backup} "
            "to a new filename outside DNAO-backups and open the copy with the same artifact folder.", path=path)
    try:
        _validate_connection(connection, path, runtime.migration_directory)
        _check_foreign_keys(connection)
    except Exception as error:
        _log_failure(runtime, path, "Verifying committed project", backup)
        raise ProjectMigrationError(
            f"The updated project failed verification. Keep it and open a separate copy of {backup}.", path=path) from error
    if path == runtime.default_project.database_path:
        (runtime.user_state_directory / "default-project-update.json").unlink(missing_ok=True)
    marker.unlink()
    _sync_directory(path.parent)
    return backup


def _recover(path: Path, runtime: RuntimePaths) -> None:
    engine = _create_existing_writable_sqlite_engine(path)
    try:
        with engine.connect() as connection:
            _reserve(connection)
            if recovery_marker(path).exists():
                _finish_locked(connection, path, runtime)
    except ProjectMigrationError:
        raise
    except Exception as error:
        _log_failure(runtime, path, "Verifying an interrupted update", None)
        raise ProjectMigrationError(
            f"The previous update could not be verified. Close other project users and try opening it again. "
            f"Recovery information: {recovery_marker(path)}. Backups: {path.parent / 'DNAO-backups'}.", path=path) from error
    finally:
        engine.dispose()


def inspect_project(path: Path, runtime: RuntimePaths, *, migration_directory: Path | None = None) -> RegisteredImageProjectConnection | ProjectUpgrade:
    path = path.expanduser().resolve()
    _validate_path(path)
    identity = _identity(path)
    try:
        return open_existing_project_database(path, migration_directory=migration_directory or runtime.migration_directory)
    except ProjectRecoveryRequiredError:
        _recover(path, runtime)
        return open_existing_project_database(path, migration_directory=migration_directory or runtime.migration_directory)
    except DefaultProjectInitializationError:
        _log_failure(runtime, path, "Reading installed migration scripts", None)
        raise
    except OutdatedProjectDatabaseError as error:
        source, = error.found_revisions
        if identity != _identity(path):
            raise ProjectMigrationError("The selected project changed. Open it again.", path=path) from error
        return ProjectUpgrade(path, source, identity)


def open_current_writable_engine(path: Path, runtime: RuntimePaths) -> Engine:
    """Validate the same existing-only engine used for the CLI operation."""
    _validate_path(path)
    engine = _create_existing_writable_sqlite_engine(path)
    try:
        try:
            _validate_project_database(engine, path, migration_directory=runtime.migration_directory)
        except ProjectRecoveryRequiredError:
            engine.dispose()
            _recover(path, runtime)
            _validate_project_database(engine, path, migration_directory=runtime.migration_directory)
        return engine
    except Exception:
        engine.dispose()
        raise


def upgrade_existing_project(ticket: ProjectUpgrade, runtime: RuntimePaths, *, automatic: bool = False,
                             migration_directory: Path | None = None,
                             progress: Callable[[str], None] = lambda _message: None) -> Path | None:
    path = ticket.path
    _validate_path(path)
    reminder = runtime.user_state_directory / "default-project-update.json"
    engine = _create_existing_writable_sqlite_engine(path)
    backup = None
    stage = "Reserving the project for update"
    try:
        attempt = {"project": str(path), "identity": list(ticket.identity), "source": ticket.source, "target": HEAD}
        retry_requires_consent = automatic and reminder.exists() and json.loads(reminder.read_text(encoding="utf-8")) == attempt
        if automatic and not retry_requires_consent:
            reminder.parent.mkdir(parents=True, exist_ok=True)
            _write_record(reminder, attempt)
        with engine.connect() as connection:
            _reserve(connection)
            if ticket.identity != _identity(path):
                raise ProjectMigrationError("The selected database file changed. Open it again.", path=path)
            if recovery_marker(path).exists():
                return _finish_locked(connection, path, runtime)
            source = _read_revision(connection, path)
            if source == HEAD:
                _validate_connection(connection, path)
                return None
            if source != ticket.source:
                raise ProjectMigrationError("The project changed after inspection. Open it again.", path=path)
            if retry_requires_consent:
                raise ProjectMigrationError(
                    "A previous automatic update stopped. Use Open Project to explicitly retry after "
                    "checking free space, permissions and other open applications.", path=path)
            stage = "Checking the older project"
            config = migration_config(migration_directory or runtime.migration_directory)
            if source not in bundled_revisions(config):
                raise ValueError("No supported upgrade path")
            if path.stat().st_nlink > 1:
                raise ProjectMigrationError("This database has multiple hard-linked filenames. Open a separate SQLite backup copy to update it safely.", path=path)
            _verify_source(connection, source, config)
            stage = "Creating and checking the backup"
            root = path.parent / "DNAO-backups"
            root.mkdir(exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            directory = root / f"{stamp}-{uuid4().hex}"
            directory.mkdir(mode=0o700)
            _sync_directory(root)
            try:
                backup = _backup(ticket, connection, directory)
            finally:
                (directory / "backup.partial").unlink(missing_ok=True)
            record = dict(project=str(path), identity=list(ticket.identity), source=source, target=HEAD,
                          backup=str(backup), stage="backed_up")
            marker = recovery_marker(path)
            _write_record(marker, record)
            if ticket.identity != _identity(path):
                raise ValueError("Project was replaced during backup")
            stage = "Applying the project update"
            progress("Updating your project…")
            _upgrade_transaction(connection, config)
            stage = "Verifying the updated project"
            progress("Checking the updated project…")
            _validate_connection(connection, path)
            _check_foreign_keys(connection)
            # A crash before commit still exposes the old revision. Only this verified
            # transaction can publish HEAD and make the 'validated' marker recoverable.
            _write_record(marker, dict(record, stage="validated"))
            connection.commit()
        engine.dispose()
        _recover(path, runtime)
        return backup
    except ProjectMigrationError:
        raise
    except Exception as error:
        _log_failure(runtime, path, f"{stage} ({ticket.source} to {HEAD})", backup)
        if backup:
            detail = f"Your verified backup is at {backup}. Open the project again to check recovery."
        else:
            detail = "Check free space and permissions, close other users of this project, then use Open Project to retry."
        raise ProjectMigrationError(f"{stage} failed. {detail}", path=path) from error
    finally:
        engine.dispose()
