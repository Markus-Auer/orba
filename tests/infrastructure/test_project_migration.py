import multiprocessing
import os
import shutil
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from orba.infrastructure import project_migration as migration
from orba.infrastructure.project_database import ProjectDatabaseError
from orba.infrastructure.project_initialization import (
    DefaultProjectInitializationError, ensure_default_project, upgrade_project_database,
)
from orba.infrastructure.project_schema import EXPECTED_PROJECT_DATABASE_REVISION as HEAD, recovery_marker
from orba.infrastructure.runtime_paths import RuntimePaths
from orba.presentation.cli import main


def revision(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("select version_num from alembic_version").fetchone()[0]


@pytest.mark.parametrize("source", sorted(migration.bundled_revisions(migration.migration_config()) - {HEAD}))
def test_each_supported_ancestor_upgrades_once(tmp_path, source, monkeypatch):
    runtime = RuntimePaths.discover()
    path = tmp_path / "project %.sqlite3"
    upgrade_project_database(path, revision=source)
    with sqlite3.connect(path) as db:
        db.execute("create table researcher_notes (note text)")
        db.execute("insert into researcher_notes values ('retained')")
    backup = migration.upgrade_existing_project(migration.inspect_project(path, runtime), runtime)
    assert revision(backup) == source
    for project in (path, backup):
        with sqlite3.connect(project) as db:
            assert db.execute("select note from researcher_notes").fetchone() == ("retained",)
    monkeypatch.setattr(migration, "_verify_source", lambda *args: pytest.fail("historical reconstruction on current open"))
    monkeypatch.setattr(migration, "migration_config", lambda *args: pytest.fail("Alembic on current open"))
    migration.inspect_project(path, runtime).close()
    assert revision(path) == HEAD
    assert list(path.parent.glob("DNAO-backups/*/backup.sqlite3")) == [backup]
    with pytest.raises(ProjectDatabaseError, match="Copy the archived backup"):
        migration.inspect_project(backup, runtime)


def test_backup_includes_committed_wal_and_preserves_previous_backups(tmp_path):
    runtime = RuntimePaths.discover()
    path = tmp_path / "wal.sqlite3"
    upgrade_project_database(path, revision="0007_binding_site_regions")
    with closing(sqlite3.connect(path)) as db:
        db.execute("pragma journal_mode=wal")
        db.execute("pragma wal_autocheckpoint=0")
        db.execute("create table lab (name text)")
        db.execute("insert into lab values ('WAL only')")
        db.commit()
        assert Path(str(path) + "-wal").stat().st_size > 0
        backup = migration.upgrade_existing_project(migration.inspect_project(path, runtime), runtime)
    with sqlite3.connect(backup) as saved:
        assert saved.execute("select * from lab").fetchone() == ("WAL only",)
    original = backup.read_bytes()
    second = tmp_path / "second.sqlite3"
    shutil.copyfile(backup, second)
    other = migration.upgrade_existing_project(migration.inspect_project(second, runtime), runtime)
    assert other != backup and original == backup.read_bytes()
    with sqlite3.connect(other) as saved:
        assert saved.execute("select * from lab").fetchone() == ("WAL only",)


@pytest.mark.parametrize("failure", ["historical", "backup", "space"])
def test_preflight_failures_stop_managed_retry(tmp_path, monkeypatch, failure):
    runtime = RuntimePaths.discover()
    path = runtime.default_project.database_path
    source = "0007_binding_site_regions"
    upgrade_project_database(path, revision=source)
    if failure == "historical":
        with sqlite3.connect(path) as db:
            db.execute("alter table registered_images rename to missing")
    elif failure == "space":
        monkeypatch.setattr(shutil, "disk_usage", lambda _path: shutil._ntuple_diskusage(0, 0, 0))
    else:
        def denied(*args):
            raise PermissionError("test backup denied")
        monkeypatch.setattr(migration, "_backup", denied)
    with pytest.raises(migration.ProjectMigrationError, match="failed"):
        ensure_default_project(runtime)
    with pytest.raises(migration.ProjectMigrationError, match="explicitly retry"):
        ensure_default_project(runtime)
    assert revision(path) == source and not recovery_marker(path).exists()
    assert not list(path.parent.glob("DNAO-backups/*/backup.sqlite3"))
    assert (runtime.user_log_directory / "project-migration.log").is_file()


def test_cli_reads_validate_and_init_is_explicit(tmp_path, capsys):
    path = tmp_path / "db.sqlite3"
    args = ["--db-path", str(path)]
    assert main(args + ["images", "list"]) == 1 and not path.exists()
    upgrade_project_database(path, revision="0002_sam_segmentation_artifacts")
    assert main(args + ["images", "list"]) == 1
    assert "init" in capsys.readouterr().err and not (tmp_path / "DNAO-backups").exists()
    assert main(args + ["init"]) == 0 and "Verified backup:" in capsys.readouterr().out
    assert main(args + ["images", "list"]) == 0


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_frozen_upgrade_uses_only_installed_scripts(tmp_path, monkeypatch, platform):
    runtime = RuntimePaths.discover()
    installed = tmp_path / "read only ü %" / "_internal" / "orba"
    resources = installed / "infrastructure/migrations"
    shutil.copytree(runtime.migration_directory, resources)
    runtime = replace(runtime, resource_directory=installed, frozen=True, platform_name=platform, python_executable=None)
    monkeypatch.chdir(tmp_path)
    outside = tmp_path / "research"
    path = outside / "project ü.sqlite3"
    upgrade_project_database(path, revision="0002_sam_segmentation_artifacts")
    missing = resources / "versions/0006_alignment_reflection.py"
    script = missing.read_bytes()
    missing.unlink()
    with pytest.warns(UserWarning), pytest.raises(DefaultProjectInitializationError):
        migration.inspect_project(path, runtime)
    assert not (outside / "DNAO-backups").exists()
    missing.write_bytes(script)
    backup = migration.upgrade_existing_project(migration.inspect_project(path, runtime), runtime)
    assert backup.is_relative_to(outside) and revision(path) == HEAD


def _interrupt(path, phase):
    runtime = RuntimePaths.discover()
    ticket = migration.inspect_project(path, runtime)
    if phase == "postcommit":
        migration._recover = lambda *_: os._exit(36)
    else:
        original = migration._write_record
        def write(record_path, record):
            original(record_path, record)
            if record_path == recovery_marker(path) and record["stage"] == phase:
                os._exit(36)
        migration._write_record = write
    migration.upgrade_existing_project(ticket, runtime, automatic=True)


@pytest.mark.parametrize("phase", ["backed_up", "validated", "postcommit"])
def test_interrupted_real_process_reopens_only_verified_commit(tmp_path, phase):
    runtime = RuntimePaths.discover()
    path = runtime.default_project.database_path
    source = "0007_binding_site_regions"
    upgrade_project_database(path, revision=source)
    worker = multiprocessing.get_context("spawn").Process(target=_interrupt, args=(path, phase))
    worker.start()
    worker.join(25)
    assert worker.exitcode == 36
    backup, = path.parent.glob("DNAO-backups/*/backup.sqlite3")
    assert revision(backup) == source and recovery_marker(path).is_file()
    if phase == "postcommit":
        migration.inspect_project(path, runtime).close()
        assert revision(path) == HEAD and not recovery_marker(path).exists()
    else:
        with pytest.raises(migration.ProjectMigrationError, match=str(backup)):
            migration.inspect_project(path, runtime)
        assert revision(path) == source and recovery_marker(path).is_file()
        copy = tmp_path / "recovered.sqlite3"
        shutil.copyfile(backup, copy)
        upgrade_project_database(copy)
        assert revision(copy) == HEAD
    assert revision(backup) == source


def _compete(path, ready):
    runtime = RuntimePaths.discover()
    ticket = migration.inspect_project(path, runtime)
    ready.wait(timeout=15)
    migration.upgrade_existing_project(ticket, runtime)


def test_competing_processes_create_one_backup(tmp_path):
    path = tmp_path / "race.sqlite3"
    upgrade_project_database(path, revision="0002_sam_segmentation_artifacts")
    context = multiprocessing.get_context("spawn")
    ready = context.Barrier(2)
    workers = [context.Process(target=_compete, args=(path, ready)) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(25)
        assert worker.exitcode == 0
    assert len(list(tmp_path.glob("DNAO-backups/*/backup.sqlite3"))) == 1
    assert revision(path) == HEAD and not recovery_marker(path).exists()


def test_failed_real_alembic_revision_preserves_backup_and_blocks_retry(tmp_path):
    runtime = RuntimePaths.discover()
    scripts = tmp_path / "fault-injected"
    shutil.copytree(runtime.migration_directory, scripts)
    final = scripts / "versions/0008_manual_particle_presence.py"
    final.write_text(final.read_text().replace("def downgrade():", "    raise RuntimeError('after create table')\n\ndef downgrade():"))
    source = "0007_binding_site_regions"
    path = tmp_path / "project.sqlite3"
    upgrade_project_database(path, revision=source)
    ticket = migration.inspect_project(path, runtime)
    with pytest.raises(migration.ProjectMigrationError, match="verified backup"):
        migration.upgrade_existing_project(ticket, runtime, migration_directory=scripts)
    backup, = path.parent.glob("DNAO-backups/*/backup.sqlite3")
    assert revision(backup) == revision(path) == source
    with sqlite3.connect(path) as db:
        assert not db.execute("select 1 from sqlite_master where name='protein_manual_particle_presence'").fetchone()
    with pytest.raises(migration.ProjectMigrationError, match="interrupted"):
        migration.inspect_project(path, runtime)


def test_legacy_revision_database_upgrades_with_registered_data(tmp_path):
    # The publication repository has no development tags. Use the bundled
    # historical schema revision to exercise the same data-preservation path.
    path = tmp_path / "release.sqlite3"
    upgrade_project_database(path, revision="0002_sam_segmentation_artifacts")
    with sqlite3.connect(path) as db:
        db.execute("insert into registered_images values ('id','source.tif','Image','digest',42,5,5,'tif','2020-01-01')")
    upgrade_project_database(path)
    with sqlite3.connect(path) as db:
        assert db.execute("select image_id, original_path from registered_images").fetchall() == [("id", "source.tif")]


def test_writer_contention_and_swapped_selection(tmp_path):
    runtime = RuntimePaths.discover()
    path = tmp_path / "locked.sqlite3"
    source = "0007_binding_site_regions"
    upgrade_project_database(path, revision=source)
    ticket = migration.inspect_project(path, runtime)
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("begin immediate")
        with pytest.raises(migration.ProjectMigrationError, match="close other users"):
            migration.upgrade_existing_project(ticket, runtime)
    replacement = tmp_path / "replacement.sqlite3"
    upgrade_project_database(replacement, revision=source)
    replacement.replace(path)
    with pytest.raises(migration.ProjectMigrationError, match="file changed"):
        migration.upgrade_existing_project(ticket, runtime)
    assert revision(path) == source and not (tmp_path / "DNAO-backups").exists()


def test_backup_verification_failure_never_runs_project_migrations(tmp_path, monkeypatch):
    runtime = RuntimePaths.discover()
    path = tmp_path / "test.sqlite3"
    upgrade_project_database(path, revision="0007_binding_site_regions")
    original = migration._verify_backup
    def corrupt_copy(temporary, source):
        with sqlite3.connect(temporary) as db:
            db.execute("delete from alembic_version")
        original(temporary, source)
    monkeypatch.setattr(migration, "_verify_backup", corrupt_copy)
    with pytest.raises(migration.ProjectMigrationError, match="backup failed"):
        migration.upgrade_existing_project(migration.inspect_project(path, runtime), runtime)
    assert revision(path) == "0007_binding_site_regions"
    assert not recovery_marker(path).exists()
    assert not list(tmp_path.glob("DNAO-backups/*/backup.*"))


@pytest.mark.parametrize("damage", ["revision", "relationships"])
def test_post_migration_verification_blocks_bad_results(tmp_path, monkeypatch, damage):
    runtime = RuntimePaths.discover()
    path = tmp_path / "invalid-result.sqlite3"
    upgrade_project_database(path, revision="0007_binding_site_regions")
    upgrade = migration._upgrade_transaction
    def break_result(connection, config):
        upgrade(connection, config)
        if damage == "revision":
            connection.exec_driver_sql("update alembic_version set version_num='bad'")
        else:
            connection.exec_driver_sql("pragma defer_foreign_keys=ON")
            connection.exec_driver_sql("insert into protein_manual_particle_presence values ('no','such','site')")
    monkeypatch.setattr(migration, "_upgrade_transaction", break_result)
    with pytest.raises(migration.ProjectMigrationError, match="verified backup"):
        migration.upgrade_existing_project(migration.inspect_project(path, runtime), runtime)
    backup, = tmp_path.glob("DNAO-backups/*/backup.sqlite3")
    assert revision(backup) == revision(path) == "0007_binding_site_regions"
    assert recovery_marker(path).exists()
