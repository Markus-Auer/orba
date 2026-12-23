from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
from PIL import Image
from sqlalchemy import event, text
from sqlalchemy.exc import OperationalError

from orba.infrastructure.project_initialization import upgrade_project_database

from orba.application.register_image import (
    DuplicateImageRegistrationError,
    RegisterImage,
)
from orba.application.register_images import (
    BatchImageRegistrationAborted,
    BatchImageRegistrationFailureReason,
)
from orba.application.remove_registered_image import (
    RegisteredImageNotFoundError,
)
from orba.application.run_configured_segmentation import (
    RunConfiguredSegmentationCommand,
)
from orba.application.run_segmentation import (
    SegmentationFailureReason,
)
from orba.application.segmentation_ports import (
    SegmentationRunConfiguration,
)
from orba.domain.images import RegisteredImage
from orba.domain.segmentation import SegmentationJobStatus
from orba.infrastructure import project_database
from orba.infrastructure.database import (
    create_session_factory,
    create_sqlite_engine,
)
from orba.infrastructure.project_database import (
    EXPECTED_PROJECT_DATABASE_REVISION,
    ClosedProjectDatabaseError,
    IncompatibleProjectDatabaseError,
    MalformedProjectDatabaseRevisionError,
    MissingProjectDatabaseRevisionError,
    OutdatedProjectDatabaseError,
    ProjectDatabaseMissingError,
    ProjectDatabaseNotAFileError,
    ProjectDatabaseOpenError,
    ProjectDatabaseSchemaMismatchError,
    ProjectImageRemovalError,
    UninitializedProjectDatabaseError,
    open_existing_project_database,
    register_image_in_existing_project,
    register_images_from_folder_in_existing_project,
    remove_all_registered_images_from_existing_project,
    remove_registered_image_from_existing_project,
    run_configured_segmentation_in_existing_project,
)
from orba.infrastructure.project_artifacts import (
    ArtifactCleanupIssue,
    ArtifactCleanupIssueReason,
    ArtifactCleanupResult,
)
from orba.infrastructure.sqlalchemy_repositories import (
    SqlAlchemyImageRepository,
)


def test_missing_path_is_rejected_without_creating_a_file(tmp_path: Path) -> None:
    database_path = tmp_path / "missing.sqlite3"

    with pytest.raises(ProjectDatabaseMissingError):
        open_existing_project_database(database_path)

    assert not database_path.exists()


def test_directory_path_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ProjectDatabaseNotAFileError):
        open_existing_project_database(tmp_path)


def test_non_sqlite_file_is_rejected(tmp_path: Path) -> None:
    database_path = tmp_path / "not-sqlite.sqlite3"
    database_path.write_text("not a database", encoding="utf-8")

    with pytest.raises(ProjectDatabaseOpenError):
        open_existing_project_database(database_path)


def test_empty_sqlite_database_is_uninitialized(tmp_path: Path) -> None:
    database_path = tmp_path / "empty.sqlite3"
    sqlite3.connect(database_path).close()

    with pytest.raises(UninitializedProjectDatabaseError):
        open_existing_project_database(database_path)


def test_database_without_alembic_version_is_rejected(tmp_path: Path) -> None:
    database_path = tmp_path / "no-revision.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.execute("CREATE TABLE registered_images (image_id TEXT)")

    with pytest.raises(MissingProjectDatabaseRevisionError):
        open_existing_project_database(database_path)


@pytest.mark.parametrize(
    "revision_rows",
    [(), (None,), ("",), ("one", "two")],
)
def test_malformed_alembic_revisions_are_rejected(
    tmp_path: Path, revision_rows: tuple[str | None, ...]
) -> None:
    database_path = tmp_path / "malformed-revision.sqlite3"
    _create_revision_fixture(database_path, revision_rows)

    with pytest.raises(MalformedProjectDatabaseRevisionError):
        open_existing_project_database(database_path)


def test_known_older_revision_is_rejected_as_outdated(tmp_path: Path) -> None:
    database_path = tmp_path / "outdated.sqlite3"
    _create_revision_fixture(database_path, ("0001_initial_schema",))

    with pytest.raises(OutdatedProjectDatabaseError) as raised:
        open_existing_project_database(database_path)

    assert raised.value.expected_revision == EXPECTED_PROJECT_DATABASE_REVISION
    assert raised.value.found_revisions == ("0001_initial_schema",)


def test_unknown_revision_is_rejected_as_incompatible(tmp_path: Path) -> None:
    database_path = tmp_path / "future.sqlite3"
    _create_revision_fixture(database_path, ("9999_future_schema",))

    with pytest.raises(IncompatibleProjectDatabaseError):
        open_existing_project_database(database_path)


def test_matching_revision_with_wrong_image_schema_is_rejected(tmp_path: Path) -> None:
    database_path = tmp_path / "wrong-schema.sqlite3"
    _create_revision_fixture(database_path, (EXPECTED_PROJECT_DATABASE_REVISION,))

    with pytest.raises(ProjectDatabaseSchemaMismatchError):
        open_existing_project_database(database_path)


def test_current_empty_database_opens_and_lists_no_images(tmp_path: Path) -> None:
    database_path = tmp_path / "current.sqlite3"
    _upgrade_to_head(database_path)

    project = open_existing_project_database(database_path)
    try:
        assert project.list_registered_images() == ()
    finally:
        project.close()


def test_browsing_connection_remains_query_only(tmp_path: Path) -> None:
    database_path = tmp_path / "query-only.sqlite3"
    _upgrade_to_head(database_path)
    project = open_existing_project_database(database_path)

    try:
        with project._engine.connect() as connection:
            assert connection.execute(text("PRAGMA query_only")).scalar_one() == 1
            with pytest.raises(OperationalError):
                connection.execute(
                    text(
                        "INSERT INTO registered_images "
                        "(image_id, original_path, display_name, content_sha256, "
                        "file_size_bytes, width_px, height_px, image_format, "
                        "registered_at) VALUES "
                        "('id', '/tmp/image.png', 'image.png', :digest, 1, 1, 1, "
                        "'png', '2026-01-01T00:00:00+00:00')"
                    ),
                    {"digest": "a" * 64},
                )
    finally:
        project.close()


def test_short_lived_writer_registers_in_selected_existing_project(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "current.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (20, 10), color=128).save(image_path)

    image = register_image_in_existing_project(database_path, image_path)

    project = open_existing_project_database(database_path)
    try:
        assert project.database_path == database_path.resolve()
        assert project.get_registered_image(image.image_id).original_path == str(
            image_path.resolve()
        )
    finally:
        project.close()


def test_short_lived_writer_does_not_create_a_missing_database(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "missing.sqlite3"
    image_path = tmp_path / "sample.png"
    Image.new("L", (20, 10), color=128).save(image_path)

    with pytest.raises(ProjectDatabaseMissingError):
        register_image_in_existing_project(database_path, image_path)

    assert not database_path.exists()


def test_folder_writer_registers_partial_batch_skips_duplicates_and_preserves_sources(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "project.sqlite3"
    folder = tmp_path / "images"
    folder.mkdir()
    _upgrade_to_head(database_path)
    first_path = folder / "first.png"
    copy_path = folder / "copy.png"
    second_path = folder / "second.tif"
    corrupt_path = folder / "corrupt.png"
    Image.new("L", (20, 10), color=64).save(first_path)
    copy_path.write_bytes(first_path.read_bytes())
    Image.new("L", (8, 12), color=192).save(second_path)
    corrupt_path.write_bytes(b"not an image")
    (folder / "notes.txt").write_text("ignored", encoding="utf-8")
    source_contents = {
        path.name: path.read_bytes()
        for path in (first_path, copy_path, second_path, corrupt_path)
    }

    first_result = register_images_from_folder_in_existing_project(
        database_path,
        folder,
    )
    second_result = register_images_from_folder_in_existing_project(
        database_path,
        folder,
    )

    assert len(first_result.registered) == 2
    assert len(first_result.already_registered) == 1
    assert len(first_result.failed) == 1
    assert first_result.failed[0].reason is (
        BatchImageRegistrationFailureReason.UNREADABLE
    )
    assert len(second_result.registered) == 0
    assert len(second_result.already_registered) == 3
    assert len(second_result.failed) == 1
    with sqlite3.connect(database_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM registered_images"
        ).fetchone()[0] == 2
    assert {
        path.name: path.read_bytes()
        for path in (first_path, copy_path, second_path, corrupt_path)
    } == source_contents


def test_folder_writer_commits_before_fundamental_failure_and_reports_remainder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "project.sqlite3"
    folder = tmp_path / "images"
    folder.mkdir()
    _upgrade_to_head(database_path)
    for index, color in enumerate((32, 96, 160), start=1):
        Image.new("L", (10, 10), color=color).save(
            folder / f"{index}.png"
        )
    original_handle = RegisterImage.handle
    calls = 0

    def fail_second(self, command):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated project failure")
        return original_handle(self, command)

    monkeypatch.setattr(RegisterImage, "handle", fail_second)

    with pytest.raises(BatchImageRegistrationAborted) as raised:
        register_images_from_folder_in_existing_project(database_path, folder)

    assert len(raised.value.partial_result.registered) == 1
    assert tuple(path.name for path in raised.value.unprocessed_paths) == (
        "2.png",
        "3.png",
    )
    with sqlite3.connect(database_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM registered_images"
        ).fetchone()[0] == 1


def test_removed_image_can_be_registered_from_folder_again_with_a_new_id(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "project.sqlite3"
    folder = tmp_path / "images"
    folder.mkdir()
    image_path = folder / "sample.png"
    Image.new("L", (10, 10), color=128).save(image_path)
    _upgrade_to_head(database_path)

    first = register_images_from_folder_in_existing_project(database_path, folder)
    first_id = first.registered[0].image_id
    remove_registered_image_from_existing_project(
        database_path,
        first_id,
        tmp_path / "artifacts",
    )
    second = register_images_from_folder_in_existing_project(database_path, folder)

    assert len(second.registered) == 1
    assert second.registered[0].image_id != first_id
    with sqlite3.connect(database_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM registered_images"
        ).fetchone()[0] == 1
        assert connection.execute(
            "SELECT COUNT(*) FROM segmentation_jobs"
        ).fetchone()[0] == 0


def test_folder_writer_handles_one_hundred_images(tmp_path: Path) -> None:
    database_path = tmp_path / "project.sqlite3"
    folder = tmp_path / "images"
    folder.mkdir()
    _upgrade_to_head(database_path)
    for index in range(100):
        Image.new("L", (4, 4), color=index).save(folder / f"{index:03d}.png")

    result = register_images_from_folder_in_existing_project(database_path, folder)
    repeated = register_images_from_folder_in_existing_project(database_path, folder)

    assert len(result.registered) == 100
    assert result.already_registered == ()
    assert result.failed == ()
    assert tuple(item.source_path.name for item in result.registered) == tuple(
        f"{index:03d}.png" for index in range(100)
    )
    assert repeated.registered == ()
    assert len(repeated.already_registered) == 100
    assert repeated.failed == ()
    with sqlite3.connect(database_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM registered_images"
        ).fetchone()[0] == 100


def test_short_lived_segmentation_writer_persists_and_read_only_connection_queries_result(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "current.sqlite3"
    image_path = tmp_path / "sample.png"
    artifact_root = tmp_path / "artifacts"
    _upgrade_to_head(database_path)
    Image.new("L", (20, 10), color=128).save(image_path)
    image = _registered_image(image_path)
    _persist_image(database_path, image)

    run_result = run_configured_segmentation_in_existing_project(
        database_path,
        RunConfiguredSegmentationCommand(
            image_id=image.image_id,
            configuration=SegmentationRunConfiguration(),
        ),
        artifact_root,
    )

    assert run_result.status is SegmentationJobStatus.COMPLETED
    assert run_result.strategy_name == "mock"
    assert run_result.candidate_count == 2
    assert run_result.visualization_path == str(
        artifact_root
        / "segmentations"
        / run_result.job_id
        / "overlay.png"
    )
    assert Path(run_result.visualization_path).exists()

    project = open_existing_project_database(database_path)
    try:
        persisted = project.get_segmentation_result(run_result.job_id)
        latest = project.get_latest_completed_segmentation_result(image.image_id)
        with project._engine.connect() as connection:
            assert connection.execute(text("PRAGMA query_only")).scalar_one() == 1
    finally:
        project.close()

    assert persisted.job.job_id == run_result.job_id
    assert persisted.job.image_id == image.image_id
    assert persisted.statistics.candidate_count == 2
    assert latest is not None
    assert latest.job.job_id == run_result.job_id


def test_repeated_runs_are_preserved_and_failed_latest_does_not_hide_completion(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "current.sqlite3"
    image_path = tmp_path / "sample.png"
    artifact_root = tmp_path / "artifacts"
    _upgrade_to_head(database_path)
    Image.new("L", (20, 10), color=128).save(image_path)
    image = _registered_image(image_path)
    _persist_image(database_path, image)
    command = RunConfiguredSegmentationCommand(
        image_id=image.image_id,
        configuration=SegmentationRunConfiguration(),
    )

    first = run_configured_segmentation_in_existing_project(
        database_path,
        command,
        artifact_root,
    )
    image_path.unlink()
    failed = run_configured_segmentation_in_existing_project(
        database_path,
        command,
        artifact_root,
    )

    project = open_existing_project_database(database_path)
    try:
        preferred_after_failure = (
            project.get_latest_completed_segmentation_result(image.image_id)
        )
        first_result = project.get_segmentation_result(first.job_id)
        failed_result = project.get_segmentation_result(failed.job_id)
    finally:
        project.close()

    assert first.status is SegmentationJobStatus.COMPLETED
    assert failed.status is SegmentationJobStatus.FAILED
    assert failed.job_id != first.job_id
    assert preferred_after_failure is not None
    assert preferred_after_failure.job.job_id == first.job_id
    assert first_result.statistics.candidate_count == 2
    assert failed_result.statistics.candidate_count == 0

    Image.new("L", (20, 10), color=128).save(image_path)
    second = run_configured_segmentation_in_existing_project(
        database_path,
        command,
        artifact_root,
    )
    project = open_existing_project_database(database_path)
    try:
        preferred_after_second = (
            project.get_latest_completed_segmentation_result(image.image_id)
        )
    finally:
        project.close()

    assert second.status is SegmentationJobStatus.COMPLETED
    assert second.job_id not in {first.job_id, failed.job_id}
    assert preferred_after_second is not None
    assert preferred_after_second.job.job_id == second.job_id


def test_short_lived_segmentation_writer_does_not_create_missing_database(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "missing.sqlite3"

    with pytest.raises(ProjectDatabaseMissingError):
        run_configured_segmentation_in_existing_project(
            database_path,
            RunConfiguredSegmentationCommand(
                image_id="image-1",
                configuration=SegmentationRunConfiguration(),
            ),
            tmp_path / "artifacts",
        )

    assert not database_path.exists()


def test_missing_registered_source_persists_failed_job_without_candidates(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "current.sqlite3"
    missing_image_path = tmp_path / "missing.png"
    _upgrade_to_head(database_path)
    image = _registered_image(missing_image_path)
    _persist_image(database_path, image)

    run_result = run_configured_segmentation_in_existing_project(
        database_path,
        RunConfiguredSegmentationCommand(
            image_id=image.image_id,
            configuration=SegmentationRunConfiguration(),
        ),
        tmp_path / "artifacts",
    )

    assert run_result.status is SegmentationJobStatus.FAILED
    assert run_result.failure_reason is SegmentationFailureReason.SOURCE_MISSING

    project = open_existing_project_database(database_path)
    try:
        persisted = project.get_segmentation_result(run_result.job_id)
    finally:
        project.close()

    assert persisted.job.status is SegmentationJobStatus.FAILED
    assert persisted.candidates == ()
    assert persisted.job.visualization_path is None


@pytest.mark.parametrize(
    ("revision", "expected_error"),
    [
        ("0001_initial_schema", OutdatedProjectDatabaseError),
        ("9999_future_schema", IncompatibleProjectDatabaseError),
    ],
)
def test_short_lived_writer_rejects_non_current_database_revisions(
    tmp_path: Path, revision: str, expected_error: type[Exception]
) -> None:
    database_path = tmp_path / f"{revision}.sqlite3"
    image_path = tmp_path / "sample.png"
    _create_revision_fixture(database_path, (revision,))
    Image.new("L", (20, 10), color=128).save(image_path)

    with pytest.raises(expected_error):
        register_image_in_existing_project(database_path, image_path)

    with sqlite3.connect(database_path) as connection:
        assert (
            connection.execute("SELECT COUNT(*) FROM registered_images").fetchone()[0]
            == 0
        )


def test_short_lived_writer_returns_connections_and_disposes_after_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_path = tmp_path / "lifecycle-write.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (20, 10), color=128).save(image_path)
    created_engines = []
    checkouts = 0
    checkins = 0
    dispose_calls = 0
    original_factory = project_database._create_existing_writable_sqlite_engine

    def instrumented_factory(path: Path):
        nonlocal checkouts, checkins, dispose_calls
        engine = original_factory(path)
        created_engines.append(engine)
        original_dispose = engine.dispose

        def record_dispose() -> None:
            nonlocal dispose_calls
            dispose_calls += 1
            original_dispose()

        engine.dispose = record_dispose  # type: ignore[method-assign]

        @event.listens_for(engine, "checkout")
        def count_checkout(*_args) -> None:  # type: ignore[no-untyped-def]
            nonlocal checkouts
            checkouts += 1

        @event.listens_for(engine, "checkin")
        def count_checkin(*_args) -> None:  # type: ignore[no-untyped-def]
            nonlocal checkins
            checkins += 1

        return engine

    monkeypatch.setattr(
        project_database,
        "_create_existing_writable_sqlite_engine",
        instrumented_factory,
    )

    register_image_in_existing_project(database_path, image_path)
    with pytest.raises(DuplicateImageRegistrationError):
        register_image_in_existing_project(database_path, image_path)

    assert len(created_engines) == 2
    assert dispose_calls == 2
    assert checkouts == checkins
    assert checkouts >= 2


def test_current_database_lists_and_gets_registered_images(tmp_path: Path) -> None:
    database_path = tmp_path / "populated.sqlite3"
    _upgrade_to_head(database_path)
    image = _registered_image(database_path.parent / "sample.png")
    _persist_image(database_path, image)

    project = open_existing_project_database(database_path)
    try:
        summaries = project.list_registered_images()
        details = project.get_registered_image(image.image_id)
    finally:
        project.close()

    assert [summary.image_id for summary in summaries] == [image.image_id]
    assert details.image_id == image.image_id
    assert details.original_path == image.original_path


def test_unknown_image_preserves_application_query_error(tmp_path: Path) -> None:
    database_path = tmp_path / "current.sqlite3"
    _upgrade_to_head(database_path)
    project = open_existing_project_database(database_path)

    try:
        with pytest.raises(ValueError, match="Registered image not found: missing"):
            project.get_registered_image("missing")
    finally:
        project.close()


def test_queries_return_pool_connections_after_success_and_failure(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "lifecycle.sqlite3"
    _upgrade_to_head(database_path)
    project = open_existing_project_database(database_path)
    checkouts = 0
    checkins = 0

    @event.listens_for(project._engine, "checkout")
    def count_checkout(*_args) -> None:  # type: ignore[no-untyped-def]
        nonlocal checkouts
        checkouts += 1

    @event.listens_for(project._engine, "checkin")
    def count_checkin(*_args) -> None:  # type: ignore[no-untyped-def]
        nonlocal checkins
        checkins += 1

    try:
        assert project.list_registered_images() == ()
        with pytest.raises(ValueError):
            project.get_registered_image("missing")
    finally:
        project.close()

    assert checkouts == 2
    assert checkins == 2


def test_close_is_idempotent_and_queries_after_close_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_path = tmp_path / "close.sqlite3"
    _upgrade_to_head(database_path)
    project = open_existing_project_database(database_path)
    dispose_calls = 0
    original_dispose = project._engine.dispose

    def record_dispose() -> None:
        nonlocal dispose_calls
        dispose_calls += 1
        original_dispose()

    monkeypatch.setattr(project._engine, "dispose", record_dispose)

    project.close()
    project.close()

    assert dispose_calls == 1
    with pytest.raises(ClosedProjectDatabaseError):
        project.list_registered_images()
    with pytest.raises(ClosedProjectDatabaseError):
        project.get_registered_image("image-1")


def test_database_path_with_spaces_and_special_characters_works(
    tmp_path: Path,
) -> None:
    migration_path = tmp_path / "migration-source.sqlite3"
    database_path = tmp_path / "project space # % ü.sqlite3"
    _upgrade_to_head(migration_path)
    migration_path.rename(database_path)

    project = open_existing_project_database(database_path)
    try:
        assert project.list_registered_images() == ()
    finally:
        project.close()


def test_short_lived_removal_deletes_all_rows_and_owned_artifacts_but_not_source(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "current.sqlite3"
    image_path = tmp_path / "research" / "sample.png"
    artifact_root = tmp_path / "artifacts"
    image_path.parent.mkdir()
    _upgrade_to_head(database_path)
    Image.new("L", (20, 10), color=128).save(image_path)
    source_bytes = image_path.read_bytes()
    image = _registered_image(image_path)
    _persist_image(database_path, image)
    command = RunConfiguredSegmentationCommand(
        image_id=image.image_id,
        configuration=SegmentationRunConfiguration(),
    )
    first = run_configured_segmentation_in_existing_project(
        database_path,
        command,
        artifact_root,
    )
    second = run_configured_segmentation_in_existing_project(
        database_path,
        command,
        artifact_root,
    )

    result = remove_registered_image_from_existing_project(
        database_path,
        image.image_id,
        artifact_root,
    )

    assert result.image_id == image.image_id
    assert result.removed_job_count == 2
    assert result.artifact_cleanup_issue_count == 0
    assert image_path.read_bytes() == source_bytes
    assert first.visualization_path is not None
    assert second.visualization_path is not None
    assert not Path(first.visualization_path).exists()
    assert not Path(second.visualization_path).exists()
    with sqlite3.connect(database_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM registered_images"
        ).fetchone()[0] == 0
        assert connection.execute(
            "SELECT COUNT(*) FROM segmentation_jobs"
        ).fetchone()[0] == 0
        assert connection.execute(
            "SELECT COUNT(*) FROM segmentation_candidates"
        ).fetchone()[0] == 0


def test_short_lived_removal_reports_cleanup_failure_after_database_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "current.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (20, 10), color=128).save(image_path)
    image = _registered_image(image_path)
    _persist_image(database_path, image)

    monkeypatch.setattr(
        project_database,
        "cleanup_segmentation_artifacts",
        lambda *_args: ArtifactCleanupResult(
            removed_file_count=0,
            issues=(
                ArtifactCleanupIssue(
                    "job-1",
                    ArtifactCleanupIssueReason.FILE_DELETE_FAILED,
                ),
            ),
        ),
    )

    result = remove_registered_image_from_existing_project(
        database_path,
        image.image_id,
        tmp_path / "artifacts",
    )

    assert result.artifact_cleanup_issue_count == 1
    with sqlite3.connect(database_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM registered_images"
        ).fetchone()[0] == 0
    assert image_path.exists()


def test_short_lived_removal_rolls_back_and_skips_cleanup_on_database_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "current.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (20, 10), color=128).save(image_path)
    image = _registered_image(image_path)
    _persist_image(database_path, image)
    cleanup_calls = []

    def fail_remove(*_args) -> bool:
        raise OperationalError("DELETE", {}, RuntimeError("write failed"))

    monkeypatch.setattr(SqlAlchemyImageRepository, "remove", fail_remove)
    monkeypatch.setattr(
        project_database,
        "cleanup_segmentation_artifacts",
        lambda *args: cleanup_calls.append(args),
    )

    with pytest.raises(ProjectImageRemovalError):
        remove_registered_image_from_existing_project(
            database_path,
            image.image_id,
            tmp_path / "artifacts",
        )

    with sqlite3.connect(database_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM registered_images"
        ).fetchone()[0] == 1
    assert cleanup_calls == []


def test_remove_all_rolls_back_prior_deletions_and_skips_artifact_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_path = tmp_path / "current.sqlite3"
    _upgrade_to_head(database_path)
    for index in (1, 2):
        image_path = tmp_path / f"image-{index}.png"
        Image.new("L", (20, 10), color=128).save(image_path)
        image = replace(_registered_image(image_path), image_id=f"image-{index}")
        _persist_image(database_path, image)

    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TRIGGER reject_last_image_delete BEFORE DELETE ON registered_images
            WHEN OLD.image_id = 'image-2'
            BEGIN SELECT RAISE(ABORT, 'delete failed'); END
            """
        )

    cleanup_calls = []
    monkeypatch.setattr(
        project_database,
        "cleanup_segmentation_artifacts",
        lambda *args: cleanup_calls.append(args),
    )
    with pytest.raises(ProjectImageRemovalError):
        remove_all_registered_images_from_existing_project(
            database_path, tmp_path / "artifacts"
        )

    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM registered_images").fetchone()[0] == 2
    assert cleanup_calls == []


def test_short_lived_removal_rejects_unknown_image_without_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "current.sqlite3"
    _upgrade_to_head(database_path)
    cleanup_calls = []
    monkeypatch.setattr(
        project_database,
        "cleanup_segmentation_artifacts",
        lambda *args: cleanup_calls.append(args),
    )

    with pytest.raises(RegisteredImageNotFoundError):
        remove_registered_image_from_existing_project(
            database_path,
            "missing",
            tmp_path / "artifacts",
        )

    assert cleanup_calls == []


def _upgrade_to_head(database_path: Path) -> None:
    upgrade_project_database(database_path, revision="head")


def _create_revision_fixture(
    database_path: Path, revisions: tuple[str | None, ...]
) -> None:
    with sqlite3.connect(database_path) as connection:
        connection.execute("CREATE TABLE registered_images (image_id TEXT)")
        connection.execute("CREATE TABLE alembic_version (version_num TEXT)")
        connection.executemany(
            "INSERT INTO alembic_version (version_num) VALUES (?)",
            ((revision,) for revision in revisions),
        )


def _registered_image(image_path: Path) -> RegisteredImage:
    return RegisteredImage(
        image_id="image-1",
        original_path=str(image_path),
        display_name=image_path.name,
        content_sha256="a" * 64,
        file_size_bytes=123,
        width_px=20,
        height_px=10,
        image_format="png",
        registered_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


def _persist_image(database_path: Path, image: RegisteredImage) -> None:
    engine = create_sqlite_engine(database_path)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            SqlAlchemyImageRepository(session).add(image)
            session.commit()
    finally:
        engine.dispose()
