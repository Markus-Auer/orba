from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import pytest

from orba.application.register_image import (
    DuplicateImageRegistrationError,
)
from orba.application.register_images import (
    BatchImageRegistrationAborted,
    RegisteredBatchImage,
    RegisterImagesResult,
)
from orba.infrastructure.image_discovery import (
    ImageFolderDiscoveryError,
)
from orba.application.remove_registered_image import (
    RegisteredImageNotFoundError,
)
from orba.application.segmentation_ports import (
    SegmentationRunConfiguration,
)
from orba.infrastructure import project_database
from orba.presentation.desktop import composition
from orba.presentation.desktop.presenter import (
    FolderRegistrationFailureReason,
    ProjectConnectionClosed,
    ProjectImageRemovalFailure,
    ProjectOpenFailure,
    ProjectOpenFailureReason,
    ProjectQueryFailure,
    ProjectRegistrationFailure,
    ProjectFolderRegistrationFailure,
    RegisteredImageNotFound,
)


@pytest.mark.parametrize(
    ("error_type", "reason"),
    [
        (project_database.ProjectDatabaseMissingError, ProjectOpenFailureReason.MISSING_PATH),
        (project_database.ProjectDatabaseNotAFileError, ProjectOpenFailureReason.NOT_A_FILE),
        (project_database.ProjectDatabaseOpenError, ProjectOpenFailureReason.INVALID_DATABASE),
        (project_database.ProjectDatabaseIntegrityError, ProjectOpenFailureReason.INVALID_DATABASE),
        (project_database.UninitializedProjectDatabaseError, ProjectOpenFailureReason.UNINITIALIZED),
        (project_database.MissingProjectDatabaseRevisionError, ProjectOpenFailureReason.UNINITIALIZED),
        (project_database.MalformedProjectDatabaseRevisionError, ProjectOpenFailureReason.INCOMPATIBLE_REVISION),
        (project_database.OutdatedProjectDatabaseError, ProjectOpenFailureReason.OUTDATED_REVISION),
        (project_database.IncompatibleProjectDatabaseError, ProjectOpenFailureReason.INCOMPATIBLE_REVISION),
        (project_database.ProjectDatabaseSchemaMismatchError, ProjectOpenFailureReason.SCHEMA_MISMATCH),
    ],
)
def test_open_errors_are_translated_with_cause(
    monkeypatch, error_type, reason
) -> None:
    path = Path("project.sqlite3")
    if error_type is project_database.ProjectDatabaseIntegrityError:
        original = error_type("diagnostic", path=path, results=("corrupt",))
    else:
        original = error_type("diagnostic", path=path)

    def fail(_path):
        raise original

    monkeypatch.setattr(composition, "open_existing_project_database", fail)

    with pytest.raises(ProjectOpenFailure) as raised:
        composition.ExistingProjectDatabaseFactory().open(path)

    assert raised.value.reason is reason
    assert raised.value.diagnostic_message == "diagnostic"
    assert raised.value.__cause__ is original


def test_unexpected_open_error_is_not_classified(monkeypatch) -> None:
    original = RuntimeError("bug")

    def fail(_path):
        raise original

    monkeypatch.setattr(composition, "open_existing_project_database", fail)

    with pytest.raises(RuntimeError) as raised:
        composition.ExistingProjectDatabaseFactory().open("project.sqlite3")

    assert raised.value is original


@pytest.mark.parametrize(
    ("method", "source_error", "translated_type"),
    [
        ("list_registered_images", project_database.ProjectImageQueryError("query", path=Path("p")), ProjectQueryFailure),
        ("list_registered_images", project_database.ClosedProjectDatabaseError("closed", path=Path("p")), ProjectConnectionClosed),
        ("get_registered_image", project_database.ProjectImageQueryError("query", path=Path("p")), ProjectQueryFailure),
        ("get_registered_image", project_database.ClosedProjectDatabaseError("closed", path=Path("p")), ProjectConnectionClosed),
    ],
)
def test_query_errors_are_translated_with_cause(method, source_error, translated_type) -> None:
    connection = FakeConnection(error=source_error)
    adapter = composition.ProjectDatabaseConnectionAdapter(connection)

    with pytest.raises(translated_type) as raised:
        getattr(adapter, method)(*(() if method.startswith("list") else ("id",)))

    assert raised.value.__cause__ is source_error


def test_exact_missing_image_error_is_translated() -> None:
    original = ValueError("Registered image not found: missing")
    adapter = composition.ProjectDatabaseConnectionAdapter(FakeConnection(error=original))

    with pytest.raises(RegisteredImageNotFound) as raised:
        adapter.get_registered_image("missing")

    assert raised.value.__cause__ is original


def test_unrelated_value_error_is_not_translated() -> None:
    original = ValueError("programming bug")
    adapter = composition.ProjectDatabaseConnectionAdapter(FakeConnection(error=original))

    with pytest.raises(ValueError) as raised:
        adapter.get_registered_image("missing")

    assert raised.value is original


def test_close_delegates_to_idempotent_connection() -> None:
    connection = FakeConnection()
    adapter = composition.ProjectDatabaseConnectionAdapter(connection)

    adapter.close()
    adapter.close()

    assert connection.dispose_calls == 1


def test_database_path_exposes_validated_connection_path() -> None:
    connection = FakeConnection()

    adapter = composition.ProjectDatabaseConnectionAdapter(connection)

    assert adapter.database_path == connection.database_path


def test_registration_delegates_to_short_lived_writer_and_returns_stable_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection()
    calls = []

    def register(database_path, image_path):
        calls.append((database_path, image_path))
        return SimpleNamespace(image_id="stable-id")

    monkeypatch.setattr(
        composition,
        "register_image_in_existing_project",
        register,
    )
    adapter = composition.ProjectDatabaseConnectionAdapter(connection)

    result = adapter.register_image("relative/sample.png")

    assert result == "stable-id"
    assert calls == [(connection.database_path, "relative/sample.png")]


def test_project_database_registration_error_is_translated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = project_database.ProjectImageRegistrationError(
        "database diagnostic",
        path=Path("project.sqlite3"),
    )

    def fail(*_args):
        raise original

    monkeypatch.setattr(
        composition,
        "register_image_in_existing_project",
        fail,
    )
    adapter = composition.ProjectDatabaseConnectionAdapter(FakeConnection())

    with pytest.raises(ProjectRegistrationFailure) as raised:
        adapter.register_image("sample.png")

    assert raised.value.__cause__ is original


def test_application_registration_error_passes_through_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = DuplicateImageRegistrationError(
        existing_image_id="existing",
        existing_display_name="sample.png",
    )

    def fail(*_args):
        raise original

    monkeypatch.setattr(
        composition,
        "register_image_in_existing_project",
        fail,
    )
    adapter = composition.ProjectDatabaseConnectionAdapter(FakeConnection())

    with pytest.raises(DuplicateImageRegistrationError) as raised:
        adapter.register_image("sample.png")

    assert raised.value is original


def test_folder_registration_delegates_to_batch_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection()
    expected = RegisterImagesResult(
        registered=(RegisteredBatchImage(Path("sample.png"), "stable-id"),)
    )
    calls = []

    def register(database_path, folder_path):
        calls.append((database_path, folder_path))
        return expected

    monkeypatch.setattr(
        composition,
        "register_images_from_folder_in_existing_project",
        register,
    )
    adapter = composition.ProjectDatabaseConnectionAdapter(connection)

    result = adapter.register_images_from_folder(Path("images"))

    assert result is expected
    assert calls == [(connection.database_path, Path("images"))]


def test_folder_discovery_error_is_safely_translated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = ImageFolderDiscoveryError("private diagnostic")
    monkeypatch.setattr(
        composition,
        "register_images_from_folder_in_existing_project",
        lambda *_args: (_ for _ in ()).throw(original),
    )
    adapter = composition.ProjectDatabaseConnectionAdapter(FakeConnection())

    with pytest.raises(ProjectFolderRegistrationFailure) as raised:
        adapter.register_images_from_folder(Path("images"))

    assert raised.value.reason is FolderRegistrationFailureReason.DISCOVERY_FAILED
    assert raised.value.__cause__ is original


def test_folder_batch_abort_preserves_partial_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    partial = RegisterImagesResult(
        registered=(RegisteredBatchImage(Path("first.png"), "first-id"),)
    )
    original = BatchImageRegistrationAborted(
        partial_result=partial,
        unprocessed_paths=(Path("second.png"),),
    )
    monkeypatch.setattr(
        composition,
        "register_images_from_folder_in_existing_project",
        lambda *_args: (_ for _ in ()).throw(original),
    )
    adapter = composition.ProjectDatabaseConnectionAdapter(FakeConnection())

    with pytest.raises(ProjectFolderRegistrationFailure) as raised:
        adapter.register_images_from_folder(Path("images"))

    assert raised.value.reason is FolderRegistrationFailureReason.PROJECT_FAILED
    assert raised.value.partial_result is partial
    assert raised.value.unprocessed_paths == (Path("second.png"),)


def test_removal_delegates_stable_id_database_path_and_artifact_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    connection = FakeConnection()
    calls = []

    def remove(database_path, image_id, artifact_root):
        calls.append((database_path, image_id, artifact_root))
        return SimpleNamespace(
            image_id=image_id,
            artifact_cleanup_issue_count=1,
        )

    monkeypatch.setattr(
        composition,
        "remove_registered_image_from_existing_project",
        remove,
    )
    artifact_root = tmp_path / "artifacts"
    adapter = composition.ProjectDatabaseConnectionAdapter(
        connection,
        artifact_root=artifact_root,
    )

    result = adapter.remove_registered_image("stable-image-id")

    assert calls == [
        (connection.database_path, "stable-image-id", artifact_root)
    ]
    assert result.image_id == "stable-image-id"
    assert result.artifact_cleanup_had_issues


def test_removal_not_found_is_translated_to_presenter_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = RegisteredImageNotFoundError("missing")

    def fail(*_args):
        raise original

    monkeypatch.setattr(
        composition,
        "remove_registered_image_from_existing_project",
        fail,
    )
    adapter = composition.ProjectDatabaseConnectionAdapter(FakeConnection())

    with pytest.raises(RegisteredImageNotFound) as raised:
        adapter.remove_registered_image("missing")

    assert raised.value.__cause__ is original


def test_project_database_removal_error_is_translated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = project_database.ProjectImageRemovalError(
        "database diagnostic",
        path=Path("project.sqlite3"),
    )

    def fail(*_args):
        raise original

    monkeypatch.setattr(
        composition,
        "remove_registered_image_from_existing_project",
        fail,
    )
    adapter = composition.ProjectDatabaseConnectionAdapter(FakeConnection())

    with pytest.raises(ProjectImageRemovalFailure) as raised:
        adapter.remove_registered_image("image-id")

    assert raised.value.__cause__ is original


def test_segmentation_delegates_stable_id_with_mock_visualization_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    connection = FakeConnection()
    calls = []
    expected = SimpleNamespace(job_id="stable-job-id")

    def run(database_path, command, artifact_root):
        calls.append((database_path, command, artifact_root))
        return expected

    monkeypatch.setattr(
        composition,
        "run_configured_segmentation_in_existing_project",
        run,
    )
    adapter = composition.ProjectDatabaseConnectionAdapter(
        connection, artifact_root=tmp_path / "artifacts"
    )

    configuration = SegmentationRunConfiguration()
    result = adapter.run_segmentation("stable-image-id", configuration)

    assert result is expected
    database_path, command, artifact_root = calls[0]
    assert database_path == connection.database_path
    assert command.image_id == "stable-image-id"
    assert command.configuration is configuration
    assert command.configuration.strategy.value == "mock"
    assert command.configuration.write_visualization is True
    assert artifact_root == tmp_path / "artifacts"


def test_segmentation_result_query_delegates_exact_job_id() -> None:
    expected = SimpleNamespace(job=SimpleNamespace(job_id="stable-job-id"))
    connection = FakeConnection(segmentation_result=expected)
    adapter = composition.ProjectDatabaseConnectionAdapter(connection)

    result = adapter.get_segmentation_result("stable-job-id")

    assert result is expected
    assert connection.segmentation_job_ids == ["stable-job-id"]


def test_latest_completed_result_query_delegates_exact_image_id() -> None:
    expected = SimpleNamespace(job=SimpleNamespace(job_id="stable-job-id"))
    connection = FakeConnection(segmentation_result=expected)
    adapter = composition.ProjectDatabaseConnectionAdapter(connection)

    result = adapter.get_latest_completed_segmentation_result("stable-image-id")

    assert result is expected
    assert connection.latest_completed_image_ids == ["stable-image-id"]


class FakeConnection:
    def __init__(
        self,
        error: Exception | None = None,
        segmentation_result=None,
    ) -> None:
        self.error = error
        self.segmentation_result = segmentation_result
        self.closed = False
        self.dispose_calls = 0
        self.database_path = Path("/projects/current.sqlite3")
        self.segmentation_job_ids = []
        self.latest_completed_image_ids = []

    def list_registered_images(self):
        if self.error:
            raise self.error
        return ()

    def get_registered_image(self, _image_id):
        if self.error:
            raise self.error
        raise AssertionError("not configured")

    def get_segmentation_result(self, job_id):
        self.segmentation_job_ids.append(job_id)
        if self.error:
            raise self.error
        if self.segmentation_result is None:
            raise AssertionError("not configured")
        return self.segmentation_result

    def get_latest_completed_segmentation_result(self, image_id):
        self.latest_completed_image_ids.append(image_id)
        if self.error:
            raise self.error
        return self.segmentation_result

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.dispose_calls += 1
