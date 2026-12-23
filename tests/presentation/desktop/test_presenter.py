from __future__ import annotations

import ast
import inspect
from dataclasses import FrozenInstanceError, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orba.application.image_queries import (
    RegisteredImageDetails,
    RegisteredImageSummary,
)
from orba.application.register_image import (
    DuplicateImageRegistrationError,
    ImageFileMissingError,
    ImageRegistrationError,
    InvalidImagePathError,
    UnreadableImageError,
    UnsupportedImageFormatError,
)
from orba.application.register_images import (
    AlreadyRegisteredBatchImage,
    FailedBatchImage,
    BatchImageRegistrationFailureReason,
    RegisteredBatchImage,
    RegisterImagesResult,
)
from orba.application.run_configured_segmentation import (
    RunConfiguredSegmentationResult,
)
from orba.application.run_segmentation import (
    SegmentationFailureReason,
)
from orba.application.segmentation_ports import (
    SamRoiMode,
    SegmentationRunConfiguration,
)
from orba.application.segmentation_queries import (
    SegmentationCandidateDetails,
    SegmentationJobSummary,
    SegmentationResultDetails,
    SegmentationStatistics,
)
from orba.domain.segmentation import SegmentationJobStatus
from orba.presentation.desktop import presenter, view_models
from orba.presentation.desktop.presenter import (
    DesktopBrowsingPresenter,
    FolderRegistrationCompletion,
    FolderRegistrationExecutionFailure,
    FolderRegistrationFailureReason,
    OverlayImageSaveOutcome,
    OverlayImageSaveResult,
    ProjectConnectionSource,
    ProjectConnectionClosed,
    ProjectImageRemovalFailure,
    ProjectOpenFailure,
    ProjectOpenFailureReason,
    ProjectQueryFailure,
    ProjectRegistrationFailure,
    ProjectSegmentationQueryFailure,
    RegisteredImageNotFound,
    RegisteredImageRemovalOutcome,
    SegmentationExecutionFailure,
    SegmentationExecutionFailureReason,
    SegmentationRunCompletion,
)
from orba.presentation.desktop.view_models import (
    AnalysisState,
    CurrentSegmentationResultViewData,
    ImageListItemViewData,
    SegmentationConfigurationViewData,
    SelectedImageViewData,
    format_file_size,
    map_image_summaries,
    map_segmentation_result,
    map_selected_image,
)


class FakeView:
    def show_segmentation_notice(self, notice):
        self.notice = notice

    def confirm_segmentation_rerun(self, point_count: int) -> bool:
        self.events.append(("confirm_rerun", point_count))
        return True

    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []
        self.busy = False
        self.connected_path: str | None = None
        self.images: tuple[ImageListItemViewData, ...] = ()
        self.selected: SelectedImageViewData | None = None
        self.source_path: str | None = None
        self.connection_errors: list[str] = []
        self.browsing_errors: list[str] = []
        self.status_messages: list[str] = []
        self.folder_registration_summaries = []
        self.analysis_state = AnalysisState.NOT_ANALYZED
        self.current_result: CurrentSegmentationResultViewData | None = None
        self.selected_candidate_id: str | None = None
        self.overlay_available = False
        self.overlay_visible = False
        self.save_overlay_available = False
        self.on_select = None
        self.segmentation_configuration: (
            SegmentationConfigurationViewData | Exception
        ) = SegmentationConfigurationViewData(
            strategy_name="mock",
            sam_server_url="http://127.0.0.1:8008",
            min_confidence=0.0,
            min_area_px=None,
            max_area_px=None,
            nms_enabled=True,
            nms_iou_threshold=0.3,
            write_visualization=True,
        )

    def read_segmentation_run_configuration(
        self,
    ) -> SegmentationConfigurationViewData:
        if isinstance(self.segmentation_configuration, Exception):
            raise self.segmentation_configuration
        return self.segmentation_configuration

    def set_browsing_busy(self, is_busy: bool) -> None:
        self.busy = is_busy
        self.events.append(("busy", is_busy))

    def show_connected_project(self, path_text: str) -> None:
        self.connected_path = path_text
        self.events.append(("connected", path_text))

    def show_disconnected(self) -> None:
        self.connected_path = None
        self.events.append(("disconnected", None))

    def show_registered_images(
        self, items: tuple[ImageListItemViewData, ...]
    ) -> None:
        self.images = items
        self.events.append(("images", items))

    def select_registered_image(self, image_id: str) -> bool:
        self.events.append(("select_image", image_id))
        if not any(item.image_id == image_id for item in self.images):
            return False
        if self.on_select is not None:
            self.on_select(image_id)
        return True

    def clear_image_selection(self) -> None:
        self.events.append(("clear_selection", None))

    def show_selected_image(self, details: SelectedImageViewData) -> None:
        self.selected = details
        self.events.append(("selected", details))

    def clear_selected_image(self) -> None:
        self.selected = None
        self.events.append(("clear_selected", None))

    def show_source_image(self, path: str) -> None:
        self.source_path = path
        self.events.append(("source", path))

    def clear_image_display(self) -> None:
        self.source_path = None
        self.events.append(("clear_image", None))

    def set_analysis_state(self, state: AnalysisState) -> None:
        self.analysis_state = state
        self.events.append(("analysis", state))

    def show_current_segmentation_result(
        self, result: CurrentSegmentationResultViewData
    ) -> None:
        self.current_result = result
        self.selected_candidate_id = None
        self.events.append(("segmentation_result", result))

    def select_candidate(self, candidate_id: str | None) -> bool:
        if candidate_id is not None and (
            self.current_result is None
            or candidate_id
            not in {
                candidate.candidate_id
                for candidate in self.current_result.candidates
            }
        ):
            return False
        self.selected_candidate_id = candidate_id
        self.events.append(("candidate", candidate_id))
        return True

    def clear_current_segmentation_result(self) -> None:
        self.current_result = None
        self.selected_candidate_id = None
        self.events.append(("clear_segmentation_result", None))

    def set_overlay_available(self, is_available: bool) -> None:
        self.overlay_available = is_available
        self.events.append(("overlay_available", is_available))

    def set_overlay_visible(self, is_visible: bool) -> None:
        self.overlay_visible = is_visible
        self.events.append(("overlay_visible", is_visible))

    def set_save_overlay_available(self, is_available: bool) -> None:
        self.save_overlay_available = is_available
        self.events.append(("save_overlay_available", is_available))

    def show_connection_error(self, message: str) -> None:
        self.connection_errors.append(message)
        self.events.append(("connection_error", message))

    def show_browsing_error(self, message: str) -> None:
        self.browsing_errors.append(message)
        self.events.append(("browsing_error", message))

    def show_status_message(self, message: str) -> None:
        self.status_messages.append(message)
        self.events.append(("status", message))

    def show_folder_registration_summary(self, summary) -> None:
        self.folder_registration_summaries.append(summary)
        self.events.append(("folder_summary", summary))


class FakePathSelector:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = path
        self.calls = 0

    def choose_existing_database(self) -> Path | str | None:
        self.calls += 1
        return self.path


class FakeOverlayImageExporter:
    def __init__(self, readable_paths: set[str] | None = None) -> None:
        self.readable_paths = readable_paths or set()
        self.readable_calls: list[str] = []
        self.save_calls: list[tuple[str, str]] = []
        self.save_results: list[OverlayImageSaveResult | Exception] = []

    def is_readable(self, source_path: str) -> bool:
        self.readable_calls.append(source_path)
        return source_path in self.readable_paths

    def save_copy(
        self,
        source_path: str,
        suggested_destination: str,
    ) -> OverlayImageSaveResult:
        self.save_calls.append((source_path, suggested_destination))
        if not self.save_results:
            raise AssertionError("overlay-image save is not configured")
        result = self.save_results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeProject:
    def __init__(
        self,
        *,
        list_results: list[tuple[RegisteredImageSummary, ...] | Exception] | None = None,
        details: dict[str, RegisteredImageDetails | Exception] | None = None,
        register_results: list[str | Exception] | None = None,
        folder_registration_results: list[RegisterImagesResult | Exception]
        | None = None,
        removal_results: list[RegisteredImageRemovalOutcome | Exception]
        | None = None,
        segmentation_runs: list[RunConfiguredSegmentationResult | Exception]
        | None = None,
        segmentation_results: dict[str, SegmentationResultDetails | Exception]
        | None = None,
        latest_completed_results: dict[
            str, SegmentationResultDetails | None | Exception
        ]
        | None = None,
        close_error: Exception | None = None,
    ) -> None:
        self.list_results = list_results or [()]
        self.details = details or {}
        self.close_error = close_error
        self.register_results = register_results or []
        self.folder_registration_results = folder_registration_results or []
        self.removal_results = removal_results or []
        self.segmentation_runs = segmentation_runs or []
        self.segmentation_results = segmentation_results or {}
        self.latest_completed_results = latest_completed_results or {}
        for result in self.latest_completed_results.values():
            if isinstance(result, SegmentationResultDetails):
                self.segmentation_results.setdefault(result.job.job_id, result)
        self.list_calls = 0
        self.detail_calls: list[str] = []
        self.registration_paths: list[Path | str] = []
        self.registration_folders: list[Path] = []
        self.removed_image_ids: list[str] = []
        self.segmentation_image_ids: list[str] = []
        self.segmentation_configurations: list[SegmentationRunConfiguration] = []
        self.segmentation_job_ids: list[str] = []
        self.latest_completed_image_ids: list[str] = []
        self.close_calls = 0
        self.on_list = None
        self.on_register = None
        self.on_remove = None
        self.on_segmentation_run = None

    def list_registered_images(self) -> tuple[RegisteredImageSummary, ...]:
        self.list_calls += 1
        if self.on_list is not None:
            self.on_list()
        index = min(self.list_calls - 1, len(self.list_results) - 1)
        result = self.list_results[index]
        if isinstance(result, Exception):
            raise result
        return result

    def get_registered_image(self, image_id: str) -> RegisteredImageDetails:
        self.detail_calls.append(image_id)
        result = self.details.get(image_id, RegisteredImageNotFound(image_id))
        if isinstance(result, Exception):
            raise result
        return result

    def register_image(self, image_path: Path | str) -> str:
        self.registration_paths.append(image_path)
        if self.on_register is not None:
            self.on_register()
        if not self.register_results:
            raise AssertionError("registration is not configured")
        result = self.register_results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def register_images_from_folder(self, folder_path: Path) -> RegisterImagesResult:
        self.registration_folders.append(folder_path)
        if not self.folder_registration_results:
            raise AssertionError("folder registration is not configured")
        result = self.folder_registration_results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def remove_registered_image(
        self, image_id: str
    ) -> RegisteredImageRemovalOutcome:
        self.removed_image_ids.append(image_id)
        if self.on_remove is not None:
            self.on_remove()
        if not self.removal_results:
            raise AssertionError("image removal is not configured")
        result = self.removal_results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def close(self) -> None:
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error

    def run_segmentation(
        self,
        image_id: str,
        configuration: SegmentationRunConfiguration,
    ) -> RunConfiguredSegmentationResult:
        self.segmentation_image_ids.append(image_id)
        self.segmentation_configurations.append(configuration)
        if self.on_segmentation_run is not None:
            self.on_segmentation_run()
        if not self.segmentation_runs:
            raise AssertionError("segmentation is not configured")
        result = self.segmentation_runs.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def get_segmentation_result(self, job_id: str) -> SegmentationResultDetails:
        self.segmentation_job_ids.append(job_id)
        result = self.segmentation_results.get(
            job_id, AssertionError("segmentation result is not configured")
        )
        if isinstance(result, Exception):
            raise result
        return result

    def get_latest_completed_segmentation_result(
        self, image_id: str
    ) -> SegmentationResultDetails | None:
        self.latest_completed_image_ids.append(image_id)
        result = self.latest_completed_results.get(image_id)
        if isinstance(result, Exception):
            raise result
        return result


@dataclass
class FakeSegmentationSubmission:
    runner: FakeProject
    request: object
    on_success: object
    on_failure: object


class FakeSegmentationExecutor:
    def __init__(self) -> None:
        self.submissions: list[FakeSegmentationSubmission] = []
        self.accept_submissions = True

    def submit(self, *, runner, request, on_success, on_failure) -> bool:
        if not self.accept_submissions or self.submissions:
            return False
        self.submissions.append(
            FakeSegmentationSubmission(
                runner=runner,
                request=request,
                on_success=on_success,
                on_failure=on_failure,
            )
        )
        return True

    def complete(self) -> None:
        submission = self.submissions.pop(0)
        result = submission.runner.run_segmentation(
            submission.request.image_id,
            submission.request.configuration,
        )
        submission.on_success(
            SegmentationRunCompletion(
                request_token=submission.request.request_token,
                image_id=result.image_id,
                job_id=result.job_id,
                status=result.status.value,
                failure_reason=result.failure_reason,
            )
        )

    def fail(
        self,
        reason: SegmentationExecutionFailureReason = (
            SegmentationExecutionFailureReason.EXECUTION_FAILED
        ),
    ) -> None:
        submission = self.submissions.pop(0)
        submission.on_failure(
            SegmentationExecutionFailure(
                request_token=submission.request.request_token,
                image_id=submission.request.image_id,
                reason=reason,
            )
        )


@dataclass
class FakeFolderRegistrationSubmission:
    runner: FakeProject
    request: object
    on_success: object
    on_failure: object


class FakeFolderRegistrationExecutor:
    def __init__(self) -> None:
        self.submissions: list[FakeFolderRegistrationSubmission] = []
        self.accept_submissions = True

    def submit(self, *, runner, request, on_success, on_failure) -> bool:
        if not self.accept_submissions or self.submissions:
            return False
        self.submissions.append(
            FakeFolderRegistrationSubmission(
                runner=runner,
                request=request,
                on_success=on_success,
                on_failure=on_failure,
            )
        )
        return True

    def complete(self) -> None:
        submission = self.submissions.pop(0)
        result = submission.runner.register_images_from_folder(
            submission.request.folder_path
        )
        submission.on_success(
            FolderRegistrationCompletion(
                request_token=submission.request.request_token,
                folder_path=submission.request.folder_path,
                result=result,
            )
        )

    def fail(
        self,
        *,
        reason: FolderRegistrationFailureReason,
        partial_result: RegisterImagesResult = RegisterImagesResult(),
        unprocessed_paths: tuple[Path, ...] = (),
    ) -> None:
        submission = self.submissions.pop(0)
        submission.on_failure(
            FolderRegistrationExecutionFailure(
                request_token=submission.request.request_token,
                folder_path=submission.request.folder_path,
                reason=reason,
                partial_result=partial_result,
                unprocessed_paths=unprocessed_paths,
            )
        )


class FakeFactory:
    def __init__(self) -> None:
        self.results: list[FakeProject | Exception] = []
        self.paths: list[Path | str] = []

    def open(self, path: Path | str, *, source) -> FakeProject:
        self.paths.append(path)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        result.database_path = Path(path)
        return result


def test_cancelled_path_selection_changes_nothing() -> None:
    presenter_under_test, view, selector, factory = _presenter()

    presenter_under_test.connect_requested()

    assert selector.calls == 1
    assert factory.paths == []
    assert view.events == []


def test_successful_connection_publishes_path_and_images_in_source_order() -> None:
    path = Path("project.sqlite3")
    first = _summary("image-1", "first.png")
    second = _summary("image-2", "second.tif")
    project = FakeProject(list_results=[(first, second)])
    presenter_under_test, view, _, factory = _presenter(path)
    factory.results.append(project)

    presenter_under_test.connect_requested()

    assert factory.paths == [path]
    assert view.connected_path == str(path)
    assert tuple(item.image_id for item in view.images) == ("image-1", "image-2")
    assert view.busy is False
    assert view.events[0] == ("busy", True)
    assert view.events[-1] == ("busy", False)


def test_default_startup_connection_uses_contextual_safe_error() -> None:
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(
        ProjectOpenFailure(
            ProjectOpenFailureReason.INVALID_DATABASE,
            "private diagnostic",
        )
    )

    connected = presenter_under_test.connect_to_path(
        "/projects/.dnao/analysis.sqlite3",
        source=ProjectConnectionSource.DEFAULT_STARTUP,
    )

    assert connected is False
    assert view.connection_errors == [
        "The default project database is not readable."
    ]
    assert "private diagnostic" not in view.connection_errors[0]


def test_successful_empty_connection_publishes_empty_state() -> None:
    project = FakeProject()
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)

    presenter_under_test.connect_to_path("empty.sqlite3")

    assert view.images == ()
    assert view.status_messages[-1] == "Connected to project; no images are registered."


@pytest.mark.parametrize(
    ("reason", "message_fragment"),
    [
        (ProjectOpenFailureReason.MISSING_PATH, "does not exist"),
        (ProjectOpenFailureReason.NOT_A_FILE, "not a regular file"),
        (ProjectOpenFailureReason.INVALID_DATABASE, "not a readable"),
        (ProjectOpenFailureReason.UNINITIALIZED, "not an initialized"),
        (ProjectOpenFailureReason.OUTDATED_REVISION, "older database schema"),
        (ProjectOpenFailureReason.INCOMPATIBLE_REVISION, "newer version"),
        (ProjectOpenFailureReason.SCHEMA_MISMATCH, "expected registered-image"),
        (ProjectOpenFailureReason.GENERIC, "could not be opened"),
    ],
)
def test_open_failures_are_mapped_without_exposing_diagnostics(
    reason: ProjectOpenFailureReason, message_fragment: str
) -> None:
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(ProjectOpenFailure(reason, "secret diagnostic"))

    presenter_under_test.connect_to_path("bad.sqlite3")

    assert message_fragment in view.connection_errors[-1]
    assert "secret diagnostic" not in view.connection_errors[-1]
    assert view.connected_path is None
    assert view.busy is False


def test_unexpected_open_failure_uses_generic_message() -> None:
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(RuntimeError("internal details"))

    presenter_under_test.connect_to_path("bad.sqlite3")

    assert view.connection_errors == [
        "The selected project database could not be opened."
    ]


def test_failed_candidate_initial_query_is_closed_and_preserves_old_view() -> None:
    old = FakeProject(list_results=[(_summary("old", "old.png"),)])
    candidate = FakeProject(list_results=[ProjectQueryFailure("failed")])
    presenter_under_test, view, _, factory = _presenter()
    factory.results.extend([old, candidate])
    presenter_under_test.connect_to_path("old.sqlite3")
    old_images = view.images
    events_before_switch = len(view.events)

    presenter_under_test.connect_to_path("new.sqlite3")

    assert candidate.close_calls == 1
    assert old.close_calls == 0
    assert view.connected_path == "old.sqlite3"
    assert view.images == old_images
    switch_events = view.events[events_before_switch:]
    assert not any(name in {"connected", "images", "clear_selected", "clear_image"} for name, _ in switch_events)
    assert view.busy is False


def test_successful_replacement_closes_old_and_clears_selected_content() -> None:
    details = _details("old", "old.png")
    old = FakeProject(
        list_results=[(_summary("old", "old.png"),)], details={"old": details}
    )
    new = FakeProject(list_results=[(_summary("new", "new.png"),)])
    presenter_under_test, view, _, factory = _presenter()
    factory.results.extend([old, new])
    presenter_under_test.connect_to_path("old.sqlite3")
    presenter_under_test.image_selected("old")
    assert view.selected is not None

    presenter_under_test.connect_to_path("new.sqlite3")

    assert old.close_calls == 1
    assert new.close_calls == 0
    assert view.connected_path == "new.sqlite3"
    assert view.selected is None
    assert view.source_path is None


def test_old_close_failure_does_not_roll_back_new_project() -> None:
    old = FakeProject(close_error=RuntimeError("close failed"))
    new = FakeProject(list_results=[(_summary("new", "new.png"),)])
    presenter_under_test, view, _, factory = _presenter()
    factory.results.extend([old, new])
    presenter_under_test.connect_to_path("old.sqlite3")

    presenter_under_test.connect_to_path("new.sqlite3")
    presenter_under_test.refresh_requested()

    assert view.connected_path == "new.sqlite3"
    assert new.list_calls == 2
    assert "previous project" in view.browsing_errors[-1]


def test_refresh_without_project_is_safe() -> None:
    presenter_under_test, view, _, _ = _presenter()

    presenter_under_test.refresh_requested()

    assert view.status_messages == ["Connect to a project before refreshing."]
    assert view.busy is False


def test_successful_refresh_replaces_list_and_clears_selection() -> None:
    details = _details("image-1", "first.png")
    project = FakeProject(
        list_results=[
            (_summary("image-1", "first.png"),),
            (_summary("image-2", "second.png"),),
        ],
        details={"image-1": details},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected("image-1")

    presenter_under_test.refresh_requested()

    assert tuple(item.image_id for item in view.images) == ("image-2",)
    assert view.selected is None
    assert view.source_path is None
    assert project.list_calls == 2


def test_refresh_reselects_stable_image_and_restores_preferred_result() -> None:
    image_id = "image-1"
    details = _details(image_id, "first.png")
    result = _segmentation_result("job-1", image_id)
    summary = _summary(image_id, "first.png")
    project = FakeProject(
        list_results=[(summary,), (summary,)],
        details={image_id: details},
        latest_completed_results={image_id: result},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)

    presenter_under_test.refresh_requested()

    assert view.selected is not None
    assert view.selected.image_id == image_id
    assert view.current_result is not None
    assert view.current_result.job_id == result.job.job_id
    assert project.latest_completed_image_ids == [image_id, image_id]


def test_failed_refresh_preserves_rendered_content_and_restores_busy_state() -> None:
    details = _details("image-1", "first.png")
    project = FakeProject(
        list_results=[
            (_summary("image-1", "first.png"),),
            ProjectQueryFailure("refresh failed"),
        ],
        details={"image-1": details},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected("image-1")
    old_images = view.images
    old_selected = view.selected
    old_source = view.source_path

    presenter_under_test.refresh_requested()

    assert view.images == old_images
    assert view.selected == old_selected
    assert view.source_path == old_source
    assert view.busy is False
    assert "could not be refreshed" in view.browsing_errors[-1]


def test_reentrant_operation_is_ignored_while_busy() -> None:
    project = FakeProject(list_results=[(_summary("image-1", "first.png"),)])
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    project.on_list = lambda: presenter_under_test.refresh_requested()

    presenter_under_test.connect_to_path("project.sqlite3")

    assert project.list_calls == 1
    assert view.browsing_errors == []


def test_successful_registration_refreshes_then_selects_by_stable_id() -> None:
    new_summary = _summary("new-stable-id", "visible-name.png")
    new_details = _details("new-stable-id", "visible-name.png")
    project = FakeProject(
        list_results=[(), (new_summary,)],
        details={"new-stable-id": new_details},
        register_results=["new-stable-id"],
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    view.events.clear()
    selected_path = Path("relative/source-name.png")

    presenter_under_test.register_image_requested(selected_path)

    assert project.registration_paths == [selected_path]
    assert project.list_calls == 2
    assert project.detail_calls == ["new-stable-id"]
    assert view.selected == map_selected_image(new_details)
    event_names = [name for name, _value in view.events]
    assert event_names.index("images") < event_names.index("select_image")
    assert event_names.index("select_image") < event_names.index("selected")
    assert ("busy", False) in view.events[
        : event_names.index("select_image") + 1
    ]
    assert view.status_messages[-1] == "Image registered successfully."
    assert view.busy is False


def test_empty_registration_path_and_request_without_project_are_safe() -> None:
    presenter_under_test, view, _, _ = _presenter()

    presenter_under_test.register_image_requested(None)
    presenter_under_test.register_image_requested("")
    presenter_under_test.register_image_requested("sample.png")

    assert view.status_messages == [
        "Connect to a project before registering an image."
    ]
    assert view.events == [
        (
            "status",
            "Connect to a project before registering an image.",
        )
    ]


@pytest.mark.parametrize(
    ("error", "expected_message"),
    [
        (
            DuplicateImageRegistrationError(
                existing_image_id="existing",
                existing_display_name="private-name.png",
            ),
            "This image is already registered in the project.",
        ),
        (
            UnsupportedImageFormatError(),
            "Unsupported image format. Select a PNG, TIF, or TIFF file.",
        ),
        (
            UnreadableImageError(),
            "The selected file could not be read as a valid image. "
            "It may be corrupt or inaccessible.",
        ),
        (
            InvalidImagePathError(),
            "The selected file could not be read as a valid image. "
            "It may be corrupt or inaccessible.",
        ),
        (
            ImageFileMissingError(),
            "The selected file no longer exists.",
        ),
        (
            ImageRegistrationError("safe expected failure"),
            "The image could not be registered.",
        ),
        (
            ProjectRegistrationFailure("database details"),
            "The image could not be registered.",
        ),
    ],
)
def test_registration_failures_are_safely_mapped_and_preserve_content(
    error: Exception, expected_message: str
) -> None:
    details = _details("old", "old.png")
    old_summary = _summary("old", "old.png")
    project = FakeProject(
        list_results=[(old_summary,)],
        details={"old": details},
        register_results=[error],
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected("old")
    old_images = view.images
    old_selected = view.selected
    old_source = view.source_path

    presenter_under_test.register_image_requested("candidate.png")

    assert view.browsing_errors[-1] == expected_message
    assert view.images == old_images
    assert view.selected == old_selected
    assert view.source_path == old_source
    assert project.list_calls == 1
    assert view.busy is False


def test_unexpected_registration_failure_is_logged_and_safely_mapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = FakeProject(register_results=[RuntimeError("technical secret")])
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    logged_messages = []
    monkeypatch.setattr(
        presenter.logger,
        "exception",
        lambda message: logged_messages.append(message),
    )

    presenter_under_test.register_image_requested("candidate.png")

    assert view.browsing_errors == ["The image could not be registered."]
    assert "technical secret" not in view.browsing_errors[0]
    assert logged_messages == ["Unexpected image-registration failure"]
    assert view.busy is False


def test_refresh_failure_after_registration_reports_partial_success() -> None:
    old_summary = _summary("old", "old.png")
    old_details = _details("old", "old.png")
    project = FakeProject(
        list_results=[
            (old_summary,),
            ProjectQueryFailure("refresh failed"),
        ],
        details={"old": old_details},
        register_results=["new-id"],
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected("old")
    old_images = view.images
    old_selected = view.selected
    old_source = view.source_path

    presenter_under_test.register_image_requested("candidate.png")

    assert "was registered" in view.browsing_errors[-1]
    assert "Use Refresh" in view.browsing_errors[-1]
    assert view.images == old_images
    assert view.selected == old_selected
    assert view.source_path == old_source
    assert view.busy is False


def test_missing_returned_id_after_refresh_clears_stale_selection() -> None:
    old_summary = _summary("old", "old.png")
    old_details = _details("old", "old.png")
    project = FakeProject(
        list_results=[(old_summary,), (old_summary,)],
        details={"old": old_details},
        register_results=["missing-new-id"],
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected("old")

    presenter_under_test.register_image_requested("candidate.png")

    assert view.selected is None
    assert view.source_path is None
    assert "could not be selected" in view.browsing_errors[-1]
    assert project.detail_calls == ["old"]


def test_registration_detail_failure_does_not_claim_complete_success() -> None:
    new_summary = _summary("new-id", "new.png")
    project = FakeProject(
        list_results=[(), (new_summary,)],
        details={"new-id": ProjectQueryFailure("detail failed")},
        register_results=["new-id"],
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")

    presenter_under_test.register_image_requested("candidate.png")

    assert view.selected is None
    assert view.source_path is None
    assert view.browsing_errors[-1] == (
        "The selected image details could not be loaded."
    )
    assert "Image registered successfully." not in view.status_messages


def test_reentrant_registration_is_ignored_while_busy() -> None:
    new_summary = _summary("new-id", "new.png")
    new_details = _details("new-id", "new.png")
    project = FakeProject(
        list_results=[(), (new_summary,)],
        details={"new-id": new_details},
        register_results=["new-id"],
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    project.on_register = lambda: presenter_under_test.register_image_requested(
        "second.png"
    )

    presenter_under_test.register_image_requested("first.png")

    assert project.registration_paths == ["first.png"]
    assert view.status_messages[-1] == "Image registered successfully."


def test_folder_registration_runs_in_executor_refreshes_and_preserves_selection() -> None:
    old_summary = _summary("old-id", "old.png")
    new_summary = _summary("new-id", "new.png")
    old_details = _details("old-id", "old.png")
    old_result = _segmentation_result("old-job", "old-id")
    project = FakeProject(
        list_results=[(old_summary,), (old_summary, new_summary)],
        details={"old-id": old_details},
        latest_completed_results={"old-id": old_result},
        folder_registration_results=[
            RegisterImagesResult(
                registered=(RegisteredBatchImage(Path("new.png"), "new-id"),)
            )
        ],
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected("old-id")
    executor = presenter_under_test._folder_registration_executor

    presenter_under_test.register_folder_requested("images")

    assert isinstance(executor, FakeFolderRegistrationExecutor)
    assert view.busy is True
    assert view.status_messages[-1] == "Registering images from folder…"

    executor.complete()

    assert project.registration_folders == [Path("images")]
    assert tuple(item.image_id for item in view.images) == ("old-id", "new-id")
    assert view.selected is not None
    assert view.selected.image_id == "old-id"
    assert view.current_result is not None
    assert view.current_result.job_id == "old-job"
    assert project.latest_completed_image_ids == ["old-id", "old-id"]
    assert view.busy is False
    assert view.folder_registration_summaries[-1].message.startswith("Registered: 1")


def test_folder_registration_selects_first_new_image_when_nothing_was_selected() -> None:
    first_summary = _summary("first-id", "a.png")
    second_summary = _summary("second-id", "b.png")
    first_details = _details("first-id", "a.png")
    project = FakeProject(
        list_results=[(), (first_summary, second_summary)],
        details={"first-id": first_details},
        folder_registration_results=[
            RegisterImagesResult(
                registered=(
                    RegisteredBatchImage(Path("a.png"), "first-id"),
                    RegisteredBatchImage(Path("b.png"), "second-id"),
                )
            )
        ],
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    executor = presenter_under_test._folder_registration_executor

    presenter_under_test.register_folder_requested("images")
    assert isinstance(executor, FakeFolderRegistrationExecutor)
    executor.complete()

    assert view.selected is not None
    assert view.selected.image_id == "first-id"


def test_folder_registration_reports_mixed_results_in_one_summary() -> None:
    project = FakeProject(
        list_results=[(), (_summary("new-id", "new.png"),)],
        details={"new-id": _details("new-id", "new.png")},
        folder_registration_results=[
            RegisterImagesResult(
                registered=(RegisteredBatchImage(Path("new.png"), "new-id"),),
                already_registered=(
                    AlreadyRegisteredBatchImage(
                        Path("old.png"), "old-id", "old.png"
                    ),
                ),
                failed=(
                    FailedBatchImage(
                        Path("corrupt.png"),
                        BatchImageRegistrationFailureReason.UNREADABLE,
                    ),
                ),
            )
        ],
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    executor = presenter_under_test._folder_registration_executor

    presenter_under_test.register_folder_requested("images")
    assert isinstance(executor, FakeFolderRegistrationExecutor)
    executor.complete()

    summary = view.folder_registration_summaries[-1]
    assert "Registered: 1" in summary.message
    assert "Already registered: 1" in summary.message
    assert "Failed: 1" in summary.message
    assert "corrupt.png" in summary.details_text
    assert "unreadable" in summary.details_text


def test_folder_database_failure_refreshes_partial_success_and_reports_unprocessed() -> None:
    result = RegisterImagesResult(
        registered=(RegisteredBatchImage(Path("first.png"), "first-id"),)
    )
    project = FakeProject(
        list_results=[(), (_summary("first-id", "first.png"),)],
        details={"first-id": _details("first-id", "first.png")},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    executor = presenter_under_test._folder_registration_executor

    presenter_under_test.register_folder_requested("images")
    assert isinstance(executor, FakeFolderRegistrationExecutor)
    executor.fail(
        reason=FolderRegistrationFailureReason.PROJECT_FAILED,
        partial_result=result,
        unprocessed_paths=(Path("second.png"), Path("third.png")),
    )

    assert tuple(item.image_id for item in view.images) == ("first-id",)
    summary = view.folder_registration_summaries[-1]
    assert summary.title == "Folder Registration Stopped"
    assert "Registered: 1" in summary.message
    assert "Not processed: 2" in summary.message
    assert view.busy is False


def test_removal_refreshes_selects_same_row_and_restores_other_image_result() -> None:
    image_a = _summary("image-a", "a.png")
    image_b = _summary("image-b", "b.png")
    image_c = _summary("image-c", "c.png")
    result_b = _segmentation_result(
        "job-b",
        "image-b",
        candidate_ids=("candidate-b",),
    )
    result_c = _segmentation_result(
        "job-c",
        "image-c",
        candidate_ids=("candidate-c",),
    )
    project = FakeProject(
        list_results=[(image_a, image_b, image_c), (image_a, image_c)],
        details={
            "image-a": _details("image-a", "a.png"),
            "image-b": _details("image-b", "b.png"),
            "image-c": _details("image-c", "c.png"),
        },
        removal_results=[RegisteredImageRemovalOutcome("image-b", False)],
        latest_completed_results={
            "image-b": result_b,
            "image-c": result_c,
        },
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected("image-b")
    assert view.current_result is not None
    assert view.selected_candidate_id == "candidate-b"

    presenter_under_test.remove_image_requested("image-b")

    assert project.removed_image_ids == ["image-b"]
    assert tuple(item.image_id for item in view.images) == ("image-a", "image-c")
    assert view.selected is not None
    assert view.selected.image_id == "image-c"
    assert view.current_result is not None
    assert view.current_result.job_id == "job-c"
    assert view.selected_candidate_id == "candidate-c"
    assert view.overlay_visible
    assert view.status_messages[-1] == (
        "Image removed from the project. The original source file was not deleted."
    )


def test_removing_final_image_clears_all_selected_and_result_state() -> None:
    image_id = "image-a"
    result = _segmentation_result("job-a", image_id)
    project = FakeProject(
        list_results=[
            (_summary(image_id, "a.png"),),
            (),
        ],
        details={image_id: _details(image_id, "a.png")},
        removal_results=[RegisteredImageRemovalOutcome(image_id, False)],
        latest_completed_results={image_id: result},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)

    presenter_under_test.remove_image_requested(image_id)

    assert view.images == ()
    assert view.selected is None
    assert view.source_path is None
    assert view.current_result is None
    assert view.selected_candidate_id is None
    assert not view.overlay_available
    assert not view.overlay_visible
    assert not view.save_overlay_available
    assert view.analysis_state is AnalysisState.NOT_ANALYZED


def test_removing_last_row_selects_previous_image() -> None:
    first = _summary("image-a", "a.png")
    last = _summary("image-b", "b.png")
    project = FakeProject(
        list_results=[(first, last), (first,)],
        details={
            "image-a": _details("image-a", "a.png"),
            "image-b": _details("image-b", "b.png"),
        },
        removal_results=[RegisteredImageRemovalOutcome("image-b", False)],
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected("image-b")

    presenter_under_test.remove_image_requested("image-b")

    assert view.selected is not None
    assert view.selected.image_id == "image-a"


def test_removal_database_failure_preserves_current_content() -> None:
    image_id = "image-a"
    result = _segmentation_result("job-a", image_id)
    project = FakeProject(
        list_results=[(_summary(image_id, "a.png"),)],
        details={image_id: _details(image_id, "a.png")},
        removal_results=[ProjectImageRemovalFailure("write failed")],
        latest_completed_results={image_id: result},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    selected_before = view.selected
    result_before = view.current_result

    presenter_under_test.remove_image_requested(image_id)

    assert view.selected == selected_before
    assert view.current_result == result_before
    assert tuple(item.image_id for item in view.images) == (image_id,)
    assert project.list_calls == 1
    assert view.browsing_errors[-1] == (
        "The image could not be removed from the project."
    )
    assert not view.busy


def test_removal_cleanup_warning_reports_committed_partial_success() -> None:
    image_id = "image-a"
    project = FakeProject(
        list_results=[(_summary(image_id, "a.png"),), ()],
        details={image_id: _details(image_id, "a.png")},
        removal_results=[RegisteredImageRemovalOutcome(image_id, True)],
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)

    presenter_under_test.remove_image_requested(image_id)

    assert view.images == ()
    assert view.selected is None
    assert view.browsing_errors[-1] == (
        "Image removed from the project, but some generated overlay files "
        "could not be cleaned up."
    )


def test_stale_removal_id_refreshes_and_selects_next_available_image() -> None:
    first = _summary("image-a", "a.png")
    second = _summary("image-b", "b.png")
    project = FakeProject(
        list_results=[(first, second), (second,)],
        details={
            "image-a": _details("image-a", "a.png"),
            "image-b": _details("image-b", "b.png"),
        },
        removal_results=[RegisteredImageNotFound("image-a")],
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected("image-a")

    presenter_under_test.remove_image_requested("image-a")

    assert view.selected is not None
    assert view.selected.image_id == "image-b"
    assert view.status_messages[-1] == (
        "The image was already absent; the project list was refreshed."
    )


def test_post_commit_refresh_failure_filters_removed_id_and_leaves_no_selection() -> None:
    image_a = _summary("image-a", "a.png")
    image_b = _summary("image-b", "b.png")
    project = FakeProject(
        list_results=[
            (image_a, image_b),
            ProjectQueryFailure("refresh failed"),
        ],
        details={"image-a": _details("image-a", "a.png")},
        removal_results=[RegisteredImageRemovalOutcome("image-a", False)],
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected("image-a")

    presenter_under_test.remove_image_requested("image-a")

    assert tuple(item.image_id for item in view.images) == ("image-b",)
    assert view.selected is None
    assert view.source_path is None
    assert "was removed" in view.browsing_errors[-1]
    assert "Use Refresh" in view.browsing_errors[-1]


def test_removal_request_is_ignored_while_busy() -> None:
    image_id = "image-a"
    project = FakeProject(
        list_results=[(_summary(image_id, "a.png"),)],
        details={image_id: _details(image_id, "a.png")},
        removal_results=[RegisteredImageRemovalOutcome(image_id, False)],
    )
    presenter_under_test, _, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    project.on_remove = lambda: presenter_under_test.remove_image_requested(image_id)

    presenter_under_test.remove_image_requested(image_id)

    assert project.removed_image_ids == [image_id]


def test_selection_uses_stable_id_and_publishes_metadata_before_source() -> None:
    details = _details("stable-id", "display label.png")
    project = FakeProject(
        list_results=[(_summary("stable-id", "display label.png"),)],
        details={"stable-id": details},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    view.events.clear()

    presenter_under_test.image_selected("stable-id")

    assert project.detail_calls == ["stable-id"]
    assert view.selected == map_selected_image(details)
    assert view.source_path == details.original_path
    event_names = [name for name, _ in view.events]
    assert event_names.index("selected") < event_names.index("source")


def test_selection_restores_each_images_persisted_result_by_stable_id() -> None:
    image_a = "image-a"
    image_b = "image-b"
    result_a = _segmentation_result("job-a", image_a)
    result_b = _segmentation_result("job-b", image_b, strategy_name="sam")
    project = FakeProject(
        list_results=[
            (
                _summary(image_a, "a.png"),
                _summary(image_b, "b.png"),
            )
        ],
        details={
            image_a: _details(image_a, "a.png"),
            image_b: _details(image_b, "b.png"),
        },
        latest_completed_results={
            image_a: result_a,
            image_b: result_b,
        },
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")

    presenter_under_test.image_selected(image_a)
    assert view.current_result is not None
    assert view.current_result.job_id == "job-a"

    presenter_under_test.image_selected(image_b)
    assert view.current_result is not None
    assert view.current_result.job_id == "job-b"
    assert view.current_result.provenance_text == "SAM"

    presenter_under_test.image_selected(image_a)
    assert view.current_result is not None
    assert view.current_result.job_id == "job-a"
    assert project.latest_completed_image_ids == [image_a, image_b, image_a]


@pytest.mark.parametrize("include_candidate", [True, False])
def test_restored_completed_result_enables_readable_overlay_save(
    include_candidate: bool,
) -> None:
    image_id = "image-a"
    visualization_path = "/artifacts/overlay.png"
    exporter = FakeOverlayImageExporter({visualization_path})
    result = _segmentation_result(
        "job-a",
        image_id,
        visualization_path=visualization_path,
        include_candidate=include_candidate,
    )
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        latest_completed_results={image_id: result},
    )
    presenter_under_test, view, _, factory = _presenter(
        overlay_image_exporter=exporter
    )
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")

    presenter_under_test.image_selected(image_id)

    assert view.current_result is not None
    assert view.current_result.candidate_count_text == (
        "1" if include_candidate else "0"
    )
    assert view.save_overlay_available
    assert exporter.readable_calls == [visualization_path]


def test_missing_visualization_disables_save_without_clearing_result_data() -> None:
    image_id = "image-a"
    result = _segmentation_result("job-a", image_id)
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        latest_completed_results={image_id: result},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")

    presenter_under_test.image_selected(image_id)

    assert view.current_result is not None
    assert view.current_result.candidate_count_text == "1"
    assert view.selected_candidate_id == "candidate-1"
    assert view.overlay_available
    assert not view.save_overlay_available


def test_save_overlay_uses_current_result_and_preserves_candidate_selection() -> None:
    image_id = "image-a"
    visualization_path = "/artifacts/overlay.png"
    exporter = FakeOverlayImageExporter({visualization_path})
    exporter.save_results.append(
        OverlayImageSaveResult(
            OverlayImageSaveOutcome.SAVED,
            "/exports/sample_overlay.png",
        )
    )
    result = _segmentation_result(
        "job-a",
        image_id,
        candidate_ids=("candidate-a", "candidate-b"),
    )
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        latest_completed_results={image_id: result},
    )
    presenter_under_test, view, _, factory = _presenter(
        overlay_image_exporter=exporter
    )
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    presenter_under_test.select_candidate("candidate-b")

    presenter_under_test.save_overlay_image_requested()

    assert exporter.save_calls == [
        (
            visualization_path,
            "/images/sample_segmentation_overlay.png",
        )
    ]
    assert view.selected_candidate_id == "candidate-b"
    assert view.current_result is not None
    assert view.status_messages[-1] == (
        "Overlay image saved to /exports/sample_overlay.png."
    )


@pytest.mark.parametrize(
    ("save_result", "expected_error", "expected_available"),
    [
        (
            OverlayImageSaveResult(OverlayImageSaveOutcome.CANCELLED),
            None,
            True,
        ),
        (
            OverlayImageSaveResult(OverlayImageSaveOutcome.FAILED),
            "The overlay image could not be saved. "
            "The segmentation result was not changed.",
            True,
        ),
        (
            OverlayImageSaveResult(
                OverlayImageSaveOutcome.SOURCE_UNAVAILABLE
            ),
            "The generated overlay image is no longer available. "
            "The segmentation result remains available.",
            False,
        ),
    ],
)
def test_save_overlay_handles_non_success_outcomes(
    save_result: OverlayImageSaveResult,
    expected_error: str | None,
    expected_available: bool,
) -> None:
    image_id = "image-a"
    visualization_path = "/artifacts/overlay.png"
    exporter = FakeOverlayImageExporter({visualization_path})
    exporter.save_results.append(save_result)
    result = _segmentation_result("job-a", image_id)
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        latest_completed_results={image_id: result},
    )
    presenter_under_test, view, _, factory = _presenter(
        overlay_image_exporter=exporter
    )
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    status_count = len(view.status_messages)

    presenter_under_test.save_overlay_image_requested()

    assert view.current_result is not None
    assert view.save_overlay_available is expected_available
    assert len(view.status_messages) == status_count
    if expected_error is None:
        assert view.browsing_errors == []
    else:
        assert view.browsing_errors[-1] == expected_error


def test_save_overlay_revalidates_source_at_click_time() -> None:
    image_id = "image-a"
    visualization_path = "/artifacts/overlay.png"
    exporter = FakeOverlayImageExporter({visualization_path})
    result = _segmentation_result("job-a", image_id)
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        latest_completed_results={image_id: result},
    )
    presenter_under_test, view, _, factory = _presenter(
        overlay_image_exporter=exporter
    )
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    exporter.readable_paths.clear()

    presenter_under_test.save_overlay_image_requested()

    assert exporter.save_calls == []
    assert not view.save_overlay_available
    assert view.current_result is not None
    assert view.selected_candidate_id == "candidate-1"
    assert view.browsing_errors[-1] == (
        "The generated overlay image is no longer available. "
        "The segmentation result remains available."
    )


def test_candidate_selection_is_stable_id_validated_idempotent_and_navigable() -> None:
    image_id = "image-a"
    result = _segmentation_result(
        "job-a",
        image_id,
        candidate_ids=("candidate-a", "candidate-b", "candidate-c"),
    )
    project = FakeProject(
        list_results=[(_summary(image_id, "a.png"),)],
        details={image_id: _details(image_id, "a.png")},
        latest_completed_results={image_id: result},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)

    assert presenter_under_test._selected_candidate_id == "candidate-a"
    assert view.selected_candidate_id == "candidate-a"
    view.events.clear()

    presenter_under_test.select_candidate("candidate-b")
    presenter_under_test.select_candidate("candidate-b")
    presenter_under_test.select_candidate("stale-candidate")

    assert presenter_under_test._selected_candidate_id == "candidate-b"
    assert view.selected_candidate_id == "candidate-b"
    assert [event for event in view.events if event[0] == "candidate"] == [
        ("candidate", "candidate-b")
    ]

    presenter_under_test.select_next_candidate()
    presenter_under_test.select_next_candidate()
    assert view.selected_candidate_id == "candidate-c"
    presenter_under_test.select_previous_candidate()
    assert view.selected_candidate_id == "candidate-b"


def test_project_refresh_replaces_candidate_state_without_stale_selection() -> None:
    image_id = "image-a"
    first_result = _segmentation_result(
        "job-a",
        image_id,
        candidate_ids=("candidate-a", "candidate-b"),
    )
    replacement_result = _segmentation_result(
        "job-b",
        image_id,
        candidate_ids=("replacement-a", "replacement-b"),
    )
    project = FakeProject(
        list_results=[(_summary(image_id, "a.png"),)],
        details={image_id: _details(image_id, "a.png")},
        latest_completed_results={image_id: first_result},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    presenter_under_test.select_candidate("candidate-b")

    project.latest_completed_results[image_id] = replacement_result
    presenter_under_test.refresh_requested()

    assert presenter_under_test._current_candidate_ids == (
        "replacement-a",
        "replacement-b",
    )
    assert presenter_under_test._selected_candidate_id == "replacement-a"
    assert view.selected_candidate_id == "replacement-a"
    presenter_under_test.select_candidate("candidate-b")
    assert view.selected_candidate_id == "replacement-a"


def test_selection_distinguishes_no_result_zero_candidates_and_query_failure() -> None:
    no_result_id = "no-result"
    empty_id = "empty-result"
    failed_query_id = "failed-query"
    empty_result = _segmentation_result(
        "job-empty",
        empty_id,
        include_candidate=False,
    )
    project = FakeProject(
        list_results=[
            tuple(
                _summary(image_id, f"{image_id}.png")
                for image_id in (no_result_id, empty_id, failed_query_id)
            )
        ],
        details={
            image_id: _details(image_id, f"{image_id}.png")
            for image_id in (no_result_id, empty_id, failed_query_id)
        },
        latest_completed_results={
            no_result_id: None,
            empty_id: empty_result,
            failed_query_id: ProjectSegmentationQueryFailure("failed"),
        },
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")

    presenter_under_test.image_selected(no_result_id)
    assert view.analysis_state is AnalysisState.NOT_ANALYZED
    assert view.current_result is None

    presenter_under_test.image_selected(empty_id)
    assert view.analysis_state is AnalysisState.READY
    assert view.current_result is not None
    assert view.current_result.candidate_count_text == "0"
    assert not view.overlay_available

    presenter_under_test.image_selected(failed_query_id)
    assert view.selected is not None
    assert view.selected.image_id == failed_query_id
    assert view.current_result is None
    assert view.source_path == f"/images/{failed_query_id}.png"
    assert view.browsing_errors[-1] == (
        "The persisted segmentation result could not be loaded."
    )


def test_selection_rejects_cross_image_preferred_result() -> None:
    image_id = "image-a"
    project = FakeProject(
        list_results=[(_summary(image_id, "a.png"),)],
        details={image_id: _details(image_id, "a.png")},
        latest_completed_results={
            image_id: _segmentation_result("job-b", "image-b")
        },
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")

    presenter_under_test.image_selected(image_id)

    assert view.current_result is None
    assert view.source_path == "/images/a.png"
    assert view.browsing_errors[-1] == (
        "The persisted segmentation result could not be loaded."
    )


@pytest.mark.parametrize(
    ("error", "message_fragment"),
    [
        (RegisteredImageNotFound("missing"), "no longer exists"),
        (ProjectQueryFailure("failed"), "could not be loaded"),
        (ProjectConnectionClosed("closed"), "no longer available"),
    ],
)
def test_selection_failure_clears_stale_content(
    error: Exception, message_fragment: str
) -> None:
    first = _details("first", "first.png")
    project = FakeProject(
        list_results=[
            (
                _summary("first", "first.png"),
                _summary("second", "second.png"),
            )
        ],
        details={"first": first, "second": error},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected("first")

    presenter_under_test.image_selected("second")

    assert view.selected is None
    assert view.source_path is None
    assert tuple(item.image_id for item in view.images) == ("first", "second")
    assert message_fragment in view.browsing_errors[-1]


def test_empty_selection_and_selection_without_project_are_safe() -> None:
    presenter_under_test, view, _, _ = _presenter()

    presenter_under_test.image_selected(None)
    presenter_under_test.image_selected("image-1")

    assert view.selected is None
    assert view.source_path is None
    assert view.status_messages[-1] == "Connect to a project before selecting an image."


def test_shutdown_is_idempotent_and_later_calls_are_no_ops() -> None:
    project = FakeProject()
    presenter_under_test, view, selector, factory = _presenter("project.sqlite3")
    factory.results.append(project)
    presenter_under_test.connect_requested()
    events_before_shutdown = list(view.events)

    presenter_under_test.shutdown()
    presenter_under_test.shutdown()
    presenter_under_test.connect_requested()
    presenter_under_test.refresh_requested()
    presenter_under_test.image_selected("image-1")

    assert project.close_calls == 1
    assert selector.calls == 1
    assert view.events == events_before_shutdown


def test_shutdown_swallows_close_failure() -> None:
    project = FakeProject(close_error=RuntimeError("close failed"))
    presenter_under_test, _, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")

    presenter_under_test.shutdown()
    presenter_under_test.shutdown()

    assert project.close_calls == 1


def test_run_requires_project_and_selected_image() -> None:
    presenter_under_test, view, _, factory = _presenter()

    presenter_under_test.run_segmentation_requested()
    factory.results.append(FakeProject())
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.run_segmentation_requested()

    assert "Connect to a project before starting analysis." in (
        view.status_messages
    )
    assert view.status_messages[-1] == (
        "Select an image before starting analysis."
    )


def test_invalid_run_configuration_prevents_worker_submission() -> None:
    image_id = "stable-image-id"
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    view.segmentation_configuration = SegmentationConfigurationViewData(
        strategy_name="sam",
        sam_server_url="http://sam.test",
        min_confidence=0.5,
        min_area_px=20.0,
        max_area_px=10.0,
        nms_enabled=True,
        nms_iou_threshold=0.3,
        write_visualization=True,
    )

    presenter_under_test.run_segmentation_requested()

    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)
    assert executor.submissions == []
    assert view.busy is False
    assert view.browsing_errors[-1] == (
        "Maximum area must be greater than or equal to minimum area."
    )


def test_sam_configuration_crosses_neutral_worker_request_unchanged() -> None:
    image_id = "stable-image-id"
    job_id = "sam-job-id"
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        segmentation_runs=[
            _run_result(job_id, image_id, strategy_name="sam")
        ],
        segmentation_results={
            job_id: _segmentation_result(
                job_id,
                image_id,
                strategy_name="sam",
            )
        },
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    view.segmentation_configuration = SegmentationConfigurationViewData(
        strategy_name="sam",
        sam_server_url="http://sam.test/",
        sam_roi_mode="full_image",
        min_confidence=0.55,
        min_area_px=12.0,
        max_area_px=100.0,
        nms_enabled=False,
        nms_iou_threshold=0.4,
        write_visualization=True,
    )

    presenter_under_test.run_segmentation_requested()

    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)
    request = executor.submissions[0].request
    assert request.configuration == SegmentationRunConfiguration(
        strategy="sam",
        sam_server_url="http://sam.test",
        sam_roi_mode=SamRoiMode.FULL_IMAGE,
        min_confidence=0.55,
        min_area_px=12.0,
        max_area_px=100.0,
        nms_enabled=False,
        nms_iou_threshold=0.4,
        write_visualization=True,
    )
    executor.complete()

    assert project.segmentation_configurations == [request.configuration]
    assert view.current_result is not None
    assert view.current_result.provenance_text == "SAM"
    assert view.status_messages[-1] == "SAM analysis completed."


def test_successful_run_uses_stable_ids_queries_persisted_result_and_shows_overlay() -> None:
    image_id = "stable-image-id"
    job_id = "stable-job-id"
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        segmentation_runs=[_run_result(job_id, image_id)],
        segmentation_results={job_id: _segmentation_result(job_id, image_id)},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    view.events.clear()

    presenter_under_test.run_segmentation_requested()

    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)
    assert project.segmentation_image_ids == []
    assert view.analysis_state is AnalysisState.ANALYZING
    assert view.busy is True
    executor.complete()

    assert project.segmentation_image_ids == [image_id]
    assert project.segmentation_configurations == [SegmentationRunConfiguration()]
    assert project.segmentation_job_ids == [job_id]
    assert view.analysis_state is AnalysisState.READY
    assert view.current_result is not None
    assert view.current_result.job_id == job_id
    assert view.current_result.provenance_text == (
        "Mock (development) — not scientific analysis"
    )
    assert view.overlay_available
    assert view.overlay_visible
    assert view.busy is False
    event_names = [name for name, _value in view.events]
    assert event_names.index("segmentation_result") < max(
        index
        for index, event_name in enumerate(event_names)
        if event_name == "overlay_visible"
    )


def test_rerun_keeps_previous_result_visible_until_new_result_completes() -> None:
    image_id = "stable-image-id"
    previous = _segmentation_result("job-old", image_id)
    replacement = _segmentation_result("job-new", image_id, strategy_name="sam")
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        latest_completed_results={image_id: previous},
        segmentation_runs=[_run_result("job-new", image_id, strategy_name="sam")],
        segmentation_results={"job-new": replacement},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)

    presenter_under_test.run_segmentation_requested()

    assert view.analysis_state is AnalysisState.ANALYZING
    assert view.current_result is not None
    assert view.current_result.job_id == "job-old"
    assert view.overlay_visible

    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)
    executor.complete()

    assert view.analysis_state is AnalysisState.READY
    assert view.current_result is not None
    assert view.current_result.job_id == "job-new"
    assert view.current_result.provenance_text == "SAM"


def test_failed_rerun_restores_previous_completed_result_and_reports_both_states() -> None:
    image_id = "stable-image-id"
    previous = _segmentation_result("job-old", image_id)
    exporter = FakeOverlayImageExporter({"/artifacts/overlay.png"})
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        latest_completed_results={image_id: previous},
        segmentation_runs=[
            _run_result(
                "job-failed",
                image_id,
                status=SegmentationJobStatus.FAILED,
                failure_reason=SegmentationFailureReason.SOURCE_MISSING,
            )
        ],
    )
    presenter_under_test, view, _, factory = _presenter(
        overlay_image_exporter=exporter
    )
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    presenter_under_test.run_segmentation_requested()

    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)
    executor.complete()

    assert view.analysis_state is AnalysisState.READY
    assert view.current_result is not None
    assert view.current_result.job_id == "job-old"
    assert view.save_overlay_available
    assert view.browsing_errors[-1] == (
        "New segmentation failed: The registered source image could not be found. "
        "The previous completed result remains displayed."
    )


def test_completed_candidates_do_not_depend_on_visualization_artifact() -> None:
    image_id = "stable-image-id"
    job_id = "stable-job-id"
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        segmentation_runs=[_run_result(job_id, image_id)],
        segmentation_results={
            job_id: _segmentation_result(
                job_id,
                image_id,
                visualization_path=None,
            )
        },
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)

    presenter_under_test.run_segmentation_requested()
    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)
    executor.complete()

    assert view.analysis_state is AnalysisState.READY
    assert view.current_result is not None
    assert len(view.current_result.candidates) == 1
    assert view.overlay_available
    assert view.overlay_visible
    assert not view.save_overlay_available
    assert view.browsing_errors == []


def test_reentrant_segmentation_run_is_ignored_while_busy() -> None:
    image_id = "stable-image-id"
    job_id = "stable-job-id"
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        segmentation_runs=[_run_result(job_id, image_id)],
        segmentation_results={job_id: _segmentation_result(job_id, image_id)},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    presenter_under_test.run_segmentation_requested()
    presenter_under_test.run_segmentation_requested()
    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)
    assert len(executor.submissions) == 1
    executor.complete()

    assert project.segmentation_image_ids == [image_id]
    assert view.analysis_state is AnalysisState.READY


def test_pending_segmentation_blocks_context_changes() -> None:
    image_id = "stable-image-id"
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        segmentation_runs=[_run_result("job-id", image_id)],
        segmentation_results={
            "job-id": _segmentation_result("job-id", image_id)
        },
    )
    replacement = FakeProject()
    presenter_under_test, view, _, factory = _presenter()
    factory.results.extend([project, replacement])
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)

    presenter_under_test.run_segmentation_requested()
    presenter_under_test.image_selected(None)
    presenter_under_test.refresh_requested()
    presenter_under_test.register_image_requested("other.png")
    presenter_under_test.connect_to_path("replacement.sqlite3")

    assert view.analysis_state is AnalysisState.ANALYZING
    assert view.selected is not None
    assert view.selected.image_id == image_id
    assert project.list_calls == 1
    assert project.registration_paths == []
    assert factory.paths == ["project.sqlite3"]

    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)
    executor.complete()


def test_technical_background_failure_preserves_image_and_allows_retry() -> None:
    image_id = "stable-image-id"
    job_id = "stable-job-id"
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        segmentation_runs=[_run_result(job_id, image_id)],
        segmentation_results={job_id: _segmentation_result(job_id, image_id)},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)

    presenter_under_test.run_segmentation_requested()
    executor.fail()

    assert view.analysis_state is AnalysisState.FAILED
    assert view.selected is not None
    assert view.selected.image_id == image_id
    assert view.source_path == "/images/sample.png"
    assert view.busy is False
    assert view.browsing_errors[-1] == "The image could not be analyzed."

    presenter_under_test.run_segmentation_requested()
    executor.complete()

    assert view.analysis_state is AnalysisState.READY
    assert project.segmentation_image_ids == [image_id]


def test_rejected_background_submission_restores_controls_safely() -> None:
    image_id = "stable-image-id"
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)
    executor.accept_submissions = False

    presenter_under_test.run_segmentation_requested()

    assert view.analysis_state is AnalysisState.FAILED
    assert view.selected is not None
    assert view.selected.image_id == image_id
    assert view.source_path == "/images/sample.png"
    assert view.busy is False
    assert executor.submissions == []
    assert view.browsing_errors[-1] == "The image could not be analyzed."


def test_missing_image_background_failure_clears_invalid_selection() -> None:
    image_id = "stable-image-id"
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)

    presenter_under_test.run_segmentation_requested()
    executor.fail(
        SegmentationExecutionFailureReason.REGISTERED_IMAGE_NOT_FOUND
    )

    assert view.selected is None
    assert view.source_path is None
    assert view.analysis_state is AnalysisState.NOT_ANALYZED
    assert view.busy is False
    assert view.browsing_errors[-1] == (
        "The selected registered image no longer exists."
    )


def test_duplicate_completion_is_ignored_after_first_terminal_callback() -> None:
    image_id = "stable-image-id"
    job_id = "stable-job-id"
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        segmentation_runs=[_run_result(job_id, image_id)],
        segmentation_results={job_id: _segmentation_result(job_id, image_id)},
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)
    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)

    presenter_under_test.run_segmentation_requested()
    submission = executor.submissions[0]
    executor.complete()
    events_after_completion = list(view.events)
    submission.on_success(
        SegmentationRunCompletion(
            request_token=submission.request.request_token,
            image_id=image_id,
            job_id=job_id,
            status="completed",
            failure_reason=None,
        )
    )

    assert view.events == events_after_completion
    assert project.segmentation_job_ids == [job_id]


def test_missing_source_failure_preserves_selected_image_and_allows_retry() -> None:
    image_id = "stable-image-id"
    job_id = "failed-job-id"
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        segmentation_runs=[
            _run_result(
                job_id,
                image_id,
                status=SegmentationJobStatus.FAILED,
                failure_reason=SegmentationFailureReason.SOURCE_MISSING,
            )
        ],
        segmentation_results={
            job_id: _segmentation_result(
                job_id, image_id, status=SegmentationJobStatus.FAILED
            )
        },
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)

    presenter_under_test.run_segmentation_requested()
    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)
    executor.complete()

    assert view.analysis_state is AnalysisState.FAILED
    assert view.selected is not None
    assert view.source_path == "/images/sample.png"
    assert not view.overlay_available
    assert view.browsing_errors[-1] == (
        "The registered source image could not be found."
    )
    assert view.busy is False


def test_preprocessing_failure_has_specific_message() -> None:
    assert presenter._segmentation_failure_message(
        SegmentationFailureReason.PREPROCESSING_FAILED
    ) == "The source image could not be prepared for segmentation."
    assert presenter._segmentation_failure_message(
        SegmentationFailureReason.ROI_DETECTION_FAILED
    ) == (
        "The AFM scan region could not be identified automatically. "
        'If the entire image contains the AFM scan, select "Full image" '
        "under AFM Scan Region and retry."
    )


def test_result_query_failure_after_completed_run_is_partial_success() -> None:
    image_id = "stable-image-id"
    job_id = "stable-job-id"
    project = FakeProject(
        list_results=[(_summary(image_id, "sample.png"),)],
        details={image_id: _details(image_id, "sample.png")},
        segmentation_runs=[_run_result(job_id, image_id)],
        segmentation_results={
            job_id: ProjectSegmentationQueryFailure("query failed")
        },
    )
    presenter_under_test, view, _, factory = _presenter()
    factory.results.append(project)
    presenter_under_test.connect_to_path("project.sqlite3")
    presenter_under_test.image_selected(image_id)

    presenter_under_test.run_segmentation_requested()
    executor = presenter_under_test._segmentation_executor
    assert isinstance(executor, FakeSegmentationExecutor)
    executor.complete()

    assert view.analysis_state is AnalysisState.READY
    assert view.current_result is None
    assert view.source_path == "/images/sample.png"
    assert view.browsing_errors[-1] == (
        "Analysis completed, but the result could not be displayed."
    )


def test_view_models_are_frozen_and_mapping_is_immutable() -> None:
    summary = _summary("image-1", "sample.png")
    items = map_image_summaries((summary,))

    assert isinstance(items, tuple)
    with pytest.raises(FrozenInstanceError):
        items[0].display_text = "changed"  # type: ignore[misc]


def test_view_model_formatting_is_deterministic() -> None:
    registered_at = datetime(
        2026, 7, 14, 12, 34, 56, 987654, tzinfo=timezone(timedelta(hours=2))
    )
    summary = _summary("image-1", "sample.tif", registered_at=registered_at)
    details = _details(
        "image-1",
        "sample.tif",
        registered_at=registered_at,
        file_size_bytes=1536,
    )

    item = map_image_summaries((summary,))[0]
    selected = map_selected_image(details)

    assert item.tooltip_text == "20 × 10 px · TIF · 2026-07-14T12:34:56+02:00"
    assert selected.dimensions_text == "20 × 10 px"
    assert selected.format_text == "TIF"
    assert selected.file_size_text == "1.5 KiB (1,536 bytes)"
    assert selected.source_path_text == "/images/sample.tif"
    assert selected.source_path == "/images/sample.tif"
    assert selected.sha256_text == "a" * 64
    assert format_file_size(0) == "0 bytes"
    assert format_file_size(1) == "1 byte"
    assert format_file_size(1024) == "1.0 KiB (1,024 bytes)"


def test_segmentation_view_model_retains_and_spatially_orders_candidates() -> None:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    details = SegmentationResultDetails(
        job=SegmentationJobSummary(
            job_id="job-id",
            image_id="image-id",
            strategy_name="sam",
            status=SegmentationJobStatus.COMPLETED,
            created_at=now,
            started_at=now,
            completed_at=now,
            error_message=None,
            visualization_path=None,
        ),
        settings={},
        candidates=(
            SegmentationCandidateDetails(
                "bottom", "job-id", ((4, 20), (8, 20), (8, 24), (4, 24)),
                0.5, "sam", 16.0, now,
            ),
            SegmentationCandidateDetails(
                "top-right", "job-id", ((20, 2), (24, 2), (24, 6), (20, 6)),
                0.75, "sam", 16.0, now,
            ),
            SegmentationCandidateDetails(
                "top-left", "job-id", ((2, 2), (6, 2), (6, 6), (2, 6)),
                0.9, "mock", 16.0, now,
            ),
        ),
        statistics=SegmentationStatistics(3, 0.7166666667, 16.0, 16.0),
    )

    result = map_segmentation_result(details)

    assert [candidate.candidate_id for candidate in result.candidates] == [
        "top-left",
        "top-right",
        "bottom",
    ]
    assert [candidate.display_text for candidate in result.candidates] == [
        "Candidate 1",
        "Candidate 2",
        "Candidate 3",
    ]
    assert result.candidates[0].confidence_text == "0.90"
    assert result.candidates[0].area_text == "16.0 px²"
    assert result.candidates[0].source_text == "Mock (development)"
    assert result.candidates[1].source_text == "SAM"
    assert result.candidates[0].contour_points == (
        (2, 2),
        (6, 2),
        (6, 6),
        (2, 6),
    )


def test_presenter_modules_respect_desktop_browsing_import_boundaries() -> None:
    forbidden_prefixes = (
        "PySide6",
        "sqlalchemy",
        "PIL",
        "cv2",
        "orba.infrastructure",
        "orba.domain",
    )
    for module in (presenter, view_models):
        tree = ast.parse(inspect.getsource(module))
        imported_modules = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module is not None
        }
        imported_modules.update(
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        )

        assert not any(
            name.startswith(forbidden_prefixes) for name in imported_modules
        )


def _presenter(
    selected_path: Path | str | None = None,
    overlay_image_exporter: FakeOverlayImageExporter | None = None,
) -> tuple[DesktopBrowsingPresenter, FakeView, FakePathSelector, FakeFactory]:
    view = FakeView()
    selector = FakePathSelector(selected_path)
    factory = FakeFactory()
    segmentation_executor = FakeSegmentationExecutor()
    folder_registration_executor = FakeFolderRegistrationExecutor()
    presenter_under_test = DesktopBrowsingPresenter(
        view=view,
        path_selector=selector,
        project_factory=factory,
        folder_registration_executor=folder_registration_executor,
        segmentation_executor=segmentation_executor,
        overlay_image_exporter=(
            overlay_image_exporter or FakeOverlayImageExporter()
        ),
    )
    view.on_select = presenter_under_test.image_selected
    return (
        presenter_under_test,
        view,
        selector,
        factory,
    )


def _summary(
    image_id: str,
    display_name: str,
    *,
    registered_at: datetime | None = None,
) -> RegisteredImageSummary:
    return RegisteredImageSummary(
        image_id=image_id,
        display_name=display_name,
        width_px=20,
        height_px=10,
        image_format=Path(display_name).suffix.lstrip("."),
        registered_at=registered_at or datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


def _details(
    image_id: str,
    display_name: str,
    *,
    registered_at: datetime | None = None,
    file_size_bytes: int = 123,
) -> RegisteredImageDetails:
    return RegisteredImageDetails(
        image_id=image_id,
        display_name=display_name,
        width_px=20,
        height_px=10,
        image_format=Path(display_name).suffix.lstrip("."),
        registered_at=registered_at or datetime(2026, 1, 1, tzinfo=timezone.utc),
        original_path=f"/images/{display_name}",
        content_sha256="a" * 64,
        file_size_bytes=file_size_bytes,
    )


def _run_result(
    job_id: str,
    image_id: str,
    *,
    status: SegmentationJobStatus = SegmentationJobStatus.COMPLETED,
    failure_reason: SegmentationFailureReason | None = None,
    strategy_name: str = "mock",
) -> RunConfiguredSegmentationResult:
    return RunConfiguredSegmentationResult(
        job_id=job_id,
        image_id=image_id,
        strategy_name=strategy_name,
        status=status,
        candidates=(),
        candidate_count=0,
        error_message="failed" if status is SegmentationJobStatus.FAILED else None,
        visualization_path=(
            None
            if status is SegmentationJobStatus.FAILED
            else "/artifacts/overlay.png"
        ),
        failure_reason=failure_reason,
    )


def _segmentation_result(
    job_id: str,
    image_id: str,
    *,
    status: SegmentationJobStatus = SegmentationJobStatus.COMPLETED,
    strategy_name: str = "mock",
    visualization_path: str | None = "/artifacts/overlay.png",
    include_candidate: bool = True,
    candidate_ids: tuple[str, ...] | None = None,
) -> SegmentationResultDetails:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    requested_candidate_ids = candidate_ids or ("candidate-1",)
    candidates = (
        ()
        if status is SegmentationJobStatus.FAILED or not include_candidate
        else tuple(
            SegmentationCandidateDetails(
                candidate_id=candidate_id,
                job_id=job_id,
                contour_points=(
                    (2 + (index * 10), 2),
                    (8 + (index * 10), 2),
                    (8 + (index * 10), 8),
                    (2 + (index * 10), 8),
                ),
                confidence=0.8,
                source=strategy_name,
                area_px=36.0,
                created_at=now,
            )
            for index, candidate_id in enumerate(requested_candidate_ids)
        )
    )
    return SegmentationResultDetails(
        job=SegmentationJobSummary(
            job_id=job_id,
            image_id=image_id,
            strategy_name=strategy_name,
            status=status,
            created_at=now,
            started_at=now,
            completed_at=now,
            error_message=(
                "failed" if status is SegmentationJobStatus.FAILED else None
            ),
            visualization_path=(
                None
                if status is SegmentationJobStatus.FAILED
                else visualization_path
            ),
        ),
        settings=(
            {"mock_strategy_version": 1}
            if strategy_name == "mock"
            else {"strategy": "sam"}
        ),
        candidates=candidates,
        statistics=SegmentationStatistics(
            candidate_count=len(candidates),
            average_confidence=0.8 if candidates else None,
            minimum_area_px=36.0 if candidates else None,
            maximum_area_px=36.0 if candidates else None,
        ),
    )


@pytest.mark.parametrize('reason,action', [
    (SegmentationFailureReason.SAM_SERVER_UNAVAILABLE, 'connect'),
    (SegmentationFailureReason.SAM_SERVER_TIMEOUT, 'connect'),
    (SegmentationFailureReason.SAM_SERVER_ERROR, 'connect'),
    (SegmentationFailureReason.SAM_INVALID_RESPONSE, 'connect'),
    (SegmentationFailureReason.PREPROCESSING_FAILED, 'run'),
    (SegmentationFailureReason.ROI_DETECTION_FAILED, 'run'),
    (SegmentationFailureReason.SOURCE_MISSING, ''),
    (SegmentationFailureReason.EXECUTION_FAILED, ''),
])
def test_segmentation_notice_reasons_persist_and_dismiss(reason, action):
    image_id = 'image'
    project = FakeProject(list_results=[(_summary(image_id, 'a.png'),)],
        details={image_id: _details(image_id, 'a.png')},
        segmentation_runs=[_run_result('failed', image_id, status=SegmentationJobStatus.FAILED, failure_reason=reason)])
    p, view, _, factory = _presenter()
    factory.results.append(project)
    p.connect_to_path('project.sqlite3'); p.image_selected(image_id)
    p.run_segmentation_requested(); p._segmentation_executor.complete()
    notice = view.notice
    assert notice.title == 'Segmentation failed' and notice.severity == 'error'
    assert reason.value in notice.details and 'failed' in notice.details
    assert notice.action == action
    view.show_status_message('another status update')
    assert view.notice is notice
    p.dismiss_segmentation_notice()
    assert view.notice is None


def test_notice_retry_uses_current_validation_and_success_clears_notice():
    image_id = 'image'
    project = FakeProject(list_results=[(_summary(image_id, 'a.png'),)],
        details={image_id: _details(image_id, 'a.png')},
        segmentation_runs=[_run_result('failed', image_id, status=SegmentationJobStatus.FAILED,
            failure_reason=SegmentationFailureReason.PREPROCESSING_FAILED), _run_result('ok', image_id)],
        segmentation_results={'ok': _segmentation_result('ok', image_id)})
    p, view, _, factory = _presenter()
    factory.results.append(project)
    p.connect_to_path('project.sqlite3'); p.image_selected(image_id)
    p.run_segmentation_requested(); p._segmentation_executor.complete()
    assert view.notice.action == 'run'
    p.segmentation_notice_action_requested()
    assert view.notice is None and view.busy
    p._segmentation_executor.complete()
    assert view.notice is None and view.analysis_state == AnalysisState.READY


def test_late_failure_after_forced_context_change_cannot_show_notice():
    project = FakeProject(list_results=[(_summary('image', 'a.png'),)],
        details={'image': _details('image', 'a.png')})
    p, view, _, factory = _presenter()
    factory.results.append(project)
    p.connect_to_path('project.sqlite3'); p.image_selected('image')
    p.run_segmentation_requested()
    p._selected_image_id = 'different-image'  # Normal UI blocks this; still defend callbacks.
    p._segmentation_executor.fail()
    assert view.notice is None and not view.busy
