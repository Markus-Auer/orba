from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from threading import Event
from typing import Protocol

from orba.application.image_queries import (RegisteredImageDetails, RegisteredImageSummary)
from orba.application.register_image import (
    DuplicateImageRegistrationError,
    ImageFileMissingError,
    ImageRegistrationError,
    InvalidImagePathError,
    UnreadableImageError,
    UnsupportedImageFormatError,
)
from orba.application.register_images import (
    BatchImageRegistrationFailureReason,
    RegisterImagesResult,
)
from orba.application.run_configured_segmentation import (
    RunConfiguredSegmentationResult,
)
from orba.application.run_segmentation import (
    SegmentationFailureReason,
)
from orba.application.segmentation_ports import (
    InvalidSegmentationConfigurationError,
    SamExemplarBox,
    SamExemplarRefinement,
    SamExemplarRefinementOutcome,
    SamRoiMode,
    SegmentationRunConfiguration,
)
from orba.application.segmentation_queries import (
    SavedSamExemplar,
    SegmentationCandidateDetails,
    SegmentationResultDetails,
)
from orba.application.prepare_sam_input import PreparedSamInput, SamImageGeometry
from orba.application.sam_ports import SamGatewayError, SamPromptPoint, SamPointUnsupportedError, SamServerTimeoutError, SamServerUnavailableError
from orba.application.predict_sam_points import PointCandidatePrediction
from orba.application.segmentation_corrections import (
    SplitCandidatePrediction,
    SplitPredictionFailure,
    validate_manual_split_anchors,
)
from orba.application.manage_segmentation_candidates import candidate_collection_fingerprint
from orba.presentation.desktop.view_models import (
    AnalysisState,
    CurrentSegmentationResultViewData,
    FolderRegistrationSummarySeverity,
    FolderRegistrationSummaryViewData,
    ImageListItemViewData,
    SegmentationConfigurationViewData,
    SegmentationNotice,
    SelectedImageViewData,
    map_image_summaries,
    map_segmentation_result,
    map_selected_image,
)


logger = logging.getLogger(__name__)

_EXEMPLAR_REFINEMENT_MESSAGES = {
    SamExemplarRefinementOutcome.REFINED: "Exemplar refined. Review the box before running segmentation.",
    SamExemplarRefinementOutcome.ALREADY_TIGHT: "The exemplar is already tight. Original box kept.",
    SamExemplarRefinementOutcome.OUTSIDE_SCAN: "Draw the entire exemplar inside the AFM scan region.",
    SamExemplarRefinementOutcome.NO_FOREGROUND: "No clear DNAO found. Original box kept.",
    SamExemplarRefinementOutcome.LOW_CONTRAST: "Exemplar contrast is too low. Original box kept.",
    SamExemplarRefinementOutcome.AMBIGUOUS: "The intended DNAO is ambiguous. Original box kept.",
    SamExemplarRefinementOutcome.POSSIBLY_CLIPPED: "The DNAO may extend beyond the box. Original box kept.",
    SamExemplarRefinementOutcome.EXCESSIVE_REDUCTION: "Refinement would shrink the exemplar too much. Original box kept.",
}


class ProjectOpenFailureReason(Enum):
    MISSING_PATH = "missing_path"
    NOT_A_FILE = "not_a_file"
    INVALID_DATABASE = "invalid_database"
    UNINITIALIZED = "uninitialized"
    OUTDATED_REVISION = "outdated_revision"
    INCOMPATIBLE_REVISION = "incompatible_revision"
    SCHEMA_MISMATCH = "schema_mismatch"
    GENERIC = "generic"


class ProjectConnectionSource(Enum):
    MANUAL = "manual"
    DEFAULT_STARTUP = "default_startup"
    CREATE = "create"


class ProjectOpenFailure(Exception):
    def __init__(self, reason: ProjectOpenFailureReason, diagnostic_message: str | None = None) -> None:
        super().__init__(diagnostic_message or reason.value)
        self.reason = reason
        self.diagnostic_message = diagnostic_message


class ProjectPreparationFailure(Exception):
    """An actionable preparation or recovery message for the researcher."""


class ProjectQueryFailure(Exception):
    """A project list or detail query could not be completed."""


class ProjectRegistrationFailure(Exception):
    """A project image-registration transaction could not be completed."""


class FolderRegistrationFailureReason(Enum):
    DISCOVERY_FAILED = "discovery_failed"
    PROJECT_FAILED = "project_failed"
    EXECUTION_FAILED = "execution_failed"


class ProjectFolderRegistrationFailure(Exception):
    def __init__(
        self,
        reason: FolderRegistrationFailureReason,
        *,
        partial_result: RegisterImagesResult | None = None,
        unprocessed_paths: tuple[Path, ...] = (),
    ) -> None:
        super().__init__(reason.value)
        self.reason = reason
        self.partial_result = partial_result or RegisterImagesResult()
        self.unprocessed_paths = unprocessed_paths


class ProjectImageRemovalFailure(Exception):
    """A project image-removal transaction could not be completed."""


class ProjectSegmentationFailure(Exception):
    """A project segmentation transaction could not be completed."""


class ProjectSegmentationQueryFailure(Exception):
    """A persisted segmentation result could not be read."""


class RegisteredImageNotFound(Exception):
    """The requested stable image ID is no longer registered."""


class ProjectConnectionClosed(Exception):
    """An operation was attempted on a closed project connection."""


@dataclass(frozen=True)
class RegisteredImageRemovalOutcome:
    image_id: str
    artifact_cleanup_had_issues: bool


@dataclass(frozen=True)
class AllRegisteredImagesRemovalOutcome:
    removed_image_count: int
    artifact_cleanup_had_issues: bool


@dataclass(frozen=True)
class FolderRegistrationRequest:
    request_token: int
    folder_path: Path


@dataclass(frozen=True)
class FolderRegistrationCompletion:
    request_token: int
    folder_path: Path
    result: RegisterImagesResult


@dataclass(frozen=True)
class FolderRegistrationExecutionFailure:
    request_token: int
    folder_path: Path
    reason: FolderRegistrationFailureReason
    partial_result: RegisterImagesResult = field(default_factory=RegisterImagesResult)
    unprocessed_paths: tuple[Path, ...] = ()


class FolderRegistrationRunner(Protocol):
    def register_images_from_folder(
        self,
        folder_path: Path,
    ) -> RegisterImagesResult: ...


FolderRegistrationSuccessCallback = Callable[
    [FolderRegistrationCompletion], None
]
FolderRegistrationFailureCallback = Callable[
    [FolderRegistrationExecutionFailure], None
]


class FolderRegistrationExecutor(Protocol):
    def submit(
        self,
        *,
        runner: FolderRegistrationRunner,
        request: FolderRegistrationRequest,
        on_success: FolderRegistrationSuccessCallback,
        on_failure: FolderRegistrationFailureCallback,
    ) -> bool: ...


@dataclass(frozen=True)
class SegmentationRunRequest:
    request_token: int
    image_id: str
    configuration: SegmentationRunConfiguration = field(
        default_factory=SegmentationRunConfiguration
    )


@dataclass(frozen=True)
class SegmentationRunCompletion:
    request_token: int
    image_id: str
    job_id: str
    status: str
    failure_reason: SegmentationFailureReason | None
    error_message: str | None = None


class SegmentationExecutionFailureReason(Enum):
    REGISTERED_IMAGE_NOT_FOUND = "registered_image_not_found"
    EXECUTION_FAILED = "execution_failed"


@dataclass(frozen=True)
class SegmentationExecutionFailure:
    request_token: int
    image_id: str
    reason: SegmentationExecutionFailureReason
    details: str = ""


class SegmentationRunner(Protocol):
    def run_segmentation(
        self,
        image_id: str,
        configuration: SegmentationRunConfiguration,
    ) -> RunConfiguredSegmentationResult: ...


SegmentationSuccessCallback = Callable[[SegmentationRunCompletion], None]
SegmentationFailureCallback = Callable[[SegmentationExecutionFailure], None]


class SegmentationExecutor(Protocol):
    def submit(
        self,
        *,
        runner: SegmentationRunner,
        request: SegmentationRunRequest,
        on_success: SegmentationSuccessCallback,
        on_failure: SegmentationFailureCallback,
    ) -> bool: ...


class SamConnectionProvider(Protocol):
    @property
    def point_prompts_available(self) -> bool: ...

    @property
    def box_corrections_available(self) -> bool: ...

    def disable_point_prompts(self) -> None: ...
    @property
    def connected_url(self) -> str | None: ...

    def request_connection(self) -> None: ...

    def mark_failed(self, detail: str) -> None: ...


class OverlayImageSaveOutcome(Enum):
    SAVED = "saved"
    CANCELLED = "cancelled"
    SOURCE_UNAVAILABLE = "source_unavailable"
    FAILED = "failed"


@dataclass(frozen=True)
class OverlayImageSaveResult:
    outcome: OverlayImageSaveOutcome
    destination: str | None = None


class OverlayImageExporter(Protocol):
    def choose_destination(self, suggested_destination: str) -> Path | None: ...
    def is_readable(self, source_path: str) -> bool: ...

    def save_copy(
        self,
        source_path: str,
        suggested_destination: str,
    ) -> OverlayImageSaveResult: ...


class ProjectPathSelector(Protocol):
    def choose_existing_database(self) -> Path | str | None: ...
    def choose_new_database(self) -> Path | str | None: ...


class ProjectConnection(SegmentationRunner, FolderRegistrationRunner, Protocol):
    def prepare_point_input(self, image_id: str, job_id: str, roi_mode: SamRoiMode) -> PreparedSamInput: ...

    def get_saved_sam_exemplar(self, image_id: str, roi_mode: SamRoiMode) -> SavedSamExemplar | None: ...

    def refine_sam_exemplar(
        self, image_id: str, roi_mode: SamRoiMode, box: SamExemplarBox,
    ) -> SamExemplarRefinement: ...

    def predict_points(self, job_id: str, prepared: PreparedSamInput,
                       points: tuple[SamPromptPoint, ...], server_url: str) -> PointCandidatePrediction: ...

    def predict_box(self, job_id: str, prepared: PreparedSamInput,
                    box: SamExemplarBox, server_url: str) -> PointCandidatePrediction: ...

    def predict_box_split(self, job_id: str, parent: SegmentationCandidateDetails,
                          prepared: PreparedSamInput, boxes: tuple[SamExemplarBox, SamExemplarBox],
                          server_url: str, *, minimum_area_px: float | None = None,
                          cancelled: Callable[[], bool] | None = None) -> SplitCandidatePrediction: ...

    def add_candidate(self, image_id: str, prediction: PointCandidatePrediction, index: int) -> None: ...
    def accept_split(self, image_id: str, job_id: str, prediction: SplitCandidatePrediction,
                     expected_collection_fingerprint: str) -> None: ...
    def predict_split(self, job_id: str, parent: SegmentationCandidateDetails,
                      prepared: PreparedSamInput,
                      anchors: tuple[tuple[float, float], tuple[float, float]],
                      server_url: str, *, minimum_area_px: float | None = None,
                      cancelled: Callable[[], bool] | None = None) -> SplitCandidatePrediction: ...
    @property
    def database_path(self) -> Path: ...

    def list_registered_images(self) -> tuple[RegisteredImageSummary, ...]: ...

    def get_registered_image(self, image_id: str) -> RegisteredImageDetails: ...

    def register_image(self, image_path: Path | str) -> str: ...

    def remove_registered_image(
        self, image_id: str
    ) -> RegisteredImageRemovalOutcome: ...

    def remove_all_registered_images(self) -> AllRegisteredImagesRemovalOutcome: ...

    def get_segmentation_result(self, job_id: str) -> SegmentationResultDetails: ...

    def get_latest_completed_segmentation_result(
        self, image_id: str
    ) -> SegmentationResultDetails | None: ...

    def close(self) -> None: ...

    def remove_candidate(self, image_id: str, job_id: str, candidate_id: str) -> None: ...

    def export_overlay(self, image_id: str, job_id: str, destination: Path) -> Path: ...


class CandidateExecutor(Protocol):
    @property
    def is_active(self) -> bool: ...

    def submit(self, *, token: int, operation: Callable[[], object],
               on_success: Callable[[int, object], None],
               on_failure: Callable[[int, Exception], None]) -> bool: ...


class ProjectDatabaseFactory(Protocol):
    def open(self, path: Path | str, *, source: ProjectConnectionSource) -> ProjectConnection | None: ...


class DesktopBrowsingView(Protocol):
    def show_point_session(self, *, active: bool, points: tuple[SamPromptPoint, ...] = (),
                           prediction: PointCandidatePrediction | None = None,
                           selected_index: int | None = None, geometry: SamImageGeometry | None = None,
                           busy: bool = False, roi_mode: str = "automatic", saving: bool = False,
                           refining: bool = False, box_mode: bool = False,
                           box: SamExemplarBox | None = None) -> None: ...

    def show_split_progress(self, *, active: bool, saving: bool = False,
                            geometry: SamImageGeometry | None = None,
                            anchors: tuple[tuple[float, float], ...] = (), box_mode: bool = False,
                            boxes: tuple[SamExemplarBox, ...] = ()) -> None: ...

    def confirm_discard_point_draft(self) -> bool: ...

    def confirm_candidate_overlap(self, contour) -> bool: ...
    def confirm_remove_candidate(self, candidate_id: str) -> bool: ...

    def confirm_segmentation_rerun(self, point_count: int) -> bool: ...
    def read_segmentation_run_configuration(
        self,
    ) -> SegmentationConfigurationViewData: ...

    def set_browsing_busy(self, is_busy: bool) -> None: ...

    def show_connected_project(self, path_text: str) -> None: ...

    def show_disconnected(self) -> None: ...

    def show_registered_images(self, items: tuple[ImageListItemViewData, ...]) -> None: ...

    def select_registered_image(self, image_id: str) -> bool: ...

    def clear_image_selection(self) -> None: ...

    def show_selected_image(self, details: SelectedImageViewData) -> None: ...

    def clear_selected_image(self) -> None: ...

    def show_source_image(self, path: str) -> None: ...

    def clear_image_display(self) -> None: ...

    def set_analysis_state(self, state: AnalysisState) -> None: ...

    def show_current_segmentation_result(
        self, result: CurrentSegmentationResultViewData
    ) -> None: ...

    def select_candidate(self, candidate_id: str | None) -> bool: ...

    def clear_current_segmentation_result(self) -> None: ...

    def set_overlay_available(self, is_available: bool) -> None: ...

    def set_overlay_visible(self, is_visible: bool) -> None: ...

    def set_save_overlay_available(self, is_available: bool) -> None: ...

    def show_connection_error(self, message: str) -> None: ...

    def show_sam_exemplar(
        self, box: SamExemplarBox | None, refinement: SamExemplarRefinement | None = None,
    ) -> None: ...

    def matches_sam_exemplar_draft(self, revision: int, box: SamExemplarBox) -> bool: ...

    def show_browsing_error(self, message: str) -> None: ...

    def show_segmentation_notice(self, notice: SegmentationNotice | None) -> None: ...

    def show_status_message(self, message: str) -> None: ...

    def show_folder_registration_summary(
        self,
        summary: FolderRegistrationSummaryViewData,
    ) -> None: ...


_OPEN_ERROR_MESSAGES = {
    ProjectOpenFailureReason.MISSING_PATH: (
        "The selected project database does not exist."
    ),
    ProjectOpenFailureReason.NOT_A_FILE: (
        "The selected project database path is not a regular file."
    ),
    ProjectOpenFailureReason.INVALID_DATABASE: (
        "The selected file is not a readable project database."
    ),
    ProjectOpenFailureReason.UNINITIALIZED: (
        "The selected SQLite file is not an initialized DNA origami project."
    ),
    ProjectOpenFailureReason.OUTDATED_REVISION: (
        "The selected project uses an older database schema and cannot be opened "
        "by this version."
    ),
    ProjectOpenFailureReason.INCOMPATIBLE_REVISION: (
        "The selected project database version is unrecognized. It may require a newer version of ORBA."
    ),
    ProjectOpenFailureReason.SCHEMA_MISMATCH: (
        "The selected project does not have the expected registered-image structure."
    ),
    ProjectOpenFailureReason.GENERIC: (
        "The selected project database could not be opened."
    ),
}

_DEFAULT_OPEN_ERROR_MESSAGES = {
    ProjectOpenFailureReason.MISSING_PATH: (
        "The default project database no longer exists."
    ),
    ProjectOpenFailureReason.NOT_A_FILE: (
        "The default project database path is not a regular file."
    ),
    ProjectOpenFailureReason.INVALID_DATABASE: (
        "The default project database is not readable."
    ),
    ProjectOpenFailureReason.UNINITIALIZED: (
        "The default SQLite file is not an initialized DNA origami project."
    ),
    ProjectOpenFailureReason.OUTDATED_REVISION: (
        "The default project uses an older database schema and cannot be opened "
        "by this version."
    ),
    ProjectOpenFailureReason.INCOMPATIBLE_REVISION: (
        "The default project database version is unrecognized. It may require a newer version of ORBA."
    ),
    ProjectOpenFailureReason.SCHEMA_MISMATCH: (
        "The default project does not have the expected project structure."
    ),
    ProjectOpenFailureReason.GENERIC: (
        "The default project database could not be opened."
    ),
}


@dataclass(frozen=True)
class _ActiveSegmentation:
    request: SegmentationRunRequest
    project: ProjectConnection


@dataclass(frozen=True)
class _ActiveFolderRegistration:
    request: FolderRegistrationRequest
    project: ProjectConnection
    previous_image_id: str | None


@dataclass
class _PointSession:
    image_id: str
    job_id: str
    server_url: str
    roi_mode: SamRoiMode
    prepared: PreparedSamInput | None = None
    points: tuple[SamPromptPoint, ...] = ()
    generation: int = 0
    prediction: PointCandidatePrediction | None = None
    selected_index: int | None = None
    saving: bool = False
    refining: bool = False
    box_mode: bool = False
    box: SamExemplarBox | None = None


@dataclass
class _SplitSession:
    image_id: str
    job_id: str
    parent: SegmentationCandidateDetails
    expected_collection_fingerprint: str
    server_url: str
    roi_mode: SamRoiMode
    minimum_area_px: float | None
    prepared: PreparedSamInput | None = None
    anchors: tuple[tuple[float, float], ...] = ()
    saving: bool = False
    cancel_event: Event = field(default_factory=Event)
    box_mode: bool = False
    boxes: tuple[SamExemplarBox, ...] = ()


class DesktopBrowsingPresenter:
    def __init__(
        self,
        *,
        view: DesktopBrowsingView,
        path_selector: ProjectPathSelector,
        project_factory: ProjectDatabaseFactory,
        folder_registration_executor: FolderRegistrationExecutor,
        segmentation_executor: SegmentationExecutor,
        overlay_image_exporter: OverlayImageExporter,
        sam_connection_provider: SamConnectionProvider | None = None,
        candidate_executor: CandidateExecutor | None = None,
        relocation_workflow=None,
        project_workers_active=lambda: False,
    ) -> None:
        self._view = view
        self._path_selector = path_selector
        self._project_factory = project_factory
        self._folder_registration_executor = folder_registration_executor
        self._segmentation_executor = segmentation_executor
        self._overlay_image_exporter = overlay_image_exporter
        self._sam_connection_provider = sam_connection_provider
        self._candidate_executor = candidate_executor
        self._relocation_workflow = relocation_workflow
        self._project_workers_active = project_workers_active
        self._relocation_refresh = False
        self._alignment_context_observer = None
        self._alignment_selection_observer = None
        self._alignment_cancel = None
        self._shape_context_observer = None
        self._shape_leave_guard = lambda: True
        self._protein_context_observer = None
        self._protein_selection_observer = None
        self._candidate_operation_token = 0
        self._point_session: _PointSession | None = None
        self._split_session: _SplitSession | None = None
        self._active_project: ProjectConnection | None = None
        self._active_database_path: Path | str | None = None
        self._registered_images: tuple[ImageListItemViewData, ...] = ()
        self._selected_image_id: str | None = None
        self._selected_source_path: str | None = None
        self._current_segmentation_job_id: str | None = None
        self._current_segmentation_result: SegmentationResultDetails | None = None
        self._current_candidate_ids: tuple[str, ...] = ()
        self._selected_candidate_id: str | None = None
        self._analysis_state = AnalysisState.NOT_ANALYZED
        self._busy = False
        self._shutdown = False
        self._next_segmentation_request_token = 0
        self._active_segmentation: _ActiveSegmentation | None = None
        self._next_folder_registration_request_token = 0
        self._active_folder_registration: _ActiveFolderRegistration | None = None
        self._notice_context = None
        self._notice_action = ""

    def dismiss_segmentation_notice(self) -> None:
        self._notice_context = None
        self._notice_action = ""
        self._view.show_segmentation_notice(None)

    def _show_segmentation_notice(self, message, *, title="Segmentation failed", details="", action="", severity="error") -> None:
        if action == "connect":
            message += " Open SAM Connection and verify the server address and model readiness."
            if "time" in message:
                message += " Processing may still be running; check the server before trying again."
        self._notice_context = (self._active_project, self._selected_image_id, self._current_segmentation_job_id)
        self._notice_action = action
        identity = f"Image: {self._selected_image_id or 'none'}"
        self._view.show_segmentation_notice(SegmentationNotice(title, message,
            identity + "\n" + details + "\nTechnical exceptions are recorded by application logging; use a terminal/debug build to capture tracebacks. See the SAM server log for backend failures.", severity, action))

    def segmentation_notice_action_requested(self) -> None:
        context = (self._active_project, self._selected_image_id, self._current_segmentation_job_id)
        if self._shutdown or self._busy or self._notice_context != context:
            return
        if self._notice_action == "run":
            self.run_segmentation_requested()
        elif self._notice_action == "points":
            self.retry_points_requested()
        elif self._notice_action == "connect" and self._sam_connection_provider is not None:
            self._sam_connection_provider.request_connection()

    def observe_alignment(self, context_changed, selection_changed, cancel_work) -> None:
        self._alignment_context_observer = context_changed
        self._alignment_selection_observer = selection_changed
        self._alignment_cancel = cancel_work

    def observe_shape_reference(self, context_changed, leave_guard) -> None:
        self._shape_context_observer = context_changed
        self._shape_leave_guard = leave_guard

    def leave_points_for_alignment(self) -> bool:
        return not self._busy and self._leave_point_session()

    def observe_protein_analysis(self, context_changed, selection_changed):
        self._protein_context_observer = context_changed
        self._protein_selection_observer = selection_changed

    def _notify_alignment_context(self) -> None:
        if self._alignment_context_observer is not None:
            context = (self._active_database_path, self._selected_image_id, self._current_segmentation_result)
            if self._relocation_refresh:
                self._alignment_context_observer(*context, automatic=False)
            else:
                self._alignment_context_observer(*context)
        if self._shape_context_observer is not None:
            self._shape_context_observer(self._active_database_path, self._selected_image_id,
                                         self._current_segmentation_result)
        if self._protein_context_observer is not None:
            self._protein_context_observer(self._active_database_path, self._selected_image_id,
                                          self._current_segmentation_result)

    def connect_requested(self) -> None:
        if self._shutdown or self._busy:
            return

        try:
            path = self._path_selector.choose_existing_database()
        except Exception:
            self._view.show_connection_error("The project database selection could not be completed.")
            return

        if path is not None:
            self.connect_to_path(path)

    def create_project_requested(self) -> None:
        if self._shutdown or self._busy:
            return

        try:
            path = self._path_selector.choose_new_database()
        except Exception:
            self._view.show_connection_error("The new project location could not be selected.")
            return

        if path is not None:
            self.connect_to_path(path, source=ProjectConnectionSource.CREATE)

    def connect_to_path(
        self,
        path: Path | str,
        *,
        source: ProjectConnectionSource = ProjectConnectionSource.MANUAL,
    ) -> bool:
        if self._shutdown or self._busy:
            return False
        self._set_busy(True)
        candidate: ProjectConnection | None = None
        try:
            try:
                candidate = self._project_factory.open(path, source=source)
                if candidate is None:
                    return False
            except ProjectPreparationFailure as error:
                self._view.show_connection_error(str(error))
                return False
            except ProjectOpenFailure as error:
                logger.warning(
                    "Project connection failed (source=%s, reason=%s, path=%s): %s",
                    source.value,
                    error.reason.value,
                    path,
                    error.diagnostic_message,
                )
                messages = (
                    _DEFAULT_OPEN_ERROR_MESSAGES
                    if source is ProjectConnectionSource.DEFAULT_STARTUP
                    else _OPEN_ERROR_MESSAGES
                )
                self._view.show_connection_error(messages[error.reason])
                return False
            except Exception:
                logger.exception(
                    "Unexpected project connection failure (source=%s, path=%s)",
                    source.value,
                    path,
                )
                messages = (
                    _DEFAULT_OPEN_ERROR_MESSAGES
                    if source is ProjectConnectionSource.DEFAULT_STARTUP
                    else _OPEN_ERROR_MESSAGES
                )
                self._view.show_connection_error(
                    messages[ProjectOpenFailureReason.GENERIC]
                )
                return False

            try:
                items = map_image_summaries(candidate.list_registered_images())
            except Exception:
                self._close_failed_candidate(candidate)
                self._view.show_connection_error("The project opened, but its registered images could not be loaded.")
                logger.exception(
                    "Initial project image query failed (source=%s, path=%s)",
                    source.value,
                    path,
                )
                return False

            if not self._shape_leave_guard() or not self._leave_point_session():
                self._close_failed_candidate(candidate)
                return False

            if self._relocation_workflow is not None:
                self._relocation_workflow(candidate.database_path, manual=False)

            previous_project = self._active_project
            self._active_project = candidate
            self._active_database_path = candidate.database_path
            self._registered_images = items
            self._selected_image_id = None
            self._selected_source_path = None

            self._view.show_connected_project(str(candidate.database_path))
            self._view.show_registered_images(items)
            self._clear_selected_content()
            if items:
                self._view.show_status_message(f"Connected to project with {len(items)} registered image(s).")
            else:
                self._view.show_status_message("Connected to project; no images are registered.")

            if previous_project is not None:
                try:
                    previous_project.close()
                except Exception:
                    self._view.show_browsing_error("The previous project could not be closed cleanly.")
            logger.info(
                "Connected to project (source=%s, path=%s, registered_images=%d)",
                source.value,
                candidate.database_path,
                len(items),
            )
            return True
        finally:
            self._set_busy(False)


    def relocate_missing_images_requested(self) -> None:
        if self._shutdown or self._busy or self._active_project is None or self._relocation_workflow is None:
            return
        if self._project_workers_active():
            self._view.show_browsing_error("Wait for active project operations to finish before relocating images.")
            return
        if not self._shape_leave_guard() or not self._leave_point_session():
            return
        if self._project_workers_active():
            self._view.show_browsing_error("Wait for active project operations to finish before relocating images.")
            return
        previous_candidate_id = self._selected_candidate_id
        self._set_busy(True)
        try:
            relocated = self._relocation_workflow(self._active_database_path, manual=True)
        finally:
            self._set_busy(False)
        if relocated:
            self._relocation_refresh = True
            try:
                self.refresh_requested()
                if previous_candidate_id in self._current_candidate_ids:
                    self.select_candidate(previous_candidate_id)
            finally:
                self._relocation_refresh = False

    def refresh_requested(self) -> None:
        if not self._shape_leave_guard():
            return
        if self._shutdown or self._busy:
            return
        if not self._leave_point_session():
            return
        
        if self._active_project is None:
            self._view.show_status_message("Connect to a project before refreshing.")
            return

        previous_image_id = self._selected_image_id
        items: tuple[ImageListItemViewData, ...] | None = None
        self._set_busy(True)

        try:
            try:
                items = map_image_summaries(self._active_project.list_registered_images())
            except ProjectConnectionClosed:
                self._view.show_browsing_error("The active project connection is no longer available.")
                return
            except Exception:
                self._view.show_browsing_error("The registered image list could not be refreshed.")
                return

            self._selected_image_id = None
            self._selected_source_path = None
            self._registered_images = items
            self._view.show_registered_images(items)
            self._clear_selected_content()
        finally:
            self._set_busy(False)

        if items is None:
            return

        available_image_ids = {item.image_id for item in items}
        if (
            previous_image_id is not None
            and previous_image_id in available_image_ids
            and not self._view.select_registered_image(previous_image_id)
        ):
            self._view.show_browsing_error(
                "The refreshed image could not be reselected. Select it again to "
                "reload its result."
            )
            return

        if items:
            self._view.show_status_message(
                f"Refreshed {len(items)} registered image(s)."
            )
        else:
            self._view.show_status_message("No images are registered.")


    def register_image_requested(self, image_path: Path | str | None) -> None:
        if not self._shape_leave_guard():
            return
        if self._shutdown or self._busy or not image_path:
            return

        if self._active_project is None:
            self._view.show_status_message(
                "Connect to a project before registering an image."
            )
            return

        self._set_busy(True)
        registered_image_id: str | None = None
        refreshed = False

        try:
            try:
                registered_image_id = self._active_project.register_image(image_path)
            except DuplicateImageRegistrationError:
                self._view.show_browsing_error(
                    "This image is already registered in the project."
                )
                return
            except UnsupportedImageFormatError:
                self._view.show_browsing_error(
                    "Unsupported image format. Select a PNG, TIF, or TIFF file."
                )
                return
            except (UnreadableImageError, InvalidImagePathError):
                self._view.show_browsing_error(
                    "The selected file could not be read as a valid image. "
                    "It may be corrupt or inaccessible."
                )
                return
            except ImageFileMissingError:
                self._view.show_browsing_error(
                    "The selected file no longer exists."
                )
                return
            except (ImageRegistrationError, ProjectRegistrationFailure):
                self._view.show_browsing_error(
                    "The image could not be registered."
                )
                return
            except Exception:
                logger.exception("Unexpected image-registration failure")
                self._view.show_browsing_error(
                    "The image could not be registered."
                )
                return

            try:
                items = map_image_summaries(
                    self._active_project.list_registered_images()
                )
            except Exception:
                self._view.show_browsing_error(
                    "The image was registered, but the registered-image list "
                    "could not be refreshed. Use Refresh to try again."
                )
                return

            self._selected_image_id = None
            self._selected_source_path = None
            self._registered_images = items
            self._view.show_registered_images(items)
            refreshed = True
        finally:
            self._set_busy(False)

        if not refreshed or registered_image_id is None:
            return

        if not self._view.select_registered_image(registered_image_id):
            self._clear_selected_content()
            self._view.show_browsing_error(
                "The image was registered, but it could not be selected after "
                "refreshing. Use Refresh to try again."
            )
            return

        if self._selected_image_id == registered_image_id:
            self._view.show_status_message("Image registered successfully.")

    def register_folder_requested(self, folder_path: Path | str | None) -> None:
        if not self._shape_leave_guard():
            return
        if self._shutdown or self._busy or not folder_path:
            return
        if self._active_project is None:
            self._view.show_status_message(
                "Connect to a project before registering a folder."
            )
            return

        self._next_folder_registration_request_token += 1
        request = FolderRegistrationRequest(
            request_token=self._next_folder_registration_request_token,
            folder_path=Path(folder_path),
        )
        self._active_folder_registration = _ActiveFolderRegistration(
            request=request,
            project=self._active_project,
            previous_image_id=self._selected_image_id,
        )
        self._set_busy(True)
        self._view.show_status_message("Registering images from folder…")

        accepted = self._folder_registration_executor.submit(
            runner=self._active_project,
            request=request,
            on_success=self._folder_registration_succeeded,
            on_failure=self._folder_registration_failed,
        )
        if accepted:
            return

        self._active_folder_registration = None
        self._set_busy(False)
        self._view.show_browsing_error(
            "Folder registration could not be started. Try again."
        )

    def _folder_registration_succeeded(
        self,
        completion: FolderRegistrationCompletion,
    ) -> None:
        context = self._matching_folder_registration(completion.request_token)
        if context is None:
            return
        self._publish_folder_registration_result(
            context=context,
            result=completion.result,
            failure=None,
        )

    def _folder_registration_failed(
        self,
        failure: FolderRegistrationExecutionFailure,
    ) -> None:
        context = self._matching_folder_registration(failure.request_token)
        if context is None:
            return
        self._publish_folder_registration_result(
            context=context,
            result=failure.partial_result,
            failure=failure,
        )

    def _publish_folder_registration_result(
        self,
        *,
        context: _ActiveFolderRegistration,
        result: RegisterImagesResult,
        failure: FolderRegistrationExecutionFailure | None,
    ) -> None:
        should_refresh = bool(result.registered) or failure is None
        refreshed_items: tuple[ImageListItemViewData, ...] | None = None
        if should_refresh:
            try:
                refreshed_items = map_image_summaries(
                    context.project.list_registered_images()
                )
            except Exception:
                logger.exception(
                    "Registered-image refresh after folder registration failed"
                )

        if refreshed_items is None and should_refresh:
            self._finish_folder_registration(context.request.request_token)
            self._view.show_browsing_error(
                "Folder registration finished, but the registered-image list "
                "could not be refreshed. Use Refresh to try again."
            )
            self._view.show_folder_registration_summary(
                _folder_registration_summary(result, failure)
            )
            return

        target_image_id: str | None = None
        if refreshed_items is not None:
            available_ids = {item.image_id for item in refreshed_items}
            if context.previous_image_id in available_ids:
                target_image_id = context.previous_image_id
            elif context.previous_image_id is None and result.registered:
                first_new_id = result.registered[0].image_id
                if first_new_id in available_ids:
                    target_image_id = first_new_id

            self._registered_images = refreshed_items
            self._selected_image_id = None
            self._selected_source_path = None
            self._view.show_registered_images(refreshed_items)

        self._finish_folder_registration(context.request.request_token)

        if refreshed_items is not None:
            if target_image_id is not None:
                if not self._view.select_registered_image(target_image_id):
                    self._clear_selected_content()
                    self._view.show_browsing_error(
                        "The registered-image list was refreshed, but the "
                        "preferred image could not be selected."
                    )
            else:
                self._clear_selected_content()

        summary = _folder_registration_summary(result, failure)
        self._view.show_folder_registration_summary(summary)
        self._view.show_status_message(_folder_registration_status(result, failure))

    def remove_image_requested(self, image_id: str) -> None:
        if not self._shape_leave_guard():
            return
        if self._shutdown or self._busy:
            return
        if not self._leave_point_session():
            return
        if self._active_project is None:
            self._view.show_status_message(
                "Connect to a project before removing an image."
            )
            return
        if self._selected_image_id is None or image_id != self._selected_image_id:
            self._view.show_status_message(
                "Select the registered image to remove and try again."
            )
            return

        previous_items = self._registered_images
        previous_index = next(
            (
                index
                for index, item in enumerate(previous_items)
                if item.image_id == image_id
            ),
            0,
        )
        outcome: RegisteredImageRemovalOutcome | None = None
        stale_id = False
        refreshed_items: tuple[ImageListItemViewData, ...] | None = None
        refresh_failed = False
        self._set_busy(True)
        try:
            try:
                outcome = self._active_project.remove_registered_image(image_id)
            except RegisteredImageNotFound:
                stale_id = True
            except ProjectImageRemovalFailure:
                self._view.show_browsing_error(
                    "The image could not be removed from the project."
                )
                return
            except Exception:
                logger.exception("Unexpected registered-image removal failure")
                self._view.show_browsing_error(
                    "The image could not be removed from the project."
                )
                return

            self._selected_image_id = None
            self._selected_source_path = None
            self._clear_selected_content()

            try:
                refreshed_items = map_image_summaries(
                    self._active_project.list_registered_images()
                )
            except Exception:
                refresh_failed = True
                refreshed_items = tuple(
                    item for item in previous_items if item.image_id != image_id
                )

            self._registered_images = refreshed_items
            self._view.show_registered_images(refreshed_items)
        finally:
            self._set_busy(False)

        if refreshed_items is None:
            return
        if refresh_failed:
            if stale_id:
                self._view.show_browsing_error(
                    "The image no longer exists, but the registered-image list "
                    "could not be refreshed. Use Refresh to try again."
                )
            else:
                self._view.show_browsing_error(
                    "The image was removed, but the registered-image list could "
                    "not be refreshed. Use Refresh to try again."
                )
            return

        if refreshed_items:
            target_index = min(previous_index, len(refreshed_items) - 1)
            target_image_id = refreshed_items[target_index].image_id
            if (
                not self._view.select_registered_image(target_image_id)
                or self._selected_image_id != target_image_id
            ):
                self._clear_failed_selection()
                self._view.show_browsing_error(
                    "The image was removed, but the next registered image could "
                    "not be selected. Select it again to reload its result."
                )
                return

        if stale_id:
            self._view.show_status_message(
                "The image was already absent; the project list was refreshed."
            )
        elif outcome is not None and outcome.artifact_cleanup_had_issues:
            self._view.show_browsing_error(
                "Image removed from the project, but some generated overlay "
                "files could not be cleaned up."
            )
        else:
            self._view.show_status_message(
                "Image removed from the project. The original source file was "
                "not deleted."
            )

    def remove_all_images_requested(self) -> None:
        if self._shutdown or self._busy or self._active_project is None:
            return
        if not self._registered_images:
            return
        if not self._shape_leave_guard() or not self._leave_point_session():
            return

        self._set_busy(True)
        try:
            try:
                outcome = self._active_project.remove_all_registered_images()
            except ProjectImageRemovalFailure:
                self._view.show_browsing_error(
                    "The registered images could not be removed from the project."
                )
                return
            except Exception:
                logger.exception("Unexpected bulk registered-image removal failure")
                self._view.show_browsing_error(
                    "The registered images could not be removed from the project."
                )
                return

            self._registered_images = ()
            self._selected_image_id = None
            self._selected_source_path = None
            self._clear_selected_content()
            self._view.show_registered_images(())
        finally:
            self._set_busy(False)

        if outcome.artifact_cleanup_had_issues:
            self._view.show_browsing_error(
                "Images removed from the project, but some generated files "
                "could not be cleaned up."
            )
        elif outcome.removed_image_count:
            self._view.show_status_message(
                "All registered images removed from the project. "
                "The original source files were kept."
            )
        else:
            self._view.show_status_message("The project has no registered images.")


    def image_selected(self, image_id: str | None) -> None:
        if image_id != self._selected_image_id and not self._shape_leave_guard():
            if self._selected_image_id:
                self._view.select_registered_image(self._selected_image_id)
            return
        if self._shutdown or self._busy:
            return
        if (self._point_session is not None or self._split_session is not None) and image_id == self._selected_image_id:
            return
        if not self._leave_point_session():
            if self._selected_image_id:
                self._view.select_registered_image(self._selected_image_id)
            return
        if image_id != self._selected_image_id:
            self.dismiss_segmentation_notice()

        if not image_id:
            self._selected_image_id = None
            self._selected_source_path = None
            self._clear_selected_content()
            return
        
        if self._active_project is None:
            self._selected_image_id = None
            self._selected_source_path = None
            self._clear_selected_content()
            self._view.show_status_message("Connect to a project before selecting an image.")
            return

        try:
            details = self._active_project.get_registered_image(image_id)
            selected_image = map_selected_image(details)
        except RegisteredImageNotFound:
            self._clear_failed_selection()
            self._view.show_browsing_error("The selected registered image no longer exists.")
            return
        except ProjectConnectionClosed:
            self._clear_failed_selection()
            self._view.show_browsing_error("The active project connection is no longer available.")
            return
        except Exception:
            self._clear_failed_selection()
            self._view.show_browsing_error("The selected image details could not be loaded.")
            return

        self._selected_image_id = image_id
        self._selected_source_path = selected_image.source_path
        self._clear_current_analysis()
        self._view.show_selected_image(selected_image)
        self._view.show_source_image(selected_image.source_path)

        try:
            result = self._query_latest_completed_result()
        except Exception:
            self._view.show_browsing_error(
                "The persisted segmentation result could not be loaded."
            )
            return

        if result is not None:
            self._display_completed_result(result)

    def restore_sam_exemplar(self, mode: str) -> None:
        if self._active_project is None or self._selected_image_id is None:
            return
        try:
            saved = self._active_project.get_saved_sam_exemplar(self._selected_image_id, SamRoiMode(mode))
        except Exception:
            logger.exception("Could not restore the saved SAM3 exemplar")
            return
        if saved is not None:
            self._view.show_sam_exemplar(saved.box, saved.refinement)

    def refine_drawn_sam_exemplar(self, box: SamExemplarBox, mode: str, revision: int) -> None:
        project, image_id = self._active_project, self._selected_image_id
        executor = self._candidate_executor
        if (self._shutdown or self._busy or self._point_session is not None or self._split_session is not None
                or project is None or image_id is None or executor is None
                or not self._view.matches_sam_exemplar_draft(revision, box)):
            return

        self._candidate_operation_token += 1
        token = self._candidate_operation_token
        self._set_busy(True)

        def finish(received: int, refinement: SamExemplarRefinement | None = None) -> None:
            if self._shutdown or received != self._candidate_operation_token:
                return
            self._set_busy(False)
            if (project is not self._active_project or image_id != self._selected_image_id
                    or not self._view.matches_sam_exemplar_draft(revision, box)):
                return
            if refinement is None:
                self._view.show_status_message("Could not refine the exemplar. Original box kept.")
                return
            self._view.show_sam_exemplar(refinement.refined_box or box, refinement)
            self._view.show_status_message(_EXEMPLAR_REFINEMENT_MESSAGES[refinement.outcome])

        accepted = executor.submit(
            token=token,
            operation=lambda: project.refine_sam_exemplar(image_id, SamRoiMode(mode), box),
            on_success=finish,
            on_failure=lambda received, _error: finish(received),
        )
        if not accepted:
            finish(token)

    def run_segmentation_requested(self) -> None:
        if not self._shape_leave_guard():
            return
        if self._shutdown or self._busy or self._point_session is not None or self._split_session is not None:
            return
        if self._active_project is None:
            self._view.show_status_message(
                "Connect to a project before starting analysis."
            )
            return
        if self._selected_image_id is None:
            self._view.show_status_message(
                "Select an image before starting analysis."
            )
            return

        project = self._active_project
        image_id = self._selected_image_id
        try:
            view_configuration = self._view.read_segmentation_run_configuration()
            sam_server_url = view_configuration.sam_server_url
            if (
                view_configuration.strategy_name == "sam"
                and self._sam_connection_provider is not None
            ):
                sam_server_url = self._sam_connection_provider.connected_url
                if sam_server_url is None:
                    self._show_segmentation_notice("Connect SAM before starting SAM analysis. Check the server address and model readiness in SAM Connection.",
                        title="Segmentation not started", severity="warning", action="connect")
                    self._sam_connection_provider.request_connection()
                    self._view.show_status_message(
                        "Connect SAM before starting SAM analysis."
                    )
                    return
            configuration = SegmentationRunConfiguration(
                strategy=view_configuration.strategy_name,
                sam_server_url=sam_server_url,
                min_confidence=view_configuration.min_confidence,
                min_area_px=view_configuration.min_area_px,
                max_area_px=view_configuration.max_area_px,
                nms_enabled=view_configuration.nms_enabled,
                nms_iou_threshold=view_configuration.nms_iou_threshold,
                write_visualization=view_configuration.write_visualization,
                sam_roi_mode=view_configuration.sam_roi_mode,
                sam_points_per_side=view_configuration.sam_points_per_side,
                sam_exemplar_box=view_configuration.sam_exemplar_box,
                sam_exemplar_refinement=view_configuration.sam_exemplar_refinement,
            )
        except InvalidSegmentationConfigurationError as error:
            self._view.show_browsing_error(str(error))
            self._show_segmentation_notice(str(error), title="Segmentation not started", action="run")
            return

        if self._has_displayed_completed_result():
            current = self._query_segmentation_result(self._current_segmentation_job_id, image_id)
            if current is None:
                self._view.show_browsing_error("Refresh the current result before running segmentation again.")
                return
            point_count = sum(c.source in ("sam_points", "sam_box") for c in current.candidates)
            if not self._view.confirm_segmentation_rerun(point_count):
                return

        self._next_segmentation_request_token += 1
        request = SegmentationRunRequest(
            request_token=self._next_segmentation_request_token,
            image_id=image_id,
            configuration=configuration,
        )
        self._active_segmentation = _ActiveSegmentation(
            request=request,
            project=project,
        )
        self.dismiss_segmentation_notice()
        self._set_busy(True)
        self._set_analysis_state(AnalysisState.ANALYZING)

        accepted = self._segmentation_executor.submit(
            runner=project,
            request=request,
            on_success=self._segmentation_completed,
            on_failure=self._segmentation_failed,
        )
        if accepted:
            return

        self._active_segmentation = None
        self._recover_after_failed_run("The image could not be analyzed.")
        self._set_busy(False)

    def _segmentation_completed(
        self, completion: SegmentationRunCompletion
    ) -> None:
        context = self._matching_segmentation_context(completion.request_token)
        if context is None:
            return

        try:
            if (
                self._active_project is not context.project
                or self._selected_image_id != context.request.image_id
                or completion.image_id != context.request.image_id
            ):
                logger.error(
                    "Background segmentation completion context did not match "
                    "the active project and image"
                )
                return

            if completion.status == "failed":
                if (
                    self._sam_connection_provider is not None
                    and context.request.configuration.strategy.value == "sam"
                    and _is_sam_connection_failure(completion.failure_reason)
                ):
                    self._sam_connection_provider.mark_failed(
                        _segmentation_failure_message(completion.failure_reason)
                    )
                self._recover_after_failed_run(
                    completion.error_message or _segmentation_failure_message(completion.failure_reason),
                    details=f"Request: {completion.request_token}\nJob: {completion.job_id}\nReason: {completion.failure_reason.value if completion.failure_reason else 'unknown'}",
                    action="connect" if _is_sam_connection_failure(completion.failure_reason) else
                           "run" if completion.failure_reason in {SegmentationFailureReason.ROI_DETECTION_FAILED, SegmentationFailureReason.PREPROCESSING_FAILED} else "",
                )
                return

            persisted_result = self._query_segmentation_result(
                completion.job_id,
                completion.image_id,
            )
            if (
                persisted_result is not None
                and persisted_result.job.status.value
                != completion.status
            ):
                logger.error(
                    "Persisted segmentation result status did not match run result"
                )
                persisted_result = None

            if persisted_result is None:
                self._show_partial_success()
                return

            self._display_completed_result(persisted_result)
            self.dismiss_segmentation_notice()
            self._view.show_status_message(
                _segmentation_success_message(persisted_result.job.strategy_name)
            )
        finally:
            self._finish_segmentation(completion.request_token)

    def _segmentation_failed(
        self, failure: SegmentationExecutionFailure
    ) -> None:
        context = self._matching_segmentation_context(failure.request_token)
        if context is None:
            return

        try:
            if (
                self._active_project is not context.project
                or self._selected_image_id != context.request.image_id
                or failure.image_id != context.request.image_id
            ):
                logger.error(
                    "Background segmentation failure context did not match "
                    "the active project and image"
                )
                return

            if (
                failure.reason
                is SegmentationExecutionFailureReason.REGISTERED_IMAGE_NOT_FOUND
            ):
                self._clear_failed_selection()
                self._view.show_browsing_error(
                    "The selected registered image no longer exists."
                )
                self._show_segmentation_notice("The selected registered image no longer exists. Refresh the image list.", details=failure.reason.value)
                return

            self._recover_after_failed_run("The image could not be analyzed.", details=failure.details)
        finally:
            self._finish_segmentation(failure.request_token)

    def _run_candidate_operation(self, operation: Callable[[], object],
                                 completed: Callable[[object], None],
                                 on_error: Callable[[], None] | None = None, *,
                                 report_failure: bool = True) -> None:
        if self._candidate_executor is None or self._candidate_executor.is_active:
            return
        self._candidate_operation_token += 1
        token = self._candidate_operation_token
        project = self._active_project
        identity = (self._selected_image_id, self._current_segmentation_job_id)
        self.dismiss_segmentation_notice()
        self._set_busy(True)

        def succeeded(received: int, value: object) -> None:
            if self._shutdown or received != self._candidate_operation_token:
                return
            self._set_busy(False)
            if project is not self._active_project or identity != (self._selected_image_id, self._current_segmentation_job_id):
                return
            self.dismiss_segmentation_notice()
            completed(value)

        def failed(received: int, error: Exception) -> None:
            if self._shutdown or received != self._candidate_operation_token:
                return
            self._set_busy(False)
            if project is not self._active_project or identity != (self._selected_image_id, self._current_segmentation_job_id):
                return
            if on_error is not None:
                on_error()
            if not report_failure:
                return
            self._view.show_browsing_error("Candidate operation failed; reload the result before retrying.")
            self._show_segmentation_notice("The candidate operation could not be completed. Reload the result to check what was saved before trying again.",
                title="Candidate operation failed", details=f"Exception type: {type(error).__name__}")

        if not self._candidate_executor.submit(token=token, operation=operation,
                                               on_success=succeeded, on_failure=failed):
            self._set_busy(False)
            if on_error is not None:
                on_error()
            if not report_failure:
                return
            self._view.show_browsing_error("Candidate operation could not be started.")
            self._show_segmentation_notice("The candidate operation could not be started. Wait for current work to finish and try again.", title="Candidate operation not started")

    def _show_point_session(self) -> None:
        session = self._point_session
        if session is None:
            self._view.show_point_session(active=False)
            return
        self._view.show_point_session(
            active=True, points=session.points, prediction=session.prediction,
            selected_index=session.selected_index, geometry=session.prepared.geometry if session.prepared else None,
            busy=self._candidate_executor.is_active, roi_mode=session.roi_mode.value, saving=session.saving,
            refining=session.refining, box_mode=session.box_mode, box=session.box,
        )

    def _leave_point_session(self) -> bool:
        if self._split_session is not None:
            if self._split_session.saving:
                return False
            self.cancel_split_requested()
            return True
        if self._point_session is None:
            return True
        if self._point_session.saving:
            return False
        if (self._point_session.points or self._point_session.box) and not self._view.confirm_discard_point_draft():
            return False
        self.cancel_points_requested()
        return True

    def add_points_requested(self) -> None:
        if self._shutdown or self._busy or self._point_session or self._split_session or not self._has_displayed_completed_result():
            return
        provider = self._sam_connection_provider
        if provider is None or not provider.connected_url or not (
            provider.point_prompts_available or provider.box_corrections_available
        ):
            self._view.show_browsing_error("Connect to a SAM server supporting corrections.")
            self._show_segmentation_notice("Connect to a SAM server supporting corrections.",
                title="SAM point preview not started", severity="warning", action="connect")
            return
        result = self._current_segmentation_result
        mode = result.settings.get("preprocessing", {}).get("roi_mode", "automatic")
        try:
            roi_mode = SamRoiMode(mode)
        except ValueError:
            roi_mode = SamRoiMode.AUTOMATIC
        self._point_session = _PointSession(self._selected_image_id, result.job.job_id, provider.connected_url, roi_mode,
                                           box_mode=provider.box_corrections_available)
        self._start_point_work(prepare=True)

    def refine_points_requested(self) -> None:
        if (self._point_session is not None and not self._point_session.box_mode
                and not self._busy and not self._point_session.saving):
            self._point_session.refining = True
            self._show_point_session()

    def split_candidate_requested(self) -> None:
        if (self._shutdown or self._busy or self._point_session or self._split_session
                or not self._has_displayed_completed_result() or self._selected_candidate_id is None):
            return
        provider = self._sam_connection_provider
        if provider is None or not provider.connected_url or not (
            provider.point_prompts_available or provider.box_corrections_available
        ):
            self._view.show_status_message("Split unavailable; connect to a SAM server supporting corrections.")
            return
        if self._candidate_executor is None or self._candidate_executor.is_active:
            self._view.show_status_message("Split could not start. Original candidate unchanged.")
            return
        result = self._current_segmentation_result
        selected = next((candidate for candidate in result.candidates
                         if candidate.candidate_id == self._selected_candidate_id), None)
        if selected is None:
            return
        candidates = result.candidates
        preprocessing = result.settings.get("preprocessing")
        mode = preprocessing.get("roi_mode") if isinstance(preprocessing, dict) else None
        try:
            roi_mode = SamRoiMode(mode)
        except ValueError:
            roi_mode = SamRoiMode.AUTOMATIC
        filtering = result.settings.get("filtering")
        minimum_area = filtering.get("min_area_px") if isinstance(filtering, dict) else None
        if type(minimum_area) not in (int, float) or not 0 <= minimum_area < float("inf"):
            minimum_area = None
        self._split_session = _SplitSession(
            self._selected_image_id,
            result.job.job_id,
            selected,
            candidate_collection_fingerprint(candidates),
            provider.connected_url,
            roi_mode,
            minimum_area,
            box_mode=provider.box_corrections_available,
        )
        self._start_split_work(prepare=True)

    def _show_split_progress(self) -> None:
        session = self._split_session
        self._view.show_split_progress(
            active=session is not None,
            saving=session.saving if session else False,
            geometry=session.prepared.geometry if session and session.prepared else None,
            anchors=session.anchors if session else (),
            box_mode=session.box_mode if session else False,
            boxes=session.boxes if session else (),
        )

    def _finish_split_failure(self, message: str) -> None:
        self._split_session = None
        self._show_split_progress()
        self._view.show_status_message(message)

    def _start_split_work(self, *, prepare: bool = False) -> None:
        session = self._split_session
        executor = self._candidate_executor
        if self._shutdown or session is None or executor is None or executor.is_active or session.saving:
            return
        project = self._active_project
        identity = (session.image_id, session.job_id)
        self._candidate_operation_token += 1
        token = self._candidate_operation_token
        self.dismiss_segmentation_notice()
        self._set_busy(True)
        self._show_split_progress()
        if prepare:
            operation = lambda: project.prepare_point_input(
                session.image_id, session.job_id, session.roi_mode)
        elif session.box_mode:
            first, second = session.boxes
            operation = lambda: project.predict_box_split(
                session.job_id, session.parent, session.prepared, (first, second),
                session.server_url, minimum_area_px=session.minimum_area_px,
                cancelled=session.cancel_event.is_set)
        else:
            first, second = session.anchors
            operation = lambda: project.predict_split(
                session.job_id, session.parent, session.prepared, (first, second),
                session.server_url, minimum_area_px=session.minimum_area_px,
                cancelled=session.cancel_event.is_set)

        def finished(received: int, value=None, error: Exception | None = None) -> None:
            if self._shutdown or received != self._candidate_operation_token:
                return
            self._set_busy(False)
            if (self._split_session is not session or project is not self._active_project
                    or identity != (self._selected_image_id, self._current_segmentation_job_id)
                    or session.cancel_event.is_set()):
                return
            if error is not None:
                if isinstance(error, SplitPredictionFailure):
                    error = error.error
                if isinstance(error, SamPointUnsupportedError):
                    self._sam_connection_provider.disable_point_prompts()
                if prepare:
                    message = "Could not prepare the scan for splitting."
                elif isinstance(error, SamGatewayError):
                    message = "SAM split failed. Check SAM Connection."
                else:
                    message = "No usable split found."
                self._finish_split_failure(
                    f"{message} Original candidate unchanged.")
                return
            if prepare:
                session.prepared = value
                self._show_split_progress()
                return
            if session.box_mode and (not self._sam_connection_provider.box_corrections_available
                                     or self._sam_connection_provider.connected_url != session.server_url):
                self._finish_split_failure("SAM connection changed. Original candidate unchanged.")
                return
            if not value.validation.valid:
                self._finish_split_failure("No usable split found. Original candidate unchanged.")
                return
            self._save_split(session, value)

        if not executor.submit(token=token, operation=operation, on_success=finished,
                               on_failure=lambda received, error: finished(received, error=error)):
            self._set_busy(False)
            self._finish_split_failure("Split could not start. Original candidate unchanged.")

    def _split_point_requested(self, point: tuple[float, float]) -> None:
        session = self._split_session
        if self._shutdown or self._busy or session is None or session.box_mode or session.prepared is None or len(session.anchors) >= 2:
            return
        geometry = session.prepared.geometry
        if not geometry.contains_original_point(point):
            self._view.show_status_message("Choose the next DNAO inside the marked scan region.")
            return
        if not session.anchors:
            session.anchors = (point,)
            self._show_split_progress()
            return
        anchors = (session.anchors[0], point)
        try:
            validate_manual_split_anchors(geometry, anchors)
        except ValueError as error:
            self._view.show_status_message(str(error))
            return
        provider = self._sam_connection_provider
        if not provider.point_prompts_available or provider.connected_url != session.server_url:
            self._finish_split_failure("SAM connection changed. Original candidate unchanged.")
            return
        session.anchors = anchors
        self._start_split_work()

    def cancel_split_requested(self) -> None:
        session = self._split_session
        if session is None or session.saving:
            return
        session.cancel_event.set()
        self._split_session = None
        self.dismiss_segmentation_notice()
        self._show_split_progress()
        self._view.show_status_message("Split cancelled; original candidate unchanged.")

    def _save_split(self, session: _SplitSession, prediction: SplitCandidatePrediction) -> None:
        if (self._shutdown or self._busy or self._split_session is not session
                or session.cancel_event.is_set() or session.saving or not prediction.validation.valid):
            return
        project = self._active_project
        session.saving = True
        if self._alignment_cancel is not None:
            self._alignment_cancel()
        self._show_split_progress()

        def failed() -> None:
            self._finish_split_failure("Split could not be saved; original candidate unchanged.")

        def completed(_value: object) -> None:
            result = self._query_segmentation_result(session.job_id, session.image_id)
            self._split_session = None
            self._show_split_progress()
            if result is None:
                self._view.show_browsing_error("Split saved; refresh required to display the current collection.")
                return
            self._display_completed_result(result)
            self._apply_candidate_selection(prediction.children[0].candidate_id)
            self._view.show_status_message("DNAO split into 2 candidates")

        self._run_candidate_operation(
            lambda: project.accept_split(session.image_id, session.job_id, prediction,
                                         session.expected_collection_fingerprint),
            completed, failed, report_failure=False,
        )

    def point_roi_changed(self, mode: str) -> None:
        session = self._point_session
        if session is None or session.box_mode or self._busy or session.saving:
            return
        if self._current_segmentation_result and "sam_exemplar" in self._current_segmentation_result.settings:
            return
        if session.points and not self._view.confirm_discard_point_draft():
            self._show_point_session()
            return
        session.roi_mode = SamRoiMode(mode)
        session.prepared = None
        session.points = ()
        session.prediction = None
        session.selected_index = None
        session.generation += 1
        self._start_point_work(prepare=True)

    def prompt_point_requested(self, x: float, y: float, label: int) -> None:
        if self._split_session is not None:
            self._split_point_requested((x, y))
            return
        session = self._point_session
        if self._shutdown or session is None or session.box_mode or session.prepared is None or session.saving:
            return
        if not session.prepared.geometry.contains_original_point((x, y)):
            self._view.show_status_message("Place prompts inside the marked scan region.")
            return
        if not session.refining and not session.points:
            label = 1
        session.points += (SamPromptPoint(x, y, label),)
        self._prompts_changed()

    def correction_box_requested(self, box: SamExemplarBox) -> None:
        session = self._split_session or self._point_session
        if self._shutdown or self._busy or session is None or not session.box_mode or session.prepared is None or session.saving:
            return
        try:
            session.prepared.geometry.map_exemplar_to_prepared(box)
        except ValueError as error:
            if self._split_session is not None:
                self._show_split_progress()
            else:
                self._show_point_session()
            self._view.show_status_message(str(error))
            return
        provider = self._sam_connection_provider
        if not provider.box_corrections_available or provider.connected_url != session.server_url:
            if self._split_session is not None:
                self._finish_split_failure("SAM connection changed. Original candidate unchanged.")
            else:
                self.cancel_points_requested()
                self._view.show_status_message("SAM connection changed. Start a new correction.")
            return
        if self._split_session is not None:
            if len(session.boxes) >= 2:
                return
            if box in session.boxes:
                self._show_split_progress()
                self._view.show_status_message("Draw a different box around the second DNAO.")
                return
            session.boxes += (box,)
            if len(session.boxes) == 2:
                self._start_split_work()
            else:
                self._show_split_progress()
        else:
            session.box = box
            self._prompts_changed()

    def remove_prompt_requested(self, index: int) -> None:
        session = self._point_session
        if session is None or session.saving or not session.points:
            return
        if index == -1:
            index = len(session.points) - 1
        if 0 <= index < len(session.points):
            session.points = session.points[:index] + session.points[index + 1:]
            self._prompts_changed()

    def clear_prompts_requested(self) -> None:
        if self._point_session is not None and not self._point_session.saving:
            self._point_session.points = ()
            self._point_session.box = None
            self._prompts_changed()

    def _prompts_changed(self) -> None:
        session = self._point_session
        session.generation += 1
        session.prediction = None
        session.selected_index = None
        self._show_point_session()
        if not self._candidate_executor.is_active:
            self._start_point_work()

    def retry_points_requested(self) -> None:
        if self._point_session is not None and not self._busy and not self._point_session.saving:
            self._point_session.prediction = None
            self._point_session.selected_index = None
            self._start_point_work(prepare=self._point_session.prepared is None)

    def cancel_points_requested(self) -> None:
        if self._point_session is not None and self._point_session.saving:
            return
        box_mode = self._point_session is not None and self._point_session.box_mode
        self._point_session = None
        self.dismiss_segmentation_notice()
        self._show_point_session()
        self._view.show_status_message("Box correction cancelled; saved candidates retained." if box_mode else
                                       "Point preview cancelled; saved candidates retained.")

    def proposal_selected(self, index: int) -> None:
        session = self._point_session
        if session is not None and session.prediction is not None and not self._busy:
            if 0 <= index < len(session.prediction.candidates):
                session.selected_index = index
                self._show_point_session()

    def _start_point_work(self, *, prepare: bool = False) -> None:
        session = self._point_session
        executor = self._candidate_executor
        if self._shutdown or session is None or executor is None or executor.is_active:
            return
        has_prompt = session.box is not None if session.box_mode else any(p.label for p in session.points)
        if not prepare and (session.prepared is None or not has_prompt):
            self._show_point_session()
            if session.points:
                self._view.show_status_message("Add at least one positive point to predict a mask.")
            return
        provider = self._sam_connection_provider
        if not prepare and session.box_mode and (not provider.box_corrections_available or provider.connected_url != session.server_url):
            self.cancel_points_requested()
            self._view.show_status_message("SAM connection changed. Start a new correction.")
            return
        if not prepare and not session.box_mode and (not provider.point_prompts_available or not provider.connected_url):
            self._view.show_browsing_error("Reconnect to a SAM server supporting point prompts.")
            self._show_segmentation_notice("Reconnect to a SAM server supporting point prompts.",
                title="SAM point preview not started", severity="warning", action="connect")
            return
        if not prepare and not session.box_mode:
            session.server_url = self._sam_connection_provider.connected_url
        project = self._active_project
        generation = session.generation
        points = session.points
        box = session.box
        self._candidate_operation_token += 1
        token = self._candidate_operation_token
        self.dismiss_segmentation_notice()
        self._set_busy(True)

        def finished(received: int, value: object = None, error: Exception | None = None) -> None:
            if self._shutdown or received != self._candidate_operation_token:
                return
            self._set_busy(False)
            if self._point_session is not session or project is not self._active_project:
                return
            if generation != session.generation:
                self._start_point_work()
                return
            if session.box_mode and (not provider.box_corrections_available or provider.connected_url != session.server_url):
                self.cancel_points_requested()
                self._view.show_status_message("SAM connection changed. Start a new correction.")
                return
            if error is not None:
                if isinstance(error, SamPointUnsupportedError):
                    self._sam_connection_provider.disable_point_prompts()
                self._show_point_session()
                if session.box_mode:
                    self._view.show_browsing_error(f"SAM3 box correction failed: {error}")
                    self._show_segmentation_notice("Draw another box or check SAM Connection.",
                        title="SAM3 box correction failed", action="points")
                    return
                self._view.show_browsing_error(f"SAM point operation failed: {error}")
                message = ("The SAM2 server did not respond in time. Check the server; processing may still be running."
                           if isinstance(error, SamServerTimeoutError) else
                           "The SAM2 server could not be reached. Check SAM Connection." if isinstance(error, SamServerUnavailableError) else
                           "The point preview could not be prepared. Check the image, scan region and SAM connection.")
                self._show_segmentation_notice(message, title="SAM point preview failed", details=f"Exception type: {type(error).__name__}",
                    action="connect" if isinstance(error, (SamServerTimeoutError, SamServerUnavailableError, SamPointUnsupportedError)) else "points")
                return
            self.dismiss_segmentation_notice()
            if prepare:
                session.prepared = value
            else:
                session.prediction = value
                session.selected_index = value.default_index
            self._show_point_session()

            if not prepare:
                if not value.candidates:
                    self._view.show_status_message(" ".join(value.warnings) if session.box_mode else
                                                   "No valid proposal. Refine the points or retry.")
                elif value.warnings:
                    self._view.show_status_message(" ".join(value.warnings))

            if session.selected_index is not None:
                self.accept_points_requested()

        if prepare:
            operation = lambda: project.prepare_point_input(session.image_id, session.job_id, session.roi_mode)
        elif session.box_mode:
            operation = lambda: project.predict_box(session.job_id, session.prepared, box, session.server_url)
        else:
            operation = lambda: project.predict_points(session.job_id, session.prepared, points, session.server_url)
        if not executor.submit(token=token, operation=operation, on_success=finished,
                               on_failure=lambda received, error: finished(received, error=error)):
            self._set_busy(False)
            self._view.show_browsing_error("Point prediction could not be started.")
            self._show_segmentation_notice("Point prediction could not be started. Wait for current work and try again.",
                title="SAM point preview not started", action="points")
        self._show_point_session()

    def accept_points_requested(self) -> None:
        session = self._point_session
        if self._shutdown or self._busy or session is None or session.saving:
            return
        if session.prediction is None or session.selected_index is None:
            return
        candidate = session.prediction.candidates[session.selected_index]
        if not self._view.confirm_candidate_overlap(candidate.contour_points):
            return
        project = self._active_project
        prediction, index = session.prediction, session.selected_index
        if self._alignment_cancel is not None:
            self._alignment_cancel()
        session.saving = True
        self._show_point_session()

        def failed() -> None:
            session.saving = False
            self._show_point_session()

        def completed(_value: object) -> None:
            session.saving = False
            result = self._query_segmentation_result(session.job_id, session.image_id)
            session.points = ()
            session.box = None
            session.prediction = None
            session.selected_index = None
            session.generation += 1
            if result is not None:
                self._display_completed_result(result)
                self._apply_candidate_selection(candidate.candidate_id)
                self._view.show_status_message("Box-prompt candidate added." if session.box_mode else "Point-prompt candidate added.")
            else:
                self._view.show_browsing_error("Candidate saved; refresh required to display the current collection.")
            self._show_point_session()

        self._run_candidate_operation(lambda: project.add_candidate(session.image_id, prediction, index), completed, failed)

    def remove_candidate_requested(self) -> None:
        if self._shutdown or self._busy or self._point_session is not None or self._split_session is not None or not self._has_displayed_completed_result():
            return
        candidate_id = self._selected_candidate_id

        # if candidate_id is None or not self._view.confirm_remove_candidate(candidate_id):
        #     return

        if candidate_id is None:
            return

        project = self._active_project
        image_id, job_id = self._selected_image_id, self._current_segmentation_job_id
        if self._alignment_cancel is not None:
            self._alignment_cancel()
        index = self._selected_candidate_index() or 0

        def completed(_value: object) -> None:
            result = self._query_segmentation_result(job_id, image_id)
            if result is None:
                self._view.show_browsing_error("Candidate removed; refresh required to display the current collection.")
                return
            self._display_completed_result(result)
            if self._current_candidate_ids:
                self._apply_candidate_selection(self._current_candidate_ids[min(index, len(self._current_candidate_ids) - 1)])
            self._view.show_status_message("Candidate permanently removed.")

        self._run_candidate_operation(lambda: project.remove_candidate(image_id, job_id, candidate_id), completed)

    def save_overlay_image_requested(self) -> None:
        if self._shutdown or self._busy:
            return

        if self._candidate_executor is not None and self._has_displayed_completed_result():
            destination = self._overlay_image_exporter.choose_destination(self._suggested_overlay_destination())
            if destination is not None:
                project = self._active_project
                image_id, job_id = self._selected_image_id, self._current_segmentation_job_id
                self._run_candidate_operation(
                    lambda: project.export_overlay(image_id, job_id, destination),
                    lambda output: self._view.show_status_message(f"Overlay image saved to {output}."),
                )
            return

        result = self._current_segmentation_result
        visualization_path = (
            result.job.visualization_path
            if self._has_displayed_completed_result() and result is not None
            else None
        )
        if visualization_path is None:
            self._view.set_save_overlay_available(False)
            self._view.show_status_message(
                "No generated overlay image is available for the current result."
            )
            return

        if not self._visualization_is_readable(visualization_path):
            self._show_visualization_unavailable()
            return

        try:
            save_result = self._overlay_image_exporter.save_copy(
                visualization_path,
                self._suggested_overlay_destination(),
            )
        except Exception:
            logger.exception("Unexpected overlay-image export failure")
            self._view.show_browsing_error(
                "The overlay image could not be saved. "
                "The segmentation result was not changed."
            )
            return

        if save_result.outcome is OverlayImageSaveOutcome.CANCELLED:
            return
        if save_result.outcome is OverlayImageSaveOutcome.SOURCE_UNAVAILABLE:
            self._show_visualization_unavailable()
            return
        if save_result.outcome is OverlayImageSaveOutcome.FAILED:
            self._view.show_browsing_error(
                "The overlay image could not be saved. "
                "The segmentation result was not changed."
            )
            return

        if save_result.destination is None:
            logger.error("Overlay-image exporter reported success without a destination")
            self._view.show_browsing_error(
                "The overlay image could not be saved. "
                "The segmentation result was not changed."
            )
            return

        self._view.show_status_message(
            f"Overlay image saved to {save_result.destination}."
        )

    def _show_visualization_unavailable(self) -> None:
        self._view.set_save_overlay_available(False)
        self._view.show_browsing_error(
            "The generated overlay image is no longer available. "
            "The segmentation result remains available."
        )

    def _suggested_overlay_destination(self) -> str:
        if self._selected_source_path is None:
            return "segmentation_overlay.png"

        source_path = Path(self._selected_source_path)
        source_stem = source_path.stem or "segmentation"
        return str(
            source_path.with_name(f"{source_stem}_segmentation_overlay.png")
        )

    def _visualization_is_readable(self, visualization_path: str) -> bool:
        try:
            return self._overlay_image_exporter.is_readable(visualization_path)
        except Exception:
            logger.exception("Overlay-image availability check failed")
            return False

    def overlay_visibility_changed(self, is_visible: bool) -> None:
        if self._shutdown or self._busy:
            return
        if self._analysis_state is not AnalysisState.READY:
            self._view.set_overlay_visible(False)
            return
        self._view.set_overlay_visible(is_visible)

    def select_candidate(self, candidate_id: str) -> None:
        if self._shutdown or self._busy or self._point_session is not None or self._split_session is not None:
            return
        if (
            candidate_id not in self._current_candidate_ids
            or candidate_id == self._selected_candidate_id
        ):
            return
        self._apply_candidate_selection(candidate_id)

    def select_previous_candidate(self) -> None:
        if self._shutdown or self._busy:
            return
        selected_index = self._selected_candidate_index()
        if selected_index is not None and selected_index > 0:
            self.select_candidate(self._current_candidate_ids[selected_index - 1])

    def select_next_candidate(self) -> None:
        if self._shutdown or self._busy:
            return
        selected_index = self._selected_candidate_index()
        if (
            selected_index is not None
            and selected_index < len(self._current_candidate_ids) - 1
        ):
            self.select_candidate(self._current_candidate_ids[selected_index + 1])


    def shutdown(self) -> None:
        if self._split_session is not None:
            self._split_session.cancel_event.set()
        if self._shutdown:
            return

        self._shutdown = True
        self._point_session = None
        self._split_session = None
        project = self._active_project
        self._active_project = None
        self._active_database_path = None
        self._registered_images = ()
        self._selected_image_id = None
        self._selected_source_path = None
        self._current_segmentation_job_id = None
        self._current_segmentation_result = None
        self._current_candidate_ids = ()
        self._selected_candidate_id = None
        self._analysis_state = AnalysisState.NOT_ANALYZED
        self._busy = False
        self._active_segmentation = None
        self._active_folder_registration = None

        if project is not None:
            try:
                project.close()
            except Exception:
                pass


    def _set_busy(self, is_busy: bool) -> None:
        self._busy = is_busy
        self._view.set_browsing_busy(is_busy)

    def _matching_segmentation_context(
        self, request_token: int
    ) -> _ActiveSegmentation | None:
        if self._shutdown or self._active_segmentation is None:
            return None
        if self._active_segmentation.request.request_token != request_token:
            return None
        return self._active_segmentation

    def _matching_folder_registration(
        self,
        request_token: int,
    ) -> _ActiveFolderRegistration | None:
        context = self._active_folder_registration
        if (
            self._shutdown
            or context is None
            or context.request.request_token != request_token
            or context.project is not self._active_project
        ):
            return None
        return context

    def _finish_folder_registration(self, request_token: int) -> None:
        context = self._active_folder_registration
        if context is None or context.request.request_token != request_token:
            return
        self._active_folder_registration = None
        self._set_busy(False)

    def _finish_segmentation(self, request_token: int) -> None:
        if (
            self._active_segmentation is None
            or self._active_segmentation.request.request_token != request_token
        ):
            return
        self._active_segmentation = None
        self._set_busy(False)


    def _clear_selected_content(self) -> None:
        self.dismiss_segmentation_notice()
        self._view.clear_image_selection()
        self._view.clear_selected_image()
        self._view.clear_image_display()
        self._clear_current_analysis()


    def _clear_failed_selection(self) -> None:
        self._selected_image_id = None
        self._selected_source_path = None
        self._clear_selected_content()

    def _clear_current_analysis(self) -> None:
        self._current_segmentation_job_id = None
        self._current_segmentation_result = None
        self._current_candidate_ids = ()
        self._selected_candidate_id = None
        self._notify_alignment_context()
        self._view.clear_current_segmentation_result()
        self._view.set_overlay_available(False)
        self._view.set_overlay_visible(False)
        self._view.set_save_overlay_available(False)
        self._set_analysis_state(AnalysisState.NOT_ANALYZED)

    def _set_analysis_state(self, state: AnalysisState) -> None:
        self._analysis_state = state
        self._view.set_analysis_state(state)

    def _query_segmentation_result(
        self,
        job_id: str,
        image_id: str,
    ) -> SegmentationResultDetails | None:
        if self._active_project is None:
            return None
        try:
            result = self._active_project.get_segmentation_result(job_id)
        except (ProjectSegmentationQueryFailure, ProjectConnectionClosed):
            logger.exception("Persisted segmentation result query failed")
            return None
        except Exception:
            logger.exception("Unexpected segmentation result query failure")
            return None

        if (
            result.job.job_id != job_id
            or result.job.image_id != image_id
        ):
            logger.error("Persisted segmentation result identity mismatch")
            return None
        return result

    def _query_latest_completed_result(
        self,
    ) -> SegmentationResultDetails | None:
        if self._active_project is None or self._selected_image_id is None:
            return None

        try:
            result = self._active_project.get_latest_completed_segmentation_result(
                self._selected_image_id
            )
        except (ProjectSegmentationQueryFailure, ProjectConnectionClosed):
            logger.exception("Preferred persisted segmentation result query failed")
            raise
        except Exception:
            logger.exception(
                "Unexpected preferred persisted segmentation result query failure"
            )
            raise

        if result is None:
            return None
        if (
            result.job.image_id != self._selected_image_id
            or result.job.status.value != "completed"
        ):
            logger.error("Preferred persisted segmentation result identity mismatch")
            raise ProjectSegmentationQueryFailure(
                "Preferred persisted segmentation result did not match the selected image"
            )
        return result

    def _display_completed_result(
        self, result: SegmentationResultDetails
    ) -> None:
        self._publish_current_result(result)
        self._set_analysis_state(AnalysisState.READY)
        self._show_current_candidates()

    def _publish_current_result(
        self, result: SegmentationResultDetails
    ) -> None:
        result_view_data = map_segmentation_result(result)
        candidate_ids = tuple(
            candidate.candidate_id for candidate in result_view_data.candidates
        )
        preferred_candidate_id = (
            self._selected_candidate_id
            if self._current_segmentation_job_id == result.job.job_id
            and self._selected_candidate_id in candidate_ids
            else candidate_ids[0] if candidate_ids else None
        )

        self._current_segmentation_job_id = result.job.job_id
        self._current_segmentation_result = result
        self._current_candidate_ids = candidate_ids
        self._selected_candidate_id = None
        self._view.show_current_segmentation_result(result_view_data)
        self._notify_alignment_context()
        self._apply_candidate_selection(preferred_candidate_id)
        visualization_path = result.job.visualization_path
        self._view.set_save_overlay_available(
            (visualization_path is not None and self._visualization_is_readable(visualization_path))
            or (self._candidate_executor is not None and self._selected_source_path is not None
                and self._visualization_is_readable(self._selected_source_path))
        )

    def _apply_candidate_selection(self, candidate_id: str | None) -> bool:
        if (
            candidate_id is not None
            and candidate_id not in self._current_candidate_ids
        ):
            return False
        if not self._view.select_candidate(candidate_id):
            return False
        self._selected_candidate_id = candidate_id
        if self._alignment_selection_observer is not None:
            self._alignment_selection_observer(candidate_id)
        if self._protein_selection_observer is not None:
            self._protein_selection_observer(candidate_id)
        return True

    def _selected_candidate_index(self) -> int | None:
        if self._selected_candidate_id is None:
            return None
        try:
            return self._current_candidate_ids.index(self._selected_candidate_id)
        except ValueError:
            return None

    def _show_current_candidates(self) -> None:
        result = self._current_segmentation_result
        if result is None or not result.candidates:
            self._view.set_overlay_available(False)
            self._view.set_overlay_visible(False)
            return

        self._view.set_overlay_available(True)
        self._view.set_overlay_visible(True)

    def _restore_source_image(self) -> None:
        if self._selected_source_path is not None:
            self._view.show_source_image(self._selected_source_path)

    def _show_partial_success(self) -> None:
        self._show_segmentation_notice("Segmentation completed, but the new result could not be displayed. Reload to inspect the saved result.",
            title="Segmentation result needs reloading", severity="warning")
        if self._has_displayed_completed_result():
            self._set_analysis_state(AnalysisState.READY)
            self._show_current_candidates()
            self._view.show_browsing_error(
                "Analysis completed, but the new result could not be displayed. "
                "The previous completed result remains displayed."
            )
            return

        self._set_analysis_state(AnalysisState.READY)
        self._view.set_overlay_available(False)
        self._view.set_overlay_visible(False)
        self._restore_source_image()
        self._view.show_browsing_error(
            "Analysis completed, but the result could not be displayed."
        )

    def _recover_after_failed_run(self, message: str, *, details="", action="") -> None:
        try:
            preferred_result = self._query_latest_completed_result()
        except Exception:
            preferred_result = None

        if preferred_result is not None:
            self._display_completed_result(preferred_result)

        if self._has_displayed_completed_result():
            self._set_analysis_state(AnalysisState.READY)
            self._show_current_candidates()
            self._view.show_browsing_error(
                f"New segmentation failed: {message.rstrip('.')}. "
                "The previous completed result remains displayed."
            )
            self._show_segmentation_notice(message + " The previous completed result remains displayed.", details=details, action=action)
            return

        self._clear_current_analysis()
        self._set_analysis_state(AnalysisState.FAILED)
        self._restore_source_image()
        self._view.show_browsing_error(message)
        self._show_segmentation_notice(message, details=details, action=action)

    def _has_displayed_completed_result(self) -> bool:
        result = self._current_segmentation_result
        return (
            result is not None
            and self._selected_image_id is not None
            and result.job.image_id == self._selected_image_id
            and result.job.status.value == "completed"
        )


    @staticmethod
    def _close_failed_candidate(candidate: ProjectConnection) -> None:
        try:
            candidate.close()
        except Exception:
            pass


def _segmentation_failure_message(
    reason: SegmentationFailureReason | None,
) -> str:
    if reason is SegmentationFailureReason.SOURCE_MISSING:
        return "The registered source image could not be found."
    if reason is SegmentationFailureReason.SOURCE_UNREADABLE:
        return "The registered source image could not be read."
    if reason is SegmentationFailureReason.ROI_DETECTION_FAILED:
        return (
            "The AFM scan region could not be identified automatically. "
            'If the entire image contains the AFM scan, select "Full image" '
            "under AFM Scan Region and retry."
        )
    if reason is SegmentationFailureReason.PREPROCESSING_FAILED:
        return "The source image could not be prepared for segmentation."
    if reason is SegmentationFailureReason.SAM_SERVER_UNAVAILABLE:
        return "The SAM segmentation service could not be reached."
    if reason is SegmentationFailureReason.SAM_SERVER_TIMEOUT:
        return "The SAM segmentation service did not respond in time."
    if reason is SegmentationFailureReason.SAM_SERVER_ERROR:
        return "The SAM segmentation service returned an error."
    if reason is SegmentationFailureReason.SAM_INVALID_RESPONSE:
        return "The SAM segmentation service returned an invalid response."
    if reason is SegmentationFailureReason.SAM_GRID_UNCONFIRMED:
        return "The SAM server did not confirm the selected SAM Point Grid. Update the SAM server and reconnect."
    if reason is SegmentationFailureReason.SAM_EXEMPLAR_INVALID:
        return "Draw the entire exemplar box inside the AFM scan region."
    if reason is SegmentationFailureReason.VISUALIZATION_FAILED:
        return "The segmentation overlay could not be generated. Check the application log and available storage."
    return "The image could not be analyzed."


def _is_sam_connection_failure(
    reason: SegmentationFailureReason | None,
) -> bool:
    return reason in {
        SegmentationFailureReason.SAM_SERVER_UNAVAILABLE,
        SegmentationFailureReason.SAM_SERVER_TIMEOUT,
        SegmentationFailureReason.SAM_SERVER_ERROR,
        SegmentationFailureReason.SAM_INVALID_RESPONSE,
    }


def _segmentation_success_message(strategy_name: str) -> str:
    if strategy_name == "mock":
        return "Development mock analysis completed."
    if strategy_name == "sam":
        return "SAM analysis completed."
    return "Analysis completed."


_FOLDER_FAILURE_MESSAGES = {
    BatchImageRegistrationFailureReason.MISSING: (
        "The file no longer exists."
    ),
    BatchImageRegistrationFailureReason.INVALID_PATH: (
        "The path is not a regular image file."
    ),
    BatchImageRegistrationFailureReason.UNSUPPORTED_FORMAT: (
        "The file does not contain a supported PNG or TIFF image."
    ),
    BatchImageRegistrationFailureReason.UNREADABLE: (
        "The image is corrupt, unreadable, or inaccessible."
    ),
    BatchImageRegistrationFailureReason.REGISTRATION_ERROR: (
        "The image could not be registered."
    ),
}


def _folder_registration_summary(
    result: RegisterImagesResult,
    failure: FolderRegistrationExecutionFailure | None,
) -> FolderRegistrationSummaryViewData:
    registered_count = len(result.registered)
    duplicate_count = len(result.already_registered)
    failed_count = len(result.failed)
    details = "\n".join(
        f"{item.source_path.name}: {_FOLDER_FAILURE_MESSAGES[item.reason]}"
        for item in result.failed
    )

    if failure is not None:
        if failure.reason is FolderRegistrationFailureReason.DISCOVERY_FAILED:
            message = "The selected folder could not be inspected."
        else:
            message = (
                "Folder registration stopped before all images could be "
                "processed.\n\n"
                f"Registered: {registered_count}\n"
                f"Already registered: {duplicate_count}\n"
                f"Failed: {failed_count}\n"
                f"Not processed: {len(failure.unprocessed_paths)}"
            )
        return FolderRegistrationSummaryViewData(
            title="Folder Registration Stopped",
            message=message,
            details_text=details,
            severity=FolderRegistrationSummarySeverity.ERROR,
        )

    if registered_count == duplicate_count == failed_count == 0:
        message = "No supported PNG, TIF, or TIFF images were found."
    elif registered_count == 0 and failed_count == 0:
        message = (
            "No new images were registered.\n"
            f"{duplicate_count} image(s) were already registered."
        )
    else:
        message = (
            f"Registered: {registered_count}\n"
            f"Already registered: {duplicate_count}\n"
            f"Failed: {failed_count}"
        )

    return FolderRegistrationSummaryViewData(
        title="Folder Registration Complete",
        message=message,
        details_text=details,
        severity=(
            FolderRegistrationSummarySeverity.WARNING
            if failed_count
            else FolderRegistrationSummarySeverity.INFORMATION
        ),
    )


def _folder_registration_status(
    result: RegisterImagesResult,
    failure: FolderRegistrationExecutionFailure | None,
) -> str:
    if failure is not None:
        if failure.reason is FolderRegistrationFailureReason.DISCOVERY_FAILED:
            return "The selected folder could not be inspected."
        return "Folder registration stopped before all images were processed."
    if not result.registered and not result.already_registered and not result.failed:
        return "No supported images were found in the selected folder."
    return (
        f"Folder registration complete: {len(result.registered)} registered, "
        f"{len(result.already_registered)} already registered, "
        f"{len(result.failed)} failed."
    )
