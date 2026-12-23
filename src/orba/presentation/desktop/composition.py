from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtWidgets import QApplication

from orba.application.image_queries import (
    RegisteredImageDetails,
    RegisteredImageSummary,
)
from orba.application.register_images import (
    BatchImageRegistrationAborted,
    RegisterImagesResult,
)
from orba.application.remove_registered_image import (
    RegisteredImageNotFoundError,
)
from orba.application.run_configured_segmentation import (
    RunConfiguredSegmentationCommand,
    RunConfiguredSegmentationResult,
)
from orba.application.segmentation_ports import (
    SegmentationRunConfiguration,
)
from orba.application.segmentation_queries import (
    SegmentationResultDetails,
)
from orba.infrastructure.runtime_paths import ProjectPaths, RuntimePaths
from orba.infrastructure import sam_exemplar_refinement, sam_strategy
from orba.infrastructure.project_initialization import (
    DefaultProjectInitializationError, create_project_database,
)
from orba.infrastructure.project_database import (
    ArchivedProjectDatabaseError,
    ProjectDatabaseBusyError,
    ClosedProjectDatabaseError,
    IncompatibleProjectDatabaseError,
    MalformedProjectDatabaseRevisionError,
    MissingProjectDatabaseRevisionError,
    OutdatedProjectDatabaseError,
    ProjectDatabaseError,
    ProjectDatabaseIntegrityError,
    ProjectDatabaseMissingError,
    ProjectDatabaseNotAFileError,
    ProjectDatabaseOpenError,
    ProjectDatabaseSchemaMismatchError,
    ProjectImageQueryError,
    ProjectImageRemovalError,
    ProjectSegmentationQueryError,
    RegisteredImageProjectConnection,
    UninitializedProjectDatabaseError,
    open_existing_project_database,
    register_image_in_existing_project,
    register_images_from_folder_in_existing_project,
    remove_all_registered_images_from_existing_project,
    remove_registered_image_from_existing_project,
    run_configured_segmentation_in_existing_project,
)
from orba.infrastructure.project_migration import ProjectMigrationError
from orba.presentation.desktop.project_opening import QtProjectOpening
from orba.presentation.desktop.image_relocation_dialog import show_image_relocation
from orba.infrastructure.image_discovery import (
    ImageFolderDiscoveryError,
)
from orba.infrastructure.sam_http_client import HttpSamGateway
from orba.infrastructure.project_database import (
    mutate_segmentation_candidates,
    export_segmentation_overlay,
    replace_segmentation_candidate_with_split,
)
from orba.infrastructure.project_database import prepare_point_input
from orba.application.predict_sam_points import predict_sam_points, PointCandidatePrediction
from orba.application.predict_sam_box import predict_sam_box
from orba.application.segmentation_queries import SavedSamExemplar, SegmentationCandidateDetails
from orba.application.segmentation_corrections import (
    SplitCandidatePrediction,
    SplitValidationPolicy,
    predict_sam_split,
    predict_sam_box_split,
)
from orba.domain.segmentation import SegmentationCandidate
from orba.infrastructure.mask_postprocessing import automatic_minimum_mask_area_px
from orba.infrastructure.split_geometry import OpenCvSplitGeometryAnalyzer
from orba.application.prepare_sam_input import PreparedSamInput
from orba.application.sam_ports import SamPromptPoint
from orba.application.segmentation_ports import SamExemplarBox, SamExemplarRefinement, SamRoiMode
from orba.presentation.desktop.qt_candidate_executor import QtCandidateExecutor
from orba.presentation.desktop.qt_alignment_executor import QtAlignmentExecutor
from orba.presentation.desktop.alignment_presenter import AlignmentPresenter
from orba.infrastructure.project_alignment import ProjectAlignmentService
from orba.presentation.desktop.shape_reference_presenter import ShapeReferencePresenter
from orba.presentation.desktop.shape_reference_preferences import QtShapeReferencePreferences
from orba.presentation.desktop.automatic_proteins_presenter import AutomaticProteinsPresenter
from orba.presentation.desktop.automatic_occupancy_presenter import AutomaticOccupancyPresenter
from orba.presentation.desktop.protein_analysis_presenter import ProteinAnalysisPresenter
from orba.presentation.desktop.qt_protein_analysis_executor import QtProteinAnalysisExecutor
from orba.infrastructure.sam_server_process import is_tcp_port_occupied
from orba.infrastructure.sam_launch import LocalSamLauncher

from orba.presentation.desktop.main_window import MainWindow
from orba.presentation.desktop.presenter import (
    AllRegisteredImagesRemovalOutcome,
    DesktopBrowsingPresenter,
    FolderRegistrationFailureReason,
    ProjectConnectionSource,
    ProjectConnectionClosed,
    ProjectOpenFailure,
    ProjectOpenFailureReason,
    ProjectPreparationFailure,
    ProjectQueryFailure,
    ProjectImageRemovalFailure,
    ProjectRegistrationFailure,
    ProjectFolderRegistrationFailure,
    ProjectSegmentationFailure,
    ProjectSegmentationQueryFailure,
    RegisteredImageNotFound,
    RegisteredImageRemovalOutcome,
)
from orba.presentation.desktop.qt_adapters import (
    QtOverlayImageExporter,
    QtProjectPathSelector,
)
from orba.presentation.desktop.qt_segmentation_executor import (
    QtSegmentationExecutor,
)
from orba.presentation.desktop.qt_folder_registration_executor import (
    QtFolderRegistrationExecutor,
)
from orba.presentation.desktop.qt_sam_adapters import (
    QtSamPreferences,
    QtSamTaskExecutor,
)
from orba.presentation.desktop.sam_connection import (
    SamConnectionController,
)
from orba.presentation.desktop.sam_setup_dialog import (
    SamSetupDialog,
)


logger = logging.getLogger(__name__)


SAM_CLIENT_LOGGER_NAMES = (sam_strategy.__name__, sam_exemplar_refinement.__name__)


class ProjectDatabaseConnectionAdapter:
    def __init__(
        self,
        connection: RegisteredImageProjectConnection,
        *,
        artifact_root: Path | None = None,
    ) -> None:
        self._connection = connection
        self._artifact_root = (
            artifact_root.expanduser().resolve()
            if artifact_root is not None
            else RuntimePaths.discover().default_project.artifact_root
        )

    @property
    def project_paths(self) -> ProjectPaths:
        return ProjectPaths(self._connection.database_path, self._artifact_root)

    @property
    def database_path(self) -> Path:
        return self._connection.database_path

    def list_registered_images(self) -> tuple[RegisteredImageSummary, ...]:
        try:
            return self._connection.list_registered_images()
        except ClosedProjectDatabaseError as error:
            raise ProjectConnectionClosed(str(error)) from error
        except ProjectImageQueryError as error:
            raise ProjectQueryFailure(str(error)) from error

    def get_registered_image(self, image_id: str) -> RegisteredImageDetails:
        try:
            return self._connection.get_registered_image(image_id)
        except ClosedProjectDatabaseError as error:
            raise ProjectConnectionClosed(str(error)) from error
        except ProjectImageQueryError as error:
            raise ProjectQueryFailure(str(error)) from error
        except ValueError as error:
            expected_message = f"Registered image not found: {image_id}"
            if error.args != (expected_message,):
                raise
            raise RegisteredImageNotFound(image_id) from error

    def register_image(self, image_path: Path | str) -> str:
        try:
            image = register_image_in_existing_project(self._connection.database_path, image_path)
        except ProjectDatabaseError as error:
            raise ProjectRegistrationFailure(str(error)) from error
        return image.image_id

    def register_images_from_folder(
        self,
        folder_path: Path,
    ) -> RegisterImagesResult:
        try:
            return register_images_from_folder_in_existing_project(
                self._connection.database_path,
                folder_path,
            )
        except ImageFolderDiscoveryError as error:
            raise ProjectFolderRegistrationFailure(
                FolderRegistrationFailureReason.DISCOVERY_FAILED
            ) from error
        except BatchImageRegistrationAborted as error:
            raise ProjectFolderRegistrationFailure(
                FolderRegistrationFailureReason.PROJECT_FAILED,
                partial_result=error.partial_result,
                unprocessed_paths=error.unprocessed_paths,
            ) from error

    def remove_registered_image(
        self, image_id: str
    ) -> RegisteredImageRemovalOutcome:
        try:
            result = remove_registered_image_from_existing_project(
                self._connection.database_path,
                image_id,
                self._artifact_root,
            )
        except RegisteredImageNotFoundError as error:
            raise RegisteredImageNotFound(image_id) from error
        except ProjectImageRemovalError as error:
            raise ProjectImageRemovalFailure(str(error)) from error
        except ProjectDatabaseError as error:
            raise ProjectImageRemovalFailure(str(error)) from error

        return RegisteredImageRemovalOutcome(
            image_id=result.image_id,
            artifact_cleanup_had_issues=(
                result.artifact_cleanup_issue_count > 0
            ),
        )

    def remove_all_registered_images(self) -> AllRegisteredImagesRemovalOutcome:
        try:
            result = remove_all_registered_images_from_existing_project(
                self._connection.database_path, self._artifact_root
            )
        except ProjectDatabaseError as error:
            raise ProjectImageRemovalFailure(str(error)) from error

        return AllRegisteredImagesRemovalOutcome(
            removed_image_count=result.removed_image_count,
            artifact_cleanup_had_issues=result.artifact_cleanup_issue_count > 0,
        )

    def run_segmentation(
        self,
        image_id: str,
        configuration: SegmentationRunConfiguration,
    ) -> RunConfiguredSegmentationResult:
        command = RunConfiguredSegmentationCommand(
            image_id=image_id,
            configuration=configuration,
        )
        try:
            return run_configured_segmentation_in_existing_project(
                self._connection.database_path,
                command,
                self._artifact_root,
            )
        except ValueError as error:
            expected_message = f"Registered image not found: {image_id}"
            if error.args != (expected_message,):
                raise
            raise RegisteredImageNotFound(image_id) from error
        except ProjectDatabaseError as error:
            raise ProjectSegmentationFailure(str(error)) from error

    def get_segmentation_result(
        self, job_id: str
    ) -> SegmentationResultDetails:
        try:
            return self._connection.get_segmentation_result(job_id)
        except ClosedProjectDatabaseError as error:
            raise ProjectConnectionClosed(str(error)) from error
        except ProjectSegmentationQueryError as error:
            raise ProjectSegmentationQueryFailure(str(error)) from error
        except ValueError as error:
            raise ProjectSegmentationQueryFailure(str(error)) from error

    def get_latest_completed_segmentation_result(
        self, image_id: str
    ) -> SegmentationResultDetails | None:
        try:
            return self._connection.get_latest_completed_segmentation_result(image_id)
        except ClosedProjectDatabaseError as error:
            raise ProjectConnectionClosed(str(error)) from error
        except ProjectSegmentationQueryError as error:
            raise ProjectSegmentationQueryFailure(str(error)) from error
        except ValueError as error:
            raise ProjectSegmentationQueryFailure(str(error)) from error

    def close(self) -> None:
        self._connection.close()

    def get_saved_sam_exemplar(self, image_id: str, roi_mode: SamRoiMode) -> SavedSamExemplar | None:
        return self._connection.get_saved_sam_exemplar(image_id, roi_mode)

    def refine_sam_exemplar(
        self, image_id: str, roi_mode: SamRoiMode, box: SamExemplarBox,
    ) -> SamExemplarRefinement:
        return self._connection.refine_sam_exemplar(image_id, roi_mode, box)

    def remove_candidate(self, image_id: str, job_id: str, candidate_id: str) -> None:
        mutate_segmentation_candidates(self.database_path, image_id, job_id, self._artifact_root,
                                       remove_candidate_id=candidate_id)

    def add_candidate(self, image_id: str, prediction: PointCandidatePrediction, index: int) -> None:
        candidate = prediction.candidates[index]
        metadata = {**prediction.prompt_metadata, "proposal_index": index}
        mutate_segmentation_candidates(self.database_path, image_id, candidate.job_id, self._artifact_root,
                                       candidate=candidate, prompt_metadata=metadata)

    def export_overlay(self, image_id: str, job_id: str, destination: Path) -> Path:
        return export_segmentation_overlay(self.database_path, image_id, job_id, self._artifact_root, destination)

    def prepare_point_input(self, image_id: str, job_id: str, roi_mode: SamRoiMode) -> PreparedSamInput:
        return prepare_point_input(self.database_path, image_id, job_id, roi_mode)

    def predict_points(self, job_id: str, prepared: PreparedSamInput,
                       points: tuple[SamPromptPoint, ...], server_url: str) -> PointCandidatePrediction:
        return predict_sam_points(job_id, prepared, points, HttpSamGateway(server_url))

    def predict_box(self, job_id: str, prepared: PreparedSamInput,
                    box: SamExemplarBox, server_url: str) -> PointCandidatePrediction:
        return predict_sam_box(job_id, prepared, box, HttpSamGateway(server_url))

    def predict_box_split(self, job_id: str, parent: SegmentationCandidateDetails,
                          prepared: PreparedSamInput, boxes: tuple[SamExemplarBox, SamExemplarBox],
                          server_url: str, *, minimum_area_px: float | None = None,
                          cancelled: Callable[[], bool] | None = None) -> SplitCandidatePrediction:
        if minimum_area_px is None:
            minimum_area_px = automatic_minimum_mask_area_px(prepared.geometry)
        return predict_sam_box_split(
            boxes=boxes, job_id=job_id, parent=self._split_parent(parent),
            prepared=prepared, gateway=HttpSamGateway(server_url), analyzer=OpenCvSplitGeometryAnalyzer(),
            policy=SplitValidationPolicy(manual_minimum_area_px=minimum_area_px), cancelled=cancelled,
        )

    def predict_split(self, job_id: str, parent: SegmentationCandidateDetails,
                      prepared: PreparedSamInput,
                      anchors: tuple[tuple[float, float], tuple[float, float]],
                      server_url: str, *, minimum_area_px: float | None = None,
                      cancelled: Callable[[], bool] | None = None) -> SplitCandidatePrediction:
        if minimum_area_px is None:
            minimum_area_px = automatic_minimum_mask_area_px(prepared.geometry)
        return predict_sam_split(
            anchors=anchors, job_id=job_id, parent=self._split_parent(parent),
            prepared=prepared, gateway=HttpSamGateway(server_url),
            analyzer=OpenCvSplitGeometryAnalyzer(),
            policy=SplitValidationPolicy(manual_minimum_area_px=minimum_area_px),
            cancelled=cancelled,
        )

    @staticmethod
    def _split_parent(value: SegmentationCandidateDetails) -> SegmentationCandidate:
        return SegmentationCandidate(
            candidate_id=value.candidate_id,
            job_id=value.job_id,
            contour_points=tuple(value.contour_points),
            confidence=value.confidence,
            source=value.source,
            area_px=value.area_px,
            created_at=value.created_at,
        )

    def accept_split(self, image_id: str, job_id: str, prediction: SplitCandidatePrediction,
                     expected_collection_fingerprint: str) -> None:
        if prediction.method not in ("manual", "automatic") or not prediction.validation.valid:
            raise ValueError("Only a usable split can be saved")
        metadata = {
            "schema_version": 1,
            "method": prediction.method,
            "children": list(prediction.prompt_metadata),
            "validation": {
                "hard_errors": list(prediction.validation.hard_errors),
                "warnings": list(prediction.validation.warnings),
                "metrics": prediction.validation.metrics,
            },
            "request_count": prediction.request_count,
            "inference_seconds": prediction.inference_seconds,
            "acceptance_mode": "automatic",
            "policy_version": "manual-v1" if prediction.method == "manual" else "technical-validity-v2",
            "automatic_attempts": list(prediction.automatic_attempts),
        }
        if prediction.anchors is None:
            metadata.update(prompt_type="exemplar_box", policy_version="manual-box-v1",
                            boxes=[child["source_box_xyxy"] for child in prediction.prompt_metadata])
        else:
            metadata["anchors"] = [[x, y] for x, y in prediction.anchors]
        replace_segmentation_candidate_with_split(
            self.database_path,
            image_id,
            job_id,
            self._artifact_root,
            parent=prediction.parent,
            children=prediction.children,
            expected_collection_fingerprint=expected_collection_fingerprint,
            correction_metadata=metadata,
        )


class ExistingProjectDatabaseFactory:
    def __init__(
        self,
        *,
        artifact_root: Path | None = None,
        opening: QtProjectOpening | None = None,
    ) -> None:
        self._opening = opening
        self._artifact_root = (
            artifact_root.expanduser().resolve()
            if artifact_root is not None
            else RuntimePaths.discover().default_project.artifact_root
        )

    def relocate_missing_images(self, path, *, manual=False):
        if self._opening is not None:
            return show_image_relocation(self._opening, path, manual=manual)
        return ()

    def open(self, path: Path | str, *, source: ProjectConnectionSource = ProjectConnectionSource.MANUAL) -> ProjectDatabaseConnectionAdapter | None:
        try:
            if self._opening is None:
                if source is ProjectConnectionSource.CREATE:
                    create_project_database(Path(path))
                connection = open_existing_project_database(path)
            else:
                connection = self._opening.open(path, source)
            if connection is None:
                return None
        except (ProjectMigrationError, DefaultProjectInitializationError, ArchivedProjectDatabaseError, ProjectDatabaseBusyError) as error:
            raise ProjectPreparationFailure(str(error)) from error
        except ProjectDatabaseMissingError as error:
            self._raise_open_failure(ProjectOpenFailureReason.MISSING_PATH, error)
        except ProjectDatabaseNotAFileError as error:
            self._raise_open_failure(ProjectOpenFailureReason.NOT_A_FILE, error)
        except (ProjectDatabaseOpenError, ProjectDatabaseIntegrityError) as error:
            self._raise_open_failure(ProjectOpenFailureReason.INVALID_DATABASE, error)
        except (UninitializedProjectDatabaseError, MissingProjectDatabaseRevisionError) as error:
            self._raise_open_failure(ProjectOpenFailureReason.UNINITIALIZED, error)
        except OutdatedProjectDatabaseError as error:
            self._raise_open_failure(ProjectOpenFailureReason.OUTDATED_REVISION, error)
        except (MalformedProjectDatabaseRevisionError, IncompatibleProjectDatabaseError) as error:
            self._raise_open_failure(ProjectOpenFailureReason.INCOMPATIBLE_REVISION, error)
        except ProjectDatabaseSchemaMismatchError as error:
            self._raise_open_failure(ProjectOpenFailureReason.SCHEMA_MISMATCH, error)

        try:
            return ProjectDatabaseConnectionAdapter(
                connection,
                artifact_root=self._artifact_root,
            )
        except Exception:
            try:
                connection.close()
            except Exception:
                pass
            raise

    @staticmethod
    def _raise_open_failure(
        reason: ProjectOpenFailureReason, error: Exception
    ) -> None:
        raise ProjectOpenFailure(reason, str(error)) from error


@dataclass
class DesktopComposition:
    window: MainWindow
    path_selector: QtProjectPathSelector
    project_factory: ExistingProjectDatabaseFactory
    folder_registration_executor: QtFolderRegistrationExecutor
    segmentation_executor: QtSegmentationExecutor
    candidate_executor: QtCandidateExecutor
    overlay_image_exporter: QtOverlayImageExporter
    sam_dialog: SamSetupDialog
    sam_task_executor: QtSamTaskExecutor
    sam_connection_controller: SamConnectionController
    presenter: DesktopBrowsingPresenter
    default_database_path: Path
    runtime_paths: RuntimePaths
    project_paths: ProjectPaths
    managed_default: bool = True
    alignment_presenter: AlignmentPresenter | None = None
    shape_reference_presenter: ShapeReferencePresenter | None = None
    protein_analysis_presenter: ProteinAnalysisPresenter | None = None
    automatic_proteins_presenter: AutomaticProteinsPresenter | None = None
    automatic_occupancy_presenter: AutomaticOccupancyPresenter | None = None

    def startup(self) -> None:
        self.attempt_default_project_connection()
        self.sam_connection_controller.show_startup_dialog()

    def attempt_default_project_connection(self) -> bool:
        return self.presenter.connect_to_path(
            self.default_database_path,
            source=(ProjectConnectionSource.DEFAULT_STARTUP if self.managed_default else ProjectConnectionSource.MANUAL),
        )

    def shutdown(self) -> None:
        if self.protein_analysis_presenter is not None:
            self.protein_analysis_presenter.shutdown()
        if self.automatic_proteins_presenter is not None:
            self.automatic_proteins_presenter.shutdown()
        if self.automatic_occupancy_presenter is not None:
            self.automatic_occupancy_presenter.shutdown()
        if self.shape_reference_presenter is not None:
            self.shape_reference_presenter.shutdown()
        if self.alignment_presenter is not None:
            self.alignment_presenter.shutdown()
        self.folder_registration_executor.shutdown()
        self.segmentation_executor.shutdown()
        self.candidate_executor.shutdown()
        self.sam_connection_controller.shutdown()
        self.presenter.shutdown()


def compose_desktop(
    application: QApplication, *, runtime_paths: RuntimePaths | None = None,
    database_path: Path | None = None, artifact_root: Path | None = None,
    sam_server_executable: Path | None = None,
) -> DesktopComposition:
    runtime_paths = runtime_paths or RuntimePaths.discover()
    project_paths = runtime_paths.project_paths(database_path=database_path, artifact_root=artifact_root)
    default_database_path = project_paths.database_path
    window = MainWindow()
    window.diagnostic_log_directory = str(runtime_paths.user_log_directory)
    path_selector = QtProjectPathSelector(
        window,
        suggested_database_path=default_database_path,
    )
    opening = QtProjectOpening(window, runtime_paths, project_paths)
    project_factory = ExistingProjectDatabaseFactory(artifact_root=project_paths.artifact_root, opening=opening)
    folder_registration_executor = QtFolderRegistrationExecutor(application)
    segmentation_executor = QtSegmentationExecutor(application)
    candidate_executor = QtCandidateExecutor(application)
    overlay_image_exporter = QtOverlayImageExporter(window)
    sam_dialog = SamSetupDialog(window, allow_terminal=not runtime_paths.frozen)
    sam_launcher = LocalSamLauncher(runtime_paths, server_executable=sam_server_executable)
    sam_task_executor = QtSamTaskExecutor(application)
    sam_connection_controller = SamConnectionController(
        host=window,
        dialog=sam_dialog,
        preferences=QtSamPreferences(),
        task_executor=sam_task_executor,
        health_checker_factory=lambda url, timeout: HttpSamGateway(
            url, timeout_seconds=timeout
        ),
        port_checker=is_tcp_port_occupied,
        process_launcher=sam_launcher.launch,
        local_launch_capability=sam_launcher.capability,
        configuration_resolver=sam_launcher.resolve_configuration,
        quit_application=application.quit,
        parent=application,
    )
    presenter = DesktopBrowsingPresenter(
        view=window,
        path_selector=path_selector,
        project_factory=project_factory,
        folder_registration_executor=folder_registration_executor,
        segmentation_executor=segmentation_executor,
        overlay_image_exporter=overlay_image_exporter,
        sam_connection_provider=sam_connection_controller,
        candidate_executor=candidate_executor,
        relocation_workflow=getattr(project_factory, "relocate_missing_images", None),
        project_workers_active=lambda: opening.workers_active(),
    )
    alignment_presenter = AlignmentPresenter(
        window.alignment_view, QtAlignmentExecutor(application), QtCandidateExecutor(application),
        ProjectAlignmentService, presenter.select_candidate,
    )
    presenter.observe_alignment(alignment_presenter.set_context, alignment_presenter.select_candidate,
                                alignment_presenter.candidates_changing)
    def locate_shape_candidate(identity):
        presenter.select_candidate(identity)
        window.candidate_list.setFocus()

    shape_reference_presenter = ShapeReferencePresenter(
        window.shape_reference_view, QtAlignmentExecutor(application), QtCandidateExecutor(application),
        project_paths.artifact_root, locate_shape_candidate,
        preferences=QtShapeReferencePreferences(),
    )
    presenter.observe_shape_reference(shape_reference_presenter.set_context, shape_reference_presenter.guard)
    protein_presenter = ProteinAnalysisPresenter(window.protein_analysis_view,
        QtProteinAnalysisExecutor(application), QtProteinAnalysisExecutor(application),
        project_paths.artifact_root, presenter.select_candidate)
    occupancy_presenter = AutomaticOccupancyPresenter(window.protein_analysis_view.automatic_occupancy,
        QtProteinAnalysisExecutor(application), project_paths.artifact_root, presenter.select_candidate)
    automatic_proteins_presenter = AutomaticProteinsPresenter(window.protein_analysis_view.automatic_proteins,
        QtProteinAnalysisExecutor(application), project_paths.artifact_root, presenter.select_candidate,
        occupancy_presenter.inputs_changed)
    def protein_context_changed(*context):
        protein_presenter.set_context(*context)
        automatic_proteins_presenter.set_context(*context)
        occupancy_presenter.set_context(*context)
    def protein_candidate_selected(identity):
        protein_presenter.select_candidate(identity)
        automatic_proteins_presenter.select_candidate(identity)
        occupancy_presenter.select_candidate(identity)
    presenter.observe_protein_analysis(protein_context_changed, protein_candidate_selected)
    opening.workers_active = lambda: any(executor.is_active for executor in (
        folder_registration_executor, segmentation_executor, candidate_executor,
        alignment_presenter.executor, alignment_presenter.write_executor,
        shape_reference_presenter.executor, shape_reference_presenter.write_executor,
        protein_presenter.executor, protein_presenter.preview_executor, automatic_proteins_presenter.executor,
        occupancy_presenter.executor,
    ))
    def alignment_changed():
        shape_reference_presenter.source_changed()
        protein_presenter.source_changed()
        occupancy_presenter.inputs_changed()
    alignment_presenter.reference_changed = alignment_changed
    def binding_sites_changed():
        protein_presenter.source_changed()
        occupancy_presenter.inputs_changed()
    shape_reference_presenter.reference_changed = binding_sites_changed
    protein_presenter.source_watcher.fileChanged.connect(lambda _: occupancy_presenter.inputs_changed())
    def occupancy_tab_changed():
        if window.center_tabs.currentIndex() == 3 and window.protein_analysis_view.tabs.currentWidget() is window.protein_analysis_view.automatic_occupancy:
            occupancy_presenter.refresh()
    window.protein_analysis_view.tabs.currentChanged.connect(occupancy_tab_changed)
    window.shape_reference_close_guard = shape_reference_presenter.guard

    def alignment_tab_changed(index):
        if index in (1, 2, 3):
            if not presenter.leave_points_for_alignment():
                window.center_tabs.setCurrentIndex(0)
                return
        window.main_splitter.widget(2).setVisible(index not in (2, 3))
        if index == 1:
            alignment_presenter.activate()
        else:
            alignment_presenter.deactivate()
        if index == 2:
            shape_reference_presenter.activate()
        else:
            shape_reference_presenter.deactivate()
        if index == 3:
            protein_presenter.activate()
            automatic_proteins_presenter.activate()
            occupancy_presenter.activate()
        else:
            protein_presenter.deactivate()
            automatic_proteins_presenter.deactivate()
            occupancy_presenter.deactivate()

    window.center_tabs.currentChanged.connect(alignment_tab_changed)

    window.connect_requested.connect(presenter.connect_requested)
    window.create_project_requested.connect(presenter.create_project_requested)
    window.register_image_requested.connect(presenter.register_image_requested)
    window.register_folder_requested.connect(presenter.register_folder_requested)
    window.remove_image_requested.connect(presenter.remove_image_requested)
    window.remove_all_images_requested.connect(presenter.remove_all_images_requested)
    window.refresh_requested.connect(presenter.refresh_requested)
    window.relocate_missing_images_requested.connect(presenter.relocate_missing_images_requested)
    window.image_selected.connect(presenter.image_selected)
    window.run_segmentation_requested.connect(
        presenter.run_segmentation_requested
    )
    window.segmentation_notice_dismissed.connect(presenter.dismiss_segmentation_notice)
    window.sam_exemplar_context_changed.connect(presenter.restore_sam_exemplar)
    window.sam_exemplar_drawn.connect(presenter.refine_drawn_sam_exemplar)
    window.segmentation_notice_action_requested.connect(presenter.segmentation_notice_action_requested)
    window.save_overlay_image_requested.connect(
        presenter.save_overlay_image_requested
    )
    window.overlay_visibility_changed.connect(
        presenter.overlay_visibility_changed
    )
    window.candidate_selection_requested.connect(presenter.select_candidate)
    window.remove_candidate_requested.connect(presenter.remove_candidate_requested)
    window.add_points_requested.connect(presenter.add_points_requested)
    window.refine_points_requested.connect(presenter.refine_points_requested)
    window.split_candidate_requested.connect(presenter.split_candidate_requested)
    window.cancel_split_requested.connect(presenter.cancel_split_requested)
    window.prompt_point_requested.connect(presenter.prompt_point_requested)
    window.correction_box_requested.connect(presenter.correction_box_requested)
    window.remove_prompt_requested.connect(presenter.remove_prompt_requested)
    window.clear_prompts_requested.connect(presenter.clear_prompts_requested)
    window.cancel_points_requested.connect(presenter.cancel_points_requested)
    window.retry_points_requested.connect(presenter.retry_points_requested)
    window.accept_points_requested.connect(presenter.accept_points_requested)
    window.proposal_selected.connect(presenter.proposal_selected)
    window.point_roi_changed.connect(presenter.point_roi_changed)
    window.sam_connection_requested.connect(
        sam_connection_controller.request_connection
    )
    window.previous_candidate_requested.connect(
        presenter.select_previous_candidate
    )
    window.next_candidate_requested.connect(presenter.select_next_candidate)
    composition = DesktopComposition(
        window=window,
        path_selector=path_selector,
        project_factory=project_factory,
        folder_registration_executor=folder_registration_executor,
        segmentation_executor=segmentation_executor,
        candidate_executor=candidate_executor,
        overlay_image_exporter=overlay_image_exporter,
        sam_dialog=sam_dialog,
        sam_task_executor=sam_task_executor,
        sam_connection_controller=sam_connection_controller,
        presenter=presenter,
        alignment_presenter=alignment_presenter,
        shape_reference_presenter=shape_reference_presenter,
        protein_analysis_presenter=protein_presenter,
        automatic_proteins_presenter=automatic_proteins_presenter,
        automatic_occupancy_presenter=occupancy_presenter,
        default_database_path=default_database_path,
        runtime_paths=runtime_paths,
        project_paths=project_paths,
        managed_default=database_path is None,
    )
    application.aboutToQuit.connect(composition.shutdown)
    return composition
