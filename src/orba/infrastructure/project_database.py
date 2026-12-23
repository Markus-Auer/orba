from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, replace
from hashlib import file_digest
from pathlib import Path
from stat import S_ISREG
from time import perf_counter

from sqlalchemy import URL, Engine, create_engine, event, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from orba.application.image_queries import (GetRegisteredImage, ListRegisteredImages, RegisteredImageDetails, RegisteredImageSummary)
from orba.application.manage_segmentation_candidates import ManageSegmentationCandidates
from orba.application.prepare_sam_input import PrepareSamInput, PreparedSamInput
from orba.application.refine_sam_exemplar import RefineSamExemplar
from orba.application.segmentation_ports import SamExemplarBox, SamExemplarRefinement, SamRoiMode
from orba.domain.segmentation import SegmentationCandidate, SegmentationJobStatus
from orba.application.register_image import (ImageRegistrationError, RegisterImage, RegisterImageCommand)
from orba.application.register_images import (
    BatchImageRegistrationAborted,
    RegisterImages,
    RegisterImagesCommand,
    RegisterImagesResult,
)
from orba.application.remove_registered_image import (
    RegisteredImageNotFoundError,
    RemoveRegisteredImage,
    RemoveRegisteredImageCommand,
    SegmentationArtifactReference,
)
from orba.application.run_configured_segmentation import (
    RunConfiguredSegmentation,
    RunConfiguredSegmentationCommand,
    RunConfiguredSegmentationResult,
)
from orba.application.segmentation_queries import (
    GetLatestCompletedSegmentationResult,
    GetSegmentationResult,
    SavedSamExemplar,
    SegmentationResultDetails,
    latest_saved_sam_exemplar,
)
from orba.domain.images import RegisteredImage
from orba.infrastructure.database import (create_session_factory, session_scope)
from orba.infrastructure.image_metadata import PillowImageMetadataReader
from orba.infrastructure.image_discovery import (
    discover_supported_image_paths,
)
from orba.infrastructure.orm_models import (
    AverageShapeRecord,
    ProteinAnalysisRunRecord,
    SegmentationJobRecord,
)
from orba.infrastructure.project_artifacts import (
    cleanup_segmentation_artifacts,
)
from orba.infrastructure.segmentation_strategy_factory import (
    DefaultSegmentationStrategyFactory,
)
from orba.infrastructure.sqlalchemy_repositories import (
    SqlAlchemyImageRepository,
    SqlAlchemySegmentationCandidateRepository,
    SqlAlchemySegmentationJobRepository,
)
from orba.infrastructure.visualization import (
    PillowSegmentationVisualizationWriter,
)


from orba.infrastructure.project_schema import (
    EXPECTED_PROJECT_DATABASE_REVISION, bundled_revisions, migration_config, recovery_marker,
)


logger = logging.getLogger(__name__)


class ProjectDatabaseError(Exception):
    """Base error exposed by existing project-database access."""

    def __init__(self, message: str, *, path: Path) -> None:
        super().__init__(message)
        self.path = path


class ProjectRecoveryRequiredError(ProjectDatabaseError):
    pass


class ProjectDatabasePathError(ProjectDatabaseError):
    pass


class ProjectDatabaseMissingError(ProjectDatabasePathError):
    pass


class ProjectDatabaseNotAFileError(ProjectDatabasePathError):
    pass


class ProjectDatabaseOpenError(ProjectDatabaseError):
    pass


class ProjectDatabaseBusyError(ProjectDatabaseOpenError):
    pass


class ArchivedProjectDatabaseError(ProjectDatabaseOpenError):
    pass


class ProjectDatabaseIntegrityError(ProjectDatabaseError):
    def __init__(self, message: str, *, path: Path, results: tuple[str, ...]) -> None:
        super().__init__(message, path=path)
        self.results = results


class UninitializedProjectDatabaseError(ProjectDatabaseError):
    pass


class ProjectDatabaseRevisionError(ProjectDatabaseError):
    def __init__(self, message: str, *, path: Path, found_revisions: tuple[str | None, ...] = (),) -> None:
        super().__init__(message, path=path)
        self.expected_revision = EXPECTED_PROJECT_DATABASE_REVISION
        self.found_revisions = found_revisions


class MissingProjectDatabaseRevisionError(ProjectDatabaseRevisionError):
    pass


class MalformedProjectDatabaseRevisionError(ProjectDatabaseRevisionError):
    pass


class OutdatedProjectDatabaseError(ProjectDatabaseRevisionError):
    pass


class IncompatibleProjectDatabaseError(ProjectDatabaseRevisionError):
    pass


class ProjectDatabaseSchemaMismatchError(ProjectDatabaseError):
    pass


class ProjectImageQueryError(ProjectDatabaseError):
    pass


class ProjectImageRegistrationError(ProjectDatabaseError):
    pass


class ProjectImageRemovalError(ProjectDatabaseError):
    pass


class ProjectSegmentationQueryError(ProjectDatabaseError):
    pass


class ProjectSegmentationWriteError(ProjectDatabaseError):
    pass


class ClosedProjectDatabaseError(ProjectDatabaseError):
    pass


@dataclass(frozen=True)
class ProjectImageRemovalResult:
    image_id: str
    removed_job_count: int
    artifact_cleanup_issue_count: int


@dataclass(frozen=True)
class ProjectImagesRemovalResult:
    removed_image_count: int
    removed_job_count: int
    artifact_cleanup_issue_count: int


class RegisteredImageProjectConnection:
    """Read registered images from one validated project database."""

    def __init__(self, *, path: Path, engine: Engine, session_factory: sessionmaker[Session]) -> None:
        self._path = path
        self._engine = engine
        self._session_factory = session_factory
        self._closed = False

    @property
    def database_path(self) -> Path:
        return self._path

    def list_registered_images(self) -> tuple[RegisteredImageSummary, ...]:
        self._ensure_open()
        try:
            with self._session_factory() as session:
                repository = SqlAlchemyImageRepository(session)
                return ListRegisteredImages(repository).handle()
            
        except SQLAlchemyError as error:
            raise ProjectImageQueryError(f"Could not list registered images from project database: {self._path}", path=self._path) from error

    def get_registered_image(self, image_id: str) -> RegisteredImageDetails:
        self._ensure_open()
        try:
            with self._session_factory() as session:
                repository = SqlAlchemyImageRepository(session)
                return GetRegisteredImage(repository).handle(image_id)
            
        except SQLAlchemyError as error:
            raise ProjectImageQueryError(f"Could not read registered image from project database: {self._path}", path=self._path) from error

    def get_segmentation_result(self, job_id: str) -> SegmentationResultDetails:
        self._ensure_open()
        try:
            with self._session_factory() as session:
                job_repository = SqlAlchemySegmentationJobRepository(session)
                candidate_repository = SqlAlchemySegmentationCandidateRepository(session)
                return GetSegmentationResult(
                    job_repository, candidate_repository
                ).handle(job_id)
        except SQLAlchemyError as error:
            raise ProjectSegmentationQueryError(
                f"Could not read segmentation result from project database: {self._path}",
                path=self._path,
            ) from error

    def get_latest_completed_segmentation_result(
        self, image_id: str
    ) -> SegmentationResultDetails | None:
        self._ensure_open()
        try:
            with self._session_factory() as session:
                image_repository = SqlAlchemyImageRepository(session)
                job_repository = SqlAlchemySegmentationJobRepository(session)
                candidate_repository = SqlAlchemySegmentationCandidateRepository(session)
                return GetLatestCompletedSegmentationResult(
                    image_repository,
                    job_repository,
                    candidate_repository,
                ).handle(image_id)
        except SQLAlchemyError as error:
            raise ProjectSegmentationQueryError(
                "Could not read the latest completed segmentation result from "
                f"project database: {self._path}",
                path=self._path,
            ) from error

    def get_saved_sam_exemplar(self, image_id: str, roi_mode: SamRoiMode) -> SavedSamExemplar | None:
        from orba.infrastructure.sam_preprocessing import PillowSamInputPreprocessor

        self._ensure_open()
        with self._session_factory() as session:
            image = SqlAlchemyImageRepository(session).get(image_id)
            if image is None:
                return None
            exemplar = latest_saved_sam_exemplar(
                SqlAlchemySegmentationJobRepository(session), image_id,
                source_sha256=image.content_sha256, roi_mode=roi_mode,
                preprocessor_version=PillowSamInputPreprocessor.VERSION,
            )
        if exemplar is None:
            return None
        try:
            with Path(image.original_path).open("rb") as source:
                if file_digest(source, "sha256").hexdigest() == image.content_sha256:
                    return exemplar
        except OSError:
            return None
        return None

    def refine_sam_exemplar(
        self, image_id: str, roi_mode: SamRoiMode, box: SamExemplarBox,
    ) -> SamExemplarRefinement:
        from orba.infrastructure.sam_exemplar_refinement import refine_sam_exemplar
        from orba.infrastructure.sam_preprocessing import PillowSamInputPreprocessor

        self._ensure_open()
        with self._session_factory() as session:
            prepare = PrepareSamInput(
                SqlAlchemyImageRepository(session),
                PillowSamInputPreprocessor(roi_mode=roi_mode, verify_source=True),
            )
            return RefineSamExemplar(prepare, refine_sam_exemplar).handle(image_id, box)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._engine.dispose()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ClosedProjectDatabaseError(f"Project database connection is closed: {self._path}", path=self._path)


def open_existing_project_database(path: Path | str, *, migration_directory: Path | None = None) -> RegisteredImageProjectConnection:
    database_path = Path(path).expanduser().resolve(strict=False)
    _validate_path(database_path)

    engine = _create_existing_sqlite_engine(database_path)
    try:
        _validate_project_database(engine, database_path, migration_directory=migration_directory)
    except Exception:
        engine.dispose()
        raise

    return RegisteredImageProjectConnection(path=database_path, engine=engine, session_factory=create_session_factory(engine),)


def register_image_in_existing_project(
    database_path: Path | str, image_path: Path | str) -> RegisteredImage:

    resolved_database_path = Path(database_path).expanduser().resolve(strict=False)
    _validate_path(resolved_database_path)

    engine = _create_existing_writable_sqlite_engine(resolved_database_path)
    try:
        _validate_project_database(engine, resolved_database_path)
        session_factory = create_session_factory(engine)
        try:
            with session_scope(session_factory) as session:
                repository = SqlAlchemyImageRepository(session)

                register_image = RegisterImage(repository, PillowImageMetadataReader())
                image = register_image.handle(RegisterImageCommand(image_path=Path(image_path)))

        except ImageRegistrationError:
            raise
        except SQLAlchemyError as error:
            raise ProjectImageRegistrationError("Could not register an image in the project database", path=resolved_database_path) from error
        return image
    finally:
        engine.dispose()


def register_images_from_folder_in_existing_project(
    database_path: Path | str,
    folder_path: Path | str,
) -> RegisterImagesResult:
    started_at = perf_counter()
    candidates = discover_supported_image_paths(folder_path)
    logger.info(
        "Folder image registration requested folder=%s candidates=%d",
        folder_path,
        len(candidates),
    )
    if not candidates:
        logger.info(
            "Folder image registration completed folder=%s registered=0 "
            "already_registered=0 failed=0 duration_seconds=%.3f",
            folder_path,
            perf_counter() - started_at,
        )
        return RegisterImagesResult()

    engine = None
    try:
        resolved_database_path = Path(database_path).expanduser().resolve(strict=False)
        _validate_path(resolved_database_path)
        engine = _create_existing_writable_sqlite_engine(resolved_database_path)
        _validate_project_database(engine, resolved_database_path)
        session_factory = create_session_factory(engine)

        class ProjectImageRegistrationTransaction:
            def register(self, image_path: Path) -> RegisteredImage:
                try:
                    with session_scope(session_factory) as session:
                        repository = SqlAlchemyImageRepository(session)
                        return RegisterImage(
                            repository,
                            PillowImageMetadataReader(),
                        ).handle(RegisterImageCommand(image_path=image_path))
                except ImageRegistrationError:
                    raise
                except SQLAlchemyError as error:
                    raise ProjectImageRegistrationError(
                        "Could not register an image in the project database",
                        path=resolved_database_path,
                    ) from error

        try:
            result = RegisterImages(ProjectImageRegistrationTransaction()).handle(
                RegisterImagesCommand(image_paths=candidates)
            )
        except BatchImageRegistrationAborted as error:
            partial = error.partial_result
            logger.exception(
                "Folder image registration aborted folder=%s registered=%d "
                "already_registered=%d failed=%d unprocessed=%d",
                folder_path,
                len(partial.registered),
                len(partial.already_registered),
                len(partial.failed),
                len(error.unprocessed_paths),
            )
            raise

        for duplicate in result.already_registered:
            logger.debug(
                "Folder image registration skipped duplicate path=%s "
                "existing_image_id=%s",
                duplicate.source_path,
                duplicate.existing_image_id,
            )
        for failure in result.failed:
            logger.warning(
                "Folder image registration file failed path=%s reason=%s",
                failure.source_path,
                failure.reason.value,
            )

        logger.info(
            "Folder image registration completed folder=%s registered=%d "
            "already_registered=%d failed=%d duration_seconds=%.3f",
            folder_path,
            len(result.registered),
            len(result.already_registered),
            len(result.failed),
            perf_counter() - started_at,
        )
        return result
    except BatchImageRegistrationAborted:
        raise
    except Exception as error:
        raise BatchImageRegistrationAborted(
            partial_result=RegisterImagesResult(),
            unprocessed_paths=candidates,
        ) from error
    finally:
        if engine is not None:
            engine.dispose()


def remove_registered_image_from_existing_project(
    database_path: Path | str,
    image_id: str,
    artifact_root: Path | str,
) -> ProjectImageRemovalResult:
    result = _remove_project_images(database_path, artifact_root, image_id=image_id)
    return ProjectImageRemovalResult(
        image_id=image_id,
        removed_job_count=result.removed_job_count,
        artifact_cleanup_issue_count=result.artifact_cleanup_issue_count,
    )


def remove_all_registered_images_from_existing_project(
    database_path: Path | str,
    artifact_root: Path | str,
) -> ProjectImagesRemovalResult:
    return _remove_project_images(database_path, artifact_root)


def _remove_project_images(
    database_path: Path | str,
    artifact_root: Path | str,
    *,
    image_id: str | None = None,
) -> ProjectImagesRemovalResult:
    resolved_database_path = Path(database_path).expanduser().resolve(strict=False)
    _validate_path(resolved_database_path)

    target = image_id if image_id is not None else "all"
    logger.info("Registered-image removal requested target=%s", target)
    engine = _create_existing_writable_sqlite_engine(resolved_database_path)
    try:
        _validate_project_database(engine, resolved_database_path)
        session_factory = create_session_factory(engine)
        try:
            with session_scope(session_factory) as session:
                session.execute(text("BEGIN IMMEDIATE"))
                image_repository = SqlAlchemyImageRepository(session)
                shape_query = select(
                    AverageShapeRecord.job_id, AverageShapeRecord.shape_id
                ).join(SegmentationJobRecord)
                protein_query = select(
                    ProteinAnalysisRunRecord.job_id, ProteinAnalysisRunRecord.analysis_id
                )
                job_query = select(SegmentationJobRecord.job_id)
                if image_id is None:
                    image_ids = tuple(image.image_id for image in image_repository.list())
                else:
                    image_ids = (image_id,)
                    shape_query = shape_query.where(SegmentationJobRecord.image_id == image_id)
                    protein_query = protein_query.where(ProteinAnalysisRunRecord.image_id == image_id)
                    job_query = job_query.where(SegmentationJobRecord.image_id == image_id)
                if not image_ids:
                    return ProjectImagesRemovalResult(0, 0, 0)

                shape_artifacts = session.execute(shape_query).all()
                protein_artifacts = session.execute(protein_query).all()
                job_ids = session.execute(job_query).scalars().all()
                remove_image = RemoveRegisteredImage(
                    image_repository,
                    SqlAlchemySegmentationJobRepository(session),
                )
                removal_results = tuple(
                    remove_image.handle(RemoveRegisteredImageCommand(registered_id))
                    for registered_id in image_ids
                )
        except RegisteredImageNotFoundError:
            logger.warning(
                "Registered-image removal found stale image_id=%s",
                image_id,
            )
            raise
        except SQLAlchemyError as error:
            logger.exception(
                "Registered-image database removal failed target=%s",
                target,
            )
            raise ProjectImageRemovalError(
                "Could not remove registered images from the project database",
                path=resolved_database_path,
            ) from error
    finally:
        engine.dispose()

    removed_job_count = sum(result.removed_job_count for result in removal_results)
    segmentation_artifacts = tuple(
        artifact for result in removal_results for artifact in result.artifacts
    )
    logger.info(
        "Registered-image database removal committed target=%s images=%d jobs=%d",
        target,
        len(removal_results),
        removed_job_count,
    )
    try:
        cleanup_result = cleanup_segmentation_artifacts(
            artifact_root,
            segmentation_artifacts,
        )
        cleanup_issue_count = len(cleanup_result.issues)
    except Exception:
        logger.exception(
            "Unexpected artifact cleanup failure after image removal target=%s",
            target,
        )
        cleanup_issue_count = max(1, len(segmentation_artifacts))
    else:
        logger.info(
            "Segmentation artifact cleanup completed target=%s "
            "removed_files=%d issues=%d",
            target,
            cleanup_result.removed_file_count,
            len(cleanup_result.issues),
        )
        for issue in cleanup_result.issues:
            logger.warning(
                "Segmentation artifact cleanup incomplete target=%s "
                "job_id=%s reason=%s",
                target,
                issue.job_id,
                issue.reason.value,
            )

    from orba.infrastructure.shape_reference_artifacts import cleanup_artifact
    for job_id, shape_id in shape_artifacts:
        try:
            cleanup_artifact(artifact_root, job_id, shape_id)
        except (OSError, ValueError):
            cleanup_issue_count += 1
            logger.warning("Owned shape artifact cleanup failed: %s", shape_id, exc_info=True)

    from orba.infrastructure.protein_analysis_artifacts import cleanup_reference
    for job_id, analysis_id in protein_artifacts:
        try:
            cleanup_reference(artifact_root, job_id, analysis_id)
        except (OSError, ValueError):
            cleanup_issue_count += 1
            logger.warning("Owned protein artifact cleanup failed: %s", analysis_id, exc_info=True)

    from orba.infrastructure.automatic_proteins import cleanup_result
    for job_id in job_ids:
        try:
            cleanup_result(artifact_root, job_id)
        except OSError:
            cleanup_issue_count += 1
            logger.warning("Automatic protein result cleanup failed: %s", job_id, exc_info=True)

    return ProjectImagesRemovalResult(
        removed_image_count=len(removal_results),
        removed_job_count=removed_job_count,
        artifact_cleanup_issue_count=cleanup_issue_count,
    )


def run_configured_segmentation_in_existing_project(
    database_path: Path | str,
    command: RunConfiguredSegmentationCommand,
    artifact_root: Path,
) -> RunConfiguredSegmentationResult:
    resolved_database_path = Path(database_path).expanduser().resolve(strict=False)
    _validate_path(resolved_database_path)

    engine = _create_existing_writable_sqlite_engine(resolved_database_path)
    result: RunConfiguredSegmentationResult | None = None
    try:
        _validate_project_database(engine, resolved_database_path)
        session_factory = create_session_factory(engine)
        try:
            with session_scope(session_factory) as session:
                image_repository = SqlAlchemyImageRepository(session)
                job_repository = SqlAlchemySegmentationJobRepository(session)
                candidate_repository = SqlAlchemySegmentationCandidateRepository(
                    session
                )
                handler = RunConfiguredSegmentation(
                    image_repository,
                    job_repository,
                    candidate_repository,
                    DefaultSegmentationStrategyFactory(),
                    PillowSegmentationVisualizationWriter(),
                    artifact_root,
                )
                result = handler.handle(command)
        except SQLAlchemyError as error:
            _remove_uncommitted_visualization(result)
            raise ProjectSegmentationWriteError(
                "Could not persist segmentation in the project database",
                path=resolved_database_path,
            ) from error
        except Exception:
            _remove_uncommitted_visualization(result)
            raise

        return result
    finally:
        engine.dispose()


def mutate_segmentation_candidates(
    database_path: Path, image_id: str, job_id: str, artifact_root: Path, *,
    candidate: SegmentationCandidate | None = None,
    prompt_metadata: dict[str, object] | None = None,
    remove_candidate_id: str | None = None,
) -> None:
    """Commit a candidate mutation and cache invalidation before best-effort cleanup."""
    path = Path(database_path).expanduser().resolve()
    _validate_path(path)
    engine = _create_existing_writable_sqlite_engine(path)
    obsolete_path = None
    try:
        _validate_project_database(engine, path)
        with session_scope(create_session_factory(engine)) as session:
            # Reserve the write lock before reading the JSON metadata.
            session.execute(text("BEGIN IMMEDIATE"))
            handler = ManageSegmentationCandidates(
                SqlAlchemyImageRepository(session), SqlAlchemySegmentationJobRepository(session),
                SqlAlchemySegmentationCandidateRepository(session),
            )
            if candidate is not None and remove_candidate_id is None:
                if candidate.job_id != job_id:
                    raise ValueError("Candidate does not belong to this segmentation job")
                obsolete_path = handler.add(image_id, candidate, prompt_metadata or {})
            elif remove_candidate_id is not None and candidate is None:
                obsolete_path = handler.remove(image_id, job_id, remove_candidate_id)
            else:
                raise ValueError("Specify exactly one candidate operation")
    except SQLAlchemyError as error:
        raise ProjectSegmentationWriteError("Could not save candidate changes", path=path) from error
    finally:
        engine.dispose()
    if obsolete_path:
        try:
            cleanup = cleanup_segmentation_artifacts(
                artifact_root, (SegmentationArtifactReference(job_id, obsolete_path),)
            )
            if cleanup.issues:
                logger.warning("Obsolete overlay cleanup incomplete job_id=%s", job_id)
        except Exception:
            logger.exception("Obsolete overlay cleanup failed job_id=%s", job_id)


def replace_segmentation_candidate_with_split(
    database_path: Path,
    image_id: str,
    job_id: str,
    artifact_root: Path,
    *,
    parent: SegmentationCandidate,
    children: tuple[SegmentationCandidate, SegmentationCandidate],
    expected_collection_fingerprint: str,
    correction_metadata: dict[str, object],
) -> None:
    """Atomically replace one persisted parent with two validated children."""
    path = Path(database_path).expanduser().resolve()
    _validate_path(path)
    engine = _create_existing_writable_sqlite_engine(path)
    obsolete_path = None
    try:
        _validate_project_database(engine, path)
        with session_scope(create_session_factory(engine)) as session:
            session.execute(text("BEGIN IMMEDIATE"))
            handler = ManageSegmentationCandidates(
                SqlAlchemyImageRepository(session),
                SqlAlchemySegmentationJobRepository(session),
                SqlAlchemySegmentationCandidateRepository(session),
            )
            obsolete_path = handler.replace_with_split(
                image_id,
                job_id,
                parent,
                children,
                expected_collection_fingerprint=expected_collection_fingerprint,
                correction_metadata=correction_metadata,
            )
    except SQLAlchemyError as error:
        raise ProjectSegmentationWriteError("Could not save candidate split", path=path) from error
    finally:
        engine.dispose()
    if obsolete_path:
        try:
            cleanup = cleanup_segmentation_artifacts(
                artifact_root, (SegmentationArtifactReference(job_id, obsolete_path),)
            )
            if cleanup.issues:
                logger.warning("Obsolete overlay cleanup incomplete job_id=%s", job_id)
        except Exception:
            logger.exception("Obsolete overlay cleanup failed job_id=%s", job_id)


def prepare_point_input(database_path: Path, image_id: str, job_id: str,
                        roi_mode: SamRoiMode) -> PreparedSamInput:
    from orba.infrastructure.sam_preprocessing import PillowSamInputPreprocessor

    path = Path(database_path).expanduser().resolve()
    _validate_path(path)
    engine = _create_existing_sqlite_engine(path)
    try:
        _validate_project_database(engine, path)
        with create_session_factory(engine)() as session:
            image = SqlAlchemyImageRepository(session).get(image_id)
            job = SqlAlchemySegmentationJobRepository(session).get(job_id)
            if (image is None or job is None or job.image_id != image_id
                    or job.status is not SegmentationJobStatus.COMPLETED):
                raise ValueError("Select a completed segmentation job")
    finally:
        engine.dispose()
    settings = job.settings or {}
    sam_result = settings.get("sam_result")
    sam3_job = isinstance(sam_result, dict) and sam_result.get("backend") == "sam3"
    if sam3_job:
        roi_mode = SamRoiMode(settings["preprocessing"]["roi_mode"])
    prepared = PillowSamInputPreprocessor(roi_mode=roi_mode, verify_source=sam3_job).prepare(image)
    if sam3_job:
        previous = settings.get("preprocessing_result", {})
        if previous.get("roi") != prepared.geometry.as_dict()["roi"]:
            raise ValueError("The scan region has changed since this SAM3 job was run.")
        return replace(prepared, runtime_metadata={**prepared.runtime_metadata, "required_point_backend": "sam2"})
    return prepared


def export_segmentation_overlay(
    database_path: Path, image_id: str, job_id: str, artifact_root: Path, destination: Path,
) -> Path:
    """Export the current rows, using a referenced cache only while it remains valid."""
    import os
    import shutil
    import tempfile

    path = Path(database_path).expanduser().resolve()
    _validate_path(path)
    engine = _create_existing_sqlite_engine(path)
    try:
        _validate_project_database(engine, path)
        with create_session_factory(engine)() as session:
            image = SqlAlchemyImageRepository(session).get(image_id)
            job = SqlAlchemySegmentationJobRepository(session).get(job_id)
            if image is None or job is None or job.image_id != image_id:
                raise ValueError("The image or segmentation job no longer exists")
            if job.status is not SegmentationJobStatus.COMPLETED:
                raise ValueError("Only completed jobs can be exported")
            candidates = SqlAlchemySegmentationCandidateRepository(session).list_for_job(job_id)
        destination = Path(destination).expanduser().resolve()
        protected = (path, Path(image.original_path).resolve())
        if destination.is_relative_to(Path(artifact_root).expanduser().resolve()) or any(
            destination == item or (destination.exists() and item.exists() and destination.samefile(item))
            for item in protected
        ):
            raise ValueError("Choose an export destination outside the project artifacts, database and source image")
        cached = Path(job.visualization_path) if job.visualization_path else None
        if cached is not None and cached.is_file():
            descriptor, temporary = tempfile.mkstemp(prefix=".dnao-export-", suffix=".png", dir=destination.parent)
            os.close(descriptor)
            try:
                shutil.copyfile(cached, temporary)
                os.replace(temporary, destination)
            finally:
                Path(temporary).unlink(missing_ok=True)
            return destination
        return PillowSegmentationVisualizationWriter().write(
            image=image, candidates=candidates, output_path=destination,
        )
    finally:
        engine.dispose()


def _remove_uncommitted_visualization(
    result: RunConfiguredSegmentationResult | None,
) -> None:
    if result is None or result.visualization_path is None:
        return
    try:
        Path(result.visualization_path).unlink(missing_ok=True)
    except OSError:
        pass


def _validate_path(path: Path) -> None:
    if path.name == "backup.sqlite3" and path.parent.parent.name == "DNAO-backups":
        raise ArchivedProjectDatabaseError("Copy the archived backup to a new project filename before opening it.", path=path)
    try:
        mode = path.stat().st_mode

    except FileNotFoundError as error:
        raise ProjectDatabaseMissingError(f"Project database does not exist: {path}", path=path) from error
    except OSError as error:
        raise ProjectDatabaseOpenError(f"Could not access project database: {path}", path=path) from error

    if not S_ISREG(mode):
        raise ProjectDatabaseNotAFileError(f"Project database path is not a regular file: {path}", path=path)


def _create_existing_sqlite_engine(path: Path) -> Engine:
    url = URL.create("sqlite+pysqlite", database=path.as_uri(), query={"mode": "rw", "uri": "true"})

    engine = create_engine(url, future=True)

    @event.listens_for(engine, "connect")
    def set_query_only(dbapi_connection, _connection_record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA query_only=ON")
        cursor.close()

    return engine


def _create_existing_writable_sqlite_engine(path: Path) -> Engine:
    url = URL.create("sqlite+pysqlite", database=path.as_uri(), query={"mode": "rw", "uri": "true"})
    engine = create_engine(url, future=True)

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(dbapi_connection, _connection_record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


def _validate_project_database(engine: Engine, path: Path, *, migration_directory: Path | None = None) -> None:
    try:
        with engine.connect() as connection:
            marker = recovery_marker(path)
            try:
                marker.lstat()
            except FileNotFoundError:
                pass
            else:
                raise ProjectRecoveryRequiredError(f"Open the project to verify its previous update: {marker}", path=path)
            _validate_connection(connection, path, migration_directory)
    except ProjectDatabaseError:
        raise
    except SQLAlchemyError as error:
        code = getattr(getattr(error, "orig", None), "sqlite_errorcode", 0)
        if code & 255 in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise ProjectDatabaseBusyError("The project is busy. Close other users of this database and open it again.", path=path) from error
        raise ProjectDatabaseOpenError(f"File is not a readable SQLite database: {path}", path=path) from error


def _validate_connection(connection, path: Path, migration_directory: Path | None = None) -> None:
    connection.execute(text("PRAGMA schema_version")).scalar_one()
    _validate_integrity(connection, path)
    tables = _user_tables(connection)

    if not tables:
        raise UninitializedProjectDatabaseError(f"SQLite database is not an initialized DNAO project: {path}", path=path)
    if "alembic_version" not in tables:
        raise MissingProjectDatabaseRevisionError(f"Project database has no Alembic revision: {path}", path=path)

    _validate_revision(connection, path, migration_directory)
    _validate_registered_image_schema(connection, path)
    _validate_segmentation_schema(connection, path)
    _validate_alignment_schema(connection, path)
    _validate_shape_reference_schema(connection, path)
    _validate_protein_analysis_schema(connection, path)


def _validate_integrity(connection, path: Path) -> None:  # type: ignore[no-untyped-def]
    results = tuple(str(value) for value in connection.execute(text("PRAGMA integrity_check")).scalars())

    if results != ("ok",):
        raise ProjectDatabaseIntegrityError(f"Project database failed its integrity check: {path}", path=path, results=results)


def _user_tables(connection) -> set[str]:  # type: ignore[no-untyped-def]
    return set(
        connection.execute(
            text(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        ).scalars()
    )


def _read_revision(connection, path: Path) -> str:  # type: ignore[no-untyped-def]
    try:
        revisions = tuple(connection.execute(text("SELECT version_num FROM alembic_version")).scalars())

    except SQLAlchemyError as error:
        raise MalformedProjectDatabaseRevisionError(f"Project database has a malformed Alembic revision table: {path}", path=path) from error

    if len(revisions) != 1 or not isinstance(revisions[0], str) or not revisions[0].strip():
        raise MalformedProjectDatabaseRevisionError(f"Project database must contain exactly one Alembic revision: {path}", path=path, found_revisions=revisions)

    return revisions[0]


def _validate_revision(connection, path: Path, migration_directory: Path | None) -> None:
    revision = _read_revision(connection, path)

    if revision == EXPECTED_PROJECT_DATABASE_REVISION:
        return
    
    if revision in bundled_revisions(migration_config(migration_directory)):
        raise OutdatedProjectDatabaseError(f"Project database is outdated (found {revision}, expected " f"{EXPECTED_PROJECT_DATABASE_REVISION}): {path}", path=path, found_revisions=(revision,))
    
    raise IncompatibleProjectDatabaseError(f"This project may require a newer version of ORBA (unrecognized revision {revision}): {path}", path=path, found_revisions=(revision,))


def _validate_registered_image_schema(connection, path: Path) -> None:  # type: ignore[no-untyped-def]
    try:
        connection.execute(
            text(
                "SELECT image_id, original_path, display_name, content_sha256, "
                "file_size_bytes, width_px, height_px, image_format, registered_at "
                "FROM registered_images LIMIT 1"
            )
        ).first()
    except SQLAlchemyError as error:
        raise ProjectDatabaseSchemaMismatchError(f"Project database registered-image schema is incompatible: {path}", path=path) from error


def _validate_segmentation_schema(connection, path: Path) -> None:  # type: ignore[no-untyped-def]
    try:
        connection.execute(
            text(
                "SELECT job_id, image_id, strategy_name, status, created_at, "
                "started_at, completed_at, error_message, settings_json, "
                "visualization_path FROM segmentation_jobs LIMIT 1"
            )
        ).first()
        connection.execute(
            text(
                "SELECT candidate_id, job_id, contour_json, confidence, source, "
                "area_px, created_at FROM segmentation_candidates LIMIT 1"
            )
        ).first()
    except SQLAlchemyError as error:
        raise ProjectDatabaseSchemaMismatchError(
            f"Project database segmentation schema is incompatible: {path}",
            path=path,
        ) from error


def _validate_alignment_schema(connection, path: Path) -> None:
    try:
        connection.execute(text(
            "SELECT job_id, source_sha256, generation, algorithm_version, settings_json, "
            "reference_json, reference_mode, canvas_size, created_at, updated_at "
            "FROM alignment_collections LIMIT 1"
        )).first()
        connection.execute(text(
            "SELECT candidate_id, job_id, center_x, center_y, automatic_angle, "
            "translation_x, translation_y, manual_correction, manual_override, quality, "
            "diagnostics_json, revision, automatic_reflected, manual_reflection_override, created_at, updated_at FROM candidate_alignments LIMIT 1"
        )).first()
    except SQLAlchemyError as error:
        raise ProjectDatabaseSchemaMismatchError("Project alignment schema is incompatible", path=path) from error


def _validate_shape_reference_schema(connection, path: Path) -> None:
    try:
        connection.execute(text(
            "SELECT shape_id, job_id, geometry_fingerprint, provenance_fingerprint, metadata_json, "
            "artifact_path, artifact_sha256 FROM average_shapes LIMIT 1")).first()
        connection.execute(text(
            "SELECT map_id, job_id, shape_id, grid_json, preferences_json, review_json, revision, "
            "created_at, updated_at FROM binding_site_maps LIMIT 1")).first()
        connection.execute(text(
            "SELECT site_id, map_id, number, x, y, radius, creation_mode, positioning_json, created_at, updated_at "
            "FROM binding_sites LIMIT 1")).first()
    except SQLAlchemyError as error:
        raise ProjectDatabaseSchemaMismatchError("Project shape-reference schema is incompatible", path=path) from error


def _validate_protein_analysis_schema(connection, path: Path) -> None:
    try:
        for table, columns in (
            ("protein_analysis_runs", "analysis_id, job_id, image_id, created_at, input_fingerprint, settings_json, manifest_json, artifact_sha256, review_revision"),
            ("protein_candidate_results", "analysis_id, candidate_id, candidate_number, result_json"),
            ("protein_site_measurements", "analysis_id, candidate_id, site_id, score, result_json"),
            ("protein_manual_particle_presence", "analysis_id, candidate_id, site_id"),
            ("automatic_occupancy_results", "job_id, image_id, created_at, input_fingerprint, manifest_json, result_json"),
            ("protein_site_assessments", "analysis_id, candidate_id, site_id, assessment, note, unblinded, updated_at"),
            ("protein_orientation_reviews", "analysis_id, candidate_id, acknowledged, pose_fingerprint, updated_at"),
        ):
            connection.execute(text(f"SELECT {columns} FROM {table} LIMIT 1")).first()
    except SQLAlchemyError as error:
        raise ProjectDatabaseSchemaMismatchError("Project protein-analysis schema is incompatible", path=path) from error
