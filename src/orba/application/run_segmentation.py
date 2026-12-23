from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
from pathlib import Path
from typing import Any

from orba.application.segmentation_ports import (
    InvalidSegmentationConfigurationError,
    SegmentationSourceMissingError,
    SegmentationSourceUnreadableError,
    SegmentationPreprocessingError,
    SegmentationRoiDetectionError,
    SegmentationStrategy,
    SegmentationVisualizationError,
    SegmentationVisualizationWriter,
)
from orba.application.sam_ports import (
    SamGatewayError,
    SamGridUnconfirmedError,
    SamInvalidResponseError,
    SamServerHttpError,
    SamServerTimeoutError,
    SamServerUnavailableError,
)

from orba.domain.repositories import (ImageRepository, SegmentationCandidateRepository, SegmentationJobRepository,)
from orba.domain.segmentation import SegmentationCandidate, SegmentationJob


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSegmentationCommand:
    image_id: str
    write_visualization: bool = False


class SegmentationFailureReason(str, Enum):
    SOURCE_MISSING = "source_missing"
    SOURCE_UNREADABLE = "source_unreadable"
    PREPROCESSING_FAILED = "preprocessing_failed"
    ROI_DETECTION_FAILED = "roi_detection_failed"
    VISUALIZATION_FAILED = "visualization_failed"
    SAM_SERVER_UNAVAILABLE = "sam_server_unavailable"
    SAM_SERVER_TIMEOUT = "sam_server_timeout"
    SAM_SERVER_ERROR = "sam_server_error"
    SAM_INVALID_RESPONSE = "sam_invalid_response"
    SAM_GRID_UNCONFIRMED = "sam_grid_unconfirmed"
    SAM_EXEMPLAR_INVALID = "sam_exemplar_invalid"
    EXECUTION_FAILED = "execution_failed"


@dataclass(frozen=True)
class RunSegmentationResult:
    job: SegmentationJob
    candidates: list[SegmentationCandidate]
    visualization_path: str | None = None
    failure_reason: SegmentationFailureReason | None = None


class RunSegmentation:
    def __init__(self, image_repository: ImageRepository, job_repository: SegmentationJobRepository, candidate_repository: SegmentationCandidateRepository, segmentation_strategy: SegmentationStrategy, visualization_writer: SegmentationVisualizationWriter | None = None, artifact_root: Path | None = None,) -> None:
        self._image_repository = image_repository
        self._job_repository = job_repository
        self._candidate_repository = candidate_repository
        self._segmentation_strategy = segmentation_strategy
        self._visualization_writer = visualization_writer
        self._artifact_root = artifact_root

    def handle(self, command: RunSegmentationCommand) -> RunSegmentationResult:
        image = self._image_repository.get(command.image_id)

        if image is None:
            raise ValueError(f"Registered image not found: {command.image_id}")

        job = SegmentationJob.create(image_id=image.image_id, strategy_name=self._segmentation_strategy.name, settings=self._job_settings(write_visualization=command.write_visualization),)
        self._job_repository.add(job)

        running_job = job.mark_running()
        self._job_repository.update(running_job)

        try:
            execution = self._segmentation_strategy.segment(image, running_job.job_id)
            candidates = execution.candidates
            running_job = running_job.with_settings(
                self._settings_with_runtime_metadata(
                    running_job.settings or {}, execution.runtime_metadata
                )
            )
            self._job_repository.update(running_job)
            visualization_path = self._write_visualization(command, image, running_job, candidates)
            self._candidate_repository.add_many(candidates)
            completed_job = running_job.with_visualization_path(visualization_path).mark_completed()

            self._job_repository.update(completed_job)
            return RunSegmentationResult(job=completed_job, candidates=candidates, visualization_path=visualization_path,)
        
        except Exception as error:
            if isinstance(error, SamGatewayError):
                logger.error(
                    "Segmentation service failure strategy=%s image_id=%s "
                    "job_id=%s reason=%s",
                    self._segmentation_strategy.name,
                    image.image_id,
                    running_job.job_id,
                    _failure_reason(error).value,
                )
            else:
                logger.exception(
                    "Segmentation failed strategy=%s image_id=%s job_id=%s",
                    self._segmentation_strategy.name,
                    image.image_id,
                    running_job.job_id,
                )
            failed_job = running_job.mark_failed(str(error))
            self._job_repository.update(failed_job)
            return RunSegmentationResult(
                job=failed_job,
                candidates=[],
                failure_reason=_failure_reason(error),
            )


    def _job_settings(self, *, write_visualization: bool) -> dict[str, Any]:
        settings = dict(self._segmentation_strategy.settings)
        settings["write_visualization"] = write_visualization
        return settings

    @staticmethod
    def _settings_with_runtime_metadata(
        settings: dict[str, Any], runtime_metadata: dict[str, object]
    ) -> dict[str, Any]:
        merged = dict(settings)
        merged.update(runtime_metadata)
        return merged


    def _write_visualization(self, command: RunSegmentationCommand, image, job: SegmentationJob, candidates: list[SegmentationCandidate],) -> str | None:        
        if not command.write_visualization:
            return None

        if self._visualization_writer is None or self._artifact_root is None:
            raise ValueError("Visualization requested but no visualization writer is configured")

        output_path = self._artifact_root / "segmentations" / job.job_id / "overlay.png"

        return str(self._visualization_writer.write(image=image, candidates=candidates, output_path=output_path,))


def _failure_reason(error: Exception) -> SegmentationFailureReason:
    if isinstance(error, InvalidSegmentationConfigurationError):
        return SegmentationFailureReason.SAM_EXEMPLAR_INVALID
    if isinstance(error, SegmentationSourceMissingError):
        return SegmentationFailureReason.SOURCE_MISSING
    if isinstance(error, SegmentationSourceUnreadableError):
        return SegmentationFailureReason.SOURCE_UNREADABLE
    if isinstance(error, SegmentationRoiDetectionError):
        return SegmentationFailureReason.ROI_DETECTION_FAILED
    if isinstance(error, SegmentationPreprocessingError):
        return SegmentationFailureReason.PREPROCESSING_FAILED
    if isinstance(error, SegmentationVisualizationError):
        return SegmentationFailureReason.VISUALIZATION_FAILED
    if isinstance(error, SamServerUnavailableError):
        return SegmentationFailureReason.SAM_SERVER_UNAVAILABLE
    if isinstance(error, SamServerTimeoutError):
        return SegmentationFailureReason.SAM_SERVER_TIMEOUT
    if isinstance(error, SamServerHttpError):
        return SegmentationFailureReason.SAM_SERVER_ERROR
    if isinstance(error, SamInvalidResponseError):
        return SegmentationFailureReason.SAM_INVALID_RESPONSE
    if isinstance(error, SamGridUnconfirmedError):
        return SegmentationFailureReason.SAM_GRID_UNCONFIRMED
    return SegmentationFailureReason.EXECUTION_FAILED
