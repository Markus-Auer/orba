from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from orba.application.run_segmentation import (
    RunSegmentation,
    RunSegmentationCommand,
    SegmentationFailureReason,
)
from orba.application.segmentation_ports import (
    SegmentationRunConfiguration,
    SegmentationStrategyFactory,
    SegmentationStrategyName,
    SegmentationStrategySettings,
    SegmentationVisualizationWriter,
)
from orba.domain.repositories import (ImageRepository, SegmentationCandidateRepository, SegmentationJobRepository)
from orba.domain.segmentation import Point, SegmentationJobStatus


@dataclass(frozen=True)
class RunConfiguredSegmentationCommand:
    image_id: str
    configuration: SegmentationRunConfiguration


@dataclass(frozen=True)
class ConfiguredSegmentationCandidate:
    candidate_id: str
    contour_points: tuple[Point, ...]
    confidence: float
    source: str
    area_px: float
    created_at: datetime


@dataclass(frozen=True)
class RunConfiguredSegmentationResult:
    job_id: str
    image_id: str
    strategy_name: str
    status: SegmentationJobStatus
    candidates: tuple[ConfiguredSegmentationCandidate, ...]
    candidate_count: int
    error_message: str | None
    visualization_path: str | None
    failure_reason: SegmentationFailureReason | None


class RunConfiguredSegmentation:
    def __init__(self, image_repository: ImageRepository, job_repository: SegmentationJobRepository, candidate_repository: SegmentationCandidateRepository, strategy_factory: SegmentationStrategyFactory, visualization_writer: SegmentationVisualizationWriter | None = None, artifact_root: Path | None = None) -> None:
        self._image_repository = image_repository
        self._job_repository = job_repository
        self._candidate_repository = candidate_repository
        self._strategy_factory = strategy_factory
        self._visualization_writer = visualization_writer
        self._artifact_root = artifact_root

    def handle(self, command: RunConfiguredSegmentationCommand) -> RunConfiguredSegmentationResult:
        strategy_name, settings = _strategy_settings(command.configuration)
        strategy = self._strategy_factory.create(strategy_name, settings)
        handler = RunSegmentation(self._image_repository, self._job_repository, self._candidate_repository, strategy, self._visualization_writer, self._artifact_root)
        
        result = handler.handle(
            RunSegmentationCommand(
                image_id=command.image_id,
                write_visualization=command.configuration.write_visualization,
            )
        )

        candidates = tuple(
            ConfiguredSegmentationCandidate(
                candidate_id=candidate.candidate_id,
                contour_points=tuple(candidate.contour_points),
                confidence=candidate.confidence,
                source=candidate.source,
                area_px=candidate.area_px,
                created_at=candidate.created_at,
            )
            for candidate in result.candidates
        )

        return RunConfiguredSegmentationResult(
            job_id=result.job.job_id,
            image_id=result.job.image_id,
            strategy_name=result.job.strategy_name,
            status=result.job.status,
            candidates=candidates,
            candidate_count=len(candidates),
            error_message=result.job.error_message,
            visualization_path=result.visualization_path,
            failure_reason=result.failure_reason,
        )


def _strategy_settings(
    configuration: SegmentationRunConfiguration,
) -> tuple[SegmentationStrategyName, SegmentationStrategySettings]:
    return configuration.strategy, SegmentationStrategySettings(
        sam_server_url=configuration.sam_server_url or "",
        min_confidence=configuration.min_confidence,
        min_area_px=configuration.min_area_px,
        max_area_px=configuration.max_area_px,
        nms_enabled=configuration.nms_enabled,
        nms_iou_threshold=configuration.nms_iou_threshold,
        sam_roi_mode=configuration.sam_roi_mode,
        sam_points_per_side=configuration.sam_points_per_side,
        sam_exemplar_box=configuration.sam_exemplar_box,
        sam_exemplar_refinement=configuration.sam_exemplar_refinement,
    )
