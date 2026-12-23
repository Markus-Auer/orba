from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import Any

from orba.application.segmentation_ports import (
    InvalidSegmentationConfigurationError, SamExemplarBox, SamExemplarRefinement,
    SamExemplarRefinementOutcome, SamRoiMode, validate_sam_exemplar_box,
)

from orba.domain.repositories import (ImageRepository, SegmentationCandidateRepository, SegmentationJobRepository,)
from orba.domain.segmentation import (Point, SegmentationCandidate, SegmentationJob, SegmentationJobStatus,)


@dataclass(frozen=True)
class SegmentationJobSummary:
    job_id: str
    image_id: str
    strategy_name: str
    status: SegmentationJobStatus
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    error_message: str | None
    visualization_path: str | None


@dataclass(frozen=True)
class SegmentationCandidateDetails:
    candidate_id: str
    job_id: str
    contour_points: tuple[Point, ...]
    confidence: float
    source: str
    area_px: float
    created_at: datetime


@dataclass(frozen=True)
class SegmentationStatistics:
    candidate_count: int
    average_confidence: float | None
    minimum_area_px: float | None
    maximum_area_px: float | None


@dataclass(frozen=True)
class SegmentationResultDetails:
    job: SegmentationJobSummary
    settings: dict[str, Any]
    candidates: tuple[SegmentationCandidateDetails, ...]
    statistics: SegmentationStatistics


class ListSegmentationJobs:
    def __init__(self, image_repository: ImageRepository, job_repository: SegmentationJobRepository) -> None:
        self._image_repository = image_repository
        self._job_repository = job_repository

    def handle(self, image_id: str) -> tuple[SegmentationJobSummary, ...]:
        if self._image_repository.get(image_id) is None:
            raise ValueError(f"Registered image not found: {image_id}")

        jobs = sorted(
            self._job_repository.list_for_image(image_id),
            key=lambda job: job.job_id,
        )
        jobs.sort(key=lambda job: job.created_at, reverse=True)

        return tuple(_to_job_summary(job) for job in jobs)


class GetSegmentationResult:
    def __init__(self, job_repository: SegmentationJobRepository, candidate_repository: SegmentationCandidateRepository) -> None:
        self._job_repository = job_repository
        self._candidate_repository = candidate_repository

    def handle(self, job_id: str) -> SegmentationResultDetails:
        job = self._job_repository.get(job_id)

        if job is None:
            raise ValueError(f"Segmentation job not found: {job_id}")

        return _to_result_details(job, self._candidate_repository)


class GetLatestCompletedSegmentationResult:
    def __init__(
        self,
        image_repository: ImageRepository,
        job_repository: SegmentationJobRepository,
        candidate_repository: SegmentationCandidateRepository,
    ) -> None:
        self._image_repository = image_repository
        self._job_repository = job_repository
        self._candidate_repository = candidate_repository

    def handle(self, image_id: str) -> SegmentationResultDetails | None:
        if self._image_repository.get(image_id) is None:
            raise ValueError(f"Registered image not found: {image_id}")

        completed_jobs = _recent_completed_jobs(self._job_repository, image_id)
        if not completed_jobs:
            return None
        return _to_result_details(completed_jobs[0], self._candidate_repository)


@dataclass(frozen=True)
class SavedSamExemplar:
    box: SamExemplarBox
    refinement: SamExemplarRefinement | None = None


def latest_saved_sam_exemplar(repo: SegmentationJobRepository, image_id: str, *,
                              source_sha256: str, roi_mode: SamRoiMode,
                              preprocessor_version: int) -> SavedSamExemplar | None:
    for job in _recent_completed_jobs(repo, image_id):
        settings = job.settings or {}
        exemplar = settings.get("sam_exemplar")
        preprocessing = settings.get("preprocessing")
        if (not isinstance(exemplar, dict) or exemplar.get("source_sha256") != source_sha256
                or not isinstance(preprocessing, dict) or preprocessing.get("roi_mode") != roi_mode.value
                or preprocessing.get("preprocessor_version") != preprocessor_version):
            continue
        try:
            box = validate_sam_exemplar_box(exemplar.get("source_box_xyxy"))
        except (InvalidSegmentationConfigurationError, OverflowError):
            continue
        return SavedSamExemplar(box, _read_exemplar_refinement(exemplar.get("refinement"), box))
    return None


def _read_exemplar_refinement(
    metadata: object, effective_box: SamExemplarBox,
) -> SamExemplarRefinement | None:
    if not isinstance(metadata, dict):
        return None
    try:
        original = validate_sam_exemplar_box(metadata["original_box_xyxy"])
        refined_value = metadata["refined_box_xyxy"]
        refined = validate_sam_exemplar_box(refined_value) if refined_value is not None else None
        outcome = SamExemplarRefinementOutcome(metadata["outcome"])
        version = metadata["version"]
        applied = metadata["applied"]
        parameters = metadata["parameters"]
        measurements = metadata["measurements"]
    except (KeyError, ValueError, OverflowError):
        return None

    if (type(version) is not int or version < 1 or type(applied) is not bool
            or (outcome is SamExemplarRefinementOutcome.REFINED) != (refined is not None)
            or effective_box != (refined if applied else original)):
        return None
    if refined is not None and (
        refined == original or refined[0] < original[0] or refined[1] < original[1]
        or refined[2] > original[2] or refined[3] > original[3]
    ):
        return None
    for values in (parameters, measurements):
        if not isinstance(values, dict) or not all(
            isinstance(key, str)
            and (type(value) is int or (type(value) is float and isfinite(value)))
            for key, value in values.items()
        ):
            return None
    return SamExemplarRefinement(original, refined, outcome, version, parameters, measurements)


def _recent_completed_jobs(repo: SegmentationJobRepository, image_id: str) -> list[SegmentationJob]:
    jobs = [job for job in repo.list_for_image(image_id) if job.status is SegmentationJobStatus.COMPLETED]
    jobs.sort(key=lambda job: job.job_id)
    jobs.sort(
        key=lambda job: (job.completed_at is not None, job.completed_at or job.created_at, job.created_at),
        reverse=True,
    )
    return jobs


def _to_result_details(
    job: SegmentationJob,
    candidate_repository: SegmentationCandidateRepository,
) -> SegmentationResultDetails:
    candidates = tuple(
        _to_candidate_details(candidate)
        for candidate in candidate_repository.list_for_job(job.job_id)
    )

    return SegmentationResultDetails(
        job=_to_job_summary(job),
        settings=deepcopy(job.settings or {}),
        candidates=candidates,
        statistics=_statistics(candidates),
    )


def _to_job_summary(job: SegmentationJob) -> SegmentationJobSummary:
    return SegmentationJobSummary(
        job_id=job.job_id,
        image_id=job.image_id,
        strategy_name=job.strategy_name,
        status=job.status,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        error_message=job.error_message,
        visualization_path=job.visualization_path,
    )


def _to_candidate_details(candidate: SegmentationCandidate) -> SegmentationCandidateDetails:
    return SegmentationCandidateDetails(
        candidate_id=candidate.candidate_id,
        job_id=candidate.job_id,
        contour_points=tuple(candidate.contour_points),
        confidence=candidate.confidence,
        source=candidate.source,
        area_px=candidate.area_px,
        created_at=candidate.created_at,
    )


def _statistics(candidates: tuple[SegmentationCandidateDetails, ...]) -> SegmentationStatistics:
    if not candidates:
        return SegmentationStatistics(candidate_count=0, average_confidence=None, minimum_area_px=None, maximum_area_px=None)

    confidences = [candidate.confidence for candidate in candidates]
    areas = [candidate.area_px for candidate in candidates]

    return SegmentationStatistics(candidate_count=len(candidates), average_confidence=sum(confidences) / len(confidences), minimum_area_px=min(areas), maximum_area_px=max(areas))
