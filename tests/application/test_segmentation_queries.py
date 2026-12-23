from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from orba.application.segmentation_ports import SamRoiMode
from orba.application.segmentation_queries import (
    GetLatestCompletedSegmentationResult,
    GetSegmentationResult,
    ListSegmentationJobs,
    latest_saved_sam_exemplar,
)
from orba.domain.images import RegisteredImage
from orba.domain.segmentation import (
    SegmentationCandidate,
    SegmentationJob,
    SegmentationJobStatus,
)


NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


class InMemoryImageRepository:
    def __init__(self, images: list[RegisteredImage]) -> None:
        self.images = images

    def add(self, image: RegisteredImage) -> None:
        self.images.append(image)

    def get(self, image_id: str) -> RegisteredImage | None:
        return next((image for image in self.images if image.image_id == image_id), None)

    def list(self) -> list[RegisteredImage]:
        return list(self.images)


class InMemoryJobRepository:
    def __init__(self, jobs: list[SegmentationJob]) -> None:
        self.jobs = jobs

    def add(self, job: SegmentationJob) -> None:
        self.jobs.append(job)

    def get(self, job_id: str) -> SegmentationJob | None:
        return next((job for job in self.jobs if job.job_id == job_id), None)

    def list_for_image(self, image_id: str) -> list[SegmentationJob]:
        return [job for job in self.jobs if job.image_id == image_id]

    def update(self, job: SegmentationJob) -> None:
        raise NotImplementedError


class InMemoryCandidateRepository:
    def __init__(self, candidates: list[SegmentationCandidate]) -> None:
        self.candidates = candidates

    def add_many(self, candidates: list[SegmentationCandidate]) -> None:
        self.candidates.extend(candidates)

    def list_for_job(self, job_id: str) -> list[SegmentationCandidate]:
        return [candidate for candidate in self.candidates if candidate.job_id == job_id]


def test_list_jobs_validates_image_and_returns_newest_first() -> None:
    image = _image()
    older = _job("job-old", created_at=NOW)
    newer = _job("job-new", created_at=NOW + timedelta(hours=1), status=SegmentationJobStatus.FAILED, error_message="SAM unavailable", visualization_path="/artifacts/overlay.png")

    result = ListSegmentationJobs(
        InMemoryImageRepository([image]), InMemoryJobRepository([older, newer])
    ).handle(image.image_id)

    assert isinstance(result, tuple)
    assert [job.job_id for job in result] == ["job-new", "job-old"]
    assert result[0].status is SegmentationJobStatus.FAILED
    assert result[0].error_message == "SAM unavailable"
    assert result[0].visualization_path == "/artifacts/overlay.png"


def test_list_jobs_returns_empty_tuple_for_known_image_without_jobs() -> None:
    result = ListSegmentationJobs(
        InMemoryImageRepository([_image()]), InMemoryJobRepository([])
    ).handle("image-1")

    assert result == ()


def test_list_jobs_rejects_unknown_image() -> None:
    with pytest.raises(ValueError, match="Registered image not found: missing"):
        ListSegmentationJobs(
            InMemoryImageRepository([]), InMemoryJobRepository([])
        ).handle("missing")


@pytest.mark.parametrize("invalid_field, invalid_value", [
    ("original_box_xyxy", [5, 6, 8, 8]),
    ("refined_box_xyxy", [5, 5, 6, 6]),
    ("applied", False),
    ("measurements", {"contrast": float("nan")}),
])
def test_saved_exemplar_keeps_effective_box_with_invalid_refinement(invalid_field, invalid_value):
    effective = [3, 4, 8, 9]
    refinement = {
        "original_box_xyxy": [1, 2, 10, 11],
        "refined_box_xyxy": effective,
        "applied": True,
        "outcome": "refined",
        "version": 1,
        "parameters": {},
        "measurements": {},
        invalid_field: invalid_value,
    }
    job = _job("job-1", created_at=NOW, settings={
        "sam_exemplar": {"source_box_xyxy": effective, "source_sha256": "source", "refinement": refinement},
        "preprocessing": {"roi_mode": "automatic", "preprocessor_version": 3},
    })

    saved = latest_saved_sam_exemplar(
        InMemoryJobRepository([job]), job.image_id,
        source_sha256="source", roi_mode=SamRoiMode.AUTOMATIC, preprocessor_version=3,
    )

    assert saved.box == tuple(effective)
    assert saved.refinement is None


def test_get_result_maps_candidates_statistics_and_defensively_copies_data() -> None:
    settings = {"filtering": {"min_confidence": 0.5}}
    job = _job("job-1", created_at=NOW, settings=settings)
    candidates = [
        _candidate("candidate-1", confidence=0.8, width=4, height=2),
        _candidate("candidate-2", confidence=0.6, width=2, height=2),
    ]

    result = GetSegmentationResult(
        InMemoryJobRepository([job]), InMemoryCandidateRepository(candidates)
    ).handle(job.job_id)

    assert isinstance(result.candidates, tuple)
    assert result.candidates[0].contour_points == ((0, 0), (4, 0), (4, 2), (0, 2))
    assert result.statistics.candidate_count == 2
    assert result.statistics.average_confidence == pytest.approx(0.7)
    assert result.statistics.minimum_area_px == 4.0
    assert result.statistics.maximum_area_px == 8.0

    result.settings["filtering"]["min_confidence"] = 0.9
    assert job.settings == {"filtering": {"min_confidence": 0.5}}


def test_get_result_returns_empty_statistics() -> None:
    job = _job("job-1", created_at=NOW)

    result = GetSegmentationResult(
        InMemoryJobRepository([job]), InMemoryCandidateRepository([])
    ).handle(job.job_id)

    assert result.candidates == ()
    assert result.statistics.candidate_count == 0
    assert result.statistics.average_confidence is None
    assert result.statistics.minimum_area_px is None
    assert result.statistics.maximum_area_px is None


def test_get_result_rejects_unknown_job() -> None:
    with pytest.raises(ValueError, match="Segmentation job not found: missing"):
        GetSegmentationResult(
            InMemoryJobRepository([]), InMemoryCandidateRepository([])
        ).handle("missing")


def test_latest_completed_result_returns_none_without_jobs() -> None:
    image = _image()

    result = GetLatestCompletedSegmentationResult(
        InMemoryImageRepository([image]),
        InMemoryJobRepository([]),
        InMemoryCandidateRepository([]),
    ).handle(image.image_id)

    assert result is None


def test_latest_completed_result_returns_only_completed_job_with_candidates() -> None:
    image = _image()
    job = _job("job-completed", created_at=NOW)
    candidate = replace(_candidate("candidate-1", confidence=0.8, width=4, height=2), job_id=job.job_id)

    result = GetLatestCompletedSegmentationResult(
        InMemoryImageRepository([image]),
        InMemoryJobRepository([job]),
        InMemoryCandidateRepository([candidate]),
    ).handle(image.image_id)

    assert result is not None
    assert result.job.job_id == job.job_id
    assert [item.candidate_id for item in result.candidates] == [candidate.candidate_id]


def test_latest_completed_result_uses_completion_time_and_ignores_newer_failure() -> None:
    image = _image()
    newest_created = _job(
        "job-created-last",
        created_at=NOW + timedelta(hours=3),
        status=SegmentationJobStatus.FAILED,
        error_message="failed",
    )
    completed_first = replace(
        _job("job-completed-first", created_at=NOW + timedelta(hours=2)),
        completed_at=NOW + timedelta(hours=2),
    )
    completed_last = replace(
        _job("job-completed-last", created_at=NOW),
        completed_at=NOW + timedelta(hours=4),
    )

    result = GetLatestCompletedSegmentationResult(
        InMemoryImageRepository([image]),
        InMemoryJobRepository(
            [newest_created, completed_first, completed_last]
        ),
        InMemoryCandidateRepository([]),
    ).handle(image.image_id)

    assert result is not None
    assert result.job.job_id == completed_last.job_id


def test_latest_completed_result_returns_none_when_only_failed_jobs_exist() -> None:
    image = _image()
    failed = _job(
        "job-failed",
        created_at=NOW,
        status=SegmentationJobStatus.FAILED,
        error_message="failed",
    )

    result = GetLatestCompletedSegmentationResult(
        InMemoryImageRepository([image]),
        InMemoryJobRepository([failed]),
        InMemoryCandidateRepository([]),
    ).handle(image.image_id)

    assert result is None


def test_latest_completed_zero_candidate_job_is_a_valid_result() -> None:
    image = _image()
    job = _job("job-empty", created_at=NOW)

    result = GetLatestCompletedSegmentationResult(
        InMemoryImageRepository([image]),
        InMemoryJobRepository([job]),
        InMemoryCandidateRepository([]),
    ).handle(image.image_id)

    assert result is not None
    assert result.job.job_id == job.job_id
    assert result.statistics.candidate_count == 0


def test_latest_completed_result_has_stable_ties_and_deprioritizes_missing_completion_time() -> None:
    image = _image()
    same_time = NOW + timedelta(hours=1)
    job_b = replace(
        _job("job-b", created_at=NOW),
        completed_at=same_time,
    )
    job_a = replace(
        _job("job-a", created_at=NOW),
        completed_at=same_time,
    )
    missing_completion = replace(
        _job("job-created-later", created_at=NOW + timedelta(days=1)),
        completed_at=None,
    )

    result = GetLatestCompletedSegmentationResult(
        InMemoryImageRepository([image]),
        InMemoryJobRepository([job_b, missing_completion, job_a]),
        InMemoryCandidateRepository([]),
    ).handle(image.image_id)

    assert result is not None
    assert result.job.job_id == job_a.job_id


def test_latest_completed_result_isolated_by_image_and_rejects_unknown_image() -> None:
    image = _image()
    other_image = replace(image, image_id="image-2", display_name="other.png")
    own_job = _job("job-own", created_at=NOW, image_id=image.image_id)
    other_job = _job(
        "job-other",
        created_at=NOW + timedelta(days=1),
        image_id=other_image.image_id,
    )
    handler = GetLatestCompletedSegmentationResult(
        InMemoryImageRepository([image, other_image]),
        InMemoryJobRepository([other_job, own_job]),
        InMemoryCandidateRepository([]),
    )

    result = handler.handle(image.image_id)

    assert result is not None
    assert result.job.job_id == own_job.job_id
    with pytest.raises(ValueError, match="Registered image not found: missing"):
        handler.handle("missing")


def _image() -> RegisteredImage:
    return RegisteredImage(
        image_id="image-1", original_path="/images/sample.png", display_name="sample.png",
        content_sha256="a" * 64, file_size_bytes=10, width_px=20, height_px=10,
        image_format="png", registered_at=NOW,
    )


def _job(
    job_id: str,
    *,
    created_at: datetime,
    status: SegmentationJobStatus = SegmentationJobStatus.COMPLETED,
    error_message: str | None = None,
    visualization_path: str | None = None,
    settings: dict | None = None,
    image_id: str = "image-1",
) -> SegmentationJob:
    return SegmentationJob(
        job_id=job_id, image_id=image_id, strategy_name="sam", status=status,
        created_at=created_at, started_at=created_at, completed_at=created_at,
        error_message=error_message, settings=settings or {"version": 1},
        visualization_path=visualization_path,
    )


def _candidate(
    candidate_id: str, *, confidence: float, width: int, height: int
) -> SegmentationCandidate:
    return SegmentationCandidate(
        candidate_id=candidate_id, job_id="job-1",
        contour_points=((0, 0), (width, 0), (width, height), (0, height)),
        confidence=confidence, source="sam", area_px=float(width * height), created_at=NOW,
    )
