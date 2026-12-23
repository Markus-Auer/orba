from __future__ import annotations

import pytest

from orba.domain.images import utc_now
from orba.domain.segmentation import (
    SegmentationCandidate,
    SegmentationJob,
    SegmentationJobStatus,
    polygon_area,
)


def test_rejects_contours_with_too_few_points() -> None:
    with pytest.raises(ValueError, match="at least three points"):
        SegmentationCandidate.create(
            job_id="job-1",
            contour_points=[(0, 0), (1, 1)],
            confidence=0.5,
            source="mock",
        )


def test_rejects_negative_contour_points() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        SegmentationCandidate.create(
            job_id="job-1",
            contour_points=[(0, 0), (-1, 0), (0, 1)],
            confidence=0.5,
            source="mock",
        )


def test_polygon_area_for_rectangle() -> None:
    assert polygon_area(((0, 0), (4, 0), (4, 3), (0, 3))) == 12.0


def test_job_status_transitions() -> None:
    job = SegmentationJob.create(image_id="image-1", strategy_name="mock", settings={"version": 1})
    running = job.mark_running()
    completed = running.mark_completed()

    assert job.status is SegmentationJobStatus.PENDING
    assert running.status is SegmentationJobStatus.RUNNING
    assert running.started_at is not None
    assert completed.status is SegmentationJobStatus.COMPLETED
    assert completed.completed_at is not None


def test_only_pending_jobs_can_start() -> None:
    job = SegmentationJob(
        job_id="job-1",
        image_id="image-1",
        strategy_name="mock",
        status=SegmentationJobStatus.COMPLETED,
        created_at=utc_now(),
        completed_at=utc_now(),
        settings={},
    )
    with pytest.raises(ValueError, match="pending"):
        job.mark_running()
