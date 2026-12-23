from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orba.infrastructure.project_initialization import upgrade_project_database

from orba.application.image_queries import (
    GetRegisteredImage,
    ListRegisteredImages,
)
from orba.application.segmentation_queries import (
    GetSegmentationResult,
    ListSegmentationJobs,
)
from orba.domain.images import RegisteredImage
from orba.domain.segmentation import (
    SegmentationCandidate,
    SegmentationJob,
    SegmentationJobStatus,
)
from orba.infrastructure.database import (
    create_session_factory,
    create_sqlite_engine,
)
from orba.infrastructure.sqlalchemy_repositories import (
    SqlAlchemyImageRepository,
    SqlAlchemySegmentationCandidateRepository,
    SqlAlchemySegmentationJobRepository,
)


NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_query_apis_read_persisted_images_jobs_candidates_and_statistics(
    tmp_path: Path,
) -> None:
    session_factory = _database(tmp_path)
    first = _image("image-1", "first.png", NOW)
    second = _image("image-2", "second.tif", NOW + timedelta(minutes=1), image_format="tif")
    older_job = _job("job-old", first.image_id, NOW, visualization_path=str(tmp_path / "overlay.png"))
    newer_job = _job(
        "job-new", first.image_id, NOW + timedelta(hours=1),
        status=SegmentationJobStatus.FAILED, error_message="SAM unavailable",
    )
    empty_job = _job("job-empty", second.image_id, NOW + timedelta(hours=2))
    candidates = [
        _candidate("candidate-1", older_job.job_id, confidence=0.9, width=4, height=3),
        _candidate("candidate-2", older_job.job_id, confidence=0.5, width=2, height=2),
    ]

    with session_factory() as session:
        image_repository = SqlAlchemyImageRepository(session)
        job_repository = SqlAlchemySegmentationJobRepository(session)
        candidate_repository = SqlAlchemySegmentationCandidateRepository(session)
        image_repository.add(first)
        image_repository.add(second)
        job_repository.add(older_job)
        job_repository.add(newer_job)
        job_repository.add(empty_job)
        candidate_repository.add_many(candidates)
        session.commit()

    with session_factory() as session:
        image_repository = SqlAlchemyImageRepository(session)
        job_repository = SqlAlchemySegmentationJobRepository(session)
        candidate_repository = SqlAlchemySegmentationCandidateRepository(session)

        images = ListRegisteredImages(image_repository).handle()
        details = GetRegisteredImage(image_repository).handle(second.image_id)
        jobs = ListSegmentationJobs(image_repository, job_repository).handle(first.image_id)
        result = GetSegmentationResult(job_repository, candidate_repository).handle(older_job.job_id)
        empty_result = GetSegmentationResult(job_repository, candidate_repository).handle(empty_job.job_id)

    assert [image.image_id for image in images] == [first.image_id, second.image_id]
    assert details.original_path == second.original_path
    assert details.image_format == "tif"
    assert [job.job_id for job in jobs] == [newer_job.job_id, older_job.job_id]
    assert jobs[0].status is SegmentationJobStatus.FAILED
    assert jobs[0].error_message == "SAM unavailable"
    assert jobs[1].visualization_path == str(tmp_path / "overlay.png")
    assert result.settings == {"filtering": {"min_confidence": 0.4}}
    assert [candidate.candidate_id for candidate in result.candidates] == [
        "candidate-1", "candidate-2"
    ]
    assert result.candidates[0].contour_points == ((0, 0), (4, 0), (4, 3), (0, 3))
    assert result.statistics.candidate_count == 2
    assert result.statistics.average_confidence == pytest.approx(0.7)
    assert result.statistics.minimum_area_px == 4.0
    assert result.statistics.maximum_area_px == 12.0
    assert empty_result.statistics.candidate_count == 0
    assert empty_result.statistics.average_confidence is None


def test_query_apis_distinguish_missing_records_from_empty_collections(
    tmp_path: Path,
) -> None:
    session_factory = _database(tmp_path)
    image = _image("image-1", "sample.png", NOW)

    with session_factory() as session:
        SqlAlchemyImageRepository(session).add(image)
        session.commit()

    with session_factory() as session:
        image_repository = SqlAlchemyImageRepository(session)
        job_repository = SqlAlchemySegmentationJobRepository(session)
        candidate_repository = SqlAlchemySegmentationCandidateRepository(session)

        assert ListSegmentationJobs(image_repository, job_repository).handle(image.image_id) == ()
        with pytest.raises(ValueError, match="Registered image not found: missing"):
            GetRegisteredImage(image_repository).handle("missing")
        with pytest.raises(ValueError, match="Registered image not found: missing"):
            ListSegmentationJobs(image_repository, job_repository).handle("missing")
        with pytest.raises(ValueError, match="Segmentation job not found: missing"):
            GetSegmentationResult(job_repository, candidate_repository).handle("missing")


def _database(tmp_path: Path):
    db_path = tmp_path / "analysis.sqlite3"
    upgrade_project_database(db_path, revision="head")
    return create_session_factory(create_sqlite_engine(db_path))


def _image(
    image_id: str,
    display_name: str,
    registered_at: datetime,
    *,
    image_format: str = "png",
) -> RegisteredImage:
    return RegisteredImage(
        image_id=image_id, original_path=f"/images/{display_name}", display_name=display_name,
        content_sha256="a" * 64, file_size_bytes=100, width_px=20, height_px=10,
        image_format=image_format, registered_at=registered_at,
    )


def _job(
    job_id: str,
    image_id: str,
    created_at: datetime,
    *,
    status: SegmentationJobStatus = SegmentationJobStatus.COMPLETED,
    error_message: str | None = None,
    visualization_path: str | None = None,
) -> SegmentationJob:
    return SegmentationJob(
        job_id=job_id, image_id=image_id, strategy_name="sam", status=status,
        created_at=created_at, started_at=created_at, completed_at=created_at,
        error_message=error_message, settings={"filtering": {"min_confidence": 0.4}},
        visualization_path=visualization_path,
    )


def _candidate(
    candidate_id: str,
    job_id: str,
    *,
    confidence: float,
    width: int,
    height: int,
) -> SegmentationCandidate:
    return SegmentationCandidate(
        candidate_id=candidate_id, job_id=job_id,
        contour_points=((0, 0), (width, 0), (width, height), (0, height)),
        confidence=confidence, source="sam", area_px=float(width * height), created_at=NOW,
    )
