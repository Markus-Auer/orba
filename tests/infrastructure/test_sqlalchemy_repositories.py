from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
from sqlalchemy import inspect, text

from orba.application.segmentation_queries import GetSegmentationResult
from orba.infrastructure.project_initialization import upgrade_project_database

from orba.domain.images import RegisteredImage, utc_now
from orba.domain.segmentation import SegmentationCandidate, SegmentationJob
from orba.infrastructure.database import create_session_factory, create_sqlite_engine
from orba.infrastructure.orm_models import RegisteredImageRecord
from orba.infrastructure.sqlalchemy_repositories import (
    SqlAlchemyImageRepository,
    SqlAlchemySegmentationCandidateRepository,
    SqlAlchemySegmentationJobRepository,
)


def test_repositories_round_trip_image_job_and_candidates(tmp_path: Path) -> None:
    db_path = tmp_path / "analysis.sqlite3"
    _migrate(db_path)
    engine = create_sqlite_engine(db_path)
    session_factory = create_session_factory(engine)

    with session_factory() as session:
        image_repository = SqlAlchemyImageRepository(session)
        job_repository = SqlAlchemySegmentationJobRepository(session)
        candidate_repository = SqlAlchemySegmentationCandidateRepository(session)
        image = _image()
        image_repository.add(image)
        job = SegmentationJob.create(image_id=image.image_id, strategy_name="sam", settings={"version": 1})
        job = job.with_visualization_path(str(tmp_path / "overlay.png"))
        job_repository.add(job)
        candidate = SegmentationCandidate.create(
            job_id=job.job_id,
            contour_points=[(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)],
            confidence=0.8,
            source="mock",
        )
        candidate_repository.add_many([candidate])
        session.commit()

    with session_factory() as session:
        image_repository = SqlAlchemyImageRepository(session)
        job_repository = SqlAlchemySegmentationJobRepository(session)
        candidate_repository = SqlAlchemySegmentationCandidateRepository(session)

        assert image_repository.get("image-1") == image
        assert image_repository.find_by_original_path(image.original_path) == image
        assert (
            image_repository.find_by_content_sha256(image.content_sha256) == image
        )
        assert image_repository.find_by_original_path("/missing.png") is None
        assert image_repository.find_by_content_sha256("b" * 64) is None
        assert job_repository.list_for_image("image-1")[0].job_id == job.job_id
        assert job_repository.list_for_image("image-1")[0].visualization_path == str(tmp_path / "overlay.png")
        persisted_candidate = candidate_repository.list_for_job(job.job_id)[0]
        assert persisted_candidate.contour_points == ((0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4))
        assert persisted_candidate.area_px == 12.0


@pytest.mark.parametrize("preprocessing", [
    {"preprocessor_version": 2, "region_extraction": {"extractor_version": 1}},
    {"preprocessor_version": 3, "roi_mode": "automatic", "alpha_handling": "opaque_roi_only"},
    {"preprocessor_version": 3, "roi_mode": "full_image", "alpha_handling": "composite_black"},
])
def test_preprocessing_provenance_round_trips_without_updating_historical_settings(
    tmp_path: Path, preprocessing: dict,
) -> None:
    db_path = tmp_path / "analysis.sqlite3"
    _migrate(db_path)
    engine = create_sqlite_engine(db_path)
    session_factory = create_session_factory(engine)
    settings = {
        "preprocessing": preprocessing,
        "preprocessing_result": {
            "roi": {"x": 0, "y": 0, "width": 10, "height": 10},
            "coordinate_transform": {"offset_x_px": 0, "offset_y_px": 0, "scale_x": 1.0, "scale_y": 1.0},
        },
    }
    with session_factory() as session:
        SqlAlchemyImageRepository(session).add(_image())
        job = SegmentationJob.create(image_id="image-1", strategy_name="sam", settings=settings)
        job = job.mark_running().mark_completed()
        SqlAlchemySegmentationJobRepository(session).add(job)
        session.commit()

    with session_factory() as session:
        jobs = SqlAlchemySegmentationJobRepository(session)
        assert jobs.get(job.job_id).settings == settings
        result = GetSegmentationResult(jobs, SqlAlchemySegmentationCandidateRepository(session)).handle(job.job_id)
        assert result.settings == settings
        result.settings["preprocessing"]["roi_mode"] = "changed_in_view"
        assert jobs.get(job.job_id).settings == settings
        if preprocessing["preprocessor_version"] == 2:
            assert "roi_mode" not in jobs.get(job.job_id).settings["preprocessing"]
    engine.dispose()


def test_alembic_migration_creates_expected_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "analysis.sqlite3"
    _migrate(db_path)
    engine = create_sqlite_engine(db_path)
    inspector = inspect(engine)

    assert set(inspector.get_table_names()) >= {
        "registered_images",
        "segmentation_jobs",
        "segmentation_candidates",
    }
    job_columns = {column["name"] for column in inspector.get_columns("segmentation_jobs")}
    assert "visualization_path" in job_columns


def test_job_and_candidate_listing_is_deterministic_and_isolated(tmp_path: Path) -> None:
    db_path = tmp_path / "analysis.sqlite3"
    _migrate(db_path)
    engine = create_sqlite_engine(db_path)
    session_factory = create_session_factory(engine)
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    first_image = _image()
    second_image = replace(
        first_image,
        image_id="image-2",
        original_path="/tmp/other.png",
        display_name="other.png",
        content_sha256="b" * 64,
    )
    job_b = replace(
        SegmentationJob.create(
            image_id=first_image.image_id,
            strategy_name="mock",
            settings={},
        ),
        job_id="job-b",
        created_at=timestamp,
    )
    job_a = replace(job_b, job_id="job-a")
    other_job = replace(job_b, job_id="job-other", image_id=second_image.image_id)
    candidate_b = replace(
        SegmentationCandidate.create(
            job_id=job_a.job_id,
            contour_points=[(0, 0), (2, 0), (2, 2), (0, 2)],
            confidence=0.8,
            source="mock",
        ),
        candidate_id="candidate-b",
        created_at=timestamp,
    )
    candidate_a = replace(candidate_b, candidate_id="candidate-a")
    other_candidate = replace(
        candidate_b,
        candidate_id="candidate-other",
        job_id=other_job.job_id,
    )

    with session_factory() as session:
        image_repository = SqlAlchemyImageRepository(session)
        job_repository = SqlAlchemySegmentationJobRepository(session)
        candidate_repository = SqlAlchemySegmentationCandidateRepository(session)
        image_repository.add(first_image)
        image_repository.add(second_image)
        job_repository.add(job_b)
        job_repository.add(job_a)
        job_repository.add(other_job)
        candidate_repository.add_many(
            [candidate_b, other_candidate, candidate_a]
        )
        session.commit()

    with session_factory() as session:
        job_repository = SqlAlchemySegmentationJobRepository(session)
        candidate_repository = SqlAlchemySegmentationCandidateRepository(session)
        assert [
            job.job_id
            for job in job_repository.list_for_image(first_image.image_id)
        ] == ["job-a", "job-b"]
        assert [
            job.job_id
            for job in job_repository.list_for_image(second_image.image_id)
        ] == ["job-other"]
        assert [
            candidate.candidate_id
            for candidate in candidate_repository.list_for_job(job_a.job_id)
        ] == ["candidate-a", "candidate-b"]

    engine.dispose()


def test_image_repository_remove_cascades_unloaded_graph_and_isolates_other_image(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "analysis.sqlite3"
    _migrate(db_path)
    engine = create_sqlite_engine(db_path)
    session_factory = create_session_factory(engine)
    first_image = _image()
    second_image = replace(
        first_image,
        image_id="image-2",
        original_path="/tmp/other.png",
        display_name="other.png",
        content_sha256="b" * 64,
    )
    first_job = replace(
        SegmentationJob.create(
            image_id=first_image.image_id,
            strategy_name="mock",
            settings={},
        ),
        job_id="job-1",
    )
    failed_job = replace(
        first_job,
        job_id="job-failed",
        status="failed",
        error_message="failed",
    )
    second_job = replace(
        first_job,
        job_id="job-2",
        image_id=second_image.image_id,
    )
    first_candidates = [
        replace(
            SegmentationCandidate.create(
                job_id=first_job.job_id,
                contour_points=[(0, 0), (2, 0), (0, 2)],
                confidence=0.8,
                source="mock",
            ),
            candidate_id=f"candidate-{index}",
        )
        for index in range(2)
    ]
    second_candidate = replace(
        first_candidates[0],
        candidate_id="candidate-other",
        job_id=second_job.job_id,
    )

    with session_factory() as session:
        image_repository = SqlAlchemyImageRepository(session)
        job_repository = SqlAlchemySegmentationJobRepository(session)
        candidate_repository = SqlAlchemySegmentationCandidateRepository(session)
        image_repository.add(first_image)
        image_repository.add(second_image)
        job_repository.add(first_job)
        job_repository.add(failed_job)
        job_repository.add(second_job)
        candidate_repository.add_many([*first_candidates, second_candidate])
        session.commit()

    with session_factory() as session:
        assert SqlAlchemyImageRepository(session).remove(first_image.image_id)
        session.flush()
        session.rollback()

    with engine.connect() as connection:
        assert connection.execute(
            text("SELECT COUNT(*) FROM registered_images")
        ).scalar_one() == 2
        assert connection.execute(
            text("SELECT COUNT(*) FROM segmentation_jobs")
        ).scalar_one() == 3
        assert connection.execute(
            text("SELECT COUNT(*) FROM segmentation_candidates")
        ).scalar_one() == 3

    with session_factory() as session:
        record = session.get(RegisteredImageRecord, first_image.image_id)
        assert record is not None
        assert "jobs" in inspect(record).unloaded
        assert SqlAlchemyImageRepository(session).remove(first_image.image_id)
        session.commit()

    with engine.connect() as connection:
        assert connection.execute(
            text(
                "SELECT COUNT(*) FROM registered_images WHERE image_id = :image_id"
            ),
            {"image_id": first_image.image_id},
        ).scalar_one() == 0
        assert connection.execute(
            text("SELECT COUNT(*) FROM segmentation_jobs WHERE image_id = :image_id"),
            {"image_id": first_image.image_id},
        ).scalar_one() == 0
        assert connection.execute(
            text(
                "SELECT COUNT(*) FROM segmentation_candidates "
                "WHERE job_id IN ('job-1', 'job-failed')"
            )
        ).scalar_one() == 0
        assert connection.execute(
            text(
                "SELECT COUNT(*) FROM segmentation_candidates "
                "WHERE candidate_id = 'candidate-other'"
            )
        ).scalar_one() == 1

    engine.dispose()


def _migrate(db_path: Path) -> None:
    upgrade_project_database(db_path, revision="head")


def _image() -> RegisteredImage:
    return RegisteredImage(
        image_id="image-1",
        original_path="/tmp/sample.png",
        display_name="sample.png",
        content_sha256="a" * 64,
        file_size_bytes=10,
        width_px=20,
        height_px=10,
        image_format="png",
        registered_at=utc_now(),
    )
