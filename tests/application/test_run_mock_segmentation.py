from __future__ import annotations

from orba.application.run_mock_segmentation import (
    RunMockSegmentation,
    RunMockSegmentationCommand,
)
from orba.domain.images import RegisteredImage, utc_now
from orba.domain.segmentation import SegmentationJobStatus
from orba.infrastructure.mock_segmentation import MockSegmentationStrategy


class InMemoryImageRepository:
    def __init__(self, image: RegisteredImage) -> None:
        self.image = image

    def add(self, image: RegisteredImage) -> None:
        self.image = image

    def get(self, image_id: str) -> RegisteredImage | None:
        if image_id == self.image.image_id:
            return self.image
        return None

    def list(self) -> list[RegisteredImage]:
        return [self.image]


class InMemoryJobRepository:
    def __init__(self) -> None:
        self.jobs = {}

    def add(self, job) -> None:
        self.jobs[job.job_id] = job

    def get(self, job_id):
        return self.jobs.get(job_id)

    def list_for_image(self, image_id):
        return [job for job in self.jobs.values() if job.image_id == image_id]

    def update(self, job) -> None:
        self.jobs[job.job_id] = job


class InMemoryCandidateRepository:
    def __init__(self) -> None:
        self.candidates = []

    def add_many(self, candidates) -> None:
        self.candidates.extend(candidates)

    def list_for_job(self, job_id):
        return [candidate for candidate in self.candidates if candidate.job_id == job_id]


class FailingStrategy:
    name = "mock"
    settings = {"mock_strategy_version": 1}

    def segment(self, image, job_id):
        raise RuntimeError("segmentation failed")


def test_run_mock_segmentation_creates_completed_job_and_candidates() -> None:
    image = _image(width=100, height=80)
    image_repository = InMemoryImageRepository(image)
    job_repository = InMemoryJobRepository()
    candidate_repository = InMemoryCandidateRepository()
    handler = RunMockSegmentation(
        image_repository,
        job_repository,
        candidate_repository,
        MockSegmentationStrategy(),
    )

    result = handler.handle(RunMockSegmentationCommand(image_id=image.image_id))

    assert result.job.status is SegmentationJobStatus.COMPLETED
    assert result.job.started_at is not None
    assert result.job.completed_at is not None
    assert len(result.candidates) == 2
    assert candidate_repository.list_for_job(result.job.job_id) == result.candidates


def test_run_mock_segmentation_persists_failed_job() -> None:
    image = _image(width=100, height=80)
    job_repository = InMemoryJobRepository()
    handler = RunMockSegmentation(
        InMemoryImageRepository(image),
        job_repository,
        InMemoryCandidateRepository(),
        FailingStrategy(),
    )

    result = handler.handle(RunMockSegmentationCommand(image_id=image.image_id))

    assert result.job.status is SegmentationJobStatus.FAILED
    assert result.job.error_message == "segmentation failed"
    assert job_repository.get(result.job.job_id).status is SegmentationJobStatus.FAILED


def test_mock_segmentation_completes_with_zero_candidates_for_tiny_image() -> None:
    image = _image(width=2, height=2)
    candidate_repository = InMemoryCandidateRepository()
    result = RunMockSegmentation(
        InMemoryImageRepository(image),
        InMemoryJobRepository(),
        candidate_repository,
        MockSegmentationStrategy(),
    ).handle(RunMockSegmentationCommand(image_id=image.image_id))

    assert result.job.status is SegmentationJobStatus.COMPLETED
    assert result.candidates == []
    assert candidate_repository.list_for_job(result.job.job_id) == []


def _image(width: int, height: int) -> RegisteredImage:
    return RegisteredImage(
        image_id="image-1",
        original_path="/tmp/sample.png",
        display_name="sample.png",
        content_sha256="a" * 64,
        file_size_bytes=10,
        width_px=width,
        height_px=height,
        image_format="png",
        registered_at=utc_now(),
    )
