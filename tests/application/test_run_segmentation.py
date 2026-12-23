from __future__ import annotations

from pathlib import Path

import pytest

from orba.application.run_segmentation import (
    RunSegmentation,
    RunSegmentationCommand,
    SegmentationFailureReason,
)
from orba.application.segmentation_ports import (
    SegmentationPreprocessingError,
    SegmentationRoiDetectionError,
    SegmentationStrategyResult,
    SegmentationVisualizationError,
)
from orba.domain.images import RegisteredImage, utc_now
from orba.domain.segmentation import SegmentationCandidate, SegmentationJobStatus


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


class FixedStrategy:
    name = "fixed"
    settings = {"version": 1}

    def segment(self, image, job_id):
        return SegmentationStrategyResult(
            candidates=[SegmentationCandidate.create(
                job_id=job_id,
                contour_points=[(0, 0), (2, 0), (2, 2), (0, 2)],
                confidence=0.9,
                source=self.name,
            )],
            runtime_metadata={"runtime": {"value": 2}},
        )


class RecordingVisualizationWriter:
    def write(self, *, image, candidates, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"visualization")
        return output_path


class FailingVisualizationWriter:
    def write(self, *, image, candidates, output_path: Path) -> Path:
        raise SegmentationVisualizationError("visualization failed")


class FailingPreprocessorStrategy:
    name = "sam"
    settings = {"version": 1, "preprocessing": {"roi_mode": "automatic"}}

    def __init__(self, error_type=SegmentationPreprocessingError):
        self._error_type = error_type

    def segment(self, image, job_id):
        raise self._error_type("scan region is ambiguous")


def test_run_segmentation_writes_visualization_path_when_requested(tmp_path: Path) -> None:
    image = _image()
    job_repository = InMemoryJobRepository()
    handler = RunSegmentation(
        InMemoryImageRepository(image),
        job_repository,
        InMemoryCandidateRepository(),
        FixedStrategy(),
        RecordingVisualizationWriter(),
        tmp_path,
    )

    result = handler.handle(RunSegmentationCommand(image_id=image.image_id, write_visualization=True))

    assert result.job.status is SegmentationJobStatus.COMPLETED
    assert result.visualization_path is not None
    assert Path(result.visualization_path).exists()
    assert job_repository.get(result.job.job_id).visualization_path == result.visualization_path
    assert result.job.settings == {
        "version": 1,
        "write_visualization": True,
        "runtime": {"value": 2},
    }


def test_visualization_failure_persists_failed_job_without_candidates(
    tmp_path: Path,
) -> None:
    image = _image()
    job_repository = InMemoryJobRepository()
    candidate_repository = InMemoryCandidateRepository()
    handler = RunSegmentation(
        InMemoryImageRepository(image),
        job_repository,
        candidate_repository,
        FixedStrategy(),
        FailingVisualizationWriter(),
        tmp_path,
    )

    result = handler.handle(
        RunSegmentationCommand(
            image_id=image.image_id, write_visualization=True
        )
    )

    assert result.job.status is SegmentationJobStatus.FAILED
    assert result.failure_reason is SegmentationFailureReason.VISUALIZATION_FAILED
    assert result.candidates == []
    assert candidate_repository.list_for_job(result.job.job_id) == []
    assert job_repository.get(result.job.job_id).status is SegmentationJobStatus.FAILED


@pytest.mark.parametrize("error_type,reason", [
    (SegmentationPreprocessingError, SegmentationFailureReason.PREPROCESSING_FAILED),
    (SegmentationRoiDetectionError, SegmentationFailureReason.ROI_DETECTION_FAILED),
])
def test_preprocessing_failure_has_typed_failure_reason(error_type, reason) -> None:
    image = _image()
    result = RunSegmentation(
        InMemoryImageRepository(image),
        InMemoryJobRepository(),
        InMemoryCandidateRepository(),
        FailingPreprocessorStrategy(error_type),
    ).handle(RunSegmentationCommand(image_id=image.image_id))

    assert result.job.status is SegmentationJobStatus.FAILED
    assert result.failure_reason is reason
    assert result.job.error_message == "scan region is ambiguous"
    assert result.job.settings["preprocessing"]["roi_mode"] == "automatic"


def _image() -> RegisteredImage:
    return RegisteredImage(
        image_id="image-1",
        original_path="/tmp/sample.png",
        display_name="sample.png",
        content_sha256="a" * 64,
        file_size_bytes=10,
        width_px=4,
        height_px=3,
        image_format="png",
        registered_at=utc_now(),
    )
