from __future__ import annotations

from pathlib import Path

import pytest

from orba.application.run_configured_segmentation import (
    RunConfiguredSegmentation,
    RunConfiguredSegmentationCommand,
)
from orba.application.segmentation_ports import (
    InvalidSegmentationConfigurationError,
    SamRoiMode,
    SegmentationRunConfiguration,
    SegmentationStrategyResult,
    SegmentationStrategyName,
)
from orba.domain.images import RegisteredImage, utc_now
from orba.domain.segmentation import (
    SegmentationCandidate,
    SegmentationJobStatus,
)


class InMemoryImageRepository:
    def __init__(self, image: RegisteredImage) -> None:
        self.image = image

    def add(self, image: RegisteredImage) -> None:
        self.image = image

    def get(self, image_id: str) -> RegisteredImage | None:
        return self.image if image_id == self.image.image_id else None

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


class RecordingFactory:
    def __init__(self, strategy=None) -> None:
        self.strategy = strategy or FixedStrategy()
        self.calls = []

    def create(self, strategy_name, settings):
        self.calls.append((strategy_name, settings))
        return self.strategy


class FixedStrategy:
    name = "fixed"
    settings = {"version": 1}

    def segment(self, image, job_id):
        return SegmentationStrategyResult(candidates=[
            SegmentationCandidate.create(
                job_id=job_id,
                contour_points=[(0, 0), (2, 0), (2, 2), (0, 2)],
                confidence=0.9,
                source=self.name,
            )
        ])


class FailingStrategy:
    name = "sam"
    settings = {"version": 1}

    def segment(self, image, job_id):
        raise RuntimeError("SAM unavailable")


class RecordingVisualizationWriter:
    def __init__(self) -> None:
        self.output_paths = []

    def write(self, *, image, candidates, output_path: Path) -> Path:
        self.output_paths.append(output_path)
        return output_path


@pytest.mark.parametrize("strategy_name", list(SegmentationStrategyName))
def test_selects_typed_strategy_name(strategy_name) -> None:
    factory = RecordingFactory()
    handler, _, _ = _handler(factory=factory)

    handler.handle(
        RunConfiguredSegmentationCommand(
            image_id="image-1",
            configuration=_configuration(
                strategy=strategy_name,
                write_visualization=False,
            ),
        )
    )

    assert factory.calls[0][0] is strategy_name


def test_maps_sam_settings() -> None:
    factory = RecordingFactory()
    handler, _, _ = _handler(factory=factory)

    handler.handle(
        RunConfiguredSegmentationCommand(
            image_id="image-1",
            configuration=_configuration(
                strategy=SegmentationStrategyName.SAM,
                sam_server_url="http://sam.test/",
                sam_roi_mode=SamRoiMode.FULL_IMAGE,
                min_confidence=0.6,
                min_area_px=12.5,
                max_area_px=None,
                nms_enabled=False,
                nms_iou_threshold=0.4,
                write_visualization=False,
            ),
        )
    )

    settings = factory.calls[0][1]
    assert settings.sam_server_url == "http://sam.test"
    assert settings.sam_roi_mode is SamRoiMode.FULL_IMAGE
    assert settings.min_confidence == 0.6
    assert settings.min_area_px == 12.5
    assert settings.max_area_px is None
    assert settings.nms_enabled is False
    assert settings.nms_iou_threshold == 0.4


def test_maps_max_area_and_immutable_result() -> None:
    factory = RecordingFactory()
    handler, job_repository, candidate_repository = _handler(factory=factory)

    result = handler.handle(
        RunConfiguredSegmentationCommand(
            image_id="image-1",
            configuration=_configuration(
                max_area_px=25.5,
                write_visualization=False,
            ),
        )
    )

    assert factory.calls[0][1].max_area_px == 25.5
    assert result.status is SegmentationJobStatus.COMPLETED
    assert result.candidate_count == 1
    assert result.candidates[0].contour_points == ((0, 0), (2, 0), (2, 2), (0, 2))
    assert result.error_message is None
    assert result.job_id in job_repository.jobs
    assert job_repository.get(result.job_id).job_id == result.job_id
    assert candidate_repository.list_for_job(result.job_id)[0].job_id == result.job_id


def test_writes_visualization_by_default_and_can_disable_it(tmp_path: Path) -> None:
    writer = RecordingVisualizationWriter()
    handler, _, _ = _handler(writer=writer, artifact_root=tmp_path)

    default_result = handler.handle(
        RunConfiguredSegmentationCommand(
            image_id="image-1",
            configuration=_configuration(),
        )
    )
    disabled_result = handler.handle(
        RunConfiguredSegmentationCommand(
            image_id="image-1",
            configuration=_configuration(write_visualization=False),
        )
    )

    assert default_result.visualization_path == str(writer.output_paths[0])
    assert disabled_result.visualization_path is None
    assert len(writer.output_paths) == 1


def test_maps_failed_delegated_result() -> None:
    handler, _, _ = _handler(factory=RecordingFactory(FailingStrategy()))

    result = handler.handle(
        RunConfiguredSegmentationCommand(
            image_id="image-1",
            configuration=_configuration(
                strategy=SegmentationStrategyName.SAM,
                write_visualization=False,
            ),
        )
    )

    assert result.status is SegmentationJobStatus.FAILED
    assert result.error_message == "SAM unavailable"
    assert result.candidates == ()
    assert result.candidate_count == 0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"strategy": "other"}, "Unknown segmentation strategy"),
        ({"sam_roi_mode": "other"}, "Unknown AFM scan region mode"),
        ({"sam_roi_mode": None}, "Unknown AFM scan region mode"),
        ({"strategy": "sam", "sam_points_per_side": 48}, "points_per_side"),
        ({"min_confidence": -0.1}, "Minimum mask score"),
        ({"min_confidence": 1.1}, "Minimum mask score"),
        ({"nms_iou_threshold": -0.1}, "NMS IoU threshold"),
        ({"nms_iou_threshold": 1.1}, "NMS IoU threshold"),
        ({"min_area_px": -1.0}, "Minimum area"),
        ({"min_area_px": 10.0, "max_area_px": 5.0}, "Maximum area"),
        (
            {
                "strategy": SegmentationStrategyName.SAM,
                "sam_server_url": "ftp://sam.test",
            },
            "HTTP or HTTPS",
        ),
        (
            {
                "strategy": SegmentationStrategyName.SAM,
                "sam_server_url": "https://user:secret@sam.test",
            },
            "credentials",
        ),
    ],
)
def test_validation_fails_before_factory_or_job_creation(changes, message) -> None:
    factory = RecordingFactory()
    handler, job_repository, _ = _handler(factory=factory)

    with pytest.raises(InvalidSegmentationConfigurationError, match=message):
        configuration = _configuration(**changes)
        handler.handle(
            RunConfiguredSegmentationCommand(
                image_id="image-1",
                configuration=configuration,
            )
        )

    assert factory.calls == []
    assert job_repository.jobs == {}


def test_roi_mode_defaults_and_string_normalization() -> None:
    assert SegmentationRunConfiguration().sam_roi_mode is SamRoiMode.AUTOMATIC
    assert _configuration(sam_roi_mode="full_image").sam_roi_mode is SamRoiMode.FULL_IMAGE
    assert _configuration(sam_roi_mode="automatic").sam_roi_mode is SamRoiMode.AUTOMATIC


def _configuration(**changes) -> SegmentationRunConfiguration:
    values = {
        "strategy": SegmentationStrategyName.MOCK,
        "sam_server_url": "http://127.0.0.1:8008",
        "min_confidence": 0.0,
        "min_area_px": 1.0,
        "max_area_px": None,
        "nms_enabled": True,
        "nms_iou_threshold": 0.3,
        "write_visualization": True,
        **changes,
    }
    return SegmentationRunConfiguration(**values)


def _handler(*, factory=None, writer=None, artifact_root=None):
    job_repository = InMemoryJobRepository()
    candidate_repository = InMemoryCandidateRepository()
    handler = RunConfiguredSegmentation(
        InMemoryImageRepository(_image()),
        job_repository,
        candidate_repository,
        factory or RecordingFactory(),
        writer,
        artifact_root,
    )
    return handler, job_repository, candidate_repository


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
