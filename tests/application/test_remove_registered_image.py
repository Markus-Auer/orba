from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from orba.application.remove_registered_image import (
    RegisteredImageNotFoundError,
    RemoveRegisteredImage,
    RemoveRegisteredImageCommand,
    SegmentationArtifactReference,
)
from orba.domain.images import RegisteredImage, utc_now
from orba.domain.segmentation import SegmentationJob


class InMemoryImageRepository:
    def __init__(self, images: list[RegisteredImage]) -> None:
        self.images = images

    def get(self, image_id: str) -> RegisteredImage | None:
        return next(
            (image for image in self.images if image.image_id == image_id),
            None,
        )

    def remove(self, image_id: str) -> bool:
        image = self.get(image_id)
        if image is None:
            return False
        self.images.remove(image)
        return True


class InMemoryJobRepository:
    def __init__(self, jobs: list[SegmentationJob]) -> None:
        self.jobs = jobs

    def list_for_image(self, image_id: str) -> list[SegmentationJob]:
        return [job for job in self.jobs if job.image_id == image_id]


def test_remove_image_without_jobs_preserves_other_image_and_source(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.png"
    original_bytes = b"research-source-contents"
    source.write_bytes(original_bytes)
    removed = _image("image-a", source)
    remaining = _image("image-b", tmp_path / "other.png")
    images = InMemoryImageRepository([removed, remaining])

    result = RemoveRegisteredImage(images, InMemoryJobRepository([])).handle(
        RemoveRegisteredImageCommand(removed.image_id)
    )

    assert result.image_id == removed.image_id
    assert result.removed_job_count == 0
    assert result.artifacts == ()
    assert images.images == [remaining]
    assert source.read_bytes() == original_bytes


def test_remove_collects_artifacts_from_all_runs() -> None:
    image = _image("image-a", Path("/research/source.png"))
    completed = replace(
        SegmentationJob.create(
            image_id=image.image_id,
            strategy_name="mock",
            settings={},
        ),
        job_id="job-completed",
        visualization_path="/artifacts/job-completed/overlay.png",
    )
    failed = replace(
        SegmentationJob.create(
            image_id=image.image_id,
            strategy_name="sam",
            settings={},
        ),
        job_id="job-failed",
    )
    another_completed = replace(
        completed,
        job_id="job-another",
        visualization_path="/artifacts/job-another/overlay.png",
    )
    images = InMemoryImageRepository([image])

    result = RemoveRegisteredImage(
        images,
        InMemoryJobRepository([completed, failed, another_completed]),
    ).handle(RemoveRegisteredImageCommand(image.image_id))

    assert result.removed_job_count == 3
    assert result.artifacts == (
        SegmentationArtifactReference(
            "job-completed", "/artifacts/job-completed/overlay.png"
        ),
        SegmentationArtifactReference(
            "job-another", "/artifacts/job-another/overlay.png"
        ),
    )
    assert images.images == []


def test_remove_unknown_image_raises_typed_error() -> None:
    with pytest.raises(RegisteredImageNotFoundError) as raised:
        RemoveRegisteredImage(
            InMemoryImageRepository([]),
            InMemoryJobRepository([]),
        ).handle(RemoveRegisteredImageCommand("missing"))

    assert raised.value.image_id == "missing"


def test_remove_detects_image_disappearing_before_repository_delete() -> None:
    image = _image("image-a", Path("/research/source.png"))

    class DisappearingImageRepository(InMemoryImageRepository):
        def remove(self, image_id: str) -> bool:
            return False

    with pytest.raises(RegisteredImageNotFoundError):
        RemoveRegisteredImage(
            DisappearingImageRepository([image]),
            InMemoryJobRepository([]),
        ).handle(RemoveRegisteredImageCommand(image.image_id))


def _image(image_id: str, source_path: Path) -> RegisteredImage:
    return RegisteredImage(
        image_id=image_id,
        original_path=str(source_path),
        display_name=source_path.name,
        content_sha256=("a" if image_id == "image-a" else "b") * 64,
        file_size_bytes=10,
        width_px=20,
        height_px=10,
        image_format="png",
        registered_at=utc_now(),
    )
