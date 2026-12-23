from __future__ import annotations

from dataclasses import dataclass

from orba.domain.repositories import (
    ImageRepository,
    SegmentationJobRepository,
)


class RegisteredImageNotFoundError(Exception):
    """The requested stable image ID is not registered in the project."""

    def __init__(self, image_id: str) -> None:
        super().__init__("The registered image does not exist")
        self.image_id = image_id


@dataclass(frozen=True)
class RemoveRegisteredImageCommand:
    image_id: str


@dataclass(frozen=True)
class SegmentationArtifactReference:
    job_id: str
    visualization_path: str


@dataclass(frozen=True)
class RemoveRegisteredImageResult:
    image_id: str
    removed_job_count: int
    artifacts: tuple[SegmentationArtifactReference, ...]


class RemoveRegisteredImage:
    def __init__(
        self,
        image_repository: ImageRepository,
        job_repository: SegmentationJobRepository,
    ) -> None:
        self._image_repository = image_repository
        self._job_repository = job_repository

    def handle(
        self, command: RemoveRegisteredImageCommand
    ) -> RemoveRegisteredImageResult:
        image = self._image_repository.get(command.image_id)
        if image is None:
            raise RegisteredImageNotFoundError(command.image_id)

        jobs = self._job_repository.list_for_image(command.image_id)
        artifacts = tuple(
            SegmentationArtifactReference(
                job_id=job.job_id,
                visualization_path=job.visualization_path,
            )
            for job in jobs
            if job.visualization_path is not None
        )

        if not self._image_repository.remove(command.image_id):
            raise RegisteredImageNotFoundError(command.image_id)

        return RemoveRegisteredImageResult(
            image_id=command.image_id,
            removed_job_count=len(jobs),
            artifacts=artifacts,
        )
