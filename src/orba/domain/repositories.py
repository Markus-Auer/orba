from __future__ import annotations

from typing import Protocol

from orba.domain.images import RegisteredImage
from orba.domain.segmentation import SegmentationCandidate, SegmentationJob


class ImageRepository(Protocol):
    def add(self, image: RegisteredImage) -> None:
        raise NotImplementedError

    def find_by_original_path(self, original_path: str) -> RegisteredImage | None:
        raise NotImplementedError

    def find_by_content_sha256(self, content_sha256: str) -> RegisteredImage | None:
        raise NotImplementedError

    def get(self, image_id: str) -> RegisteredImage | None:
        raise NotImplementedError

    def list(self) -> list[RegisteredImage]:
        raise NotImplementedError

    def update_original_path(self, image_id: str, new_path: str) -> None:
        raise NotImplementedError

    def remove(self, image_id: str) -> bool:
        raise NotImplementedError


class SegmentationJobRepository(Protocol):
    def add(self, job: SegmentationJob) -> None:
        raise NotImplementedError

    def get(self, job_id: str) -> SegmentationJob | None:
        raise NotImplementedError

    def list_for_image(self, image_id: str) -> list[SegmentationJob]:
        raise NotImplementedError

    def update(self, job: SegmentationJob) -> None:
        raise NotImplementedError


class SegmentationCandidateRepository(Protocol):
    def get(self, candidate_id: str) -> SegmentationCandidate | None:
        raise NotImplementedError

    def remove(self, job_id: str, candidate_id: str) -> bool:
        raise NotImplementedError

    def add_many(self, candidates: list[SegmentationCandidate]) -> None:
        raise NotImplementedError

    def list_for_job(self, job_id: str) -> list[SegmentationCandidate]:
        raise NotImplementedError
