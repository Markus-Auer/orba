from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from orba.domain.images import RegisteredImage
from orba.domain.repositories import ImageRepository


@dataclass(frozen=True)
class RegisteredImageSummary:
    image_id: str
    display_name: str
    width_px: int
    height_px: int
    image_format: str
    registered_at: datetime


@dataclass(frozen=True)
class RegisteredImageDetails:
    image_id: str
    display_name: str
    width_px: int
    height_px: int
    image_format: str
    registered_at: datetime
    original_path: str
    content_sha256: str
    file_size_bytes: int


class ListRegisteredImages:
    def __init__(self, image_repository: ImageRepository) -> None:
        self._image_repository = image_repository

    def handle(self) -> tuple[RegisteredImageSummary, ...]:
        return tuple(_to_summary(image) for image in self._image_repository.list())


class GetRegisteredImage:
    def __init__(self, image_repository: ImageRepository) -> None:
        self._image_repository = image_repository

    def handle(self, image_id: str) -> RegisteredImageDetails:
        image = self._image_repository.get(image_id)

        if image is None:
            raise ValueError(f"Registered image not found: {image_id}")

        return _to_details(image)


def _to_summary(image: RegisteredImage) -> RegisteredImageSummary:
    return RegisteredImageSummary(
        image_id=image.image_id,
        display_name=image.display_name,
        width_px=image.width_px,
        height_px=image.height_px,
        image_format=image.image_format,
        registered_at=image.registered_at,
    )


def _to_details(image: RegisteredImage) -> RegisteredImageDetails:
    return RegisteredImageDetails(
        image_id=image.image_id,
        display_name=image.display_name,
        width_px=image.width_px,
        height_px=image.height_px,
        image_format=image.image_format,
        registered_at=image.registered_at,
        original_path=image.original_path,
        content_sha256=image.content_sha256,
        file_size_bytes=image.file_size_bytes,
    )
