from __future__ import annotations

from datetime import datetime, timezone

import pytest

from orba.application.image_queries import (
    GetRegisteredImage,
    ListRegisteredImages,
)
from orba.domain.images import RegisteredImage


class InMemoryImageRepository:
    def __init__(self, images: list[RegisteredImage]) -> None:
        self.images = images

    def add(self, image: RegisteredImage) -> None:
        self.images.append(image)

    def get(self, image_id: str) -> RegisteredImage | None:
        return next((image for image in self.images if image.image_id == image_id), None)

    def list(self) -> list[RegisteredImage]:
        return list(self.images)


def test_list_registered_images_maps_summaries_in_repository_order() -> None:
    first = _image("image-1", "first.png", datetime(2026, 1, 1, tzinfo=timezone.utc))
    second = _image("image-2", "second.tif", datetime(2026, 1, 2, tzinfo=timezone.utc), image_format="tif")
    repository = InMemoryImageRepository([first, second])

    result = ListRegisteredImages(repository).handle()

    assert isinstance(result, tuple)
    assert [image.image_id for image in result] == ["image-1", "image-2"]
    assert result[0].display_name == "first.png"
    assert result[0].width_px == 20
    assert result[0].height_px == 10
    assert result[1].image_format == "tif"


def test_get_registered_image_returns_complete_details() -> None:
    image = _image("image-1", "sample.png", datetime(2026, 1, 1, tzinfo=timezone.utc))

    result = GetRegisteredImage(InMemoryImageRepository([image])).handle(image.image_id)

    assert result.image_id == image.image_id
    assert result.original_path == "/images/sample.png"
    assert result.content_sha256 == "a" * 64
    assert result.file_size_bytes == 123
    assert result.registered_at == image.registered_at


def test_get_registered_image_rejects_unknown_id() -> None:
    with pytest.raises(ValueError, match="Registered image not found: missing"):
        GetRegisteredImage(InMemoryImageRepository([])).handle("missing")


def _image(
    image_id: str,
    display_name: str,
    registered_at: datetime,
    *,
    image_format: str = "png",
) -> RegisteredImage:
    return RegisteredImage(
        image_id=image_id,
        original_path=f"/images/{display_name}",
        display_name=display_name,
        content_sha256="a" * 64,
        file_size_bytes=123,
        width_px=20,
        height_px=10,
        image_format=image_format,
        registered_at=registered_at,
    )
