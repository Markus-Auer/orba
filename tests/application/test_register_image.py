from __future__ import annotations

from pathlib import Path
from uuid import UUID

import pytest
from PIL import Image

from orba.application.register_image import (
    DuplicateImageRegistrationError,
    ImageFileMissingError,
    ImageMetadata,
    InvalidImagePathError,
    RegisterImage,
    RegisterImageCommand,
    UnreadableImageError,
    UnsupportedImageFormatError,
)
from orba.infrastructure.image_metadata import PillowImageMetadataReader


class InMemoryImageRepository:
    def __init__(self) -> None:
        self.images = []

    def add(self, image) -> None:
        self.images.append(image)

    def find_by_original_path(self, original_path):
        return next(
            (image for image in self.images if image.original_path == original_path),
            None,
        )

    def find_by_content_sha256(self, content_sha256):
        return next(
            (
                image
                for image in self.images
                if image.content_sha256 == content_sha256
            ),
            None,
        )

    def get(self, image_id):
        return next((image for image in self.images if image.image_id == image_id), None)

    def list(self):
        return list(self.images)


def test_register_image_stores_png_metadata(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("L", (12, 8), color=128).save(image_path)
    repository = InMemoryImageRepository()
    handler = RegisterImage(repository, PillowImageMetadataReader())

    image = handler.handle(RegisterImageCommand(image_path=image_path))

    assert image.display_name == "sample.png"
    assert image.width_px == 12
    assert image.height_px == 8
    assert image.image_format == "png"
    assert image.content_sha256
    assert str(UUID(image.image_id)) == image.image_id
    assert repository.get(image.image_id) == image


def test_register_image_stores_tiff_metadata(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.tif"
    Image.new("L", (7, 9), color=128).save(image_path)
    repository = InMemoryImageRepository()
    handler = RegisterImage(repository, PillowImageMetadataReader())

    image = handler.handle(RegisterImageCommand(image_path=image_path))

    assert image.width_px == 7
    assert image.height_px == 9
    assert image.image_format in {"tif", "tiff"}


def test_same_resolved_source_path_is_rejected_as_duplicate(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("L", (12, 8), color=128).save(image_path)
    repository = InMemoryImageRepository()
    handler = RegisterImage(repository, PillowImageMetadataReader())
    existing = handler.handle(RegisterImageCommand(image_path=image_path))

    with pytest.raises(DuplicateImageRegistrationError) as raised:
        handler.handle(RegisterImageCommand(image_path=image_path.parent / "." / image_path.name))

    assert raised.value.existing_image_id == existing.image_id
    assert raised.value.existing_display_name == existing.display_name
    assert len(repository.images) == 1


def test_same_content_under_another_path_is_rejected_as_duplicate(
    tmp_path: Path,
) -> None:
    first_path = tmp_path / "first.png"
    second_path = tmp_path / "second.png"
    Image.new("L", (12, 8), color=128).save(first_path)
    second_path.write_bytes(first_path.read_bytes())
    repository = InMemoryImageRepository()
    handler = RegisterImage(repository, PillowImageMetadataReader())
    existing = handler.handle(RegisterImageCommand(image_path=first_path))

    with pytest.raises(DuplicateImageRegistrationError) as raised:
        handler.handle(RegisterImageCommand(image_path=second_path))

    assert raised.value.existing_image_id == existing.image_id
    assert len(repository.images) == 1


def test_different_files_can_be_registered(tmp_path: Path) -> None:
    first_path = tmp_path / "first.png"
    second_path = tmp_path / "second.png"
    Image.new("L", (12, 8), color=64).save(first_path)
    Image.new("L", (12, 8), color=192).save(second_path)
    repository = InMemoryImageRepository()
    handler = RegisterImage(repository, PillowImageMetadataReader())

    first = handler.handle(RegisterImageCommand(image_path=first_path))
    second = handler.handle(RegisterImageCommand(image_path=second_path))

    assert first.image_id != second.image_id
    assert len(repository.images) == 2


def test_unsupported_extension_is_rejected_without_persisting(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "sample.jpg"
    Image.new("L", (12, 8), color=128).save(image_path, format="PNG")
    repository = InMemoryImageRepository()

    with pytest.raises(UnsupportedImageFormatError):
        RegisterImage(repository, PillowImageMetadataReader()).handle(
            RegisterImageCommand(image_path=image_path)
        )

    assert repository.images == []


def test_supported_extension_with_unsupported_actual_format_is_rejected(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("L", (12, 8), color=128).save(image_path, format="JPEG")
    repository = InMemoryImageRepository()

    with pytest.raises(UnsupportedImageFormatError):
        RegisterImage(repository, PillowImageMetadataReader()).handle(
            RegisterImageCommand(image_path=image_path)
        )

    assert repository.images == []


@pytest.mark.parametrize(("suffix", "image_format"), [("png", "PNG"), ("tif", "TIFF")])
def test_truncated_image_is_rejected_as_unreadable(
    tmp_path: Path, suffix: str, image_format: str
) -> None:
    image_path = tmp_path / f"truncated.{suffix}"
    Image.new("L", (200, 100), color=128).save(
        image_path,
        format=image_format,
        **({"compression": "raw"} if image_format == "TIFF" else {}),
    )
    contents = image_path.read_bytes()
    image_path.write_bytes(contents[: len(contents) // 2])
    repository = InMemoryImageRepository()

    with pytest.raises(UnreadableImageError):
        RegisterImage(repository, PillowImageMetadataReader()).handle(
            RegisterImageCommand(image_path=image_path)
        )

    assert repository.images == []


def test_missing_file_is_reported_distinctly(tmp_path: Path) -> None:
    repository = InMemoryImageRepository()
    missing_path = tmp_path / "missing.png"

    with pytest.raises(ImageFileMissingError) as raised:
        RegisterImage(repository, PillowImageMetadataReader()).handle(
            RegisterImageCommand(image_path=missing_path)
        )

    assert str(missing_path) not in str(raised.value)
    assert repository.images == []


def test_non_file_path_is_rejected_without_persisting(tmp_path: Path) -> None:
    repository = InMemoryImageRepository()

    with pytest.raises(InvalidImagePathError):
        RegisterImage(repository, PillowImageMetadataReader()).handle(
            RegisterImageCommand(image_path=tmp_path)
        )

    assert repository.images == []


def test_non_positive_metadata_dimensions_are_unreadable(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("L", (12, 8), color=128).save(image_path)
    repository = InMemoryImageRepository()

    class InvalidMetadataReader:
        def read(self, _image_path: Path) -> ImageMetadata:
            return ImageMetadata(width_px=0, height_px=8, image_format="png")

    with pytest.raises(UnreadableImageError):
        RegisterImage(repository, InvalidMetadataReader()).handle(
            RegisterImageCommand(image_path=image_path)
        )

    assert repository.images == []


def test_permission_failure_is_mapped_without_exposing_adapter_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("L", (12, 8), color=128).save(image_path)
    repository = InMemoryImageRepository()

    def deny_access(*_args, **_kwargs):
        raise PermissionError("private path and Pillow detail")

    monkeypatch.setattr(Image, "open", deny_access)

    with pytest.raises(UnreadableImageError) as raised:
        RegisterImage(repository, PillowImageMetadataReader()).handle(
            RegisterImageCommand(image_path=image_path)
        )

    assert "private path" not in str(raised.value)
    assert "Pillow" not in str(raised.value)
    assert repository.images == []
