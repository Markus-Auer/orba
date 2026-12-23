from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from orba.domain.images import RegisteredImage, normalize_image_format
from orba.domain.repositories import ImageRepository


class ImageRegistrationError(Exception):
    """Base error for expected image-registration failures."""


class DuplicateImageRegistrationError(ImageRegistrationError):
    def __init__(self, *, existing_image_id: str, existing_display_name: str) -> None:
        super().__init__("This image is already registered")
        self.existing_image_id = existing_image_id
        self.existing_display_name = existing_display_name


class UnsupportedImageFormatError(ImageRegistrationError):
    def __init__(self) -> None:
        super().__init__("The image format is not supported")


class UnreadableImageError(ImageRegistrationError):
    def __init__(self) -> None:
        super().__init__("The image file could not be read")


class ImageFileMissingError(ImageRegistrationError):
    def __init__(self) -> None:
        super().__init__("The image file does not exist")


class InvalidImagePathError(ImageRegistrationError):
    def __init__(self) -> None:
        super().__init__("The image path is not a regular file")


class ImageMetadataReader(Protocol):
    def read(self, image_path: Path) -> "ImageMetadata":
        raise NotImplementedError


@dataclass(frozen=True)
class ImageMetadata:
    width_px: int
    height_px: int
    image_format: str


@dataclass(frozen=True)
class RegisterImageCommand:
    image_path: Path


class RegisterImage:
    def __init__(self, image_repository: ImageRepository, metadata_reader: ImageMetadataReader) -> None:
        self._image_repository = image_repository
        self._metadata_reader = metadata_reader

    def handle(self, command: RegisterImageCommand) -> RegisteredImage:
        try:
            image_path = command.image_path.expanduser().resolve()
        except (OSError, RuntimeError) as error:
            raise InvalidImagePathError() from error

        try:
            if not image_path.exists():
                raise ImageFileMissingError()
            if not image_path.is_file():
                raise InvalidImagePathError()
        except ImageRegistrationError:
            raise
        except OSError as error:
            raise UnreadableImageError() from error

        try:
            image_format = normalize_image_format(image_path.suffix)
        except ValueError as error:
            raise UnsupportedImageFormatError() from error

        duplicate = self._image_repository.find_by_original_path(str(image_path))
        if duplicate is not None:
            raise DuplicateImageRegistrationError(existing_image_id=duplicate.image_id, existing_display_name=duplicate.display_name,)

        metadata = self._metadata_reader.read(image_path)

        try:
            metadata_format = normalize_image_format(metadata.image_format)
        except ValueError as error:
            raise UnsupportedImageFormatError() from error

        if metadata_format != image_format:
            image_format = metadata_format

        if metadata.width_px <= 0 or metadata.height_px <= 0:
            raise UnreadableImageError()

        try:
            file_size_bytes = image_path.stat().st_size
            content_sha256 = _sha256_file(image_path)
        except FileNotFoundError as error:
            raise ImageFileMissingError() from error
        except OSError as error:
            raise UnreadableImageError() from error

        duplicate = self._image_repository.find_by_content_sha256(content_sha256)
        if duplicate is not None:
            raise DuplicateImageRegistrationError(existing_image_id=duplicate.image_id, existing_display_name=duplicate.display_name,)

        image = RegisteredImage.create(original_path=str(image_path), display_name=image_path.name, content_sha256=content_sha256, file_size_bytes=file_size_bytes, width_px=metadata.width_px, height_px=metadata.height_px, image_format=image_format)

        self._image_repository.add(image)
        return image


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()
