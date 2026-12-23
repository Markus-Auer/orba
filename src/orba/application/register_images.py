from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol

from orba.application.register_image import (
    DuplicateImageRegistrationError,
    ImageFileMissingError,
    ImageRegistrationError,
    InvalidImagePathError,
    UnreadableImageError,
    UnsupportedImageFormatError,
)
from orba.domain.images import RegisteredImage


class BatchImageRegistrationFailureReason(Enum):
    MISSING = "missing"
    INVALID_PATH = "invalid_path"
    UNSUPPORTED_FORMAT = "unsupported_format"
    UNREADABLE = "unreadable"
    REGISTRATION_ERROR = "registration_error"


@dataclass(frozen=True)
class RegisterImagesCommand:
    image_paths: tuple[Path, ...]


@dataclass(frozen=True)
class RegisteredBatchImage:
    source_path: Path
    image_id: str


@dataclass(frozen=True)
class AlreadyRegisteredBatchImage:
    source_path: Path
    existing_image_id: str
    existing_display_name: str


@dataclass(frozen=True)
class FailedBatchImage:
    source_path: Path
    reason: BatchImageRegistrationFailureReason


@dataclass(frozen=True)
class RegisterImagesResult:
    registered: tuple[RegisteredBatchImage, ...] = ()
    already_registered: tuple[AlreadyRegisteredBatchImage, ...] = ()
    failed: tuple[FailedBatchImage, ...] = ()


class BatchImageRegistrationAborted(Exception):
    def __init__(
        self,
        *,
        partial_result: RegisterImagesResult,
        unprocessed_paths: tuple[Path, ...],
    ) -> None:
        super().__init__("Batch image registration was aborted")
        self.partial_result = partial_result
        self.unprocessed_paths = unprocessed_paths


class SingleImageRegistrationTransaction(Protocol):
    def register(self, image_path: Path) -> RegisteredImage: ...


class RegisterImages:
    def __init__(self, registrar: SingleImageRegistrationTransaction) -> None:
        self._registrar = registrar

    def handle(self, command: RegisterImagesCommand) -> RegisterImagesResult:
        registered: list[RegisteredBatchImage] = []
        already_registered: list[AlreadyRegisteredBatchImage] = []
        failed: list[FailedBatchImage] = []

        for index, image_path in enumerate(command.image_paths):
            try:
                image = self._registrar.register(image_path)
            except DuplicateImageRegistrationError as error:
                already_registered.append(
                    AlreadyRegisteredBatchImage(
                        source_path=image_path,
                        existing_image_id=error.existing_image_id,
                        existing_display_name=error.existing_display_name,
                    )
                )
            except ImageRegistrationError as error:
                failed.append(
                    FailedBatchImage(
                        source_path=image_path,
                        reason=_failure_reason(error),
                    )
                )
            except Exception as error:
                raise BatchImageRegistrationAborted(
                    partial_result=RegisterImagesResult(
                        registered=tuple(registered),
                        already_registered=tuple(already_registered),
                        failed=tuple(failed),
                    ),
                    unprocessed_paths=command.image_paths[index:],
                ) from error
            else:
                registered.append(
                    RegisteredBatchImage(
                        source_path=image_path,
                        image_id=image.image_id,
                    )
                )

        return RegisterImagesResult(
            registered=tuple(registered),
            already_registered=tuple(already_registered),
            failed=tuple(failed),
        )


def _failure_reason(
    error: ImageRegistrationError,
) -> BatchImageRegistrationFailureReason:
    if isinstance(error, ImageFileMissingError):
        return BatchImageRegistrationFailureReason.MISSING
    if isinstance(error, InvalidImagePathError):
        return BatchImageRegistrationFailureReason.INVALID_PATH
    if isinstance(error, UnsupportedImageFormatError):
        return BatchImageRegistrationFailureReason.UNSUPPORTED_FORMAT
    if isinstance(error, UnreadableImageError):
        return BatchImageRegistrationFailureReason.UNREADABLE
    return BatchImageRegistrationFailureReason.REGISTRATION_ERROR
