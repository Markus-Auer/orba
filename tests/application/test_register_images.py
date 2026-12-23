from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from orba.application.register_image import (
    DuplicateImageRegistrationError,
    ImageFileMissingError,
    ImageRegistrationError,
    InvalidImagePathError,
    UnreadableImageError,
    UnsupportedImageFormatError,
)
from orba.application.register_images import (
    BatchImageRegistrationAborted,
    BatchImageRegistrationFailureReason,
    RegisterImages,
    RegisterImagesCommand,
)


class FakeRegistrar:
    def __init__(self, outcomes) -> None:
        self.outcomes = list(outcomes)
        self.paths: list[Path] = []

    def register(self, image_path: Path):
        self.paths.append(image_path)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(image_id=outcome)


def test_registers_all_images_in_input_order() -> None:
    paths = (Path("b.png"), Path("a.tif"))
    registrar = FakeRegistrar(["id-b", "id-a"])

    result = RegisterImages(registrar).handle(RegisterImagesCommand(paths))

    assert registrar.paths == list(paths)
    assert tuple(item.image_id for item in result.registered) == ("id-b", "id-a")
    assert result.already_registered == ()
    assert result.failed == ()


def test_duplicates_are_skipped_and_expected_failures_do_not_abort() -> None:
    paths = tuple(Path(name) for name in ("new.png", "same.png", "bad.png"))
    registrar = FakeRegistrar(
        [
            "new-id",
            DuplicateImageRegistrationError(
                existing_image_id="existing-id",
                existing_display_name="existing.png",
            ),
            UnreadableImageError(),
        ]
    )

    result = RegisterImages(registrar).handle(RegisterImagesCommand(paths))

    assert tuple(item.image_id for item in result.registered) == ("new-id",)
    assert result.already_registered[0].existing_image_id == "existing-id"
    assert result.already_registered[0].source_path == paths[1]
    assert result.failed[0].source_path == paths[2]
    assert result.failed[0].reason is BatchImageRegistrationFailureReason.UNREADABLE


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (ImageFileMissingError(), BatchImageRegistrationFailureReason.MISSING),
        (InvalidImagePathError(), BatchImageRegistrationFailureReason.INVALID_PATH),
        (
            UnsupportedImageFormatError(),
            BatchImageRegistrationFailureReason.UNSUPPORTED_FORMAT,
        ),
        (UnreadableImageError(), BatchImageRegistrationFailureReason.UNREADABLE),
        (
            ImageRegistrationError("expected"),
            BatchImageRegistrationFailureReason.REGISTRATION_ERROR,
        ),
    ],
)
def test_expected_failures_are_safely_classified(error, reason) -> None:
    result = RegisterImages(FakeRegistrar([error])).handle(
        RegisterImagesCommand((Path("candidate.png"),))
    )

    assert result.failed[0].reason is reason


def test_unexpected_failure_aborts_with_partial_result_and_remaining_paths() -> None:
    paths = tuple(Path(name) for name in ("first.png", "second.png", "third.png"))
    registrar = FakeRegistrar(["first-id", RuntimeError("database failed")])

    with pytest.raises(BatchImageRegistrationAborted) as raised:
        RegisterImages(registrar).handle(RegisterImagesCommand(paths))

    assert tuple(
        item.image_id for item in raised.value.partial_result.registered
    ) == ("first-id",)
    assert raised.value.unprocessed_paths == paths[1:]
    assert isinstance(raised.value.__cause__, RuntimeError)
