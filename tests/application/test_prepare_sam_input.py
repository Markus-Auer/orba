from __future__ import annotations

import pytest

from orba.application.prepare_sam_input import (
    PreparedSamInput,
    PrepareSamInput,
    PrepareSamInputCommand,
    SamImageGeometry,
)
from orba.domain.images import RegisteredImage, utc_now


class InMemoryImageRepository:
    def __init__(self, image: RegisteredImage | None) -> None:
        self.image = image

    def add(self, image: RegisteredImage) -> None:
        self.image = image

    def get(self, image_id: str) -> RegisteredImage | None:
        if self.image is not None and image_id == self.image.image_id:
            return self.image
        return None

    def list(self) -> list[RegisteredImage]:
        if self.image is None:
            return []
        return [self.image]


class RecordingPreprocessor:
    def __init__(self) -> None:
        self.received_image: RegisteredImage | None = None

    def prepare(self, image: RegisteredImage) -> PreparedSamInput:
        self.received_image = image
        return PreparedSamInput(
            geometry=SamImageGeometry(
                original_width_px=image.width_px,
                original_height_px=image.height_px,
                roi_x_px=0,
                roi_y_px=0,
                roi_width_px=image.width_px,
                roi_height_px=image.height_px,
                prepared_width_px=image.width_px,
                prepared_height_px=image.height_px,
            ),
            rgb_bytes=b"\x00\x00\x00" * image.width_px * image.height_px,
            mode="RGB",
            settings={"preprocessor": "test"},
            runtime_metadata={},
        )


def test_prepare_sam_input_delegates_preprocessing_for_registered_image() -> None:
    image = _image()
    preprocessor = RecordingPreprocessor()
    handler = PrepareSamInput(InMemoryImageRepository(image), preprocessor)

    result = handler.handle(PrepareSamInputCommand(image_id=image.image_id))

    assert preprocessor.received_image == image
    assert result.original_width_px == 4
    assert result.original_height_px == 3
    assert result.prepared_width_px == 4
    assert result.prepared_height_px == 3
    assert result.mode == "RGB"
    assert result.geometry.x_scale == 1.0
    assert result.geometry.y_scale == 1.0
    assert result.settings == {"preprocessor": "test"}


def test_prepare_sam_input_rejects_unknown_image_id() -> None:
    handler = PrepareSamInput(InMemoryImageRepository(None), RecordingPreprocessor())

    with pytest.raises(ValueError, match="Registered image not found: missing"):
        handler.handle(PrepareSamInputCommand(image_id="missing"))


def test_geometry_maps_scaled_roi_coordinates_and_area() -> None:
    geometry = SamImageGeometry(
        original_width_px=200,
        original_height_px=160,
        roi_x_px=30,
        roi_y_px=20,
        roi_width_px=100,
        roi_height_px=80,
        prepared_width_px=50,
        prepared_height_px=40,
    )

    assert geometry.map_point_to_original((10, 10)) == (50, 40)
    assert geometry.map_area_to_original(25.0) == 100.0
    assert geometry.as_dict()["coordinate_transform"] == {
        "type": "axis_aligned_scale_translate",
        "offset_x_px": 30,
        "offset_y_px": 20,
        "scale_x": 2.0,
        "scale_y": 2.0,
    }


def test_geometry_rejects_roi_outside_original_image() -> None:
    with pytest.raises(ValueError, match="ROI exceeds original image width"):
        SamImageGeometry(
            original_width_px=20,
            original_height_px=20,
            roi_x_px=10,
            roi_y_px=0,
            roi_width_px=11,
            roi_height_px=20,
            prepared_width_px=11,
            prepared_height_px=20,
        )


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
