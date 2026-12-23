from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Protocol

from orba.application.segmentation_ports import (
    InvalidSegmentationConfigurationError, SamExemplarBox, validate_sam_exemplar_box,
)

from orba.domain.images import RegisteredImage
from orba.domain.repositories import ImageRepository


@dataclass(frozen=True)
class PrepareSamInputCommand:
    image_id: str


@dataclass(frozen=True)
class SamImageGeometry:
    original_width_px: int
    original_height_px: int
    roi_x_px: int
    roi_y_px: int
    roi_width_px: int
    roi_height_px: int
    prepared_width_px: int
    prepared_height_px: int

    def __post_init__(self) -> None:
        if self.original_width_px <= 0 or self.original_height_px <= 0:
            raise ValueError("original dimensions must be positive")

        if self.roi_x_px < 0 or self.roi_y_px < 0:
            raise ValueError("ROI origin must be non-negative")

        if self.roi_width_px <= 0 or self.roi_height_px <= 0:
            raise ValueError("ROI dimensions must be positive")

        if self.roi_x_px + self.roi_width_px > self.original_width_px:
            raise ValueError("ROI exceeds original image width")

        if self.roi_y_px + self.roi_height_px > self.original_height_px:
            raise ValueError("ROI exceeds original image height")

        if self.prepared_width_px <= 0 or self.prepared_height_px <= 0:
            raise ValueError("prepared dimensions must be positive")

    @property
    def x_scale(self) -> float:
        return self.roi_width_px / self.prepared_width_px

    @property
    def y_scale(self) -> float:
        return self.roi_height_px / self.prepared_height_px

    @property
    def area_scale(self) -> float:
        return self.x_scale * self.y_scale

    def map_point_to_original(self, point: tuple[int, int]) -> tuple[int, int]:
        x, y = point
        return (
            self.roi_x_px + round(x * self.x_scale),
            self.roi_y_px + round(y * self.y_scale),
        )

    def contains_original_point(self, point: tuple[float, float]) -> bool:
        x, y = point
        return (isfinite(x) and isfinite(y)
                and self.roi_x_px <= x < self.roi_x_px + self.roi_width_px
                and self.roi_y_px <= y < self.roi_y_px + self.roi_height_px)

    def map_point_to_prepared(self, point: tuple[float, float]) -> tuple[float, float]:
        if not self.contains_original_point(point):
            raise ValueError("Place prompts inside the segmentation scan region")
        x, y = point
        return ((x - self.roi_x_px) / self.x_scale, (y - self.roi_y_px) / self.y_scale)

    def map_exemplar_to_prepared(self, box: SamExemplarBox) -> SamExemplarBox:
        x0, y0, x1, y1 = validate_sam_exemplar_box(box)
        if (x0 < self.roi_x_px or y0 < self.roi_y_px
                or x1 > self.roi_x_px + self.roi_width_px or y1 > self.roi_y_px + self.roi_height_px):
            raise InvalidSegmentationConfigurationError("Draw the entire exemplar box inside the AFM scan region.")
        return (
            (x0 - self.roi_x_px) / self.x_scale,
            (y0 - self.roi_y_px) / self.y_scale,
            min(self.prepared_width_px, (x1 - self.roi_x_px) / self.x_scale),
            min(self.prepared_height_px, (y1 - self.roi_y_px) / self.y_scale),
        )

    def map_exemplar_to_original(self, box: SamExemplarBox) -> SamExemplarBox:
        x0, y0, x1, y1 = validate_sam_exemplar_box(box)
        if x1 > self.prepared_width_px or y1 > self.prepared_height_px:
            raise InvalidSegmentationConfigurationError("The exemplar box exceeds the prepared scan region.")
        return validate_sam_exemplar_box((
            self.roi_x_px + x0 * self.x_scale,
            self.roi_y_px + y0 * self.y_scale,
            min(self.roi_x_px + self.roi_width_px, self.roi_x_px + x1 * self.x_scale),
            min(self.roi_y_px + self.roi_height_px, self.roi_y_px + y1 * self.y_scale),
        ))

    def map_area_to_original(self, area_px: float) -> float:
        return area_px * self.area_scale

    def as_dict(self) -> dict[str, object]:
        return {
            "original_dimensions_px": {
                "width": self.original_width_px,
                "height": self.original_height_px,
            },
            "roi": {
                "x": self.roi_x_px,
                "y": self.roi_y_px,
                "width": self.roi_width_px,
                "height": self.roi_height_px,
            },
            "prepared_dimensions_px": {
                "width": self.prepared_width_px,
                "height": self.prepared_height_px,
            },
            "coordinate_transform": {
                "type": "axis_aligned_scale_translate",
                "offset_x_px": self.roi_x_px,
                "offset_y_px": self.roi_y_px,
                "scale_x": self.x_scale,
                "scale_y": self.y_scale,
            },
        }


@dataclass(frozen=True)
class PreparedSamInput:
    geometry: SamImageGeometry
    rgb_bytes: bytes
    mode: str
    settings: dict[str, object]
    runtime_metadata: dict[str, object] = field(default_factory=dict)

    @property
    def original_width_px(self) -> int:
        return self.geometry.original_width_px

    @property
    def original_height_px(self) -> int:
        return self.geometry.original_height_px

    @property
    def prepared_width_px(self) -> int:
        return self.geometry.prepared_width_px

    @property
    def prepared_height_px(self) -> int:
        return self.geometry.prepared_height_px

    def __post_init__(self) -> None:
        if self.mode != "RGB":
            raise ValueError("prepared SAM input must use RGB mode")
        
        expected_byte_count = self.prepared_width_px * self.prepared_height_px * 3

        if len(self.rgb_bytes) != expected_byte_count:
            raise ValueError("rgb_bytes length must match prepared RGB dimensions")


class SamInputPreprocessor(Protocol):
    def prepare(self, image: RegisteredImage) -> PreparedSamInput:
        raise NotImplementedError


class PrepareSamInput:
    def __init__(self, image_repository: ImageRepository, preprocessor: SamInputPreprocessor) -> None:
        self._image_repository = image_repository
        self._preprocessor = preprocessor

    def handle(self, command: PrepareSamInputCommand) -> PreparedSamInput:
        image = self._image_repository.get(command.image_id)

        if image is None:
            raise ValueError(f"Registered image not found: {command.image_id}")
        
        return self._preprocessor.prepare(image)
