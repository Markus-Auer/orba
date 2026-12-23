"""Immutable shape buffers and inward-facing processing/storage contracts."""
from __future__ import annotations

from dataclasses import dataclass
from math import floor
from typing import Protocol

from orba.application.alignment_ports import AlignmentInput, CancellationToken, Progress
from orba.domain.average_shape import AverageShape
from orba.domain.binding_sites import BindingSiteMap, PointPosition


class StaleShapeReferenceError(ValueError):
    pass


@dataclass(frozen=True)
class ShapeRaster:
    """Row-major mask bytes and little-endian uint32 counts, without array dependencies."""
    origin: tuple[int, int]
    width: int
    height: int
    consensus: bytes
    foreground: bytes
    support: bytes

    def __post_init__(self) -> None:
        size = self.width * self.height
        if (min(self.width, self.height) < 1 or max(self.width, self.height) > 8192
                or size > 16_777_216 or len(self.consensus) != size
                or len(self.foreground) != size * 4 or len(self.support) != size * 4):
            raise ValueError("Invalid or oversized shape raster")

    def contains(self, point: PointPosition) -> bool:
        x = floor(point.x - self.origin[0] + .5)
        y = floor(point.y - self.origin[1] + .5)
        return 0 <= x < self.width and 0 <= y < self.height and bool(self.consensus[y * self.width + x])


@dataclass(frozen=True)
class ShapeComputation:
    shape: AverageShape
    raster: ShapeRaster


class ShapeProcessor(Protocol):
    def compute(self, snapshot: AlignmentInput, definition: BindingSiteMap,
                cancel: CancellationToken, progress: Progress) -> ShapeComputation: ...


class ShapeReferenceStore(Protocol):
    def snapshot(self, image_id: str, job_id: str) -> AlignmentInput: ...
    def save(self, image_id: str, definition: BindingSiteMap, *, expected_revision: int,
             computation: ShapeComputation | None = None,
             cancel: CancellationToken | None = None) -> BindingSiteMap: ...
