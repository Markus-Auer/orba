from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from math import isfinite
from typing import Any

from orba.domain.images import new_id, utc_now


Point = tuple[int, int]


class SegmentationJobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class SegmentationJob:
    job_id: str
    image_id: str
    strategy_name: str
    status: SegmentationJobStatus
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error_message: str | None = None
    settings: dict[str, Any] | None = None
    visualization_path: str | None = None

    @classmethod
    def create(cls, *, image_id: str, strategy_name: str, settings: dict[str, Any]) -> "SegmentationJob":
        return cls(job_id=new_id(), image_id=image_id, strategy_name=strategy_name, status=SegmentationJobStatus.PENDING, created_at=utc_now(), settings=dict(settings),)

    def mark_running(self) -> "SegmentationJob":
        if self.status is not SegmentationJobStatus.PENDING:
            raise ValueError("Only pending segmentation jobs can be started")
        
        return replace(self, status=SegmentationJobStatus.RUNNING, started_at=utc_now(), error_message=None)

    def mark_completed(self) -> "SegmentationJob":
        if self.status is not SegmentationJobStatus.RUNNING:
            raise ValueError("Only running segmentation jobs can be completed")
        
        return replace(self, status=SegmentationJobStatus.COMPLETED, completed_at=utc_now(), error_message=None)

    def mark_failed(self, error_message: str) -> "SegmentationJob":
        if not error_message:
            raise ValueError("error_message is required for failed jobs")
        
        return replace(self, status=SegmentationJobStatus.FAILED, completed_at=utc_now(), error_message=error_message,)

    def with_visualization_path(self, visualization_path: str | None) -> "SegmentationJob":
        return replace(self, visualization_path=visualization_path)

    def with_settings(self, settings: dict[str, Any]) -> "SegmentationJob":
        return replace(self, settings=dict(settings))

    def __post_init__(self) -> None:
        if not self.job_id:
            raise ValueError("job_id is required")
        
        if not self.image_id:
            raise ValueError("image_id is required")
        
        if not self.strategy_name:
            raise ValueError("strategy_name is required")
        
        if isinstance(self.status, str):
            object.__setattr__(self, "status", SegmentationJobStatus(self.status))

        if self.settings is None:
            object.__setattr__(self, "settings", {})


@dataclass(frozen=True)
class SegmentationCandidate:
    candidate_id: str
    job_id: str
    contour_points: tuple[Point, ...]
    confidence: float
    source: str
    area_px: float
    created_at: datetime

    @classmethod
    def create(
        cls,
        *,
        job_id: str,
        contour_points: list[tuple[int, int]] | tuple[Point, ...],
        confidence: float,
        source: str,
        area_px: float | None = None,
    ) -> "SegmentationCandidate":
        normalized_points = tuple((int(x), int(y)) for x, y in contour_points)
        authoritative_area = (
            polygon_area(normalized_points) if area_px is None else float(area_px)
        )
        return cls(candidate_id=new_id(), job_id=job_id, contour_points=normalized_points, confidence=confidence, source=source, area_px=authoritative_area, created_at=utc_now(),)


    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("candidate_id is required")
        
        if not self.job_id:
            raise ValueError("job_id is required")
        
        if len(self.contour_points) < 3:
            raise ValueError("contours must contain at least three points")
        
        for x, y in self.contour_points:
            if not isinstance(x, int) or not isinstance(y, int):
                raise ValueError("contour points must be integer coordinates")
            
            if x < 0 or y < 0:
                raise ValueError("contour points must be non-negative")
            
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        
        if not self.source:
            raise ValueError("source is required")
        
        if not isfinite(self.area_px) or self.area_px < 0:
            raise ValueError("area_px must be a non-negative finite number")


def polygon_area(points: tuple[Point, ...]) -> float:
    if len(points) < 3:
        raise ValueError("contours must contain at least three points")
    
    total = 0
    for index, (x1, y1) in enumerate(points):
        x2, y2 = points[(index + 1) % len(points)]
        total += x1 * y2 - x2 * y1
        
    return abs(total) / 2.0
