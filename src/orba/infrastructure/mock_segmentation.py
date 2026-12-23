from __future__ import annotations

from orba.application.segmentation_ports import SegmentationStrategyResult
from orba.domain.images import RegisteredImage
from orba.domain.segmentation import SegmentationCandidate


class MockSegmentationStrategy:
    name = "mock"
    settings = {"mock_strategy_version": 1}

    def segment(self, image: RegisteredImage, job_id: str) -> SegmentationStrategyResult:
        width = image.width_px
        height = image.height_px

        if width < 3 or height < 3:
            return SegmentationStrategyResult(candidates=[])

        first = _rectangle(width, height, 0.20, 0.20, 0.45, 0.45)
        second = _rectangle(width, height, 0.55, 0.50, 0.82, 0.78)
        contours = [first]

        if second != first:
            contours.append(second)

        candidates = [
            SegmentationCandidate.create(
                job_id=job_id,
                contour_points=contour,
                confidence=0.75 - index * 0.1,
                source=self.name,
            )
            for index, contour in enumerate(contours)
            if len(set(contour)) >= 3
        ]
        return SegmentationStrategyResult(candidates=candidates)


def _rectangle(width: int, height: int, left_ratio: float, top_ratio: float, right_ratio: float, bottom_ratio: float,) -> list[tuple[int, int]]:
    left = _clamp(round(width * left_ratio), 0, width - 1)
    top = _clamp(round(height * top_ratio), 0, height - 1)
    right = _clamp(round(width * right_ratio), left + 1, width - 1)
    bottom = _clamp(round(height * bottom_ratio), top + 1, height - 1)
    
    return [(left, top), (right, top), (right, bottom), (left, bottom)]


def _clamp(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(value, maximum))
