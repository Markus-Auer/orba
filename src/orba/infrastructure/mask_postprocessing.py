from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from orba.application.prepare_sam_input import SamImageGeometry
from orba.application.sam_ports import SamMaskCandidate
from orba.domain.segmentation import SegmentationCandidate, polygon_area


AUTOMATIC_MIN_MASK_AREA_FRACTION = 0.0004

def automatic_minimum_mask_area_px(geometry: SamImageGeometry) -> int:
    scan_area_px = geometry.roi_width_px * geometry.roi_height_px
    return ceil(scan_area_px * AUTOMATIC_MIN_MASK_AREA_FRACTION)


@dataclass(frozen=True)
class MaskFilterSettings:
    min_confidence: float = 0.0
    min_area_px: float | None = None
    max_area_px: float | None = None
    clip_to_image_bounds: bool = True
    nms_enabled: bool = True
    nms_iou_threshold: float = 0.3
    nms_mode: str = "bbox"
    max_relative_area: float = 0.5
    max_bbox_width_fraction: float = 0.95
    max_bbox_height_fraction: float = 0.95

    def resolve_min_area_px(self, geometry: SamImageGeometry) -> float:
        if self.min_area_px is None:
            return automatic_minimum_mask_area_px(geometry)
        return self.min_area_px


    def as_dict(self) -> dict[str, object]:
        return {
            "min_confidence": self.min_confidence,
            "min_area_px": self.min_area_px,
            "max_area_px": self.max_area_px,
            "clip_to_image_bounds": self.clip_to_image_bounds,
            "nms_enabled": self.nms_enabled,
            "nms_iou_threshold": self.nms_iou_threshold,
            "nms_mode": self.nms_mode,
            "max_relative_area": self.max_relative_area,
            "max_bbox_width_fraction": self.max_bbox_width_fraction,
            "max_bbox_height_fraction": self.max_bbox_height_fraction,
        }

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0.0 and 1.0")

        if self.min_area_px is not None and self.min_area_px < 0:
            raise ValueError("min_area_px must be non-negative")

        if self.max_area_px is not None:
            if self.max_area_px < 0:
                raise ValueError("max_area_px must be non-negative")
            if self.min_area_px is not None and self.max_area_px < self.min_area_px:
                raise ValueError("max_area_px must be greater than or equal to min_area_px")

        if not 0.0 <= self.nms_iou_threshold <= 1.0:
            raise ValueError("nms_iou_threshold must be between 0.0 and 1.0")

        if self.nms_mode != "bbox":
            raise ValueError("nms_mode must be 'bbox'")

        for value, name in (
            (self.max_relative_area, "max_relative_area"),
            (self.max_bbox_width_fraction, "max_bbox_width_fraction"),
            (self.max_bbox_height_fraction, "max_bbox_height_fraction"),
        ):
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be greater than 0.0 and at most 1.0")


def sam_masks_to_candidates(*, masks: list[SamMaskCandidate], job_id: str, geometry: SamImageGeometry, settings: MaskFilterSettings,) -> list[SegmentationCandidate]:
    candidates: list[SegmentationCandidate] = []

    minimum_area_px = settings.resolve_min_area_px(geometry=geometry)

    for mask in masks:
        if mask.confidence < settings.min_confidence:
            continue

        if settings.min_area_px is None and mask.area_px is None:
            continue

        prepared_area_px = (mask.area_px if mask.area_px is not None else polygon_area(mask.contour_points))        
        prepared_image_area = (geometry.prepared_width_px * geometry.prepared_height_px)

        if prepared_area_px / prepared_image_area >= settings.max_relative_area:
            continue

        prepared_bbox = _bbox_from_contour(mask.contour_points)

        if prepared_bbox is not None and _spans_both_roi_axes(prepared_bbox, geometry, settings):
            continue

        contour = [geometry.map_point_to_original(point) for point in mask.contour_points]

        if settings.clip_to_image_bounds:
            contour = _clip_points(contour, geometry.original_width_px, geometry.original_height_px,)

        if len(set(contour)) < 3:
            continue

        area_px = geometry.map_area_to_original(prepared_area_px)

        candidate = SegmentationCandidate.create(job_id=job_id, contour_points=contour, confidence=mask.confidence, source="sam", area_px=area_px,)

        if candidate.area_px < minimum_area_px:
            continue

        if (settings.max_area_px is not None and candidate.area_px > settings.max_area_px):
            continue

        candidates.append(candidate)

    if settings.nms_enabled:
        return _suppress_duplicate_candidates(candidates, settings.nms_iou_threshold)

    return candidates


def _clip_points(points: list[tuple[int, int]], width: int, height: int) -> list[tuple[int, int]]:
    return [(max(0, min(width - 1, x)), max(0, min(height - 1, y)),) for x, y in points]


def _suppress_duplicate_candidates(candidates: list[SegmentationCandidate], iou_threshold: float) -> list[SegmentationCandidate]:
    indexed_candidates = list(enumerate(candidates))
    sorted_candidates = sorted(indexed_candidates, key=lambda item: (-item[1].confidence, item[0]))
    kept: list[tuple[int, SegmentationCandidate]] = []

    for candidate_index, candidate in sorted_candidates:
        candidate_bbox = _bbox_from_contour(candidate.contour_points)
        if candidate_bbox is None:
            kept.append((candidate_index, candidate))
            continue

        should_keep = True
        for _, kept_candidate in kept:
            kept_bbox = _bbox_from_contour(kept_candidate.contour_points)
            if kept_bbox is None:
                continue

            if _bbox_iou(candidate_bbox, kept_bbox) > iou_threshold:
                should_keep = False
                break

        if should_keep:
            kept.append((candidate_index, candidate))

    return [candidate for _, candidate in sorted(kept, key=lambda item: item[0])]


def _bbox_from_contour(points: tuple[tuple[int, int], ...]) -> tuple[int, int, int, int] | None:
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)

    if max_x <= min_x or max_y <= min_y:
        return None

    return (min_x, min_y, max_x, max_y)


def _spans_both_roi_axes(
    bbox: tuple[int, int, int, int],
    geometry: SamImageGeometry,
    settings: MaskFilterSettings,
) -> bool:
    min_x, min_y, max_x, max_y = bbox
    width_fraction = (max_x - min_x + 1) / geometry.prepared_width_px
    height_fraction = (max_y - min_y + 1) / geometry.prepared_height_px
    return (
        width_fraction >= settings.max_bbox_width_fraction
        and height_fraction >= settings.max_bbox_height_fraction
    )


def _bbox_iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    first_min_x, first_min_y, first_max_x, first_max_y = first
    second_min_x, second_min_y, second_max_x, second_max_y = second

    intersection_width = max(0, min(first_max_x, second_max_x) - max(first_min_x, second_min_x))
    intersection_height = max(0, min(first_max_y, second_max_y) - max(first_min_y, second_min_y))
    intersection_area = intersection_width * intersection_height

    if intersection_area == 0:
        return 0.0

    first_area = (first_max_x - first_min_x) * (first_max_y - first_min_y)
    second_area = (second_max_x - second_min_x) * (second_max_y - second_min_y)
    union_area = first_area + second_area - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area
