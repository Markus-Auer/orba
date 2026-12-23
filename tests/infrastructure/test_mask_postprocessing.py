from __future__ import annotations

import pytest

from orba.application.prepare_sam_input import SamImageGeometry
from orba.application.sam_ports import SamMaskCandidate
from orba.infrastructure.mask_postprocessing import (
    MaskFilterSettings,
    automatic_minimum_mask_area_px,
    sam_masks_to_candidates,
)


@pytest.mark.parametrize(
    ("scan_width", "scan_height", "expected"),
    [(512, 512, 105), (1024, 1024, 420), (2048, 2048, 1678), (512, 1024, 210)],
)
def test_automatic_minimum_mask_area_uses_source_roi(
    scan_width: int, scan_height: int, expected: int
) -> None:
    geometry = _geometry(
        original_width=scan_width + 128,
        original_height=scan_height + 64,
        roi_x=16,
        roi_y=24,
        roi_width=scan_width,
        roi_height=scan_height,
        prepared_width=scan_width // 2,
        prepared_height=scan_height // 2,
    )

    assert automatic_minimum_mask_area_px(geometry) == expected


def test_automatic_minimum_filters_foreground_area_before_nms() -> None:
    overlapping = ((10, 10), (22, 10), (22, 22), (10, 22))
    separate = ((40, 40), (52, 40), (52, 52), (40, 52))
    masks = [
        SamMaskCandidate(contour_points=overlapping, confidence=0.99, area_px=104),
        SamMaskCandidate(contour_points=overlapping, confidence=0.8, area_px=105),
        SamMaskCandidate(contour_points=separate, confidence=0.9, area_px=106),
    ]

    candidates = _convert(
        masks,
        geometry=_geometry(original_width=512, original_height=512),
        settings=MaskFilterSettings(),
    )

    assert [candidate.area_px for candidate in candidates] == [105.0, 106.0]


def test_automatic_minimum_compares_mask_area_after_scaling() -> None:
    contour = ((10, 10), (22, 10), (22, 22), (10, 22))
    candidates = _convert(
        [
            SamMaskCandidate(contour_points=contour, confidence=0.99, area_px=26),
            SamMaskCandidate(contour_points=contour, confidence=0.8, area_px=27),
        ],
        geometry=_geometry(
            original_width=640,
            original_height=600,
            roi_x=16,
            roi_y=24,
            roi_width=512,
            roi_height=512,
            prepared_width=256,
            prepared_height=256,
        ),
        settings=MaskFilterSettings(),
    )

    assert [candidate.area_px for candidate in candidates] == [108.0]


def test_maps_real_multi_point_contour_to_candidate() -> None:
    candidates = _convert(
        [
            SamMaskCandidate(
                contour_points=((0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)),
                confidence=0.9,
                area_px=12.0,
            )
        ],
        geometry=_geometry(original_width=10, original_height=10),
    )

    assert len(candidates) == 1
    assert candidates[0].contour_points == (
        (0, 0),
        (4, 0),
        (4, 2),
        (2, 2),
        (2, 4),
        (0, 4),
    )
    assert candidates[0].area_px == 12.0


def test_maps_roi_contour_into_original_image_coordinates() -> None:
    candidates = _convert(
        [
            SamMaskCandidate(
                contour_points=((10, 10), (20, 10), (20, 20), (10, 20)),
                confidence=0.9,
                area_px=100.0,
            )
        ],
        geometry=_geometry(
            original_width=160,
            original_height=140,
            roi_x=30,
            roi_y=40,
            roi_width=100,
            roi_height=80,
        ),
    )

    assert candidates[0].contour_points == (
        (40, 50),
        (50, 50),
        (50, 60),
        (40, 60),
    )


def test_rejects_contours_that_collapse_after_clipping() -> None:
    candidates = _convert(
        [
            SamMaskCandidate(
                contour_points=((10, 10), (11, 10), (10, 11)),
                confidence=0.9,
                area_px=10.0,
            )
        ],
        geometry=_geometry(original_width=5, original_height=5),
    )

    assert candidates == []


def test_min_area_filter_uses_response_area_when_present() -> None:
    candidates = _convert(
        [
            SamMaskCandidate(
                contour_points=((0, 0), (10, 0), (10, 10), (0, 10)),
                confidence=0.9,
                area_px=4.0,
            )
        ],
        settings=MaskFilterSettings(min_area_px=5.0),
    )

    assert candidates == []


def test_response_area_is_persisted_after_response_area_filtering() -> None:
    candidates = _convert(
        [
            SamMaskCandidate(
                contour_points=((0, 0), (10, 0), (10, 10), (0, 10)),
                confidence=0.9,
                area_px=6.0,
            )
        ],
        settings=MaskFilterSettings(min_area_px=5.0),
    )

    assert len(candidates) == 1
    assert candidates[0].area_px == 6.0


def test_contour_area_is_used_when_response_area_is_absent() -> None:
    candidates = _convert(
        [
            SamMaskCandidate(
                contour_points=((0, 0), (4, 0), (4, 3), (0, 3)),
                confidence=0.9,
            )
        ]
    )

    assert candidates[0].area_px == 12.0


def test_automatic_minimum_requires_reported_foreground_area() -> None:
    candidates = _convert(
        [
            SamMaskCandidate(
                contour_points=((0, 0), (4, 0), (4, 3), (0, 3)),
                confidence=0.9,
            )
        ],
        settings=MaskFilterSettings(),
    )

    assert candidates == []


def test_response_area_is_scaled_into_original_image_pixels() -> None:
    candidates = _convert(
        [
            SamMaskCandidate(
                contour_points=((0, 0), (5, 0), (5, 5), (0, 5)),
                confidence=0.9,
                area_px=25.0,
            )
        ],
        geometry=_geometry(
            original_width=20,
            original_height=20,
            prepared_width=10,
            prepared_height=10,
        ),
    )

    assert candidates[0].area_px == 100.0
    assert candidates[0].contour_points == ((0, 0), (10, 0), (10, 10), (0, 10))


def test_rejects_mask_covering_half_or_more_of_roi() -> None:
    candidates = _convert(
        [
            SamMaskCandidate(
                contour_points=((0, 0), (15, 0), (15, 15), (0, 15)),
                confidence=0.99,
                area_px=200.0,
            )
        ],
        geometry=_geometry(original_width=20, original_height=20),
    )

    assert candidates == []


def test_rejects_bbox_spanning_almost_both_roi_axes() -> None:
    candidates = _convert(
        [
            SamMaskCandidate(
                contour_points=((0, 0), (18, 0), (18, 18), (0, 18)),
                confidence=0.9,
                area_px=20.0,
            )
        ],
        geometry=_geometry(original_width=20, original_height=20),
    )

    assert candidates == []


def test_retains_small_candidate_touching_an_image_edge() -> None:
    candidates = _convert(
        [_mask((0, 2), (4, 6), confidence=0.9)],
        geometry=_geometry(original_width=20, original_height=20),
    )

    assert len(candidates) == 1
    assert candidates[0].contour_points[0] == (0, 2)


def test_retains_candidate_spanning_only_one_roi_axis() -> None:
    candidates = _convert(
        [
            SamMaskCandidate(
                contour_points=((0, 8), (19, 8), (19, 10), (0, 10)),
                confidence=0.9,
                area_px=38.0,
            )
        ],
        geometry=_geometry(original_width=20, original_height=20),
    )

    assert len(candidates) == 1


def test_bbox_nms_suppresses_lower_confidence_overlapping_candidate() -> None:
    candidates = _convert(
        [
            _mask((0, 0), (10, 10), confidence=0.9),
            _mask((1, 1), (11, 11), confidence=0.8),
        ]
    )

    assert len(candidates) == 1
    assert candidates[0].confidence == 0.9
    assert candidates[0].contour_points == ((0, 0), (10, 0), (10, 10), (0, 10))


def test_bbox_nms_preserves_non_overlapping_candidates() -> None:
    candidates = _convert(
        [
            _mask((0, 0), (10, 10), confidence=0.9),
            _mask((12, 0), (18, 6), confidence=0.8),
        ]
    )

    assert len(candidates) == 2


def test_disabled_bbox_nms_preserves_overlapping_candidates() -> None:
    candidates = _convert(
        [
            _mask((0, 0), (10, 10), confidence=0.9),
            _mask((1, 1), (11, 11), confidence=0.8),
        ],
        settings=MaskFilterSettings(nms_enabled=False, nms_iou_threshold=0.3),
    )

    assert len(candidates) == 2


def test_bbox_nms_keeps_candidate_when_iou_equals_threshold() -> None:
    candidates = _convert(
        [
            _mask((0, 0), (10, 10), confidence=0.9),
            _mask((5, 0), (15, 10), confidence=0.8),
        ],
        settings=MaskFilterSettings(nms_iou_threshold=1 / 3),
    )

    assert len(candidates) == 2


def test_bbox_nms_uses_original_order_as_confidence_tie_breaker() -> None:
    candidates = _convert(
        [
            _mask((0, 0), (10, 10), confidence=0.9),
            _mask((1, 1), (11, 11), confidence=0.9),
        ]
    )

    assert len(candidates) == 1
    assert candidates[0].contour_points == ((0, 0), (10, 0), (10, 10), (0, 10))


def test_mask_filter_settings_validate_thresholds_and_mode() -> None:
    with pytest.raises(ValueError, match="min_confidence"):
        MaskFilterSettings(min_confidence=-0.1)

    with pytest.raises(ValueError, match="min_area_px"):
        MaskFilterSettings(min_area_px=-1.0)

    with pytest.raises(ValueError, match="max_area_px"):
        MaskFilterSettings(min_area_px=10.0, max_area_px=5.0)

    with pytest.raises(ValueError, match="nms_iou_threshold"):
        MaskFilterSettings(nms_iou_threshold=1.1)

    with pytest.raises(ValueError, match="nms_mode"):
        MaskFilterSettings(nms_mode="mask")

    with pytest.raises(ValueError, match="max_relative_area"):
        MaskFilterSettings(max_relative_area=0.0)


def test_bbox_nms_handles_degenerate_bounding_box_without_crashing() -> None:
    candidates = _convert(
        [
            SamMaskCandidate(
                contour_points=((0, 0), (0, 1), (0, 2)),
                confidence=0.95,
                area_px=2.0,
            ),
            _mask((0, 0), (10, 10), confidence=0.9),
        ]
    )

    assert len(candidates) == 2


def _convert(
    masks: list[SamMaskCandidate],
    *,
    geometry: SamImageGeometry | None = None,
    settings: MaskFilterSettings | None = None,
):
    return sam_masks_to_candidates(
        masks=masks,
        job_id="job-1",
        geometry=geometry or _geometry(),
        settings=settings or MaskFilterSettings(min_area_px=1.0),
    )


def _geometry(
    *,
    original_width: int = 20,
    original_height: int = 20,
    roi_x: int = 0,
    roi_y: int = 0,
    roi_width: int | None = None,
    roi_height: int | None = None,
    prepared_width: int | None = None,
    prepared_height: int | None = None,
) -> SamImageGeometry:
    actual_roi_width = roi_width or original_width
    actual_roi_height = roi_height or original_height
    return SamImageGeometry(
        original_width_px=original_width,
        original_height_px=original_height,
        roi_x_px=roi_x,
        roi_y_px=roi_y,
        roi_width_px=actual_roi_width,
        roi_height_px=actual_roi_height,
        prepared_width_px=prepared_width or actual_roi_width,
        prepared_height_px=prepared_height or actual_roi_height,
    )


def _mask(
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    *,
    confidence: float,
) -> SamMaskCandidate:
    left, top = top_left
    right, bottom = bottom_right
    return SamMaskCandidate(
        contour_points=(
            (left, top),
            (right, top),
            (right, bottom),
            (left, bottom),
        ),
        confidence=confidence,
        area_px=float((right - left) * (bottom - top)),
    )
