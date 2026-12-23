from __future__ import annotations

import pytest

from orba.infrastructure.sam_response_mapping import InvalidSamResponseError, map_sam_response


def test_maps_valid_sam_response() -> None:
    result = map_sam_response(
        {
            "model_name": "sam",
            "metadata": {"device": "cpu"},
            "masks": [
                {
                    "confidence": 0.8,
                    "area_px": 12,
                    "contour_points": [[0, 0], [4, 0], [4, 3], [0, 3]],
                }
            ],
        }
    )

    assert result.model_name == "sam"
    assert result.masks[0].confidence == 0.8
    assert result.masks[0].contour_points == ((0, 0), (4, 0), (4, 3), (0, 3))
    assert result.masks[0].area_px == 12.0


def test_maps_valid_sam_response_with_many_contour_points_and_area_alias() -> None:
    result = map_sam_response(
        {
            "model_name": "sam",
            "masks": [
                {
                    "confidence": 0.8,
                    "area": 14,
                    "contour_points": [[0, 0], [4, 0], [4, 2], [2, 2], [2, 4], [0, 4]],
                }
            ],
        }
    )

    assert result.masks[0].area_px == 14.0
    assert result.masks[0].contour_points == ((0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4))


def test_rejects_invalid_sam_response_contour() -> None:
    with pytest.raises(InvalidSamResponseError, match="at least three points"):
        map_sam_response(
            {
                "masks": [
                    {
                        "confidence": 0.8,
                        "contour_points": [[0, 0], [1, 1]],
                    }
                ]
            }
        )


def test_empty_mask_collection_is_valid() -> None:
    result = map_sam_response(
        {
            "model_name": "sam",
            "metadata": {"width": 10, "height": 8},
            "masks": [],
        },
        expected_width_px=10,
        expected_height_px=8,
    )

    assert result.masks == []


@pytest.mark.parametrize(
    "mask",
    [
        {
            "confidence": float("nan"),
            "area_px": 4,
            "contour_points": [[0, 0], [2, 0], [2, 2]],
        },
        {
            "confidence": 0.8,
            "area_px": -1,
            "contour_points": [[0, 0], [2, 0], [2, 2]],
        },
        {
            "confidence": 0.8,
            "area_px": 101,
            "contour_points": [[0, 0], [2, 0], [2, 2]],
        },
        {
            "confidence": 0.8,
            "area_px": 4,
            "contour_points": [[-1, 0], [2, 0], [2, 2]],
        },
        {
            "confidence": 0.8,
            "area_px": 4,
            "contour_points": [[0, 0], [11, 0], [2, 2]],
        },
        {
            "confidence": 0.8,
            "area_px": 4,
            "contour_points": [[0, 0], [1, 1], [2, 2]],
        },
    ],
)
def test_rejects_malformed_mask_values(mask) -> None:
    with pytest.raises(InvalidSamResponseError):
        map_sam_response(
            {
                "model_name": "sam",
                "metadata": {"width": 10, "height": 10},
                "masks": [mask],
            },
            expected_width_px=10,
            expected_height_px=10,
        )


def test_rejects_inconsistent_response_dimensions() -> None:
    with pytest.raises(InvalidSamResponseError, match="width"):
        map_sam_response(
            {
                "model_name": "sam",
                "metadata": {"width": 9, "height": 10},
                "masks": [],
            },
            expected_width_px=10,
            expected_height_px=10,
        )
