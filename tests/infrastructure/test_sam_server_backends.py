from __future__ import annotations

import numpy as np
import pytest

from orba.infrastructure.sam_server.backends import (
    SamServerBackendError,
    _mask_to_payload,
    _masks_to_payloads,
)


def test_mask_payload_uses_true_mask_contour_instead_of_bbox() -> None:
    mask = np.zeros((8, 8), dtype=bool)
    mask[1:6, 1:3] = True
    mask[4:6, 1:6] = True

    payload = _mask_to_payload(
        {
            "segmentation": mask,
            "bbox": [1, 1, 5, 5],
            "predicted_iou": 0.91,
            "area": 99,
        }
    )

    assert payload["confidence"] == 0.91
    assert payload["area_px"] == float(mask.sum())
    assert payload["contour_points"] != [[1, 1], [6, 1], [6, 6], [1, 6]]
    assert len(payload["contour_points"]) > 4


def test_mask_payload_prefers_stability_score_when_predicted_iou_is_absent() -> None:
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:4, 1:4] = 1

    payload = _mask_to_payload({"segmentation": mask, "stability_score": 0.82})

    assert payload["confidence"] == 0.82


def test_mask_payload_defaults_confidence_when_scores_are_absent() -> None:
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:4, 1:4] = 1

    payload = _mask_to_payload({"segmentation": mask})

    assert payload["confidence"] == 0.0


def test_mask_payload_rejects_empty_segmentation_masks() -> None:
    with pytest.raises(SamServerBackendError, match="foreground"):
        _mask_to_payload({"segmentation": np.zeros((5, 5), dtype=bool)})


def test_mask_payload_rejects_non_2d_segmentation_masks() -> None:
    with pytest.raises(SamServerBackendError, match="2D"):
        _mask_to_payload({"segmentation": np.zeros((5, 5, 1), dtype=bool)})


def test_masks_to_payloads_rejects_entire_invalid_result() -> None:
    valid_mask = np.zeros((5, 5), dtype=bool)
    valid_mask[1:4, 1:4] = True

    with pytest.raises(SamServerBackendError, match="index 0"):
        _masks_to_payloads(
            [
                {"segmentation": np.zeros((5, 5), dtype=bool)},
                {"segmentation": valid_mask, "predicted_iou": 0.7},
            ]
        )


def test_mask_payload_uses_largest_external_contour() -> None:
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[1:3, 1:3] = 1
    mask[5:10, 5:10] = 1

    payload = _mask_to_payload({"segmentation": mask})

    xs = [point[0] for point in payload["contour_points"]]
    ys = [point[1] for point in payload["contour_points"]]
    assert min(xs) == 5
    assert max(xs) == 9
    assert min(ys) == 5
    assert max(ys) == 9


def test_mask_payload_accepts_tensor_like_segmentation() -> None:
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:4, 1:4] = 1

    payload = _mask_to_payload({"segmentation": TensorLike(mask)})

    assert payload["area_px"] == 9.0


def test_mask_payload_falls_back_to_bbox_when_segmentation_is_missing() -> None:
    payload = _mask_to_payload({"bbox": [2, 3, 4, 5], "area": 20, "predicted_iou": 0.6})

    assert payload == {
        "confidence": 0.6,
        "area_px": 20.0,
        "contour_points": [[2, 3], [6, 3], [6, 8], [2, 8]],
    }


class TensorLike:
    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def detach(self) -> "TensorLike":
        return self

    def cpu(self) -> "TensorLike":
        return self

    def numpy(self) -> np.ndarray:
        return self._array
