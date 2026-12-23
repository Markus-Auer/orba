from __future__ import annotations

from math import isfinite
from numbers import Real

from orba.application.sam_ports import SamMaskCandidate, SamSegmentationResponse
from orba.application.sam_ports import SamPointPrediction
from orba.application.sam_ports import sam_backend_identity


def map_point_response(payload: object, *, request_id: str, width: int, height: int,
                       image_digest: str) -> SamPointPrediction:
    if not isinstance(payload, dict) or payload.get("request_id") != request_id:
        raise InvalidSamResponseError("Point response request identity does not match")
    if type(payload.get("points_api_version")) is not int or payload["points_api_version"] != 1:
        raise InvalidSamResponseError("Unsupported points response version")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("prepared_rgb_sha256") != image_digest:
        raise InvalidSamResponseError("Point response image does not match")
    if any(type(metadata.get(key)) is not int or metadata[key] != value
           for key, value in (("width", width), ("height", height))):
        raise InvalidSamResponseError("Point response dimensions do not match")
    response = map_sam_response(payload, expected_width_px=width, expected_height_px=height)
    if any(x < 0 or x >= width or y < 0 or y >= height
           for mask in payload["masks"] for x, y in mask["contour_points"]):
        raise InvalidSamResponseError("Point response coordinates exceed the prepared image")
    for mask in response.masks:
        if any(x >= width or y >= height for x, y in mask.contour_points):
            raise InvalidSamResponseError("Point response contour exceeds the prepared image")
    default = metadata.get("default_mask_index")
    if response.masks:
        if type(default) is not int or not 0 <= default < len(response.masks):
            raise InvalidSamResponseError("Invalid default mask index")
    elif default is not None:
        raise InvalidSamResponseError("An empty prediction cannot have a default mask")
    warnings = metadata.get("warnings", [])
    if not isinstance(warnings, list) or not all(isinstance(w, str) for w in warnings):
        raise InvalidSamResponseError("Invalid point response warnings")
    reported = metadata.get("model_provenance")
    provenance = dict(reported) if isinstance(reported, dict) else {}
    backend = sam_backend_identity(response.model_name, provenance.get("backend"))
    if backend is not None:
        provenance["backend"] = backend
    provenance["prepared_rgb_sha256"] = image_digest
    return SamPointPrediction(response.model_name, tuple(response.masks), default, tuple(warnings), provenance)


class InvalidSamResponseError(ValueError):
    pass


def map_sam_response(
    payload: object,
    *,
    expected_width_px: int | None = None,
    expected_height_px: int | None = None,
) -> SamSegmentationResponse:
    if not isinstance(payload, dict):
        raise InvalidSamResponseError("SAM response must be a JSON object")

    raw_masks = payload.get("masks")
    if not isinstance(raw_masks, list):
        raise InvalidSamResponseError("SAM response must contain a masks list")

    model_name = payload.get("model_name", "unknown")
    if not isinstance(model_name, str):
        raise InvalidSamResponseError("SAM response model_name must be a string")

    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise InvalidSamResponseError("SAM response metadata must be an object")

    _validate_response_dimensions(
        metadata,
        expected_width_px=expected_width_px,
        expected_height_px=expected_height_px,
    )
    masks = [
        _map_mask(
            index,
            raw_mask,
            expected_width_px=expected_width_px,
            expected_height_px=expected_height_px,
        )
        for index, raw_mask in enumerate(raw_masks)
    ]
    return SamSegmentationResponse(model_name=model_name, masks=masks, metadata=dict(metadata))


def _map_mask(
    index: int,
    raw_mask: object,
    *,
    expected_width_px: int | None,
    expected_height_px: int | None,
) -> SamMaskCandidate:
    if not isinstance(raw_mask, dict):
        raise InvalidSamResponseError(f"SAM mask {index} must be an object")

    confidence = raw_mask.get("confidence", raw_mask.get("score"))
    if not _is_finite_number(confidence):
        raise InvalidSamResponseError(f"SAM mask {index} confidence must be numeric")

    if not 0.0 <= float(confidence) <= 1.0:
        raise InvalidSamResponseError(f"SAM mask {index} confidence must be between 0.0 and 1.0")

    contour_points = _map_contour(
        index,
        raw_mask.get("contour_points"),
        expected_width_px=expected_width_px,
        expected_height_px=expected_height_px,
    )
    area_px = raw_mask.get("area_px", raw_mask.get("area"))

    if area_px is not None:
        if not _is_finite_number(area_px) or float(area_px) < 0:
            raise InvalidSamResponseError(
                f"SAM mask {index} area must be a non-negative finite number"
            )
        if (
            expected_width_px is not None
            and expected_height_px is not None
            and float(area_px) > expected_width_px * expected_height_px
        ):
            raise InvalidSamResponseError(
                f"SAM mask {index} area exceeds the prepared image area"
            )

    return SamMaskCandidate(contour_points=contour_points, confidence=float(confidence), area_px=float(area_px) if area_px is not None else None,)


def _map_contour(
    index: int,
    raw_contour: object,
    *,
    expected_width_px: int | None,
    expected_height_px: int | None,
) -> tuple[tuple[int, int], ...]:
    if not isinstance(raw_contour, list):
        raise InvalidSamResponseError(f"SAM mask {index} contour_points must be a list")

    points: list[tuple[int, int]] = []
    for point_index, raw_point in enumerate(raw_contour):
        if not isinstance(raw_point, list | tuple) or len(raw_point) != 2:
            raise InvalidSamResponseError(f"SAM mask {index} point {point_index} must contain x and y")

        x, y = raw_point
        if not _is_finite_number(x) or not _is_finite_number(y):
            raise InvalidSamResponseError(f"SAM mask {index} point {point_index} coordinates must be numeric")

        rounded_x = round(float(x))
        rounded_y = round(float(y))
        if rounded_x < 0 or rounded_y < 0:
            raise InvalidSamResponseError(
                f"SAM mask {index} point {point_index} coordinates must be non-negative"
            )
        if expected_width_px is not None and rounded_x > expected_width_px:
            raise InvalidSamResponseError(
                f"SAM mask {index} point {point_index} x coordinate exceeds the prepared image"
            )
        if expected_height_px is not None and rounded_y > expected_height_px:
            raise InvalidSamResponseError(
                f"SAM mask {index} point {point_index} y coordinate exceeds the prepared image"
            )
        points.append((rounded_x, rounded_y))

    if len(points) < 3 or len(set(points)) < 3:
        raise InvalidSamResponseError(f"SAM mask {index} contour must contain at least three points")
    if _polygon_area(points) <= 0:
        raise InvalidSamResponseError(
            f"SAM mask {index} contour must enclose a positive area"
        )

    return tuple(points)


def _validate_response_dimensions(
    metadata: dict[str, object],
    *,
    expected_width_px: int | None,
    expected_height_px: int | None,
) -> None:
    for key, expected in (
        ("width", expected_width_px),
        ("height", expected_height_px),
    ):
        if key not in metadata or expected is None:
            continue
        value = metadata[key]
        if not isinstance(value, int) or isinstance(value, bool) or value != expected:
            raise InvalidSamResponseError(
                f"SAM response metadata {key} does not match the prepared image"
            )


def _is_finite_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(float(value))


def _polygon_area(points: list[tuple[int, int]]) -> float:
    total = 0
    for index, (x1, y1) in enumerate(points):
        x2, y2 = points[(index + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0
