"""Validation for the additive point-prompt endpoint."""
from __future__ import annotations

import base64
import binascii

from orba.application.sam_ports import SamPromptPoint


def validate_point_request(payload: dict) -> tuple[int, int, bytes, tuple[SamPromptPoint, ...], bool]:
    if type(payload.get("points_api_version")) is not int or payload["points_api_version"] != 1:
        raise ValueError("Unsupported points API version")
    if not isinstance(payload.get("request_id"), str) or not payload["request_id"] or len(payload["request_id"]) > 128:
        raise ValueError("A request_id of at most 128 characters is required")
    width, height = payload.get("width"), payload.get("height")
    if any(type(v) is not int or v <= 0 for v in (width, height)):
        raise ValueError("Image dimensions must be positive integers")
    if payload.get("mode") != "RGB" or not isinstance(payload.get("rgb_base64"), str):
        raise ValueError("Prepared RGB image data is required")
    try:
        rgb = base64.b64decode(payload["rgb_base64"], validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("Invalid base64 image data") from error
    if len(rgb) != width * height * 3:
        raise ValueError("RGB data length does not match the image dimensions")
    raw_points = payload.get("points")
    if not isinstance(raw_points, list) or not raw_points:
        raise ValueError("A nonempty points list is required")
    points = []
    for raw in raw_points:
        if not isinstance(raw, dict):
            raise ValueError("Each point must contain x, y and label")
        point = SamPromptPoint(raw.get("x"), raw.get("y"), raw.get("label"))
        if not (0 <= point.x < width and 0 <= point.y < height):
            raise ValueError("Point coordinates are outside the prepared image")
        points.append(point)
    if not any(p.label == 1 for p in points):
        raise ValueError("At least one positive point is required")
    multimask = payload.get("multimask_output", True)
    if type(multimask) is not bool:
        raise ValueError("multimask_output must be a boolean")
    return width, height, rgb, tuple(points), multimask
