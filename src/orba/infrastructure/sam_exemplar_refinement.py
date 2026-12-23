from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from math import ceil, floor

import cv2
import numpy as np

from orba.application.prepare_sam_input import PreparedSamInput
from orba.application.segmentation_ports import (
    InvalidSegmentationConfigurationError,
    SamExemplarBox,
    SamExemplarRefinement,
    SamExemplarRefinementOutcome as Outcome,
)


logger = logging.getLogger(__name__)
VERSION = 1


@dataclass(frozen=True)
class _Heuristics:
    """Empirical defaults in prepared pixels at the reference scan size."""

    reference_scan_side_px: int = 512
    median_radius_px: int = 1
    padding_px: int = 2
    edge_clearance_px: int = 1
    upper_percentile: float = 98
    minimum_component_area_px: int = 20
    minimum_component_fraction: float = 0.02
    minimum_component_span_px: int = 4
    maximum_center_offset_fraction: float = 0.25
    competing_component_area_ratio: float = 0.40
    minimum_contrast: float = 8
    background_noise_multiplier: float = 3
    bridge_opening_radius_px: int = 2
    split_component_area_ratio: float = 0.25
    minimum_retained_side_fraction: float = 0.35
    minimum_retained_area_fraction: float = 0.15
    minimum_area_saving_fraction: float = 0.10


_DEFAULTS = _Heuristics()


def refine_sam_exemplar(
    prepared: PreparedSamInput, original_box: SamExemplarBox
) -> SamExemplarRefinement:
    rules = _DEFAULTS
    geometry = prepared.geometry
    height, width = geometry.prepared_height_px, geometry.prepared_width_px
    scale = max(1.0, min(height, width) / rules.reference_scan_side_px)
    padding = round(rules.padding_px * scale)
    clearance = round(rules.edge_clearance_px * scale)
    kernel_side = 2 * round(rules.median_radius_px * scale) + 1
    measurements: dict[str, int | float] = {
        "pixel_scale": scale,
        "padding_px": padding,
        "median_kernel_px": kernel_side,
    }

    def finish(outcome: Outcome, box: SamExemplarBox | None = None) -> SamExemplarRefinement:
        logger.info(
            "SAM3 exemplar refinement version=%d roi_mode=%s outcome=%s original=%s refined=%s measurements=%s",
            VERSION, prepared.settings.get("roi_mode"), outcome.value, original_box, box, measurements,
        )
        return SamExemplarRefinement(original_box, box, outcome, VERSION, asdict(rules), measurements)

    try:
        selected = geometry.map_exemplar_to_prepared(original_box)
    except InvalidSegmentationConfigurationError:
        return finish(Outcome.OUTSIDE_SCAN)

    left, top = ceil(selected[0]), ceil(selected[1])
    right, bottom = floor(selected[2]), floor(selected[3])
    crop_width, crop_height = right - left, bottom - top
    if min(crop_width, crop_height) <= max(kernel_side, 2 * padding):
        return finish(Outcome.NO_FOREGROUND)

    # SAM preprocessing produces three identical luminance channels.
    rgb = np.frombuffer(prepared.rgb_bytes, dtype=np.uint8).reshape(height, width, 3)
    gray = cv2.medianBlur(np.ascontiguousarray(rgb[top:bottom, left:right, 0]), kernel_side)
    cap = int(np.percentile(gray, rules.upper_percentile))
    measurements["upper_intensity"] = cap
    if cap == int(gray.min()):
        return finish(Outcome.NO_FOREGROUND)
    threshold, foreground = cv2.threshold(
        np.minimum(gray, cap), 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )
    _, labels, stats, centroids = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    minimum_area = ceil(max(
        rules.minimum_component_area_px * scale**2,
        rules.minimum_component_fraction * crop_width * crop_height,
    ))
    minimum_span = ceil(rules.minimum_component_span_px * scale)
    measurements.update(
        otsu_threshold=threshold, minimum_area_px=minimum_area, minimum_span_px=minimum_span,
    )

    eligible = _eligible_labels(stats, minimum_area, minimum_span)
    measurements["eligible_components"] = len(eligible)
    if eligible.size == 0:
        return finish(Outcome.NO_FOREGROUND)
    largest = eligible[np.argmax(stats[eligible, cv2.CC_STAT_AREA])]
    x, y, body_width, body_height, area = map(int, stats[largest])
    measurements["component_area_px"] = area
    if np.count_nonzero(stats[eligible, cv2.CC_STAT_AREA] >= rules.competing_component_area_ratio * area) > 1:
        return finish(Outcome.AMBIGUOUS)
    body = labels == largest
    border = np.concatenate((
        gray[:padding].ravel(), gray[-padding:].ravel(),
        gray[padding:-padding, :padding].ravel(), gray[padding:-padding, -padding:].ravel(),
    )).astype(np.float32)
    background_level = float(np.median(border))
    background_noise = 1.4826 * float(np.median(np.abs(border - background_level)))
    contrast = float(np.median(gray[body])) - background_level
    measurements.update(contrast=contrast, background_noise=background_noise)
    if contrast < max(rules.minimum_contrast, rules.background_noise_multiplier * background_noise):
        return finish(Outcome.LOW_CONTRAST)

    if min(x, y, crop_width - x - body_width, crop_height - y - body_height) < clearance:
        return finish(Outcome.POSSIBLY_CLIPPED)

    cx, cy = centroids[largest] + 0.5
    if max(abs(cx / crop_width - 0.5), abs(cy / crop_height - 0.5)) > rules.maximum_center_offset_fraction:
        return finish(Outcome.AMBIGUOUS)

    # Opening is only an ambiguity check. Use the original component for the box.
    opening_side = 2 * round(rules.bridge_opening_radius_px * scale) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (opening_side, opening_side))
    opened = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    _, _, opened_stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if len(_eligible_labels(
        opened_stats, max(minimum_area, rules.split_component_area_ratio * area), minimum_span,
    )) > 1:
        return finish(Outcome.AMBIGUOUS)

    padded = (
        max(selected[0], left + x - padding),
        max(selected[1], top + y - padding),
        min(selected[2], left + x + body_width + padding),
        min(selected[3], top + y + body_height + padding),
    )
    width_fraction = (padded[2] - padded[0]) / (selected[2] - selected[0])
    height_fraction = (padded[3] - padded[1]) / (selected[3] - selected[1])
    area_fraction = width_fraction * height_fraction
    measurements["retained_area_fraction"] = area_fraction
    if (min(width_fraction, height_fraction) < rules.minimum_retained_side_fraction
            or area_fraction < rules.minimum_retained_area_fraction):
        return finish(Outcome.EXCESSIVE_REDUCTION)
    if 1 - area_fraction < rules.minimum_area_saving_fraction:
        return finish(Outcome.ALREADY_TIGHT)

    x0, y0, x1, y1 = geometry.map_exemplar_to_original(padded)
    # Preserve the exact source box edges despite floating-point round trips.
    refined = (
        max(original_box[0], x0), max(original_box[1], y0),
        min(original_box[2], x1), min(original_box[3], y1),
    )
    return finish(Outcome.REFINED, refined)


def _eligible_labels(stats: np.ndarray, minimum_area: float, minimum_span: int) -> np.ndarray:
    components = stats[1:]
    return np.flatnonzero(
        (components[:, cv2.CC_STAT_AREA] >= minimum_area)
        & (components[:, cv2.CC_STAT_WIDTH] >= minimum_span)
        & (components[:, cv2.CC_STAT_HEIGHT] >= minimum_span)
    ) + 1
