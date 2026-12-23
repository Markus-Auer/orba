"""Original-data crop preparation. No SAM or Qt dependency."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import ceil
import os

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from orba.application.alignment_ports import AlignmentSettings, AlignmentSourceError, CancellationToken
from orba.domain.images import RegisteredImage


@dataclass
class SourcePixels:
    values: np.ndarray
    valid: np.ndarray
    display: np.ndarray
    mode: str | None = None
    transparent_value: int | None = None


def representation_for_mode(mode: str) -> str:
    """Match the measurement decoder, including palette and grayscale-alpha modes."""
    return "scalar" if mode in {"1", "L", "I", "F", "I;16", "I;16B", "I;16L"} else "rendered_luminance"


@dataclass(frozen=True)
class SourceRepresentation:
    representation: str
    mode: str
    source_sha256: str
    dimensions: tuple[int, int]
    signature: tuple[int, ...]


def _source_signature(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def inspect_source(image: RegisteredImage, cancel: CancellationToken,
                   cached: SourceRepresentation | None = None) -> SourceRepresentation:
    """Validate and decode once; unchanged sources need only an open/stat check.

    No pixels are retained. The actual analysis still independently verifies and
    decodes its measurement source. Desktop reuse additionally requires its file
    watcher; explicit reloads and callers without a watcher must inspect afresh.
    """
    cancel.check()
    try:
        with open(image.original_path, "rb") as stream:
            signature = _source_signature(os.fstat(stream.fileno()))
            dimensions = (image.width_px, image.height_px)
            if (cached is not None and cached.signature == signature
                    and cached.source_sha256 == image.content_sha256 and cached.dimensions == dimensions):
                if _source_signature(os.stat(image.original_path)) != signature:
                    raise AlignmentSourceError("Source image changed during inspection")
                cancel.check()
                return cached
            digest = sha256()
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
                cancel.check()
            if digest.hexdigest() != image.content_sha256:
                raise AlignmentSourceError("Source image changed since registration; saved analyses retained")
            # Keep the filename-based first-frame and TIFF orientation convention.
            with Image.open(image.original_path) as source:
                source.load()
                if source.size != dimensions:
                    raise AlignmentSourceError("Decoded source dimensions differ from registration")
                info = SourceRepresentation(representation_for_mode(source.mode), source.mode,
                                            image.content_sha256, dimensions, signature)
            if (_source_signature(os.fstat(stream.fileno())) != signature
                    or _source_signature(os.stat(image.original_path)) != signature):
                raise AlignmentSourceError("Source image changed during inspection")
        cancel.check()
        return info
    except (OSError, ValueError, SyntaxError) as error:
        if isinstance(error, AlignmentSourceError):
            raise
        raise AlignmentSourceError("The registered source image is missing or unreadable; saved analyses retained") from error


@dataclass
class CandidateCrop:
    candidate_id: str
    origin: tuple[int, int]
    center: tuple[float, float]
    mask: np.ndarray
    valid: np.ndarray
    texture: np.ndarray
    texture_support: np.ndarray
    bright: np.ndarray
    display: np.ndarray
    axis: float
    anisotropy: float
    radius: float
    reasons: tuple[str, ...]


def load_source(image: RegisteredImage, cancel: CancellationToken, cached: SourcePixels | None = None) -> SourcePixels:
    cancel.check()
    try:
        with open(image.original_path, "rb") as stream:
            def signature(stat):
                return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
            original_signature = signature(os.fstat(stream.fileno()))
            digest = sha256()
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
                cancel.check()
            if digest.hexdigest() != image.content_sha256:
                raise AlignmentSourceError("Source image changed since registration; saved alignment was retained")
            if signature(os.stat(image.original_path)) != original_signature:
                raise AlignmentSourceError("Source image changed during alignment input preparation")
            if cached is not None:
                return cached
            # Use the exact existing SAM filename-based Pillow convention. TIFF
            # orientation can differ between Pillow's path and file-object routes.
            with Image.open(image.original_path) as source:
                source.load()
                if source.size != (image.width_px, image.height_px):
                    raise AlignmentSourceError("Decoded source dimensions differ from registration")
                mode = source.mode
                scalar = representation_for_mode(mode) == "scalar"
                transparent_value = source.info.get("transparency") if scalar else None
                if scalar:
                    # Preserve native integer precision, including 32-bit scalar
                    # offsets; conversion follows background subtraction below.
                    values = np.asarray(source).copy()[..., None]
                    valid = np.isfinite(values).all(axis=2)
                    samples = values[..., 0][valid]
                    if values.dtype == bool:
                        low, high = 0., 1.
                    else:
                        low, high = np.percentile(samples, (1, 99.8)) if samples.size else (0, 0)
                    gray = np.clip((np.nan_to_num(values[..., 0], nan=0, posinf=0, neginf=0) - low) / max(float(high - low), 1e-6), 0, 1)
                    display = np.repeat((gray * 255).astype(np.uint8)[..., None], 3, axis=2)
                else:
                    rgba = np.array(source.convert("RGBA"))
                    display = rgba[..., :3].copy()
                    values = display.astype(np.float32)
                    valid = rgba[..., 3] == 255
            if signature(os.stat(image.original_path)) != original_signature:
                raise AlignmentSourceError("Source image changed during alignment input preparation")
        cancel.check()
        return SourcePixels(np.nan_to_num(values, nan=0, posinf=0, neginf=0), valid, display, mode, transparent_value)
    except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError) as error:
        if isinstance(error, AlignmentSourceError):
            raise
        raise AlignmentSourceError("The registered source image is missing or unreadable") from error


def polygon_mask(shape: tuple[int, int], contour, origin=(0, 0)) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    points = np.array(contour, dtype=np.int32) - np.array(origin, dtype=np.int32)
    cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def _background(values: np.ndarray, mask: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, str]:
    outer = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    background = outer & ~mask & valid
    ys, xs = np.nonzero(background)
    if len(xs) < 32:
        samples = values[background] if len(xs) else values[mask & valid]
        median = np.median(samples, axis=0) if len(samples) else np.zeros(values.shape[2])
        return values - median, "background median fallback"
    # Bounded deterministic sample avoids a large least-squares allocation.
    stride = max(1, len(xs) // 4096)
    xs, ys = xs[::stride], ys[::stride]
    scale = max(mask.shape)
    design = np.column_stack((xs / scale, ys / scale, np.ones(len(xs))))
    samples = values[ys, xs]
    keep = np.ones(len(xs), bool)
    for _ in range(3):
        if keep.sum() < 16 or np.linalg.matrix_rank(design[keep]) < 3:
            return values - np.median(samples, axis=0), "background median fallback"
        coefficients = np.linalg.lstsq(design[keep], samples[keep], rcond=None)[0]
        residual = np.linalg.norm(samples - design @ coefficients, axis=1)
        median = np.median(residual)
        mad = np.median(np.abs(residual - median))
        keep = residual <= median + max(3 * 1.4826 * mad, 1e-5)
    grid_y, grid_x = np.indices(mask.shape)
    plane = (grid_x[..., None] / scale * coefficients[0]
             + grid_y[..., None] / scale * coefficients[1] + coefficients[2])
    return (values - plane).astype(np.float32), ""


def prepare_crop(source: SourcePixels, candidate_id: str, contour,
                 excluded_contours, roi, settings: AlignmentSettings) -> CandidateCrop:
    h, w = source.valid.shape
    points = np.array(contour)
    if len(points) < 3 or np.any(points < 0) or np.any(points[:, 0] >= w) or np.any(points[:, 1] >= h):
        raise ValueError("Candidate contour is outside the source image")
    if cv2.contourArea(points.astype(np.float32)) <= 0:
        raise ValueError("Candidate polygon has no two-dimensional area")
    span = points.max(axis=0) - points.min(axis=0) + 1
    padding = max(8, ceil(float(span.max()) * .2))
    left, top = np.maximum(0, points.min(axis=0) - padding)
    right, bottom = np.minimum((w, h), points.max(axis=0) + padding + 1)
    origin = int(left), int(top)
    sl = np.s_[top:bottom, left:right]
    mask = polygon_mask((bottom - top, right - left), contour, origin)
    valid = source.valid[sl].copy()
    if roi is not None:
        x, y, rw, rh = roi
        gy, gx = np.indices(mask.shape)
        valid &= (gx + left >= x) & (gx + left < x + rw) & (gy + top >= y) & (gy + top < y + rh)
    neighbors = np.zeros_like(mask)
    for other in excluded_contours:
        other_points = np.asarray(other)
        if (other_points[:, 0].max() < left or other_points[:, 0].min() >= right
                or other_points[:, 1].max() < top or other_points[:, 1].min() >= bottom):
            continue
        neighbors |= polygon_mask(mask.shape, other, origin)
    reasons = []
    if points[:, 0].min() == 0 or points[:, 1].min() == 0 or points[:, 0].max() == w - 1 or points[:, 1].max() == h - 1:
        reasons.append("candidate touches image boundary")
    if np.any(mask & neighbors):
        reasons.append("overlapping neighbor excluded from appearance")
    valid &= ~neighbors
    if mask.sum() < 9 or (mask & valid).sum() < 9:
        raise ValueError("Insufficient valid candidate pixels")
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    covariance = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"]
    eigenvalues, vectors = np.linalg.eigh(covariance)
    axis = float(np.degrees(np.arctan2(vectors[1, -1], vectors[0, -1])))
    anisotropy = float((eigenvalues[-1] - eigenvalues[0]) / max(eigenvalues.sum(), 1e-8))
    radius = float(np.linalg.norm(points - (cx + left, cy + top), axis=1).max())
    values = source.values[sl]
    corrected, fallback = _background(values, mask, valid)
    if fallback:
        reasons.append(fallback)
    normalized = np.zeros_like(corrected, np.float32)
    support = mask & valid
    for channel in range(values.shape[2]):
        samples = corrected[..., channel][support]
        middle = np.median(samples)
        robust = 1.4826 * np.median(np.abs(samples - middle))
        if robust <= 1e-6:
            low, high = np.percentile(samples, (5, 95))
            robust = (high - low) / 3.29
        # A flat body with a few extreme spots is not reliable body texture.
        if robust > 1e-6:
            normalized[..., channel] = np.clip((corrected[..., channel] - middle) / robust, -3, 3)
    luminance = corrected[..., 0] if values.shape[2] == 1 else corrected @ np.array([.299, .587, .114], np.float32)
    # Mask-normalized smoothing avoids artificial contrast at invalid boundaries.
    def smooth(sigma):
        weights = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
        return cv2.GaussianBlur(luminance * valid, (0, 0), sigma) / np.maximum(weights, 1e-6)
    response = np.zeros(mask.shape, np.float32)
    for factor in settings.bright_scales:
        sigma = max(1.0, float(span.max()) * factor)
        response = np.maximum(response, smooth(sigma) - smooth(2 * sigma))
    samples = response[support]
    middle = np.median(samples)
    deviation = 1.4826 * np.median(np.abs(samples - middle))
    threshold = middle + settings.bright_threshold * max(float(deviation), 1e-5)
    hot = support & (response > threshold)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8))
    bright = np.zeros_like(response)
    bright_support = np.zeros_like(mask)
    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        if area >= 2:
            component = labels == index
            bright_support |= component
            if area <= max(3, mask.sum() * .10):
                bright[component] = np.minimum(response[component] / max(threshold, 1e-5), 3)
    bright = cv2.GaussianBlur(bright, (0, 0), 1) * support
    texture_support = support.astype(np.float32)
    texture_support[bright_support] *= settings.texture_bright_region_weight
    return CandidateCrop(candidate_id, origin, (cx + left, cy + top), mask, valid,
                         normalized, texture_support, bright, source.display[sl].copy(),
                         axis, anisotropy, radius, tuple(reasons))
