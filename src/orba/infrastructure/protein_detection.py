"""Per-DNAO threshold estimation and independent native-pixel disk measurements."""
import cv2
import numpy as np

from orba.application.protein_analysis_queries import spatial_key
from orba.domain.images import new_id, utc_now
from orba.domain.protein_analysis import (
    CandidateProteinResult, MIN_COVERAGE, ProteinAnalysisRun, ROUND_OFF, SiteMeasurement,
)
from orba.infrastructure.candidate_crops import load_source, polygon_mask
from orba.infrastructure.protein_otsu import (
    NativeAllocationLimit, check_bounds, circle_pixel_count, corrected, fit_plane, intensity, observations,
    otsu_threshold, site_pixels,
)


def body_threshold(source, contour, neighbors, roi, diagnostics, cancel):
    points = np.asarray(contour)
    h, w = source.valid.shape
    if (len(points) < 3 or np.any(points < 0) or np.any(points[:, 0] >= w)
            or np.any(points[:, 1] >= h) or cv2.contourArea(points.astype(np.float32)) <= 0):
        return "invalid_contour"
    left, top = map(int, points.min(axis=0))
    right, bottom = map(int, points.max(axis=0)+1)
    bounds = left, top, right, bottom
    check_bounds(right-left, bottom-top)
    valid = observations(source, bounds, neighbors, roi)
    valid &= polygon_mask(valid.shape, contour, (left, top))
    values = intensity(source, bounds)[valid]
    diagnostics["valid_body_pixels"] = int(values.size)
    if values.size == 0:
        return "insufficient_body_support"
    if source.values.dtype == bool:
        return "binary_intensity_not_evaluable"
    y, x = np.nonzero(valid)
    x += left
    y += top
    tolerance = float(ROUND_OFF * np.finfo(float).eps * np.abs(values).max())
    plane = fit_plane(x, y, values, tolerance, cancel)
    if plane is None:
        return "insufficient_body_support"
    residual = corrected(values, x, y, plane)
    cancel.check()
    threshold = otsu_threshold(residual, tolerance)
    diagnostics.update(background=plane, corrected_min=float(residual.min()), corrected_max=float(residual.max()),
                       roundoff_tolerance=tolerance, threshold=threshold)
    if threshold is None:
        return "uniform_corrected_body"
    return None


def analyze_crop(source, candidate, neighbors, roi, alignment, sites, settings, cancel):
    diagnostics = {"representation": settings.representation, "native_dtype": str(source.values.dtype),
                   "source_mode": source.mode, "threshold": None, "background": None}
    try:
        reason = body_threshold(source, candidate.contour_points, neighbors, roi, diagnostics, cancel)
    except NativeAllocationLimit as error:
        reason = str(error)
    measurements = []
    inverse = alignment.effective_transform.inverse()
    for site in sites:
        cancel.check()
        x, y = inverse.apply((site.position.x, site.position.y))
        try:
            _, valid, bright = site_pixels(source, x, y, site.radius, neighbors, roi,
                                           diagnostics["background"], diagnostics["threshold"])
        except NativeAllocationLimit as error:
            measurements.append(SiteMeasurement(site.site_id, site.radius, x, y, reason=str(error)))
            continue
        total = circle_pixel_count(x, y, site.radius)
        count = int(valid.sum())
        bright_count = int(bright.sum()) if bright is not None else None
        dark_count = count-bright_count if bright_count is not None else None
        failure = reason or ("insufficient_site_coverage" if count/total < MIN_COVERAGE else None)
        measurements.append(SiteMeasurement(site.site_id, site.radius, x, y, total, count,
                                            bright_count, dark_count, failure))
    return tuple(measurements), diagnostics, reason


class NativeProteinAnalysisProcessor:
    def __init__(self):
        self.decode_count = 0
        self.processed_count = 0

    def compute(self, snapshot, settings, cancel, progress=lambda *_: None):
        source = load_source(snapshot.alignment.image, cancel)
        self.decode_count += 1
        representation = "scalar" if source.values.shape[2] == 1 else "rendered_luminance"
        if representation != settings.representation:
            raise ValueError(f"Source requires the {representation} intensity representation")
        rows = {a.candidate_id: a for a in snapshot.alignment.collection.alignments}
        candidates = sorted(snapshot.alignment.candidates, key=spatial_key)
        sites = tuple(sorted(snapshot.definition.sites, key=lambda s: s.number))
        results = []
        for number, candidate in enumerate(candidates, 1):
            cancel.check()
            progress(number-1, len(candidates), f"Analyzing Candidate {number}")
            row = rows.get(candidate.candidate_id)
            reasons = tuple(row.reasons) if row else ()
            if row is None or row.quality == "unalignable":
                reason = "missing_or_unusable_alignment"
                diagnostics = {"threshold": None, "background": None, "source_mode": source.mode,
                               "native_dtype": str(source.values.dtype), "representation": representation}
                measurements = tuple(SiteMeasurement(s.site_id, s.radius, reason=reason) for s in sites)
            else:
                neighbors = [c.contour_points for c in candidates if c.candidate_id != candidate.candidate_id]
                measurements, diagnostics, reason = analyze_crop(
                    source, candidate, neighbors, snapshot.alignment.roi, row, sites, settings, cancel)
            if reason:
                reasons += (reason,)
            results.append(CandidateProteinResult(candidate.candidate_id, number, measurements,
                bool(row and row.quality in {"ambiguous", "needs_review"}), candidate.source == "mock",
                reasons, diagnostics))
            self.processed_count += 1
            progress(number, len(candidates), f"Analyzed {number} of {len(candidates)} DNAOs")
        cancel.check()
        return ProteinAnalysisRun(new_id(), snapshot.alignment.job_id, snapshot.alignment.image.image_id,
            utc_now().isoformat(), settings, snapshot.input_fingerprint, snapshot.manifest, tuple(results))
