"""Explainable masked rigid search. All rescaling is temporary and shared per pair."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, isclose

import cv2
import numpy as np

from orba.application.alignment_ports import (
    AlignmentInput, AlignmentSettings, CancellationToken, ImageBuffer, Progress,
)
from orba.domain.alignment import CandidateAlignment, ReferenceSnapshot, RigidTransform, wrap_angle
from orba.infrastructure.candidate_crops import CandidateCrop, load_source, prepare_crop


def warp_crop(crop: CandidateCrop, array: np.ndarray, angle: float, size: int,
              scale: float, translation=(0., 0.), *, nearest=False, reflected=False) -> np.ndarray:
    xx, xy, yx, yy = (v * scale for v in RigidTransform(angle, reflected=reflected).linear)
    cx, cy = crop.center[0] - crop.origin[0], crop.center[1] - crop.origin[1]
    mid = (size - 1) / 2
    matrix = np.array([[xx, xy, mid + scale * translation[0] - xx * cx - xy * cy],
                       [yx, yy, mid + scale * translation[1] - yx * cx - yy * cy]], np.float64)
    result = cv2.warpAffine(array.astype(np.float32), matrix, (size, size),
                            flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if array.ndim == 3 and result.ndim == 2:
        result = result[..., None]
    return result


def masked_ncc(reference, moving, reference_mask, moving_mask) -> float | None:
    """Direct weighted overlap oracle, also used for native-resolution refinement."""
    weights = reference_mask * moving_mask
    n = weights.sum()
    if n < 8:
        return None
    rmean, mmean = (reference * weights).sum() / n, (moving * weights).sum() / n
    r, m = reference - rmean, moving - mmean
    denominator = np.sqrt((r * r * weights).sum() * (m * m * weights).sum())
    if denominator < 1e-6:
        return None
    return float(np.clip((r * m * weights).sum() / denominator, -1, 1))


def masked_ncc_surface(reference, moving, reference_mask, moving_mask, bound: int):
    """Six linear cross-correlations; no circular wraparound or zero-padding evidence."""
    size = reference.shape[0]
    shape = (size * 2, size * 2)
    offsets = np.arange(-bound, bound + 1)
    indices = np.ix_(offsets % shape[0], offsets % shape[1])
    def fft(a):
        return np.fft.rfft2(a, s=shape)
    def cross(a, b):
        return np.fft.irfft2(a * np.conj(b), s=shape)[indices]
    r0, m0 = fft(reference_mask), fft(moving_mask)
    r1, m1 = fft(reference * reference_mask), fft(moving * moving_mask)
    n = np.maximum(cross(r0, m0), 1e-8)
    sr, sm = cross(r1, m0), cross(r0, m1)
    vr = np.maximum(cross(fft(reference ** 2 * reference_mask), m0) - sr ** 2 / n, 0)
    vm = np.maximum(cross(r0, fft(moving ** 2 * moving_mask)) - sm ** 2 / n, 0)
    denominator = np.sqrt(vr * vm)
    valid = (n >= 8) & (denominator > 1e-5)
    correlation = np.zeros_like(n)
    np.divide(cross(r1, m1) - sr * sm / n, denominator, out=correlation, where=valid)
    return np.clip(correlation, -1, 1), valid


@dataclass(frozen=True)
class Fit:
    angle: float
    x: float
    y: float
    geometry: float
    texture: float | None
    bright: float | None
    overlap: float
    score: float
    reflected: bool = False


def combined_score(geometry, texture, bright, settings):
    """Unavailable texture never increases the bright channel above its cap."""
    g = settings.geometry_weight
    t = settings.texture_weight if texture is not None else 0
    b = settings.bright_weight if bright is not None else 0
    if g + t == 0:
        # Geometry fallback is explicit; bright spots alone cannot establish reliability.
        g = 1
    bw = min(.1, b / (settings.geometry_weight + settings.texture_weight + settings.bright_weight))
    return (1 - bw) * (g * geometry + t * (0 if texture is None else texture)) / (g + t) + bw * (0 if bright is None else bright)


class _PairSearch:
    def __init__(self, reference: CandidateCrop, reference_angle: float, moving: CandidateCrop,
                 settings: AlignmentSettings, cancel: CancellationToken, *, reference_reflected=False):
        self.reference, self.moving = reference, moving
        self.reference_angle, self.settings, self.cancel = reference_angle, settings, cancel
        self.reference_reflected = reference_reflected
        self.native_size = max(16, ceil(2 * max(reference.radius, moving.radius) + 18))
        self.size = min(settings.working_extent, self.native_size)
        self.scale = self.size / self.native_size
        self.bound_native = max(1., settings.translation_fraction * 2 * reference.radius)
        self.bound = max(1, ceil(self.bound_native * self.scale))
        self.ref = self._planes(reference, reference_angle, reference_reflected)
        self.cache: dict[tuple[bool, float], Fit] = {}
        # Reuse all fixed reference Fourier transforms throughout the angle search.
        self.shape = (2 * self.size, 2 * self.size)
        self._reference_ffts: dict[str, np.ndarray] = {}
        self._native_reference = None
        self.offsets = np.arange(-self.bound, self.bound + 1)
        self.indices = np.ix_(self.offsets % self.shape[0], self.offsets % self.shape[1])
        inside = np.abs(self.offsets / self.scale) <= self.bound_native + 1e-6
        self.allowed = inside[:, None] & inside[None, :]

    def _planes(self, crop, angle, reflected=False):
        return dict(mask=warp_crop(crop, crop.mask, angle, self.size, self.scale, nearest=True, reflected=reflected),
                    support=warp_crop(crop, crop.texture_support, angle, self.size, self.scale, reflected=reflected),
                    texture=warp_crop(crop, crop.texture, angle, self.size, self.scale, reflected=reflected),
                    bright=warp_crop(crop, crop.bright, angle, self.size, self.scale, reflected=reflected))

    def fit(self, angle: float, reflected: bool = False) -> Fit:
        angle = round(wrap_angle(angle), 4)
        key = reflected, angle
        if key in self.cache:
            return self.cache[key]
        self.cancel.check()
        moving, reference = self._planes(self.moving, angle, reflected), self.ref
        offsets, indices = self.offsets, self.indices
        moving_ffts = {}
        def cross(name, ra, ma):
            if name not in self._reference_ffts:
                self._reference_ffts[name] = np.fft.rfft2(ra, s=self.shape)
            # Each named moving term is reused within this evaluation too.
            key = id(ma)
            if key not in moving_ffts:
                moving_ffts[key] = np.fft.rfft2(ma, s=self.shape)
            return np.fft.irfft2(self._reference_ffts[name] * np.conj(moving_ffts[key]), s=self.shape)[indices]
        intersection = np.maximum(cross("mask", reference["mask"], moving["mask"]), 0)
        ar, am = reference["mask"].sum(), moving["mask"].sum()
        geometry = 2 * intersection / max(float(ar + am), 1)
        overlap = intersection / max(float(min(ar, am)), 1)
        texture = None
        texture_valid = None
        if self.settings.texture_weight:
            # Explicit references keep temporary array identities alive during FFT caching.
            terms = []
            rm, mm = reference["support"], moving["support"]
            n = np.maximum(cross("support", rm, mm), 1e-8)
            correlations, validities = [], []
            for channel in range(reference["texture"].shape[2]):
                r, m = reference["texture"][..., channel], moving["texture"][..., channel]
                rw, mw, r2w, m2w = r * rm, m * mm, r * r * rm, m * m * mm
                terms.extend((rw, mw, r2w, m2w))
                sr = cross(f"r{channel}", rw, mm)
                sm = cross("support", rm, mw)
                numerator = cross(f"r{channel}", rw, mw) - sr * sm / n
                vr = np.maximum(cross(f"r2{channel}", r2w, mm) - sr ** 2 / n, 0)
                vm = np.maximum(cross("support", rm, m2w) - sm ** 2 / n, 0)
                denominator = np.sqrt(vr * vm)
                valid = (n >= 8) & (denominator > 1e-5)
                rho = np.zeros_like(n)
                np.divide(numerator, denominator, out=rho, where=valid)
                correlations.append((np.clip(rho, -1, 1) + 1) / 2)
                validities.append(valid)
            count = np.sum(validities, axis=0)
            texture = np.sum(np.array(correlations) * validities, axis=0) / np.maximum(count, 1)
            texture_valid = count > 0
        bright = None
        if self.settings.bright_weight:
            denominator = np.linalg.norm(reference["bright"]) * np.linalg.norm(moving["bright"])
            if denominator > 1e-5:
                bright = np.clip(cross("bright", reference["bright"], moving["bright"]) / denominator, 0, 1)
        # Assemble arrays without treating unavailable texture pixels as measurements.
        no_texture = combined_score(geometry, None, bright, self.settings)
        scores = no_texture if texture is None else np.where(
            texture_valid, combined_score(geometry, texture, bright, self.settings), no_texture)
        scores = np.where((overlap >= self.settings.minimum_overlap) & self.allowed, scores, -1)
        iy, ix = np.unravel_index(np.argmax(scores), scores.shape)
        result = Fit(angle, float(offsets[ix] / self.scale), float(offsets[iy] / self.scale),
                     float(geometry[iy, ix]),
                     None if texture is None or not texture_valid[iy, ix] else float(texture[iy, ix]),
                     None if bright is None else float(bright[iy, ix]), float(overlap[iy, ix]), float(scores[iy, ix]), reflected)
        self.cache[key] = result
        return result

    def native_fit(self, fit: Fit) -> Fit:
        self.cancel.check()
        size = self.native_size
        reference, moving = self.reference, self.moving
        if self._native_reference is None:
            self._native_reference = (
                warp_crop(reference, reference.mask, self.reference_angle, size, 1, nearest=True, reflected=self.reference_reflected),
                warp_crop(reference, reference.texture_support, self.reference_angle, size, 1, reflected=self.reference_reflected),
                warp_crop(reference, reference.texture, self.reference_angle, size, 1, reflected=self.reference_reflected),
                warp_crop(reference, reference.bright, self.reference_angle, size, 1, reflected=self.reference_reflected))
        rm, rs, rt, rb = self._native_reference
        best = replace(fit, score=-2)
        # Cover a coarse-grid half-pixel in source units, then refine down to .5 px.
        # A fixed +/- .5 source-pixel search would miss shifts after downsampling.
        step = max(.5, ceil(1 / self.scale) / 2)
        center_x, center_y = fit.x, fit.y
        while True:
            for dy in (-step, 0., step):
                for dx in (-step, 0., step):
                    self.cancel.check()
                    x, y = center_x + dx, center_y + dy
                    if max(abs(x), abs(y)) > self.bound_native + .5:
                        continue
                    mm = warp_crop(moving, moving.mask, fit.angle, size, 1, (x, y), nearest=True, reflected=fit.reflected)
                    ms = warp_crop(moving, moving.texture_support, fit.angle, size, 1, (x, y), reflected=fit.reflected)
                    mt = warp_crop(moving, moving.texture, fit.angle, size, 1, (x, y), reflected=fit.reflected)
                    mb = warp_crop(moving, moving.bright, fit.angle, size, 1, (x, y), reflected=fit.reflected)
                    intersection = float((rm * mm).sum())
                    overlap = intersection / max(float(min(rm.sum(), mm.sum())), 1)
                    geometry = 2 * intersection / max(float(rm.sum() + mm.sum()), 1)
                    correlations = [masked_ncc(rt[..., i], mt[..., i], rs, ms) for i in range(rt.shape[2])] if self.settings.texture_weight else []
                    correlations = [r for r in correlations if r is not None]
                    texture = (float(np.mean(correlations)) + 1) / 2 if correlations else None
                    denominator = np.linalg.norm(rb) * np.linalg.norm(mb)
                    bright = float(np.clip((rb * mb).sum() / denominator, 0, 1)) if denominator > 1e-5 else None
                    score = combined_score(geometry, texture, bright, self.settings) if overlap >= self.settings.minimum_overlap else -1
                    if score > best.score:
                        best = Fit(fit.angle, x, y, geometry, texture, bright, overlap, float(score), fit.reflected)
            if step == .5:
                break
            center_x, center_y = best.x, best.y
            step = max(.5, step / 2)
        return best


def _basins(fits, count=3):
    result = []
    for fit in sorted(fits, key=lambda f: (-f.score, abs(f.x) + abs(f.y), f.angle)):
        if all(abs(wrap_angle(fit.angle - other.angle)) >= 30 for other in result):
            result.append(fit)
        if len(result) == count:
            break
    return result


def register_pair(reference: CandidateCrop, reference_angle: float, moving: CandidateCrop,
                  job_id: str, settings: AlignmentSettings, cancel: CancellationToken,
                  *, reference_reflected: bool = False) -> CandidateAlignment:
    search = _PairSearch(reference, reference_angle, moving, settings, cancel,
                         reference_reflected=reference_reflected)
    reference_axis = reference_angle + (180 - reference.axis if reference_reflected else reference.axis)
    reliable = min(reference.anisotropy, moving.anisotropy) >= settings.anisotropy_threshold
    finalists = []
    for reflected in (False, True):
        cancel.check()
        moving_axis = 180 - moving.axis if reflected else moving.axis
        initial = wrap_angle(reference_axis - moving_axis)
        angles = [initial + polarity + delta for polarity in (0, 180) for delta in range(-15, 16, 3)] if reliable else range(-180, 180, 5)
        fits = [search.fit(a, reflected) for a in angles]
        best = max(fits, key=lambda f: f.score)
        boundary = min(abs(abs(wrap_angle(best.angle - initial - p)) - 15) for p in (0, 180)) < .1
        if reliable and (best.geometry < .65 or best.score < .45 or boundary):
            fits.extend(search.fit(a, reflected) for a in range(-180, 180, 5))
        for basin in _basins(fits):
            coarse = max((search.fit(basin.angle + delta, reflected) for delta in range(-3, 4)), key=lambda f: f.score)
            fits.extend(search.fit(coarse.angle + delta / 4, reflected) for delta in range(-4, 5))
        finalists.extend(search.native_fit(f) for f in _basins(fits))
    finalists.sort(key=lambda f: (-f.score, abs(f.x) + abs(f.y), f.reflected, f.angle))
    normal = next(f for f in finalists if not f.reflected)
    mirrored = next(f for f in finalists if f.reflected)
    reflection_margin = mirrored.score - normal.score
    # Initial heuristic only: a small numerical win is not evidence of reflection.
    at_margin = isclose(reflection_margin, settings.ambiguity_margin, rel_tol=0, abs_tol=1e-12)
    best = mirrored if (reflection_margin > settings.ambiguity_margin and not at_margin
                        and mirrored.score >= .45 and mirrored.overlap >= settings.minimum_overlap) else normal
    reasons = list(moving.reasons)
    unstable = False
    if settings.texture_weight:
        blurred = replace(moving, texture=cv2.GaussianBlur(moving.texture, (0, 0), .6))
        if blurred.texture.ndim == 2:
            blurred.texture = blurred.texture[..., None]
        perturbed = _PairSearch(reference, reference_angle, blurred, settings, cancel,
                                reference_reflected=reference_reflected)
        smoothed_best = perturbed.fit(best.angle, best.reflected).score
        # Check all retained competing basins, including the opposite reflection.
        unstable = any(perturbed.fit(f.angle, f.reflected).score > smoothed_best + .005
                       for f in finalists if f is not best)
        if unstable:
            reasons.append("orientation changes under mild smoothing")
            if best.reflected:
                best = normal
    alternative = next((f for f in finalists if f is not best), None)
    margin = best.score - alternative.score if alternative else None
    quality = "aligned"
    if best.texture is None:
        reasons.append("insufficient body texture")
    if unstable or margin is None or margin <= settings.ambiguity_margin:
        quality = "ambiguous"
        reasons.append("competing orientations have similar scores")
    if abs(reflection_margin) <= settings.ambiguity_margin or at_margin:
        reasons.append("normal and reflected orientations have similar scores")
    if alternative and settings.bright_weight and best.bright is not None:
        body_settings = replace(settings, bright_weight=0)
        body_best = combined_score(best.geometry, best.texture, None, body_settings)
        body_alternative = combined_score(alternative.geometry, alternative.texture, None, body_settings)
        if body_best - body_alternative < settings.ambiguity_margin and best.score > alternative.score:
            reasons.append("bright-region cues determine polarity or reflection; independent review required")
            if quality == "aligned":
                quality = "needs_review"
    if best.overlap < settings.minimum_overlap or best.score < .45:
        quality = "needs_review"
        reasons.append("poor registration support")
    if max(abs(best.x), abs(best.y)) >= search.bound_native - .5:
        reasons.append("translation reached search bound")
        quality = "needs_review"
    if moving.reasons and quality == "aligned":
        quality = "needs_review"
    return CandidateAlignment(moving.candidate_id, job_id, moving.center, best.angle, (best.x, best.y),
                              quality=quality, geometry_score=best.geometry, texture_score=best.texture,
                              bright_score=best.bright, score=best.score, overlap=best.overlap,
                              anisotropy=moving.anisotropy, alternative_angle=alternative.angle if alternative else None,
                              margin=margin, reasons=tuple(reasons), automatic_reflected=best.reflected,
                              alternative_reflected=alternative.reflected if alternative else None,
                              reflection_margin=reflection_margin)


def select_reference(crops: list[CandidateCrop], cancel: CancellationToken) -> CandidateCrop:
    areas = np.array([c.mask.sum() for c in crops])
    median = np.median(areas)
    pool = sorted(crops, key=lambda c: (bool(c.reasons), abs(np.log(c.mask.sum() / median)), c.candidate_id))[:24]
    if len(pool) == 1:
        return pool[0]
    scores = np.eye(len(pool))
    appearance = np.eye(len(pool))
    for i, reference in enumerate(pool):
        for j in range(i):
            cancel.check()
            moving = pool[j]
            size = 64
            scale = size / max(16, 2 * max(reference.radius, moving.radius) + 18)
            rm = warp_crop(reference, reference.mask, -reference.axis, size, scale, nearest=True)
            best_shape, best_texture = 0., -1.
            rt = warp_crop(reference, reference.texture[..., 0], -reference.axis, size, scale)
            for reflected, polarity in ((False, 0), (False, 180), (True, 0), (True, 180)):
                cancel.check()
                angle = -(180 - moving.axis if reflected else moving.axis) + polarity
                mm = warp_crop(moving, moving.mask, angle, size, scale, nearest=True, reflected=reflected)
                dice = float(2 * (rm * mm).sum() / max(float(rm.sum() + mm.sum()), 1))
                mt = warp_crop(moving, moving.texture[..., 0], angle, size, scale, reflected=reflected)
                rho = masked_ncc(rt, mt, rm, mm)
                if (dice, rho or -1) > (best_shape, best_texture):
                    best_shape, best_texture = dice, rho or -1
            scores[i, j] = scores[j, i] = best_shape
            appearance[i, j] = appearance[j, i] = best_texture
    return pool[min(range(len(pool)), key=lambda i: (-float(np.median(np.delete(scores[i], i))),
                                                     -float(np.median(np.delete(appearance[i], i))), pool[i].candidate_id))]


class RigidAlignmentProcessor:
    def __init__(self) -> None:
        self.decode_count = 0
        self.processed_count = 0
        self.source = None
        self.source_identity = None

    def compute(self, snapshot: AlignmentInput, candidate_ids: tuple[str, ...], settings: AlignmentSettings,
                reference: ReferenceSnapshot | None, cancel: CancellationToken, progress: Progress):
        progress(0, len(candidate_ids), "Reading source and preparing crops")
        identity = (snapshot.image.image_id, snapshot.image.content_sha256)
        cached = self.source if self.source_identity == identity else None
        source = load_source(snapshot.image, cancel, cached)
        self.decode_count += int(cached is None)
        self.source, self.source_identity = source, identity
        candidates = snapshot.candidates
        # Only retain the bounded reference shortlist; other candidates are streamed.
        def prepare(candidate):
            cancel.check()
            return prepare_crop(source, candidate.candidate_id, candidate.contour_points,
                                tuple(c.contour_points for c in candidates if c.candidate_id != candidate.candidate_id),
                                snapshot.roi, settings)
        prepared = {}
        if reference is None:
            # Area-based shortlist is cheap even for hundreds of candidates.
            median = float(np.median([max(c.area_px, 1) for c in candidates]))
            preferred = sorted(candidates, key=lambda c: (c.source == "mock",
                               any(x in (0, snapshot.image.width_px - 1) or y in (0, snapshot.image.height_px - 1) for x, y in c.contour_points),
                               abs(np.log(max(c.area_px, 1) / max(median, 1))), c.candidate_id))
            for candidate in preferred:
                try:
                    prepared[candidate.candidate_id] = prepare(candidate)
                except ValueError:
                    # Invalid members still receive diagnostic rows in the batch loop.
                    continue
                if len(prepared) == 24:
                    break
            if not prepared:
                raise ValueError("No candidate has sufficient valid geometry to establish a reference")
            chosen = select_reference(list(prepared.values()), cancel)
            original = next(c for c in candidates if c.candidate_id == chosen.candidate_id)
            reference = ReferenceSnapshot(original.candidate_id, original.contour_points, chosen.center,
                                          wrap_angle(-chosen.axis),
                                          tuple(c.contour_points for c in candidates if c != original), snapshot.roi)
        ref_crop = prepare_crop(source, reference.candidate_id, reference.contour,
                                reference.excluded_contours, reference.roi, settings)
        results = []
        radius = max(ref_crop.radius + 8, (snapshot.collection.canvas_size / 2 if snapshot.collection else 0))
        for candidate in candidates:
            if candidate.candidate_id not in candidate_ids:
                continue
            cancel.check()
            try:
                crop = prepared.pop(candidate.candidate_id, None) or prepare(candidate)
                radius = max(radius, crop.radius + 8 + settings.translation_fraction * 2 * ref_crop.radius)
                if candidate.candidate_id == reference.candidate_id and candidate.contour_points == reference.contour:
                    estimate = CandidateAlignment(candidate.candidate_id, snapshot.job_id, reference.center,
                                                  reference.angle, quality="reference", anisotropy=crop.anisotropy,
                                                  automatic_reflected=reference.reflected,
                                                  reasons=("reference polarity is researcher-defined or arbitrary",))
                else:
                    estimate = register_pair(ref_crop, reference.angle, crop, snapshot.job_id, settings, cancel,
                                             reference_reflected=reference.reflected)
                if candidate.source == "mock":
                    estimate = replace(estimate, reasons=estimate.reasons + ("Mock development candidate; not a scientific detection",))
            except ValueError as error:
                estimate = CandidateAlignment(candidate.candidate_id, snapshot.job_id, (0, 0),
                                              quality="unalignable", reasons=(str(error),))
            results.append(estimate)
            self.processed_count += 1
            progress(len(results), len(candidate_ids), f"Aligned {len(results)} of {len(candidate_ids)}")
        return reference, ceil(2 * radius + 1), tuple(results)


def render_thumbnail(crop: CandidateCrop, alignment: CandidateAlignment, canvas_size: int,
                     size: int = 192, *, original: bool = False) -> ImageBuffer:
    scale = size / max(canvas_size, 1)
    alpha = (crop.mask & crop.valid).astype(np.float32)
    if original:
        alpha = crop.valid.astype(np.float32)
    angle = 0 if original else alignment.final_angle
    translation = (0, 0) if original else alignment.translation
    rgba = np.concatenate((crop.display.astype(np.float32) * alpha[..., None], alpha[..., None] * 255), axis=2)
    rendered = warp_crop(crop, rgba, angle, size, scale, translation,
                         reflected=False if original else alignment.final_reflected)
    weight = rendered[..., 3:4] / 255
    np.divide(rendered[..., :3], weight, out=rendered[..., :3], where=weight > 1e-6)
    return ImageBuffer(size, size, np.clip(rendered, 0, 255).astype(np.uint8).tobytes())
