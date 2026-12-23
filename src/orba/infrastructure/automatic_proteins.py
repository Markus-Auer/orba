"""Protein regions anywhere on each DNAO, independent of sites and alignments; one JSON per job."""
import json
import os
from dataclasses import dataclass
from math import ceil, floor, pi
from pathlib import Path

import cv2
import numpy as np

from orba.application.alignment_ports import AlignmentSourceError, CancellationToken, ImageBuffer
from orba.application.protein_analysis_queries import spatial_key
from orba.domain.images import utc_now
from orba.infrastructure.candidate_crops import SourcePixels, load_source, polygon_mask, representation_for_mode
from orba.infrastructure.project_alignment import ProjectAlignmentStore
from orba.infrastructure.protein_otsu import corrected, fit_plane, intensity, observations

FORMAT = "dnao-automatic-proteins-v1"
ALGORITHM_VERSION = "otsu3-split-v1"
SMOOTH_NM = 1.5
PROTEIN_DIAMETER_NM = 11.0
MIN_DIAMETER_NM = 5.0
PAD_PX = 4
COORDINATES = "source image pixels, x right, y down; contours as the DNAO contours"


@dataclass(frozen=True)
class DetectionState:
    source: SourcePixels | None
    roi: tuple[int, int, int, int] | None
    dnaos: tuple
    document: dict | None
    current: bool
    source_error: str | None = None


def upper_otsu3(values, bins=256):
    """Upper of two thresholds separating holes, origami and protein; infinite without three classes."""
    counts, edges = np.histogram(values, bins)
    centers = (edges[:-1]+edges[1:])/2
    weight, mass = np.cumsum(counts, dtype=float), np.cumsum(counts*centers)
    low, high = np.triu_indices(bins-1, 1)
    weights = weight[low], weight[high]-weight[low], weight[-1]-weight[high]
    masses = mass[low], mass[high]-mass[low], mass[-1]-mass[high]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = sum(m*m/w for m, w in zip(masses, weights))
    between[(weights[0] == 0) | (weights[1] == 0) | (weights[2] == 0)] = -np.inf
    return float(centers[high[np.argmax(between)]]) if np.isfinite(between).any() else float("inf")


def _residual(source, contour, roi, nm_per_px, cancel):
    """Body mask and smoothed plane-corrected intensity of one padded crop, or None without a plane."""
    h, w = source.valid.shape
    points = np.asarray(contour)
    left, top = map(int, np.maximum(points.min(axis=0)-PAD_PX, 0))
    right, bottom = map(int, np.minimum(points.max(axis=0)+1+PAD_PX, (w, h)))
    bounds = left, top, right, bottom
    body = observations(source, bounds, (), roi) & polygon_mask((bottom-top, right-left), contour, (left, top))
    values = intensity(source, bounds)
    ys, xs = np.nonzero(body)
    plane = fit_plane(xs+left, ys+top, values[body], 1e-9, cancel)
    if plane is None:
        return None
    yy, xx = np.mgrid[top:bottom, left:right]
    residual = cv2.GaussianBlur(corrected(values, xx, yy, plane), (0, 0), SMOOTH_NM/nm_per_px,
                                borderType=cv2.BORDER_REFLECT)
    return (left, top), body, residual


def _split(component, distance, radius):
    """Touching proteins: pixels nearest to each distance maximum, maxima more than radius apart."""
    local = np.where(component, distance, 0).astype(np.float32)
    peaks = np.argwhere((local > 0) & (local >= cv2.dilate(local, np.ones((2*radius+1,)*2, np.uint8))))
    seeds = []
    for y, x in sorted(map(tuple, peaks), key=lambda p: -local[p]):
        if all(max(abs(y-sy), abs(x-sx)) > radius for sy, sx in seeds):
            seeds.append((y, x))
    ys, xs = np.nonzero(component)
    nearest = np.argmin([(ys-sy)**2+(xs-sx)**2 for sy, sx in seeds], axis=0)
    return [(ys[nearest == index], xs[nearest == index]) for index in range(len(seeds))]


def _outline(region, origin):
    outlines, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return (max(outlines, key=cv2.contourArea)[:, 0]+origin).tolist()


def _proteins(body, residual, threshold, nm_per_px, origin):
    foreground = (body & (residual > threshold)).astype(np.uint8)
    count, components = cv2.connectedComponents(foreground, connectivity=4)
    distance = cv2.distanceTransform(foreground, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    radius = max(1, round(PROTEIN_DIAMETER_NM/2/nm_per_px))
    min_area = max(2, ceil(pi*(MIN_DIAMETER_NM/2/nm_per_px)**2))
    found = []
    for label in range(1, count):
        for ys, xs in _split(components == label, distance, radius):
            if len(xs) < min_area:
                continue
            weight = residual[ys, xs]-threshold
            region = np.zeros_like(foreground)
            region[ys, xs] = 1
            found.append({"center": [round(float((weight*xs).sum()/weight.sum())+origin[0], 2),
                                     round(float((weight*ys).sum()/weight.sum())+origin[1], 2)],
                          "contour": _outline(region, origin), "area_px": len(xs),
                          "peak": round(float(residual[ys, xs].max()), 4)})
    return found


def detect_proteins(source, contours, roi, nm_per_px, cancel=None):
    """Pooled threshold and proteins per contour, in source-image pixels."""
    cancel = cancel or CancellationToken()
    prepared = []
    for contour in contours:
        cancel.check()
        prepared.append(_residual(source, contour, roi, nm_per_px, cancel))
    usable = [item for item in prepared if item is not None]
    if not usable:
        return None, [[] for _ in contours]
    threshold = upper_otsu3(np.concatenate([residual[body] for _, body, residual in usable]))
    found = []
    for item in prepared:
        cancel.check()
        found.append([] if item is None else _proteins(item[1], item[2], threshold, nm_per_px, item[0]))
    return threshold, found


def manual_protein(x, y, nm_per_px):
    """Disc of the nominal protein diameter around a clicked source-image point."""
    radius = max(1., PROTEIN_DIAMETER_NM/2/nm_per_px)
    left, top = int(x-radius)-1, int(y-radius)-1
    yy, xx = np.mgrid[top:top+ceil(2*radius)+3, left:left+ceil(2*radius)+3]
    disc = ((xx-x)**2+(yy-y)**2 <= radius**2).astype(np.uint8)
    return {"center": [round(x, 2), round(y, 2)], "contour": _outline(disc, (left, top)),
            "area_px": int(disc.sum()), "peak": None, "manual": True}


def edited(document, candidate_id, proteins):
    """Document with the candidate's proteins replaced, renumbered from 1 and marked as edited by hand."""
    dnaos = [{**dnao, "proteins": [{**protein, "number": number} for number, protein in enumerate(proteins, 1)]}
             if dnao["candidate_id"] == candidate_id else dnao for dnao in document["dnaos"]]
    return {**document, "dnaos": dnaos, "edited_at": utc_now().isoformat()}


def result_path(artifact_root, job_id):
    return Path(artifact_root)/"automatic_proteins"/f"{job_id}.json"


def write_document(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(document, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def cleanup_result(artifact_root, job_id):
    path = result_path(artifact_root, job_id)
    path.unlink(missing_ok=True)
    try:
        path.parent.rmdir()
    except OSError:
        pass


def _numbered(snapshot):
    ordered = sorted(snapshot.candidates, key=spatial_key)
    return tuple((number, c.candidate_id, c.contour_points) for number, c in enumerate(ordered, 1))


def candidate_preview(state, contour, sites=()):
    """Display crop as render_candidate, transparent where unobserved."""
    points = np.asarray(contour)
    height, width = state.source.valid.shape
    low, high = points.min(axis=0)-4, points.max(axis=0)+5
    for site in sites:
        if site.source_x is not None:
            center = np.array((site.source_x, site.source_y))
            low = np.minimum(low, center-site.radius-4)
            high = np.maximum(high, center+site.radius+5)
    left, top = map(floor, np.maximum(low, 0))
    right, bottom = map(ceil, np.minimum(high, (width, height)))
    if sites and (right <= left or bottom <= top or (right-left)*(bottom-top) > 16_777_216):
        raise ValueError("Candidate preview is empty or exceeds allocation limit")
    valid = observations(state.source, (left, top, right, bottom), (), state.roi)
    rgba = np.dstack((state.source.display[top:bottom, left:right], valid.astype(np.uint8)*255))
    return ImageBuffer(right-left, bottom-top, rgba.tobytes()), (left, top)


def load(database_path, artifact_root, image_id, job_id, cancel, source=None):
    """Saved detection; an already verified source is reused, an unavailable one leaves geometry only."""
    snapshot = ProjectAlignmentStore(database_path).snapshot(image_id, job_id)
    path = result_path(artifact_root, job_id)
    document = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if document is not None and document.get("format") != FORMAT:
        raise ValueError(f"Unknown automatic protein format in {path}")
    current = document is not None and document["input_fingerprint"] == snapshot.fingerprint
    error = None
    if source is None:
        try:
            source = load_source(snapshot.image, cancel)
        except AlignmentSourceError as failure:
            error = str(failure)
    return DetectionState(source, snapshot.roi, _numbered(snapshot), document, current, error)


def detect(database_path, artifact_root, image_id, job_id, scan_size_nm, cancel):
    snapshot = ProjectAlignmentStore(database_path).snapshot(image_id, job_id)
    source = load_source(snapshot.image, cancel)
    width = snapshot.roi[2] if snapshot.roi else snapshot.image.width_px
    dnaos = _numbered(snapshot)
    threshold, found = detect_proteins(source, [contour for _, _, contour in dnaos], snapshot.roi,
                                       scan_size_nm/width, cancel)
    image = snapshot.image
    document = {
        "format": FORMAT, "algorithm": ALGORITHM_VERSION, "created_at": utc_now().isoformat(),
        "image": {"image_id": image.image_id, "name": image.display_name, "path": image.original_path,
                  "sha256": image.content_sha256, "width_px": image.width_px, "height_px": image.height_px},
        "job_id": job_id, "input_fingerprint": snapshot.fingerprint, "coordinates": COORDINATES,
        "scan_size_nm": scan_size_nm, "scan_width_px": width, "nm_per_px": scan_size_nm/width,
        "intensity": representation_for_mode(source.mode),
        "threshold": threshold if threshold is not None and np.isfinite(threshold) else None,
        "dnaos": [{"number": number, "candidate_id": candidate_id, "contour": [list(p) for p in contour],
                   "proteins": [{"number": index, **protein} for index, protein in enumerate(proteins, 1)]}
                  for (number, candidate_id, contour), proteins in zip(dnaos, found)],
    }
    write_document(result_path(artifact_root, job_id), document)
    return DetectionState(source, snapshot.roi, dnaos, document, True)
