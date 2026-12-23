"""ROI coverage as used by the paper's independent evaluation (study.py).

The sample grid, rounding, rasterization and assignment rule are intentional.
Keep numerical parity with the evaluation when changing this implementation.
"""
import numpy as np
from PIL import Image, ImageDraw

from orba.domain.protein_analysis import ProteinAssignment


DISC = np.stack(np.meshgrid(*[np.linspace(-1, 1, 61)] * 2), axis=-1).reshape(-1, 2)
DISC = DISC[(DISC ** 2).sum(axis=1) <= 1]


def coverage(centers_px, radii_px, outlines, nm_per_px):
    """Fraction of each site's full ROI covered by each protein of one DON."""
    centers = np.asarray(centers_px, dtype=float) * nm_per_px
    radii = np.asarray(radii_px, dtype=float) * nm_per_px
    covered = np.zeros((len(centers), len(outlines)))
    if not len(centers) or not len(outlines):
        return covered
    points = np.rint((centers[:, None] + radii[:, None, None] * DISC) / nm_per_px).astype(int)
    corner = points.min(axis=(0, 1))
    points -= corner
    size = tuple(int(v) + 1 for v in points.max(axis=(0, 1)))
    for i, outline in enumerate(outlines):
        outline = np.asarray(outline, dtype=float)
        if outline.ndim != 2 or outline.shape[1] != 2 or len(outline) < 2 or not np.isfinite(outline).all():
            raise ValueError("Invalid protein contour (at least two finite points required)")
        mask = Image.new("1", size)
        ImageDraw.Draw(mask).polygon([tuple(map(int, p)) for p in outline - corner], fill=1, outline=1)
        covered[:, i] = np.asarray(mask)[points[..., 1], points[..., 0]].mean(axis=-1)
    return covered


def assigned(covered):
    """All positive maxima and all additional sites with strictly over half coverage."""
    if not covered.shape[0]:
        return np.zeros_like(covered, dtype=bool)
    return (covered > 0) & ((covered == covered.max(axis=0, keepdims=True)) | (covered > 0.5))


def assign_sites(centers_px, radii_px, proteins, nm_per_px):
    numbers = [protein["number"] for protein in proteins]
    if any(not isinstance(number, int) or number < 1 for number in numbers) or len(set(numbers)) != len(numbers):
        raise ValueError("Invalid protein numbers in saved detections")
    covered = coverage(centers_px, radii_px, [protein["contour"] for protein in proteins], nm_per_px)
    matches = assigned(covered)
    return tuple(tuple(ProteinAssignment(numbers[index], float(covered[site, index]))
                       for index in np.flatnonzero(matches[site])) for site in range(len(centers_px)))
