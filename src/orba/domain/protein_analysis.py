"""Saved native-pixel brightness measurements and independent reviews."""
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite

ALGORITHM_VERSION = "particle-body-plane-otsu-v1"
SCORE_VERSION = "site-bright-pixel-fraction-v1"
OCCUPANCY_VERSION = "protein-roi-coverage-v1"
MIN_COVERAGE = .90
MIN_BODY = 16
FIT_PASSES = 3
MAD_LIMIT = 3
ROUND_OFF = 64
DISK_EPSILON = 1e-9
LUMA = (.299, .587, .114)


def supported_recipe(manifest):
    dependencies = manifest.get("dependencies", {})
    return (dependencies.get("algorithm") == ALGORITHM_VERSION
            and dependencies.get("score_version") == SCORE_VERSION)


class ManualAssessment(str, Enum):
    PRESENT = "present"
    ABSENT = "absent"
    UNCERTAIN = "uncertain"
    NOT_EVALUABLE = "not_evaluable"


@dataclass(frozen=True)
class ProteinAssignment:
    protein_number: int
    coverage: float


@dataclass(frozen=True)
class SiteOccupancy:
    site_id: str
    source_x: float | None
    source_y: float | None
    radius: float
    assignments: tuple[ProteinAssignment, ...] = ()
    reason: str | None = None

    @property
    def occupied(self) -> int | None:
        return None if self.reason else int(bool(self.assignments))


@dataclass(frozen=True)
class CandidateOccupancy:
    candidate_id: str
    candidate_number: int
    sites: tuple[SiteOccupancy, ...]


@dataclass(frozen=True)
class AutomaticOccupancyResult:
    job_id: str
    image_id: str
    created_at: str
    input_fingerprint: str
    manifest: dict
    candidates: tuple[CandidateOccupancy, ...]


@dataclass(frozen=True)
class ProteinAnalysisSettings:
    representation: str = "scalar"

    def __post_init__(self):
        if self.representation not in {"scalar", "rendered_luminance"}:
            raise ValueError("Choose scalar or rendered luminance")


@dataclass(frozen=True)
class SiteMeasurement:
    site_id: str
    radius: float
    source_x: float | None = None
    source_y: float | None = None
    nominal_pixels: int | None = None
    valid_pixels: int | None = None
    bright_pixels: int | None = None
    dark_pixels: int | None = None
    reason: str | None = None

    def __post_init__(self):
        if not isfinite(self.radius) or self.radius < 1:
            raise ValueError("Invalid expected radius")
        if (self.source_x is None) != (self.source_y is None):
            raise ValueError("Incomplete site center")
        if self.source_x is not None and not all(map(isfinite, (self.source_x, self.source_y))):
            raise ValueError("Invalid site center")
        if (self.nominal_pixels is None) != (self.valid_pixels is None):
            raise ValueError("Incomplete observation counts")
        if self.nominal_pixels is not None and (
                self.source_x is None or self.nominal_pixels < 1 or not 0 <= self.valid_pixels <= self.nominal_pixels):
            raise ValueError("Invalid observation counts")
        if (self.bright_pixels is None) != (self.dark_pixels is None):
            raise ValueError("Incomplete brightness counts")
        if self.bright_pixels is not None and (min(self.bright_pixels, self.dark_pixels) < 0
                or self.bright_pixels + self.dark_pixels != self.valid_pixels):
            raise ValueError("Invalid brightness counts")
        measurable = self.bright_pixels is not None and self.coverage >= MIN_COVERAGE
        if measurable != (self.reason is None):
            raise ValueError("Unavailable measurements require a reason")

    @property
    def coverage(self):
        return self.valid_pixels / self.nominal_pixels if self.nominal_pixels else None

    @property
    def score(self):
        return self.bright_pixels / self.valid_pixels if self.reason is None else None


@dataclass(frozen=True)
class CandidateProteinResult:
    candidate_id: str
    candidate_number: int
    measurements: tuple[SiteMeasurement, ...]
    orientation_required: bool = False
    development: bool = False
    reasons: tuple[str, ...] = ()
    diagnostics: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ProteinAnalysisRun:
    analysis_id: str
    job_id: str
    image_id: str
    created_at: str
    settings: ProteinAnalysisSettings
    input_fingerprint: str
    manifest: dict
    candidates: tuple[CandidateProteinResult, ...]
    review_revision: int = 0
    assessments: tuple[dict, ...] = ()
    orientation_reviews: tuple[dict, ...] = ()


def summarize(run: ProteinAnalysisRun) -> dict:
    scientific = [candidate for candidate in run.candidates if not candidate.development]
    sites = {}
    for site in run.manifest["sites"]:
        measured = sum(m.score is not None for c in scientific for m in c.measurements
                       if m.site_id == site["site_id"])
        sites[str(site["number"])] = {"measured": measured, "unavailable": len(scientific)-measured}
    return {"candidate_count": len(run.candidates), "scientific_candidate_count": len(scientific),
            "development_candidate_count": len(run.candidates)-len(scientific), "sites": sites}


@dataclass(frozen=True)
class ManualParticleMatrix:
    """Saved row and column order with sparse binary decisions."""
    analysis_id: str
    candidates: tuple[tuple[str, int], ...]
    sites: tuple[tuple[str, int], ...]
    present: frozenset[tuple[str, str]]

    def value(self, candidate_id: str, site_id: str) -> int:
        return int((candidate_id, site_id) in self.present)
