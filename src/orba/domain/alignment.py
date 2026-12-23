"""Rigid alignment in original-image pixels, with clockwise screen angles."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import cos, sin, radians, isfinite
from enum import Enum


class AlignmentQuality(str, Enum):
    ALIGNED = "aligned"
    AMBIGUOUS = "ambiguous"
    NEEDS_REVIEW = "needs_review"
    UNALIGNABLE = "unalignable"
    REFERENCE = "reference"


def wrap_angle(angle: float) -> float:
    if not isfinite(angle):
        raise ValueError("Alignment angles must be finite")
    return (angle + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class RigidTransform:
    """q = R(clockwise_degrees) F^reflected p + translation, F(x,y)=(-x,y).

    Coordinates are pixel centers, x right/y down. Reflection precedes rotation;
    no scale, shear or deformation is allowed.
    """

    angle: float = 0.0
    x: float = 0.0
    y: float = 0.0
    reflected: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "angle", wrap_angle(self.angle))
        if not all(isfinite(v) for v in (self.x, self.y)):
            raise ValueError("Alignment translations must be finite")

    @property
    def linear(self) -> tuple[float, float, float, float]:
        """Row-major orthogonal coefficients, usable without image/UI libraries."""
        c, s = cos(radians(self.angle)), sin(radians(self.angle))
        sign = -1 if self.reflected else 1
        return sign * c, -s, sign * s, c

    def apply(self, point: tuple[float, float]) -> tuple[float, float]:
        xx, xy, yx, yy = self.linear
        return xx * point[0] + xy * point[1] + self.x, yx * point[0] + yy * point[1] + self.y

    def compose(self, other: RigidTransform) -> RigidTransform:
        """Return self ∘ other."""
        x, y = self.apply((other.x, other.y))
        return RigidTransform(self.angle + (-other.angle if self.reflected else other.angle),
                              x, y, self.reflected ^ other.reflected)

    def inverse(self) -> RigidTransform:
        angle = self.angle if self.reflected else -self.angle
        rotation = RigidTransform(angle, reflected=self.reflected)
        x, y = rotation.apply((-self.x, -self.y))
        return RigidTransform(angle, x, y, self.reflected)


@dataclass(frozen=True)
class CandidateAlignment:
    candidate_id: str
    job_id: str
    center: tuple[float, float]
    automatic_angle: float = 0.0
    translation: tuple[float, float] = (0.0, 0.0)
    manual_correction: float = 0.0
    manual_override: bool = False
    quality: AlignmentQuality = AlignmentQuality.ALIGNED
    geometry_score: float | None = None
    texture_score: float | None = None
    bright_score: float | None = None
    score: float | None = None
    overlap: float = 0.0
    anisotropy: float = 0.0
    alternative_angle: float | None = None
    margin: float | None = None
    reasons: tuple[str, ...] = ()
    revision: int = 1
    automatic_reflected: bool = False
    manual_reflection_override: bool | None = None
    alternative_reflected: bool | None = None
    reflection_margin: float | None = None

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.job_id:
            raise ValueError("Alignment requires candidate and job identities")
        for value in (*self.center, *self.translation, self.overlap, self.anisotropy):
            if not isfinite(value):
                raise ValueError("Alignment values must be finite")
        object.__setattr__(self, "automatic_angle", wrap_angle(self.automatic_angle))
        object.__setattr__(self, "manual_correction", wrap_angle(self.manual_correction))
        object.__setattr__(self, "quality", AlignmentQuality(self.quality))
        for value in (self.geometry_score, self.texture_score, self.bright_score,
                      self.score, self.alternative_angle, self.margin, self.reflection_margin):
            if value is not None and not isfinite(value):
                raise ValueError("Alignment diagnostics must be finite or absent")

    @property
    def final_angle(self) -> float:
        return wrap_angle(self.automatic_angle + self.manual_correction)

    @property
    def final_reflected(self) -> bool:
        return self.automatic_reflected if self.manual_reflection_override is None else self.manual_reflection_override

    @property
    def effective_transform(self) -> RigidTransform:
        rotation = RigidTransform(self.final_angle, *self.translation, self.final_reflected)
        return rotation.compose(RigidTransform(0, -self.center[0], -self.center[1]))

    def corrected(self, correction: float, *, reset: bool = False,
                  reflected: bool | None = None) -> CandidateAlignment:
        return replace(self, manual_correction=0 if reset else correction,
                       manual_reflection_override=(None if reset else
                           self.final_reflected if reflected is None else reflected),
                       manual_override=not reset, revision=self.revision + 1)

    def mirrored(self) -> CandidateAlignment:
        """Reflect the aligned result horizontally about E(center) = translation.

        t + F(E(p)-t) = R(-final_angle) F^(1-final_reflected)(p-center)+t.
        The source-frame representation stays unchanged; its angle must reverse.
        """
        return self.corrected(wrap_angle(-self.final_angle - self.automatic_angle),
                              reflected=not self.final_reflected)

    def preserve_orientation(self, previous: CandidateAlignment,
                             frame: RigidTransform = RigidTransform()) -> CandidateAlignment:
        if not previous.manual_override:
            return replace(self, revision=previous.revision + 1)
        target = frame.compose(previous.effective_transform)
        return replace(self, manual_override=True, manual_reflection_override=target.reflected,
                       manual_correction=wrap_angle(target.angle - self.automatic_angle),
                       revision=previous.revision + 1)

    def reframe(self, frame: RigidTransform) -> CandidateAlignment:
        automatic = frame.compose(RigidTransform(self.automatic_angle, reflected=self.automatic_reflected))
        return replace(self, automatic_angle=automatic.angle, automatic_reflected=automatic.reflected,
                       manual_correction=-self.manual_correction if frame.reflected else self.manual_correction,
                       manual_reflection_override=(None if self.manual_reflection_override is None else
                                                   frame.reflected ^ self.manual_reflection_override),
                       translation=frame.apply(self.translation),
                       alternative_angle=(None if self.alternative_angle is None else
                                          frame.compose(RigidTransform(self.alternative_angle)).angle),
                       alternative_reflected=(None if self.alternative_reflected is None else
                                              frame.reflected ^ self.alternative_reflected),
                       reflection_margin=(-self.reflection_margin if frame.reflected and self.reflection_margin is not None
                                          else self.reflection_margin),
                       revision=self.revision + 1)


@dataclass(frozen=True)
class ReferenceSnapshot:
    candidate_id: str  # Historical identity remains meaningful after removal.
    contour: tuple[tuple[int, int], ...]
    center: tuple[float, float]
    angle: float
    excluded_contours: tuple[tuple[tuple[int, int], ...], ...] = ()
    roi: tuple[int, int, int, int] | None = None
    reflected: bool = False

    def __post_init__(self) -> None:
        if not self.candidate_id or len(self.contour) < 3 or len(self.center) != 2:
            raise ValueError("Reference requires an identity, contour and source center")
        if not all(isfinite(value) for value in self.center):
            raise ValueError("Reference center must be finite")
        object.__setattr__(self, "angle", wrap_angle(self.angle))


@dataclass(frozen=True)
class AlignmentCollection:
    job_id: str
    source_sha256: str
    generation: int
    algorithm_version: str
    settings: dict[str, object]
    reference: ReferenceSnapshot
    reference_mode: str
    canvas_size: int
    alignments: tuple[CandidateAlignment, ...] = ()

    def __post_init__(self) -> None:
        if (not self.job_id or len(self.source_sha256) != 64 or self.generation < 1
                or not self.algorithm_version or self.canvas_size < 1
                or self.reference_mode not in {"automatic", "manual"}):
            raise ValueError("Invalid alignment collection metadata")
        identities = [row.candidate_id for row in self.alignments]
        if len(set(identities)) != len(identities) or any(row.job_id != self.job_id for row in self.alignments):
            raise ValueError("Alignment rows must be unique members of the collection's job")


def reference_frame_change(previous: CandidateAlignment, desired_angle: float) -> RigidTransform:
    """N_r ∘ E_r^-1: chosen source center becomes the new origin."""
    desired = RigidTransform(desired_angle, reflected=previous.final_reflected).compose(
        RigidTransform(0, -previous.center[0], -previous.center[1]))
    return desired.compose(previous.effective_transform.inverse())
