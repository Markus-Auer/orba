"""Application-owned contracts; image arrays and database sessions stay in adapters."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from threading import Event
from typing import Callable, Protocol

from orba.domain.alignment import AlignmentCollection, CandidateAlignment, ReferenceSnapshot, RigidTransform
from orba.domain.images import RegisteredImage
from orba.domain.segmentation import SegmentationCandidate

ALGORITHM_VERSION = "rigid-masked-v2"


class AlignmentCancelled(Exception):
    pass


class StaleAlignmentError(ValueError):
    pass


class AlignmentSourceError(ValueError):
    pass


class AlignmentRecipeError(ValueError):
    """Saved previews remain usable, but registration needs an explicit rerun."""


class CancellationToken:
    def __init__(self) -> None:
        self._event = Event()

    def cancel(self) -> None:
        self._event.set()

    def check(self) -> None:
        if self._event.is_set():
            raise AlignmentCancelled("Alignment cancelled; saved results were retained")


@dataclass(frozen=True)
class AlignmentSettings:
    geometry_weight: float = .45
    texture_weight: float = .45
    bright_weight: float = .10
    texture_bright_region_weight: float = 0.0
    bright_scales: tuple[float, ...] = (.015, .03)
    bright_threshold: float = 3.0
    working_extent: int = 128
    anisotropy_threshold: float = .15
    ambiguity_margin: float = .03
    minimum_overlap: float = .60
    translation_fraction: float = .10

    def __post_init__(self) -> None:
        from math import isfinite
        object.__setattr__(self, "bright_scales", tuple(self.bright_scales))
        weights = (self.geometry_weight, self.texture_weight, self.bright_weight)
        numbers = (*weights, self.texture_bright_region_weight, *self.bright_scales,
                   self.bright_threshold, self.anisotropy_threshold, self.ambiguity_margin,
                   self.minimum_overlap, self.translation_fraction)
        if not all(isfinite(v) for v in numbers) or min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("Alignment weights must be finite, nonnegative and nonempty")
        if self.bright_weight > .10 * sum(weights) + 1e-9:
            raise ValueError("The explicit bright-feature contribution is capped at 10%")
        if not 0 <= self.texture_bright_region_weight <= 1 or not self.bright_scales or min(self.bright_scales) <= 0:
            raise ValueError("Invalid texture suppression or feature scales")
        if (self.working_extent < 32 or self.bright_threshold <= 0
                or not 0 < self.minimum_overlap <= 1 or not 0 <= self.translation_fraction <= .5
                or not 0 <= self.anisotropy_threshold <= 1 or self.ambiguity_margin < 0):
            raise ValueError("Invalid alignment search settings")

    @classmethod
    def preset(cls, name: str) -> AlignmentSettings:
        if name == "geometry":
            return cls(geometry_weight=1, texture_weight=0, bright_weight=0)
        if name == "texture":
            return cls(geometry_weight=.5, texture_weight=.5, bright_weight=0)
        if name != "combined":
            raise ValueError("Unknown alignment preset")
        return cls()

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AlignmentInput:
    image: RegisteredImage
    job_id: str
    candidates: tuple[SegmentationCandidate, ...]
    roi: tuple[int, int, int, int] | None
    collection: AlignmentCollection | None
    fingerprint: str


@dataclass(frozen=True)
class ImageBuffer:
    width: int
    height: int
    rgba: bytes


Progress = Callable[[int, int, str], None]


class AlignmentProcessor(Protocol):
    def compute(self, snapshot: AlignmentInput, candidate_ids: tuple[str, ...],
                settings: AlignmentSettings, reference: ReferenceSnapshot | None,
                cancel: CancellationToken, progress: Progress) -> tuple[ReferenceSnapshot, int, tuple[CandidateAlignment, ...]]: ...


class AlignmentStore(Protocol):
    def snapshot(self, image_id: str, job_id: str) -> AlignmentInput: ...

    def publish(self, snapshot: AlignmentInput, collection: AlignmentCollection,
                cancel: CancellationToken, *, mode: str, frame: RigidTransform) -> AlignmentCollection: ...

    def set_correction(self, image_id: str, job_id: str, candidate_id: str, correction: float,
                       *, revision: int, generation: int, reset: bool = False,
                       reflected: bool | None = None) -> AlignmentCollection: ...

    def rotate_frame(self, image_id: str, job_id: str, angle: float,
                     *, generation: int) -> AlignmentCollection: ...
