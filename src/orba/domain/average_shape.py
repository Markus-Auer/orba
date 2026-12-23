"""Metadata for a consensus in uncalibrated alignment-frame pixels."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class AverageShapeSettings:
    threshold: float = 0.5
    minimum_support_fraction: float = 0.5
    padding_fraction: float = 0.05
    minimum_padding: int = 4

    def __post_init__(self) -> None:
        if not isfinite(self.threshold) or not .1 <= self.threshold <= .9:
            raise ValueError("Consensus threshold must be between 0.10 and 0.90")
        if (self.minimum_support_fraction != .5 or self.padding_fraction != .05
                or self.minimum_padding != 4):
            raise ValueError("Unsupported mask-occupancy-v1 support/padding policy")


@dataclass(frozen=True)
class AverageShape:
    shape_id: str
    job_id: str
    origin: tuple[int, int]
    width: int
    height: int
    geometry_fingerprint: str
    provenance_fingerprint: str
    manifest: dict
    diagnostics: dict
    created_at: str

    def __post_init__(self) -> None:
        if not self.shape_id or not self.job_id or min(self.width, self.height) < 1:
            raise ValueError("Invalid shape identity or canvas")
        if max(self.width, self.height) > 8192 or self.width * self.height > 16_777_216:
            raise ValueError("Shape canvas exceeds source-resolution allocation limits")
