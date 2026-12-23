"""Expected apparent particle footprints in uncalibrated source pixels."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import floor, hypot, isfinite

from orba.domain.images import new_id, utc_now

DEFAULT_BINDING_SITE_RADIUS = 5.0


@dataclass(frozen=True)
class PointPosition:
    x: float
    y: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.x, self.y)):
            raise ValueError("Site coordinates must be finite")


@dataclass(frozen=True)
class GridSettings:
    spacing: float = 10.0
    visible: bool = True
    origin: tuple[float, float] = (0., 0.)

    def __post_init__(self) -> None:
        if not isfinite(self.spacing) or self.spacing < 1 or self.origin != (0., 0.):
            raise ValueError("Grid spacing must be at least one source pixel; origin is zero")

    def cell_center(self, point: PointPosition) -> tuple[PointPosition, dict]:
        i = floor((point.x - self.origin[0]) / self.spacing)
        j = floor((point.y - self.origin[1]) / self.spacing)
        return PointPosition((i + .5) * self.spacing, (j + .5) * self.spacing), {
            "mode": "grid", "spacing": self.spacing, "origin": list(self.origin),
            "column": i, "row": j, "snapping": "clicked-cell-center"}


@dataclass(frozen=True)
class BindingSite:
    site_id: str
    number: int
    position: PointPosition
    creation_mode: str
    positioning: dict
    created_at: str
    updated_at: str
    radius: float = field(kw_only=True)

    def __post_init__(self) -> None:
        if isinstance(self.radius, bool) or not isfinite(self.radius) or self.radius < 1:
            raise ValueError("Expected particle radius must be finite and at least one source pixel")
        if (not self.site_id or isinstance(self.number, bool) or not isinstance(self.number, int)
                or not 1 <= self.number <= 2_147_483_647 or self.creation_mode not in {"grid", "free"}):
            raise ValueError("Site requires a stable identity, positive integer number and placement mode")


@dataclass(frozen=True)
class BindingSiteMap:
    map_id: str
    job_id: str
    shape_id: str | None = None
    grid: GridSettings = field(default_factory=GridSettings)
    excluded_ids: tuple[str, ...] = ()
    threshold: float = .5
    sites: tuple[BindingSite, ...] = ()
    revision: int = 0
    created_at: str = ""
    updated_at: str = ""
    review: dict = field(default_factory=dict)

    @classmethod
    def empty(cls, job_id: str) -> BindingSiteMap:
        now = utc_now().isoformat()
        return cls(new_id(), job_id, created_at=now, updated_at=now)

    def __post_init__(self) -> None:
        if not self.map_id or not self.job_id or (self.sites and not self.shape_id):
            raise ValueError("A site map needs an identity and sites need a shape")
        if not isfinite(self.threshold) or not .1 <= self.threshold <= .9 or self.revision < 0:
            raise ValueError("Invalid map threshold or revision")
        if len({s.site_id for s in self.sites}) != len(self.sites):
            raise ValueError("Duplicate site identity")
        if len({s.number for s in self.sites}) != len(self.sites):
            raise ValueError("Site numbers must be unique")
        for index, site in enumerate(self.sites):
            if any(hypot(site.position.x - other.position.x, site.position.y - other.position.y) <= 1e-6
                   for other in self.sites[:index]):
                raise ValueError("A site already exists at that position")

    def renumber(self, site_id: str, number: int, *, swap: bool = False) -> BindingSiteMap:
        selected = next(s for s in self.sites if s.site_id == site_id)
        occupied = next((s for s in self.sites if s.number == number and s.site_id != site_id), None)
        if occupied and not swap:
            raise ValueError("Number already used; explicitly swap the two numbers")
        now = utc_now().isoformat()
        return replace(self, sites=tuple(
            replace(s, number=number, updated_at=now) if s.site_id == site_id else
            replace(s, number=selected.number, updated_at=now) if occupied and s.site_id == occupied.site_id else s
            for s in self.sites))
