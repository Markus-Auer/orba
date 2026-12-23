"""Point editing policies shared by the desktop and persistence adapter."""
from dataclasses import replace
from math import hypot

from orba.application.average_shape_ports import ShapeRaster
from orba.domain.binding_sites import BindingSite, BindingSiteMap, PointPosition, DEFAULT_BINDING_SITE_RADIUS
from orba.domain.images import new_id, utc_now


def validate_sites(definition: BindingSiteMap, raster: ShapeRaster) -> None:
    if any(site.radius > hypot(raster.width, raster.height) for site in definition.sites):
        raise ValueError("Expected particle radius exceeds the reference canvas diagonal; review its size")
    if definition.grid.spacing > max(raster.width, raster.height):
        raise ValueError("Grid spacing exceeds the saved canvas")
    if any(not raster.contains(site.position) for site in definition.sites):
        raise ValueError("Move or remove sites outside the consensus before saving/adopting")


def resolve_site_position(definition: BindingSiteMap, raster: ShapeRaster, point: PointPosition,
                          mode: str, site_id: str | None = None) -> tuple[PointPosition, dict]:
    """Resolve a tentative placement without changing identities, timestamps or the draft."""
    if mode not in {"grid", "free"}:
        raise ValueError("Choose Grid or Free placement")
    if not raster.contains(point):
        raise ValueError("Place binding sites inside the consensus silhouette")
    position, provenance = (definition.grid.cell_center(point) if mode == "grid" else (point, {"mode": "free"}))
    if not raster.contains(position):
        raise ValueError("The clicked cell center is outside the silhouette; use a finer grid or Free placement")
    if site_id is not None and not any(s.site_id == site_id for s in definition.sites):
        raise ValueError("The selected site no longer exists")
    if any(s.site_id != site_id and hypot(s.position.x-position.x, s.position.y-position.y) <= 1e-6
           for s in definition.sites):
        raise ValueError("A site already exists at that position")
    return position, provenance


def position_site(definition: BindingSiteMap, raster: ShapeRaster, point: PointPosition,
                  mode: str, site_id: str | None = None) -> BindingSiteMap:
    position, provenance = resolve_site_position(definition, raster, point, mode, site_id)
    now = utc_now().isoformat()
    if site_id is None:
        site = BindingSite(new_id(), max((s.number for s in definition.sites), default=0) + 1,
                           position, mode, provenance, now, now, radius=DEFAULT_BINDING_SITE_RADIUS)
        return replace(definition, sites=(*definition.sites, site))
    return replace(definition, sites=tuple(replace(s, position=position, positioning=provenance,
                                                   updated_at=now) if s.site_id == site_id else s
                                           for s in definition.sites))


def resize_site(definition: BindingSiteMap, raster: ShapeRaster, site_id: str, radius: float) -> BindingSiteMap:
    if not any(site.site_id == site_id for site in definition.sites):
        raise ValueError("The selected site no longer exists")
    if radius > hypot(raster.width, raster.height):
        raise ValueError("Expected particle radius exceeds the reference canvas diagonal; review its size")
    return replace(definition, sites=tuple(
        replace(site, radius=radius, updated_at=utc_now().isoformat()) if site.site_id == site_id else site
        for site in definition.sites))
