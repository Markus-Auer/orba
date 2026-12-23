"""Map aggregate persistence; label swaps never expose partial intermediate numbers."""
from dataclasses import asdict
import json

from sqlalchemy import delete, select

from orba.application.shape_reference_queries import canonical
from orba.domain.average_shape import AverageShape
from orba.domain.binding_sites import BindingSite, BindingSiteMap, GridSettings, PointPosition
from orba.infrastructure.orm_models import AverageShapeRecord, BindingSiteMapRecord, BindingSiteRecord


class SqlAlchemyShapeReferenceRepository:
    def __init__(self, session):
        self.session = session

    def get_map(self, job_id):
        record = self.session.scalar(select(BindingSiteMapRecord).where(BindingSiteMapRecord.job_id == job_id))
        if record is None:
            return None
        grid = json.loads(record.grid_json)
        grid["origin"] = tuple(grid["origin"])
        preferences = json.loads(record.preferences_json)
        rows = self.session.scalars(select(BindingSiteRecord).where(BindingSiteRecord.map_id == record.map_id)
                                    .order_by(BindingSiteRecord.number)).all()
        sites = tuple(BindingSite(r.site_id, r.number, PointPosition(r.x, r.y), r.creation_mode,
                                   json.loads(r.positioning_json), r.created_at, r.updated_at, radius=r.radius) for r in rows)
        return BindingSiteMap(record.map_id, record.job_id, record.shape_id, GridSettings(**grid),
                              tuple(preferences["excluded_ids"]), preferences["threshold"], sites,
                              record.revision, record.created_at, record.updated_at, json.loads(record.review_json))

    def save_map(self, definition):
        record = self.session.get(BindingSiteMapRecord, definition.map_id)
        if record is None:
            record = BindingSiteMapRecord(map_id=definition.map_id, job_id=definition.job_id)
            self.session.add(record)
        record.shape_id = definition.shape_id
        record.grid_json = canonical(asdict(definition.grid))
        record.preferences_json = canonical({"excluded_ids": definition.excluded_ids, "threshold": definition.threshold})
        record.review_json = canonical(definition.review)
        record.revision, record.created_at, record.updated_at = definition.revision, definition.created_at, definition.updated_at
        self.session.flush()
        self.session.execute(delete(BindingSiteRecord).where(BindingSiteRecord.map_id == definition.map_id))
        # Whole-aggregate replacement retains IDs/timestamps and makes swaps safe under SQLite uniqueness.
        for site in definition.sites:
            self.session.add(BindingSiteRecord(site_id=site.site_id, map_id=definition.map_id, number=site.number,
                x=site.position.x, y=site.position.y, radius=site.radius, creation_mode=site.creation_mode,
                positioning_json=canonical(site.positioning), created_at=site.created_at, updated_at=site.updated_at))
        self.session.flush()

    def get_shape(self, shape_id):
        record = self.session.get(AverageShapeRecord, shape_id)
        if record is None:
            raise ValueError("Saved shape metadata is missing")
        data = json.loads(record.metadata_json)
        data["origin"] = tuple(data["origin"])
        return AverageShape(**data), record.artifact_path, record.artifact_sha256

    def add_shape(self, shape, path, digest):
        self.session.add(AverageShapeRecord(shape_id=shape.shape_id, job_id=shape.job_id,
            geometry_fingerprint=shape.geometry_fingerprint, provenance_fingerprint=shape.provenance_fingerprint,
            metadata_json=canonical(asdict(shape)), artifact_path=str(path), artifact_sha256=digest))
        self.session.flush()
