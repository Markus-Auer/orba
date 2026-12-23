"""Historical rows depend on run-local identities, never mutable live sites."""
from dataclasses import asdict
import json

from sqlalchemy import select

from orba.domain.protein_analysis import (
    ManualParticleMatrix, supported_recipe, CandidateProteinResult, ProteinAnalysisRun, ProteinAnalysisSettings, SiteMeasurement,
    AutomaticOccupancyResult, CandidateOccupancy, SiteOccupancy, ProteinAssignment,
)
from orba.infrastructure.orm_models import (
    ProteinAnalysisRunRecord, ProteinCandidateResultRecord, ProteinSiteMeasurementRecord,
    ProteinManualPresenceRecord, ProteinSiteAssessmentRecord, ProteinOrientationReviewRecord, AutomaticOccupancyRecord,
)


def dumps(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


class SqlAlchemyProteinAnalysisRepository:
    def __init__(self, session):
        self.session = session

    def get_occupancy(self, job_id):
        record = self.session.get(AutomaticOccupancyRecord, job_id)
        if record is None:
            return None
        candidates = []
        for value in json.loads(record.result_json):
            sites = []
            for site in value["sites"]:
                occupied = site.pop("occupied")
                assignments = tuple(ProteinAssignment(**match) for match in site.pop("assignments"))
                result = SiteOccupancy(**site, assignments=assignments)
                if result.occupied != occupied:
                    raise ValueError("Inconsistent saved occupancy and protein assignments")
                sites.append(result)
            candidates.append(CandidateOccupancy(value["candidate_id"], value["candidate_number"], tuple(sites)))
        return AutomaticOccupancyResult(record.job_id, record.image_id, record.created_at,
                                        record.input_fingerprint, json.loads(record.manifest_json), tuple(candidates))

    def save_occupancy(self, result):
        candidates = [{"candidate_id": c.candidate_id, "candidate_number": c.candidate_number,
                       "sites": [{**asdict(site), "occupied": site.occupied} for site in c.sites]}
                      for c in result.candidates]
        self.session.merge(AutomaticOccupancyRecord(job_id=result.job_id, image_id=result.image_id,
            created_at=result.created_at, input_fingerprint=result.input_fingerprint,
            manifest_json=dumps(result.manifest), result_json=dumps(candidates)))

    def list_for_job(self, job_id):
        return tuple(self.session.execute(select(ProteinAnalysisRunRecord.analysis_id,
            ProteinAnalysisRunRecord.created_at).where(ProteinAnalysisRunRecord.job_id == job_id)
            .order_by(ProteinAnalysisRunRecord.created_at.desc(), ProteinAnalysisRunRecord.analysis_id.desc())).all())

    def get(self, analysis_id):
        record = self.session.get(ProteinAnalysisRunRecord, analysis_id)
        if record is None:
            raise ValueError("Saved protein analysis does not exist")
        if not supported_recipe(json.loads(record.manifest_json)):
            raise ValueError("Unsupported Particle Analysis recipe. Run a new Otsu analysis.")
        measurements = {}
        for row in self.session.scalars(select(ProteinSiteMeasurementRecord).where(
                ProteinSiteMeasurementRecord.analysis_id == analysis_id)):
            value = json.loads(row.result_json)
            measurements.setdefault(row.candidate_id, []).append(SiteMeasurement(**value))
        candidates = []
        for row in self.session.scalars(select(ProteinCandidateResultRecord).where(
                ProteinCandidateResultRecord.analysis_id == analysis_id).order_by(ProteinCandidateResultRecord.candidate_number)):
            value = json.loads(row.result_json)
            value["reasons"] = tuple(value["reasons"])
            value["measurements"] = tuple(sorted(measurements.get(row.candidate_id, []), key=lambda m: m.site_id))
            candidates.append(CandidateProteinResult(**value))
        assessments = tuple({key: getattr(row, key) for key in ("candidate_id", "site_id", "assessment", "note", "unblinded", "updated_at")}
            for row in self.session.scalars(select(ProteinSiteAssessmentRecord).where(ProteinSiteAssessmentRecord.analysis_id == analysis_id)
                                           .order_by(ProteinSiteAssessmentRecord.candidate_id, ProteinSiteAssessmentRecord.site_id)))
        reviews = tuple({key: getattr(row, key) for key in ("candidate_id", "acknowledged", "pose_fingerprint", "updated_at")}
            for row in self.session.scalars(select(ProteinOrientationReviewRecord).where(ProteinOrientationReviewRecord.analysis_id == analysis_id)
                                           .order_by(ProteinOrientationReviewRecord.candidate_id)))
        return ProteinAnalysisRun(record.analysis_id, record.job_id, record.image_id, record.created_at,
            ProteinAnalysisSettings(**json.loads(record.settings_json)), record.input_fingerprint,
            json.loads(record.manifest_json), tuple(candidates), record.review_revision, assessments, reviews)

    def manual_matrix(self, analysis_id, manifest):
        pairs = self.session.execute(select(
            ProteinManualPresenceRecord.candidate_id, ProteinManualPresenceRecord.site_id
        ).where(ProteinManualPresenceRecord.analysis_id == analysis_id))
        return ManualParticleMatrix(
            analysis_id,
            tuple((c["candidate_id"], c["candidate_number"]) for c in manifest["candidates"]),
            tuple((s["site_id"], s["number"]) for s in manifest["sites"]),
            frozenset((cid, sid) for cid, sid in pairs),
        )

    def set_presence(self, run, candidate_id, site_id, present):
        record = self.session.get(ProteinAnalysisRunRecord, run.analysis_id)
        key = (run.analysis_id, candidate_id, site_id)
        if (record is None or record.image_id != run.image_id or record.job_id != run.job_id
                or record.input_fingerprint != run.input_fingerprint
                or self.session.get(ProteinSiteMeasurementRecord, key) is None):
            raise ValueError("This measurement does not belong to the selected saved run")
        previous = self.session.get(ProteinManualPresenceRecord, key)
        if present and previous is None:
            self.session.add(ProteinManualPresenceRecord(
                analysis_id=run.analysis_id, candidate_id=candidate_id, site_id=site_id))
        elif not present and previous is not None:
            self.session.delete(previous)

    def add(self, run, artifact_digest):
        self.session.add(ProteinAnalysisRunRecord(analysis_id=run.analysis_id, job_id=run.job_id,
            image_id=run.image_id, created_at=run.created_at, input_fingerprint=run.input_fingerprint,
            settings_json=dumps(asdict(run.settings)), manifest_json=dumps(run.manifest),
            artifact_sha256=artifact_digest, review_revision=0))
        self.session.flush()
        for candidate in run.candidates:
            value = asdict(candidate)
            del value["measurements"]
            self.session.add(ProteinCandidateResultRecord(analysis_id=run.analysis_id, candidate_id=candidate.candidate_id,
                candidate_number=candidate.candidate_number, result_json=dumps(value)))
        self.session.flush()
        for candidate in run.candidates:
            for measurement in candidate.measurements:
                self.session.add(ProteinSiteMeasurementRecord(analysis_id=run.analysis_id,
                    candidate_id=candidate.candidate_id, site_id=measurement.site_id,
                    score=measurement.score, result_json=dumps(asdict(measurement))))
