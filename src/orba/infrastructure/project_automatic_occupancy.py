"""Current protein-to-site assignments, independent of stored brightness runs."""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite

from sqlalchemy import text

from orba.application.alignment_ports import CancellationToken
from orba.application.manage_protein_analysis import RefreshAutomaticOccupancy
from orba.application.protein_analysis_ports import AutomaticOccupancyInput, StaleProteinAnalysisError
from orba.application.protein_analysis_queries import binding_geometry
from orba.application.shape_reference_queries import fingerprint
from orba.domain.protein_analysis import AutomaticOccupancyResult, OCCUPANCY_VERSION
from orba.infrastructure import automatic_proteins
from orba.infrastructure.project_protein_analysis import ProjectProteinAnalysisStore
from orba.infrastructure.project_shape_reference import verify_source
from orba.infrastructure.protein_analysis_export import export_paths, occupancy_payloads, publish_export
from orba.infrastructure.protein_site_assignment import assign_sites
from orba.infrastructure.sqlalchemy_protein_analysis_repository import SqlAlchemyProteinAnalysisRepository


@dataclass(frozen=True)
class AutomaticOccupancyState:
    result: AutomaticOccupancyResult | None
    snapshot: AutomaticOccupancyInput | None
    error: str | None = None

    @property
    def current(self):
        return (self.result is not None and self.snapshot is not None and self.error is None
                and self.result.input_fingerprint == self.snapshot.input_fingerprint)


class ProjectAutomaticOccupancyStore(ProjectProteinAnalysisStore):
    def _occupancy_inputs(self, session, image_id, job_id):
        alignment, definition, shape, _, digest, outdated = self._geometry_inputs(session, image_id, job_id)
        path = automatic_proteins.result_path(self.artifact_root, job_id)
        try:
            data = path.read_bytes()
        except FileNotFoundError as error:
            raise ValueError("Detect proteins for this segmentation job first") from error
        try:
            document = json.loads(data)
            image = document["image"]
            if (document["format"] != automatic_proteins.FORMAT
                    or document["algorithm"] != automatic_proteins.ALGORITHM_VERSION):
                raise ValueError("Unsupported protein detection format or algorithm; detect again")
            if (document["job_id"] != job_id or image["image_id"] != image_id
                    or image["sha256"] != alignment.image.content_sha256
                    or document["input_fingerprint"] != alignment.fingerprint):
                raise ValueError("Segmentation or source changed since protein detection; detect again")
            scales = (document["nm_per_px"], document["scan_size_nm"])
            if any(not isinstance(scale, (int, float)) or not isfinite(scale) or scale <= 0 for scale in scales):
                raise ValueError("Invalid saved protein detection calibration; detect again")
            dons = document["dnaos"]
            contours = {candidate.candidate_id: [list(p) for p in candidate.contour_points]
                        for candidate in alignment.candidates}
            if (len(dons) != len(contours) or {d["candidate_id"] for d in dons} != set(contours)
                    or any(d["contour"] != contours[d["candidate_id"]] or not isinstance(d["proteins"], list)
                           for d in dons)):
                raise ValueError("Saved protein detections do not match the candidate collection; detect again")
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError("Invalid saved protein detection document; detect again") from error
        manifest = {"algorithm": OCCUPANCY_VERSION,
                    "geometry": binding_geometry(alignment, definition, shape, digest),
                    "detection_sha256": sha256(data).hexdigest(),
                    "detection": {key: value for key, value in document.items() if key != "dnaos"},
                    "reference_outdated": outdated}
        return AutomaticOccupancyInput(alignment, definition, manifest, document, fingerprint(manifest))

    def capture_occupancy(self, image_id, job_id, cancel):
        cancel.check()
        with self._session() as session:
            session.execute(text("BEGIN"))
            snapshot = self._occupancy_inputs(session, image_id, job_id)
        verify_source(snapshot.alignment.image, cancel)
        return snapshot

    def get_occupancy(self, job_id):
        with self._session() as session:
            return SqlAlchemyProteinAnalysisRepository(session).get_occupancy(job_id)

    def publish_occupancy(self, snapshot, result, cancel):
        cancel.check()
        if (result.job_id != snapshot.alignment.job_id or result.image_id != snapshot.alignment.image.image_id
                or result.input_fingerprint != snapshot.input_fingerprint or fingerprint(result.manifest) != snapshot.input_fingerprint):
            raise ValueError("Occupancy results do not belong to the captured inputs")
        expected_sites = {site.site_id for site in snapshot.definition.sites}
        expected_candidates = {candidate.candidate_id for candidate in snapshot.alignment.candidates}
        if (len(result.candidates) != len(expected_candidates)
                or {candidate.candidate_id for candidate in result.candidates} != expected_candidates
                or any(len(candidate.sites) != len(expected_sites) or {site.site_id for site in candidate.sites} != expected_sites
                       for candidate in result.candidates)):
            raise ValueError("Incomplete automatic occupancy matrix")
        verify_source(snapshot.alignment.image, cancel)
        with self._session(write=True) as session:
            current = self._occupancy_inputs(session, result.image_id, result.job_id)
            if current.input_fingerprint != snapshot.input_fingerprint:
                raise StaleProteinAnalysisError("Occupancy inputs changed during assignment; reload to retry")
            repository = SqlAlchemyProteinAnalysisRepository(session)
            previous = repository.get_occupancy(result.job_id)
            if previous and previous.input_fingerprint == result.input_fingerprint:
                return previous
            cancel.check()
            repository.save_occupancy(result)
            session.flush()
            cancel.check()
            saved = repository.get_occupancy(result.job_id)
        return saved


class ProjectAutomaticOccupancyService:
    def __init__(self, database_path, artifact_root):
        self.store = ProjectAutomaticOccupancyStore(database_path, artifact_root)
        self.assignment = RefreshAutomaticOccupancy(self.store, assign_sites)

    def refresh(self, image_id, job_id, *, cancel=None):
        if job_id is None:
            return AutomaticOccupancyState(None, None, "Select a completed segmentation job")
        try:
            result, snapshot = self.assignment.handle(image_id, job_id, cancel=cancel)
        except (OSError, ValueError) as error:
            return AutomaticOccupancyState(self.store.get_occupancy(job_id), None, str(error))
        return AutomaticOccupancyState(result, snapshot)

    def export(self, image_id, job_id, expected_fingerprint, destination, *, replace_existing=False, cancel=None):
        cancel = cancel or CancellationToken()
        snapshot = self.store.capture_occupancy(image_id, job_id, cancel)
        result = self.store.get_occupancy(job_id)
        if result is None or result.input_fingerprint != snapshot.input_fingerprint or result.input_fingerprint != expected_fingerprint:
            raise StaleProteinAnalysisError("Occupancy changed before export; reload to inspect current results")
        paths = export_paths(destination, self.store.artifact_root, self.store.protected_export_paths())
        cancel.check()
        return publish_export(paths, occupancy_payloads(result), replace_existing=replace_existing)
