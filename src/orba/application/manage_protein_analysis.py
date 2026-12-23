"""Explicit brightness runs and automatic assignments from saved protein regions."""
from orba.application.alignment_ports import CancellationToken
from orba.domain.images import utc_now
from orba.domain.protein_analysis import AutomaticOccupancyResult, CandidateOccupancy, SiteOccupancy


class RunProteinAnalysis:
    def __init__(self, store, processor):
        self.store, self.processor = store, processor

    def handle(self, image_id, job_id, settings, *, acknowledge_outdated=False,
               cancel=None, progress=lambda *_: None, rendered_luminance_acknowledged=None):
        cancel = cancel or CancellationToken()
        cancel.check()
        options = {"acknowledge_outdated": acknowledge_outdated, "cancel": cancel}
        if rendered_luminance_acknowledged is not None:
            options["rendered_luminance_acknowledged"] = rendered_luminance_acknowledged
        snapshot = self.store.capture(image_id, job_id, settings, **options)
        run = self.processor.compute(snapshot, settings, cancel, progress)
        cancel.check()
        return self.store.publish(snapshot, run, cancel)


class RefreshAutomaticOccupancy:
    """Assign saved protein regions to live, projected site geometry."""

    def __init__(self, store, assign_sites):
        self.store, self.assign_sites = store, assign_sites

    def handle(self, image_id, job_id, *, cancel=None):
        cancel = cancel or CancellationToken()
        snapshot = self.store.capture_occupancy(image_id, job_id, cancel)
        previous = self.store.get_occupancy(job_id)
        if previous and previous.input_fingerprint == snapshot.input_fingerprint:
            return previous, snapshot
        sites = sorted(snapshot.definition.sites, key=lambda site: site.number)
        alignments = {row.candidate_id: row for row in snapshot.alignment.collection.alignments}
        proteins = {don["candidate_id"]: don["proteins"] for don in snapshot.document["dnaos"]}
        candidates = []
        for geometry in snapshot.manifest["geometry"]["candidates"]:
            cancel.check()
            identity = geometry["candidate_id"]
            row = alignments.get(identity)
            if row is None or row.quality == "unalignable":
                results = tuple(SiteOccupancy(site.site_id, None, None, site.radius,
                                              reason="missing_or_unusable_alignment") for site in sites)
            else:
                inverse = row.effective_transform.inverse()
                centers = [inverse.apply((site.position.x, site.position.y)) for site in sites]
                try:
                    assigned = self.assign_sites(centers, [site.radius for site in sites], proteins[identity],
                                                 snapshot.document["nm_per_px"])
                    results = tuple(SiteOccupancy(site.site_id, *center, site.radius, matches)
                                    for site, center, matches in zip(sites, centers, assigned))
                except (ValueError, TypeError, KeyError, OverflowError, MemoryError) as error:
                    reason = str(error) or "Unable to rasterize protein ROI"
                    results = tuple(SiteOccupancy(site.site_id, *center, site.radius, reason=reason)
                                    for site, center in zip(sites, centers))
            candidates.append(CandidateOccupancy(identity, geometry["candidate_number"], results))
        result = AutomaticOccupancyResult(job_id, image_id, utc_now().isoformat(), snapshot.input_fingerprint,
                                          snapshot.manifest, tuple(candidates))
        return self.store.publish_occupancy(snapshot, result, cancel), snapshot


def set_manual_presence(store, run, candidate_id, site_id, present, cancel):
    """Apply an explicit binary decision using the selected run's frozen pose."""
    if not isinstance(present, int) or present not in (0, 1):
        raise ValueError("Manual particle presence must be binary")
    pose = next((c for c in run.manifest["candidates"] if c["candidate_id"] == candidate_id), None)
    if not pose or pose["transform"] is None or pose["unalignable"]:
        raise ValueError("This candidate has no usable saved alignment")
    cancel.check()
    store.set_presence(run, candidate_id, site_id, bool(present), cancel)
