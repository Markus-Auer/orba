"""Export only committed automatic measurements and a consistent review snapshot."""


class ExportProteinAnalysis:
    def __init__(self, store, exporter):
        self.store, self.exporter = store, exporter

    def handle(self, image_id, job_id, analysis_id, destination, *, replace_existing=False,
               acknowledge_outdated=False, expected_review_revision=None):
        state = self.store.load(image_id, job_id, analysis_id)
        run = state.run
        if run is None:
            raise ValueError("Select a saved protein analysis")
        if expected_review_revision is not None and run.review_revision != expected_review_revision:
            raise ValueError("Reviews changed before export; reload before exporting")
        warnings = tuple(w for w in (state.source_error, state.reference_error,
            "Reference was outdated at analysis time" if run.manifest.get("reference_outdated_at_run") else None) if w)
        if (state.currentness != "current" or warnings) and not acknowledge_outdated:
            raise ValueError("Acknowledge outdated or unverifiable analysis before export")
        return self.exporter(run, state.currentness, warnings, destination, replace_existing)


class ExportManualParticleAssessment:
    def __init__(self, store, exporter):
        self.store, self.exporter = store, exporter

    def handle(self, image_id, analysis_id, destination, *, replace_existing=False):
        matrix = self.store.read_manual_matrix(image_id, analysis_id)
        return self.exporter(matrix, destination, replace_existing)
