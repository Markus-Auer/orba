"""Refresh derived occupancy when its saved detection or geometry inputs change."""
from pathlib import Path
from math import isfinite

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFileDialog, QMessageBox, QTableWidgetItem

from orba.application.alignment_ports import AlignmentCancelled
from orba.infrastructure.automatic_proteins import DetectionState, candidate_preview
from orba.infrastructure.candidate_crops import load_source
from orba.infrastructure.project_automatic_occupancy import AutomaticOccupancyState, ProjectAutomaticOccupancyService
from orba.infrastructure.protein_analysis_export import export_paths


class AutomaticOccupancyPresenter:
    def __init__(self, view, executor, artifact_root, select_candidate=lambda _: None):
        self.view, self.executor, self.artifact_root = view, executor, artifact_root
        self.locate_candidate = select_candidate
        self.context = self.service = self.state = self.preview_state = None
        self.selected_candidate = self.selected_site = None
        self.visible = self.closed = self.busy = self.pending = False
        self.serial = self.token = 0
        view.refresh.clicked.connect(self.refresh)
        view.export.clicked.connect(self.export)
        view.previous.clicked.connect(lambda: self.navigate(-1))
        view.next.clicked.connect(lambda: self.navigate(1))
        view.matrix.currentCellChanged.connect(self.cell_selected)
        view.canvas.site_selected.connect(self.select_site)
        self.controls()

    @property
    def result(self):
        return self.state.result if self.state else None

    def set_context(self, path, image_id, segmentation):
        context = (str(Path(path).resolve()), image_id, segmentation.job.job_id if segmentation else None) if path and image_id else None
        if context == self.context:
            if self.visible or self.result:
                self.inputs_changed()
            return
        self.serial += 1
        self.executor.cancel()
        self.pending = False
        self.context = context
        self.service = ProjectAutomaticOccupancyService(path, self.artifact_root) if context else None
        self.state = self.preview_state = None
        self.selected_candidate = self.selected_site = None
        self.populate()
        self.view.status.setText("Select an image with a completed segmentation job.")
        if self.visible and context:
            self.refresh()
        self.controls()

    def activate(self):
        self.visible = True
        self.refresh()

    def deactivate(self):
        self.visible = False

    def inputs_changed(self):
        if self.closed or not self.context:
            return
        self.serial += 1
        self.executor.cancel()
        self.refresh()

    def refresh(self):
        if self.closed or not self.context:
            return
        if self.busy or self.executor.is_active:
            self.pending = True
            self.controls()
            return
        service, (_, image_id, job_id) = self.service, self.context
        cached = self.preview_state.source if self.preview_state and self.preview_state.source else None

        def operation(cancel, _update):
            state = service.refresh(image_id, job_id, cancel=cancel)
            preview = None
            if state.current:
                snapshot = state.snapshot
                try:
                    source = load_source(snapshot.alignment.image, cancel, cached=cached)
                except ValueError as error:
                    return AutomaticOccupancyState(state.result, None, str(error)), None
                preview = DetectionState(source, snapshot.alignment.roi, (), snapshot.document, True)
            return state, preview

        self._work(operation, self.loaded, "Updating automatic occupancy…")

    def _work(self, operation, done, message, *, failed=None):
        if self.closed or self.busy or self.executor.is_active:
            return
        self.token += 1
        serial = self.serial
        self.busy = True
        self.view.status.setText(message)
        self.controls()

        def finish(result, error):
            self.busy = False
            if not self.closed and serial == self.serial:
                if error:
                    if not isinstance(error, AlignmentCancelled):
                        if failed:
                            failed(error)
                        else:
                            self.state = AutomaticOccupancyState(self.result, None, str(error))
                            self.preview_state = None
                            self.populate()
                            self.view.status.setText(str(error))
                else:
                    done(result)
            self.controls()
            if not self.closed and (self.pending or serial != self.serial):
                self.pending = False
                QTimer.singleShot(0, self.refresh)

        if not self.executor.submit(self.token, operation, lambda _: None, finish):
            self.busy = False
            self.view.status.setText("Could not start automatic occupancy update.")
            self.controls()

    def loaded(self, value):
        self.state, self.preview_state = value
        self.populate()
        if not self.state.current:
            prefix = "Saved occupancy is outdated. " if self.result else ""
            self.view.status.setText(prefix + (self.state.error or "Occupancy unavailable"))
            return
        values = [site.occupied for candidate in self.result.candidates for site in candidate.sites]
        available = sum(value is not None for value in values)
        occupied = sum(value == 1 for value in values)
        description = f"{occupied} of {available} evaluable sites occupied"
        if available:
            description += f" ({100*occupied/available:.1f}%)"
        if available != len(values):
            description += f" · {len(values)-available} unavailable"
        detection = self.result.manifest["detection"]
        description += f" · {detection['scan_size_nm']:g} nm scan"
        if detection.get("edited_at"):
            description += " · Proteins edited by hand"
        if self.result.manifest["reference_outdated"]:
            description += " · Accepted shape outdated, reference frame compatible"
        if detection.get("threshold") is None:
            description += " · No finite detection threshold"
        self.view.status.setText(description)

    def populate(self):
        table = self.view.matrix
        table.blockSignals(True)
        try:
            result = self.result
            sites = result.manifest["geometry"]["sites"] if result else []
            candidates = result.candidates if result else ()
            table.setRowCount(len(candidates))
            table.setColumnCount(len(sites)+1 if result else 0)
            if result:
                table.setHorizontalHeaderLabels(["Candidate", *(f"Site {s['number']}" for s in sites)])
                for row, candidate in enumerate(candidates):
                    table.setItem(row, 0, QTableWidgetItem(f"Candidate {candidate.candidate_number}"))
                    for column, site in enumerate(candidate.sites, 1):
                        item = QTableWidgetItem("—" if site.occupied is None else str(site.occupied))
                        item.setForeground(QColor({1: "#23833b", 0: "#c33939", None: "#888888"}[site.occupied]))
                        item.setToolTip(self.site_description(site))
                        table.setItem(row, column, item)
                table.resizeColumnsToContents()
            if self.selected_candidate not in {c.candidate_id for c in candidates}:
                self.selected_candidate = candidates[0].candidate_id if candidates else None
            if self.selected_site not in {s["site_id"] for s in sites}:
                self.selected_site = sites[0]["site_id"] if sites else None
        finally:
            table.blockSignals(False)
        self.select_candidate(self.selected_candidate)

    @staticmethod
    def site_description(site):
        if site.reason:
            return "Unavailable · " + site.reason
        if not site.assignments:
            return "Unoccupied"
        return "Occupied · " + ", ".join(f"Protein {a.protein_number} ({a.coverage:.1%} ROI)" for a in site.assignments)

    def cell_selected(self, row, column, *_):
        if not self.result or row < 0 or column < 0:
            return
        candidate = self.result.candidates[row]
        if column:
            self.selected_site = candidate.sites[column-1].site_id
        self.select_candidate(candidate.candidate_id)
        self.locate_candidate(candidate.candidate_id)

    def select_site(self, identity):
        self.selected_site = identity
        self.select_candidate(self.selected_candidate)

    def select_candidate(self, identity):
        result = self.result
        candidate = next((c for c in result.candidates if c.candidate_id == identity), None) if result else None
        if candidate is None:
            if not result:
                self.selected_candidate = identity
                self.view.canvas.draw_occupancy(None, None, (), (), None, None)
                self.view.selection_status.setText("Select a candidate and binding site.")
            self.controls()
            return
        self.selected_candidate = identity
        definitions = result.manifest["geometry"]["sites"]
        site = next((s for s in candidate.sites if s.site_id == self.selected_site), None)
        geometry = next(c for c in result.manifest["geometry"]["candidates"] if c["candidate_id"] == identity)
        if site:
            row = result.candidates.index(candidate)
            column = candidate.sites.index(site)+1
            self.view.matrix.blockSignals(True)
            self.view.matrix.setCurrentCell(row, column)
            self.view.matrix.blockSignals(False)
            description = f"Candidate {candidate.candidate_number} · Site {definitions[column-1]['number']} · " + self.site_description(site)
            if geometry["orientation_required"]:
                description += " · Orientation uncertain"
            self.view.selection_status.setText(description)
        preview = None
        if self.preview_state:
            try:
                preview = candidate_preview(self.preview_state, geometry["contour"], candidate.sites)
            except ValueError as error:
                self.view.selection_status.setText(self.view.selection_status.text() + " · " + str(error))
        proteins = ()
        if self.state.current:
            proteins = next(d["proteins"] for d in self.state.snapshot.document["dnaos"] if d["candidate_id"] == identity)
            # Invalid contours may be unavailable for scientific assignment, but must not break inspection.
            proteins = [p for p in proteins if isinstance(p, dict) and isinstance(p.get("contour"), list)
                        and all(isinstance(point, (list, tuple)) and len(point) == 2
                                and all(isinstance(v, (int, float)) and isfinite(v) for v in point) for point in p["contour"])
                        and "number" in p and "area_px" in p]
        self.view.canvas.draw_occupancy(candidate, geometry, definitions, proteins, self.selected_site, preview,
                                        current=self.state.current)
        self.controls()

    def navigate(self, delta):
        if self.result and self.selected_candidate:
            ids = [c.candidate_id for c in self.result.candidates]
            index = ids.index(self.selected_candidate)
            identity = ids[max(0, min(len(ids)-1, index+delta))]
            self.select_candidate(identity)
            self.locate_candidate(identity)

    def export(self):
        if not self.state or not self.state.current or self.busy:
            return
        service, (_, image_id, job_id), result = self.service, self.context, self.result
        name = Path(result.manifest["detection"]["image"]["name"]).stem + "_occupancy.csv"
        destination, _ = QFileDialog.getSaveFileName(self.view, "Export automatic occupancy", name, "CSV (*.csv)")
        if not destination:
            return
        try:
            paths = export_paths(destination, self.artifact_root, service.store.protected_export_paths())
        except ValueError as error:
            self.view.status.setText(str(error))
            return
        replace_existing = any(path.exists() for path in paths)
        if replace_existing and QMessageBox.question(self.view, "Replace export?", "Replace the existing occupancy export files?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self._work(lambda cancel, _: service.export(image_id, job_id, result.input_fingerprint, destination,
                   replace_existing=replace_existing, cancel=cancel),
                   lambda _: self.view.status.setText(f"Exported {Path(destination).name}"), "Exporting occupancy…",
                   failed=lambda error: self.view.status.setText(str(error)))

    def controls(self):
        self.view.refresh.setEnabled(bool(self.context and not self.busy))
        self.view.export.setEnabled(bool(self.state and self.state.current and not self.busy and not self.pending))
        for widget in (self.view.previous, self.view.next):
            widget.setEnabled(bool(self.result and self.selected_candidate and not self.busy))

    def shutdown(self):
        if not self.closed:
            self.closed = True
            self.serial += 1
            self.executor.shutdown()
