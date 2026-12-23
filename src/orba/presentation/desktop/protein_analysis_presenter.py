"""Explicit scientific jobs and directly accessible immutable automatic results."""
from collections import deque
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QFileSystemWatcher, QTimer, Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox, QTableWidgetItem

from orba.application.alignment_ports import AlignmentCancelled, AlignmentSourceError
from orba.application.export_protein_analysis import ExportManualParticleAssessment, ExportProteinAnalysis
from orba.domain.protein_analysis import ProteinAnalysisSettings
from orba.infrastructure.project_protein_analysis import ProjectProteinAnalysisService
from orba.infrastructure.protein_analysis_export import export_paths, export_payloads, manual_csv, publish_export
from orba.infrastructure.protein_analysis_rendering import render_candidate, visible_footprints


class ProteinAnalysisPresenter:
    def __init__(self, view, executor, preview_executor, artifact_root, select_candidate=lambda _: None):
        self.view, self.executor, self.preview_executor = view, executor, preview_executor
        self.artifact_root, self.locate_candidate = artifact_root, select_candidate
        self.context = self.service = self.state = None
        self.selected_candidate = self.selected_site = None
        self.visible = self.closed = self.busy = False
        self.serial = self.token = self.preview_token = 0
        self.pending_reload = False
        self.pending_run_id = None
        self.manual_clicks = deque()
        self.saving_presence = False
        self.visible_sites = frozenset()
        self.preview = None
        self.preview_pending = False
        self.source_watcher = QFileSystemWatcher(view)
        self.source_watcher.fileChanged.connect(self.source_file_changed)
        view.run_button.clicked.connect(self.run)
        view.cancel.clicked.connect(executor.cancel)
        view.refresh.clicked.connect(lambda: self.refresh(reinspect=True))
        view.runs.currentIndexChanged.connect(self.run_selected)
        view.matrix.currentCellChanged.connect(lambda row, col, *_: self.cell_selected(view.matrix, row, col))
        view.manual_matrix.currentCellChanged.connect(lambda row, col, *_: self.cell_selected(view.manual_matrix, row, col))
        view.manual_canvas.site_clicked.connect(self.manual_click)
        view.tabs.currentChanged.connect(self.page_changed)
        view.export_manual.clicked.connect(self.export_manual)
        view.canvas.site_selected.connect(self.select_site)
        view.previous.clicked.connect(lambda: self.navigate(-1))
        view.next.clicked.connect(lambda: self.navigate(1))
        view.export.clicked.connect(self.export)
        view.show_bright.toggled.connect(self.overlay_changed)
        view.show_overlays.toggled.connect(self.controls)
        self.controls()

    @property
    def saved_run(self):
        return self.state.run if self.state else None

    def set_context(self, path, image_id, result):
        context = (str(Path(path).resolve()), image_id, result.job.job_id if result else None) if path and image_id else None
        if context == self.context:
            self.source_changed()
            return
        self.clear_pending_edits()
        self.pending_run_id = None
        self.serial += 1
        if self.source_watcher.files():
            self.source_watcher.removePaths(self.source_watcher.files())
        self.executor.cancel(); self.preview_executor.cancel()
        self.context = context
        self.service = ProjectProteinAnalysisService(path, self.artifact_root) if context else None
        self.state = self.preview = None
        self.selected_candidate = self.selected_site = None
        self.view.manual_matrix.setRowCount(0)
        self.view.manual_matrix.setColumnCount(0)
        self.view.manual_canvas.display(None, None, None, None, None, frozenset())
        self.view.matrix.setRowCount(0)
        self.view.runs.blockSignals(True); self.view.runs.clear(); self.view.runs.blockSignals(False)
        self.view.selection_status.setText("Select a candidate and binding site.")
        self.view.banner.setText("Select an image with a completed segmentation job.")
        self.view.show_representation(message="Detecting image representation…" if context else "Select an image")
        self.view.canvas.draw_result(None, None, None)
        if self.visible and context:
            self.refresh()
        self.controls()

    def activate(self):
        self.visible = True
        self.refresh()

    def deactivate(self):
        self.visible = False
        self.preview_executor.cancel()

    def source_changed(self):
        if self.closed:
            return
        if self.busy:
            self.executor.cancel()
            self.pending_reload = True
        elif self.visible:
            self.refresh()
        elif self.state:
            self.state = replace(self.state, currentness="outdated")
            self.view.banner.setText("Inputs may have changed. Saved results retained; reload to check for changes.")

    def source_file_changed(self, path):
        if self.closed or not self.service:
            return
        self.clear_pending_edits()
        self.pending_run_id = None
        self.serial += 1
        self.preview_executor.cancel()
        self.preview = None
        self.service.store.invalidate_source()
        self.draw()
        if self.state:
            self.state = replace(self.state, source_error="Source file changed or became inaccessible; reload to verify it.")
        self.view.show_representation(message="Source changed — reload to verify")
        self.source_changed()
        self.controls()

    def _work(self, operation, done, message, *, failed=None):
        if self.closed or self.busy or self.executor.is_active:
            return False
        self.token += 1
        token, serial = self.token, self.serial
        self.busy = True
        self.view.status.setText(message)
        self.controls()
        def update(value):
            if serial == self.serial and value[0] == "progress":
                self.view.progress.setRange(0, max(1, value[2]))
                self.view.progress.setValue(value[1]); self.view.status.setText(value[3])
        def finish(result, error):
            self.busy = False
            if not self.closed and serial == self.serial:
                if error:
                    if failed:
                        failed(error)
                    else:
                        self.view.status.setText("Cancelled; saved analyses retained." if isinstance(error, AlignmentCancelled) else str(error))
                else:
                    done(result)
            self.controls()
            if self.pending_reload or serial != self.serial:
                self.pending_reload = False
                if self.visible and self.context:
                    requested, self.pending_run_id = self.pending_run_id, None
                    QTimer.singleShot(0, lambda: self.refresh(requested))
        if not self.executor.submit(token, operation, update, finish):
            self.busy = False
            self.view.status.setText("Could not start background work; saved analyses retained.")
            self.controls()
            return False
        return True

    def refresh(self, analysis_id=None, *, reinspect=False):
        if not self.context or not self.visible or self.closed:
            self.controls()
            return
        if self.busy or self.executor.is_active:
            if reinspect:
                self.service.store.invalidate_source()
            self.pending_reload = True
            if analysis_id is not None:
                self.pending_run_id = analysis_id
                if self.saving_presence and self.saved_run.analysis_id != analysis_id:
                    self.manual_clicks.clear()
                    self.executor.cancel()
            return
        if analysis_id is None and self.saved_run:
            analysis_id = self.saved_run.analysis_id
        service, (_, image_id, job_id) = self.service, self.context
        def load_failed(error):
            # Keep the picker and the visible committed matrices on the same run.
            previous = self.saved_run.analysis_id if self.saved_run else None
            self.view.runs.blockSignals(True)
            self.view.runs.setCurrentIndex(self.view.runs.findData(previous))
            self.view.runs.blockSignals(False)
            self.view.status.setText(str(error))

        reuse_source = not reinspect and bool(self.source_watcher.files())
        self._work(lambda cancel, update: service.load(image_id, job_id, analysis_id, cancel=cancel,
                   reuse_source_info=reuse_source), self.loaded,
                   "Loading saved particle analyses…", failed=load_failed)

    def loaded(self, state):
        previous_id = self.saved_run.analysis_id if self.saved_run else None
        self.state = state
        if state.source_path and state.source_path not in self.source_watcher.files():
            self.source_watcher.addPath(state.source_path)
        if state.source_info and not state.source_error:
            self.view.show_representation(state.source_info.representation, state.source_info.mode)
        else:
            self.view.show_representation(message="Unavailable — " + (state.source_error or "source inspection failed"))
        self.view.runs.blockSignals(True)
        self.view.runs.clear()
        self.view.runs.addItem("Select saved run…", None)
        for number, (identity, date, job) in enumerate(state.runs, 1):
            self.view.runs.addItem(f"Run {number} · {date[:19]}"+(" · earlier segmentation" if job != self.context[2] else ""), identity)
        if state.run:
            self.view.runs.setCurrentIndex(self.view.runs.findData(state.run.analysis_id))
        self.view.runs.blockSignals(False)
        warnings = [w for w in (state.source_error, state.reference_error, state.prerequisite_error,
                    "Accepted reference is outdated; unchanged-frame acknowledgement required for a new run." if state.reference_outdated else None) if w]
        if state.run:
            run = state.run
            if previous_id != run.analysis_id or state.source_error:
                self.preview = None
            if run.manifest.get("reference_outdated_at_run"):
                warnings.append("This run used an acknowledged outdated reference.")
            heading = "Saved results" if state.currentness == "current" else "Historical results — saved scores retained"
            self.view.banner.setText(heading + ("\n" + "\n".join(warnings) if warnings else ""))
            if self.selected_candidate not in {c.candidate_id for c in run.candidates}:
                self.selected_candidate = run.candidates[0].candidate_id if run.candidates else None
            if self.selected_site not in {s['site_id'] for s in run.manifest['sites']}:
                self.selected_site = run.manifest['sites'][0]['site_id']
            self.populate_matrix()
            if self.view.manual_active:
                self.populate_manual_matrix()
            else:
                self.view.manual_matrix.setRowCount(0)
            self.select_candidate(self.selected_candidate, request_preview=self.preview is None and not state.source_error)
        else:
            self.selected_candidate = self.selected_site = self.preview = None
            for table in (self.view.matrix, self.view.manual_matrix):
                table.setRowCount(0)
                table.setColumnCount(0)
            self.draw()
            self.view.banner.setText("No saved analysis for this job. Run explicitly using the accepted saved sites.\n"+"\n".join(warnings))
        self.view.status.setText(f"Analysis complete — {len(state.run.candidates)} candidates analyzed" if state.run else "No saved analysis.")
        self.controls()

    def run_selected(self, index):
        identity = self.view.runs.itemData(index)
        self.manual_clicks.clear()
        if identity:
            self.refresh(identity)
        elif self.state and not self.busy:
            self.loaded(replace(self.state, run=None, manual_matrix=None))

    def run(self):
        if not self.context or self.busy:
            return
        if not self.state or self.state.source_error or self.state.prerequisite_error or not self.state.source_info:
            return
        source = self.state.source_info
        settings = ProteinAnalysisSettings(representation=source.representation)
        rendered = settings.representation == "rendered_luminance"
        acknowledge = False
        if self.state and self.state.reference_outdated:
            acknowledge = QMessageBox.question(self.view, "Use accepted outdated reference?",
                "The saved reference is outdated, but its coordinate frame will be verified. Use its saved sites and record this acknowledgement?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes
            if not acknowledge:
                return
        service, (_, image_id, job_id) = self.service, self.context
        self._work(lambda cancel, update: service.run(image_id, job_id, settings, cancel=cancel,
            acknowledge_outdated=acknowledge, rendered_luminance_acknowledged=False if rendered else None,
            progress=lambda n, total, text: update(("progress", n, total, text))),
            lambda run: self.refresh(run.analysis_id), "Analyzing original AFM pixels on CPU…")

    def populate_matrix(self):
        run = self.saved_run
        if not run:
            return
        sites = run.manifest["sites"]
        self.view.matrix.blockSignals(True)
        self.view.matrix.setColumnCount(len(sites)+1)
        self.view.matrix.setHorizontalHeaderLabels(["Candidate", *(f"Site {s['number']} evidence" for s in sites)])
        self.view.matrix.setRowCount(len(run.candidates))
        for row, candidate in enumerate(run.candidates):
            item = QTableWidgetItem(f"Candidate {candidate.candidate_number}")
            item.setData(Qt.ItemDataRole.UserRole, candidate.candidate_id)
            self.view.matrix.setItem(row, 0, item)
            for column, site in enumerate(sites, 1):
                measurement = next(m for m in candidate.measurements if m.site_id == site["site_id"])
                item = QTableWidgetItem(f"{measurement.score:.4f}" if measurement.score is not None else "—")
                item.setData(Qt.ItemDataRole.UserRole, site["site_id"])
                status = self.measurement_status(run, candidate, measurement)
                item.setToolTip(status + ". Brightness is relative to this DNAO. Ordinary surface variation can also be bright.")
                item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, status)
                self.view.matrix.setItem(row, column, item)
        self.view.matrix.resizeColumnsToContents()
        self.view.matrix.blockSignals(False)

    @staticmethod
    def measurement_status(run, candidate, measurement):
        if measurement.score is None:
            text = "Score unavailable · " + measurement.reason.replace("_", " ")
        else:
            text = f"{measurement.bright_pixels} of {measurement.valid_pixels} valid pixels bright"
        if measurement.coverage is not None:
            text += f" · {measurement.coverage:.1%} coverage"
        reviewed = any(r['candidate_id'] == candidate.candidate_id and r['acknowledged']
                       for r in run.orientation_reviews)
        if candidate.orientation_required and not reviewed:
            text += " · Orientation uncertain — scores provisional"
        if candidate.development:
            text += " · Development data"
        return text

    def cell_selected(self, table, row, column):
        if not self.saved_run or row < 0:
            return
        item = table.item(row, 0)
        if item is None:
            return
        if column > 0:
            self.selected_site = table.item(row, column).data(Qt.ItemDataRole.UserRole)
        self.select_candidate(item.data(Qt.ItemDataRole.UserRole), request_preview=not self.view.manual_active)
        self.locate_candidate(self.selected_candidate)

    def select_candidate(self, identity, request_preview=False):
        if not self.saved_run or identity not in {c.candidate_id for c in self.saved_run.candidates}:
            return
        changed = identity != self.selected_candidate
        self.selected_candidate = identity
        if changed:
            self.preview = None
        row = next(i for i, c in enumerate(self.saved_run.candidates) if c.candidate_id == identity)
        column = next((i+1 for i, s in enumerate(self.saved_run.manifest["sites"]) if s["site_id"] == self.selected_site), 1)
        for table in (self.view.matrix, self.view.manual_matrix):
            if table.rowCount() > row:
                table.blockSignals(True)
                table.setCurrentCell(row, column)
                table.blockSignals(False)
        self.draw()
        if request_preview or changed:
            self.request_preview()

    def select_site(self, identity):
        self.selected_site = identity
        self.select_candidate(self.selected_candidate, request_preview=self.view.show_bright.isChecked())

    def overlay_changed(self, enabled):
        self.draw()
        if enabled:
            self.request_preview()

    def navigate(self, delta):
        if self.saved_run and self.selected_candidate:
            rows = self.saved_run.candidates
            index = next(i for i, c in enumerate(rows) if c.candidate_id == self.selected_candidate)
            self.select_candidate(rows[max(0, min(len(rows)-1, index+delta))].candidate_id, True)
            self.locate_candidate(self.selected_candidate)

    def request_preview(self):
        if self.preview_executor.is_active:
            self.preview_pending = True
            self.preview_executor.cancel()
            return
        if not self.visible or not self.saved_run or not self.selected_candidate or self.state.source_error:
            return
        run, identity, serial = self.saved_run, self.selected_candidate, self.serial
        service = self.service
        overlay_site = self.selected_site if self.view.show_bright.isChecked() and not self.view.manual_active else None
        self.preview_token += 1
        def finished(result, error):
            if self.closed:
                return
            if serial != self.serial or not self.visible:
                self.preview_pending = False
                if self.visible and self.saved_run:
                    QTimer.singleShot(0, self.request_preview)
                return
            if not self.saved_run or run.analysis_id != self.saved_run.analysis_id or identity != self.selected_candidate:
                self.preview_pending = False
                QTimer.singleShot(0, self.request_preview)
                return
            if error:
                self.preview = None
                self.visible_sites = frozenset()
            else:
                self.preview, self.visible_sites = result
            if error:
                self.view.status.setText("Preview cancelled." if isinstance(error, AlignmentCancelled) else "Geometry only: "+str(error))
                if isinstance(error, AlignmentSourceError):
                    self.state = replace(self.state, currentness="source_unverifiable", source_error=str(error))
                    self.view.banner.setText("SOURCE UNVERIFIABLE · Saved automatic results retained.\n"+str(error))
            self.draw()
            if self.preview_pending:
                self.preview_pending = False
                QTimer.singleShot(0, self.request_preview)
        def render(cancel, update):
            preview = render_candidate(run, identity, cancel, overlay_site, service.store.resolve_source(run))
            geometry = next(c for c in run.manifest["candidates"] if c["candidate_id"] == identity)
            return preview, visible_footprints(preview, geometry, run.manifest["sites"])
        self.preview_executor.submit(self.preview_token, render, lambda _: None, finished)

    def draw(self):
        run = self.saved_run
        candidate = next((c for c in run.candidates if c.candidate_id == self.selected_candidate), None) if run else None
        if not self.view.manual_active or not run:
            self.view.canvas.draw_result(run, candidate, self.selected_site, self.preview,
                                        show_bright=self.view.show_bright.isChecked())
        if self.view.manual_active or not run:
            matrix = self.state.manual_matrix if self.state else None
            editable = self.visible_sites if self.preview and matrix and not self.state.source_error else frozenset()
            if matrix:
                self.view.manual_canvas.display(run, candidate, self.selected_site, self.preview, matrix, editable)
            else:
                self.view.manual_canvas.display(None, None, None, None, None, frozenset())
        if not run or not candidate:
            return
        site = next(s for s in run.manifest["sites"] if s["site_id"] == self.selected_site)
        measurement = next(m for m in candidate.measurements if m.site_id == self.selected_site)
        self.view.selection_status.setText(
            f"Candidate {candidate.candidate_number} · Site {site['number']} · "
            + self.measurement_status(run, candidate, measurement)
            + f" · expected radius {site['radius']:g} px")
        self.controls()

    def page_changed(self, index):
        if (self.view.manual_active and self.saved_run and self.state.manual_matrix
                and not self.view.manual_matrix.rowCount()):
            self.populate_manual_matrix()
            self.select_candidate(self.selected_candidate)
        else:
            self.draw()
        if (not self.view.manual_active and self.view.show_bright.isChecked() and self.selected_site
                and (not self.preview or len(self.preview) < 3 or self.preview[2][0] != self.selected_site)):
            self.request_preview()

    def populate_manual_matrix(self):
        table = self.view.manual_matrix
        matrix = self.state.manual_matrix
        table.blockSignals(True)
        try:
            table.setRowCount(len(matrix.candidates))
            table.setColumnCount(1 + len(matrix.sites))
            table.setHorizontalHeaderLabels(["Candidate", *(f"Site {number}" for _, number in matrix.sites)])
            for row, (cid, number) in enumerate(matrix.candidates):
                candidate = QTableWidgetItem(f"Candidate {number}")
                candidate.setData(Qt.ItemDataRole.UserRole, cid)
                table.setItem(row, 0, candidate)
                for column, (sid, _) in enumerate(matrix.sites, 1):
                    item = QTableWidgetItem(str(matrix.value(cid, sid)))
                    item.setData(Qt.ItemDataRole.UserRole, sid)
                    table.setItem(row, column, item)
            table.resizeColumnsToContents()
        finally:
            table.blockSignals(False)

    def clear_pending_edits(self):
        self.manual_clicks.clear()
        self.saving_presence = False

    def manual_click(self, site_id):
        if (self.closed or not self.visible or not self.view.manual_active or not self.saved_run
                or self.view.runs.currentData() != self.saved_run.analysis_id
                or not self.state.manual_matrix or self.state.source_error or self.preview is None
                or site_id not in self.visible_sites or (self.busy and not self.saving_presence)):
            return
        self.selected_site = site_id
        self.select_candidate(self.selected_candidate)
        self.manual_clicks.append((self.serial, self.saved_run.analysis_id, self.selected_candidate, site_id))
        if not self.saving_presence:
            self.save_next_click()

    def save_next_click(self):
        if not self.manual_clicks:
            self.saving_presence = False
            return
        serial, analysis_id, cid, sid = self.manual_clicks.popleft()
        run, service = self.saved_run, self.service
        if (serial != self.serial or not run or analysis_id != run.analysis_id
                or self.view.runs.currentData() != analysis_id
                or self.pending_run_id not in (None, analysis_id)):
            self.clear_pending_edits()
            return
        matrix = self.state.manual_matrix
        present = not matrix.value(cid, sid)
        self.saving_presence = True

        def saved(_):
            pair = {(cid, sid)}
            values = matrix.present | pair if present else matrix.present - pair
            self.state = replace(self.state, manual_matrix=replace(matrix, present=values))
            row = next(i for i, (identity, _) in enumerate(matrix.candidates) if identity == cid)
            col = next(i for i, (identity, _) in enumerate(matrix.sites, 1) if identity == sid)
            self.view.manual_matrix.item(row, col).setText(str(int(present)))
            if self.view.manual_active:
                self.draw()
            self.view.status.setText("Manual assessment saved.")
            self.save_next_click()

        def failed(error):
            self.clear_pending_edits()
            message = f"Manual assessment save failed: {error}"
            self.state = replace(self.state, manual_matrix=None)
            self.view.manual_matrix.setRowCount(0)
            self.view.manual_canvas.display(None, None, None, None, None, frozenset())
            def restored(matrix):
                self.state = replace(self.state, manual_matrix=matrix)
                self.populate_manual_matrix()
                self.select_candidate(self.selected_candidate)
                self.view.status.setText(message)
            self._work(lambda cancel, update: service.store.read_manual_matrix(run.image_id, analysis_id),
                       restored, message, failed=lambda err: self.view.status.setText(f"{message}. Reload failed: {err}"))

        started = self._work(lambda cancel, update: service.set_manual_presence(run, cid, sid, present, cancel=cancel),
                             saved, "Saving manual assessment…", failed=failed)
        if not started:
            self.clear_pending_edits()

    def export_manual(self):
        if not self.saved_run or self.busy:
            return
        service, run = self.service, self.saved_run
        destination, _ = QFileDialog.getSaveFileName(
            self.view, "Export manual assessments", "particle-manual-assessment.csv", "CSV (*.csv)")
        if not destination:
            return
        def targets(filename):
            return export_paths(filename, self.artifact_root, service.store.protected_export_paths(), manual=True)
        try:
            existing = targets(destination)[0].exists()
        except Exception as error:
            self.view.status.setText(str(error))
            return
        if existing and QMessageBox.question(self.view, "Replace manual CSV?", "Replace the selected CSV file?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        if service is not self.service or run is not self.saved_run:
            return
        def write(matrix, filename, replacement):
            return publish_export(targets(filename), (manual_csv(matrix),), replace_existing=replacement)
        self._work(lambda cancel, update: ExportManualParticleAssessment(service.store, write).handle(
            run.image_id, run.analysis_id, destination, replace_existing=existing),
            lambda _: self.view.status.setText("Exported manual assessments."), "Exporting manual assessments…")

    def export(self):
        if not self.saved_run or self.busy:
            return
        destination, _ = QFileDialog.getSaveFileName(self.view, "Export particle scores", "particle-analysis.csv", "CSV (*.csv)")
        if not destination:
            return
        try:
            paths = export_paths(destination, self.artifact_root, self.service.store.protected_export_paths())
        except ValueError as error:
            self.view.status.setText(str(error)); return
        replace_existing = any(p.exists() for p in paths)
        if replace_existing and QMessageBox.question(self.view, "Replace export files?", "Replace matrix, detailed CSV and JSON companions?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        acknowledge = False
        if self.state.currentness != 'current' or self.state.reference_error or self.state.source_error or self.saved_run.manifest.get('reference_outdated_at_run'):
            acknowledge = QMessageBox.question(self.view, "Export historical/unverifiable results?",
                "Export saved results and record their currentness warnings?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes
            if not acknowledge:
                return
        service, context, run = self.service, self.context, self.saved_run
        def write(saved, currentness, warnings, filename, replacement):
            targets = export_paths(filename, self.artifact_root, service.store.protected_export_paths())
            return publish_export(targets, export_payloads(saved, currentness, warnings), replace_existing=replacement)
        self._work(lambda cancel, update: ExportProteinAnalysis(service.store, write).handle(context[1], context[2],
            run.analysis_id, destination, replace_existing=replace_existing, acknowledge_outdated=acknowledge,
            expected_review_revision=run.review_revision),
            lambda _: self.view.status.setText("Exported scores, detailed CSV and metadata JSON."), "Exporting saved analysis…")

    def controls(self):
        self.view.set_busy(self.busy)
        ready = bool(self.context and self.context[2] and not self.busy and self.state
                     and self.state.source_info and not self.state.prerequisite_error and not self.state.source_error)
        self.view.run_button.setEnabled(ready)
        self.view.run_button.setToolTip("Run explicitly using accepted saved sites and saved alignments." if ready else
            "Wait for source inspection and save usable alignments, an accepted shape and binding sites. "
            "If the reference frame changed, reconcile Shape & Binding Sites first. See the message above or Help.")
        # Viewing/exporting a saved run never depends on new-run prerequisites or reviews.
        self.view.export.setEnabled(bool(self.saved_run and not self.busy))
        self.view.export_manual.setEnabled(bool(self.saved_run and self.state.manual_matrix and not self.busy))
        selected = bool(self.saved_run and self.selected_candidate and self.selected_site and not self.busy)
        self.view.show_bright.setEnabled(
            selected and not self.state.source_error and self.view.show_overlays.isChecked()
        )
        self.view.previous.setEnabled(selected)
        self.view.next.setEnabled(selected)

    def shutdown(self):
        if self.closed:
            return
        self.closed = True
        self.clear_pending_edits()
        self.pending_run_id = None
        self.serial += 1
        self.executor.shutdown(); self.preview_executor.shutdown()
        self.preview = None
