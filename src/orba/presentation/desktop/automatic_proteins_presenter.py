"""Explicit detection jobs and saved protein regions per candidate, independent of particle runs."""
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox, QTreeWidgetItem

from orba.application.alignment_ports import AlignmentCancelled
from orba.infrastructure import automatic_proteins


class AutomaticProteinsPresenter:
    def __init__(self, view, executor, artifact_root, select_candidate=lambda _: None, detections_changed=lambda: None):
        self.view, self.executor = view, executor
        self.artifact_root, self.locate_candidate = artifact_root, select_candidate
        self.detections_changed = detections_changed
        self.context = self.state = None
        self.selected_candidate = self.selected_protein = None
        self.visible = self.closed = self.busy = False
        self.stale = True
        self.serial = self.token = 0
        view.detect.clicked.connect(self.detect)
        view.export.clicked.connect(self.export)
        view.previous.clicked.connect(lambda: self.navigate(-1))
        view.next.clicked.connect(lambda: self.navigate(1))
        view.tree.currentItemChanged.connect(self.item_selected)
        view.canvas.clicked.connect(self.canvas_clicked)
        view.remove.clicked.connect(self.remove_protein)
        self.controls()

    @property
    def document(self):
        return self.state.document if self.state else None

    def set_context(self, path, image_id, result):
        context = (str(Path(path).resolve()), image_id, result.job.job_id) if path and image_id and result else None
        # Work in flight finishes first and then reloads, since its inputs may have changed.
        self.serial += 1
        self.stale = True
        if context != self.context:
            self.executor.cancel()
            self.context, self.state = context, None
            self.selected_candidate = self.selected_protein = None
            self.view.tree.clear()
            self.view.selection_status.setText("Select a candidate.")
            self.view.canvas.draw_candidate(None, None, (), None)
            self.view.status.setText("Select an image with a completed segmentation job.")
        if self.visible and not self.busy:
            self.refresh()
        self.controls()

    def activate(self):
        self.visible = True
        if self.stale:
            self.refresh()

    def deactivate(self):
        self.visible = False

    def refresh(self):
        if not self.context:
            return
        # The verified source of the same image is reused: tab returns never decode it again.
        (database, image_id, job_id), root = self.context, self.artifact_root
        source = self.state.source if self.state else None
        self._work(lambda cancel, update: automatic_proteins.load(database, root, image_id, job_id, cancel, source),
                   self.loaded, "Loading detected proteins…")

    @property
    def editable(self):
        return bool(self.document and self.state.current and not self.busy)

    def detect(self):
        if not self.context:
            return
        if self.document and self.document.get("edited_at") and QMessageBox.question(self.view, "Detect again?",
                "Detecting again replaces the proteins added or removed by hand on this image.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        (database, image_id, job_id), root, size = self.context, self.artifact_root, self.view.scan_size.value()
        self._work(lambda cancel, update: automatic_proteins.detect(database, root, image_id, job_id, size, cancel),
                   self.loaded, "Detecting proteins…")

    def _work(self, operation, done, message):
        if self.closed or self.busy or self.executor.is_active:
            return False
        self.token += 1
        token, serial = self.token, self.serial
        self.busy = True
        self.view.status.setText(message)
        self.controls()
        def finish(result, error):
            self.busy = False
            if not self.closed and serial == self.serial:
                if error:
                    self.view.status.setText("Cancelled; saved proteins retained."
                                             if isinstance(error, AlignmentCancelled) else str(error))
                else:
                    done(result)
            elif not self.closed and self.visible:
                self.refresh()
            self.controls()
        if not self.executor.submit(token, operation, lambda _: None, finish):
            self.busy = False
            self.view.status.setText("Could not start background work; saved proteins retained.")
            self.controls()
            return False
        return True

    def loaded(self, state):
        changed = self.document != state.document
        self.state, self.stale = state, False
        if state.document:
            self.view.scan_size.setValue(state.document["scan_size_nm"])
        self.populate_tree()
        ids = [identity for _, identity, _ in state.dnaos]
        self.select_candidate(self.selected_candidate if self.selected_candidate in ids else next(iter(ids), None),
                              self.selected_protein)
        self.show_status()
        if changed:
            self.detections_changed()

    def show_status(self):
        state = self.state
        if state.source_error:
            self.view.status.setText("Geometry only: "+state.source_error)
        elif state.document is None:
            self.view.status.setText("No proteins detected yet. Check the scan size and click Detect Proteins.")
        elif state.current:
            edited = ", edited by hand" if state.document.get("edited_at") else ""
            self.view.status.setText(f"Detected at {state.document['scan_size_nm']:g} nm scan size "
                                     f"({state.document['nm_per_px']:.3f} nm/px){edited}.")
        else:
            self.view.status.setText("Segmentation changed since detection. Detect again to update.")

    def proteins(self):
        return {d["candidate_id"]: d["proteins"] for d in self.document["dnaos"]} if self.document else {}

    def populate_tree(self):
        found = self.proteins()
        tree = self.view.tree
        tree.blockSignals(True)
        tree.clear()
        for number, identity, _ in self.state.dnaos:
            proteins = found.get(identity)
            parent = QTreeWidgetItem((f"Candidate {number}", "—" if proteins is None else str(len(proteins))))
            parent.setData(0, Qt.ItemDataRole.UserRole, (identity, None))
            for protein in proteins or ():
                x, y = protein["center"]
                child = QTreeWidgetItem((f"Protein {protein['number']}", "", f"{x:.1f}, {y:.1f}", str(protein["area_px"])))
                child.setData(0, Qt.ItemDataRole.UserRole, (identity, protein["number"]))
                parent.addChild(child)
            tree.addTopLevelItem(parent)
        tree.blockSignals(False)

    def item_selected(self, current, _previous):
        if current is None:
            return
        identity, protein = current.data(0, Qt.ItemDataRole.UserRole)
        # Locate first: the segmentation selection echoes back through select_candidate.
        self.locate_candidate(identity)
        self.select_candidate(identity, protein)

    def select_candidate(self, identity, protein=None):
        if not self.state or identity not in {i for _, i, _ in self.state.dnaos}:
            return
        tree = self.view.tree
        item = next(tree.topLevelItem(i) for i in range(tree.topLevelItemCount())
                    if tree.topLevelItem(i).data(0, Qt.ItemDataRole.UserRole)[0] == identity)
        child = next((item.child(i) for i in range(item.childCount())
                      if item.child(i).data(0, Qt.ItemDataRole.UserRole)[1] == protein), None)
        self.selected_candidate, self.selected_protein = identity, protein if child else None
        tree.blockSignals(True)
        tree.setCurrentItem(child or item)
        tree.blockSignals(False)
        self.draw()

    def navigate(self, delta):
        if self.state and self.selected_candidate:
            ids = [identity for _, identity, _ in self.state.dnaos]
            index = ids.index(self.selected_candidate)
            self.select_candidate(ids[max(0, min(len(ids)-1, index+delta))])
            self.locate_candidate(self.selected_candidate)

    def draw(self):
        number, contour = next((n, c) for n, i, c in self.state.dnaos if i == self.selected_candidate)
        proteins = self.proteins().get(self.selected_candidate)
        preview = automatic_proteins.candidate_preview(self.state, contour) if self.state.source else None
        self.view.canvas.draw_candidate(self.selected_candidate, contour, proteins or (), preview, self.selected_protein)
        if proteins is None:
            text = f"Candidate {number} · not detected"
        elif self.selected_protein is None:
            text = f"Candidate {number} · {len(proteins)} proteins"
        else:
            protein = next(p for p in proteins if p["number"] == self.selected_protein)
            x, y = protein["center"]
            text = (f"Candidate {number} · Protein {protein['number']} · center {x:.1f}, {y:.1f} px · "
                    f"{protein['area_px']} source pixels")
        self.view.selection_status.setText(text)
        self.controls()

    def canvas_clicked(self, point):
        if not self.state or self.selected_candidate is None:
            return
        if not self.view.add.isChecked():
            self.select_candidate(self.selected_candidate, self.view.canvas.protein_at(point))
        elif not self.view.canvas.inside_candidate(point):
            self.view.status.setText("Click inside the candidate outline to add a protein.")
        elif self.editable:
            proteins = self.proteins()[self.selected_candidate]
            added = automatic_proteins.manual_protein(point.x(), point.y(), self.document["nm_per_px"])
            self.save([*proteins, added], len(proteins)+1)

    def remove_protein(self):
        if self.editable and self.selected_protein is not None:
            self.save([p for p in self.proteins()[self.selected_candidate] if p["number"] != self.selected_protein])

    def save(self, proteins, selected=None):
        """Saves the selected candidate's edited proteins at once; renumbering follows the new order."""
        document = automatic_proteins.edited(self.document, self.selected_candidate, proteins)
        try:
            automatic_proteins.write_document(automatic_proteins.result_path(self.artifact_root, self.context[2]),
                                              document)
        except OSError as error:
            self.view.status.setText(f"Could not save: {error}")
            return
        self.state = replace(self.state, document=document)
        self.populate_tree()
        self.select_candidate(self.selected_candidate, selected)
        self.show_status()
        self.detections_changed()

    def export(self):
        if not self.document or self.busy:
            return
        name = Path(self.document["image"]["name"]).stem+"_proteins.json"
        destination, _ = QFileDialog.getSaveFileName(self.view, "Export detected proteins", name, "JSON (*.json)")
        if not destination:
            return
        try:
            automatic_proteins.write_document(destination, self.document)
        except OSError as error:
            self.view.status.setText(f"Could not export: {error}")
        else:
            self.view.status.setText(f"Exported {Path(destination).name}.")

    def controls(self):
        self.view.set_busy(self.busy)
        self.view.detect.setEnabled(bool(self.context and not self.busy))
        self.view.export.setEnabled(bool(self.document and not self.busy))
        selected = bool(self.state and self.selected_candidate and not self.busy)
        self.view.previous.setEnabled(selected)
        self.view.next.setEnabled(selected)
        self.view.add.setEnabled(bool(self.editable and self.selected_candidate))
        if not self.view.add.isEnabled():
            self.view.add.setChecked(False)
        self.view.remove.setEnabled(bool(self.editable and self.selected_protein is not None))

    def shutdown(self):
        if self.closed:
            return
        self.closed = True
        self.serial += 1
        self.executor.shutdown()
