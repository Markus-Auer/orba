"""One draft, explicit review, and queued publication for a shape reference."""
from __future__ import annotations

from dataclasses import replace
from collections import OrderedDict
from math import ceil, hypot
import os

from PySide6.QtCore import QEventLoop, QFileSystemWatcher, QTimer, Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QFileDialog, QInputDialog, QMessageBox, QTableWidgetItem,
)

from orba.application.alignment_ports import AlignmentCancelled
from orba.application.average_shape_ports import StaleShapeReferenceError
from orba.application.manage_average_shape import transform_sites
from orba.application.manage_binding_sites import position_site, resolve_site_position, resize_site, validate_sites
from orba.application.shape_reference_queries import fingerprint, reference_overlay_unavailable, source_manifest
from orba.domain.alignment import RigidTransform
from orba.domain.binding_sites import GridSettings, PointPosition
from orba.infrastructure.project_shape_reference import ProjectShapeReferenceService
from orba.infrastructure.shape_reference_export import export_paths, publish_reference, reference_document
from orba.presentation.desktop.shape_reference_rendering import render_png
from orba.presentation.desktop.shape_reference_preferences import QtShapeReferencePreferences
from orba.infrastructure.candidate_crops import _source_signature


class ShapeReferencePresenter:
    def __init__(self, view, executor, write_executor, artifact_root, select_candidate=lambda identity: None, *, preferences=None):
        self.view, self.executor, self.write_executor = view, executor, write_executor
        self.artifact_root = artifact_root
        self.locate_candidate = select_candidate
        self.reference_changed = lambda: None
        self.empty_message = "Select a registered image to inspect its shape reference."
        self.context = self.service = self.state = self.draft = self.preview = None
        self.visible = self.closed = self.busy = self.saving = False
        self.serial = self.token = 0
        self.selected = None
        self._radius_drag = None
        self.suggestion = None
        self.pending_reload = False
        self.last_save_ok = False
        self._save_loop = None
        self.historical = False
        self.selected_job = None
        self.external_change = False
        self._latest_state = None
        self.preferences = preferences if preferences is not None else QtShapeReferencePreferences()
        visible, opacity = self.preferences.load()
        view.overlay_visible.setChecked(visible)
        view.overlay_opacity.setValue(opacity)
        self._overlay_images = OrderedDict()
        self._overlay_attempts = set()
        self._overlay_revision = 0
        self._overlay_suspended = True
        self._watched_path = None
        self._watched_signature = None
        self.source_watcher = QFileSystemWatcher(view)
        self.source_watcher.fileChanged.connect(self.source_file_changed)
        self.source_watcher.directoryChanged.connect(self.source_directory_changed)
        view.overlay_visible.toggled.connect(self.overlay_appearance_changed)
        view.overlay_opacity.valueChanged.connect(self.overlay_appearance_changed)
        view.generate.clicked.connect(self.generate)
        view.recalculate_warning.clicked.connect(self.generate)
        view.rotate.clicked.connect(self.rotate)
        view.cancel.clicked.connect(executor.cancel)
        view.radius.valueChanged.connect(self.radius_changed)
        view.spacing.valueChanged.connect(self.grid_changed)
        view.grid_visible.toggled.connect(self.grid_changed)
        view.placement_mode_changed.connect(self.placement_changed)
        view.canvas.point_requested.connect(self.place)
        view.canvas.drag_requested.connect(self.preview_drag)
        view.canvas.radius_drag_started.connect(self.start_radius_drag)
        view.canvas.radius_requested.connect(self.drag_radius)
        view.canvas.radius_drag_finished.connect(self.finish_radius_drag)
        view.canvas.selection_changed.connect(self.select)
        view.canvas.delete_requested.connect(self.delete)
        view.canvas.scale_changed.connect(self.grid_note)
        view.table.itemSelectionChanged.connect(self.table_selected)
        view.edit_number.triggered.connect(self.renumber)
        view.edit_position.triggered.connect(self.edit_coordinates)
        view.delete.triggered.connect(self.delete)
        view.save.clicked.connect(self.save)
        view.discard.clicked.connect(self.discard)
        view.suggest.clicked.connect(self.use_suggestion)
        view.adopt.clicked.connect(self.adopt)
        view.export.clicked.connect(self.export)
        view.references.currentIndexChanged.connect(self.reference_selected)
        self.redraw()

    @property
    def dirty(self):
        return bool(self.preview or (self.state and self.draft != self.state.definition))

    @property
    def dirty_categories(self):
        if not self.state or not self.draft:
            return ()
        base = self.state.definition
        return tuple(label for label, changed in (
            ("contributor selections", self.draft.excluded_ids != base.excluded_ids),
            ("shape threshold", self.draft.threshold != base.threshold),
            ("grid settings", self.draft.grid != base.grid),
            ("binding sites", self.draft.sites != base.sites),
        ) if changed)

    @property
    def site_editable(self):
        return bool(self.draft and self.computation and not self.historical and not self.busy
                    and not self.saving and not self.closed)

    @property
    def computation(self):
        return self.preview or (self.state.computation if self.state else None)

    def set_context(self, path, image_id, result):
        self.empty_message = ("Select a registered image to inspect its shape reference." if image_id is None else
                              "This image has no completed segmentation result.")
        context = (str(path), image_id, result.job.job_id) if path is not None and result is not None else None
        if context == self.context:
            if not context:
                self.redraw()
            self.source_changed()
            return
        self.executor.cancel()
        self.serial += 1
        self._clear_overlay_cache()
        paths = self.source_watcher.files() + self.source_watcher.directories()
        if paths:
            self.source_watcher.removePaths(paths)
        self._watched_path = self._watched_signature = None
        self.context = context
        self.state = self.draft = self.preview = self.suggestion = None
        self._latest_state = None
        self.external_change = False
        self.selected = self.selected_job = None
        self.historical = False
        self.view.references.blockSignals(True)
        self.view.references.clear()
        self.view.references.blockSignals(False)
        self.service = ProjectShapeReferenceService(path, self.artifact_root) if context else None
        self.view.canvas._fit = True
        self.pending_reload = bool(context)
        self.redraw()
        if self.visible:
            QTimer.singleShot(0, self.refresh)

    def activate(self):
        self.visible = True
        self._overlay_attempts.clear()
        self.pending_reload = bool(self.context)
        self.update_overlay()
        self.refresh()

    def deactivate(self):
        self.visible = False

    def source_changed(self):
        self._overlay_revision += 1
        self._overlay_suspended = True
        self.pending_reload = bool(self.context)
        self.update_overlay()
        if self.visible:
            QTimer.singleShot(0, self.refresh)

    def _clear_overlay_cache(self):
        self._overlay_revision += 1
        self._overlay_suspended = True
        self._overlay_images.clear()
        self._overlay_attempts.clear()
        self.view.canvas.set_reference_overlay(None)

    def source_file_changed(self, path):
        if self.closed or not self.service:
            return
        self._clear_overlay_cache()
        self.service.invalidate_source()
        self.source_changed()

    def source_directory_changed(self, path):
        if self._watched_path:
            try:
                current = _source_signature(os.stat(self._watched_path))
            except OSError:
                current = None
            if current != self._watched_signature:
                self._watched_signature = current
                self.source_file_changed(self._watched_path)

    def _watch_source(self):
        path = self.state.snapshot.image.original_path
        try:
            signature = _source_signature(os.stat(path))
        except OSError:
            signature = None
        if path == self._watched_path and signature != self._watched_signature:
            self._clear_overlay_cache()
        self._watched_path, self._watched_signature = path, signature
        parent = os.path.dirname(os.path.abspath(path))
        if parent not in self.source_watcher.directories() and os.path.isdir(parent):
            self.source_watcher.addPath(parent)
        if signature is not None and path not in self.source_watcher.files():
            self.source_watcher.addPath(path)

    def overlay_appearance_changed(self, *_):
        self.preferences.save(self.view.overlay_visible.isChecked(), self.view.overlay_opacity.value())
        self.update_overlay()

    def update_overlay(self, *, prepare=False):
        """Appearance changes repaint only; native image work uses the existing worker."""
        view, computation = self.view, self.computation
        reason = ("Select an image with saved alignments." if not self.state else
                  "Checking reference image…" if self.pending_reload or self._overlay_suspended else
                  "Reference source image is unavailable or changed." if self.state.source_error else
                  reference_overlay_unavailable(self.state.snapshot, computation))
        identity = computation.shape.shape_id if computation else None
        cached = self._overlay_images.get(identity) if reason is None else None
        image = cached[0] if cached else None
        if cached:
            self._overlay_images.move_to_end(identity)
            reason = cached[1]
        retry_needed = image is None and identity in self._overlay_attempts and not self.busy
        view.canvas.set_reference_overlay(image)
        view.canvas.set_overlay_appearance(view.overlay_visible.isChecked(), view.overlay_opacity.value())
        view.overlay_percentage.setText(f"{view.overlay_opacity.value()}%")
        view.overlay_visible.setEnabled(image is not None)
        view.overlay_opacity.setEnabled(image is not None and view.overlay_visible.isChecked())
        view.overlay_note.setText(reason or ("Overlay preparation stopped; reopen this tab to retry." if retry_needed else
                                           "Preparing reference image…" if image is None else ""))
        view.overlay_note.setVisible(bool(view.overlay_note.text()))
        if (not prepare or reason is not None or cached is not None or identity in self._overlay_attempts
                or not self.visible or self.busy or self.saving or self.closed or self.executor.is_active):
            return
        service, snapshot = self.service, self.state.snapshot
        revision, serial = self._overlay_revision, self.serial
        self._overlay_attempts.clear()
        self._overlay_attempts.add(identity)

        def ready(result):
            if (serial != self.serial or revision != self._overlay_revision or self.pending_reload
                    or not self.computation or identity != self.computation.shape.shape_id):
                self._overlay_attempts.discard(identity)
                return
            buffer = result.image
            image = QImage(buffer.rgba, buffer.width, buffer.height, buffer.width*4,
                           QImage.Format.Format_RGBA8888).copy() if buffer else None
            self._overlay_images[identity] = (image, result.reason)
            self._overlay_attempts.discard(identity)
            while len(self._overlay_images) > 2:
                self._overlay_images.popitem(last=False)
            self.update_overlay()
            self._status()

        if not self._run(lambda cancel, update: service.overlay_preparer.prepare(snapshot, computation, cancel),
                         ready, "Preparing reference image overlay…"):
            self._overlay_attempts.discard(identity)

    def _run(self, operation, done, message):
        if self.closed or self.executor.is_active or self.saving:
            return False
        serial = self.serial
        self.token += 1
        self.busy = True
        self.view.status.setText(message)
        self.view.progress.setRange(0, 0)
        self.view.progress.show()
        self.update_controls()

        def updated(value):
            if serial == self.serial and not self.closed:
                _, count, total, text = value
                self.view.progress.setRange(0, max(1, total))
                self.view.progress.setValue(count)
                self.view.status.setText(text)

        def finished(result, error):
            self.busy = False
            self.view.progress.hide()
            if not self.closed and serial == self.serial:
                if isinstance(error, AlignmentCancelled):
                    self.view.status.setText("Shape operation cancelled; saved settings and accepted reference retained.")
                elif error:
                    self.view.error(error)
                else:
                    done(result)
            self.update_controls()
            if self.pending_reload and not self.closed:
                QTimer.singleShot(0, self.refresh)
            else:
                self.update_overlay(prepare=True)

        if not self.executor.submit(self.token, operation, updated, finished):
            self.busy = False
            self.view.progress.hide()
            self.update_controls()
            return False
        return True

    def refresh(self):
        if not self.context or not self.visible or self.executor.is_active or self.saving or self.closed:
            return
        self.pending_reload = False
        _, image_id, current_job = self.context
        job_id = self.selected_job or current_job
        service = self.service
        self._run(lambda cancel, update: (service.load_display(image_id, job_id), service.store.saved_references(image_id)),
                  self._loaded, "Loading saved shape reference…")

    def _loaded(self, result):
        state, references = result
        preserve = self.dirty
        self.external_change = bool(preserve and self.draft.revision != state.definition.revision)
        if self.external_change:
            self.last_save_ok = False
        self._latest_state = state
        if self.external_change:
            # Keep the edit base and its geometry. A refresh must never grant a stale draft
            # the revision belonging to another writer's saved map.
            state = replace(state, definition=self.state.definition, computation=self.state.computation)
        self.state = state
        self._watch_source()
        self._overlay_suspended = False
        if not preserve:
            self.draft = state.definition
        self.view.references.blockSignals(True)
        self.view.references.clear()
        self.view.references.addItem("Current alignment collection", self.context[2])
        for job, timestamp in references:
            if job != self.context[2]:
                self.view.references.addItem(f"Saved reference {timestamp[:19]} · {job[:8]}", job)
        index = self.view.references.findData(state.definition.job_id)
        self.view.references.setCurrentIndex(max(0, index))
        self.view.references.blockSignals(False)
        self.redraw()
        self._status()

    def _update_warning(self):
        view = self.view
        if not self.state:
            view.warning.hide()
            return
        accepted = self.state.computation
        current = source_manifest(self.state.snapshot, self.state.definition)
        outdated = bool(accepted and accepted.shape.geometry_fingerprint != fingerprint(current["geometry"]))
        messages = []
        if outdated:
            old, new = accepted.shape.manifest["geometry"], current["geometry"]
            if old["excluded_ids"] != new["excluded_ids"]:
                reason = "Saved contributor selections changed."
            elif old["parameters"] != new["parameters"]:
                reason = "Average-shape generation settings changed."
            else:
                reason = "Source alignments or contributing candidates changed."
            messages.append("Average shape is outdated\n" + reason + " Saved shape and binding sites are preserved.")
        if self.state.source_error:
            messages.append("Source unavailable or changed\n" + self.state.source_error)
        if self.state.artifact_error:
            messages.append("Saved shape unavailable\n" + self.state.artifact_error)
        view.warning_text.setText("\n".join(messages))
        view.warning.setAccessibleName("\n".join(messages))
        view.warning.setVisible(bool(messages))
        view.recalculate_warning.setVisible(outdated and not self.historical)

    def _status(self):
        self._update_warning()
        if not self.state:
            self.view.status.setText(self.empty_message)
            return
        outdated = bool(self.computation and self.computation.shape.geometry_fingerprint != fingerprint(
            source_manifest(self.state.snapshot, self.draft)["geometry"]))
        text = ("Saved map changed in another operation; draft retained. Discard/reload before saving." if self.external_change else
                "Preview inputs changed; discard this preview and recalculate." if self.preview and outdated else
                "Replacement preview — accepted reference is preserved." if self.preview else
                "Historical saved reference." if self.historical else
                "Unsaved changes to " + ", ".join(self.dirty_categories) + "." if self.dirty else
                "Saved reference is outdated; review and recalculate." if self.state.outdated else
                "Average shape ready." if self.computation else "Generate an average shape from saved alignments.")
        if self.state.cleanup_warnings:
            text += " " + " ".join(self.state.cleanup_warnings)
        if self.suggestion:
            text += " Optional frame-transformed positions are shown in purple."
        self.view.status.setText(text)

    def reference_selected(self, index):
        if not self.context or index < 0:
            return
        job = self.view.references.itemData(index)
        if job == (self.selected_job or self.context[2]):
            return
        if not self.guard():
            self.view.references.blockSignals(True)
            self.view.references.setCurrentIndex(self.view.references.findData(self.selected_job or self.context[2]))
            self.view.references.blockSignals(False)
            return
        self.selected_job = job
        self.historical = job != self.context[2]
        self.state = self.draft = self.preview = None
        self.selected = None
        self.serial += 1
        self._clear_overlay_cache()
        self._overlay_suspended = False
        self.view.canvas._fit = True
        self.redraw()
        self.refresh()

    def generate(self):
        if not self.state or self.busy or self.saving or self.historical or self.preview or self.closed:
            return
        if self.external_change:
            self.view.error("Saved map changed; retain or discard/reload your draft before recalculating.")
            return
        if self.dirty:
            serial, draft = self.serial, self.draft
            self.view.change_summary = ", ".join(self.dirty_categories) or "reference settings"
            if not self.view.recalculate_choice(self.state.definition.shape_id is None):
                return
            if serial != self.serial or draft != self.draft or self.busy or self.saving:
                self.view.error("Reference changed while confirming; review the draft and retry.")
                return
            self._save(after_save=self._generate_saved)
            return
        self._generate_saved()

    def _generate_saved(self):
        if not self.state or self.closed or self.dirty:
            return
        service, image_id, definition = self.service, self.context[1], self.draft

        def done(computation):
            self.preview = computation
            self.draft = replace(self.draft, shape_id=computation.shape.shape_id)
            self.suggestion = service.suggestion(self.state, computation)
            if self.state.definition.shape_id is None:
                spacing = max(1, ceil(max(computation.shape.diagnostics["consensus_extent"])/10))
                self.draft = replace(self.draft, grid=replace(self.draft.grid, spacing=spacing))
                self._save(computation=computation)
            else:
                self.redraw()
                self._status()

        self._run(lambda cancel, update: service.generate(image_id, definition, cancel,
            lambda count, total, text: update(("progress", count, total, text))), done,
            "Generating average shape from saved contributor settings…")

    def placement_changed(self, mode):
        self.view.canvas.cancel_drag()
        self.grid_note()
        self.update_controls()

    def grid_changed(self, *_):
        if self.draft and not self.historical and not self.busy and not self.saving:
            self.draft = replace(self.draft, grid=GridSettings(self.view.spacing.value(), self.view.grid_visible.isChecked()))
            self.redraw()
            self._status()

    def grid_note(self):
        hidden = self.draft and self.draft.grid.visible and self.draft.grid.spacing * self.view.canvas.transform().m11() < 3
        snapping = self.view.placement_mode() == "grid"
        self.view.grid_note.setText(("Zoom in to see grid. " if hidden else "")
            + ("Click a grid cell to place a site at its center." if snapping else "Click inside the shape to place a site freely."))

    def select(self, site_id):
        self.selected = site_id if self.draft and any(s.site_id == site_id for s in self.draft.sites) else None
        self.view.canvas.select(self.selected)
        self.view.table.blockSignals(True)
        self.view.table.clearSelection()
        for row in range(self.view.table.rowCount()):
            if self.view.table.item(row, 0).data(Qt.ItemDataRole.UserRole) == site_id:
                self.view.table.selectRow(row)
        self.view.table.blockSignals(False)
        self.update_controls()

    def table_selected(self):
        row = self.view.table.currentRow()
        self.select(self.view.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
                    if row >= 0 and self.view.table.selectedItems() else None)

    def place(self, x, y, site_id=None):
        if not self.site_editable:
            return
        try:
            self.draft = position_site(self.draft, self.computation.raster, PointPosition(x, y),
                                       self.view.placement_mode(), site_id)
            self.selected = site_id or self.draft.sites[-1].site_id
            self.redraw()
            self._status()
        except ValueError as error:
            self.view.error(error)

    def delete(self):
        if self.site_editable and self.selected:
            self.draft = replace(self.draft, sites=tuple(s for s in self.draft.sites if s.site_id != self.selected))
            self.selected = None
            self.redraw()
            self._status()

    def preview_drag(self, x, y, site_id):
        if not self.site_editable:
            self.view.canvas.cancel_drag()
            return
        site = next((s for s in self.draft.sites if s.site_id == site_id), None)
        if not site:
            return
        point = PointPosition(x, y)
        grid = self.draft.grid.spacing if self.view.placement_mode() == "grid" else None
        destination = self.draft.grid.cell_center(point)[0] if grid else point
        try:
            destination, _ = resolve_site_position(self.draft, self.computation.raster, point,
                                                   "grid" if grid else "free", site_id)
            valid, reason = True, ""
        except ValueError as error:
            valid, reason = False, str(error)
        self.view.canvas.set_drag_preview(site.position, destination, valid, grid, reason)

    def renumber(self):
        if not self.site_editable:
            return
        serial, draft = self.serial, self.draft
        site = next((s for s in self.draft.sites if s.site_id == self.selected), None) if self.draft else None
        if not site:
            return
        number, ok = QInputDialog.getInt(self.view, "Site number", "Number", site.number, 1, 2_147_483_647)
        if not ok or serial != self.serial or draft != self.draft or not self.site_editable:
            return
        swap = False
        if any(s.number == number and s.site_id != site.site_id for s in self.draft.sites):
            swap = QMessageBox.question(self.view, "Swap numbers?", f"Swap site {site.number} with site {number}?") == QMessageBox.StandardButton.Yes
            if not swap:
                return
        if serial != self.serial or draft != self.draft or not self.site_editable:
            return
        self.draft = self.draft.renumber(site.site_id, number, swap=swap)
        self.redraw()
        self._status()

    def edit_coordinates(self):
        if not self.site_editable:
            return
        serial, draft = self.serial, self.draft
        site = next((s for s in self.draft.sites if s.site_id == self.selected), None) if self.draft else None
        if not site:
            return
        text, ok = QInputDialog.getText(self.view, "Site coordinates", "X, Y in source pixels (active placement mode applies)",
                                      text=f"{site.position.x}, {site.position.y}")
        if ok and serial == self.serial and draft == self.draft and self.site_editable:
            try:
                x, y = (float(value.strip()) for value in text.split(","))
                self.place(x, y, site.site_id)
            except ValueError:
                self.view.error("Enter two finite coordinates separated by a comma")

    def redraw(self, *_):
        view, computation = self.view, self.computation
        if self.draft:
            view.spacing.blockSignals(True)
            view.spacing.setMaximum(8192)
            view.spacing.setValue(self.draft.grid.spacing)
            view.spacing.blockSignals(False)
            view.grid_visible.blockSignals(True)
            view.grid_visible.setChecked(self.draft.grid.visible)
            view.grid_visible.blockSignals(False)
        ghosts = transform_sites(self.draft, self.suggestion[0], kind="reference-transform", bridge_id=self.suggestion[1]).sites if self.suggestion and self.preview else ()
        previous = self.state.computation.raster if self.preview and self.state and self.state.computation else None
        view.canvas.display(computation.raster if computation else None, self.draft,
                            occupancy=False, ghosts=ghosts, previous=previous, empty_message=self.empty_message
                            if not self.context else "Generate an average shape from saved alignments.")
        view.table.blockSignals(True)
        view.table.setRowCount(len(self.draft.sites) if self.draft else 0)
        for row, site in enumerate(self.draft.sites if self.draft else ()):
            valid = computation and computation.raster.contains(site.position)
            for column, value in enumerate((str(site.number), f"{site.position.x:.3f}", f"{site.position.y:.3f}",
                                             site.positioning["mode"], "Inside" if valid else "Outside — review", f"{site.radius:.2f}")):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, site.site_id)
                view.table.setItem(row, column, item)
        view.table.blockSignals(False)
        self.select(self.selected)
        self.grid_note()
        self.update_controls()
        self._status()

        self.update_overlay(prepare=True)

    def radius_changed(self, radius):
        if not self.site_editable or not self.selected:
            return
        if next(s for s in self.draft.sites if s.site_id == self.selected).radius == radius:
            return
        try:
            self.draft = resize_site(self.draft, self.computation.raster, self.selected, radius)
        except ValueError as error:
            self.view.error(error)
            return
        self._update_radius_preview()

    def start_radius_drag(self, site_id):
        if self.site_editable and site_id == self.selected:
            self._radius_drag = (self.serial, self.draft, self.draft)
        else:
            self.view.canvas.cancel_drag()

    def drag_radius(self, radius, site_id):
        if not self._radius_drag or not self.site_editable or site_id != self.selected:
            self.view.canvas.cancel_drag()
            return
        serial, before, current = self._radius_drag
        if serial != self.serial or self.draft is not current:
            self.view.canvas.cancel_drag()
            return
        self.radius_changed(radius)
        self._radius_drag = (serial, before, self.draft)

    def finish_radius_drag(self, accepted):
        drag, self._radius_drag = self._radius_drag, None
        if drag:
            serial, before, current = drag
            unchanged = tuple(s.radius for s in current.sites) == tuple(s.radius for s in before.sites)
            if serial == self.serial and self.draft is current and (not accepted or unchanged):
                self.draft = before
                self._update_radius_preview()

    def _update_radius_preview(self):
        self.view.canvas.update_definition(self.draft)
        for row, site in enumerate(self.draft.sites):
            self.view.table.item(row, 5).setText(f"{site.radius:.2f}")
        self.update_controls()
        self._status()

    def frame_changed(self):
        if not self.preview or not self.state.computation:
            return False
        old = self.state.computation.shape.manifest["provenance"]["collection"]
        new = self.preview.shape.manifest["provenance"]["collection"]
        return bool(old and new and (any(old["reference"][key] != new["reference"][key]
                                        for key in ("candidate_id", "center", "angle"))
                                    or old["reference"].get("reflected", False) != new["reference"].get("reflected", False)))

    def update_controls(self, *_):
        view = self.view
        idle = not self.busy and not self.saving and not self.closed
        editable = idle and self.draft is not None and not self.historical
        comp = self.computation
        site = next((s for s in self.draft.sites if s.site_id == self.selected), None) if self.draft else None
        view.radius.blockSignals(True)
        if site and comp:
            limit = hypot(comp.raster.width, comp.raster.height)
            # Preserve invalid preview values for explicit review, never clamp the draft.
            view.radius.setMaximum(max(limit, site.radius))
            view.radius.setValue(site.radius)
            view.site_size_label.setText(f"Site {site.number} · X {site.position.x:.3f}, Y {site.position.y:.3f}")
        else:
            view.site_size_label.setText("Select a site to edit its expected size.")
        view.radius.setEnabled(self.site_editable and site is not None)
        view.radius.blockSignals(False)
        view.change_summary = ", ".join(self.dirty_categories) or "reference changes"
        view.preview_pending = self.preview is not None
        view.generate.setText("Recalculate Average Shape" if self.state and self.state.definition.shape_id else "Generate Average Shape")
        view.generate.setEnabled(editable and not self.preview and not self.state.source_error and not self.state.artifact_error)
        view.recalculate_warning.setEnabled(view.generate.isEnabled())
        view.cancel.setEnabled(self.busy)
        for widget in (view.spacing, view.finer, view.coarser, view.grid_visible, view.snap_to_grid, view.free_placement):
            widget.setEnabled(editable and comp is not None)
        view.canvas.editable = self.site_editable
        for action in view.site_actions:
            action.setEnabled(self.site_editable and bool(self.selected))
        view.save.setVisible(self.preview is None)
        view.save.setEnabled(editable and self.dirty and self.preview is None and not self.external_change and not self.state.artifact_error)
        view.discard.setText("Discard Preview" if self.preview else "Discard Changes")
        view.discard.setEnabled(idle and self.dirty)
        view.export.setEnabled(idle and comp is not None and self.preview is None and not self.dirty)
        view.references.setEnabled(idle and self.state is not None)
        view.suggest.setVisible(bool(self.preview and self.suggestion))
        view.suggest.setEnabled(editable)
        view.adopt.setVisible(self.preview is not None)
        view.preview_note.setVisible(self.preview is not None)
        valid, validation = False, ""
        if self.preview:
            outside = sum(not self.preview.raster.contains(s.position) for s in self.draft.sites)
            validation = (f"{outside} site(s) outside the updated shape. Move or explicitly delete them before applying."
                          if outside else "All site positions are inside the updated shape.")
            if self.frame_changed() and self.draft.sites:
                validation += " Alignment frame changed; review the displayed positions. Suggested positions are optional."
            try:
                validate_sites(self.draft, self.preview.raster)
                valid = True
            except ValueError as error:
                validation += " " + str(error)
        view.preview_note.setText(validation)
        preview_current = bool(self.preview and self.state and self.preview.shape.geometry_fingerprint == fingerprint(
            source_manifest(self.state.snapshot, self.draft)["geometry"]))
        view.adopt.setEnabled(editable and valid and preview_current and not self.external_change)
        rotation = self.service.rotation(self.state) if self.state and comp and not self.preview else None
        view.rotate.setVisible(rotation is not None)
        view.rotate.setEnabled(editable and rotation is not None and not self.dirty and not self.state.source_error)
        self.update_overlay()

    def discard(self):
        if self.busy or self.saving:
            return
        if self.external_change and self._latest_state:
            self.state = self._latest_state
            self.external_change = False
        if self.state:
            self.draft = self.state.definition
        self.preview = self.suggestion = None
        self.redraw()
        self._status()

    def save(self):
        if self.preview or self.busy or self.historical or self.external_change:
            return False
        return self._save()

    def adopt(self):
        if not self.preview or not self.view.adopt.isEnabled():
            return False
        serial, draft = self.serial, self.draft
        if self.frame_changed() and self.draft.sites and not self.view.confirm_frame_sites():
            return False
        if serial != self.serial or draft != self.draft or not self.view.adopt.isEnabled():
            return False
        self.draft = replace(self.draft, review=dict(self.draft.review, reviewed=True,
            previous_shape_id=self.state.definition.shape_id))
        return self._save(computation=self.preview)

    def _save(self, *, computation=None, after_save=None):
        if self.saving or not self.state or self.closed or self.historical or self.external_change:
            return False
        try:
            if self.computation:
                validate_sites(self.draft, self.computation.raster)
        except ValueError as error:
            self.view.error(error)
            return False
        self.saving = True
        self.last_save_ok = False
        self.token += 1
        service, definition, image_id = self.service, self.draft, self.context[1]
        revision = self.draft.revision
        serial = self.serial
        self.view.status.setText("Saving reference…")
        self.update_controls()

        def success(token, state):
            self.saving = False
            self.last_save_ok = True
            if not self.closed and serial == self.serial:
                self.state, self.draft = state, state.definition
                self._watch_source()
                self._overlay_suspended = False
                self.reference_changed()
                self.external_change = False
                self._latest_state = state
                self.preview = self.suggestion = None
                self.redraw()
                self._status()
            if self._save_loop:
                self._save_loop.quit()
            if after_save and not self.closed and serial == self.serial:
                after_save()
            if self.pending_reload:
                QTimer.singleShot(0, self.refresh)

        def failure(token, error):
            self.saving = False
            self.last_save_ok = False
            if not self.closed and serial == self.serial:
                self.view.error(f"Save could not be acknowledged; draft retained: {error}")
                self.update_controls()
                if isinstance(error, StaleShapeReferenceError):
                    self.pending_reload = True
                    QTimer.singleShot(0, self.refresh)
            if self._save_loop:
                self._save_loop.quit()

        if not self.write_executor.submit(token=self.token,
            operation=lambda: service.save(image_id, definition, expected_revision=revision, computation=computation),
            on_success=success, on_failure=failure):
            failure(self.token, RuntimeError("Save worker is unavailable"))
            return False
        return True

    def guard(self):
        if self.closed:
            return True
        if self.saving:
            self.view.error("Wait for the reference save to finish before changing context.")
            return False
        if not self.dirty:
            return True
        if self.busy:
            self.view.error("Wait for the reference operation to finish before changing context.")
            return False
        serial, draft = self.serial, self.draft
        choice = self.view.save_choice()
        if serial != self.serial or draft != self.draft or self.closed:
            return False
        if choice == QMessageBox.StandardButton.Cancel:
            return False
        if choice == QMessageBox.StandardButton.Discard:
            self.discard()
            return True
        self._save_loop = QEventLoop()
        started = self.adopt() if self.preview else self.save()
        if started and self.saving:
            self._save_loop.exec()
        self._save_loop = None
        return started and self.last_save_ok

    def use_suggestion(self):
        if self.preview and self.suggestion and self.site_editable:
            self.draft = transform_sites(self.draft, self.suggestion[0], kind="reference-transform", bridge_id=self.suggestion[1])
            self.suggestion = None
            self.redraw()
            self._status()

    def rotate(self):
        if not self.state or self.dirty:
            return
        turns = self.service.rotation(self.state)
        if turns is None or QMessageBox.question(self.view, "Transform reference?",
                "Apply the collection rotation to the saved shape, grid and every site? IDs and numbers are preserved.") != QMessageBox.StandardButton.Yes:
            return
        service, state, definition = self.service, self.state, self.draft
        def ready(computation):
            self.preview = computation
            self.draft = transform_sites(definition, RigidTransform(turns*90), kind="exact-collection-rotation", quarter_turns=turns)
            self.draft = replace(self.draft, shape_id=computation.shape.shape_id, review=dict(self.draft.review, reviewed=True))
            self._save(computation=computation)
        self._run(lambda cancel, update: service.rotate(state, turns), ready, "Transforming reference frame…")

    def export(self):
        if not self.state or self.dirty or not self.computation:
            return
        service, image_id, job_id = self.service, self.context[1], self.draft.job_id

        def ready(result):
            state, protected_paths = result
            if state.definition.revision != self.draft.revision:
                self.view.error("Reference changed; reload before exporting")
                return
            if state.artifact_error:
                self.view.error(state.artifact_error)
                return
            self.state = state
            warning = state.outdated or state.source_error
            if warning and QMessageBox.question(self.view, "Export saved reference?",
                    "This saved reference is outdated or its source is unavailable/changed. Export it with that status recorded in JSON?") != QMessageBox.StandardButton.Yes:
                return
            filename, _ = QFileDialog.getSaveFileName(self.view, "Export reference PNG and JSON", "reference.png", "PNG (*.png)",
                                                     options=QFileDialog.Option.DontConfirmOverwrite)
            if not filename:
                return
            try:
                paths = export_paths(filename, self.artifact_root, protected_paths)
            except ValueError as error:
                self.view.error(error)
                return
            overwrite = any(p.exists() for p in paths)
            if overwrite and QMessageBox.question(self.view, "Replace export files?", "Replace the existing PNG/JSON export files?") != QMessageBox.StandardButton.Yes:
                return
            include_grid = self.view.export_options()
            if include_grid is None:
                return
            definition, computation, protected = self.draft, self.computation, protected_paths

            def write(cancel, update):
                png, transform = render_png(computation, definition, include_grid)
                document = reference_document(computation, definition, state.manifest, state.outdated, transform, png)
                document["source_warning"] = state.source_error
                cancel.check()
                return publish_reference(filename, png, document, artifact_root=self.artifact_root,
                                         protected=protected, replace_existing=overwrite)
            QTimer.singleShot(0, lambda: self._run(write, lambda paths: self.view.status.setText(f"Exported {paths[0].name} and {paths[1].name}"), "Exporting reference…"))

        self._run(lambda cancel, update: (service.load(image_id, job_id), service.store.protected_export_paths()),
                  ready, "Checking saved reference before export…")

    def shutdown(self):
        self.closed = True
        self.executor.shutdown()
        self.write_executor.shutdown()
