"""Presentation orchestration; composition supplies all project/image adapters."""
from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QPainter, QPixmap, QTransform

from orba.application.alignment_ports import AlignmentCancelled, AlignmentSourceError, AlignmentRecipeError
from orba.domain.alignment import RigidTransform
from orba.application.manage_alignment import reference_orientation_delta
from orba.presentation.desktop.alignment_view import pixmap
from orba.presentation.desktop.view_models import map_segmentation_result


class AlignmentPresenter:
    def __init__(self, view, executor, write_executor, service_factory, select_candidate):
        self.view, self.executor, self.write_executor = view, executor, write_executor
        self.service_factory, self.browse_select = service_factory, select_candidate
        self.context = None
        self.serial = 0
        self.service = self.snapshot = None
        self.service_key = None
        self.items = ()
        self.visible = False
        self.pending_load = False
        self.automatic_load = True
        self.pending_run = None
        self.pending_images = set()
        self.auto_attempted = None
        self.closed = False
        self._original = None
        self._base = None
        self._task_counter = 0
        self._save_counter = 0
        self.render_failed = False
        self.automatic_paused = False
        self.save_error = None
        self.reference_changed = lambda: None
        view.rerun_requested.connect(self.rerun)
        view.reference_requested.connect(self.set_reference)
        view.reference_navigation_requested.connect(self.go_to_reference)
        view.frame_rotation_requested.connect(self.rotate_frame)
        view.correction_requested.connect(self.correct)
        view.mirror_requested.connect(self.mirror)
        view.selection_requested.connect(self.browse_select)
        view.cancel_requested.connect(self.cancel)
        view.model.thumbnail_needed.connect(self.need_image)

    def set_context(self, path, image_id, result, *, automatic=True):
        context = None if path is None or result is None else (
            str(path), image_id, result.job.job_id,
            tuple(sorted((c.candidate_id, c.contour_points) for c in result.candidates)))
        self.automatic_load = automatic
        if not automatic:
            self.pending_run = None
        if context == self.context:
            if context is not None and not self.executor.is_active:
                self.pending_load = True
                self._pump()
            return
        reuse_service = context is not None and context[:3] == self.service_key
        self.executor.cancel()
        self.context = context
        self.serial += 1
        self.snapshot = None
        self.pending_run = None
        self.pending_images.clear()
        self.auto_attempted = None
        self._original = None
        self._base = None
        self.view.source_ready = False
        self.render_failed = False
        self.automatic_paused = False
        self.save_error = None
        if context is not None and not reuse_service:
            self.view.model.clear_images()
        self.items = map_segmentation_result(result).candidates if result is not None else ()
        self.view.show_collection(self.items, None)
        if context:
            if not reuse_service:
                self.service = self.service_factory(path)
                self.service_key = context[:3]
            self.pending_load = True
        else:
            self.pending_load = False
            self.view.status.setText("Select an image with a completed segmentation result.")
        # A normal refresh briefly clears selection before reselecting the same
        # image synchronously. Coalesce that notification without decoding again.
        QTimer.singleShot(0, self._pump)

    def activate(self):
        self.visible = True
        if self.snapshot is None and self.context:
            self.pending_load = True
        self._pump()

    def deactivate(self):
        self.visible = False

    def candidates_changing(self):
        self.executor.cancel()
        self.serial += 1
        self.pending_run = None
        self.pending_images.clear()

    def select_candidate(self, candidate_id):
        self.view.select_candidate(candidate_id)
        self._restore_original()
        if candidate_id and self.snapshot and self.snapshot.collection:
            self.pending_images.add(candidate_id)
            QTimer.singleShot(0, self._pump)

    def need_image(self, candidate_id):
        if self.render_failed:
            return
        self.pending_images.add(candidate_id)
        QTimer.singleShot(0, self._pump)

    def _restore_original(self):
        if self._original and self._original[0] == self.view.selected_id:
            self.view.original_preview.setPixmap(self._original[1])

    def _loaded(self, snapshot, *, automatic=True):
        self.snapshot = snapshot
        selected = self.view.selected_id
        self.view.show_collection(self.items, snapshot.collection)
        self.view.select_candidate(selected)
        self._restore_original()
        saved = {a.candidate_id for a in snapshot.collection.alignments} if snapshot.collection else set()
        # Render the first visible-size batch before beginning expensive missing work.
        self.pending_images.update(i.candidate_id for i in self.items[:40] if i.candidate_id in saved)
        if selected in saved:
            self.pending_images.add(selected)
        missing = any(c.candidate_id not in saved for c in snapshot.candidates)
        attempt = (self.serial, snapshot.fingerprint)
        if automatic and missing and not self.automatic_paused and self.auto_attempted != attempt:
            self.auto_attempted = attempt
            self.pending_run = {"mode": "missing"}
        if not snapshot.candidates:
            self.view.status.setText("The completed segmentation result contains no candidates.")
        elif missing and self.automatic_paused:
            self.view.status.setText("Automatic alignment paused. Use Recalculate All Alignments to continue.")
        elif missing and not automatic:
            self.view.status.setText("Some alignments are missing. Use Recalculate All Alignments to continue.")

    def _start(self, operation, done, message):
        self._task_counter += 1
        serial = self.serial
        self.view.busy = True
        self.view.status.setText(message)
        self.view.progress.setRange(0, 0)
        self.view.progress.show()
        self.view.update_controls()

        def update(value):
            if not self.closed and serial == self.serial:
                self._updated(value)

        def finished(result, error):
            if self.closed:
                return
            self.view.busy = False
            self.view.progress.hide()
            if serial == self.serial:
                if error:
                    self.render_failed = not isinstance(error, AlignmentRecipeError)
                    self.pending_run = None
                    self.pending_images.clear()
                    self.view.status.setText(str(error))
                    if isinstance(error, AlignmentSourceError):
                        self.view.source_ready = False
                        self.view.model.clear_images()
                        self.view.original_preview.clear()
                        self.view.aligned_preview.clear()
                else:
                    done(result)
            self.view.update_controls()
            QTimer.singleShot(0, self._pump)

        if not self.executor.submit(self._task_counter, operation, update, finished):
            self.view.busy = False
            self.view.progress.hide()
            self.view.status.setText("Alignment work could not be started.")
            self.view.update_controls()

    def _updated(self, value):
        if value[0] == "progress":
            _, done, total, text = value
            self.view.progress.setRange(0, max(total, 1))
            self.view.progress.setValue(done)
            self.view.status.setText(text)
        elif value[0] == "base":
            _, candidate_id, revision, canvas, buffer = value
            row = self.view.model.alignments.get(candidate_id)
            if row and row.revision == revision and candidate_id == self.view.selected_id:
                self._base = (candidate_id, canvas, pixmap(buffer))
        elif value[0] == "image":
            _, candidate_id, revision, image, original = value
            row = self.view.model.alignments.get(candidate_id)
            if row is None or row.revision != revision:
                return
            rendered = pixmap(image)
            self.pending_images.discard(candidate_id)
            self.view.model.set_image(candidate_id, rendered)
            self.view.source_ready = True
            if candidate_id == self.view.selected_id:
                self.view.aligned_preview.setPixmap(rendered)
                if original:
                    self._original = (candidate_id, pixmap(original))
                    self._restore_original()
            self.view.update_controls()

    def _pump(self):
        if self.closed or self.executor.is_active:
            return
        if self.context is None:
            self.service = None
            self.service_key = None
            self.view.model.clear_images()
            return
        if not self.visible:
            return
        service = self.service
        _, image_id, job_id, _ = self.context
        if self.pending_load:
            self.pending_load = False
            automatic = self.automatic_load
            self._start(lambda cancel, update: service.load(image_id, job_id),
                        lambda snapshot: self._loaded(snapshot, automatic=automatic), "Loading saved alignments…")
            return
        if self.pending_images and self.snapshot and self.snapshot.collection:
            snapshot, ids = self.snapshot, tuple(self.pending_images)
            self.pending_images.clear()
            selected = self.view.selected_id
            self._start(lambda cancel, update: service.render(snapshot, ids, cancel, update, selected_id=selected),
                        self._rendered, "Preparing aligned previews…")
            return
        if self.pending_run:
            options, self.pending_run = self.pending_run, None
            self._start(lambda cancel, update: service.run(image_id, job_id, cancel=cancel,
                        progress=lambda done, total, text: update(("progress", done, total, text)), **options),
                        self._computed, "Aligning DNAOs locally…")

    def _computed(self, snapshot):
        self._loaded(snapshot, automatic=False)
        self.reference_changed()
        self.view.status.setText("Alignments saved.")

    def _rendered(self, result):
        self.view.status.setText(self.save_error or "Alignments ready.")

    def rerun(self, mode):
        if self.context is None or self.executor.is_active or self.view.saving:
            return
        options = {"mode": mode, "candidate_id": self.view.selected_id}
        collection = self.snapshot.collection if self.snapshot else None
        if mode == "all" and reference_orientation_delta(collection) is not None:
            serial = self.serial
            reference = next(a for a in collection.alignments if a.candidate_id == collection.reference.candidate_id)
            choice = self.view.reference_orientation_choice()
            if choice == "cancel" or serial != self.serial or self.closed:
                return
            options.update(expected_generation=collection.generation)
            if choice == "displayed":
                options.update(mode="reference", candidate_id=reference.candidate_id,
                               adopt_reference_orientation=True, expected_reference_revision=reference.revision)
        self.render_failed = False
        self.automatic_paused = False
        self.pending_run = options
        self._pump()

    def go_to_reference(self):
        if self.closed or not self.snapshot or not self.snapshot.collection:
            return
        identity = self.snapshot.collection.reference.candidate_id
        if not any(item.candidate_id == identity for item in self.items):
            return
        serial = self.serial
        self.browse_select(identity)

        def scroll():
            if (not self.closed and serial == self.serial and self.view.selected_id == identity
                    and self.view.model.reference_id == identity):
                self.view.scroll_to_candidate(identity)
        QTimer.singleShot(0, scroll)

    def set_reference(self):
        row = self.view.model.alignments.get(self.view.selected_id)
        if not row or row.quality == "unalignable" or self.executor.is_active or self.view.saving or not self.snapshot or not self.snapshot.collection:
            return
        collection, serial = self.snapshot.collection, self.serial
        adoption = row.candidate_id == collection.reference.candidate_id and reference_orientation_delta(collection) is not None
        confirmed = (self.view.confirm_reference_orientation() if adoption else
                     self.view.confirm_reference(row.quality in {"ambiguous", "needs_review"}))
        if not confirmed or serial != self.serial or self.closed:
            return
        self.pending_run = {"mode": "reference", "candidate_id": row.candidate_id,
                            "adopt_reference_orientation": adoption,
                            "expected_generation": collection.generation, "expected_reference_revision": row.revision}
        self._pump()

    def cancel(self):
        self.automatic_paused = True
        self.pending_run = None
        self.pending_images.clear()
        self.executor.cancel()

    def _write(self, operation):
        if self.write_executor.is_active or self.closed:
            return
        self._save_counter += 1
        self.save_error = None
        serial, snapshot = self.serial, self.snapshot
        self.view.saving = True
        self.view.status.setText("Saving orientation…")
        self.view.update_controls()

        def succeeded(token, result):
            self.view.saving = False
            if not self.closed and serial == self.serial:
                self._loaded(result, automatic=False)
                self.view.status.setText("Orientation saved.")
                self.reference_changed()
            self.view.update_controls()
            self._pump()

        def failed(token, error):
            self.view.saving = False
            if not self.closed and serial == self.serial:
                # Restore acknowledged data and then query in case another operation won.
                self._loaded(snapshot, automatic=False)
                self.pending_load = True
                self.save_error = f"Orientation was not saved: {error}"
                self.view.status.setText(self.save_error)
            self.view.update_controls()
            self._pump()

        if not self.write_executor.submit(token=self._save_counter, operation=operation,
                                          on_success=succeeded, on_failure=failed):
            failed(self._save_counter, RuntimeError("The save worker is unavailable"))

    def mirror(self):
        row = self.view.model.alignments.get(self.view.selected_id)
        if row:
            mirrored = row.mirrored()
            self.correct(mirrored.manual_correction, reflected=mirrored.final_reflected)

    def correct(self, correction, reset=False, *, reflected=None):
        if self.view.saving or not self.view.source_ready or not self.snapshot or not self.snapshot.collection:
            return
        row = self.view.model.alignments.get(self.view.selected_id)
        if row is None or row.quality == "unalignable":
            return
        service, snapshot = self.service, self.snapshot
        optimistic = row.corrected(correction, reset=reset, reflected=reflected)
        self.view.model.alignments[row.candidate_id] = optimistic
        self.view.select_candidate(row.candidate_id)
        self._restore_original()
        if self._base and self._base[:2] == (row.candidate_id, snapshot.collection.canvas_size):
            base = self._base[2]
            rendered = QPixmap(192, 192)
            rendered.fill(Qt.GlobalColor.transparent)
            painter = QPainter(rendered)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            scale = rendered.width() / snapshot.collection.canvas_size
            cx, cy = rendered.width() / 2 + row.translation[0] * scale, rendered.height() / 2 + row.translation[1] * scale
            painter.translate(cx, cy)
            ratio = rendered.width() / base.width()
            xx, xy, yx, yy = RigidTransform(optimistic.final_angle, reflected=optimistic.final_reflected).linear
            painter.setTransform(QTransform(xx*ratio, yx*ratio, xy*ratio, yy*ratio, 0, 0), combine=True)
            painter.translate(-base.width()/2, -base.height()/2)
            painter.drawPixmap(0, 0, base)
            painter.end()
            self.view.model.set_image(row.candidate_id, rendered)
            self.view.aligned_preview.setPixmap(rendered)
        self._write(lambda: service.correction(snapshot.image.image_id, snapshot.job_id, row.candidate_id,
                                              correction, reset=reset, reflected=reflected, revision=row.revision,
                                              generation=snapshot.collection.generation))

    def rotate_frame(self, angle):
        if not self.snapshot or not self.snapshot.collection or self.executor.is_active or self.view.saving:
            return
        if not self.view.confirm_frame_rotation(angle):
            return
        service, snapshot = self.service, self.snapshot
        self._write(lambda: service.rotate_frame(snapshot.image.image_id, snapshot.job_id, angle,
                                                generation=snapshot.collection.generation))

    def shutdown(self):
        self.closed = True
        self.executor.shutdown()
        self.write_executor.shutdown()
        self.view.saving = False
