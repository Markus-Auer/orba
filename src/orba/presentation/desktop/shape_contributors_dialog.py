"""Contributor identity and bounded, visible-row aligned previews."""
from collections import OrderedDict

from PySide6.QtCore import QPointF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QHeaderView, QHBoxLayout,
    QLabel, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from orba.application.shape_reference_queries import contributor_rows
from orba.presentation.desktop.alignment_view import pixmap
from orba.presentation.desktop.qt_alignment_executor import QtAlignmentExecutor
from orba.presentation.desktop.view_models import candidate_spatial_key


class ShapeContributorsDialog(QDialog):
    def __init__(self, snapshot, definition, renderer, locate, parent=None, previous_size=None):
        super().__init__(parent)
        self.setWindowTitle("Average-shape contributors")
        self.snapshot, self.renderer, self.locate = snapshot, renderer, locate
        self.candidates = sorted(snapshot.candidates, key=candidate_spatial_key)
        self.alignments = {a.candidate_id: a for a in snapshot.collection.alignments} if snapshot.collection else {}
        self.rows = {c.candidate_id: n for n, c in enumerate(self.candidates)}
        self.cache = OrderedDict()
        self.cache_budget = 8 * 1024 * 1024
        self.source_failed = False
        self.closed = False
        self.located_id = None
        self.token = 0
        self.reload_requested = False
        self.executor = QtAlignmentExecutor(self)
        layout = QVBoxLayout(self)
        note = QLabel("Equal weights. Alignment quality is heuristic, not calibrated confidence.\n"
                      "OK updates the draft; selections are saved with the reference.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.table = QTableWidget(len(self.candidates), 4)
        self.table.setHorizontalHeaderLabels(["Included", "Preview", "Candidate", "Alignment State"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setIconSize(QSize(64, 64))
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(72)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        details = {r["candidate_id"]: r for r in contributor_rows(snapshot, definition)}
        self.usable_ids = {identity for identity, row in details.items() if row["unusable"] is None}
        for number, candidate in enumerate(self.candidates):
            identity = candidate.candidate_id
            row = details[identity]
            values = ("Included" if row["included"] else "Excluded", "", f"Candidate {number+1}",
                      row["quality"].replace("_", " ").capitalize()
                      + (f" — {row['unusable']}" if row["unusable"] else ""))
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, identity)
                item.setToolTip(identity + "\n" + "; ".join(row["reasons"]))
                if column == 0:
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Checked if row["included"] else Qt.CheckState.Unchecked)
                self.table.setItem(number, column, item)
        layout.addWidget(self.table, 1)
        preview_panel = QWidget()
        preview_row = QHBoxLayout(preview_panel)
        self.preview = QLabel()
        self.preview.setFixedSize(196, 196)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview_row.addWidget(self.preview)
        detail_layout = QVBoxLayout()
        self.details = QLabel("Select a contributor.")
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        detail_layout.addWidget(self.details)
        self.locate_button = QPushButton("Locate Candidate")
        self.locate_button.setToolTip("Apply selections to the draft, close this dialog, and locate this DNAO in the main candidate list.")
        self.locate_button.clicked.connect(self.locate_selected)
        detail_layout.addWidget(self.locate_button)
        preview_row.addLayout(detail_layout, 1)
        # The selected preview and UUID must not impose a minimum width larger
        # than a small/high-DPI screen. Scrolling keeps all details accessible.
        self.preview_scroll = QScrollArea()
        self.preview_scroll.setWidgetResizable(True)
        self.preview_scroll.setWidget(preview_panel)
        self.preview_scroll.setMaximumHeight(self.fontMetrics().lineSpacing()*16)
        layout.addWidget(self.preview_scroll)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.table.itemSelectionChanged.connect(self.selection_changed)
        self.table.itemChanged.connect(self.inclusion_changed)
        self.table.verticalScrollBar().valueChanged.connect(self.schedule_previews)
        self.table.horizontalScrollBar().valueChanged.connect(self.schedule_previews)
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.load_visible)
        self.finished.connect(self.shutdown)
        metrics = self.fontMetrics()
        available = self.screen().availableGeometry().size() * .9
        preferred = previous_size or QSize(metrics.horizontalAdvance("M") * 72, metrics.lineSpacing() * 42)
        self.resize(preferred.boundedTo(available))
        if self.candidates:
            self.table.selectRow(0)
        else:
            self.locate_button.setEnabled(False)

    def showEvent(self, event):
        super().showEvent(event)
        self.schedule_previews()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "preview_timer"):
            self.schedule_previews()

    def inclusion_changed(self, item):
        if item.column() == 0:
            self.table.blockSignals(True)
            item.setText("Included" if item.checkState() == Qt.CheckState.Checked else "Excluded")
            self.table.blockSignals(False)

    @property
    def selected_id(self):
        row = self.table.currentRow()
        return self.table.item(row, 0).data(Qt.ItemDataRole.UserRole) if row >= 0 else None

    def excluded_ids(self):
        return tuple(c.candidate_id for n, c in enumerate(self.candidates)
                     if self.table.item(n, 0).checkState() == Qt.CheckState.Unchecked)

    def locate_selected(self):
        if self.selected_id:
            self.located_id = self.selected_id
            self.accept()
            self.locate(self.located_id)

    def selection_changed(self):
        self.show_selected()
        self.schedule_previews()

    def schedule_previews(self, *_):
        if not self.closed:
            self.preview_timer.start(0)

    def geometry_preview(self, identity):
        candidate = self.candidates[self.rows[identity]]
        alignment = self.alignments.get(identity)
        points = [alignment.effective_transform.apply(p) for p in candidate.contour_points] if alignment else candidate.contour_points
        image = QPixmap(192, 192)
        image.fill(Qt.GlobalColor.white)
        if points:
            xs, ys = zip(*points)
            scale = 172 / max(max(xs)-min(xs), max(ys)-min(ys), 1)
            painter = QPainter(image)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(QColor("#dce1e4"))
            painter.setPen(QColor("#374146"))
            painter.drawPolygon(QPolygonF([QPointF(96+(x-(max(xs)+min(xs))/2)*scale,
                                                  96+(y-(max(ys)+min(ys))/2)*scale) for x, y in points]))
            painter.end()
        return image

    def remember(self, identity, image, geometry_only):
        self.cache.pop(identity, None)
        size = image.width()*image.height()*4
        while self.cache and sum(v[0].width()*v[0].height()*4 for v in self.cache.values()) + size > self.cache_budget:
            removed, _ = self.cache.popitem(last=False)
            item = self.table.item(self.rows[removed], 1)
            item.setIcon(QIcon())
            item.setText("")
        self.cache[identity] = (image, geometry_only)
        item = self.table.item(self.rows[identity], 1)
        item.setIcon(QIcon(image))
        item.setText("Geometry only" if geometry_only else "Aligned")
        self.show_selected()

    def show_selected(self):
        identity = self.selected_id
        if not identity:
            return
        row = self.rows[identity]
        cached = self.cache.get(identity)
        if cached:
            self.cache.move_to_end(identity)
            self.preview.setPixmap(cached[0])
        else:
            self.preview.clear()
        alignment = self.alignments.get(identity)
        kind = "Geometry-only preview" if cached and cached[1] else "Saved aligned appearance" if cached else "Loading preview…"
        self.details.setText(f"Candidate {row+1}\n{identity}\n{kind}\n"
                             + ("; ".join(alignment.reasons) if alignment else "No saved alignment"))

    def load_visible(self):
        if self.closed:
            return
        if self.executor.is_active:
            self.reload_requested = True
            return
        self.reload_requested = False
        visible = [self.selected_id] if self.selected_id else []
        first = max(0, self.table.rowAt(0))
        last = self.table.rowAt(self.table.viewport().height()-1)
        if last < 0:
            last = min(len(self.candidates)-1, first + self.table.viewport().height()//72)
        visible += [self.candidates[n].candidate_id for n in range(first, last+1)]
        pending = []
        for identity in dict.fromkeys(visible):
            if identity in self.cache:
                continue
            alignment = self.alignments.get(identity)
            self.remember(identity, self.geometry_preview(identity), True)
            if not self.source_failed and alignment and identity in self.usable_ids:
                pending.append(identity)
        if not pending:
            return
        self.token += 1

        def updated(value):
            if self.closed or value[0] != "image":
                return
            _, identity, revision, buffer, _ = value
            if identity in self.rows and self.alignments[identity].revision == revision:
                self.remember(identity, pixmap(buffer), False)

        def finished(result, error):
            if not self.closed:
                self.source_failed = bool(error)
                if self.reload_requested:
                    self.schedule_previews()

        self.executor.submit(self.token, lambda cancel, update: self.renderer.render(
            self.snapshot, tuple(pending), cancel, update), updated, finished)

    def shutdown(self, *_):
        self.closed = True
        self.preview_timer.stop()
        self.executor.shutdown()
