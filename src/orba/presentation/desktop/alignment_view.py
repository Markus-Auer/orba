"""Qt model/view gallery; thumbnails are the only per-item image allocation."""
from __future__ import annotations

from collections import OrderedDict

from PySide6.QtCore import QAbstractListModel, QModelIndex, QSize, Qt, QRect, Signal
from PySide6.QtGui import QImage, QPixmap, QPen, QColor
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                              QListView, QAbstractItemView, QDoubleSpinBox, QProgressBar,
                              QToolButton, QMenu, QMessageBox, QStyledItemDelegate, QStyle)

from orba.application.manage_alignment import reference_orientation_delta
from orba.presentation.desktop.help_dialog import workflow_help_button


def pixmap(buffer):
    return QPixmap.fromImage(QImage(buffer.rgba, buffer.width, buffer.height,
                                    buffer.width * 4, QImage.Format.Format_RGBA8888).copy())


def alignment_status(row):
    if row is None:
        return "Pending alignment"
    if row.quality == "unalignable":
        return "Not aligned"
    if row.quality in {"ambiguous", "needs_review"}:
        status = "Adjusted — orientation uncertain" if row.manual_override else "Orientation uncertain"
    else:
        status = "Adjusted" if row.manual_override else "Aligned"
    return status + (" · Mirrored" if row.final_reflected else "")


class AlignmentListModel(QAbstractListModel):
    thumbnail_needed = Signal(str)
    ReferenceRole = Qt.ItemDataRole.UserRole + 1

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items = ()
        self.alignments = {}
        self.images = OrderedDict()
        self.image_bytes = 0
        self.budget = 64 * 1024 * 1024
        self.generation = 0
        self.source = ""
        self.reference_id = None

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.items)

    def image_key(self, candidate_id):
        row = self.alignments.get(candidate_id)
        return self.source, self.generation, candidate_id, row.revision if row else 0

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or index.row() >= len(self.items):
            return None
        item = self.items[index.row()]
        row = self.alignments.get(item.candidate_id)
        if role == Qt.ItemDataRole.UserRole:
            return item.candidate_id
        if role == self.ReferenceRole:
            return item.candidate_id == self.reference_id
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.AccessibleTextRole, Qt.ItemDataRole.ToolTipRole):
            status = alignment_status(row)
            if row and any("Mock development" in reason for reason in row.reasons):
                status = "Development data · " + status
            reference = " · Reference" if item.candidate_id == self.reference_id else ""
            return f"{item.display_text}{reference}\n{status}"
        if role == Qt.ItemDataRole.DecorationRole:
            key = self.image_key(item.candidate_id)
            if key in self.images:
                self.images.move_to_end(key)
                return self.images[key]
            if row and row.quality != "unalignable":
                self.thumbnail_needed.emit(item.candidate_id)
        return None

    def replace_items(self, items, collection):
        self.beginResetModel()
        self.items = items
        self.reference_id = collection.reference.candidate_id if collection else None
        self.alignments = {a.candidate_id: a for a in collection.alignments} if collection else {}
        self.generation = collection.generation if collection else 0
        self.source = collection.source_sha256 if collection else ""
        self.endResetModel()

    def set_image(self, candidate_id, image):
        key = self.image_key(candidate_id)
        if key in self.images:
            previous = self.images.pop(key)
            self.image_bytes -= previous.width() * previous.height() * 4
        size = image.width() * image.height() * 4
        while self.images and self.image_bytes + size > self.budget:
            _, previous = self.images.popitem(last=False)
            self.image_bytes -= previous.width() * previous.height() * 4
        self.images[key] = image
        self.image_bytes += size
        for number, item in enumerate(self.items):
            if item.candidate_id == candidate_id:
                index = self.index(number)
                self.dataChanged.emit(index, index, [Qt.ItemDataRole.DecorationRole])
                break

    def clear_images(self):
        self.images.clear()
        self.image_bytes = 0


class AlignmentItemDelegate(QStyledItemDelegate):
    """Fixed geometry prevents late thumbnails inheriting a text-only cached layout."""

    def sizeHint(self, option, index):
        return QSize(208, 266)

    def paint(self, painter, option, index):
        painter.save()
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        rect = option.rect.adjusted(2, 2, -2, -2)
        palette = option.palette
        painter.fillRect(rect, palette.highlight() if selected else palette.base())
        rendered = index.data(Qt.ItemDataRole.DecorationRole)
        image_rect = rect.adjusted(4, 4, -4, -64)

        if rendered is not None:
            painter.drawPixmap(image_rect.center().x() - rendered.width() // 2,
                               image_rect.top(), rendered)
        else:
            painter.setPen(palette.mid().color())
            painter.drawRect(image_rect)

        painter.setPen(palette.highlightedText().color() if selected else palette.text().color())

        if index.data(AlignmentListModel.ReferenceRole):
            painter.save()

            painter.setPen(QPen(QColor("#188038"), 3))
            painter.drawRect(rect.adjusted(2, 2, -2, -2))

            painter.restore()

        painter.setPen(palette.highlightedText().color() if selected else palette.text().color())

        text_rect = rect.adjusted(4, rect.height() - 62, -4, -2)
        display_text = index.data(Qt.ItemDataRole.DisplayRole) or ""

        if index.data(AlignmentListModel.ReferenceRole):            
            title, _, status = display_text.partition("\n")
            candidate_text = title.removesuffix(" · Reference")

            line_height = painter.fontMetrics().lineSpacing()
            
            candidate_rect = QRect(text_rect.x(), text_rect.y(), text_rect.width(), line_height)

            reference_rect = QRect(text_rect.x(), text_rect.y() + line_height, text_rect.width(), line_height)

            status_rect = QRect(text_rect.x(), text_rect.y() + 2 * line_height, text_rect.width(), max(0, text_rect.height() - 2 * line_height))

            painter.drawText(candidate_rect, Qt.AlignmentFlag.AlignCenter, candidate_text)
        
            painter.save()

            font = painter.font()
            font.setBold(True)
            painter.setFont(font)

            painter.setPen(QColor("#C5FFD0") if selected else QColor("#188038"))

            painter.drawText(reference_rect, Qt.AlignmentFlag.AlignCenter, "Reference")

            painter.restore()
            
            painter.drawText(status_rect, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, status)

        else:
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, display_text)

        painter.restore()

        # text_rect = rect.adjusted(4, rect.height() - 62, -4, -2)
        # painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
        #                  index.data(Qt.ItemDataRole.DisplayRole))
        # painter.restore()


class AlignmentView(QWidget):
    selection_requested = Signal(str)
    rerun_requested = Signal(str)
    correction_requested = Signal(float, bool)
    mirror_requested = Signal()
    reference_requested = Signal()
    reference_navigation_requested = Signal()
    frame_rotation_requested = Signal(float)
    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("alignmentView")
        self.selected_id = None
        self.busy, self.saving, self.source_ready = False, False, False
        self.collection = None
        layout = QVBoxLayout(self)
        self.reference_label = QLabel("No completed segmentation result")
        self.reference_label.setWordWrap(True)
        header = QHBoxLayout()
        header.addWidget(self.reference_label, 1)
        self.help_button = workflow_help_button(self)
        header.addWidget(self.help_button)
        layout.addLayout(header)
        toolbar = QVBoxLayout()
        self.rerun_button = QPushButton("Recalculate All Alignments")
        self.rerun_button.setObjectName("rerunAlignmentButton")
        self.rerun_button.clicked.connect(lambda: self.rerun_requested.emit("all"))
        self.set_reference_button = QPushButton("Set as Reference")
        self.set_reference_button.setObjectName("setAlignmentReferenceButton")
        self.set_reference_button.setToolTip("Use the selected DNAO's displayed orientation as the collection's reference.")
        self.set_reference_button.clicked.connect(self.reference_requested.emit)
        self.go_to_reference_button = QPushButton("Go to Reference")
        self.go_to_reference_button.setObjectName("goToReferenceButton")
        self.go_to_reference_button.clicked.connect(self.reference_navigation_requested.emit)
        self.rotate_all_button = QToolButton()
        self.rotate_all_button.setObjectName("rotateAllAlignmentsButton")
        self.rotate_all_button.setText("Rotate All")
        self.rotate_all_button.setToolTip("Rotate every DNAO together, preserving relative orientations.")
        self.rotate_all_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.rotate_all_button)
        self.frame_cw_action = menu.addAction("Clockwise 90°")
        self.frame_ccw_action = menu.addAction("Counterclockwise 90°")
        self.frame_cw_action.triggered.connect(lambda: self.frame_rotation_requested.emit(90))
        self.frame_ccw_action.triggered.connect(lambda: self.frame_rotation_requested.emit(-90))
        self.rotate_all_button.setMenu(menu)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        for widgets in ((self.rerun_button, self.set_reference_button),
                        (self.go_to_reference_button, self.rotate_all_button, self.cancel_button)):
            actions = QHBoxLayout()
            for widget in widgets:
                actions.addWidget(widget)
            actions.addStretch()
            toolbar.addLayout(actions)
        layout.addLayout(toolbar)
        self.reference_warning = QLabel()
        self.reference_warning.setWordWrap(True)
        self.reference_warning.setFrameStyle(QLabel.Shape.Box)
        self.reference_warning.hide()
        layout.addWidget(self.reference_warning)
        self.status = QLabel("Open Alignment to align missing candidates locally.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        self.model = AlignmentListModel(self)
        self.grid = QListView()
        self.grid.setObjectName("alignmentGrid")
        self.grid.setModel(self.model)
        self.grid.setItemDelegate(AlignmentItemDelegate(self.grid))
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setWrapping(True)
        self.grid.setLayoutMode(QListView.LayoutMode.Batched)
        self.grid.setBatchSize(40)
        self.grid.setIconSize(QSize(192, 192))
        self.grid.setGridSize(QSize(216, 274))
        self.grid.setUniformItemSizes(True)
        self.grid.setMinimumHeight(288)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.grid.selectionModel().currentChanged.connect(self._selected)
        layout.addWidget(self.grid, 1)
        previews = QHBoxLayout()
        self.original_preview = self._preview("Original crop")
        self.aligned_preview = self._preview("Aligned crop")
        for title, preview in (("Original crop", self.original_preview), ("Aligned crop", self.aligned_preview)):
            column = QVBoxLayout()
            column.addWidget(QLabel(title))
            column.addWidget(preview)
            previews.addLayout(column)
        layout.addLayout(previews)
        self.details = QLabel("Select a candidate")
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.details)
        controls = QVBoxLayout()
        self.ccw_button = QPushButton("↶ 90°")
        self.cw_button = QPushButton("↷ 90°")
        self.half_button = QPushButton("180°")
        self.mirror_button = QPushButton("Mirror")
        self.mirror_button.setObjectName("mirrorAlignmentButton")
        self.mirror_button.setToolTip("Mirror left/right in the aligned view about the candidate's center. The angle correction updates to represent this pose.")
        self.mirror_button.clicked.connect(self.mirror_requested.emit)
        self.reset_button = QPushButton("Reset to automatic")
        self.fine = QDoubleSpinBox()
        self.fine.setObjectName("alignmentCorrection")
        self.fine.setToolTip("Clockwise angular correction relative to automatic alignment. Mirror updates this value to represent the displayed reflection.")
        self.fine.setRange(-180, 180)
        self.fine.setDecimals(1)
        self.fine.setSingleStep(1)
        self.fine.setSuffix("°")
        self.fine.setKeyboardTracking(False)
        self.fine.valueChanged.connect(lambda value: self.correction_requested.emit(value, False))
        self.ccw_button.clicked.connect(lambda: self._rotate(-90))
        self.cw_button.clicked.connect(lambda: self._rotate(90))
        self.half_button.clicked.connect(lambda: self._rotate(180))
        self.reset_button.clicked.connect(lambda: self.correction_requested.emit(0, True))
        for widgets in ((self.ccw_button, self.cw_button, self.half_button),
                        (self.mirror_button, self.reset_button),
                        (QLabel("Correction"), self.fine)):
            actions = QHBoxLayout()
            for widget in widgets:
                actions.addWidget(widget)
            actions.addStretch()
            controls.addLayout(actions)
        layout.addLayout(controls)
        self.update_controls()

    def _preview(self, message):
        label = QLabel(message)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setFixedSize(160, 160)
        label.setScaledContents(True)
        return label

    def _selected(self, current, previous):
        candidate_id = current.data(Qt.ItemDataRole.UserRole)
        if candidate_id:
            self.selection_requested.emit(candidate_id)

    def _rotate(self, angle):
        row = self.model.alignments.get(self.selected_id)
        if row:
            self.correction_requested.emit(row.manual_correction + angle, False)

    def show_collection(self, items, collection):
        self.collection = collection
        self.model.replace_items(items, collection)
        if collection:
            reference = next((item for item in items if item.candidate_id == collection.reference.candidate_id), None)
            self.reference_label.setText(f"Reference: {reference.display_text}" if reference else "Reference candidate no longer available")
        else:
            self.reference_label.setText("No saved reference" if items else "No candidates in this result")
        self.select_candidate(self.selected_id)
        self.update_controls()

    def select_candidate(self, candidate_id):
        self.selected_id = candidate_id
        self.grid.selectionModel().blockSignals(True)
        try:
            for number, item in enumerate(self.model.items):
                if item.candidate_id == candidate_id:
                    self.grid.setCurrentIndex(self.model.index(number))
                    break
            else:
                self.grid.setCurrentIndex(QModelIndex())
        finally:
            self.grid.selectionModel().blockSignals(False)
        row = self.model.alignments.get(candidate_id)
        self.original_preview.clear()
        self.aligned_preview.clear()
        if row:
            label = next(item.display_text for item in self.model.items if item.candidate_id == candidate_id)
            reference = " · Reference" if candidate_id == self.model.reference_id else ""
            self.details.setText(f"{label}{reference} · {alignment_status(row)} · Orientation {row.final_angle:.1f}°")
            reflection_source = "Manual" if row.manual_reflection_override is not None else "Automatic"
            self.details.setToolTip(f"{reflection_source} reflection: {'mirrored' if row.final_reflected else 'not mirrored'}. "
                                   "Geometric alignment does not establish physical face identity or binding-site visibility.")
            blocked = self.fine.blockSignals(True)
            self.fine.setValue(row.manual_correction)
            self.fine.blockSignals(blocked)
            cached = self.model.images.get(self.model.image_key(candidate_id))
            if cached:
                self.aligned_preview.setPixmap(cached)
        else:
            self.details.setText("Pending alignment" if candidate_id else "Select a candidate")
        self.update_controls()

    def scroll_to_candidate(self, candidate_id):
        for number, item in enumerate(self.model.items):
            if item.candidate_id == candidate_id:
                # Complete geometry for a target beyond the current lazy layout batch.
                mode = self.grid.layoutMode()
                self.grid.setLayoutMode(QListView.LayoutMode.SinglePass)
                self.grid.doItemsLayout()
                self.grid.scrollTo(self.model.index(number), QAbstractItemView.ScrollHint.PositionAtCenter)
                self.grid.setLayoutMode(mode)
                self.grid.setFocus()
                return

    def update_controls(self):
        delta = reference_orientation_delta(self.collection)
        if self.collection and delta is not None:
            reference = self.model.alignments.get(self.collection.reference.candidate_id)
            label = next((item.display_text for item in self.model.items if item.candidate_id == reference.candidate_id), "Reference DNAO")
            message = (f"{label}: displayed reference orientation differs from the saved reference. "
                       "Recalculate All Alignments to choose which orientation to use.")
            self.reference_warning.setText(message)
        self.reference_warning.setVisible(delta is not None)
        row = self.model.alignments.get(self.selected_id)
        valid = row is not None and row.quality != "unalignable"
        ready = self.model.image_key(self.selected_id) in self.model.images
        edit = valid and self.source_ready and ready and not self.saving
        for widget in (self.cw_button, self.ccw_button, self.half_button, self.mirror_button, self.reset_button, self.fine):
            widget.setEnabled(edit)
        self.rerun_button.setEnabled(bool(self.model.items) and not self.busy and not self.saving)
        self.set_reference_button.setEnabled(edit and not self.busy)
        self.rotate_all_button.setEnabled(bool(self.collection) and not self.busy and not self.saving)
        self.frame_cw_action.setEnabled(self.rotate_all_button.isEnabled())
        self.frame_ccw_action.setEnabled(self.frame_cw_action.isEnabled())
        self.cancel_button.setEnabled(self.busy)
        self.go_to_reference_button.setEnabled(self.model.reference_id is not None and any(
            item.candidate_id == self.model.reference_id for item in self.model.items))

    def confirm_reference(self, ambiguous=False):
        extra = " Its orientation is ambiguous; this explicitly anchors the new frame to its displayed orientation." if ambiguous else ""
        return QMessageBox.question(self, "Change alignment reference?",
            "Recalculate the collection using this DNAO's displayed orientation. Manual orientations will be transferred into the new coordinate frame; centering may change." + extra) == QMessageBox.StandardButton.Yes

    def reference_orientation_choice(self):
        box = QMessageBox(self)
        box.setWindowTitle("Choose reference orientation")
        box.setText(self.reference_warning.text() + "\nUsing the displayed orientation transforms other manually corrected "
                    "orientations with the frame. The reference itself is not rotated again.")
        displayed = box.addButton("Use Displayed Orientation && Recalculate", QMessageBox.ButtonRole.AcceptRole)
        saved = box.addButton("Recalculate with Saved Reference", QMessageBox.ButtonRole.ActionRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.exec()
        return "displayed" if box.clickedButton() == displayed else "saved" if box.clickedButton() == saved else "cancel"

    def confirm_reference_orientation(self):
        return QMessageBox.question(self, "Apply displayed reference orientation?",
            self.reference_warning.text() + "\nUse this displayed orientation as the new anchor and recalculate? "
            "Other manually corrected orientations follow the frame's rotation and reflection; the reference is not transformed twice.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel) == QMessageBox.StandardButton.Yes

    def confirm_frame_rotation(self, angle):
        return QMessageBox.question(self, "Rotate collection frame?",
            f"Rotate every saved DNAO and the frozen reference by {angle:+g}° clockwise? Relative manual corrections are preserved. No registration is rerun.") == QMessageBox.StandardButton.Yes
