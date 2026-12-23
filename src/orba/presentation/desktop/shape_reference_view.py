"""Controls for consensus inspection and explicit reference-point editing."""
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFrame, QGroupBox, QHeaderView, QHBoxLayout, QLabel, QMenu,
    QMessageBox, QProgressBar, QPushButton, QRadioButton,
    QScrollArea, QSizePolicy, QSlider, QSplitter, QStyle, QTableWidget, QVBoxLayout, QWidget,
)

from orba.presentation.desktop.shape_reference_canvas import ShapeReferenceCanvas
from orba.presentation.desktop.help_dialog import workflow_help_button


class ShapeReferenceView(QWidget):
    close_guard_requested = Signal()
    placement_mode_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.change_summary = "reference changes"
        self.preview_pending = False
        self._splitter_initialized = False
        layout = QVBoxLayout(self)
        self.references = QComboBox()
        self.references.setObjectName("shapeReferenceSelector")
        header = QHBoxLayout()
        header.addWidget(self.references, 1)
        self.help_button = workflow_help_button(self)
        header.addWidget(self.help_button)
        layout.addLayout(header)
        self.warning = QFrame()
        self.warning.setObjectName("shapeReferenceWarning")
        self.warning.setStyleSheet("QFrame#shapeReferenceWarning { border: 2px solid #b87900; }")
        warning_layout = QHBoxLayout(self.warning)
        icon = QLabel()
        icon.setPixmap(self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxWarning).pixmap(24, 24))
        warning_layout.addWidget(icon)
        self.warning_text = QLabel()
        self.warning_text.setWordWrap(True)
        self.warning_text.setTextFormat(Qt.TextFormat.PlainText)
        warning_layout.addWidget(self.warning_text, 1)
        self.recalculate_warning = QPushButton("Review && Recalculate Shape")
        warning_layout.addWidget(self.recalculate_warning)
        self.warning.hide()
        layout.addWidget(self.warning)
        self.status = QLabel("Select an image with a completed segmentation result.")
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        layout.addWidget(self.status)
        row = QHBoxLayout()
        self.generate = QPushButton("Generate Average Shape")
        self.rotate = QPushButton("Apply collection rotation to reference")
        self.cancel = QPushButton("Cancel")
        for widget in (self.generate, self.rotate, self.cancel):
            row.addWidget(widget)
        layout.addLayout(row)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        self.splitter = QSplitter()
        self.splitter.setChildrenCollapsible(False)
        self.canvas = ShapeReferenceCanvas()
        self.splitter.addWidget(self.canvas)
        sidebar = QWidget()
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        panel = QWidget()
        controls = QVBoxLayout(panel)
        scroll.setWidget(panel)
        sidebar_layout.addWidget(scroll, 1)
        self.fit = QPushButton("Fit to View")
        self.fit.setToolTip("Reset zoom and pan to fit the entire shape in the viewport.")
        self.spacing = QDoubleSpinBox()
        self.spacing.setDecimals(1)
        self.spacing.setRange(1, 8192)
        self.spacing.setValue(10)
        self.spacing.setSuffix(" source px")
        self.finer, self.coarser = QPushButton("Finer grid"), QPushButton("Coarser grid")
        self.grid_visible = QCheckBox("Show grid")
        self.grid_visible.setChecked(True)
        controls.addWidget(self.fit)
        placement = QGroupBox("Binding Site Placement")
        placement_layout = QVBoxLayout(placement)
        self.snap_to_grid = QRadioButton("Snap to Grid")
        self.free_placement = QRadioButton("Free Placement")
        self.snap_to_grid.setToolTip("Place binding sites at grid cell centers, even when the grid is hidden.")
        self.free_placement.setToolTip("Click anywhere inside the shape to place a binding site.")
        self.placement_buttons = QButtonGroup(self)
        for button in (self.snap_to_grid, self.free_placement):
            self.placement_buttons.addButton(button)
            placement_layout.addWidget(button)
        self.snap_to_grid.setChecked(True)
        self.placement_buttons.buttonToggled.connect(
            lambda button, checked: self.placement_mode_changed.emit(self.placement_mode()) if checked else None)
        controls.addWidget(placement)
        grid = QGroupBox("Grid")
        grid_layout = QVBoxLayout(grid)
        for widget in (self.spacing, self.finer, self.coarser, self.grid_visible):
            grid_layout.addWidget(widget)
        self.grid_visible.setToolTip("Show or hide grid lines. Placement mode controls snapping independently.")
        controls.addWidget(grid)
        self.grid_note = QLabel()
        self.grid_note.setWordWrap(True)
        controls.addWidget(self.grid_note)
        overlay = QGroupBox("Reference Image Overlay")
        overlay_layout = QVBoxLayout(overlay)
        self.overlay_visible = QCheckBox("Show Reference Overlay")
        self.overlay_visible.setObjectName("shapeReferenceOverlayVisible")
        self.overlay_visible.setToolTip("Show the AFM appearance in the average shape's frozen reference orientation. Display only.")
        overlay_layout.addWidget(self.overlay_visible)
        opacity_row = QHBoxLayout()
        self.overlay_opacity = QSlider(Qt.Orientation.Horizontal)
        self.overlay_opacity.setObjectName("shapeReferenceOverlayOpacity")
        self.overlay_opacity.setRange(0, 100)
        self.overlay_opacity.setAccessibleName("Reference overlay opacity")
        self.overlay_percentage = QLabel("45%")
        opacity_row.addWidget(QLabel("Opacity"))
        opacity_row.addWidget(self.overlay_opacity, 1)
        opacity_row.addWidget(self.overlay_percentage)
        overlay_layout.addLayout(opacity_row)
        self.overlay_note = QLabel()
        self.overlay_note.setWordWrap(True)
        self.overlay_note.setTextFormat(Qt.TextFormat.PlainText)
        overlay_layout.addWidget(self.overlay_note)
        controls.addWidget(overlay)
        size = QGroupBox("Expected Particle Size")
        size_layout = QVBoxLayout(size)
        self.site_size_label = QLabel("Select a site to edit its expected size.")
        self.site_size_label.setWordWrap(True)
        self.radius = QDoubleSpinBox()
        self.radius.setObjectName("expectedParticleRadius")
        self.radius.setDecimals(2)
        self.radius.setSingleStep(.5)
        self.radius.setRange(1, 12000)
        self.radius.setSuffix(" source px")
        self.radius.setAccessibleName("Expected particle radius")
        self.radius.setToolTip("Radius of the expected circular footprint in source pixels. Particle Analysis counts bright pixels inside this circle.")
        size_layout.addWidget(self.site_size_label)
        size_layout.addWidget(QLabel("Expected radius"))
        size_layout.addWidget(self.radius)
        radius_help = QLabel("Drag the selected circle's square handle to resize; drag its center to move. Save Changes applies both edits.")
        radius_help.setWordWrap(True)
        size_layout.addWidget(radius_help)
        controls.addWidget(size)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Number", "X", "Y", "Placement", "State", "Radius (px)"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        # Keep the containment state readable; compact sidebars can scroll the table.
        self.table.setMinimumHeight(130)
        controls.addWidget(self.table)
        hint = QLabel("Right-click a site or table row for actions.\nF2: number · Ctrl+E: position · Delete: remove\n"
                      "Shift+F10: site menu")
        hint.setWordWrap(True)
        controls.addWidget(hint)
        self.edit_number = QAction("Edit Site Number…", self)
        self.edit_position = QAction("Edit Site Position…", self)
        self.delete = QAction("Delete Site", self)
        self.site_actions = (self.edit_number, self.edit_position, self.delete)
        for action, shortcut in zip(self.site_actions, ("F2", "Ctrl+E", "Delete")):
            action.setShortcut(QKeySequence(shortcut))
            action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            self.canvas.addAction(action)
            self.table.addAction(action)
        self.canvas.site_menu_requested.connect(self.site_menu)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.table_menu)
        self.suggest = QPushButton("Use Suggested Positions")
        self.adopt = QPushButton("Apply Updated Shape")
        self.save, self.discard, self.export = QPushButton("Save Changes"), QPushButton("Discard Changes"), QPushButton("Export Reference…")
        self.preview_note = QLabel()
        self.preview_note.setWordWrap(True)
        for widget in (self.preview_note, self.suggest, self.adopt, self.save, self.discard, self.export):
            sidebar_layout.addWidget(widget)
        self.splitter.addWidget(sidebar)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        layout.addWidget(self.splitter, 1)
        self.fit.clicked.connect(self.canvas.fit_shape)
        self.finer.clicked.connect(lambda: self.spacing.setValue(max(1, self.spacing.value()/2)))
        self.coarser.clicked.connect(lambda: self.spacing.setValue(min(self.spacing.maximum(), self.spacing.value()*2)))

    def showEvent(self, event):
        super().showEvent(event)
        # Hidden tabs have no final allocation. Initialize once after the enclosing
        # main splitter has hidden its unrelated panel and assigned our real width.
        if not self._splitter_initialized:
            QTimer.singleShot(0, self.initialize_splitter)

    def initialize_splitter(self):
        if self._splitter_initialized or not self.isVisible() or self.splitter.width() <= 0:
            return
        width = self.splitter.width() - self.splitter.handleWidth()
        self.splitter.setSizes([round(width*.6), round(width*.4)])
        self._splitter_initialized = True
        self.canvas.fit_shape()

    def placement_mode(self):
        return "grid" if self.snap_to_grid.isChecked() else "free"

    def site_menu(self, identity, global_position):
        self.canvas.selection_changed.emit(identity)
        if identity is not None:
            menu = QMenu(self)
            menu.addActions(self.site_actions)
            menu.exec(global_position)
            menu.deleteLater()

    def table_menu(self, position):
        index = self.table.indexAt(position)
        row = index.row() if index.isValid() else self.table.currentRow() if position.x() < 0 or position.y() < 0 else -1
        if row >= 0:
            self.table.selectRow(row)
            identity = self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
            self.site_menu(identity, self.table.viewport().mapToGlobal(position))

    def save_choice(self):
        box = QMessageBox(self)
        box.setWindowTitle("Replacement shape preview" if self.preview_pending else "Unsaved reference changes")
        box.setText("Apply the updated shape and displayed binding-site positions before continuing?"
                    if self.preview_pending else f"Save changes to {self.change_summary} before continuing?")
        save = box.addButton("Apply Updated Shape" if self.preview_pending else "Save Changes", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("Discard Preview" if self.preview_pending else "Discard Changes", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.exec()
        return (QMessageBox.StandardButton.Save if box.clickedButton() == save else
                QMessageBox.StandardButton.Discard if box.clickedButton() == discard else QMessageBox.StandardButton.Cancel)

    def recalculate_choice(self, first=False):
        box = QMessageBox(self)
        box.setWindowTitle("Save changes before generation?" if first else "Save changes before recalculation?")
        box.setText(f"You have unsaved changes to {self.change_summary}. Save these changes and use them to "
                    + ("generate the average shape?" if first else "recalculate the average shape?"))
        save = box.addButton("Save && Generate" if first else "Save && Recalculate", QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() == save

    def confirm_frame_sites(self):
        return QMessageBox.question(self, "Apply sites in changed alignment frame?",
            "The alignment reference frame changed. Apply the updated shape using the site positions currently shown? "
            "Existing coordinates are retained unless you explicitly edit them or use suggested positions.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel) == QMessageBox.StandardButton.Yes

    def error(self, error):
        self.status.setText(str(error))

    def export_options(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Reference image options")
        layout = QVBoxLayout(dialog)
        checkbox = QCheckBox("Include grid lines")
        checkbox.setChecked(self.grid_visible.isChecked())
        layout.addWidget(checkbox)
        layout.addWidget(QLabel("Numbered point labels are included. A JSON reference accompanies the PNG."))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        return checkbox.isChecked() if dialog.exec() == QDialog.DialogCode.Accepted else None
