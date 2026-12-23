"""Automatic particle results with linked image and numerical inspection."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QHBoxLayout, QLabel,
    QProgressBar, QPushButton, QSplitter, QTabWidget, QTableWidget, QVBoxLayout, QWidget,
)

from orba.presentation.desktop.automatic_proteins_view import AutomaticProteinsView
from orba.presentation.desktop.automatic_occupancy_view import AutomaticOccupancyView
from orba.presentation.desktop.protein_analysis_canvas import ManualParticleCanvas, ProteinAnalysisCanvas
from orba.presentation.desktop.help_dialog import workflow_help_button


class ProteinAnalysisView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        # Brightness runs and their controls are shared by Baseline and Manual Assessment.
        self.run_header = QWidget()
        layout = QVBoxLayout(self.run_header)
        layout.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.run_header)
        self.banner = QLabel("Select an image with a saved binding-site reference.")
        self.banner.setWordWrap(True)
        self.banner.setTextFormat(Qt.TextFormat.PlainText)
        header = QHBoxLayout()
        header.addWidget(self.banner, 1)
        self.help_button = workflow_help_button(self)
        header.addWidget(self.help_button)
        layout.addLayout(header)
        row = QHBoxLayout()
        self.runs = QComboBox()
        self.runs.setMinimumContentsLength(15)
        self.runs.setAccessibleName("Saved particle analysis")
        self.run_button = QPushButton("Run Brightness Baseline")
        self.cancel = QPushButton("Cancel")
        self.export = QPushButton("Export CSV…")
        self.refresh = QPushButton("Reload")
        for widget in (self.runs, self.run_button, self.cancel, self.refresh):
            row.addWidget(widget)
        layout.addLayout(row)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        self.status = QLabel("Ready when an image and saved binding sites are available.")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.representation_note = QLabel()
        self.representation_note.setWordWrap(True)
        self.representation_note.hide()
        layout.addWidget(self.representation_note)
        controls = QHBoxLayout()
        self.previous = QPushButton("Previous Candidate")
        self.next = QPushButton("Next Candidate")
        self.fit = QPushButton("Fit to View")
        self.show_overlays = QCheckBox("Show overlays")
        self.show_overlays.setChecked(True)
        self.show_overlays.setToolTip("Show the candidate outline and site overlays in both analysis tabs.")
        self.show_bright = QCheckBox("Show bright pixels")
        self.show_bright.setToolTip("Highlight the selected footprint’s counted bright pixels.")
        for widget in (self.previous, self.next, self.fit, self.show_overlays):
            controls.addWidget(widget)
        controls.addStretch()
        layout.addLayout(controls)
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)
        automatic = QWidget()
        auto_layout = QVBoxLayout(automatic)
        auto_controls = QHBoxLayout()
        auto_controls.addWidget(self.show_bright)
        auto_controls.addStretch()
        auto_controls.addWidget(self.export)
        auto_layout.addLayout(auto_controls)
        self.baseline_page = automatic
        self.tabs.addTab(automatic, "Baseline")
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = ProteinAnalysisCanvas()
        left_layout.addWidget(self.canvas, 1)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.matrix = QTableWidget()
        self.matrix.setAccessibleName("Particle analysis scores")
        self.matrix.setToolTip("Fraction of valid footprint pixels above this DNAO’s threshold. — means unavailable.")
        self.matrix.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.matrix.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        right_layout.addWidget(self.matrix, 1)
        self.selection_status = QLabel("Select a candidate and binding site.")
        self.selection_status.setWordWrap(True)
        self.selection_status.setTextFormat(Qt.TextFormat.PlainText)
        self.selection_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        self.selection_status.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.selection_status.setAccessibleName("Selected binding-site result")
        right_layout.addWidget(self.selection_status)
        self.splitter.addWidget(left)
        self.splitter.addWidget(right)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([500, 500])
        auto_layout.addWidget(self.splitter, 1)

        self.manual_page = QWidget()
        manual_layout = QVBoxLayout(self.manual_page)
        manual_controls = QHBoxLayout()
        legend = QLabel("Click a circle to toggle. Red = absent (0). Green = present (1).")
        legend.setWordWrap(True)
        manual_controls.addWidget(legend, 1)
        self.export_manual = QPushButton("Export Manual CSV")
        manual_controls.addWidget(self.export_manual)
        manual_layout.addLayout(manual_controls)
        manual_splitter = QSplitter(Qt.Orientation.Horizontal)
        manual_splitter.setChildrenCollapsible(False)
        self.manual_canvas = ManualParticleCanvas()
        self.manual_matrix = QTableWidget()
        self.manual_matrix.setAccessibleName("Manual particle assessments")
        self.manual_matrix.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.manual_matrix.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        manual_splitter.addWidget(self.manual_canvas)
        manual_splitter.addWidget(self.manual_matrix)
        manual_splitter.setSizes([500, 500])
        manual_layout.addWidget(manual_splitter)
        self.tabs.addTab(self.manual_page, "Manual Assessment")
        self.automatic_proteins = AutomaticProteinsView()
        self.tabs.addTab(self.automatic_proteins, "Protein Detection")
        self.automatic_occupancy = AutomaticOccupancyView()
        self.tabs.insertTab(0, self.automatic_occupancy, "Automatic Occupancy")
        self.tabs.setCurrentWidget(self.automatic_occupancy)
        self.automatic_occupancy.detect.clicked.connect(lambda: self.tabs.setCurrentWidget(self.automatic_proteins))
        self.tabs.currentChanged.connect(
            lambda: self.run_header.setVisible(self.tabs.currentWidget() in (self.baseline_page, self.manual_page)))
        self.run_header.hide()
        self.show_overlays.toggled.connect(self.canvas.set_overlays_visible)
        self.show_overlays.toggled.connect(self.manual_canvas.set_overlays_visible)
        self.fit.clicked.connect(lambda: (self.manual_canvas if self.manual_active else self.canvas).fit())
        self.set_busy(False)

    @property
    def manual_active(self):
        return self.tabs.currentWidget() is self.manual_page

    def show_representation(self, representation=None, mode=None, *, message="Select an image"):
        rendered = representation == "rendered_luminance"
        self.representation_note.setText(
            "Color image: analysis uses brightness, not AFM height. The bright fraction depends on the rendering and this DNAO’s threshold." if rendered else ""
        )
        self.representation_note.setVisible(rendered)

    def set_busy(self, busy):
        self.cancel.setEnabled(busy)
        self.progress.setVisible(busy)
        for widget in (self.run_button, self.refresh, self.runs, self.export):
            widget.setEnabled(not busy)
