"""Read-only assignment inspection with a candidate-by-site occupancy matrix."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QHBoxLayout, QLabel, QPushButton, QSplitter, QTableWidget, QVBoxLayout, QWidget,
)

from orba.presentation.desktop.help_dialog import workflow_help_button
from orba.presentation.desktop.protein_analysis_canvas import AutomaticOccupancyCanvas


class AutomaticOccupancyView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.status = QLabel("Detect proteins and save binding sites to determine occupancy.")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        row.addWidget(self.status, 1)
        self.help_button = workflow_help_button(self)
        row.addWidget(self.help_button)
        layout.addLayout(row)
        controls = QHBoxLayout()
        self.detect = QPushButton("Protein Detection…")
        self.refresh = QPushButton("Reload")
        self.export = QPushButton("Export Occupancy CSV…")
        for widget in (self.detect, self.refresh, self.export):
            controls.addWidget(widget)
        controls.addStretch()
        layout.addLayout(controls)
        navigation = QHBoxLayout()
        self.previous = QPushButton("Previous Candidate")
        self.next = QPushButton("Next Candidate")
        self.fit = QPushButton("Fit to View")
        self.show_overlays = QCheckBox("Show overlays")
        self.show_overlays.setChecked(True)
        for widget in (self.previous, self.next, self.fit, self.show_overlays):
            navigation.addWidget(widget)
        navigation.addStretch()
        layout.addLayout(navigation)
        legend = QLabel("Green = occupied (1), red = unoccupied (0), gray = unavailable. Yellow = assigned protein, gray = unassigned protein.")
        legend.setWordWrap(True)
        layout.addWidget(legend)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.canvas = AutomaticOccupancyCanvas()
        right = QWidget()
        details = QVBoxLayout(right)
        details.setContentsMargins(0, 0, 0, 0)
        self.matrix = QTableWidget()
        self.matrix.setAccessibleName("Automatic binding-site occupancy")
        self.matrix.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.matrix.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        details.addWidget(self.matrix, 1)
        self.selection_status = QLabel("Select a candidate and binding site.")
        self.selection_status.setTextFormat(Qt.TextFormat.PlainText)
        self.selection_status.setWordWrap(True)
        details.addWidget(self.selection_status)
        splitter.addWidget(self.canvas)
        splitter.addWidget(right)
        splitter.setSizes([500, 500])
        layout.addWidget(splitter, 1)
        self.fit.clicked.connect(self.canvas.fit)
        self.show_overlays.toggled.connect(self.canvas.set_overlays_visible)
