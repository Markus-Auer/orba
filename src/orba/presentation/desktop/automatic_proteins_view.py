"""Automatic protein regions with a linked candidate image and candidate/protein tree."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSplitter, QTreeWidget, QVBoxLayout,
    QWidget,
)

from orba.presentation.desktop.protein_analysis_canvas import AutomaticProteinsCanvas


class AutomaticProteinsView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Scan size"))
        self.scan_size = QDoubleSpinBox()
        self.scan_size.setRange(1, 100000)
        self.scan_size.setDecimals(1)
        self.scan_size.setSuffix(" nm")
        self.scan_size.setValue(1500)
        self.scan_size.setToolTip("Width of the scanned area; sets the protein size in pixels.")
        row.addWidget(self.scan_size)
        self.detect = QPushButton("Detect Proteins")
        self.export = QPushButton("Export JSON…")
        row.addWidget(self.detect)
        row.addStretch()
        row.addWidget(self.export)
        layout.addLayout(row)
        self.status = QLabel("Select an image with a completed segmentation job.")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        controls = QHBoxLayout()
        self.previous = QPushButton("Previous Candidate")
        self.next = QPushButton("Next Candidate")
        self.fit = QPushButton("Fit to View")
        self.show_overlays = QCheckBox("Show overlays")
        self.show_overlays.setChecked(True)
        self.show_overlays.setToolTip("Show the candidate outline and protein contours.")
        self.add = QPushButton("Add Protein")
        self.add.setCheckable(True)
        self.add.setToolTip("While on, a click inside the candidate outline adds a protein of nominal size there.")
        self.remove = QPushButton("Remove Protein")
        self.remove.setToolTip("Remove the selected protein (Delete).")
        for widget in (self.previous, self.next, self.fit, self.show_overlays):
            controls.addWidget(widget)
        controls.addStretch()
        controls.addWidget(self.add)
        controls.addWidget(self.remove)
        layout.addLayout(controls)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.canvas = AutomaticProteinsCanvas()
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(("Candidate / protein", "Proteins", "Center (px)", "Area (px)"))
        self.tree.setAccessibleName("Detected proteins")
        self.tree.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        right_layout.addWidget(self.tree, 1)
        self.selection_status = QLabel("Select a candidate.")
        self.selection_status.setWordWrap(True)
        self.selection_status.setTextFormat(Qt.TextFormat.PlainText)
        right_layout.addWidget(self.selection_status)
        splitter.addWidget(self.canvas)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([500, 500])
        layout.addWidget(splitter, 1)
        self.show_overlays.toggled.connect(self.canvas.set_overlays_visible)
        self.fit.clicked.connect(self.canvas.fit)
        for widget in (self.tree, self.canvas):
            shortcut = QShortcut(QKeySequence("Delete"), widget)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(self.remove.click)
        self.set_busy(False)

    def set_busy(self, busy):
        for widget in (self.scan_size, self.detect, self.export):
            widget.setEnabled(not busy)
