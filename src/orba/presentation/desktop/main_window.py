from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCloseEvent, QShortcut, QKeySequence, QPainterPath, QPolygonF, QIcon
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStatusBar,
    QStyle,
    QTabWidget,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from orba.presentation.desktop.image_view import (
    ImageDisplayResult,
    ImageView,
)
from orba.presentation.desktop.candidate_preview import (
    CandidatePreview,
)
from orba.presentation.desktop.alignment_view import AlignmentView
from orba.presentation.desktop.shape_reference_view import ShapeReferenceView
from orba.presentation.desktop.protein_analysis_view import ProteinAnalysisView
from orba.presentation.desktop.segmentation_notice import SegmentationNoticePanel
from orba.presentation.desktop.help_dialog import WorkflowHelpDialog, workflow_help_button
from orba.presentation.desktop.view_models import (
    AnalysisState,
    CurrentSegmentationResultViewData,
    FolderRegistrationSummarySeverity,
    FolderRegistrationSummaryViewData,
    ImageListItemViewData,
    SegmentationCandidateViewData,
    SegmentationConfigurationViewData,
    SamConnectionState,
    SamConnectionViewData,
    SamExemplarBox,
    SamExemplarRefinement,
    SelectedImageViewData,
)


class MainWindow(QMainWindow):
    connect_requested = Signal()
    create_project_requested = Signal()
    register_image_requested = Signal(str)
    register_folder_requested = Signal(str)
    remove_image_requested = Signal(str)
    remove_all_images_requested = Signal()
    refresh_requested = Signal()
    relocate_missing_images_requested = Signal()
    run_segmentation_requested = Signal()
    sam_exemplar_context_changed = Signal(str)
    sam_exemplar_drawn = Signal(object, str, int)
    segmentation_notice_dismissed = Signal()
    segmentation_notice_action_requested = Signal()
    save_overlay_image_requested = Signal()
    overlay_visibility_changed = Signal(bool)
    strategy_changed = Signal(str)
    image_selected = Signal(object)
    candidate_selection_requested = Signal(str)
    previous_candidate_requested = Signal()
    next_candidate_requested = Signal()
    sam_connection_requested = Signal()
    remove_candidate_requested = Signal()
    add_points_requested = Signal()
    refine_points_requested = Signal()
    split_candidate_requested = Signal()
    cancel_split_requested = Signal()
    prompt_point_requested = Signal(float, float, int)
    correction_box_requested = Signal(object)
    remove_prompt_requested = Signal(int)
    clear_prompts_requested = Signal()
    cancel_points_requested = Signal()
    retry_points_requested = Signal()
    accept_points_requested = Signal()
    proposal_selected = Signal(int)
    point_roi_changed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("mainWindow")
        self.setWindowTitle("ORBA")
        self.resize(1280, 760)
        self._is_connected = False
        self.diagnostic_log_directory = ""
        self.workflow_help = None
        self.project_opening_active = False
        self._is_browsing_busy = False
        self._has_selected_image = False
        self._has_registered_images = False
        self._has_current_result = False
        self._current_sam_backend: str | None = None
        self._point_active = False
        self._split_active = False
        self._split_saving = False
        self._point_can_accept = False
        self._overlay_available = False
        self._save_overlay_available = False
        self._analysis_state = AnalysisState.NOT_ANALYZED
        self._sam_connection = SamConnectionViewData(
            SamConnectionState.DISCONNECTED
        )
        self._connected_project_path: Path | None = None
        self._last_registration_directory: Path | None = None
        self._sam_exemplar_revision = 0
        self._sam_exemplar_refinement: SamExemplarRefinement | None = None
        self._initial_splitter_layout_applied = False
        self._candidates_by_id: dict[str, SegmentationCandidateViewData] = {}
        self._candidate_list_items_by_id: dict[str, QListWidgetItem] = {}

        self._build_ui()
        self._connect_local_signals()
        self._apply_initial_state()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._initial_splitter_layout_applied:
            self._initial_splitter_layout_applied = True
            if self.width() < 1100:
                # Keep room for scientific canvases with the wider sidebar.
                # Apply once: subsequent user splitter choices remain intact.
                available = self.main_splitter.width() - 2*self.main_splitter.handleWidth()
                self.main_splitter.setSizes([260, max(340, available-580), 320])

    def _build_ui(self) -> None:
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setObjectName("mainSplitter")
        self.main_splitter.addWidget(self._build_left_panel())
        self.main_splitter.addWidget(self._build_center_panel())
        self.main_splitter.addWidget(self._build_right_panel())
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setSizes([300, 650, 420])
        self.setCentralWidget(self.main_splitter)

        status_bar = QStatusBar(self)
        status_bar.setObjectName("applicationStatusBar")
        self.setStatusBar(status_bar)
        self.split_progress = QProgressBar()
        self.split_progress.setRange(0, 0)
        self.split_progress.setFixedWidth(100)
        self.split_progress.setTextVisible(False)
        self.cancel_split_button = QPushButton("Cancel")
        status_bar.addPermanentWidget(self.split_progress)
        status_bar.addPermanentWidget(self.cancel_split_button)
        self.split_progress.hide()
        self.cancel_split_button.hide()

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("leftPanel")
        panel.setMinimumWidth(260)
        # panel.setMaximumWidth(170)
        layout = QVBoxLayout(panel)

        project_group = QGroupBox("Project")
        project_layout = QVBoxLayout(project_group)
        self.database_path_display = QLineEdit("Not connected")
        self.database_path_display.setObjectName("databasePathDisplay")
        self.database_path_display.setReadOnly(True)
        project_layout.addWidget(self.database_path_display)

        button_row = QHBoxLayout()
        self.connect_button = QPushButton("Open Project…")
        self.connect_button.setObjectName("connectButton")
        self.create_project_button = QPushButton("Create Project")
        self.create_project_button.setObjectName("createProjectButton")
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setObjectName("refreshButton")
        button_row.addWidget(self.connect_button)
        button_row.addWidget(self.create_project_button)
        project_layout.addLayout(button_row)
        project_layout.addWidget(self.refresh_button)

        registration_row = QHBoxLayout()
        self.register_image_button = QPushButton("Register Image…")
        self.register_image_button.setObjectName("registerImageButton")
        self.register_folder_button = QPushButton("Register Folder…")
        self.register_folder_button.setObjectName("registerFolderButton")
        registration_row.addWidget(self.register_image_button)
        registration_row.addWidget(self.register_folder_button)
        project_layout.addLayout(registration_row)
        self.relocate_missing_images_button = QPushButton("Relocate Missing Images…")
        self.relocate_missing_images_button.setObjectName("relocateMissingImagesButton")
        self.relocate_missing_images_button.clicked.connect(self.relocate_missing_images_requested)
        project_layout.addWidget(self.relocate_missing_images_button)
        self.relocate_missing_images_button.hide()
        layout.addWidget(project_group)

        images_group = QGroupBox("Registered Images")
        images_layout = QVBoxLayout(images_group)
        self.image_list = QListWidget()
        self.image_list.setObjectName("registeredImageList")
        images_layout.addWidget(self.image_list)
        self.remove_image_button = QPushButton("Remove from Project")
        self.remove_image_button.setObjectName("removeFromProjectButton")
        self.remove_image_button.setToolTip(
            "Removes the registration and its segmentation data from this "
            "project. The original image file is not deleted."
        )
        self.remove_all_images_button = QPushButton("Remove all")
        self.remove_all_images_button.setObjectName("removeAllImagesButton")
        self.remove_all_images_button.setToolTip(
            "Removes every image registration and its analysis data from this "
            "project. Original image files are kept."
        )
        removal_row = QHBoxLayout()
        removal_row.addWidget(self.remove_image_button)
        removal_row.addWidget(self.remove_all_images_button)
        images_layout.addLayout(removal_row)
        layout.addWidget(images_group, 1)

        self.candidates_group = QGroupBox("Candidates")
        candidates_layout = QVBoxLayout(self.candidates_group)
        self.candidate_list = QListWidget()
        self.candidate_list.setObjectName("segmentationCandidateList")
        candidates_layout.addWidget(self.candidate_list)
        self.add_points_button = QPushButton("Add DNAO (A)")
        self.add_points_button.setObjectName("addWithSamButton")
        self.add_points_button.setCheckable(True)
        self.add_points_button.setShortcut("a")
        self.split_candidate_button = QPushButton("Split DNAO (S)")
        self.split_candidate_button.setObjectName("splitCandidateButton")
        self.split_candidate_button.setShortcut("s")
        self.split_candidate_button.setToolTip("Click inside each DNAO to split the selected candidate.")
        candidates_layout.addWidget(self.add_points_button)
        candidates_layout.addWidget(self.split_candidate_button)
        self.remove_candidate_button = QPushButton("Remove Candidate… (D)")
        self.remove_candidate_button.setObjectName("removeCandidateButton")
        self.remove_candidate_button.setShortcut("d")
        candidates_layout.addWidget(self.remove_candidate_button)
        navigation_layout = QHBoxLayout()
        self.previous_candidate_button = QPushButton("Previous (<--)")
        self.previous_candidate_button.setObjectName("previousCandidateButton")
        self.previous_candidate_button.setShortcut(QKeySequence(Qt.Key.Key_Left))
        self.next_candidate_button = QPushButton("Next (-->)")
        self.next_candidate_button.setObjectName("nextCandidateButton")
        self.next_candidate_button.setShortcut(QKeySequence(Qt.Key.Key_Right))
        navigation_layout.addWidget(self.previous_candidate_button)
        navigation_layout.addWidget(self.next_candidate_button)
        candidates_layout.addLayout(navigation_layout)
        layout.addWidget(self.candidates_group, 1)
        return panel

    def _build_center_panel(self) -> QWidget:
        self.center_tabs = QTabWidget()
        self.center_tabs.setObjectName("centerPanel")
        self.center_tabs.addTab(self._build_segmentation_panel(), "Segmentation")
        self.alignment_view = AlignmentView()
        self.center_tabs.addTab(self._scrollable_workflow(self.alignment_view), "Alignment")
        self.shape_reference_view = ShapeReferenceView()
        self.center_tabs.addTab(self._scrollable_workflow(self.shape_reference_view), "Shape && Binding Sites")
        self.protein_analysis_view = ProteinAnalysisView()
        self.center_tabs.addTab(self._scrollable_workflow(self.protein_analysis_view), "Particle Analysis")
        self.protein_analysis_view.automatic_occupancy.help_button.clicked.connect(lambda: self.show_workflow_help("protein"))
        for view, topic in ((self.alignment_view, "alignment"), (self.shape_reference_view, "shape"), (self.protein_analysis_view, "protein")):
            view.help_button.clicked.connect(lambda checked=False, topic=topic: self.show_workflow_help(topic))
        help_shortcut = QShortcut(QKeySequence("F1"), self)
        help_shortcut.activated.connect(lambda: self.show_workflow_help())
        return self.center_tabs

    def show_workflow_help(self, topic=None):
        if topic is None:
            topic = ("segmentation", "alignment", "shape", "protein")[self.center_tabs.currentIndex()]
        if self.workflow_help is None:
            self.workflow_help = WorkflowHelpDialog(self)
        self.workflow_help.show_topic(topic)

    @staticmethod
    def _scrollable_workflow(view):
        # Wide inactive pages must not force the segmentation window off screen.
        # Wheel events accepted by the child canvases remain with those canvases.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(view)
        return scroll

    def _build_segmentation_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("segmentationPanel")
        layout = QVBoxLayout(panel)
        header = QHBoxLayout()
        header.addWidget(QLabel("Segmentation"), 1)
        self.segmentation_help_button = workflow_help_button(panel)
        self.segmentation_help_button.clicked.connect(lambda: self.show_workflow_help("segmentation"))
        header.addWidget(self.segmentation_help_button)
        layout.addLayout(header)
        self.segmentation_notice = SegmentationNoticePanel()
        self.segmentation_notice.dismissed.connect(self.segmentation_notice_dismissed)
        self.segmentation_notice.action_requested.connect(self.segmentation_notice_action_requested)
        layout.addWidget(self.segmentation_notice)
        self.image_view = ImageView()
        self.overlay_checkbox = QCheckBox("Show all candidates")
        self.overlay_checkbox.setObjectName("overlayVisibilityCheckBox")
        self.fit_to_view_button = QPushButton("Fit to View")
        self.fit_to_view_button.setObjectName("fitImageToViewButton")

        image_controls = QHBoxLayout()
        image_controls.addWidget(self.overlay_checkbox)
        image_controls.addStretch(1)
        image_controls.addWidget(self.fit_to_view_button)
        image_frame = QWidget()
        frame_layout = QVBoxLayout(image_frame)
        frame_layout.setContentsMargins(0, 0, 0, 0)
        frame_layout.addWidget(self.image_view, 1)
        layout.addWidget(image_frame, 1)
        layout.addLayout(image_controls)
        self.point_group = QGroupBox("Add DNAO — temporary preview")
        point_layout = QVBoxLayout(self.point_group)
        tool_row = QHBoxLayout()
        self.point_label_selector = QComboBox()
        self.point_label_selector.addItem("Positive (+)", 1)
        self.point_label_selector.addItem("Negative (×)", 0)
        self.point_roi_selector = QComboBox()
        self.point_roi_selector.addItem("Automatic scan ROI", "automatic")
        self.point_roi_selector.addItem("Full image", "full_image")
        tool_row.addWidget(self.point_label_selector)
        tool_row.addWidget(self.point_roi_selector)
        point_layout.addLayout(tool_row)
        self.point_help = QLabel("Click a missed object. Shift-click excludes a region. Middle-drag or Space+drag pans.")
        self.point_help.setWordWrap(True)
        point_layout.addWidget(self.point_help)
        self.prompt_list = QListWidget()
        self.prompt_list.setMaximumHeight(80)
        point_layout.addWidget(self.prompt_list)
        self.proposal_selector = QComboBox()
        self.proposal_selector.setObjectName("pointProposalSelector")
        point_layout.addWidget(self.proposal_selector)
        buttons = QGridLayout()
        self.remove_prompt_button = QPushButton("Remove point")
        self.clear_prompts_button = QPushButton("Clear")
        self.retry_points_button = QPushButton("Retry")
        self.accept_points_button = QPushButton("Accept")
        self.accept_points_button.setObjectName("acceptPointCandidateButton")
        self.refine_points_button = QPushButton("Refine Selection")
        self.cancel_points_button = QPushButton("Cancel")
        for index, button in enumerate((self.remove_prompt_button, self.clear_prompts_button, self.retry_points_button,
                                        self.accept_points_button, self.refine_points_button, self.cancel_points_button)):
            buttons.addWidget(button, index // 3, index % 3)
        point_layout.addLayout(buttons)
        self.point_group.hide()
        layout.addWidget(self.point_group)

        return panel

    def _build_right_panel(self) -> QScrollArea:
        contents = QWidget()
        contents.setObjectName("rightPanel")
        layout = QVBoxLayout(contents)
        layout.addWidget(self._build_metadata_group())
        layout.addWidget(self._build_settings_group())
        layout.addWidget(self._build_result_group())
        layout.addWidget(self._build_candidate_detail_group())
        layout.addStretch(1)

        scroll_area = QScrollArea()
        scroll_area.setObjectName("rightPanelScrollArea")
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(contents)
        scroll_area.setMinimumWidth(320)
        for form in contents.findChildren(QFormLayout):
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        return scroll_area

    def _build_metadata_group(self) -> QGroupBox:
        group = QGroupBox("Selected Image")
        form = QFormLayout(group)
        self.image_name_display = self._read_only_field("imageNameDisplay")
        self.image_dimensions_display = self._read_only_field("imageDimensionsDisplay")
        form.addRow("Name", self.image_name_display)
        form.addRow("Dimensions", self.image_dimensions_display)
        return group

    def _build_settings_group(self) -> QGroupBox:
        group = QGroupBox("Analysis")
        form = QFormLayout(group)
        self._segmentation_form = form

        self.development_notice_label = QLabel(
            "Development mock result — not scientific analysis"
        )
        self.development_notice_label.setObjectName("developmentMockNotice")
        self.development_notice_label.setWordWrap(True)
        form.addRow(self.development_notice_label)

        self.strategy_selector = QComboBox()
        self.strategy_selector.setObjectName("strategySelector")
        self.strategy_selector.addItem(
            "Mock (development)", "mock"
        )
        self.strategy_selector.addItem("SAM", "sam")
        self.sam_point_grid_selector = QComboBox()
        self.sam_point_grid_selector.setObjectName("samPointGridSelector")
        self.sam_point_grid_selector.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.sam_point_grid_selector.setMinimumContentsLength(16)
        for side, label in ((16, "Fast"), (32, "Standard"), (64, "Detailed"), (128, "Very Detailed")):
            self.sam_point_grid_selector.addItem(f"{side} × {side} — {label} ({side ** 2:,} prompts)", side)
        self.sam_point_grid_selector.setCurrentIndex(
            self.sam_point_grid_selector.findData(SegmentationConfigurationViewData.sam_points_per_side)
        )
        self.sam_point_grid_selector.setToolTip(
            "A denser grid may recover smaller or missed structures, but takes longer to process."
        )
        self.afm_scan_region_selector = QComboBox()
        self.afm_scan_region_selector.setObjectName("afmScanRegionSelector")
        self.afm_scan_region_selector.addItem(
            "Automatic (detect scan region)", "automatic"
        )
        self.afm_scan_region_selector.addItem(
            "Full image (no cropping)", "full_image"
        )
        self.afm_scan_region_selector.setToolTip(
            "Full image uses the entire export, including any labels or colorbars. "
            "Choose it when the entire image contains the AFM scan. "
            "Transparency is flattened onto black for SAM input."
        )
        self.sam_connection_widget = QWidget()
        sam_connection_layout = QHBoxLayout(self.sam_connection_widget)
        sam_connection_layout.setContentsMargins(0, 0, 0, 0)
        self.sam_connection_display = self._read_only_field(
            "samConnectionDisplay", "Not connected"
        )
        self.sam_connection_display.setMinimumWidth(self.fontMetrics().horizontalAdvance("Not connected") + 20)
        self.sam_connection_button = QPushButton("SAM Connection…")
        self.sam_connection_button.setObjectName("samConnectionButton")
        sam_connection_layout.addWidget(self.sam_connection_display, 1)
        sam_connection_layout.addWidget(self.sam_connection_button)

        self.run_segmentation_button = QPushButton("Run Segmentation")
        self.run_segmentation_button.setObjectName("runSegmentationButton")
        self.exemplar_controls = QWidget()
        exemplar_layout = QVBoxLayout(self.exemplar_controls)
        exemplar_layout.setContentsMargins(0, 0, 0, 0)
        exemplar_edit_layout = QHBoxLayout()
        exemplar_layout.addLayout(exemplar_edit_layout)
        self.draw_exemplar_button = QPushButton("Draw exemplar")
        self.draw_exemplar_button.setObjectName("drawExemplarButton")
        self.clear_exemplar_button = QPushButton("Clear")
        self.clear_exemplar_button.setObjectName("clearExemplarButton")
        exemplar_edit_layout.addWidget(self.draw_exemplar_button)
        exemplar_edit_layout.addWidget(self.clear_exemplar_button)
        self.restore_original_exemplar_button = QPushButton("Restore original")
        self.restore_original_exemplar_button.setObjectName("restoreOriginalExemplarButton")
        exemplar_layout.addWidget(self.restore_original_exemplar_button, alignment=Qt.AlignmentFlag.AlignLeft)

        form.addRow("Strategy", self.strategy_selector)
        form.addRow("SAM", self.sam_connection_widget)
        form.addRow("SAM Point Grid", self.sam_point_grid_selector)
        form.addRow("SAM3 Exemplar", self.exemplar_controls)
        form.addRow("AFM Scan Region", self.afm_scan_region_selector)
        form.addRow(self.run_segmentation_button)

        return group

    def _build_result_group(self) -> QGroupBox:
        group = QGroupBox("Current Analysis Result")
        layout = QVBoxLayout(group)
        form = QFormLayout()
        self.job_status_display = self._read_only_field("jobStatusDisplay", "Not analyzed")
        self.candidate_count_display = self._read_only_field("candidateCountDisplay", "—")
        form.addRow("Status", self.job_status_display)
        form.addRow("Candidates", self.candidate_count_display)
        layout.addLayout(form)

        self.save_overlay_image_button = QPushButton("Save Overlay Image As…")
        self.save_overlay_image_button.setObjectName("saveOverlayImageButton")
        self.save_overlay_image_button.setToolTip(
            "Saves the generated segmentation overlay PNG only. Candidate data "
            "remains in the project; current selection highlighting and visibility "
            "are not captured."
        )
        layout.addWidget(self.save_overlay_image_button)
        return group

    def _build_candidate_detail_group(self) -> QGroupBox:
        group = QGroupBox("Selected Candidate")
        layout = QVBoxLayout(group)
        self.candidate_preview = CandidatePreview()
        layout.addWidget(self.candidate_preview)

        form = QFormLayout()
        self.candidate_position_display = self._read_only_field(
            "candidatePositionDisplay"
        )
        self.selected_candidate_confidence_display = self._read_only_field(
            "selectedCandidateConfidenceDisplay"
        )
        form.addRow("Candidate", self.candidate_position_display)
        form.addRow("Confidence", self.selected_candidate_confidence_display)
        layout.addLayout(form)
        return group

    def _connect_local_signals(self) -> None:
        self.draw_exemplar_button.clicked.connect(self.image_view.start_exemplar_drawing)
        self.clear_exemplar_button.clicked.connect(lambda: self.show_sam_exemplar(None))
        self.restore_original_exemplar_button.clicked.connect(self._restore_original_exemplar)
        self.image_view.exemplar_changed.connect(self._update_browsing_controls)
        self.image_view.exemplar_drawing_changed.connect(self._exemplar_drawing_changed)
        self.image_view.exemplar_drawn.connect(self._exemplar_drawn)
        self.afm_scan_region_selector.currentIndexChanged.connect(self._refresh_sam_exemplar)
        self.add_points_button.clicked.connect(self._on_add_points_clicked)
        self.refine_points_button.clicked.connect(self.refine_points_requested.emit)
        self.split_candidate_button.clicked.connect(self.split_candidate_requested.emit)
        self.cancel_split_button.clicked.connect(self.cancel_split_requested.emit)
        self.center_tabs.currentChanged.connect(self._on_center_tab_changed)
        self.image_view.point_clicked.connect(self.prompt_point_requested.emit)
        self.image_view.correction_box_drawn.connect(self.correction_box_requested.emit)
        self.cancel_points_button.clicked.connect(self.cancel_points_requested.emit)
        self.clear_prompts_button.clicked.connect(self.clear_prompts_requested.emit)
        self.retry_points_button.clicked.connect(self.retry_points_requested.emit)
        self.accept_points_button.clicked.connect(self.accept_points_requested.emit)
        self.remove_prompt_button.clicked.connect(lambda: self.remove_prompt_requested.emit(self.prompt_list.currentRow()))
        self.proposal_selector.currentIndexChanged.connect(self.proposal_selected.emit)
        self.point_label_selector.currentIndexChanged.connect(
            lambda: self.image_view.set_point_mode(self._point_active, self.point_label_selector.currentData()))
        self.point_roi_selector.currentIndexChanged.connect(
            lambda: self.point_roi_changed.emit(self.point_roi_selector.currentData()))
        escape = QShortcut(QKeySequence("Escape"), self)
        def escape_pressed():
            if self.image_view.correction_box_drawing and self._point_active:
                self.cancel_points_requested.emit()
            elif self.image_view.correction_box_drawing and self._split_active:
                self.cancel_split_requested.emit()
            elif self.image_view.exemplar_drawing:
                self.image_view.cancel_exemplar_drawing()
            elif self.center_tabs.currentIndex() == 2:
                self.shape_reference_view.canvas.cancel_drag()
            elif self._point_active:
                self.cancel_points_requested.emit()
            elif self._split_active:
                self.cancel_split_requested.emit()
        escape.activated.connect(escape_pressed)
        backspace = QShortcut(QKeySequence("Backspace"), self.image_view)
        backspace.setContext(Qt.ShortcutContext.WidgetShortcut)
        backspace.activated.connect(lambda: self.remove_prompt_requested.emit(-1) if self._point_active else None)
        delete_prompt = QShortcut(QKeySequence("Delete"), self.prompt_list)
        delete_prompt.setContext(Qt.ShortcutContext.WidgetShortcut)
        delete_prompt.activated.connect(lambda: self.remove_prompt_requested.emit(self.prompt_list.currentRow()))
        self.remove_candidate_button.clicked.connect(self.remove_candidate_requested.emit)
        for widget in (self.candidate_list, self.image_view):
            shortcut = QShortcut(QKeySequence("Delete"), widget)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(lambda: self.remove_candidate_button.click())
        self.connect_button.clicked.connect(self.connect_requested.emit)
        self.create_project_button.clicked.connect(self.create_project_requested.emit)
        self.register_image_button.clicked.connect(self._choose_image_for_registration)
        self.register_folder_button.clicked.connect(
            self._choose_folder_for_registration
        )
        self.remove_image_button.clicked.connect(
            self._confirm_remove_current_image
        )
        self.remove_all_images_button.clicked.connect(self._confirm_remove_all_images)
        self.refresh_button.clicked.connect(self.refresh_requested.emit)
        self.run_segmentation_button.clicked.connect(
            self._run_segmentation_clicked
        )
        self.sam_connection_button.clicked.connect(
            self.sam_connection_requested.emit
        )
        self.save_overlay_image_button.clicked.connect(
            self.save_overlay_image_requested.emit
        )
        self.overlay_checkbox.toggled.connect(self.overlay_visibility_changed.emit)
        self.fit_to_view_button.clicked.connect(self.image_view.fit_to_view)
        self.strategy_selector.currentTextChanged.connect(self._on_strategy_changed)
        self.image_list.currentItemChanged.connect(self._on_current_image_changed)
        self.candidate_list.currentItemChanged.connect(
            self._on_current_candidate_changed
        )
        self.image_view.candidate_clicked.connect(
            self.candidate_selection_requested.emit
        )
        self.previous_candidate_button.clicked.connect(
            self.previous_candidate_requested.emit
        )
        self.next_candidate_button.clicked.connect(
            self.next_candidate_requested.emit
        )

    def _apply_initial_state(self) -> None:
        for control in (
            self.register_image_button,
            self.register_folder_button,
            self.remove_image_button,
            self.remove_all_images_button,
            self.refresh_button,
            self.relocate_missing_images_button,
            self.image_list,
            self.candidate_list,
            self.previous_candidate_button,
            self.next_candidate_button,
            self.overlay_checkbox,
            self.fit_to_view_button,
            self.run_segmentation_button,
            self.save_overlay_image_button,
        ):
            control.setEnabled(False)

        self.statusBar().showMessage("Not connected")
        self._show_empty_candidate_list("No current result.")
        self._update_segmentation_controls()

    def read_segmentation_run_configuration(
        self,
    ) -> SegmentationConfigurationViewData:
        strategy_name = str(self.strategy_selector.currentData())
        exemplar = self._using_sam3_exemplar()
        return SegmentationConfigurationViewData.with_defaults(
            strategy_name=strategy_name,
            sam_server_url=self._sam_connection.server_url if strategy_name == "sam" else None,
            sam_roi_mode=str(self.afm_scan_region_selector.currentData()) if strategy_name == "sam" else "automatic",
            sam_points_per_side=self.sam_point_grid_selector.currentData(),
            sam_exemplar_box=self.image_view.exemplar_box if exemplar else None,
            sam_exemplar_refinement=self._sam_exemplar_refinement if exemplar else None,
        )

    def set_browsing_busy(self, is_busy: bool) -> None:
        self._is_browsing_busy = is_busy
        self.segmentation_notice.action.setEnabled(not is_busy)
        self._update_browsing_controls()

    def show_connected_project(self, path_text: str) -> None:
        self._is_connected = True
        self._connected_project_path = Path(path_text)
        self.database_path_display.setText(path_text)
        self._update_browsing_controls()

    def show_disconnected(self) -> None:
        self._is_connected = False
        self._connected_project_path = None
        self._has_selected_image = False
        self._has_registered_images = False
        self.database_path_display.setText("Not connected")
        self.image_list.clear()
        self.clear_current_segmentation_result()
        self._update_browsing_controls()

    def show_registered_images(self, items: tuple[ImageListItemViewData, ...]) -> None:
        self._has_registered_images = bool(items)
        previous_block_state = self.image_list.blockSignals(True)
        try:
            self.image_list.clear()
            if not items:
                placeholder = QListWidgetItem("No registered images.")
                placeholder.setFlags(
                    placeholder.flags()
                    & ~Qt.ItemFlag.ItemIsSelectable
                    & ~Qt.ItemFlag.ItemIsEnabled
                )
                self.image_list.addItem(placeholder)
                return

            for item_data in items:
                item = QListWidgetItem(item_data.display_text)
                item.setData(Qt.ItemDataRole.UserRole, item_data.image_id)
                if item_data.tooltip_text is not None:
                    item.setToolTip(item_data.tooltip_text)
                self.image_list.addItem(item)
        finally:
            self.image_list.blockSignals(previous_block_state)
            self._update_browsing_controls()

    def select_registered_image(self, image_id: str) -> bool:
        for row in range(self.image_list.count()):
            item = self.image_list.item(row)
            if (
                item.data(Qt.ItemDataRole.UserRole) == image_id
                and item.flags() & Qt.ItemFlag.ItemIsSelectable
                and item.flags() & Qt.ItemFlag.ItemIsEnabled
            ):
                self.image_list.setCurrentItem(item)
                return True
        return False

    def clear_image_selection(self) -> None:
        self.image_list.clearSelection()
        self.image_list.setCurrentItem(None)

    def show_selected_image(self, details: SelectedImageViewData) -> None:
        self._has_selected_image = True
        self.image_name_display.setText(details.display_name)
        self.image_dimensions_display.setText(details.dimensions_text)
        self.image_name_display.setToolTip(details.source_path_text)
        self._update_browsing_controls()

    def clear_selected_image(self) -> None:
        self._has_selected_image = False
        for field in (
            self.image_name_display,
            self.image_dimensions_display,
        ):
            field.setText("—")
            field.setToolTip("")
        self._update_browsing_controls()

    def show_source_image(self, path: str) -> None:
        result = self.image_view.show_image(path)
        self.candidate_preview.set_source_image(path)
        self.fit_to_view_button.setEnabled(
            result is ImageDisplayResult.DISPLAYED
        )
        if result is ImageDisplayResult.DISPLAYED:
            self.statusBar().showMessage("Selected image displayed.")
        elif result is ImageDisplayResult.MISSING:
            self.statusBar().showMessage(
                "The registered source image is missing at its stored location."
            )
        else:
            self.statusBar().showMessage("The source image could not be displayed.")
        self._refresh_sam_exemplar()

    def clear_image_display(self) -> None:
        self.image_view.show_empty_state()
        self.show_sam_exemplar(None)
        self.candidate_preview.clear_source()
        self.fit_to_view_button.setEnabled(False)
        self._update_browsing_controls()

    def set_analysis_state(self, state: AnalysisState) -> None:
        self._analysis_state = state
        status_text = {
            AnalysisState.NOT_ANALYZED: "Not analyzed",
            AnalysisState.ANALYZING: (
                "Analyzing… previous completed result shown"
                if self._has_current_result
                else "Analyzing…"
            ),
            AnalysisState.READY: "Analysis ready",
            AnalysisState.FAILED: "Analysis failed",
        }[state]
        self.job_status_display.setText(status_text)
        self._update_browsing_controls()

    def show_current_segmentation_result(
        self, result: CurrentSegmentationResultViewData
    ) -> None:
        self._has_current_result = True
        self._current_sam_backend = result.sam_backend
        self.candidate_count_display.setText(result.candidate_count_text)
        self._replace_candidates(result.candidates)
        self._update_browsing_controls()

    def select_candidate(self, candidate_id: str | None) -> bool:
        candidate = (
            self._candidates_by_id.get(candidate_id)
            if candidate_id is not None
            else None
        )
        if candidate_id is not None and candidate is None:
            return False

        list_item = (
            self._candidate_list_items_by_id.get(candidate_id)
            if candidate_id is not None
            else None
        )
        if candidate_id is not None and list_item is None:
            return False

        previous_block_state = self.candidate_list.blockSignals(True)
        try:
            self.candidate_list.setCurrentItem(list_item)
        finally:
            self.candidate_list.blockSignals(previous_block_state)

        if list_item is not None:
            self.candidate_list.scrollToItem(
                list_item,
                QAbstractItemView.ScrollHint.EnsureVisible,
            )
        self._show_selected_candidate(candidate)
        self._update_browsing_controls()
        return True

    def clear_current_segmentation_result(self) -> None:
        self._has_current_result = False
        self._current_sam_backend = None
        self._save_overlay_available = False
        self._candidates_by_id.clear()
        self._candidate_list_items_by_id.clear()
        self.image_view.clear_candidates()
        self._show_empty_candidate_list("No current result.")
        self._clear_candidate_details()
        for field in (
            self.candidate_count_display,
        ):
            field.setText("—")
            field.setToolTip("")
        self._update_browsing_controls()

    def set_overlay_available(self, is_available: bool) -> None:
        self._overlay_available = is_available
        self._update_browsing_controls()

    def set_overlay_visible(self, is_visible: bool) -> None:
        previous = self.overlay_checkbox.blockSignals(True)
        try:
            self.overlay_checkbox.setChecked(is_visible)
        finally:
            self.overlay_checkbox.blockSignals(previous)
        self.image_view.set_unselected_candidates_visible(is_visible)

    def set_save_overlay_available(self, is_available: bool) -> None:
        self._save_overlay_available = is_available
        self._update_browsing_controls()

    def show_connection_error(self, message: str) -> None:
        QMessageBox.critical(self, "Project Connection Error", message)
        self.statusBar().showMessage("Project connection failed")

    def show_browsing_error(self, message: str) -> None:
        self.statusBar().showMessage(message)

    def show_segmentation_notice(self, notice) -> None:
        if notice and self.diagnostic_log_directory:
            notice = replace(notice, details=notice.details + "\nLocal SAM log directory: " + self.diagnostic_log_directory + "/sam")
        self.segmentation_notice.show_notice(notice)
        badge = self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxCritical) if notice and notice.severity == "error" else QIcon()
        self.center_tabs.setTabIcon(0, badge)
        self.center_tabs.setTabToolTip(0, notice.message if notice else "")

    def show_status_message(self, message: str) -> None:
        self.statusBar().showMessage(message)

    def set_sam_connection(self, connection: SamConnectionViewData) -> None:
        used_exemplar = self._using_sam3_exemplar()
        previous = self._sam_connection
        self._sam_connection = connection
        if connection.state is SamConnectionState.CONNECTED:
            endpoint = _sam_endpoint_text(connection.server_url)
            display = f"Connected — {endpoint}"
            if connection.backend == "sam3":
                display = f"SAM 3.1 — {endpoint}"
            self.sam_connection_display.setText(display)
        elif connection.state is SamConnectionState.CHECKING:
            self.sam_connection_display.setText("Checking…")
        elif connection.state is SamConnectionState.STARTING_LOCAL:
            self.sam_connection_display.setText("Starting local SAM…")
        elif connection.state is SamConnectionState.FAILED:
            self.sam_connection_display.setText("Connection failed")
        else:
            self.sam_connection_display.setText("Not connected")
        tooltip_parts = [
            value
            for value in (
                connection.server_url,
                connection.model_name,
                connection.detail,
            )
            if value
        ]
        self.sam_connection_display.setToolTip("\n".join(tooltip_parts))
        if used_exemplar != self._using_sam3_exemplar() or (
            used_exemplar and (connection.server_url, connection.model_name, connection.backend)
            != (previous.server_url, previous.model_name, previous.backend)
        ):
            self._refresh_sam_exemplar()
        self._update_browsing_controls()

    def select_sam_strategy(self) -> None:
        self.strategy_selector.setCurrentIndex(
            self.strategy_selector.findData("sam")
        )

    def select_mock_strategy(self) -> None:
        self.strategy_selector.setCurrentIndex(
            self.strategy_selector.findData("mock")
        )

    def show_folder_registration_summary(
        self,
        summary: FolderRegistrationSummaryViewData,
    ) -> None:
        dialog = QMessageBox(self)
        dialog.setWindowTitle(summary.title)
        dialog.setText(summary.message)
        icons = {
            FolderRegistrationSummarySeverity.INFORMATION: QMessageBox.Icon.Information,
            FolderRegistrationSummarySeverity.WARNING: QMessageBox.Icon.Warning,
            FolderRegistrationSummarySeverity.ERROR: QMessageBox.Icon.Critical,
        }
        dialog.setIcon(icons[summary.severity])
        if summary.details_text:
            dialog.setDetailedText(summary.details_text)
        dialog.exec()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.project_opening_active:
            event.ignore()
            return
        if self._split_saving:
            event.ignore()
            self.statusBar().showMessage("Saving split. Wait for the save to finish before closing.")
            return
        guard = getattr(self, "shape_reference_close_guard", None)
        if guard is not None and not guard():
            event.ignore()
            return
        if self.alignment_view.saving:
            event.ignore()
            self.statusBar().showMessage("Saving orientation. Wait for the save to finish before closing.")
            return
        if self._point_active:
            if self.prompt_list.count() and not self.confirm_discard_point_draft():
                event.ignore()
                return
            self.cancel_points_requested.emit()
        if self._split_active:
            self.cancel_split_requested.emit()
        if self._analysis_state is AnalysisState.ANALYZING:
            event.ignore()
            self.statusBar().showMessage(
                "Analysis is still running. Wait for it to finish before closing."
            )
            return
        super().closeEvent(event)

    def _update_browsing_controls(self) -> None:
        self.connect_button.setEnabled(not self._is_browsing_busy)
        self.create_project_button.setEnabled(not self._is_browsing_busy)
        connected_and_idle = self._is_connected and not self._is_browsing_busy
        self.register_image_button.setEnabled(connected_and_idle)
        self.register_folder_button.setEnabled(connected_and_idle)
        self.refresh_button.setEnabled(connected_and_idle)
        self.relocate_missing_images_button.setEnabled(connected_and_idle and not self._point_active and not self._split_active)
        self.image_list.setEnabled(connected_and_idle)
        has_selection_and_idle = connected_and_idle and self._has_selected_image
        self.remove_image_button.setEnabled(has_selection_and_idle)
        self.remove_all_images_button.setEnabled(
            connected_and_idle and self._has_registered_images
        )
        self.run_segmentation_button.setEnabled(
            has_selection_and_idle and (
                not self._using_sam3_exemplar()
                or (self.image_view.exemplar_box is not None and not self.image_view.exemplar_drawing)
            )
        )
        self.save_overlay_image_button.setEnabled(
            has_selection_and_idle
            and self._has_current_result
            and self._save_overlay_available
        )
        self.overlay_checkbox.setEnabled(
            has_selection_and_idle
            and self._analysis_state is AnalysisState.READY
            and self._overlay_available
        )
        has_candidates_and_idle = (
            has_selection_and_idle
            and self._has_current_result
            and bool(self._candidates_by_id)
        )
        self.candidate_list.setEnabled(has_candidates_and_idle)
        self._update_candidate_navigation(has_candidates_and_idle)
        self._update_segmentation_controls()
        self.add_points_button.setEnabled(
            not self._is_browsing_busy and (
                self._point_active or (
                    connected_and_idle and self._has_current_result and not self._split_active
                    and self._sam_connection.state is SamConnectionState.CONNECTED
                    and (self._sam_connection.point_prompts_version == 1 or self._sam_connection.box_corrections_available)
                )
            )
        )
        self.add_points_button.setToolTip(
            "Draw a box around a missed DNAO."
            if self._sam_connection.box_corrections_available else
            "Add a missed object using positive/negative point prompts."
            if self._sam_connection.point_prompts_version == 1 else
            "Connect to a SAM server supporting corrections."
        )
        if self._sam_connection.box_corrections_available:
            self.split_candidate_button.setToolTip("Draw a box around each DNAO to split the selected candidate.")
        else:
            self.split_candidate_button.setToolTip("Split a merged candidate using two points.")
        if self._point_active or self._split_active:
            for control in (self.connect_button, self.create_project_button, self.refresh_button, self.register_image_button,
                            self.register_folder_button, self.remove_image_button,
                            self.remove_all_images_button, self.run_segmentation_button,
                            self.save_overlay_image_button, self.candidate_list, self.previous_candidate_button,
                            self.next_candidate_button, self.remove_candidate_button,
                            self.split_candidate_button, self.afm_scan_region_selector,
                            self.sam_point_grid_selector, self.sam_connection_button, self.strategy_selector):
                control.setEnabled(False)

    def _on_add_points_clicked(self) -> None:
        if self._point_active:
            self.cancel_points_requested.emit()
        else:
            self.add_points_requested.emit()
        self.add_points_button.setChecked(self._point_active)

    def _choose_image_for_registration(self) -> None:
        if not self._is_connected or self._is_browsing_busy:
            return

        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Register Image",
            self._registration_picker_initial_directory(),
            "Image files (*.png *.PNG *.tif *.TIF *.tiff *.TIFF)",
        )
        if path:
            self._last_registration_directory = Path(path).parent
            self.register_image_requested.emit(path)

    def _choose_folder_for_registration(self) -> None:
        if not self._is_connected or self._is_browsing_busy:
            return

        path = QFileDialog.getExistingDirectory(
            self,
            "Register Folder",
            self._registration_picker_initial_directory(),
        )
        if path:
            self._last_registration_directory = Path(path)
            self.register_folder_requested.emit(path)

    def _registration_picker_initial_directory(self) -> str:
        if self._last_registration_directory is not None:
            return str(self._last_registration_directory)
        if self._connected_project_path is not None:
            return str(self._connected_project_path.parent)
        return ""

    def _confirm_remove_current_image(self) -> None:
        if (
            not self._is_connected
            or self._is_browsing_busy
            or not self._has_selected_image
        ):
            return

        current = self.image_list.currentItem()
        if current is None:
            return
        image_id = current.data(Qt.ItemDataRole.UserRole)
        if not isinstance(image_id, str):
            return

        if self._confirm_image_removal(
            "Remove Image from Project?",
            f'Remove "{current.text()}" from this project?',
            "This permanently removes the image registration, all segmentation "
            "runs and candidates for this image, and generated project overlay "
            "files.\n\n"
            "The original image file will NOT be deleted.\n\n"
            "This action cannot be undone.",
            "Remove",
        ):
            self.remove_image_requested.emit(image_id)

    def _confirm_remove_all_images(self) -> None:
        if not self.remove_all_images_button.isEnabled():
            return

        if self._confirm_image_removal(
            "Remove All Images from Project?",
            "Remove all registered images from this project?",
            "This permanently removes every image registration, all associated "
            "analysis data, and generated project files.\n\n"
            "The original image files will be kept.\n\n"
            "This action cannot be undone.",
            "Remove all",
        ):
            self.remove_all_images_requested.emit()

    def _confirm_image_removal(
        self, title: str, message: str, details: str, remove_label: str
    ) -> bool:
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setWindowTitle(title)
        dialog.setText(message)
        dialog.setInformativeText(details)
        cancel_button = dialog.addButton(QMessageBox.StandardButton.Cancel)
        remove_button = dialog.addButton(
            remove_label, QMessageBox.ButtonRole.DestructiveRole
        )
        dialog.setDefaultButton(cancel_button)
        dialog.setEscapeButton(cancel_button)
        dialog.exec()
        return dialog.clickedButton() is remove_button

    def _on_current_image_changed(self, current: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
        if current is None:
            self.image_selected.emit(None)
            return

        image_id = current.data(Qt.ItemDataRole.UserRole)
        if isinstance(image_id, str):
            self.image_selected.emit(image_id)

    def _on_current_candidate_changed(
        self,
        current: QListWidgetItem | None,
        _previous: QListWidgetItem | None,
    ) -> None:
        candidate_id = (
            current.data(Qt.ItemDataRole.UserRole) if current is not None else None
        )
        if isinstance(candidate_id, str):
            self.candidate_selection_requested.emit(candidate_id)

    def _replace_candidates(
        self,
        candidates: tuple[SegmentationCandidateViewData, ...],
    ) -> None:
        self._candidates_by_id = {
            candidate.candidate_id: candidate for candidate in candidates
        }
        self.image_view.set_candidates(candidates)

        previous_block_state = self.candidate_list.blockSignals(True)
        try:
            self.candidate_list.clear()
            self._candidate_list_items_by_id.clear()
            if not candidates:
                self._add_candidate_placeholder("No candidates in current result.")
                self.candidate_list.setCurrentItem(None)
            else:
                for candidate in candidates:
                    item = QListWidgetItem(candidate.display_text)
                    item.setData(Qt.ItemDataRole.UserRole, candidate.candidate_id)
                    self.candidate_list.addItem(item)
                    self._candidate_list_items_by_id[candidate.candidate_id] = item
                self.candidate_list.setCurrentItem(None)
        finally:
            self.candidate_list.blockSignals(previous_block_state)
        self._show_selected_candidate(None)

    def _show_selected_candidate(
        self, candidate: SegmentationCandidateViewData | None
    ) -> None:
        if candidate is None:
            self.image_view.select_candidate(None)
            self._clear_candidate_details()
            return

        self.image_view.select_candidate(candidate.candidate_id)
        self.candidate_preview.show_candidate(candidate.contour_points)
        self.candidate_position_display.setText(
            f"Candidate {candidate.review_number} of {len(self._candidates_by_id)}"
        )
        self.selected_candidate_confidence_display.setText(
            candidate.confidence_text
        )

    def _clear_candidate_details(self) -> None:
        self.candidate_preview.clear_candidate("No candidate selected")
        for field in (
            self.candidate_position_display,
            self.selected_candidate_confidence_display,
        ):
            field.setText("—")
            field.setToolTip("")

    def _show_empty_candidate_list(self, message: str) -> None:
        self._candidate_list_items_by_id.clear()
        previous_block_state = self.candidate_list.blockSignals(True)
        try:
            self.candidate_list.clear()
            self._add_candidate_placeholder(message)
            self.candidate_list.setCurrentItem(None)
        finally:
            self.candidate_list.blockSignals(previous_block_state)

    def _add_candidate_placeholder(self, message: str) -> None:
        placeholder = QListWidgetItem(message)
        placeholder.setFlags(
            placeholder.flags()
            & ~Qt.ItemFlag.ItemIsSelectable
            & ~Qt.ItemFlag.ItemIsEnabled
        )
        self.candidate_list.addItem(placeholder)

    def _update_candidate_navigation(self, has_candidates_and_idle: bool) -> None:
        self.remove_candidate_button.setEnabled(has_candidates_and_idle)
        current_row = self.candidate_list.currentRow()
        self.previous_candidate_button.setEnabled(
            has_candidates_and_idle and current_row > 0
        )
        self.next_candidate_button.setEnabled(
            has_candidates_and_idle
            and 0 <= current_row < self.candidate_list.count() - 1
        )
        if hasattr(self, "split_candidate_button"):
            self.split_candidate_button.setEnabled(
                has_candidates_and_idle and self.candidate_list.currentItem() is not None
                and self.center_tabs.currentIndex() == 0
                and not self._point_active and not self._split_active
                and self._sam_connection.state is SamConnectionState.CONNECTED
                and (self._sam_connection.point_prompts_version == 1 or self._sam_connection.box_corrections_available)
            )

    def confirm_remove_candidate(self, candidate_id: str) -> bool:
        return QMessageBox.question(
            self, "Remove Candidate?",
            f"Permanently remove candidate {candidate_id} from this job? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) == QMessageBox.StandardButton.Yes

    def confirm_segmentation_rerun(self, point_count: int) -> bool:
        message = (
            "Run segmentation again? This creates a new job with a new candidate collection. "
            "Additions and removals in the current job will not carry over. The current job remains "
            "stored, but this interface displays only the newest completed result."
        )
        if point_count:
            message += f"\n\nThe current job contains {point_count} candidate(s) added manually."
        return QMessageBox.question(
            self, "Run New Segmentation?", message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) == QMessageBox.StandardButton.Yes

    def confirm_discard_point_draft(self) -> bool:
        return QMessageBox.question(
            self, "Discard Point Preview?", "Discard the current point prompts and temporary preview?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) == QMessageBox.StandardButton.Yes

    def confirm_candidate_overlap(self, contour) -> bool:
        path = QPainterPath()
        path.addPolygon(QPolygonF([QPointF(x, y) for x, y in contour]))
        for candidate in self._candidates_by_id.values():
            other = QPainterPath()
            other.addPolygon(QPolygonF([QPointF(x, y) for x, y in candidate.contour_points]))
            if path.intersects(other):
                return QMessageBox.question(
                    self, "Overlapping Candidate", "This proposal overlaps an existing candidate. Keep both?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                ) == QMessageBox.StandardButton.Yes
        return True

    def show_point_session(self, *, active, points=(), prediction=None, selected_index=None,
                           geometry=None, busy=False, roi_mode="automatic", saving=False,
                           refining=False, box_mode=False, box=None) -> None:
        self._point_active = active
        self.add_points_button.setChecked(active)

        self.point_group.hide()
        # self.point_group.setVisible(active)

        self.image_view.set_point_mode(active and geometry is not None and not box_mode, self.point_label_selector.currentData())
        self.image_view.set_correction_box_drawing(active and box_mode and geometry is not None and not busy and not saving)
        self.point_roi_selector.blockSignals(True)
        self.point_roi_selector.setCurrentIndex(self.point_roi_selector.findData(roi_mode))
        self.point_roi_selector.blockSignals(False)
        can_change_roi = refining and self._current_sam_backend != "sam3"
        self.point_roi_selector.setVisible(can_change_roi)
        self.point_roi_selector.setEnabled(active and can_change_roi and not points and not busy)
        self.point_label_selector.setVisible(refining)
        self.prompt_list.clear()
        if box_mode and box is not None:
            self.prompt_list.addItem("Box prompt")
        for i, point in enumerate(points):
            self.prompt_list.addItem(f"{i + 1}: {'+' if point.label else '−'} ({point.x:.1f}, {point.y:.1f})")
        if points:
            self.prompt_list.setCurrentRow(len(points) - 1)
        self.prompt_list.setVisible(refining)
        self.proposal_selector.blockSignals(True)
        self.proposal_selector.clear()
        candidates = prediction.candidates if prediction else ()
        for i, candidate in enumerate(candidates):
            self.proposal_selector.addItem(f"Proposal {i + 1} — model score {candidate.confidence:.2f}")
        self.proposal_selector.setCurrentIndex(selected_index if selected_index is not None else -1)
        self.proposal_selector.blockSignals(False)
        self.proposal_selector.setVisible(refining and len(candidates) > 1)
        self.proposal_selector.setEnabled(not busy and not saving)
        self._point_can_accept = bool(candidates) and selected_index is not None and not busy and not saving
        self.accept_points_button.setEnabled(self._point_can_accept)
        self.retry_points_button.setEnabled((any(p.label for p in points) or geometry is None) and not busy and not saving)
        self.clear_prompts_button.setEnabled(bool(points) and not saving)
        self.remove_prompt_button.setEnabled(bool(points) and not saving)
        self.cancel_points_button.setEnabled(not saving)
        self.point_label_selector.setEnabled(geometry is not None and not saving)
        for control in (self.retry_points_button, self.clear_prompts_button, self.remove_prompt_button):
            control.setVisible(refining)
        self.refine_points_button.setVisible(bool(candidates) and not refining)
        self.refine_points_button.setEnabled(not busy and not saving)
        self.point_help.setText(
            "Saving candidate…" if saving else "Predicting… You can add points or cancel." if busy else
            "Add positive or negative points, then retry." if refining else
            "Review the proposed outline." if candidates else
            "Click inside the DNAO you want to add."
        )
        contour = candidates[selected_index].contour_points if self._point_can_accept else ()
        self.image_view.show_point_draft(points if active else (), contour, geometry if active else None,
                                         boxes=(box,) if active and box is not None else ())
        if active and box_mode:
            if geometry is None:
                message = "Preparing scan region…"
            elif saving:
                message = "Saving candidate…"
            elif busy:
                message = "Predicting DNAO…"
            else:
                message = "Draw a box around a missed DNAO. Press Escape to cancel."
            self.show_status_message(message)
        self._update_browsing_controls()

    def show_split_progress(self, *, active: bool, saving: bool = False,
                            geometry=None, anchors=(), box_mode=False, boxes=()) -> None:
        was_active = self._split_active
        self._split_active = active
        self._split_saving = active and saving
        selecting = active and not saving and geometry is not None and len(boxes if box_mode else anchors) < 2
        self.split_progress.setVisible(active and not selecting)
        self.cancel_split_button.setVisible(active)
        self.cancel_split_button.setEnabled(active and not saving)
        if active or was_active:
            self.image_view.set_point_mode(selecting and not box_mode)
            self.image_view.set_correction_box_drawing(selecting and box_mode)
            if box_mode:
                self.image_view.show_point_draft((), geometry=geometry, boxes=boxes)
            else:
                self.image_view.show_split_draft(anchors, geometry)
        if active:
            if selecting:
                if box_mode:
                    message = "Draw a box around the second DNAO." if boxes else "Draw a box around the first DNAO."
                else:
                    message = "Click inside the second DNAO." if anchors else "Click inside the first DNAO."
            elif saving:
                message = "Saving split…"
            elif geometry is None:
                message = "Preparing scan region…"
            else:
                message = "Splitting DNAO…"
            self.show_status_message(message)
        self._update_browsing_controls()

    def _on_strategy_changed(self, _strategy_name: str) -> None:
        self._refresh_sam_exemplar()
        self.strategy_changed.emit(str(self.strategy_selector.currentData()))

    def _run_segmentation_clicked(self) -> None:
        if (
            self.strategy_selector.currentData() == "sam"
            and self._sam_connection.state is not SamConnectionState.CONNECTED
        ):
            self.sam_connection_requested.emit()
            return
        self.run_segmentation_requested.emit()

    def _using_sam3_exemplar(self) -> bool:
        return (self.strategy_selector.currentData() == "sam"
                and self._sam_connection.state is SamConnectionState.CONNECTED
                and self._sam_connection.exemplar_boxes_version == 1)

    def show_sam_exemplar(
        self, box: SamExemplarBox | None, refinement: SamExemplarRefinement | None = None,
    ) -> None:
        self._sam_exemplar_revision += 1
        self._sam_exemplar_refinement = refinement
        self.image_view.set_exemplar_box(box)

    def matches_sam_exemplar_draft(self, revision: int, box: SamExemplarBox) -> bool:
        return (revision == self._sam_exemplar_revision and self._using_sam3_exemplar()
                and self.image_view.exemplar_box == box)

    def _exemplar_drawn(self, box: SamExemplarBox) -> None:
        self._sam_exemplar_revision += 1
        self._sam_exemplar_refinement = None
        self._update_browsing_controls()
        if self._using_sam3_exemplar() and not self._is_browsing_busy:
            self.sam_exemplar_drawn.emit(
                box, self.afm_scan_region_selector.currentData(), self._sam_exemplar_revision,
            )

    def _has_refined_exemplar(self) -> bool:
        refinement = self._sam_exemplar_refinement
        return (refinement is not None and refinement.refined_box is not None
                and self.image_view.exemplar_box == refinement.refined_box)

    def _restore_original_exemplar(self) -> None:
        refinement = self._sam_exemplar_refinement
        if refinement is not None and self._has_refined_exemplar():
            self.show_sam_exemplar(refinement.original_box, refinement)
            self.show_status_message("Original exemplar restored.")

    def _refresh_sam_exemplar(self) -> None:
        self.image_view.cancel_exemplar_drawing()
        self.show_sam_exemplar(None)
        if self._using_sam3_exemplar() and self.image_view.has_source_image:
            self.sam_exemplar_context_changed.emit(self.afm_scan_region_selector.currentData())

    def _exemplar_drawing_changed(self, active: bool) -> None:
        if self._point_active or self._split_active:
            self._update_browsing_controls()
            return
        if active:
            self.show_status_message("Drag a box around one representative DNAO. Press Escape to cancel.")
        else:
            self.statusBar().clearMessage()
        self._update_browsing_controls()

    def _on_center_tab_changed(self, index: int) -> None:
        if index != 0 and not self.image_view.correction_box_drawing:
            self.image_view.cancel_exemplar_drawing()
        self._update_browsing_controls()

    def _update_segmentation_controls(self) -> None:
        idle = not self._is_browsing_busy
        is_sam = (
            self.strategy_selector.currentData()
            == "sam"
        )
        sam_controls_enabled = idle and is_sam
        exemplar = self._using_sam3_exemplar()
        can_draw = (exemplar and idle and self._has_selected_image and self.image_view.has_source_image
                    and not self._point_active and not self._split_active and not self.image_view.exemplar_drawing)

        self.strategy_selector.setEnabled(idle)
        self.development_notice_label.setVisible(not is_sam)
        self.afm_scan_region_selector.setEnabled(sam_controls_enabled)
        self.sam_point_grid_selector.setEnabled(sam_controls_enabled)
        self._segmentation_form.setRowVisible(self.sam_point_grid_selector, not exemplar)
        self._segmentation_form.setRowVisible(self.exemplar_controls, exemplar)
        self.draw_exemplar_button.setEnabled(can_draw)
        self.draw_exemplar_button.setText("Redraw exemplar" if self.image_view.exemplar_box else "Draw exemplar")
        self.clear_exemplar_button.setEnabled(can_draw and self.image_view.exemplar_box is not None)
        has_refinement = self._has_refined_exemplar()
        self.restore_original_exemplar_button.setVisible(has_refinement)
        self.restore_original_exemplar_button.setEnabled(can_draw and has_refinement)
        self.sam_connection_button.setEnabled(idle)

    @staticmethod
    def _read_only_field(object_name: str, text: str = "—") -> QLineEdit:
        field = QLineEdit(text)
        field.setObjectName(object_name)
        field.setReadOnly(True)
        return field


def _sam_endpoint_text(server_url: str | None) -> str:
    if not server_url:
        return "unknown"
    parsed = urlsplit(server_url)
    return parsed.netloc or server_url
