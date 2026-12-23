from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from orba.presentation.desktop.view_models import (
    SamLaunchMode,
    SamSetupMode,
    SamSetupValues,
)


class SamSetupDialog(QDialog):
    continue_requested = Signal(object)

    def __init__(self, parent=None, *, allow_terminal: bool = True) -> None:
        super().__init__(parent)
        self.setObjectName("samSetupDialog")
        self.setWindowTitle("SAM Setup")
        self.setModal(True)
        self.setMinimumWidth(520)
        self._local_launch_available = True
        self._allow_terminal = allow_terminal
        self._launch_capabilities = {}

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Connect a SAM service for new segmentation, or continue without "
            "SAM to browse and manage the project."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.local_radio = QRadioButton("Start SAM locally")
        self.local_radio.setObjectName("startLocalSamRadio")
        self.existing_radio = QRadioButton("Connect to existing server")
        self.existing_radio.setObjectName("connectExistingSamRadio")
        self.none_radio = QRadioButton("Continue without SAM")
        self.none_radio.setObjectName("continueWithoutSamRadio")
        for radio in (self.local_radio, self.existing_radio, self.none_radio):
            layout.addWidget(radio)

        self.options = QStackedWidget()
        self.options.setObjectName("samSetupOptions")
        self.options.addWidget(self._build_local_page())
        self.options.addWidget(self._build_existing_page())
        self.options.addWidget(self._build_none_page())
        layout.addWidget(self.options)

        self.status_label = QLabel()
        self.status_label.setObjectName("samSetupStatus")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel
        )
        self.continue_button = self.buttons.addButton(
            "Continue", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.continue_button.setObjectName("samSetupContinueButton")
        layout.addWidget(self.buttons)

        self.local_radio.toggled.connect(self._update_page)
        self.existing_radio.toggled.connect(self._update_page)
        self.none_radio.toggled.connect(self._update_page)
        self.continue_button.clicked.connect(self._emit_continue)
        self.buttons.rejected.connect(self.reject)
        self.none_radio.setChecked(True)

    def _build_local_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self._local_form = form
        self.backend_selector = QComboBox()
        self.backend_selector.setObjectName("samBackendSelector")
        self.backend_selector.addItem("SAM2", "sam2")
        self.backend_selector.addItem("SAM 3.1 Multiplex", "sam3")
        form.addRow("Backend", self.backend_selector)
        self.launch_mode_selector = QComboBox()
        self.launch_mode_selector.setObjectName("samLaunchModeSelector")
        self.launch_mode_selector.addItem("Direct", SamLaunchMode.DIRECT.value)
        if self._allow_terminal:
            self.launch_mode_selector.addItem("Visible terminal (development)", SamLaunchMode.TERMINAL.value)
        self.launch_mode_selector.currentIndexChanged.connect(self._update_launch_mode)
        form.addRow("Launch mode", self.launch_mode_selector)
        self.sam_repo_input = QLineEdit()
        self.sam_repo_input.setObjectName("samRepositoryInput")
        self.sam_repo_input.setToolTip("Required for source development; a standalone server may supply its own resources.")
        repo_row = self._path_row(self.sam_repo_input, True)
        form.addRow("SAM repository", repo_row)
        self.checkpoint_input = QLineEdit()
        self.checkpoint_input.setObjectName("samCheckpointInput")
        self.checkpoint_input.setToolTip("Leave empty to use standalone server defaults; source development requires a checkpoint.")
        checkpoint_row = self._path_row(self.checkpoint_input, False)
        form.addRow("Model checkpoint", checkpoint_row)
        self.model_config_input = QLineEdit()
        self.model_config_input.setObjectName("samModelConfigInput")
        self.model_config_input.setPlaceholderText(
            "For example: configs/sam2.1/sam2.1_hiera_l.yaml"
        )
        config_row = self._path_row(self.model_config_input, False)
        form.addRow("Model config", config_row)
        self.device_selector = QComboBox()
        self.device_selector.setObjectName("samDeviceSelector")
        self.device_selector.addItem("CPU (may be slow)", "cpu")
        self.device_selector.addItem("CUDA (requires compatible GPU setup)", "cuda")
        form.addRow("Device", self.device_selector)
        self.port_input = QSpinBox()
        self.port_input.setObjectName("samPortInput")
        self.port_input.setRange(1, 65535)
        self.port_input.setValue(8008)
        form.addRow("Port", self.port_input)
        self.sam3_checkpoint_input = QLineEdit()
        self.sam3_checkpoint_input.setObjectName("sam3CheckpointInput")
        self.sam3_checkpoint_input.setPlaceholderText("sam3.1_multiplex.pt")
        sam3_checkpoint_row = self._path_row(self.sam3_checkpoint_input, False)
        form.addRow("Model checkpoint", sam3_checkpoint_row)
        self.sam3_python_input = QLineEdit()
        self.sam3_python_input.setObjectName("sam3PythonInput")
        self.sam3_python_input.setPlaceholderText(
            "Current Python environment" if self._allow_terminal else "Choose a Python environment"
        )
        self.sam3_python_input.setToolTip("Select the Python executable from your independently provisioned SAM3 environment.")
        sam3_python_row = self._path_row(self.sam3_python_input, False)
        form.addRow("Python executable", sam3_python_row)
        sam3_device = QLabel("CUDA")
        form.addRow("Device", sam3_device)
        self.sam3_port_input = QSpinBox()
        self.sam3_port_input.setObjectName("sam3PortInput")
        self.sam3_port_input.setRange(1, 65535)
        self.sam3_port_input.setValue(8008)
        form.addRow("Port", self.sam3_port_input)
        self._sam2_rows = (self.launch_mode_selector, repo_row, checkpoint_row, config_row, self.device_selector, self.port_input)
        self._sam3_rows = (sam3_checkpoint_row, sam3_python_row, sam3_device, self.sam3_port_input)
        self.backend_selector.currentIndexChanged.connect(self._update_launch_mode)
        self._update_launch_mode()
        return page

    def _build_existing_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self.remote_url_input = QLineEdit("http://127.0.0.1:8008")
        self.remote_url_input.setObjectName("samRemoteUrlInput")
        form.addRow("SAM URL", self.remote_url_input)
        return page

    @staticmethod
    def _build_none_page() -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        message = QLabel(
            "The desktop remains available for project, image, and persisted "
            "result browsing. You can connect SAM later."
        )
        message.setWordWrap(True)
        layout.addWidget(message)
        return page

    def _path_row(self, field: QLineEdit, directory: bool) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        button = QPushButton("Browse…")
        button.clicked.connect(
            lambda: self._choose_path(field, directory=directory)
        )
        layout.addWidget(field, 1)
        layout.addWidget(button)
        return row

    def _choose_path(self, field: QLineEdit, *, directory: bool) -> None:
        if directory:
            selected = QFileDialog.getExistingDirectory(
                self, "Select SAM Repository", field.text()
            )
        else:
            selected, _selected_filter = QFileDialog.getOpenFileName(
                self, "Select File", field.text(), "All files (*)"
            )
        if selected:
            field.setText(selected)

    def values(self) -> SamSetupValues:
        return SamSetupValues(
            mode=self.selected_mode(),
            launch_mode=SamLaunchMode(self.launch_mode_selector.currentData()),
            sam_repo_path=self.sam_repo_input.text(),
            model_checkpoint=self.checkpoint_input.text(),
            model_config=self.model_config_input.text(),
            device=str(self.device_selector.currentData()),
            port=self.port_input.value(),
            remote_url=self.remote_url_input.text(),
            backend=self.backend_selector.currentData(),
            sam3_checkpoint=self.sam3_checkpoint_input.text(),
            sam3_port=self.sam3_port_input.value(),
            sam3_python=self.sam3_python_input.text(),
        )

    def set_values(self, values: SamSetupValues) -> None:
        index = self.launch_mode_selector.findData(values.launch_mode.value)
        self.launch_mode_selector.setCurrentIndex(max(0, index))
        self.sam_repo_input.setText(values.sam_repo_path)
        self.checkpoint_input.setText(values.model_checkpoint)
        self.model_config_input.setText(values.model_config)
        device_index = self.device_selector.findData(values.device)
        self.device_selector.setCurrentIndex(max(0, device_index))
        self.port_input.setValue(values.port)
        self.remote_url_input.setText(values.remote_url)
        self.sam3_checkpoint_input.setText(values.sam3_checkpoint)
        self.sam3_port_input.setValue(values.sam3_port)
        self.sam3_python_input.setText(values.sam3_python)
        self.backend_selector.setCurrentIndex(max(0, self.backend_selector.findData(values.backend)))
        {
            SamSetupMode.LOCAL: self.local_radio,
            SamSetupMode.EXISTING: self.existing_radio,
            SamSetupMode.NONE: self.none_radio,
        }[values.mode].setChecked(True)

    def selected_mode(self) -> SamSetupMode:
        if self.local_radio.isChecked():
            return SamSetupMode.LOCAL
        if self.existing_radio.isChecked():
            return SamSetupMode.EXISTING
        return SamSetupMode.NONE

    def set_busy(self, is_busy: bool, message: str = "") -> None:
        self.local_radio.setEnabled(
            not is_busy and self._local_launch_available
        )
        for widget in (
            self.existing_radio,
            self.none_radio,
            self.options,
            self.continue_button,
        ):
            widget.setEnabled(not is_busy)
        if message:
            self.show_progress(message)

    def show_error(self, message: str) -> None:
        self.status_label.setStyleSheet("color: #b00020;")
        self.status_label.setText(message)

    def show_progress(self, message: str) -> None:
        self.status_label.setStyleSheet("")
        self.status_label.setText(message)

    def clear_status(self) -> None:
        self.status_label.clear()
        self.status_label.setStyleSheet("")

    def set_local_launch_available(self, available: bool, detail: str = "") -> None:
        self._local_launch_available = available
        self.local_radio.setEnabled(available)
        self.local_radio.setToolTip(detail)
        if not available and self.local_radio.isChecked():
            self.existing_radio.setChecked(True)

    def set_launch_capabilities(self, capabilities: dict[SamLaunchMode, tuple[bool, str]]) -> None:
        self._launch_capabilities = capabilities
        # A desktop-only installation can still start a user-provisioned SAM3
        # environment. Offer that backend even when the SAM2 server is absent.
        sam2_available = any(available for available, _ in capabilities.values())
        sam2_item = self.backend_selector.model().item(self.backend_selector.findData("sam2"))
        sam2_item.setEnabled(sam2_available)
        sam2_item.setToolTip("" if sam2_available else capabilities[SamLaunchMode.DIRECT][1])
        if not sam2_available:
            self.backend_selector.setCurrentIndex(self.backend_selector.findData("sam3"))
        for index in range(self.launch_mode_selector.count()):
            mode = SamLaunchMode(self.launch_mode_selector.itemData(index))
            available, detail = capabilities[mode]
            item = self.launch_mode_selector.model().item(index)
            item.setEnabled(available)
            item.setToolTip(detail)
        selected = SamLaunchMode(self.launch_mode_selector.currentData())
        if not capabilities[selected][0]:
            for index in range(self.launch_mode_selector.count()):
                if capabilities[SamLaunchMode(self.launch_mode_selector.itemData(index))][0]:
                    self.launch_mode_selector.setCurrentIndex(index)
                    break
        self._update_launch_mode()

    def _update_launch_mode(self) -> None:
        if not hasattr(self, "_sam3_rows"):
            return
        sam3 = self.backend_selector.currentData() == "sam3"
        for row in self._sam2_rows:
            self._local_form.setRowVisible(row, not sam3)
        for row in self._sam3_rows:
            self._local_form.setRowVisible(row, sam3)
        if sam3:
            self.set_local_launch_available(True)
            return
        if not self._launch_capabilities:
            return
        mode = SamLaunchMode(self.launch_mode_selector.currentData())
        available, detail = self._launch_capabilities[mode]
        self.set_local_launch_available(available, detail)

    def _update_page(self) -> None:
        self.options.setCurrentIndex(
            {
                SamSetupMode.LOCAL: 0,
                SamSetupMode.EXISTING: 1,
                SamSetupMode.NONE: 2,
            }[self.selected_mode()]
        )
        self.clear_status()

    def _emit_continue(self) -> None:
        self.continue_requested.emit(self.values())
