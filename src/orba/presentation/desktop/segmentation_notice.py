"""Persistent, non-blocking notices; technical diagnostics are opt-in."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton, QStyle, QVBoxLayout


class SegmentationNoticePanel(QFrame):
    dismissed = Signal()
    action_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('segmentationNotice')
        self.notice = None
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        heading = QHBoxLayout()
        self.icon = QLabel()
        self.title = QLabel()
        font = self.title.font(); font.setBold(True); self.title.setFont(font)
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        heading.addWidget(self.icon)
        heading.addWidget(self.title, 1)
        layout.addLayout(heading)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.message)
        buttons = QHBoxLayout()
        self.action = QPushButton()
        self.details = QPushButton('Show Details')
        self.dismiss = QPushButton('Dismiss')
        buttons.addWidget(self.action)
        buttons.addWidget(self.details)
        buttons.addStretch()
        buttons.addWidget(self.dismiss)
        layout.addLayout(buttons)
        self.action.clicked.connect(self.action_requested)
        self.dismiss.clicked.connect(self.dismissed)
        self.details.clicked.connect(self.show_details)
        self.hide()

    def show_notice(self, notice):
        self.notice = notice
        if notice is None:
            self.hide()
            return
        self.title.setText(notice.title)
        self.message.setText(notice.message)
        icon = {'error': QStyle.StandardPixmap.SP_MessageBoxCritical,
                'warning': QStyle.StandardPixmap.SP_MessageBoxWarning}.get(notice.severity, QStyle.StandardPixmap.SP_MessageBoxInformation)
        self.icon.setPixmap(self.style().standardIcon(icon).pixmap(24, 24))
        color = '#ba4141' if notice.severity == 'error' else '#b87900' if notice.severity == 'warning' else '#547b9a'
        self.setStyleSheet(f'QFrame#segmentationNotice {{ border: 2px solid {color}; }}')
        self.action.setText({'run': 'Retry', 'points': 'Retry', 'connect': 'SAM Connection…'}.get(notice.action, ''))
        self.action.setVisible(bool(notice.action))
        self.details.setVisible(bool(notice.details))
        self.show()

    def show_details(self):
        if self.notice is None:
            return
        dialog = QMessageBox(self)
        dialog.setWindowTitle(self.notice.title + ' — Details')
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(self.notice.details)
        dialog.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        dialog.exec()
