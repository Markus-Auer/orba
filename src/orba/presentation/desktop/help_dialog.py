"""Reusable nonmodal offline Help using Qt's built-in Markdown renderer."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QPushButton, QStyle, QTextBrowser, QVBoxLayout

from orba.presentation.desktop.help_content import HELP_TOPICS


def workflow_help_button(parent):
    button = QPushButton('Help', parent)
    button.setIcon(parent.style().standardIcon(QStyle.StandardPixmap.SP_DialogHelpButton))
    button.setToolTip('Help for this workflow (F1)')
    button.setAccessibleName('Workflow Help')
    return button


class WorkflowHelpDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('workflowHelpDialog')
        self.setModal(False)
        layout = QVBoxLayout(self)
        self.browser = QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.setOpenExternalLinks(False)
        self.browser.anchorClicked.connect(self.follow_topic)
        layout.addWidget(self.browser, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        metrics = self.fontMetrics()
        screen = parent.screen() if parent else self.screen()
        available = screen.availableGeometry()
        self.resize(min(metrics.horizontalAdvance('M')*76, int(available.width()*.85)),
                    min(metrics.lineSpacing()*38, int(available.height()*.85)))
        self.topic = None

    def show_topic(self, topic):
        title, markdown = HELP_TOPICS[topic]
        self.topic = topic
        self.setWindowTitle(title + ' — Help')
        self.browser.setMarkdown('# ' + title + '\n' + markdown)
        self.browser.verticalScrollBar().setValue(0)
        self.show()
        self.raise_()
        self.activateWindow()
        self.browser.setFocus(Qt.FocusReason.OtherFocusReason)

    def follow_topic(self, url):
        if url.scheme() == 'help' and url.path() in HELP_TOPICS:
            self.show_topic(url.path())
