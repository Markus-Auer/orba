"""Help uses embedded offline text, with no project or service prerequisites."""
import pytest
from PySide6.QtCore import Qt, QUrl
from PySide6.QtWidgets import QApplication

from orba.presentation.desktop.help_content import HELP_TOPICS
from orba.presentation.desktop.main_window import MainWindow


@pytest.mark.parametrize('index,topic', enumerate(('segmentation', 'alignment', 'shape', 'protein')))
def test_contextual_buttons_and_f1_work_without_project_or_network(qtbot, monkeypatch, index, topic):
    import socket
    monkeypatch.setattr(socket, 'create_connection', lambda *_a, **_k: pytest.fail('Help must be offline'))
    window = MainWindow()
    qtbot.addWidget(window)
    window.resize(1000, 650); window.show(); window.activateWindow()
    window.center_tabs.setCurrentIndex(index)
    button = window.segmentation_help_button if index == 0 else (
        window.alignment_view, window.shape_reference_view, window.protein_analysis_view)[index-1].help_button
    assert button.isEnabled() and button.focusPolicy() != Qt.FocusPolicy.NoFocus
    button.click()
    dialog = window.workflow_help
    assert dialog.isVisible() and not dialog.isModal() and dialog.topic == topic
    assert HELP_TOPICS[topic][0] in dialog.windowTitle()
    text = dialog.browser.toPlainText()
    for heading in ('Purpose', 'Workflow', 'Controls and parameters', 'Results and statuses', 'Common problems', 'Scientific limitations'):
        assert heading in text
    dialog.resize(450, 300)
    QApplication.processEvents()
    assert dialog.browser.verticalScrollBar().maximum() > 0
    assert not dialog.browser.openExternalLinks()
    qtbot.keyClick(dialog, Qt.Key.Key_Escape)
    assert not dialog.isVisible()
    window.activateWindow(); window.setFocus()
    qtbot.waitUntil(window.isActiveWindow)
    qtbot.keyClick(window, Qt.Key.Key_F1)
    qtbot.waitUntil(dialog.isVisible)
    assert window.workflow_help is dialog and dialog.topic == topic
    dialog.follow_topic(QUrl('help:protein' if topic != 'protein' else 'help:segmentation'))
    assert dialog.topic != topic
    assert window.center_tabs.currentIndex() == index
    dialog.follow_topic(QUrl('https://example.com'))
    assert dialog.topic != topic
    dialog.close()


def test_protein_help_explains_prerequisites_and_scientific_uncertainty():
    text = HELP_TOPICS['protein'][1]
    for term in ('Run is disabled', '90%', 'particle-free', 'Show bright pixels', 'uncalibrated',
                 'Rendered luminance', 'provisional', 'outdated', 'next run'):
        assert term in text
