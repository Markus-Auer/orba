"""Actual desktop startup and scientific interaction inside scrollable tabs."""
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from orba.presentation.desktop.composition import compose_desktop


@pytest.fixture
def usability_desktop(protein_project, qapp, qtbot):
    service, _, image, _, _ = protein_project
    desk = compose_desktop(qapp, database_path=service.store.path, artifact_root=service.store.artifact_root)
    qtbot.addWidget(desk.window, before_close_func=lambda _: desk.shutdown())
    yield desk, image
    desk.shutdown()


def wait_scientific(desk, qtbot):
    QApplication.processEvents()
    for presenter in (desk.alignment_presenter, desk.shape_reference_presenter, desk.protein_analysis_presenter):
        qtbot.waitUntil(lambda: not presenter.executor.is_active, timeout=20000)
    qtbot.waitUntil(lambda: not desk.protein_analysis_presenter.preview_executor.is_active, timeout=20000)
    QApplication.processEvents()


@pytest.mark.parametrize('size', [(1280, 760), (1000, 650)])
@pytest.mark.parametrize('image_first', [False, True])
def test_startup_selection_tabs_and_user_splitters(usability_desktop, qtbot, size, image_first, tmp_path):
    from PIL import Image
    from orba.infrastructure.project_database import register_image_in_existing_project
    desk, image = usability_desktop
    source = tmp_path / 'startup.png'
    Image.new('L', (192, 96), 80).save(source)
    image = register_image_in_existing_project(desk.default_database_path, source)
    window = desk.window
    window.resize(*size)
    if image_first:
        assert desk.attempt_default_project_connection()
        desk.presenter.image_selected(image.image_id)
    window.show()
    if not image_first:
        desk.startup()
        desk.sam_dialog.none_radio.setChecked(True)
        desk.sam_dialog.continue_button.click()
        assert window.image_list.currentItem() is None
        assert 'No image selected' in window.image_view.scene().items()[0].toPlainText()
    qtbot.waitUntil(window.isVisible)
    QApplication.processEvents()
    assert window.size().toTuple() == size
    right = window.main_splitter.widget(2)
    assert right.horizontalScrollBar().maximum() == 0
    assert right.widget().width() <= right.viewport().width()
    assert window.image_list.viewport().width() > 120
    assert window.image_view.viewport().width() > 250
    assert window.image_view.viewport().height() > 250
    if not image_first:
        desk.presenter.image_selected(image.image_id)
    assert window.image_view._pixmap_item is not None
    projected = window.image_view.mapFromScene(window.image_view._pixmap_item.sceneBoundingRect()).boundingRect()
    assert projected.width() <= window.image_view.viewport().width()
    assert projected.height() <= window.image_view.viewport().height()
    window.main_splitter.setSizes([290, max(360, size[0]-680), 380])
    chosen = window.main_splitter.sizes()
    for index in (1, 2, 3, 0):
        window.center_tabs.setCurrentIndex(index)
        wait_scientific(desk, qtbot)
        assert window.size().toTuple() == size
    assert window.main_splitter.sizes() == pytest.approx(chosen, abs=2)
    assert right.horizontalScrollBar().maximum() == 0
    window.resize(1100, 700)
    assert window.image_view.viewport().width() > 250
    assert right.horizontalScrollBar().maximum() == 0


def wheel_zoom(canvas, steps=1):
    for _ in range(steps):
        point = canvas.viewport().rect().center()
        event = QWheelEvent(QPointF(point), QPointF(canvas.viewport().mapToGlobal(point)),
            QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(canvas.viewport(), event)
        assert event.isAccepted()


def pan(canvas, button):
    viewport = canvas.viewport()
    start = viewport.rect().center()
    end = start + QPoint(30, 20)
    def send(kind, position, pressed):
        event = QMouseEvent(kind, QPointF(position), QPointF(viewport.mapToGlobal(position)),
            button if kind != QMouseEvent.Type.MouseMove else Qt.MouseButton.NoButton,
            pressed, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(viewport, event)
    send(QMouseEvent.Type.MouseButtonPress, start, button)
    send(QMouseEvent.Type.MouseMove, end, button)
    send(QMouseEvent.Type.MouseButtonRelease, end, Qt.MouseButton.NoButton)


@pytest.mark.parametrize('topic', ['shape', 'protein'])
def test_canvas_zoom_pan_fit_and_tab_return(usability_desktop, qtbot, topic):
    desk, image = usability_desktop
    window = desk.window
    window.resize(1000, 650); window.show()
    assert desk.attempt_default_project_connection()
    desk.presenter.image_selected(image.image_id)
    index = 2 if topic == 'shape' else 3
    window.center_tabs.setCurrentIndex(index)
    wait_scientific(desk, qtbot)
    if topic == 'protein':
        window.protein_analysis_view.run_button.click()
        qtbot.waitUntil(lambda: desk.protein_analysis_presenter.saved_run is not None, timeout=20000)
        wait_scientific(desk, qtbot)
    view = window.shape_reference_view if topic == 'shape' else window.protein_analysis_view
    canvas = view.canvas
    outer = window.center_tabs.widget(index)
    outer_offset = (outer.horizontalScrollBar().value(), outer.verticalScrollBar().value())
    view.fit.click()
    fitted = canvas.transform().m11()
    wheel_zoom(canvas, 7)
    assert canvas.transform().m11() > fitted
    assert (outer.horizontalScrollBar().value(), outer.verticalScrollBar().value()) == outer_offset
    before = canvas.mapToScene(canvas.viewport().rect().center())
    pan(canvas, Qt.MouseButton.MiddleButton if topic == 'shape' else Qt.MouseButton.LeftButton)
    after = canvas.mapToScene(canvas.viewport().rect().center())
    assert (after-before).manhattanLength() > 1
    scale = canvas.transform().m11()
    split = view.splitter.sizes()
    window.center_tabs.setCurrentIndex(0)
    window.center_tabs.setCurrentIndex(index)
    wait_scientific(desk, qtbot)
    assert canvas.transform().m11() == pytest.approx(scale)
    assert view.splitter.sizes() == pytest.approx(split, abs=2)
    returned = canvas.mapToScene(canvas.viewport().rect().center())
    assert (returned-after).manhattanLength() < 2
    view.fit.click()
    assert canvas.transform().m11() < scale


@pytest.mark.parametrize('index', [0, 1])
def test_populated_sidebar_and_alignment_fit_compact_width(usability_desktop, qtbot, index):
    desk, image = usability_desktop
    window = desk.window
    assert desk.attempt_default_project_connection()
    desk.presenter.image_selected(image.image_id)
    window.resize(1000, 650)
    window.show()
    window.center_tabs.setCurrentIndex(index)
    wait_scientific(desk, qtbot)
    right = window.main_splitter.widget(2)
    assert right.horizontalScrollBar().maximum() == 0
    assert window.candidate_preview.width() <= right.viewport().width()
    if index == 1:
        outer = window.center_tabs.widget(1)
        assert outer.horizontalScrollBar().maximum() == 0
        page = window.alignment_view
        assert page.grid.height() >= 274
        for button in (page.rerun_button, page.set_reference_button, page.go_to_reference_button,
                       page.rotate_all_button, page.cancel_button):
            assert button.x() + button.width() <= page.width()
