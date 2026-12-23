from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QPointF, QSize, Qt
from PySide6.QtGui import QImage, QImageReader, QWheelEvent
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsTextItem,
    QGraphicsView,
)

from orba.presentation.desktop.image_view import (
    ImageDisplayResult,
    ImageView,
)
from orba.presentation.desktop.main_window import MainWindow
from orba.presentation.desktop.view_models import (
    SegmentationCandidateViewData,
    SelectedImageViewData,
)


def test_png_renders_as_single_fitted_pixmap(qtbot, tmp_path: Path) -> None:
    path = tmp_path / "sample.png"
    _save_image(path, QSize(80, 40))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(400, 300)
    view.show()

    result = view.show_image(str(path))

    assert result is ImageDisplayResult.DISPLAYED
    assert len(view.scene().items()) == 1
    item = view.scene().items()[0]
    assert isinstance(item, QGraphicsPixmapItem)
    assert item.pixmap().size() == QSize(80, 40)
    assert view.sceneRect() == item.boundingRect()
    assert view.transform().m11() == pytest.approx(view.transform().m22())
    _assert_fitted_with_margin(view, item)


@pytest.mark.parametrize(
    "image_size",
    [
        QSize(640, 360),
        QSize(360, 640),
        QSize(500, 500),
        QSize(1200, 60),
    ],
    ids=["landscape", "portrait", "square", "extreme-landscape"],
)
def test_complete_pixmap_is_visible_with_margin_for_varied_aspect_ratios(
    qtbot, tmp_path: Path, image_size: QSize
) -> None:
    path = tmp_path / f"{image_size.width()}x{image_size.height()}.png"
    _save_image(path, image_size)
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(520, 360)
    view.show()

    assert view.show_image(str(path)) is ImageDisplayResult.DISPLAYED

    item = _pixmap_item(view)
    assert item.pixmap().size() == image_size
    _assert_fitted_with_margin(view, item)


def test_supported_tiff_renders_in_qt_environment(qtbot, tmp_path: Path) -> None:
    path = tmp_path / "sample.tiff"
    from PIL import Image
    Image.new("RGB", (32, 24), (51, 102, 153)).save(path)
    view = ImageView()
    qtbot.addWidget(view)

    supported = {bytes(fmt).decode().lower() for fmt in QImageReader.supportedImageFormats()}
    if supported.intersection({"tif", "tiff"}):
        assert view.show_image(str(path)) is ImageDisplayResult.DISPLAYED
        assert isinstance(view.scene().items()[0], QGraphicsPixmapItem)
    else:
        assert view.show_image(str(path)) is ImageDisplayResult.UNREADABLE


def test_split_save_defers_window_close(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    window.show_split_progress(active=True, saving=True)
    assert not window.close()
    assert window.isVisible()
    window.show_split_progress(active=False)
    assert window.close()


def test_second_image_replaces_first_and_resize_refits(
    qtbot, tmp_path: Path
) -> None:
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    _save_image(first, QSize(40, 20))
    _save_image(second, QSize(120, 30))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(300, 300)
    view.show()
    view.show_image(str(first))

    view.show_image(str(second))
    initial_scale = view.transform().m11()
    view.resize(600, 300)
    qtbot.waitUntil(lambda: view.transform().m11() != initial_scale)

    assert len(view.scene().items()) == 1
    item = view.scene().items()[0]
    assert isinstance(item, QGraphicsPixmapItem)
    assert item.pixmap().size() == QSize(120, 30)
    assert view.transform().m11() == pytest.approx(view.transform().m22())
    _assert_fitted_with_margin(view, item)


def test_resize_in_fit_mode_keeps_complete_image_visible(
    qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "landscape.png"
    _save_image(path, QSize(640, 360))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(420, 320)
    view.show()
    view.show_image(str(path))
    initial_scale = view.transform().m11()

    view.resize(760, 420)
    qtbot.waitUntil(lambda: view.transform().m11() != initial_scale)

    _assert_fitted_with_margin(view, _pixmap_item(view))


def test_resize_after_zoom_preserves_manual_scale(
    qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "sample.png"
    _save_image(path, QSize(640, 480))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(500, 360)
    view.show()
    view.show_image(str(path))
    _wheel(view, 120)
    manual_scale = view.transform().m11()

    view.resize(760, 500)
    qtbot.wait(1)

    assert view.transform().m11() == pytest.approx(manual_scale)
    assert view.dragMode() is QGraphicsView.DragMode.ScrollHandDrag


def test_wheel_zooms_in_and_out_and_returns_to_fit(
    qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "sample.png"
    _save_image(path, QSize(640, 480))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(500, 360)
    view.show()
    view.show_image(str(path))
    fitted_scale = view.transform().m11()

    _wheel(view, 120)

    assert view.transform().m11() == pytest.approx(fitted_scale * 1.15)
    assert view.transform().m22() == pytest.approx(fitted_scale * 1.15)
    assert view.dragMode() is QGraphicsView.DragMode.ScrollHandDrag

    _wheel(view, -120)

    assert view.transform().m11() == pytest.approx(fitted_scale)
    assert view.dragMode() is QGraphicsView.DragMode.NoDrag
    _assert_fitted_with_margin(view, _pixmap_item(view))


def test_wheel_zoom_keeps_the_scene_point_under_the_pointer(
    qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "sample.png"
    _save_image(path, QSize(640, 480))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(500, 360)
    view.show()
    view.show_image(str(path))
    for _ in range(3):
        _wheel(view, 120)
    pointer_position = QPoint(120, 100)
    scene_position_before = view.mapToScene(pointer_position)

    _wheel(view, 120, position=pointer_position)

    scene_position_after = view.mapToScene(pointer_position)
    assert scene_position_after.x() == pytest.approx(
        scene_position_before.x(),
        abs=1.0,
    )
    assert scene_position_after.y() == pytest.approx(
        scene_position_before.y(),
        abs=1.0,
    )


def test_partial_wheel_delta_scales_proportionally(
    qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "sample.png"
    _save_image(path, QSize(640, 480))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(500, 360)
    view.show()
    view.show_image(str(path))
    fitted_scale = view.transform().m11()

    _wheel(view, 60)

    assert view.transform().m11() == pytest.approx(
        fitted_scale * (1.15 ** 0.5)
    )


def test_wheel_zoom_is_clamped_to_fit_and_ten_times_fit(
    qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "sample.png"
    _save_image(path, QSize(640, 480))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(500, 360)
    view.show()
    view.show_image(str(path))
    fitted_scale = view.transform().m11()

    for _ in range(100):
        _wheel(view, 120)

    assert view.transform().m11() == pytest.approx(fitted_scale * 10.0)

    for _ in range(100):
        _wheel(view, -120)

    assert view.transform().m11() == pytest.approx(fitted_scale)
    assert view.dragMode() is QGraphicsView.DragMode.NoDrag


def test_left_drag_pans_only_after_zooming(qtbot, tmp_path: Path) -> None:
    path = tmp_path / "sample.png"
    _save_image(path, QSize(640, 480))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(500, 360)
    view.show()
    view.show_image(str(path))
    view.set_candidates(
        (_candidate("candidate", 1, ((0, 0), (639, 0), (639, 479), (0, 479))),)
    )
    clicked = QSignalSpy(view.candidate_clicked)

    assert view.dragMode() is QGraphicsView.DragMode.NoDrag
    assert view.horizontalScrollBar().maximum() == 0
    assert view.verticalScrollBar().maximum() == 0

    for _ in range(5):
        _wheel(view, 120)
    horizontal_before = view.horizontalScrollBar().value()
    vertical_before = view.verticalScrollBar().value()

    QTest.mousePress(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=QPoint(250, 180),
    )
    QTest.mouseMove(view.viewport(), QPoint(190, 120), delay=10)
    QTest.mouseRelease(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=QPoint(190, 120),
    )

    assert view.horizontalScrollBar().value() != horizontal_before
    assert view.verticalScrollBar().value() != vertical_before
    assert clicked.count() == 0


def test_fit_to_view_clears_zoom_and_pan(qtbot, tmp_path: Path) -> None:
    path = tmp_path / "sample.png"
    _save_image(path, QSize(640, 480))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(500, 360)
    view.show()
    view.show_image(str(path))
    fitted_scale = view.transform().m11()
    for _ in range(5):
        _wheel(view, 120)

    view.horizontalScrollBar().setValue(view.horizontalScrollBar().maximum())
    view.verticalScrollBar().setValue(view.verticalScrollBar().maximum())
    view.fit_to_view()

    assert view.transform().m11() == pytest.approx(fitted_scale)
    assert view.horizontalScrollBar().maximum() == 0
    assert view.verticalScrollBar().maximum() == 0
    assert view.dragMode() is QGraphicsView.DragMode.NoDrag
    _assert_fitted_with_margin(view, _pixmap_item(view))


def test_loading_another_image_resets_manual_view(
    qtbot, tmp_path: Path
) -> None:
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    _save_image(first, QSize(640, 480))
    _save_image(second, QSize(240, 720))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(500, 360)
    view.show()
    view.show_image(str(first))
    for _ in range(4):
        _wheel(view, 120)

    view.show_image(str(second))

    item = _pixmap_item(view)
    assert item.pixmap().size() == QSize(240, 720)
    assert view.dragMode() is QGraphicsView.DragMode.NoDrag
    _assert_fitted_with_margin(view, item)


def test_candidate_vectors_select_and_toggle_without_resetting_view(
    qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "sample.png"
    _save_image(path, QSize(100, 80))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(500, 360)
    view.show()
    view.show_image(str(path))
    candidates = (
        _candidate("first", 1, ((5, 5), (25, 5), (25, 25), (5, 25))),
        _candidate("second", 2, ((50, 40), (75, 40), (75, 65), (50, 65))),
    )
    view.set_candidates(candidates)
    for _ in range(3):
        _wheel(view, 120)
    transform_before = view.transform()

    view.select_candidate("second")
    view.set_unselected_candidates_visible(False)

    items = _candidate_items(view)
    item_identities = {candidate_id: id(item) for candidate_id, item in items.items()}
    assert view.selected_candidate_id == "second"
    assert not items["first"].isVisible()
    assert items["second"].isVisible()
    assert items["second"].pen().widthF() == pytest.approx(4.0)
    assert view.transform() == transform_before

    view.set_unselected_candidates_visible(True)
    assert items["first"].isVisible()
    assert view.transform() == transform_before
    assert {
        candidate_id: id(item)
        for candidate_id, item in _candidate_items(view).items()
    } == item_identities


def test_candidate_click_uses_stable_id_for_interior_border_and_empty_background(
    qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "sample.png"
    _save_image(path, QSize(100, 80))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(500, 360)
    view.show()
    view.show_image(str(path))
    view.set_candidates(
        (_candidate("stable-a", 1, ((0, 5), (30, 5), (30, 35), (0, 35))),)
    )
    clicked = QSignalSpy(view.candidate_clicked)
    item = _candidate_items(view)["stable-a"]
    border_point = QPointF(0, 20)

    assert item.shape().contains(item.mapFromScene(border_point))
    QTest.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=view.mapFromScene(QPointF(15, 20)),
    )
    QTest.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=view.mapFromScene(border_point),
    )
    QTest.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=view.mapFromScene(QPointF(80, 70)),
    )

    assert clicked.count() == 2
    assert [clicked.at(index)[0] for index in range(clicked.count())] == [
        "stable-a",
        "stable-a",
    ]


def test_candidate_click_uses_topmost_visible_item_and_excludes_hidden_candidate(
    qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "sample.png"
    _save_image(path, QSize(100, 80))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(500, 360)
    view.show()
    view.show_image(str(path))
    candidates = (
        _candidate("lower", 1, ((5, 5), (45, 5), (45, 45), (5, 45))),
        _candidate("upper", 2, ((20, 20), (60, 20), (60, 60), (20, 60))),
    )
    view.set_candidates(candidates)
    clicked = QSignalSpy(view.candidate_clicked)

    QTest.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=view.mapFromScene(QPointF(30, 30)),
    )
    view.select_candidate("lower")
    view.set_unselected_candidates_visible(False)
    QTest.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=view.mapFromScene(QPointF(50, 50)),
    )

    assert clicked.count() == 1
    assert clicked.at(0)[0] == "upper"
    assert view.selected_candidate_id == "lower"


def test_candidate_click_remains_correct_after_zoom_pan_and_replacement(
    qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "sample.png"
    _save_image(path, QSize(640, 480))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(500, 360)
    view.show()
    view.show_image(str(path))
    old_contour = ((40, 40), (80, 40), (80, 80), (40, 80))
    new_contour = ((380, 280), (430, 280), (430, 330), (380, 330))
    view.set_candidates((_candidate("old", 1, old_contour),))
    clicked = QSignalSpy(view.candidate_clicked)

    view.set_candidates((_candidate("new", 1, new_contour),))
    for _ in range(4):
        _wheel(view, 120)
    view.centerOn(QPointF(405, 305))
    QTest.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=view.mapFromScene(QPointF(60, 60)),
    )
    QTest.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=view.mapFromScene(QPointF(405, 305)),
    )

    assert clicked.count() == 1
    assert clicked.at(0)[0] == "new"


def test_candidate_vectors_are_replaced_and_cleared_with_stable_ids(
    qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "sample.png"
    _save_image(path, QSize(100, 80))
    view = ImageView()
    qtbot.addWidget(view)
    view.show_image(str(path))
    view.set_candidates(
        (_candidate("first", 1, ((5, 5), (25, 5), (25, 25), (5, 25))),)
    )
    view.select_candidate("first")

    view.set_candidates(
        (_candidate("replacement", 1, ((40, 30), (60, 30), (60, 50), (40, 50))),)
    )

    assert set(_candidate_items(view)) == {"replacement"}
    assert view.selected_candidate_id is None
    view.clear_candidates()
    assert _candidate_items(view) == {}
    assert len(view.scene().items()) == 1


def test_empty_state_ignores_zoom_and_fit(qtbot) -> None:
    view = ImageView()
    qtbot.addWidget(view)
    initial_transform = view.transform()

    _wheel(view, 120)
    view.fit_to_view()

    assert view.transform() == initial_transform
    assert view.dragMode() is QGraphicsView.DragMode.NoDrag


@pytest.mark.parametrize(
    ("filename", "expected_result", "expected_message"),
    [
        ("missing.png", ImageDisplayResult.MISSING, "Image file is missing"),
        ("corrupt.tif", ImageDisplayResult.UNREADABLE, "Image could not be displayed"),
    ],
)
def test_display_failures_replace_scene_with_recoverable_state(
    qtbot,
    tmp_path: Path,
    filename: str,
    expected_result: ImageDisplayResult,
    expected_message: str,
) -> None:
    path = tmp_path / filename
    if expected_result is ImageDisplayResult.UNREADABLE:
        path.write_bytes(b"not an image")
    view = ImageView()
    qtbot.addWidget(view)

    result = view.show_image(str(path))

    assert result is expected_result
    assert len(view.scene().items()) == 1
    item = view.scene().items()[0]
    assert isinstance(item, QGraphicsTextItem)
    assert item.toPlainText() == expected_message


@pytest.mark.parametrize(("filename", "status_fragment"), [
    ("missing.png", "missing"),
    ("corrupt.tif", "could not be displayed"),
])
def test_main_window_preserves_metadata_when_source_display_fails(
    qtbot, tmp_path: Path, filename: str, status_fragment: str
) -> None:
    path = tmp_path / filename
    if filename.startswith("corrupt"):
        path.write_bytes(b"not an image")
    window = MainWindow()
    qtbot.addWidget(window)
    details = _details(str(path))
    window.show_selected_image(details)

    window.show_source_image(details.source_path)

    assert window.image_name_display.text() == details.display_name
    assert window.image_name_display.toolTip() == details.source_path_text
    assert status_fragment in window.statusBar().currentMessage()
    assert not window.fit_to_view_button.isEnabled()

    window.clear_image_display()
    items = window.image_view.scene().items()
    assert len(items) == 1
    assert isinstance(items[0], QGraphicsTextItem)
    assert items[0].toPlainText() == "No image selected"


def test_main_window_fit_control_and_source_replacements(
    qtbot, tmp_path: Path
) -> None:
    source = tmp_path / "source.png"
    _save_image(source, QSize(640, 360))
    window = MainWindow()
    qtbot.addWidget(window)
    window.resize(1000, 700)
    window.show()

    assert not window.fit_to_view_button.isEnabled()

    window.show_source_image(str(source))
    assert window.fit_to_view_button.isEnabled()
    _assert_fitted_with_margin(
        window.image_view,
        _pixmap_item(window.image_view),
    )
    for _ in range(4):
        _wheel(window.image_view, 120)
    assert window.image_view.dragMode() is QGraphicsView.DragMode.ScrollHandDrag

    window.show_source_image(str(source))
    assert window.image_view.dragMode() is QGraphicsView.DragMode.NoDrag
    _assert_fitted_with_margin(
        window.image_view,
        _pixmap_item(window.image_view),
    )

    _wheel(window.image_view, 120)
    window.fit_to_view_button.click()
    assert window.image_view.dragMode() is QGraphicsView.DragMode.NoDrag
    _assert_fitted_with_margin(
        window.image_view,
        _pixmap_item(window.image_view),
    )

    window.clear_image_display()
    assert not window.fit_to_view_button.isEnabled()


def _save_image(path: Path, size: QSize) -> None:
    image = QImage(size, QImage.Format.Format_RGB32)
    image.fill(0xFF336699)
    assert image.save(str(path))


def test_point_coordinates_after_zoom_pan_resize_and_hidpi_filename(qtbot, tmp_path):
    path = tmp_path / "scan@2x.png"
    _save_image(path, QSize(800, 600))
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(500, 400)
    view.show()
    view.show_image(str(path))
    assert _pixmap_item(view).boundingRect().width() == 800
    view.set_point_mode(True)
    received = []
    view.point_clicked.connect(lambda x, y, label: received.append((x, y, label)))
    for _ in range(3):
        _wheel(view, 120)
    view.horizontalScrollBar().setValue(view.horizontalScrollBar().value() + 20)
    view.verticalScrollBar().setValue(view.verticalScrollBar().value() + 15)
    view.resize(550, 420)
    target = QPointF(400, 300)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier,
                     view.mapFromScene(target))
    assert len(received) == 1
    assert received[0][0] == pytest.approx(400, abs=2)
    assert received[0][1] == pytest.approx(300, abs=2)
    assert received[0][2] == 0
    assert view.dragMode() is QGraphicsView.DragMode.NoDrag
    count = len(received)
    origin = view.viewport().rect().center()
    QTest.mousePress(view.viewport(), Qt.MouseButton.MiddleButton, pos=origin)
    QTest.mouseMove(view.viewport(), origin + QPoint(20, 10))
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.MiddleButton, pos=origin + QPoint(20, 10))
    assert len(received) == count


def _pixmap_item(view: ImageView) -> QGraphicsPixmapItem:
    items = [
        item
        for item in view.scene().items()
        if isinstance(item, QGraphicsPixmapItem)
    ]
    assert len(items) == 1
    return items[0]


def _candidate_items(view: ImageView) -> dict[str, QGraphicsPolygonItem]:
    return {
        str(item.data(0)): item
        for item in view.scene().items()
        if isinstance(item, QGraphicsPolygonItem)
    }


def _assert_fitted_with_margin(
    view: ImageView,
    item: QGraphicsPixmapItem,
) -> None:
    mapped_bounds = view.mapFromScene(item.sceneBoundingRect()).boundingRect()
    inner_viewport = view.viewport().rect().adjusted(15, 15, -15, -15)
    assert inner_viewport.contains(mapped_bounds)


def _wheel(
    view: ImageView,
    angle_delta_y: int,
    position: QPoint | None = None,
) -> None:
    local_position = QPointF(position or view.viewport().rect().center())
    event = QWheelEvent(
        local_position,
        QPointF(view.viewport().mapToGlobal(local_position.toPoint())),
        QPoint(),
        QPoint(0, angle_delta_y),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,
    )
    view.wheelEvent(event)


def _details(path: str) -> SelectedImageViewData:
    return SelectedImageViewData(
        image_id="stable-id",
        display_name=Path(path).name,
        dimensions_text="20 × 10 px",
        format_text=Path(path).suffix.lstrip(".").upper(),
        source_path_text=path,
        file_size_text="123 bytes",
        registered_at_text="2026-01-01T00:00:00+00:00",
        sha256_text="a" * 64,
        source_path=path,
    )


def _candidate(
    candidate_id: str,
    review_number: int,
    contour_points: tuple[tuple[int, int], ...],
) -> SegmentationCandidateViewData:
    return SegmentationCandidateViewData(
        candidate_id=candidate_id,
        review_number=review_number,
        display_text=f"Candidate {review_number}",
        confidence_text="0.80",
        area_text="400.0 px²",
        source_text="SAM",
        contour_points=contour_points,
    )
