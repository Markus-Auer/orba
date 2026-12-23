from __future__ import annotations

from enum import Enum
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QResizeEvent,
    QTransform,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from orba.presentation.desktop.view_models import (
    SamExemplarBox,
    SegmentationCandidateViewData,
)


_FIT_MARGIN_PX = 16
_ZOOM_STEP = 1.15
_MIN_ZOOM_LEVEL = 1.0
_MAX_ZOOM_LEVEL = 10.0
_CANDIDATE_COLOR = QColor("#00a6c8")
_SELECTED_CANDIDATE_COLOR = QColor("#f200ff")
_CANDIDATE_ID_DATA_KEY = 0


class ImageDisplayResult(Enum):
    DISPLAYED = "displayed"
    MISSING = "missing"
    UNREADABLE = "unreadable"


class ImageView(QGraphicsView):
    candidate_clicked = Signal(str)
    point_clicked = Signal(float, float, int)
    exemplar_drawing_changed = Signal(bool)
    exemplar_changed = Signal()
    exemplar_drawn = Signal(object)
    correction_box_drawn = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("imageView")

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._candidate_items: dict[str, QGraphicsPolygonItem] = {}
        self._draft_items: list[QGraphicsItem] = []
        self._point_mode = False
        self._exemplar_drawing = False
        self._correction_box_drawing = False
        self._exemplar_start: QPointF | None = None
        self._exemplar_box: SamExemplarBox | None = None
        self._exemplar_item = None
        self._prompt_label = 1
        self._pan_position: QPoint | None = None
        self._space_pan = False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._selected_candidate_id: str | None = None
        self._left_press_position: QPoint | None = None
        self._show_unselected_candidates = True
        self._candidate_overlay_suppressed = False
        self._zoom_level = _MIN_ZOOM_LEVEL
        self._is_fit_to_view = True
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setBackgroundBrush(QColor("#eeeeee"))
        self.show_empty_state()

    @property
    def selected_candidate_id(self) -> str | None:
        return self._selected_candidate_id

    def show_image(self, path: str) -> ImageDisplayResult:
        self._clear_scene()
        source_path = Path(path)

        try:
            if not source_path.exists() or not source_path.is_file():
                self.show_empty_state("Image file is missing")
                return ImageDisplayResult.MISSING
        except OSError:
            self.show_empty_state("Image could not be displayed")
            return ImageDisplayResult.UNREADABLE

        try:
            pixmap = QPixmap(path)
        except Exception:
            self.show_empty_state("Image could not be displayed")
            return ImageDisplayResult.UNREADABLE

        if pixmap.isNull():
            self.show_empty_state("Image could not be displayed")
            return ImageDisplayResult.UNREADABLE

        # Source coordinates are decoded pixels, including filenames with @2x metadata.
        pixmap.setDevicePixelRatio(1.0)
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        self.fit_to_view()
        return ImageDisplayResult.DISPLAYED

    def set_candidates(
        self, candidates: tuple[SegmentationCandidateViewData, ...]
    ) -> None:
        self.clear_candidates()
        if self._pixmap_item is None:
            return

        for candidate in candidates:
            polygon = QPolygonF(
                [
                    self._point_to_qpointf(x, y)
                    for x, y in candidate.contour_points
                ]
            )
            item = QGraphicsPolygonItem(polygon)
            item.setData(_CANDIDATE_ID_DATA_KEY, candidate.candidate_id)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            item.setZValue(1.0)
            self._scene.addItem(item)
            self._candidate_items[candidate.candidate_id] = item
        self._apply_candidate_styles()

    def select_candidate(self, candidate_id: str | None) -> None:
        selected_candidate_id = (
            candidate_id if candidate_id in self._candidate_items else None
        )
        if selected_candidate_id == self._selected_candidate_id:
            return

        previous_candidate_id = self._selected_candidate_id
        self._selected_candidate_id = selected_candidate_id
        for changed_candidate_id in (
            previous_candidate_id,
            selected_candidate_id,
        ):
            if changed_candidate_id is None:
                continue
            item = self._candidate_items.get(changed_candidate_id)
            if item is not None:
                self._apply_candidate_style(changed_candidate_id, item)

    def set_unselected_candidates_visible(self, is_visible: bool) -> None:
        self._show_unselected_candidates = is_visible
        self._apply_candidate_styles()

    def set_candidate_overlay_suppressed(self, suppressed: bool) -> None:
        self._candidate_overlay_suppressed = suppressed
        self._apply_candidate_styles()

    def clear_candidates(self) -> None:
        for item in self._candidate_items.values():
            self._scene.removeItem(item)
        self._candidate_items.clear()
        self._candidate_overlay_suppressed = False
        self._selected_candidate_id = None
        self._left_press_position = None

    def show_empty_state(self, message: str = "No image selected") -> None:
        self._clear_scene()
        empty_text = self._scene.addText(message)
        empty_text.setDefaultTextColor(QColor("#555555"))

        bounds = empty_text.boundingRect()
        empty_text.setPos(-bounds.width() / 2.0, -bounds.height() / 2.0)
        self._scene.setSceneRect(empty_text.sceneBoundingRect())

    def fit_to_view(self) -> None:
        if self._pixmap_item is None:
            return

        image_bounds = self._pixmap_item.sceneBoundingRect()
        viewport_size = self.viewport().size()
        available_width = max(
            1,
            viewport_size.width() - (2 * _FIT_MARGIN_PX),
        )
        available_height = max(
            1,
            viewport_size.height() - (2 * _FIT_MARGIN_PX),
        )
        scale_factor = min(
            available_width / image_bounds.width(),
            available_height / image_bounds.height(),
        )

        self._zoom_level = _MIN_ZOOM_LEVEL
        self._is_fit_to_view = True
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransform(QTransform.fromScale(scale_factor, scale_factor))
        self.centerOn(image_bounds.center())

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._is_fit_to_view:
            self.fit_to_view()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (self._point_mode or self._exemplar_drawing) and (
            event.button() == Qt.MouseButton.MiddleButton
            or (self._space_pan and event.button() == Qt.MouseButton.LeftButton)
        ):
            self._pan_position = event.position().toPoint()
            self._left_press_position = None
            event.accept()
            return
        if self._exemplar_drawing and event.button() == Qt.MouseButton.LeftButton:
            point = self._exemplar_image_point(event, clamp=False)
            self._exemplar_start = point
            event.accept()
            return
        if event.button() is Qt.MouseButton.LeftButton:
            self._left_press_position = event.position().toPoint()
        else:
            self._left_press_position = None
        if self._point_mode:
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pan_position is not None:
            position = event.position().toPoint()
            delta = position - self._pan_position
            self._pan_position = position
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        if self._exemplar_start is not None:
            self._render_exemplar_box(self._dragged_exemplar_box(event))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def keyPressEvent(self, event) -> None:
        if (self._point_mode or self._exemplar_drawing) and event.key() == Qt.Key.Key_Space:
            self._space_pan = True
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space:
            self._space_pan = False
        super().keyReleaseEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._pan_position is not None:
            self._pan_position = None
            self._left_press_position = None
            event.accept()
            return
        if self._exemplar_drawing and event.button() == Qt.MouseButton.LeftButton:
            box = self._dragged_exemplar_box(event)
            if box is not None and box[2] - box[0] >= 1 and box[3] - box[1] >= 1:
                if self._correction_box_drawing:
                    self.cancel_exemplar_drawing()
                    self.correction_box_drawn.emit(box)
                else:
                    self.set_exemplar_box(box)
                    self.cancel_exemplar_drawing()
                    self.exemplar_drawn.emit(box)
            else:
                self._exemplar_start = None
                self._render_exemplar_box(self._exemplar_box)
            event.accept()
            return
        press_position = self._left_press_position
        release_position = event.position().toPoint()
        self._left_press_position = None
        if not self._point_mode:
            super().mouseReleaseEvent(event)

        if (
            event.button() is not Qt.MouseButton.LeftButton
            or press_position is None
            or (release_position - press_position).manhattanLength()
            > QApplication.startDragDistance()
        ):
            return

        if self._point_mode:
            if self._pixmap_item is not None:
                point = self._pixmap_item.mapFromScene(self.mapToScene(release_position))
                bounds = self._pixmap_item.boundingRect()
                if bounds.contains(point):
                    pixmap = self._pixmap_item.pixmap()
                    x, y = point.x() * pixmap.width() / bounds.width(), point.y() * pixmap.height() / bounds.height()
                    if 0 <= x < pixmap.width() and 0 <= y < pixmap.height():
                        label = 0 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else self._prompt_label
                        self.point_clicked.emit(x, y, label)
            return
        candidate_id = self._candidate_id_at(release_position)
        if candidate_id is not None:
            self.candidate_clicked.emit(candidate_id)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap_item is None:
            event.ignore()
            return

        wheel_delta = event.angleDelta().y()
        if wheel_delta == 0:
            event.ignore()
            return

        requested_level = self._zoom_level * (
            _ZOOM_STEP ** (wheel_delta / 120.0)
        )
        new_level = min(
            _MAX_ZOOM_LEVEL,
            max(_MIN_ZOOM_LEVEL, requested_level),
        )
        if new_level == _MIN_ZOOM_LEVEL:
            self.fit_to_view()
            event.accept()
            return

        anchor_position = event.position().toPoint()
        scene_position_before_zoom = self.mapToScene(anchor_position)
        scale_change = new_level / self._zoom_level
        self.scale(scale_change, scale_change)
        mapped_anchor = self.mapFromScene(scene_position_before_zoom)
        viewport_offset = mapped_anchor - anchor_position
        self.horizontalScrollBar().setValue(
            self.horizontalScrollBar().value() + viewport_offset.x()
        )
        self.verticalScrollBar().setValue(
            self.verticalScrollBar().value() + viewport_offset.y()
        )
        self._zoom_level = new_level
        self._is_fit_to_view = False
        self._update_drag_mode()
        event.accept()

    def _clear_scene(self) -> None:
        self.cancel_exemplar_drawing()
        self._scene.clear()
        self._draft_items.clear()
        self._point_mode = False
        self._pan_position = None
        self._space_pan = False
        self._pixmap_item = None
        self._exemplar_item = None
        self._exemplar_box = None
        self._candidate_items.clear()
        self._candidate_overlay_suppressed = False
        self._selected_candidate_id = None
        self._left_press_position = None
        self._zoom_level = _MIN_ZOOM_LEVEL
        self._is_fit_to_view = True
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.resetTransform()

    def set_point_mode(self, active: bool, label: int = 1) -> None:
        if active:
            self.cancel_exemplar_drawing()
        self._point_mode = active
        self._prompt_label = label
        self.setCursor(Qt.CursorShape.CrossCursor if active else Qt.CursorShape.ArrowCursor)
        self._update_drag_mode()
        if not active:
            self._pan_position = None
            self._space_pan = False

    @property
    def has_source_image(self) -> bool:
        return self._pixmap_item is not None

    @property
    def exemplar_box(self) -> SamExemplarBox | None:
        return self._exemplar_box

    @property
    def exemplar_drawing(self) -> bool:
        return self._exemplar_drawing

    @property
    def correction_box_drawing(self) -> bool:
        return self._correction_box_drawing

    def set_correction_box_drawing(self, active: bool) -> None:
        if active and not self._correction_box_drawing:
            self.cancel_exemplar_drawing()
            self.set_point_mode(False)
            self.start_exemplar_drawing(correction=True)
        elif not active and self._correction_box_drawing:
            self.cancel_exemplar_drawing()

    def start_exemplar_drawing(self, *, correction: bool = False) -> None:
        if self._pixmap_item is None or self._point_mode or self._exemplar_drawing:
            return
        self._exemplar_drawing = True
        self._correction_box_drawing = correction
        self._left_press_position = None
        self.setFocus()
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._update_drag_mode()
        self.exemplar_drawing_changed.emit(True)

    def cancel_exemplar_drawing(self) -> None:
        if not self._exemplar_drawing:
            return
        self._exemplar_drawing = False
        self._correction_box_drawing = False
        self._exemplar_start = None
        self._pan_position = None
        self._space_pan = False
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self._update_drag_mode()
        self._render_exemplar_box(self._exemplar_box)
        self.exemplar_drawing_changed.emit(False)

    def set_exemplar_box(self, box: SamExemplarBox | None) -> None:
        self._exemplar_box = box if self._pixmap_item is not None else None
        self._render_exemplar_box(self._exemplar_box)
        self.exemplar_changed.emit()

    def _exemplar_image_point(self, event: QMouseEvent, *, clamp: bool) -> QPointF | None:
        if self._pixmap_item is None:
            return None
        point = self.mapToScene(event.position().toPoint())
        bounds = self._pixmap_item.sceneBoundingRect()
        if clamp:
            return QPointF(
                min(max(point.x(), bounds.left()), bounds.right()),
                min(max(point.y(), bounds.top()), bounds.bottom()),
            )
        return point if bounds.contains(point) else None

    def _dragged_exemplar_box(self, event: QMouseEvent) -> SamExemplarBox | None:
        end = self._exemplar_image_point(event, clamp=True)
        if self._exemplar_start is None or end is None:
            return None
        rect = QRectF(self._exemplar_start, end).normalized()
        return rect.left(), rect.top(), rect.right(), rect.bottom()

    def _render_exemplar_box(self, box: SamExemplarBox | None) -> None:
        if self._exemplar_item is not None:
            self._scene.removeItem(self._exemplar_item)
            self._exemplar_item = None
        if box is not None:
            x0, y0, x1, y1 = box
            pen = QPen(QColor("#ffb000"), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self._exemplar_item = self._scene.addRect(x0, y0, x1 - x0, y1 - y0, pen)
            self._exemplar_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self._exemplar_item.setZValue(3)

    def _update_drag_mode(self) -> None:
        mode = (QGraphicsView.DragMode.NoDrag
                if self._point_mode or self._exemplar_drawing or self._is_fit_to_view
                else QGraphicsView.DragMode.ScrollHandDrag)
        self.setDragMode(mode)

    def show_point_draft(self, points, contour=(), geometry=None, boxes=()) -> None:
        self._clear_draft_items()
        if self._pixmap_item is None:
            return
        if geometry is not None:
            item = self._scene.addRect(geometry.roi_x_px, geometry.roi_y_px,
                                       geometry.roi_width_px, geometry.roi_height_px)
            pen = QPen(QColor("#8e44ad"), 1, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            item.setPen(pen)
            item.setZValue(2)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self._draft_items.append(item)
        if contour:
            item = self._scene.addPolygon(QPolygonF([QPointF(x, y) for x, y in contour]))
            pen = QPen(QColor("#d000c8"), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            item.setPen(pen)
            item.setBrush(QColor(208, 0, 200, 45))
            item.setZValue(3)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self._draft_items.append(item)
        for box in boxes:
            x0, y0, x1, y1 = box
            pen = QPen(QColor("#00852b"), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            item = self._scene.addRect(x0, y0, x1 - x0, y1 - y0, pen)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            item.setZValue(3)
            self._draft_items.append(item)
        for point in points:
            path = QPainterPath()
            if point.label == 1:
                path.moveTo(-5, 0); path.lineTo(5, 0)
                path.moveTo(0, -5); path.lineTo(0, 5)
            else:
                path.moveTo(-4, -4); path.lineTo(4, 4)
                path.moveTo(-4, 4); path.lineTo(4, -4)
            marker = QGraphicsPathItem(path)
            pen = QPen(QColor("#00852b" if point.label else "#d00000"), 2)
            pen.setCosmetic(True)
            marker.setPen(pen)
            marker.setPos(point.x, point.y)
            marker.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            marker.setZValue(4)
            marker.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self._scene.addItem(marker)
            self._draft_items.append(marker)

    def show_split_draft(self, anchors, geometry) -> None:
        self.show_point_draft((), geometry=geometry)
        if self._pixmap_item is None:
            return
        for number, (x, y) in enumerate(anchors, 1):
            marker = self._scene.addEllipse(-9, -9, 18, 18, QPen(Qt.GlobalColor.white),
                                            QBrush(QColor("#16334a")))
            marker.setPos(x, y)
            marker.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            marker.setZValue(4)
            marker.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            label = QGraphicsSimpleTextItem(str(number), marker)
            label.setBrush(QBrush(Qt.GlobalColor.white))
            label.setPos(-label.boundingRect().center())
            label.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self._draft_items.append(marker)

    def _clear_draft_items(self) -> None:
        for item in self._draft_items:
            self._scene.removeItem(item)
        self._draft_items.clear()

    def _apply_candidate_styles(self) -> None:
        for candidate_id, item in self._candidate_items.items():
            self._apply_candidate_style(candidate_id, item)

    def _apply_candidate_style(
        self,
        candidate_id: str,
        item: QGraphicsPolygonItem,
    ) -> None:
        is_selected = candidate_id == self._selected_candidate_id
        item.setVisible(not self._candidate_overlay_suppressed and (is_selected or self._show_unselected_candidates))
        color = (
            _SELECTED_CANDIDATE_COLOR
            if is_selected
            else _CANDIDATE_COLOR
        )
        pen = QPen(color, 4.0 if is_selected else 2.0)
        pen.setCosmetic(True)
        item.setPen(pen)
        fill_color = QColor(color)
        fill_color.setAlpha(55 if is_selected else 28)
        item.setBrush(QBrush(fill_color))

    def _candidate_id_at(self, viewport_position: QPoint) -> str | None:
        scene_position = self.mapToScene(viewport_position)
        for item in self._scene.items(
            scene_position,
            Qt.ItemSelectionMode.IntersectsItemShape,
            Qt.SortOrder.DescendingOrder,
            self.viewportTransform(),
        ):
            candidate_id = item.data(_CANDIDATE_ID_DATA_KEY)
            if (
                isinstance(candidate_id, str)
                and self._candidate_items.get(candidate_id) is item
            ):
                return candidate_id
        return None

    @staticmethod
    def _point_to_qpointf(x: int, y: int) -> QPointF:
        return QPointF(float(x), float(y))
