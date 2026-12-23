"""A layered schematic canvas with scientific-coordinate mouse events."""
from math import floor, hypot

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QContextMenuEvent, QPainter, QPen
from PySide6.QtWidgets import QApplication, QGraphicsItem, QGraphicsScene, QGraphicsView, QSizePolicy

from orba.presentation.desktop.shape_reference_rendering import (
    canvas_rect, footprint_bounds, paint_grid, paint_label, paint_sites, shape_image,
)


class _ReferenceLayers(QGraphicsItem):
    def __init__(self, raster, definition, occupancy=False, ghosts=(), previous=None):
        super().__init__()
        self.raster, self.definition = raster, definition
        self.image = shape_image(raster, occupancy)
        self.ghosts, self.selected = ghosts, None
        self.previous = previous
        self.previous_image = shape_image(previous) if previous else None
        self.overlay = None
        self.overlay_visible = True
        self.overlay_opacity = .45
        self.boundary = None
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemUsesExtendedStyleOption)

    def boundingRect(self):
        rect = footprint_bounds(self.raster, (*self.definition.sites, *self.ghosts))
        if self.previous:
            rect = rect.united(canvas_rect(self.previous))
        for site in (*self.definition.sites, *self.ghosts):
            rect = rect.united(QRectF(site.position.x-1, site.position.y-1, 2, 2))
        return rect.adjusted(-5, -5, 5, 5)

    def paint(self, painter, option, widget=None):
        scale = abs(painter.worldTransform().m11())
        if self.previous_image:
            painter.save()
            painter.setOpacity(.20)
            painter.drawImage(canvas_rect(self.previous), self.previous_image)
            painter.restore()
        painter.drawImage(canvas_rect(self.raster), self.image)
        contrast = self.overlay is not None and self.overlay_visible and self.overlay_opacity > 0
        if contrast:
            painter.save()
            painter.setOpacity(self.overlay_opacity)
            painter.drawImage(canvas_rect(self.raster), self.overlay)
            painter.restore()
            # Preserve the consensus boundary even at full AFM opacity.
            painter.drawImage(canvas_rect(self.raster), self.boundary)
        paint_grid(painter, self.raster, self.definition.grid, scale, option.exposedRect, contrast=contrast)
        paint_sites(painter, self.raster, self.ghosts, scale, ghost=True, contrast=contrast)
        paint_sites(painter, self.raster, self.definition.sites, scale, self.selected, contrast=contrast)


class ShapeReferenceCanvas(QGraphicsView):
    point_requested = Signal(float, float, object)
    selection_changed = Signal(object)
    delete_requested = Signal()
    scale_changed = Signal()
    site_menu_requested = Signal(object, object)
    drag_requested = Signal(float, float, object)
    radius_drag_started = Signal(str)
    radius_requested = Signal(float, str)
    radius_drag_finished = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(Qt.GlobalColor.white)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.layer = None
        self.editable = False
        self.selected = None
        self._press = self._pan = None
        self._drag_id = None
        self._fit = True
        self.drag_preview = None
        self._resize_id = None
        self._resize_offset = None
        self._resize_moved = False

    def sizeHint(self):
        metrics = self.fontMetrics()
        return QSize(metrics.horizontalAdvance("M")*40, metrics.lineSpacing()*24)

    def display(self, raster, definition, *, occupancy=False, ghosts=(), previous=None,
                empty_message="Generate an average shape from saved alignments."):
        self.cancel_drag()
        old_rect = self.layer.boundingRect() if self.layer else None
        self.scene().clear()
        self.layer = None
        if raster is None:
            self.resetTransform()
            self.scene().addText(empty_message)
            self.scene().setSceneRect(self.scene().itemsBoundingRect())
            self._fit = True
            return
        self.layer = _ReferenceLayers(raster, definition, occupancy, ghosts, previous)
        self.layer.selected = self.selected
        self.scene().addItem(self.layer)
        self.scene().setSceneRect(self.layer.boundingRect())
        if old_rect is None or self._fit:
            self.fit_shape()

    def update_definition(self, definition):
        """Radius-only edits retain the AFM overlay, selection, and viewport."""
        if self.layer:
            center = self.mapToScene(self.viewport().rect().center())
            transform = self.transform()
            self.layer.prepareGeometryChange()
            self.layer.definition = definition
            self.scene().setSceneRect(self.layer.boundingRect())
            self.setTransform(transform)
            self.centerOn(center)
            self.layer.update()
            self.viewport().update()

    def select(self, site_id):
        if site_id != self.selected and self._resize_id is not None:
            self.cancel_drag()
        self.selected = site_id
        if self.layer:
            self.layer.selected = site_id
            self.layer.update()
        self.viewport().update()

    def resize_handle_rect(self):
        """Handle in logical viewport pixels, attached to the scientific circle."""
        site = next((s for s in self.layer.definition.sites if s.site_id == self.selected), None) if self.layer else None
        if not self.editable or site is None:
            return QRectF()
        center = self.viewportTransform().map(QPointF(site.position.x, site.position.y))
        edge = self.viewportTransform().map(QPointF(site.position.x+site.radius, site.position.y))
        # Keep tiny projected circles' handles separate from the center marker.
        return QRectF(max(edge.x(), center.x()+10), edge.y()-4, 8, 8)

    def _hit_resize_handle(self, position):
        rect = self.resize_handle_rect()
        return not rect.isEmpty() and rect.adjusted(-2, -2, 2, 2).contains(position)

    def set_reference_overlay(self, image):
        if self.layer:
            self.layer.overlay = image
            if image is not None and self.layer.boundary is None:
                self.layer.boundary = shape_image(self.layer.raster, boundary_only=True)
            self.layer.update()

    def set_overlay_appearance(self, visible, opacity):
        if self.layer:
            self.layer.overlay_visible = visible
            self.layer.overlay_opacity = opacity / 100
            self.layer.update()
        self.viewport().update()

    def fit_shape(self):
        if self.layer:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._fit = True
        self.scale_changed.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit:
            self.fit_shape()

    def showEvent(self, event):
        super().showEvent(event)
        if self._fit:
            self.fit_shape()

    def contextMenuEvent(self, event):
        identity = self.selected if event.reason() == QContextMenuEvent.Reason.Keyboard or self._hit_resize_handle(event.pos()) else self._hit(event.pos())
        self.site_menu_requested.emit(identity, event.globalPos())
        event.accept()

    def set_drag_preview(self, origin, destination, valid, grid=None, reason=""):
        self.drag_preview = (origin, destination, valid, grid, reason)
        self.viewport().update()

    def cancel_drag(self, *, accept_resize=False):
        resizing = self._resize_id is not None
        self._resize_id = self._resize_offset = None
        self._resize_moved = False
        self._press = self._drag_id = self.drag_preview = None
        self._pan = None
        if resizing:
            self.radius_drag_finished.emit(accept_resize)
        self.viewport().unsetCursor()
        self.viewport().update()

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        handle = self.resize_handle_rect()
        if not handle.isEmpty():
            site = next(s for s in self.layer.definition.sites if s.site_id == self.selected)
            edge = self.viewportTransform().map(QPointF(site.position.x+site.radius, site.position.y))
            painter.save()
            painter.resetTransform()
            painter.setPen(QPen(QColor("#9b008f"), 2))
            painter.drawLine(edge, QPointF(handle.left(), handle.center().y()))
            painter.setBrush(Qt.GlobalColor.white)
            painter.drawRect(handle)
            painter.restore()
        if not self.drag_preview:
            return
        origin, destination, valid, grid, reason = self.drag_preview
        scale = max(abs(self.transform().m11()), 1e-9)
        color = QColor("#157ca5" if valid else "#c43d25")
        pen = QPen(color)
        pen.setCosmetic(True)
        pen.setWidth(2)
        painter.save()
        painter.setPen(pen)
        painter.setBrush(QColor(color.red(), color.green(), color.blue(), 80))
        point = QPointF(destination.x, destination.y)
        site = next((s for s in self.layer.definition.sites if s.site_id == self._drag_id), None) if self.layer else None
        if site:
            painter.drawEllipse(point, site.radius, site.radius)
        contrast = self.layer and self.layer.overlay is not None and self.layer.overlay_visible and self.layer.overlay_opacity > 0
        if contrast:
            halo = QPen(Qt.GlobalColor.white)
            halo.setCosmetic(True)
            halo.setWidth(5)
            painter.setPen(halo)
            painter.drawLine(QPointF(origin.x, origin.y), point)
            if grid is not None:
                painter.drawRect(QRectF(destination.x-grid/2, destination.y-grid/2, grid, grid))
            painter.drawEllipse(point, 9/scale, 9/scale)
            painter.setPen(pen)
        painter.drawLine(QPointF(origin.x, origin.y), point)
        if grid is not None:
            painter.drawRect(QRectF(destination.x-grid/2, destination.y-grid/2, grid, grid))
        painter.drawEllipse(point, 9/scale, 9/scale)
        painter.translate(point)
        painter.scale(1/scale, 1/scale)
        paint_label(painter, QPointF(12, 22), reason if not valid else f"({destination.x:.2f}, {destination.y:.2f})",
                    contrast=contrast)
        painter.restore()

    def wheelEvent(self, event):
        self.cancel_drag()
        if self.layer:
            factor = 1.15 if event.angleDelta().y() > 0 else 1/1.15
            scale = self.transform().m11() * factor
            if .02 <= scale <= 200:
                self.scale(factor, factor)
                self._fit = False
                self.scale_changed.emit()
        event.accept()

    def _hit(self, position, radius=9):
        if self.layer:
            for site in reversed(self.layer.definition.sites):
                displayed = self.mapFromScene(QPointF(site.position.x, site.position.y))
                if hypot(displayed.x()-position.x(), displayed.y()-position.y()) <= radius:
                    return site.site_id
        return None

    def mousePressEvent(self, event):
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if event.button() == Qt.MouseButton.MiddleButton or (event.button() == Qt.MouseButton.LeftButton and event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self._pan = event.position()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.layer:
            self._press = event.position()
            # Exact center clicks still select/move a neighboring site when
            # its marker overlaps the selected circle's handle.
            if self._hit(event.position(), radius=3) is None and self._hit_resize_handle(event.position()):
                self._fit = False
                self._resize_id = self.selected
                site = next(s for s in self.layer.definition.sites if s.site_id == self.selected)
                self._resize_offset = self.mapToScene(event.position().toPoint())-QPointF(site.position.x+site.radius, site.position.y)
                self.radius_drag_started.emit(self._resize_id)
                self.viewport().setCursor(Qt.CursorShape.SizeHorCursor)
                return
            self._drag_id = self._hit(event.position())
            self.selection_changed.emit(self._drag_id)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._resize_id is not None:
            if not self.editable:
                self.cancel_drag()
            elif self._resize_moved or (event.position()-self._press).manhattanLength() >= QApplication.startDragDistance():
                self._resize_moved = True
                self._request_radius(event.position())
            return
        if self._pan is not None:
            delta = event.position()-self._pan
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-round(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-round(delta.y()))
            self._pan = event.position()
            self._fit = False
            return
        if self.editable and self._drag_id is not None and self._press is not None:
            if (event.position()-self._press).manhattanLength() >= QApplication.startDragDistance():
                point = self.mapToScene(event.position().toPoint())
                self.drag_requested.emit(point.x(), point.y(), self._drag_id)
            return
        super().mouseMoveEvent(event)
        self.viewport().setCursor(Qt.CursorShape.SizeHorCursor if self._hit_resize_handle(event.position()) else Qt.CursorShape.ArrowCursor)

    def _request_radius(self, position):
        site = next(s for s in self.layer.definition.sites if s.site_id == self._resize_id)
        point = self.mapToScene(position.toPoint())-self._resize_offset
        radius = hypot(point.x()-site.position.x, point.y()-site.position.y)
        limit = floor(hypot(self.layer.raster.width, self.layer.raster.height)*100)/100
        self.radius_requested.emit(max(1., min(limit, round(radius, 2))), self._resize_id)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._resize_id is not None:
            if self.editable and (self._resize_moved or (event.position()-self._press).manhattanLength() >= QApplication.startDragDistance()):
                self._request_radius(event.position())
            self.cancel_drag(accept_resize=self.editable)
            return
        if self._pan is not None:
            self._pan = None
            return
        if event.button() == Qt.MouseButton.LeftButton and self._press is not None:
            moved = (event.position()-self._press).manhattanLength() >= QApplication.startDragDistance()
            if self.editable and (self._drag_id is None and not moved or self._drag_id is not None and moved):
                point = self.mapToScene(event.position().toPoint())
                self.point_requested.emit(point.x(), point.y(), self._drag_id)
            self.cancel_drag()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self._press is not None:
            self.cancel_drag()
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.editable:
            self.delete_requested.emit()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event):
        self.cancel_drag()
        super().focusOutEvent(event)
