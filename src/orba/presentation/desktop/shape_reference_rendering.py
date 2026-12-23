"""Shared schematic rendering. AFM imagery is never an input."""
from math import ceil, floor

import numpy as np
from PySide6.QtCore import QBuffer, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen

from orba.infrastructure.mask_shape_averaging import raster_arrays


def shape_image(raster, occupancy=False, *, boundary_only=False):
    mask, foreground, support = raster_arrays(raster)
    rgba = np.zeros((raster.height, raster.width, 4), np.uint8)
    if occupancy:
        probability = np.divide(foreground, support, out=np.zeros_like(foreground, dtype=np.float32), where=support > 0)
        rgba[..., 0] = 255 - (probability * 210).astype(np.uint8)
        rgba[..., 1] = 255 - (probability * 130).astype(np.uint8)
        rgba[..., 2] = 255 - (probability * 30).astype(np.uint8)
        rgba[..., 3] = (support > 0) * 255
    else:
        interior = mask.astype(bool)
        padded = np.pad(interior, 1)
        boundary = interior & ~(padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:])
        if not boundary_only:
            rgba[interior] = (220, 225, 228, 255)
        rgba[boundary] = (55, 65, 70, 255)
    return QImage(rgba.data, raster.width, raster.height, raster.width * 4, QImage.Format.Format_RGBA8888).copy()


def canvas_rect(raster):
    return QRectF(raster.origin[0]-.5, raster.origin[1]-.5, raster.width, raster.height)


def footprint_bounds(raster, sites):
    rect = canvas_rect(raster)
    for site in sites:
        rect = rect.united(QRectF(site.position.x-site.radius, site.position.y-site.radius,
                                 2*site.radius, 2*site.radius))
    return rect


def paint_grid(painter, raster, grid, scale, exposed=None, *, contrast=False):
    if not grid.visible or grid.spacing * scale < 3:
        return
    rect = canvas_rect(raster)
    if exposed is not None:
        rect = rect.intersected(exposed)
    pen = QPen(QColor(130, 145, 155, 130))
    pen.setCosmetic(True)
    s = grid.spacing
    pens = [pen]
    if contrast:
        halo = QPen(QColor(255, 255, 255, 180))
        halo.setCosmetic(True)
        halo.setWidth(3)
        pen.setColor(QColor(85, 100, 110, 210))
        pens.insert(0, halo)
    for current in pens:
        painter.setPen(current)
        for i in range(ceil(rect.left()/s), floor(rect.right()/s)+1):
            painter.drawLine(QPointF(i*s, rect.top()), QPointF(i*s, rect.bottom()))
        for j in range(ceil(rect.top()/s), floor(rect.bottom()/s)+1):
            painter.drawLine(QPointF(rect.left(), j*s), QPointF(rect.right(), j*s))


def paint_label(painter, point, text, *, contrast=False):
    if contrast:
        path = QPainterPath()
        path.addText(point, painter.font(), text)
        halo = QPen(Qt.GlobalColor.white, 3)
        halo.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.strokePath(path, halo)
    painter.drawText(point, text)


def paint_sites(painter, raster, sites, scale, selected=None, *, ghost=False, contrast=False):
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    radius = 6 / max(scale, 1e-9)
    font = QFont("Sans Serif")
    font.setPixelSize(12)
    for site in sites:
        point = QPointF(site.position.x, site.position.y)
        valid = raster.contains(site.position)
        color = QColor("#7b50ab" if ghost else "#d55a38" if not valid else "#157ca5")
        if ghost:
            color.setAlpha(100)
        painter.setBrush(color)
        pen = QPen(QColor("#f200ff") if site.site_id == selected else color)
        pen.setCosmetic(True)
        pen.setWidth(2)
        if contrast:
            halo = QPen(Qt.GlobalColor.white)
            halo.setCosmetic(True)
            halo.setWidth(5)
            painter.setPen(halo)
            painter.drawEllipse(point, radius, radius)
        painter.setPen(pen)
        fill = QColor(color)
        fill.setAlpha(30 if ghost else 40)
        painter.setBrush(fill)
        painter.drawEllipse(point, site.radius, site.radius)
        painter.setBrush(color)
        painter.drawEllipse(point, radius, radius)
        painter.save()
        painter.translate(point)
        painter.scale(1/max(scale, 1e-9), 1/max(scale, 1e-9))
        painter.setFont(font)
        painter.setPen(QColor("#222222"))
        metrics = QFontMetricsF(font)
        label = str(site.number)
        width = metrics.horizontalAdvance(label)
        rect = canvas_rect(raster)
        label_x = -8-width if site.position.x+(8+width)/max(scale, 1e-9) > rect.right() else 8
        label_y = 18 if site.position.y-(7+metrics.height())/max(scale, 1e-9) < rect.top() else -7
        paint_label(painter, QPointF(label_x, label_y), label, contrast=contrast)
        painter.restore()
    painter.restore()


def render_png(computation, definition, include_grid=True):
    raster = computation.raster
    bounds = footprint_bounds(raster, definition.sites)
    scale = 1160 / max(bounds.width(), bounds.height())
    width, height = ceil(bounds.width()*scale)+40, ceil(bounds.height()*scale)+40
    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.white)
    painter = QPainter(image)
    painter.translate(20, 20)
    painter.scale(scale, scale)
    painter.translate(-bounds.left(), -bounds.top())
    painter.drawImage(canvas_rect(raster), shape_image(raster))
    if include_grid:
        from dataclasses import replace
        paint_grid(painter, raster, replace(definition.grid, visible=True), scale)
    paint_sites(painter, raster, definition.sites, scale)
    painter.end()
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(buffer, "PNG"):
        raise OSError("Could not encode reference PNG")
    transform = {"scale": scale, "offset_x": 20-scale*bounds.left(),
                 "offset_y": 20-scale*bounds.top(), "width": width, "height": height,
                 "grid_included": bool(include_grid)}
    return bytes(buffer.data()), transform
