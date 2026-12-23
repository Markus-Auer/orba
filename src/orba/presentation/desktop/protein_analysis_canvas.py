"""Common scientific frame; zoom and display interpolation never affect measurements."""
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygonF, QTransform
from PySide6.QtWidgets import QApplication, QGraphicsItem, QGraphicsScene, QGraphicsView

from orba.domain.alignment import RigidTransform


class ProteinAnalysisCanvas(QGraphicsView):
    site_selected = Signal(str)
    show_site_markers = True

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setMinimumSize(200, 160)
        self.setBackgroundBrush(QColor("#252a30"))
        self.site_points = {}
        self.footprints = {}
        self.layers = {}
        self.overlays_visible = True
        self.candidate_id = None
        self.had_preview = False

    def fit(self):
        if not self.sceneRect().isEmpty():
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event):
        factor = 1.2 if event.angleDelta().y() > 0 else 1/1.2
        if .05 <= self.transform().m11()*factor <= 100:
            self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
            self.scale(factor, factor)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if self.overlays_visible and self.site_points:
            point = self.mapToScene(event.position().toPoint())
            identity = min(self.site_points, key=lambda s: (self.site_points[s]-point).manhattanLength())
            self.site_selected.emit(identity)
        event.accept()

    def set_overlays_visible(self, visible):
        self.overlays_visible = visible
        for layer, items in self.layers.items():
            for item in items:
                item.setVisible(visible and (layer != "sites" or self.show_site_markers))

    def draw_result(self, run, candidate, selected_site, preview=None, *, fit=False, show_bright=False):
        old_transform = self.transform()
        old_center = self.mapToScene(self.viewport().rect().center())
        self.footprints.clear()
        self.scene().clear()
        self.layers = {"outline": [], "sites": [], "bright_pixels": [], "expected_footprints": [], "site_labels": []}
        self.site_points = {}
        if run is None or candidate is None:
            self.candidate_id = None
            self.had_preview = False
            self.scene().addText("Select a saved analysis and a candidate.").setDefaultTextColor(QColor("white"))
            return
        geometry = next(c for c in run.manifest["candidates"] if c["candidate_id"] == candidate.candidate_id)
        transform = RigidTransform(**geometry["transform"]) if geometry["transform"] else RigidTransform()
        preview_bounds = None
        if preview:
            buffer, origin = preview[:2]
            item = self.add_image(buffer, origin, transform, Qt.TransformationMode.SmoothTransformation)
            preview_bounds = item.mapRectToScene(item.boundingRect())
            if show_bright and len(preview) == 3 and preview[2][0] == selected_site:
                _, overlay, origin = preview[2]
                pixels = self.add_image(overlay, origin, transform, Qt.TransformationMode.FastTransformation)
                self.layers["bright_pixels"].append(pixels)
        else:
            text = self.scene().addText("Geometry only — original AFM unavailable")
            text.setDefaultTextColor(QColor("white"))
            text.setScale(.5)
        outline = QPolygonF([QPointF(*transform.apply(tuple(p))) for p in geometry["contour"]])
        bounds = outline.boundingRect()
        if preview_bounds is not None:
            bounds = bounds.united(preview_bounds)
        pen = QPen(QColor("#aab7c4")); pen.setCosmetic(True)
        self.layers["outline"].append(self.scene().addPolygon(outline, pen))
        if geometry["transform"] is None:
            label = self.scene().addSimpleText("No saved alignment: reference sites cannot be mapped")
            label.setBrush(QColor("white")); label.setScale(.3)
            self.set_overlays_visible(self.overlays_visible)
            self.setSceneRect(bounds.adjusted(-5, -5, 5, 5))
            self.fit()
            return
        for site in run.manifest["sites"]:
            color = QColor("#63c6fa" if site["site_id"] == selected_site else "#d4dce3")
            x, y = site["x"], site["y"]
            self.site_points[site["site_id"]] = QPointF(x, y)
            pen = QPen(color, 3 if site["site_id"] == selected_site else 1)
            pen.setCosmetic(True)
            radius = site["radius"]
            expected = self.scene().addEllipse(x-radius, y-radius, 2*radius, 2*radius, pen,
                QColor(100, 170, 220, 30))
            expected.setToolTip(f"Expected footprint radius {radius:g} source pixels")
            self.footprints[site["site_id"]] = expected
            self.layers["expected_footprints"].append(expected)
            bounds = bounds.united(expected.rect())
            self.layers["sites"].append(self.scene().addEllipse(x-1, y-1, 2, 2, pen))
            label = self.scene().addSimpleText(str(site["number"]))
            self.layers["site_labels"].append(label)
            label.setBrush(color)
            label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            label.setPos(x+1, y+1)
            label.setToolTip(f"Site {site['number']} · footprint radius {radius:g} source pixels")
        self.set_overlays_visible(self.overlays_visible)
        self.setSceneRect(bounds.adjusted(-5, -5, 5, 5))
        changed = self.candidate_id != candidate.candidate_id or (preview is not None and not self.had_preview)
        self.candidate_id = candidate.candidate_id
        self.had_preview = preview is not None
        if fit or changed:
            self.fit()
        else:
            self.setTransform(old_transform)
            self.centerOn(old_center)

    def add_image(self, buffer, origin, transform, sampling):
        image = QImage(buffer.rgba, buffer.width, buffer.height, buffer.width*4, QImage.Format.Format_RGBA8888)
        item = self.scene().addPixmap(QPixmap.fromImage(image))
        xx, xy, yx, yy = transform.linear
        # Source integer coordinates refer to the center of each pixmap cell.
        x, y = transform.apply((origin[0]-.5, origin[1]-.5))
        item.setTransform(QTransform(xx, yx, xy, yy, x, y))
        item.setTransformationMode(sampling)
        return item


class ManualParticleCanvas(ProteinAnalysisCanvas):
    site_clicked = Signal(str)
    show_site_markers = False

    def __init__(self, parent=None):
        super().__init__(parent)
        self.circles = ()
        self.editable_sites = frozenset()
        self._press = None
        self._display = None

    def set_overlays_visible(self, visible):
        self._press = None
        super().set_overlays_visible(visible)

    def display(self, run, candidate, selected_site, preview, matrix, editable_sites):
        # Keep the image, zoom and an in-progress gesture intact during cell saves.
        key = (run.analysis_id, candidate.candidate_id) if run and candidate else None
        current = (key, preview[0] if preview else None)
        if self._display is None or key != self._display[0] or current[1] is not self._display[1]:
            self._press = None
            self.draw_result(run, candidate, None, preview, fit=self._display is None or key != self._display[0])
            self._display = current
            self.circles = run.manifest["sites"] if key and self.footprints else ()
            for label in self.layers["site_labels"]:
                label.setZValue(1)
                label.setBrush(QColor("white"))
                label.setPen(QPen(QColor("#202020"), 0.7))
        self.editable_sites = editable_sites
        if matrix is None:
            return
        for site in self.circles:
            sid = site["site_id"]
            present = matrix.value(candidate.candidate_id, sid)
            color = QColor("#38dc74" if present else "#ff5555")
            pen = QPen(color, 3 if sid == selected_site else 1.5)
            pen.setCosmetic(True)
            footprint = self.footprints[sid]
            footprint.setPen(pen)
            color.setAlpha(64)
            footprint.setBrush(color)
            hint = "Click to toggle" if sid in editable_sites else "Image-based editing unavailable"
            footprint.setToolTip(f"Site {site['number']} · {present} · {hint}")

    def site_at(self, position):
        if not self.overlays_visible:
            return None
        point = self.mapToScene(position)
        hits = []
        for site in self.circles:
            distance = (site["x"]-point.x())**2 + (site["y"]-point.y())**2
            if distance <= site["radius"]**2:
                hits.append((distance, site["number"], site["site_id"]))
        return min(hits)[2] if hits else None

    def mousePressEvent(self, event):
        self._press = None
        if event.button() == Qt.MouseButton.LeftButton:
            position = event.position().toPoint()
            site = self.site_at(position)
            if site in self.editable_sites:
                self._press = position, site
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        # Qt delivers a double-click in place of the second press.
        self.mousePressEvent(event)

    def mouseMoveEvent(self, event):
        self._check_drag(event)
        if self._press:
            # Keep hand-drag scrolling from moving the image during a click.
            event.accept()
            return
        super().mouseMoveEvent(event)

    def wheelEvent(self, event):
        self._press = None
        super().wheelEvent(event)

    def _check_drag(self, event):
        if self._press:
            distance = (event.position().toPoint() - self._press[0]).manhattanLength()
            if distance >= QApplication.startDragDistance():
                self._press = None

    def mouseReleaseEvent(self, event):
        self._check_drag(event)
        press, self._press = self._press, None
        site = self.site_at(event.position().toPoint()) if press else None
        super().mouseReleaseEvent(event)
        if (press and event.button() == Qt.MouseButton.LeftButton
                and site == press[1] and site in self.editable_sites):
            self.site_clicked.emit(site)

    def hideEvent(self, event):
        self._press = None
        super().hideEvent(event)


class AutomaticProteinsCanvas(ProteinAnalysisCanvas):
    clicked = Signal(QPointF)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._press = None

    def draw_candidate(self, candidate_id, contour, proteins, preview, selected_protein=None, *,
                       assigned_proteins=None, highlighted_proteins=(),
                       preview_message="Geometry only — original AFM unavailable"):
        old_transform = self.transform()
        old_center = self.mapToScene(self.viewport().rect().center())
        self.scene().clear()
        self.layers = {"outline": [], "proteins": []}
        if candidate_id is None:
            self.candidate_id = None
            self.scene().addText("Select a candidate.").setDefaultTextColor(QColor("white"))
            return
        # Detection needs no alignment, so the candidate stays in source orientation.
        outline = QPolygonF([QPointF(x, y) for x, y in contour])
        bounds = outline.boundingRect()
        if preview:
            item = self.add_image(*preview, RigidTransform(), Qt.TransformationMode.SmoothTransformation)
            bounds = bounds.united(item.mapRectToScene(item.boundingRect()))
        else:
            text = self.scene().addText(preview_message)
            text.setDefaultTextColor(QColor("white"))
            text.setScale(.5)
        pen = QPen(QColor("#aab7c4")); pen.setCosmetic(True)
        self.layers["outline"].append(self.scene().addPolygon(outline, pen))
        for protein in proteins:
            selected = protein["number"] == selected_protein or protein["number"] in highlighted_proteins
            color = "#ffd23f" if assigned_proteins is None or protein["number"] in assigned_proteins else "#aab7c4"
            pen = QPen(QColor("#63c6fa" if selected else color), 3 if selected else 1.5)
            pen.setCosmetic(True)
            item = self.scene().addPolygon(QPolygonF([QPointF(x, y) for x, y in protein["contour"]]), pen)
            item.setData(0, protein["number"])
            added = " · added by hand" if protein.get("manual") else ""
            item.setToolTip(f"Protein {protein['number']} · {protein['area_px']} source pixels{added}")
            self.layers["proteins"].append(item)
            bounds = bounds.united(item.polygon().boundingRect())
        self.set_overlays_visible(self.overlays_visible)
        self.setSceneRect(bounds.adjusted(-5, -5, 5, 5))
        changed = self.candidate_id != candidate_id
        self.candidate_id = candidate_id
        if changed:
            self.fit()
        else:
            self.setTransform(old_transform)
            self.centerOn(old_center)

    def protein_at(self, point):
        if not self.overlays_visible:
            return None
        hits = [item.data(0) for item in self.layers["proteins"]
                if item.polygon().containsPoint(point, Qt.FillRule.OddEvenFill)]
        return hits[0] if hits else None

    def inside_candidate(self, point):
        return any(item.polygon().containsPoint(point, Qt.FillRule.OddEvenFill) for item in self.layers["outline"])

    def mousePressEvent(self, event):
        # Remember where a click starts; dragging pans as in the other tabs.
        position = event.position().toPoint()
        self._press = (position, self.mapToScene(position)) if event.button() == Qt.MouseButton.LeftButton else None
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        press, self._press = self._press, None
        super().mouseReleaseEvent(event)
        if (press and event.button() == Qt.MouseButton.LeftButton
                and (event.position().toPoint()-press[0]).manhattanLength() < QApplication.startDragDistance()):
            self.clicked.emit(press[1])


class AutomaticOccupancyCanvas(AutomaticProteinsCanvas):
    def draw_occupancy(self, candidate, geometry, definitions, proteins, selected_site, preview, *, current=True):
        self.site_points = {}
        if candidate is None:
            self.draw_candidate(None, None, (), None)
            return
        changed = self.candidate_id != candidate.candidate_id
        assigned = {a.protein_number for site in candidate.sites for a in site.assignments}
        highlighted = {a.protein_number for site in candidate.sites if site.site_id == selected_site
                       for a in site.assignments}
        self.draw_candidate(candidate.candidate_id, geometry["contour"], proteins, preview,
                            assigned_proteins=assigned, highlighted_proteins=highlighted,
                            preview_message="Image preview unavailable" if current else "Saved geometry · outdated occupancy")
        self.layers["expected_footprints"] = []
        self.layers["site_labels"] = []
        bounds = self.sceneRect()
        numbers = {site["site_id"]: site["number"] for site in definitions}
        for site in candidate.sites:
            if site.source_x is None:
                continue
            x, y, radius = site.source_x, site.source_y, site.radius
            self.site_points[site.site_id] = QPointF(x, y)
            color = QColor({1: "#60df80", 0: "#ff6969", None: "#aab7c4"}[site.occupied])
            pen = QPen(color, 3 if site.site_id == selected_site else 1.5)
            pen.setCosmetic(True)
            circle = self.scene().addEllipse(x-radius, y-radius, 2*radius, 2*radius, pen)
            self.layers["expected_footprints"].append(circle)
            bounds = bounds.united(circle.rect())
            label = self.scene().addSimpleText(str(numbers[site.site_id]))
            label.setBrush(color)
            label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            label.setPos(x+1, y+1)
            self.layers["site_labels"].append(label)
        self.setSceneRect(bounds)
        self.set_overlays_visible(self.overlays_visible)
        if changed:
            self.fit()
