from __future__ import annotations

from math import ceil
from pathlib import Path

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygon, QResizeEvent
from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy

from orba.presentation.desktop.image_view import ImageDisplayResult


_MINIMUM_PADDING_PX = 8
_PROPORTIONAL_PADDING = 0.20
_CONTOUR_COLOR = QColor("#f200ff")


class CandidatePreview(QLabel):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("candidatePreview")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setFrameShadow(QFrame.Shadow.Sunken)
        self.setMinimumHeight(220)
        # A fitted pixmap must not become a minimum width after a sidebar resize.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._source_pixmap: QPixmap | None = None
        self._candidate_crop: QPixmap | None = None
        self.clear_source()

    def set_source_image(self, path: str) -> ImageDisplayResult:
        self._source_pixmap = None
        self._candidate_crop = None
        source_path = Path(path)
        try:
            if not source_path.exists() or not source_path.is_file():
                self._show_message("Source image is missing")
                return ImageDisplayResult.MISSING
        except OSError:
            self._show_message("Source image could not be displayed")
            return ImageDisplayResult.UNREADABLE

        try:
            pixmap = QPixmap(path)
        except Exception:
            self._show_message("Source image could not be displayed")
            return ImageDisplayResult.UNREADABLE
        if pixmap.isNull():
            self._show_message("Source image could not be displayed")
            return ImageDisplayResult.UNREADABLE

        self._source_pixmap = pixmap
        self.clear_candidate()
        return ImageDisplayResult.DISPLAYED

    def show_candidate(self, contour_points: tuple[tuple[int, int], ...]) -> bool:
        source = self._source_pixmap
        if source is None or source.isNull():
            self._candidate_crop = None
            self._show_message("Source image could not be displayed")
            return False
        if len(contour_points) < 3:
            self._candidate_crop = None
            self._show_message("Candidate preview is unavailable")
            return False

        xs = [point[0] for point in contour_points]
        ys = [point[1] for point in contour_points]
        object_width = max(xs) - min(xs) + 1
        object_height = max(ys) - min(ys) + 1
        padding = max(
            _MINIMUM_PADDING_PX,
            ceil(max(object_width, object_height) * _PROPORTIONAL_PADDING),
        )
        left = max(0, min(xs) - padding)
        top = max(0, min(ys) - padding)
        right = min(source.width(), max(xs) + padding + 1)
        bottom = min(source.height(), max(ys) + padding + 1)
        if right <= left or bottom <= top:
            self._candidate_crop = None
            self._show_message("Candidate preview is unavailable")
            return False

        crop = source.copy(left, top, right - left, bottom - top)
        painter = QPainter(crop)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(_CONTOUR_COLOR, 2.0))
        polygon = QPolygon(
            [QPoint(x - left, y - top) for x, y in contour_points]
        )
        painter.drawPolygon(polygon)
        painter.end()

        self._candidate_crop = crop
        self._render_crop()
        return True

    def clear_candidate(self, message: str = "Select a candidate") -> None:
        self._candidate_crop = None
        self._show_message(message)

    def clear_source(self) -> None:
        self._source_pixmap = None
        self.clear_candidate("No candidate selected")

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._candidate_crop is not None:
            self._render_crop()

    def _render_crop(self) -> None:
        if self._candidate_crop is None:
            return
        available_size = self.contentsRect().size()
        if available_size.width() <= 0 or available_size.height() <= 0:
            return
        self.setText("")
        self.setPixmap(
            self._candidate_crop.scaled(
                available_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _show_message(self, message: str) -> None:
        self.setPixmap(QPixmap())
        self.setText(message)
