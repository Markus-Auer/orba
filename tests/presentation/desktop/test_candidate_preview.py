from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize
from PySide6.QtGui import QColor, QImage

from orba.presentation.desktop.candidate_preview import (
    CandidatePreview,
)
from orba.presentation.desktop.image_view import ImageDisplayResult


def test_preview_crops_with_padding_clamps_edges_and_draws_contour(
    qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "source.png"
    _save_image(path, QSize(100, 80), QColor("#336699"))
    preview = CandidatePreview()
    qtbot.addWidget(preview)

    assert preview.set_source_image(str(path)) is ImageDisplayResult.DISPLAYED
    assert preview.show_candidate(((0, 0), (10, 0), (10, 10), (0, 10)))

    crop = preview._candidate_crop
    assert crop is not None
    assert crop.size() == QSize(19, 19)
    image = crop.toImage()
    assert any(
        image.pixelColor(x, y) != QColor("#336699")
        for y in range(image.height())
        for x in range(image.width())
    )


def test_preview_uses_proportional_padding_and_rescales_on_resize(
    qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "source.png"
    _save_image(path, QSize(200, 160), QColor("#445566"))
    preview = CandidatePreview()
    qtbot.addWidget(preview)
    preview.resize(300, 240)
    preview.show()
    preview.set_source_image(str(path))

    assert preview.show_candidate(((50, 40), (109, 40), (109, 99), (50, 99)))
    crop = preview._candidate_crop
    assert crop is not None
    assert crop.size() == QSize(84, 84)

    preview.resize(180, 140)
    qtbot.wait(1)
    assert not preview.pixmap().isNull()
    assert preview.pixmap().width() <= preview.contentsRect().width()
    assert preview.pixmap().height() <= preview.contentsRect().height()


def test_preview_has_explicit_missing_unreadable_and_empty_states(
    qtbot, tmp_path: Path
) -> None:
    preview = CandidatePreview()
    qtbot.addWidget(preview)

    assert (
        preview.set_source_image(str(tmp_path / "missing.png"))
        is ImageDisplayResult.MISSING
    )
    assert preview.text() == "Source image is missing"

    unreadable = tmp_path / "unreadable.png"
    unreadable.write_bytes(b"not an image")
    assert (
        preview.set_source_image(str(unreadable))
        is ImageDisplayResult.UNREADABLE
    )
    assert preview.text() == "Source image could not be displayed"

    preview.clear_source()
    assert preview.text() == "No candidate selected"


def _save_image(path: Path, size: QSize, color: QColor) -> None:
    image = QImage(size, QImage.Format.Format_RGB32)
    image.fill(color)
    assert image.save(str(path))
