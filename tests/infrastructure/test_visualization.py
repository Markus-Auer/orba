from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from orba.application.segmentation_ports import (
    SegmentationSourceMissingError,
    SegmentationSourceUnreadableError,
)
from orba.domain.images import RegisteredImage, utc_now
from orba.domain.segmentation import SegmentationCandidate
from orba.infrastructure.visualization import PillowSegmentationVisualizationWriter


def test_visualization_writer_creates_overlay_png(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    output_path = tmp_path / "artifacts" / "overlay.png"
    Image.new("L", (12, 10), color=128).save(image_path)
    candidate = SegmentationCandidate.create(
        job_id="job-1",
        contour_points=[(1, 1), (6, 1), (6, 5), (1, 5)],
        confidence=0.8,
        source="sam",
    )

    result = PillowSegmentationVisualizationWriter().write(
        image=_image(image_path),
        candidates=[candidate],
        output_path=output_path,
    )

    assert result == output_path
    assert output_path.exists()
    with Image.open(output_path) as overlay:
        assert overlay.format == "PNG"
        assert overlay.size == (12, 10)


def test_visualization_writer_handles_non_rectangular_contours(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    output_path = tmp_path / "artifacts" / "overlay.png"
    Image.new("L", (12, 10), color=128).save(image_path)
    candidate = SegmentationCandidate.create(
        job_id="job-1",
        contour_points=[(1, 1), (7, 1), (7, 3), (4, 3), (4, 6), (1, 6)],
        confidence=0.8,
        source="sam",
    )

    result = PillowSegmentationVisualizationWriter().write(
        image=_image(image_path),
        candidates=[candidate],
        output_path=output_path,
    )

    assert result == output_path
    with Image.open(output_path) as overlay:
        assert overlay.format == "PNG"
        assert overlay.size == (12, 10)


def test_visualization_writer_preserves_transparent_source_outside_candidates(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "transparent-afm.png"
    output_path = tmp_path / "artifacts" / "overlay.png"
    source = Image.new("RGBA", (12, 10), (0, 0, 0, 0))
    source.putpixel((0, 1), (240, 240, 240, 128))
    source.paste(Image.new("RGBA", (8, 6), (80, 40, 20, 255)), (2, 2))
    source.paste(Image.new("RGBA", (1, 6), (255, 220, 0, 255)), (10, 2))
    source.save(image_path)
    candidate = _candidate(
        [(3, 2), (8, 2), (8, 7), (3, 7)],
    )

    PillowSegmentationVisualizationWriter().write(
        image=_image(image_path),
        candidates=[candidate],
        output_path=output_path,
    )

    with Image.open(output_path) as overlay:
        assert overlay.mode == "RGBA"
        assert overlay.size == source.size
        assert overlay.getpixel((0, 0)) == (0, 0, 0, 0)
        assert overlay.getpixel((0, 1)) == (240, 240, 240, 128)
        assert overlay.getpixel((10, 4)) == (255, 220, 0, 255)
        _assert_pixels_outside_affected_bounds_equal(
            source,
            overlay,
            affected_bounds=(2, 1, 9, 8),
        )

        base_pixel = source.getpixel((5, 4))
        candidate_color = (0, 180, 216, 90)
        expected_blend = Image.alpha_composite(
            Image.new("RGBA", (1, 1), base_pixel),
            Image.new("RGBA", (1, 1), candidate_color),
        ).getpixel((0, 0))
        assert overlay.getpixel((5, 4)) == expected_blend
        assert overlay.getpixel((5, 4)) != base_pixel
        assert overlay.getpixel((5, 4)) != candidate_color


def test_visualization_writer_preserves_opaque_rgb_source_outside_candidates(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "opaque-afm.png"
    output_path = tmp_path / "artifacts" / "overlay.png"
    source = Image.new("RGB", (12, 10), (255, 255, 255))
    source.paste(Image.new("RGB", (8, 6), (50, 80, 110)), (2, 2))
    source.paste(Image.new("RGB", (1, 6), (220, 100, 30)), (10, 2))
    source.save(image_path)
    candidate = _candidate(
        [(3, 2), (8, 2), (8, 7), (3, 7)],
    )

    PillowSegmentationVisualizationWriter().write(
        image=_image(image_path),
        candidates=[candidate],
        output_path=output_path,
    )

    with Image.open(output_path) as overlay:
        expected_source = source.convert("RGBA")
        assert overlay.mode == "RGBA"
        assert overlay.size == source.size
        assert overlay.getpixel((0, 0)) == (255, 255, 255, 255)
        assert overlay.getpixel((10, 4)) == (220, 100, 30, 255)
        _assert_pixels_outside_affected_bounds_equal(
            expected_source,
            overlay,
            affected_bounds=(2, 1, 9, 8),
        )


@pytest.mark.parametrize(
    ("source_kind", "suffix"),
    [
        ("rgb", ".png"),
        ("rgba", ".png"),
        ("palette", ".png"),
        ("grayscale", ".tif"),
    ],
)
def test_zero_candidate_visualization_equals_source_as_rgba(
    tmp_path: Path,
    source_kind: str,
    suffix: str,
) -> None:
    image_path = tmp_path / f"source{suffix}"
    output_path = tmp_path / "artifacts" / "overlay.png"
    _save_zero_candidate_source(image_path, source_kind)

    PillowSegmentationVisualizationWriter().write(
        image=_image(image_path),
        candidates=[],
        output_path=output_path,
    )

    with Image.open(image_path) as source_image, Image.open(output_path) as overlay:
        expected = source_image.convert("RGBA")
        assert overlay.mode == "RGBA"
        assert overlay.size == expected.size
        assert overlay.tobytes() == expected.tobytes()


def test_visualization_writer_classifies_missing_and_unreadable_sources(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.png"
    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_bytes(b"not an image")
    output_path = tmp_path / "artifacts" / "overlay.png"
    writer = PillowSegmentationVisualizationWriter()

    with pytest.raises(SegmentationSourceMissingError):
        writer.write(
            image=_image(missing_path),
            candidates=[],
            output_path=output_path,
        )

    with pytest.raises(SegmentationSourceUnreadableError):
        writer.write(
            image=_image(corrupt_path),
            candidates=[],
            output_path=output_path,
        )

    assert not output_path.exists()
    assert list(output_path.parent.glob(".*.tmp")) == []


def _candidate(
    contour_points: list[tuple[int, int]],
) -> SegmentationCandidate:
    return SegmentationCandidate.create(
        job_id="job-1",
        contour_points=contour_points,
        confidence=0.8,
        source="sam",
    )


def _assert_pixels_outside_affected_bounds_equal(
    source: Image.Image,
    overlay: Image.Image,
    *,
    affected_bounds: tuple[int, int, int, int],
) -> None:
    left, top, right, bottom = affected_bounds
    for y in range(source.height):
        for x in range(source.width):
            if left <= x <= right and top <= y <= bottom:
                continue
            assert overlay.getpixel((x, y)) == source.getpixel((x, y))


def _save_zero_candidate_source(path: Path, source_kind: str) -> None:
    if source_kind == "rgb":
        image = Image.new("RGB", (12, 10), (20, 40, 60))
    elif source_kind == "rgba":
        image = Image.new("RGBA", (12, 10), (20, 40, 60, 0))
        image.putpixel((1, 1), (80, 100, 120, 128))
        image.putpixel((2, 2), (140, 160, 180, 255))
    elif source_kind == "palette":
        image = Image.new("P", (12, 10))
        image.putpalette(
            [255, 0, 0, 0, 255, 0, 0, 0, 255] + [0, 0, 0] * 253
        )
        image.putdata(([0, 1, 2] * 40)[:120])
        image.info["transparency"] = bytes([0, 128, 255] + [255] * 253)
    elif source_kind == "grayscale":
        image = Image.new("L", (12, 10), 128)
    else:
        raise AssertionError(f"Unexpected source kind: {source_kind}")

    image.save(path)


def _image(image_path: Path) -> RegisteredImage:
    return RegisteredImage(
        image_id="image-1",
        original_path=str(image_path),
        display_name=image_path.name,
        content_sha256="a" * 64,
        file_size_bytes=image_path.stat().st_size if image_path.exists() else 0,
        width_px=12,
        height_px=10,
        image_format=image_path.suffix.lstrip(".") or "png",
        registered_at=utc_now(),
    )
