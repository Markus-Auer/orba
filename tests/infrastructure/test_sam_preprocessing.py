from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest

from orba.application.segmentation_ports import (
    SamRoiMode,
    SegmentationPreprocessingError,
    SegmentationRoiDetectionError,
    SegmentationSourceMissingError,
    SegmentationSourceUnreadableError,
)
from orba.domain.images import RegisteredImage, utc_now
from orba.infrastructure.sam_preprocessing import PillowSamInputPreprocessor


@pytest.mark.parametrize("roi_mode", list(SamRoiMode))
def test_prepares_8_bit_grayscale_png_as_rgb_bytes(tmp_path: Path, roi_mode: SamRoiMode) -> None:
    image_path = tmp_path / "sample.png"
    image = Image.new("L", (2, 2))
    image.putdata([0, 85, 170, 255])
    image.save(image_path)

    result = PillowSamInputPreprocessor(roi_mode=roi_mode).prepare(_registered_image(image_path, width=2, height=2))

    assert result.original_width_px == 2
    assert result.original_height_px == 2
    assert result.prepared_width_px == 2
    assert result.prepared_height_px == 2
    assert result.mode == "RGB"
    assert len(result.rgb_bytes) == 12
    assert result.rgb_bytes == bytes([0] * 3 + [84] * 3 + [171] * 3 + [255] * 3)
    assert result.rgb_bytes[0:3] == b"\x00\x00\x00"
    assert result.rgb_bytes[-3:] == b"\xff\xff\xff"


@pytest.mark.parametrize("roi_mode", list(SamRoiMode))
def test_prepares_16_bit_tiff_as_rgb_bytes(tmp_path: Path, roi_mode: SamRoiMode) -> None:
    image_path = tmp_path / "sample.tif"
    image = Image.new("I;16", (2, 2))
    image.putdata([0, 1000, 30000, 65535])
    image.save(image_path)

    result = PillowSamInputPreprocessor(roi_mode=roi_mode).prepare(_registered_image(image_path, width=2, height=2, image_format="tif"))

    assert result.prepared_width_px == 2
    assert result.prepared_height_px == 2
    assert len(result.rgb_bytes) == 12
    assert result.rgb_bytes[0:3] == b"\x00\x00\x00"
    assert result.rgb_bytes[-3:] == b"\xff\xff\xff"


@pytest.mark.parametrize("roi_mode", list(SamRoiMode))
def test_percentile_stretch_is_deterministic_and_clamps_outliers(tmp_path: Path, roi_mode: SamRoiMode) -> None:
    image_path = tmp_path / "outliers.png"
    image = Image.new("L", (10, 10))
    image.putdata([0] + [100] * 98 + [255])
    image.save(image_path)

    preprocessor = PillowSamInputPreprocessor(roi_mode=roi_mode)
    first = preprocessor.prepare(_registered_image(image_path, width=10, height=10))
    second = preprocessor.prepare(_registered_image(image_path, width=10, height=10))

    assert first.rgb_bytes == second.rgb_bytes
    assert first.rgb_bytes[0:3] == b"\x00\x00\x00"
    assert first.rgb_bytes[-3:] == b"\xff\xff\xff"
    assert first.settings["contrast_method"] == "percentile_stretch"
    assert first.settings["lower_percentile"] == 1.0
    assert first.settings["upper_percentile"] == 99.0


@pytest.mark.parametrize("roi_mode", list(SamRoiMode))
def test_constant_intensity_image_prepares_stable_rgb_output(tmp_path: Path, roi_mode: SamRoiMode) -> None:
    image_path = tmp_path / "constant.png"
    Image.new("L", (3, 2), color=128).save(image_path)

    result = PillowSamInputPreprocessor(roi_mode=roi_mode).prepare(_registered_image(image_path, width=3, height=2))

    assert result.rgb_bytes == b"\x00\x00\x00" * 6
    assert result.geometry.x_scale == 1.0
    assert result.geometry.y_scale == 1.0
    assert result.runtime_metadata["preprocessing_result"]["roi_detection"]["method"] == (
        "scalar_full_frame" if roi_mode is SamRoiMode.AUTOMATIC else "explicit_full_frame"
    )


def test_extracts_opaque_afm_scan_rectangle_and_excludes_colorbar(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "rendered.png"
    image = Image.new("RGBA", (120, 100), (200, 10, 10, 0))
    scan = Image.new("RGBA", (80, 80), (40, 40, 40, 255))
    scan.putpixel((10, 10), (240, 240, 240, 255))
    image.paste(scan, (10, 10))
    image.paste(Image.new("RGBA", (5, 80), (255, 255, 0, 255)), (100, 10))
    image.putpixel((112, 20), (255, 255, 255, 255))
    image.save(image_path)

    result = PillowSamInputPreprocessor().prepare(
        _registered_image(image_path, width=120, height=100)
    )

    assert result.prepared_width_px == 80
    assert result.prepared_height_px == 80
    assert result.geometry.roi_x_px == 10
    assert result.geometry.roi_y_px == 10
    assert len(result.rgb_bytes) == 80 * 80 * 3
    preprocessing = result.runtime_metadata["preprocessing_result"]
    assert preprocessing["roi"] == {"x": 10, "y": 10, "width": 80, "height": 80}
    assert preprocessing["roi_detection"]["method"] == "alpha_largest_opaque_rectangle"


def test_extracts_left_aligned_opaque_scan_at_another_resolution(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "left-aligned.png"
    image = Image.new("RGBA", (140, 100), (0, 0, 0, 0))
    image.paste(Image.new("RGBA", (100, 100), (80, 80, 80, 255)), (0, 0))
    image.paste(Image.new("RGBA", (8, 90), (0, 255, 0, 255)), (112, 5))
    image.save(image_path)

    result = PillowSamInputPreprocessor().prepare(
        _registered_image(image_path, width=140, height=100)
    )

    assert result.geometry.roi_x_px == 0
    assert result.geometry.roi_y_px == 0
    assert result.geometry.roi_width_px == 100
    assert result.geometry.roi_height_px == 100


@pytest.mark.parametrize("image_mode", ["RGB", "RGBA"])
def test_opaque_color_image_fails_instead_of_using_full_frame(tmp_path: Path, image_mode: str) -> None:
    image_path = tmp_path / "opaque.png"
    Image.new(image_mode, (40, 30), (20, 30, 40, 255) if image_mode == "RGBA" else (20, 30, 40)).save(image_path)

    with pytest.raises(SegmentationRoiDetectionError, match="opaque color"):
        PillowSamInputPreprocessor().prepare(
            _registered_image(image_path, width=40, height=30)
        )


def test_ambiguous_alpha_layout_fails_safely(tmp_path: Path) -> None:
    image_path = tmp_path / "ambiguous.png"
    image = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    image.paste(Image.new("RGBA", (60, 100), (40, 40, 40, 255)), (0, 0))
    image.paste(Image.new("RGBA", (20, 100), (80, 80, 80, 255)), (80, 0))
    image.save(image_path)

    with pytest.raises(SegmentationRoiDetectionError, match="multiple plausible"):
        PillowSamInputPreprocessor().prepare(
            _registered_image(image_path, width=100, height=100)
        )


@pytest.mark.parametrize("roi_mode", list(SamRoiMode))
def test_changed_source_dimensions_fail_preprocessing(tmp_path: Path, roi_mode: SamRoiMode) -> None:
    image_path = tmp_path / "changed.png"
    Image.new("L", (4, 4), 100).save(image_path)

    with pytest.raises(SegmentationPreprocessingError, match="dimensions have changed") as caught:
        PillowSamInputPreprocessor(roi_mode=roi_mode).prepare(
            _registered_image(image_path, width=5, height=4)
        )
    assert type(caught.value) is SegmentationPreprocessingError


@pytest.mark.parametrize("roi_mode", list(SamRoiMode))
def test_missing_and_unreadable_sources_are_typed(tmp_path: Path, roi_mode: SamRoiMode) -> None:
    missing_path = tmp_path / "missing.png"
    unreadable_path = tmp_path / "unreadable.png"
    unreadable_path.write_bytes(b"not an image")
    preprocessor = PillowSamInputPreprocessor(roi_mode=roi_mode)

    with pytest.raises(SegmentationSourceMissingError):
        preprocessor.prepare(
            _registered_image(missing_path, width=2, height=2)
        )
    with pytest.raises(SegmentationSourceUnreadableError):
        preprocessor.prepare(
            _registered_image(unreadable_path, width=2, height=2)
        )


@pytest.mark.parametrize("image_mode", ["RGB", "RGBA"])
def test_full_image_color_matches_manual_luminance_and_preserves_source(
    tmp_path: Path, image_mode: str,
) -> None:
    source_path = tmp_path / "color.png"
    gray_path = tmp_path / "gray.png"
    source = Image.new("RGB", (2, 2))
    source.putdata([(0, 0, 0), (255, 0, 0), (0, 255, 0), (255, 255, 255)])
    source.convert(image_mode).save(source_path)
    source.convert("L").save(gray_path)
    original_bytes = source_path.read_bytes()

    result = PillowSamInputPreprocessor(roi_mode=SamRoiMode.FULL_IMAGE).prepare(
        _registered_image(source_path, width=2, height=2)
    )
    grayscale = PillowSamInputPreprocessor().prepare(
        _registered_image(gray_path, width=2, height=2)
    )

    # Luminance is [0, 76, 150, 255]; percentile bounds are 2.28 and 251.85.
    assert result.rgb_bytes == bytes([0] * 3 + [75] * 3 + [151] * 3 + [255] * 3)
    assert result.rgb_bytes == grayscale.rgb_bytes
    assert result.mode == "RGB"
    assert (result.prepared_width_px, result.prepared_height_px) == (2, 2)
    assert result.geometry.map_point_to_original((1, 1)) == (1, 1)
    assert result.geometry.map_area_to_original(2.0) == 2.0
    assert result.settings["preprocessor_version"] == 3
    assert result.settings["roi_mode"] == "full_image"
    metadata = result.runtime_metadata["preprocessing_result"]
    assert metadata["roi"] == {"x": 0, "y": 0, "width": 2, "height": 2}
    assert metadata["source_mode"] == image_mode
    assert metadata["alpha_handling"] == "composite_black"
    assert metadata["roi_detection"] == {
        "method": "explicit_full_frame",
        "extractor": "explicit_full_frame",
        "extractor_version": 1,
    }
    assert source_path.read_bytes() == original_bytes
    with Image.open(source_path) as unchanged:
        assert unchanged.size == (2, 2)
        assert unchanged.mode == image_mode


def test_full_image_composites_alpha_before_normalization(tmp_path: Path) -> None:
    source_path = tmp_path / "alpha.png"
    source = Image.new("RGBA", (2, 2))
    source.putdata([
        (255, 0, 0, 0), (255, 0, 0, 128),
        (255, 0, 0, 255), (255, 255, 255, 255),
    ])
    source.save(source_path)
    registered = _registered_image(source_path, width=2, height=2)
    preprocessor = PillowSamInputPreprocessor(roi_mode=SamRoiMode.FULL_IMAGE)

    result = preprocessor.prepare(registered)

    # Black-composited luminance [0, 38, 76, 255], then percentile stretching.
    assert result.rgb_bytes == bytes([0] * 3 + [38] * 3 + [77] * 3 + [255] * 3)
    source.putpixel((0, 0), (0, 255, 255, 0))
    source.save(source_path)
    assert preprocessor.prepare(registered).rgb_bytes == result.rgb_bytes


@pytest.mark.parametrize("layout", ["none", "small", "ambiguous"])
def test_unsafe_transparency_is_rejected_only_in_automatic(
    tmp_path: Path, layout: str,
) -> None:
    source_path = tmp_path / "transparency.png"
    source = Image.new("RGBA", (20, 20), (255, 0, 0, 0))
    if layout == "small":
        source.paste((80, 80, 80, 255), (0, 0, 5, 5))
    elif layout == "ambiguous":
        source.paste((80, 80, 80, 255), (0, 0, 12, 20))
        source.paste((160, 160, 160, 255), (16, 0, 20, 20))
    source.save(source_path)
    registered = _registered_image(source_path, width=20, height=20)
    reason = {
        "none": "from image transparency",
        "small": "too small",
        "ambiguous": "multiple plausible",
    }[layout]

    with pytest.raises(SegmentationRoiDetectionError, match=reason):
        PillowSamInputPreprocessor().prepare(registered)
    full = PillowSamInputPreprocessor(roi_mode=SamRoiMode.FULL_IMAGE).prepare(registered)

    assert full.geometry.roi_x_px == full.geometry.roi_y_px == 0
    assert (full.prepared_width_px, full.prepared_height_px) == (20, 20)
    assert len(full.rgb_bytes) == 20 * 20 * 3
    if layout == "none":
        assert full.rgb_bytes == bytes(20 * 20 * 3)
    else:
        assert full.rgb_bytes[:3] == bytes([128 if layout == "ambiguous" else 255] * 3)
        assert full.rgb_bytes[12 * 3:13 * 3] == bytes(3)


@pytest.mark.parametrize("image_mode,values", [
    ("1", [0, 0, 1, 1]),
    ("I", [0, 1000, 30000, 65535]),
    ("I;16B", [0, 1000, 30000, 65535]),
    ("F", [0.0, 1000.5, 30000.25, 65535.0]),
])
def test_scalar_modes_preserve_intensity_path_in_full_image(
    tmp_path: Path, image_mode: str, values: list[int | float],
) -> None:
    source_path = tmp_path / "scalar.tif"
    source = Image.new(image_mode, (2, 2))
    source.putdata(values)
    source.save(source_path)
    registered = _registered_image(source_path, width=2, height=2, image_format="tif")

    automatic = PillowSamInputPreprocessor().prepare(registered)
    full = PillowSamInputPreprocessor(roi_mode=SamRoiMode.FULL_IMAGE).prepare(registered)

    assert full.rgb_bytes == automatic.rgb_bytes
    expected = [0, 0, 255, 255] if image_mode == "1" else [0, 4, 119, 255]
    assert full.rgb_bytes == bytes(intensity for intensity in expected for _ in range(3))
    assert full.geometry == automatic.geometry
    assert full.rgb_bytes[:3] == bytes(3)
    assert full.rgb_bytes[-3:] == bytes([255] * 3)
    assert full.runtime_metadata["preprocessing_result"]["alpha_handling"] == "not_applicable"


def test_preprocessor_settings_are_independent_and_prepared_settings_are_copied(tmp_path: Path) -> None:
    automatic = PillowSamInputPreprocessor()
    full = PillowSamInputPreprocessor(roi_mode=SamRoiMode.FULL_IMAGE)
    source_path = tmp_path / "scalar.png"
    Image.new("L", (2, 2)).save(source_path)

    prepared = automatic.prepare(_registered_image(source_path, width=2, height=2))
    prepared.settings["region_extraction"]["minimum_roi_area_fraction"] = 0.1
    full.settings["region_extraction"]["extractor_version"] = 7

    assert automatic.settings["roi_mode"] == "automatic"
    assert automatic.settings["region_extraction"]["minimum_roi_area_fraction"] == 0.5
    assert automatic.settings["region_extraction"]["extractor_version"] == 1


def _registered_image(image_path: Path, *, width: int, height: int, image_format: str = "png") -> RegisteredImage:
    return RegisteredImage(
        image_id="image-1",
        original_path=str(image_path),
        display_name=image_path.name,
        content_sha256="a" * 64,
        file_size_bytes=image_path.stat().st_size if image_path.exists() else 0,
        width_px=width,
        height_px=height,
        image_format=image_format,
        registered_at=utc_now(),
    )
