from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from orba.application.prepare_sam_input import (
    PreparedSamInput,
    SamImageGeometry,
)
from orba.application.segmentation_ports import (
    SamRoiMode,
    SegmentationPreprocessingError,
    SegmentationRoiDetectionError,
    SegmentationSourceMissingError,
    SegmentationSourceUnreadableError,
)
from orba.domain.images import RegisteredImage


_SCALAR_IMAGE_MODES = frozenset(
    {"1", "L", "I", "I;16", "I;16B", "I;16L", "F"}
)


@dataclass(frozen=True)
class _DetectedScanRegion:
    x: int
    y: int
    width: int
    height: int
    method: str


class PillowSamInputPreprocessor:
    VERSION = 3

    def __init__(self, *, roi_mode: SamRoiMode = SamRoiMode.AUTOMATIC,
                 verify_source: bool = False) -> None:
        self._roi_mode = SamRoiMode(roi_mode)
        self._verify_source = verify_source
        automatic = self._roi_mode is SamRoiMode.AUTOMATIC
        if automatic:
            region_extraction = {
                "extractor": "opaque_rectangle_or_scalar_full_frame",
                "extractor_version": 1,
                "opaque_alpha_value": 255,
                "minimum_roi_area_fraction": 0.5,
                "minimum_dominance_ratio": 4.0,
                "opaque_color_fallback": "fail",
                "scalar_fallback": "full_frame",
            }
        else:
            region_extraction = {
                "extractor": "explicit_full_frame",
                "extractor_version": 1,
            }
        self.settings = {
            "preprocessor": "pillow_sam_input",
            "preprocessor_version": self.VERSION,
            "roi_mode": self._roi_mode.value,
            "region_extraction": region_extraction,
            "alpha_handling": "opaque_roi_only" if automatic else "composite_black",
            "intensity_conversion": "luminance",
            "contrast_method": "percentile_stretch",
            "lower_percentile": 1.0,
            "upper_percentile": 99.0,
            "output_mode": "RGB",
            "resize": False,
        }

    def prepare(self, image: RegisteredImage) -> PreparedSamInput:
        image_path = Path(image.original_path)

        try:
            if self._verify_source:
                with image_path.open("rb") as source:
                    if file_digest(source, "sha256").hexdigest() != image.content_sha256:
                        raise SegmentationPreprocessingError(
                            "The source image contents have changed since registration."
                        )
            with Image.open(image_path) as pillow_image:
                width_px, height_px = pillow_image.size
                source_mode = pillow_image.mode
                if (width_px, height_px) != (image.width_px, image.height_px):
                    raise SegmentationPreprocessingError(
                        "The source image dimensions have changed since registration."
                    )

                if self._roi_mode is SamRoiMode.FULL_IMAGE:
                    region = _DetectedScanRegion(
                        0, 0, width_px, height_px, "explicit_full_frame"
                    )
                else:
                    region = self._detect_scan_region(pillow_image)
                roi_image = pillow_image.crop(
                    (
                        region.x,
                        region.y,
                        region.x + region.width,
                        region.y + region.height,
                    )
                )
                alpha_handling = "not_applicable"
                if source_mode not in _SCALAR_IMAGE_MODES:
                    if self._roi_mode is SamRoiMode.FULL_IMAGE:
                        rgba = roi_image.convert("RGBA")
                        background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
                        roi_image = Image.alpha_composite(background, rgba)
                        alpha_handling = "composite_black"
                    else:
                        alpha_handling = "opaque_roi_only"
                intensities = _read_intensity_values(roi_image)
        except FileNotFoundError as error:
            raise SegmentationSourceMissingError(
                "The registered source image does not exist"
            ) from error
        except (UnidentifiedImageError, OSError) as error:
            raise SegmentationSourceUnreadableError(
                "The registered source image could not be read"
            ) from error

        stretched = _stretch_to_8_bit(
            intensities,
            lower_percentile=float(self.settings["lower_percentile"]),
            upper_percentile=float(self.settings["upper_percentile"]),
        )
        geometry = SamImageGeometry(
            original_width_px=width_px,
            original_height_px=height_px,
            roi_x_px=region.x,
            roi_y_px=region.y,
            roi_width_px=region.width,
            roi_height_px=region.height,
            prepared_width_px=region.width,
            prepared_height_px=region.height,
        )

        return PreparedSamInput(
            geometry=geometry,
            rgb_bytes=_grayscale_to_rgb_bytes(stretched),
            mode="RGB",
            settings=deepcopy(self.settings),
            runtime_metadata={
                "preprocessing_result": {
                    **geometry.as_dict(),
                    "source_mode": source_mode,
                    "alpha_handling": alpha_handling,
                    "roi_detection": {
                        "method": region.method,
                        "extractor": self.settings["region_extraction"]["extractor"],
                        "extractor_version": self.settings["region_extraction"][
                            "extractor_version"
                        ],
                    },
                }
            },
        )

    def _detect_scan_region(self, image: Image.Image) -> _DetectedScanRegion:
        width, height = image.size

        if image.mode in _SCALAR_IMAGE_MODES:
            return _DetectedScanRegion(0, 0, width, height, "scalar_full_frame")

        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        minimum_alpha, maximum_alpha = alpha.getextrema()

        if minimum_alpha == maximum_alpha == 255:
            raise SegmentationRoiDetectionError(
                "The AFM scan region could not be identified safely in this "
                "opaque color image."
            )

        alpha_values = list(alpha.getdata())
        opaque = [value == 255 for value in alpha_values]
        largest = _largest_true_rectangle(opaque, width, height)
        if largest is None:
            raise SegmentationRoiDetectionError(
                "The AFM scan region could not be identified from image transparency."
            )

        x, y, roi_width, roi_height, area = largest
        whole_image_area = width * height
        minimum_fraction = float(
            self.settings["region_extraction"]["minimum_roi_area_fraction"]
        )
        if area / whole_image_area < minimum_fraction:
            raise SegmentationRoiDetectionError(
                "The detected AFM scan region is too small to use safely."
            )

        without_largest = list(opaque)
        empty_row = [False] * roi_width
        for row in range(y, y + roi_height):
            start = row * width + x
            without_largest[start : start + roi_width] = empty_row

        runner_up = _largest_true_rectangle(without_largest, width, height)
        runner_up_area = 0 if runner_up is None else runner_up[4]
        dominance_ratio = float(
            self.settings["region_extraction"]["minimum_dominance_ratio"]
        )
        if runner_up_area > 0 and area / runner_up_area < dominance_ratio:
            raise SegmentationRoiDetectionError(
                "The image contains multiple plausible AFM scan regions."
            )

        return _DetectedScanRegion(
            x=x,
            y=y,
            width=roi_width,
            height=roi_height,
            method="alpha_largest_opaque_rectangle",
        )


def _largest_true_rectangle(
    values: list[bool], width: int, height: int
) -> tuple[int, int, int, int, int] | None:
    heights = [0] * width
    best: tuple[int, int, int, int, int] | None = None
    best_area = 0

    for y in range(height):
        row_offset = y * width
        for x in range(width):
            heights[x] = heights[x] + 1 if values[row_offset + x] else 0

        stack: list[tuple[int, int]] = []
        for x in range(width + 1):
            current_height = heights[x] if x < width else 0
            start = x

            while stack and stack[-1][1] > current_height:
                rectangle_x, rectangle_height = stack.pop()
                rectangle_width = x - rectangle_x
                area = rectangle_width * rectangle_height
                if area > best_area:
                    best_area = area
                    best = (
                        rectangle_x,
                        y - rectangle_height + 1,
                        rectangle_width,
                        rectangle_height,
                        area,
                    )
                start = rectangle_x

            if not stack or stack[-1][1] < current_height:
                stack.append((start, current_height))

    return best


def _read_intensity_values(image: Image.Image) -> list[float]:
    if image.mode in _SCALAR_IMAGE_MODES:
        intensity_image = image.convert("I")
    else:
        intensity_image = image.convert("L")

    get_flattened_data = getattr(intensity_image, "get_flattened_data", None)

    if get_flattened_data is not None:
        data = get_flattened_data()
    else:
        data = intensity_image.getdata()

    return [float(value) for value in data]


def _stretch_to_8_bit(
    values: list[float],
    *,
    lower_percentile: float,
    upper_percentile: float,
) -> bytes:
    if not values:
        return b""

    lower = _percentile(values, lower_percentile)
    upper = _percentile(values, upper_percentile)

    if upper <= lower:
        return bytes(0 for _ in values)

    scale = 255.0 / (upper - lower)
    output = bytearray()

    for value in values:
        stretched = round((value - lower) * scale)
        output.append(_clamp_to_byte(stretched))

    return bytes(output)


def _percentile(values: list[float], percentile: float) -> float:
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be between 0 and 100")

    sorted_values = sorted(values)

    if len(sorted_values) == 1:
        return sorted_values[0]

    position = (len(sorted_values) - 1) * percentile / 100.0
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = position - lower_index

    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]

    return lower_value + (upper_value - lower_value) * fraction


def _clamp_to_byte(value: float) -> int:
    return max(0, min(255, int(value)))


def _grayscale_to_rgb_bytes(values: bytes) -> bytes:
    output = bytearray()

    for value in values:
        output.extend((value, value, value))

    return bytes(output)
