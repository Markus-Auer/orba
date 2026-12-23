from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw, UnidentifiedImageError

from orba.application.segmentation_ports import (
    SegmentationSourceMissingError,
    SegmentationSourceUnreadableError,
    SegmentationVisualizationError,
)
from orba.domain.images import RegisteredImage
from orba.domain.segmentation import SegmentationCandidate


class PillowSegmentationVisualizationWriter:
    def write(self, *, image: RegisteredImage, candidates: list[SegmentationCandidate], output_path: Path, ) -> Path:
        try:
            with Image.open(image.original_path) as source_image:
                base = source_image.convert("RGBA")
        except FileNotFoundError as error:
            raise SegmentationSourceMissingError(
                "The registered source image does not exist"
            ) from error
        except (UnidentifiedImageError, OSError) as error:
            raise SegmentationSourceUnreadableError(
                "The registered source image could not be read"
            ) from error

        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        for index, candidate in enumerate(candidates):
            color = _candidate_color(index)
            points = list(candidate.contour_points)
            draw.polygon(points, fill=color, outline=color[:3] + (220,))
            draw.line(points + [points[0]], fill=color[:3] + (255,), width=2)

        composed = Image.alpha_composite(base, overlay)
        temporary_path = output_path.with_name(
            f".{output_path.name}.{uuid4().hex}.tmp"
        )
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            composed.save(temporary_path, format="PNG")
            temporary_path.replace(output_path)
        except OSError as error:
            raise SegmentationVisualizationError(
                "The segmentation visualization could not be written"
            ) from error
        finally:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        return output_path


def _candidate_color(index: int) -> tuple[int, int, int, int]:
    palette = [
        (0, 180, 216, 90),
        (255, 183, 3, 90),
        (33, 158, 188, 90),
        (251, 133, 0, 90),
        (142, 202, 230, 90),
    ]
    return palette[index % len(palette)]
