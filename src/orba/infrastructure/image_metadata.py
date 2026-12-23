from __future__ import annotations

from pathlib import Path

from PIL import Image, UnidentifiedImageError

from orba.application.register_image import (ImageFileMissingError, ImageMetadata, UnreadableImageError, UnsupportedImageFormatError)
from orba.domain.images import normalize_image_format


class PillowImageMetadataReader:
    def read(self, image_path: Path) -> ImageMetadata:
        try:
            with Image.open(image_path) as image:
                try:
                    image_format = normalize_image_format(
                        image.format or image_path.suffix
                    )
                except ValueError as error:
                    raise UnsupportedImageFormatError() from error

                width_px, height_px = image.size
                image.verify()

            with Image.open(image_path) as image:
                image.load()
        except (ImageFileMissingError, UnsupportedImageFormatError):
            raise
        except FileNotFoundError as error:
            raise ImageFileMissingError() from error
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
            raise UnreadableImageError() from error

        return ImageMetadata(width_px=width_px, height_px=height_px, image_format=image_format)
