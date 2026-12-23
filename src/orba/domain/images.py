from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


SUPPORTED_IMAGE_FORMATS = frozenset({"png", "tif", "tiff"})


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid4())


def normalize_image_format(path_or_format: str) -> str:
    value = path_or_format.lower().lstrip(".")

    if "/" in value or "\\" in value:
        value = Path(value).suffix.lower().lstrip(".")

    if value not in SUPPORTED_IMAGE_FORMATS:
        raise ValueError("Only PNG and TIF/TIFF images are supported")
    
    return value


@dataclass(frozen=True)
class RegisteredImage:
    image_id: str
    original_path: str
    display_name: str
    content_sha256: str
    file_size_bytes: int
    width_px: int
    height_px: int
    image_format: str
    registered_at: datetime

    @classmethod
    def create(cls, *, original_path: str, display_name: str, content_sha256: str, file_size_bytes: int, width_px: int, height_px: int, image_format: str,) -> "RegisteredImage":
        return cls(image_id=new_id(), original_path=original_path, display_name=display_name, content_sha256=content_sha256, file_size_bytes=file_size_bytes, width_px=width_px, height_px=height_px, image_format=image_format, registered_at=utc_now(),)


    def __post_init__(self) -> None:
        if not self.image_id:
            raise ValueError("image_id is required")
        
        if not self.original_path:
            raise ValueError("original_path is required")
        
        if not self.display_name:
            raise ValueError("display_name is required")
        
        if len(self.content_sha256) != 64:
            raise ValueError("content_sha256 must be a SHA-256 hex digest")
        
        if self.file_size_bytes < 0:
            raise ValueError("file_size_bytes must be non-negative")
        
        if self.width_px <= 0 or self.height_px <= 0:
            raise ValueError("image dimensions must be positive")
        
        normalize_image_format(self.image_format)
