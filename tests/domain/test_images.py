from __future__ import annotations

from datetime import timezone

import pytest

from orba.domain.images import RegisteredImage, normalize_image_format, utc_now


def test_rejects_unsupported_image_format() -> None:
    with pytest.raises(ValueError, match="Only PNG"):
        normalize_image_format(".jpg")


def test_registered_image_requires_supported_format() -> None:
    with pytest.raises(ValueError, match="Only PNG"):
        RegisteredImage(
            image_id="image-1",
            original_path="/tmp/image.jpg",
            display_name="image.jpg",
            content_sha256="a" * 64,
            file_size_bytes=10,
            width_px=10,
            height_px=10,
            image_format="jpg",
            registered_at=utc_now(),
        )


def test_utc_now_is_timezone_aware() -> None:
    assert utc_now().tzinfo is timezone.utc
