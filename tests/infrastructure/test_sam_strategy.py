from __future__ import annotations

from orba.application.prepare_sam_input import PreparedSamInput, SamImageGeometry
from orba.application.sam_ports import SamMaskCandidate, SamSegmentationResponse
from orba.domain.images import RegisteredImage, utc_now
from orba.infrastructure.mask_postprocessing import MaskFilterSettings
from orba.infrastructure.sam_strategy import SamSegmentationStrategy


class FixedPreprocessor:
    settings = {"preprocessor": "fixed"}

    def prepare(self, image):
        return PreparedSamInput(
            geometry=SamImageGeometry(
                original_width_px=image.width_px,
                original_height_px=image.height_px,
                roi_x_px=0,
                roi_y_px=0,
                roi_width_px=image.width_px,
                roi_height_px=image.height_px,
                prepared_width_px=image.width_px,
                prepared_height_px=image.height_px,
            ),
            rgb_bytes=b"\x00\x00\x00" * image.width_px * image.height_px,
            mode="RGB",
            settings=self.settings,
            runtime_metadata={"preprocessing_result": {"method": "fixed"}},
        )


class FixedGateway:
    def segment(self, prepared_input, *, points_per_side):
        return SamSegmentationResponse(
            model_name="test-sam",
            metadata={"points_per_side": points_per_side},
            masks=[
                SamMaskCandidate(
                    contour_points=((0, 0), (4, 0), (4, 4), (0, 4)),
                    confidence=0.95,
                    area_px=16.0,
                ),
                SamMaskCandidate(
                    contour_points=((1, 1), (5, 1), (5, 5), (1, 5)),
                    confidence=0.8,
                    area_px=16.0,
                ),
            ],
        )

    def health(self):
        raise NotImplementedError


def test_sam_strategy_maps_and_filters_server_masks() -> None:
    strategy = SamSegmentationStrategy(
        preprocessor=FixedPreprocessor(),
        gateway=FixedGateway(),
        filter_settings=MaskFilterSettings(min_confidence=0.5, min_area_px=2.0),
    )

    result = strategy.segment(_image(), "job-1")
    candidates = result.candidates

    assert len(candidates) == 1
    assert candidates[0].source == "sam"
    assert candidates[0].confidence == 0.95
    assert candidates[0].area_px == 16.0
    assert "sam_server_url" not in strategy.settings
    assert strategy.settings["service"] == {
        "transport": "http",
        "endpoint": "/segment",
    }
    assert strategy.settings["filtering"] == {
        "min_confidence": 0.5,
        "min_area_px": 2.0,
        "max_area_px": None,
        "clip_to_image_bounds": True,
        "nms_enabled": True,
        "nms_iou_threshold": 0.3,
        "nms_mode": "bbox",
        "max_relative_area": 0.5,
        "max_bbox_width_fraction": 0.95,
        "max_bbox_height_fraction": 0.95,
    }
    assert result.runtime_metadata == {
        "preprocessing_result": {"method": "fixed"},
        "filtering_result": {
            "min_area_px": 2.0,
            "min_area_mode": "explicit",
            "automatic_min_area_fraction": None,
        },
        "sam_result": {"model_name": "test-sam", "points_per_side": 32},
    }


def _image() -> RegisteredImage:
    return RegisteredImage(
        image_id="image-1",
        original_path="/tmp/sample.png",
        display_name="sample.png",
        content_sha256="a" * 64,
        file_size_bytes=10,
        width_px=10,
        height_px=10,
        image_format="png",
        registered_at=utc_now(),
    )
