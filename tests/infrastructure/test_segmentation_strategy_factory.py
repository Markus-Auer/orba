from orba.application.segmentation_ports import (
    SamRoiMode,
    SegmentationStrategyName,
    SegmentationStrategySettings,
)
from orba.infrastructure.mock_segmentation import MockSegmentationStrategy
from orba.infrastructure.sam_strategy import SamSegmentationStrategy
from orba.infrastructure.segmentation_strategy_factory import (
    DefaultSegmentationStrategyFactory,
)


def test_factory_builds_mock_strategy() -> None:
    strategy = DefaultSegmentationStrategyFactory().create(
        SegmentationStrategyName.MOCK, _settings()
    )

    assert isinstance(strategy, MockSegmentationStrategy)


def test_factory_builds_sam_strategy_with_mapped_settings() -> None:
    strategy = DefaultSegmentationStrategyFactory().create(
        SegmentationStrategyName.SAM,
        _settings(
            sam_server_url="http://sam.test",
            sam_roi_mode=SamRoiMode.FULL_IMAGE,
            min_confidence=0.7,
            min_area_px=12.0,
            max_area_px=100.0,
            nms_enabled=False,
            nms_iou_threshold=0.45,
        ),
    )

    assert isinstance(strategy, SamSegmentationStrategy)
    assert strategy.settings["preprocessing"]["roi_mode"] == "full_image"
    assert "sam_server_url" not in strategy.settings
    assert strategy.settings["service"] == {
        "transport": "http",
        "endpoint": "/segment",
    }
    assert strategy.settings["filtering"] == {
        "min_confidence": 0.7,
        "min_area_px": 12.0,
        "max_area_px": 100.0,
        "clip_to_image_bounds": True,
        "nms_enabled": False,
        "nms_iou_threshold": 0.45,
        "nms_mode": "bbox",
        "max_relative_area": 0.5,
        "max_bbox_width_fraction": 0.95,
        "max_bbox_height_fraction": 0.95,
    }


def test_factory_defaults_to_automatic_and_mock_ignores_roi_mode() -> None:
    factory = DefaultSegmentationStrategyFactory()
    strategy = factory.create(SegmentationStrategyName.SAM, _settings())
    assert strategy.settings["preprocessing"]["roi_mode"] == "automatic"
    mock = factory.create(SegmentationStrategyName.MOCK, _settings(sam_roi_mode=SamRoiMode.FULL_IMAGE))
    assert mock.settings == MockSegmentationStrategy().settings


def _settings(**changes) -> SegmentationStrategySettings:
    values = {
        "sam_server_url": "http://127.0.0.1:8008",
        "min_confidence": 0.0,
        "min_area_px": 1.0,
        "max_area_px": None,
        "nms_enabled": True,
        "nms_iou_threshold": 0.3,
        **changes,
    }
    return SegmentationStrategySettings(**values)
