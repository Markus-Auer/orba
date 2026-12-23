from __future__ import annotations

from orba.application.segmentation_ports import (
    SegmentationStrategy,
    SegmentationStrategyName,
    SegmentationStrategySettings,
)
from orba.infrastructure.mask_postprocessing import MaskFilterSettings
from orba.infrastructure.mock_segmentation import MockSegmentationStrategy
from orba.infrastructure.sam_http_client import HttpSamGateway
from orba.infrastructure.sam_preprocessing import PillowSamInputPreprocessor
from orba.infrastructure.sam_strategy import SamSegmentationStrategy


class DefaultSegmentationStrategyFactory:
    def create(
        self,
        strategy_name: SegmentationStrategyName,
        settings: SegmentationStrategySettings,
    ) -> SegmentationStrategy:
        if strategy_name is SegmentationStrategyName.MOCK:
            return MockSegmentationStrategy()

        if strategy_name is SegmentationStrategyName.SAM:
            filter_settings = MaskFilterSettings(
                min_confidence=settings.min_confidence,
                min_area_px=settings.min_area_px,
                max_area_px=settings.max_area_px,
                nms_enabled=settings.nms_enabled,
                nms_iou_threshold=settings.nms_iou_threshold,
            )
            
            return SamSegmentationStrategy(
                preprocessor=PillowSamInputPreprocessor(
                    roi_mode=settings.sam_roi_mode, verify_source=settings.sam_exemplar_box is not None,
                ),
                gateway=HttpSamGateway(settings.sam_server_url),
                filter_settings=filter_settings,
                points_per_side=settings.sam_points_per_side,
                exemplar_box=settings.sam_exemplar_box,
                exemplar_refinement=settings.sam_exemplar_refinement,
            )

        raise ValueError(f"Unknown segmentation strategy: {strategy_name}")
