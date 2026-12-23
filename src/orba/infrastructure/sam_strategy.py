from __future__ import annotations

from hashlib import sha256
import logging

from orba.application.prepare_sam_input import SamInputPreprocessor
from orba.application.segmentation_ports import (
    DEFAULT_SAM_POINTS_PER_SIDE, SamExemplarBox, SamExemplarRefinement, SegmentationStrategyResult,
)
from orba.application.sam_ports import SamGateway, sam_backend_identity
from orba.domain.images import RegisteredImage
from orba.infrastructure.mask_postprocessing import (AUTOMATIC_MIN_MASK_AREA_FRACTION, MaskFilterSettings, sam_masks_to_candidates)

logger = logging.getLogger(__name__)

class SamSegmentationStrategy:
    name = "sam"

    def __init__(
        self,
        *,
        preprocessor: SamInputPreprocessor,
        gateway: SamGateway,
        filter_settings: MaskFilterSettings | None = None,
        points_per_side: int = DEFAULT_SAM_POINTS_PER_SIDE,
        exemplar_box: SamExemplarBox | None = None,
        exemplar_refinement: SamExemplarRefinement | None = None,
    ) -> None:
        self._preprocessor = preprocessor
        self._gateway = gateway
        self._filter_settings = filter_settings or MaskFilterSettings()
        self._points_per_side = points_per_side
        self._exemplar_box = exemplar_box
        self._exemplar_refinement = exemplar_refinement

    @property
    def settings(self) -> dict[str, object]:
        settings: dict[str, object] = {
            "strategy": self.name,
            "strategy_version": 3,
            "service": {
                "transport": "http",
                "endpoint": "/segment",
            },
            "filtering": self._filter_settings.as_dict(),
        }
        if self._exemplar_box is None:
            settings["automatic_mask_generator"] = {"points_per_side": self._points_per_side}
        else:
            settings["sam_exemplar"] = self._exemplar_metadata(self._exemplar_box)

        preprocessor_settings = getattr(self._preprocessor, "settings", None)
        
        if isinstance(preprocessor_settings, dict):
            settings["preprocessing"] = dict(preprocessor_settings)

        return settings

    def _exemplar_metadata(self, box: SamExemplarBox) -> dict[str, object]:
        metadata: dict[str, object] = {"source_box_xyxy": list(box)}
        if self._exemplar_refinement is not None:
            metadata["refinement"] = self._exemplar_refinement.as_metadata(box)
        return metadata

    def segment(self, image: RegisteredImage, job_id: str) -> SegmentationStrategyResult:
        prepared_input = self._preprocessor.prepare(image)
        if self._exemplar_box is None:
            response = self._gateway.segment(prepared_input, points_per_side=self._points_per_side)
        else:
            prepared_box = prepared_input.geometry.map_exemplar_to_prepared(self._exemplar_box)
            response = self._gateway.segment_exemplar(prepared_input, exemplar_box=prepared_box)

        candidates = sam_masks_to_candidates(masks=response.masks, job_id=job_id, geometry=prepared_input.geometry, settings=self._filter_settings)

        runtime_metadata = dict(prepared_input.runtime_metadata)

        uses_automatic_minimum = self._filter_settings.min_area_px is None
        
        runtime_metadata["filtering_result"] = {
            "min_area_px": self._filter_settings.resolve_min_area_px(
                prepared_input.geometry
            ),
            "min_area_mode": "automatic" if uses_automatic_minimum else "explicit",
            "automatic_min_area_fraction": (
                AUTOMATIC_MIN_MASK_AREA_FRACTION if uses_automatic_minimum else None
            ),
        }


        provenance = response.metadata.get("model_provenance")
        sam_result = {
            **(provenance if isinstance(provenance, dict) else {}),
            "model_name": response.model_name,
        }
        if isinstance(provenance, dict) or self._exemplar_box is not None:
            sam_result["prepared_rgb_sha256"] = sha256(prepared_input.rgb_bytes).hexdigest()
        backend = sam_backend_identity(response.model_name, sam_result.get("backend"))
        if backend is not None:
            sam_result["backend"] = backend
        if self._exemplar_box is None:
            sam_result["points_per_side"] = response.metadata["points_per_side"]
        else:
            runtime_metadata["sam_exemplar"] = {
                **self._exemplar_metadata(self._exemplar_box),
                "prepared_box_xyxy": list(prepared_box),
                "source_sha256": image.content_sha256,
            }
        runtime_metadata["sam_result"] = sam_result
        logger.info(
            "SAM masks job=%s model=%s returned=%d converted=%d rejected_by_client_filter=%d",
            job_id, response.model_name, response.metadata.get("returned_mask_count", len(response.masks)),
            len(response.masks), len(response.masks) - len(candidates),
        )
        return SegmentationStrategyResult(
            candidates=candidates,
            runtime_metadata=runtime_metadata,
        )
