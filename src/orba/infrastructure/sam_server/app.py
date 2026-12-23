from __future__ import annotations

import hashlib
import logging
from contextlib import asynccontextmanager

from orba.application.segmentation_ports import (
    DEFAULT_SAM_POINTS_PER_SIDE,
    validate_sam_exemplar_box,
    validate_sam_points_per_side,
)
from orba.infrastructure.sam_point_contract import validate_point_request
from orba.infrastructure.sam_server.backends import SamServerBackend, SamServerBackendError, SamServerBusyError


def create_app(backend: SamServerBackend):
    try:
        from fastapi import FastAPI, HTTPException
    except ImportError as error:
        raise RuntimeError("fastapi is required to run the SAM server") from error

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            close = getattr(backend, "close", None)
            if callable(close):
                close()

    app = FastAPI(title="ORBA SAM Server", lifespan=lifespan)
    backend_name = getattr(backend, "backend_name", None)
    exemplar_segment = getattr(backend, "segment_exemplar", None)
    model_provenance = getattr(backend, "model_provenance", None)
    provenance = {"model_provenance": model_provenance} if model_provenance else {}

    @app.get("/health")
    def health() -> dict[str, object]:
        capabilities = {}
        if callable(getattr(backend, "segment_points", None)):
            capabilities["point_prompts"] = 1
        if callable(exemplar_segment):
            capabilities["exemplar_boxes"] = 1
        return {
            "service": "dna-origami-analysis-sam",
            "api_version": 1,
            "available": backend.model_loaded,
            "model_loaded": backend.model_loaded,
            "model_name": backend.model_name,
            "detail": backend.health_detail,
            "capabilities": capabilities,
            **({"backend": backend_name} if backend_name else {}),
        }

    @app.post("/segment")
    def segment(payload: dict[str, object]) -> dict[str, object]:
        try:
            width = _positive_int(payload.get("width"), "width")
            height = _positive_int(payload.get("height"), "height")
            mode = payload.get("mode")
            rgb_base64 = payload.get("rgb_base64")
            settings = payload.get("settings", {})

            if mode != "RGB":
                raise ValueError("mode must be RGB")

            if not isinstance(rgb_base64, str):
                raise ValueError("rgb_base64 is required")

            if not isinstance(settings, dict):
                raise ValueError("settings must be an object")

            if backend_name == "sam3":
                if not backend.model_loaded:
                    raise SamServerBackendError(backend.health_detail)
                if settings.keys() != {"exemplar_box_xyxy"}:
                    raise ValueError("SAM3 requires one exemplar box. Draw a box or pass --sam-exemplar-box.")
                box = validate_sam_exemplar_box(settings["exemplar_box_xyxy"])
                if box[2] > width or box[3] > height:
                    raise ValueError("The exemplar box must stay inside the prepared AFM scan region.")
                masks, returned_count = exemplar_segment(
                    width=width, height=height, rgb_base64=rgb_base64, exemplar_box=box,
                )
                return {
                    "model_name": backend.model_name,
                    "metadata": {
                        "width": width, "height": height,
                        "exemplar_box_xyxy": list(box),
                        "returned_mask_count": returned_count,
                        **provenance,
                    },
                    "masks": masks,
                }
            if "exemplar_box_xyxy" in settings:
                raise ValueError("Exemplar boxes require a compatible SAM3 server.")
            if settings.keys() - {"points_per_side"}:
                raise ValueError("Only points_per_side is supported in automatic segmentation settings")
            points_per_side = validate_sam_points_per_side(
                settings.get("points_per_side", DEFAULT_SAM_POINTS_PER_SIDE)
            )
            result = backend.segment(
                width=width, height=height, rgb_base64=rgb_base64, points_per_side=points_per_side
            )

        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        
        except SamServerBackendError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

        return {
            "model_name": backend.model_name,
            "metadata": {
                "width": width,
                "height": height,
                "points_per_side": result.points_per_side,
                **provenance,
            },
            "masks": result.masks,
        }

    @app.post("/segment/points")
    def segment_points(payload: dict[str, object]) -> dict[str, object]:
        try:
            width, height, rgb, points, multimask = validate_point_request(payload)
        except ValueError as error:
            raise HTTPException(400, detail={"code": "invalid_points", "message": str(error)}) from error
        if not backend.model_loaded:
            raise HTTPException(503, detail={"code": "unavailable", "message": "The SAM model is unavailable."})
        if not callable(getattr(backend, "segment_points", None)):
            raise HTTPException(404, detail={"code": "unsupported", "message": "This server does not support point prompts."})
        try:
            prediction = backend.segment_points(width=width, height=height, rgb_bytes=rgb,
                                                points=points, multimask_output=multimask)
        except SamServerBusyError as error:
            raise HTTPException(503, detail={"code": "backend_busy", "message": "SAM is processing another request. Try again."}) from error
        except SamServerBackendError as error:
            raise HTTPException(503, detail={"code": "inference_failed", "message": "SAM point prediction failed. Check the server log."}) from error
        except Exception as error:
            logging.getLogger(__name__).exception("Unexpected point prediction failure")
            raise HTTPException(500, detail={"code": "inference_failed", "message": "SAM point prediction failed."}) from error
        return {
            "request_id": payload["request_id"], "points_api_version": 1, "model_name": backend.model_name,
            "metadata": {"width": width, "height": height, "prepared_rgb_sha256": hashlib.sha256(rgb).hexdigest(),
                         "quality_kind": "predicted_iou", "default_mask_index": prediction["default_mask_index"],
                         "no_proposal_reason": "no_valid_mask" if not prediction["masks"] else None,
                         "warnings": prediction["warnings"], "embedding_cache_hit": prediction["embedding_cache_hit"],
                         **provenance},
            "masks": prediction["masks"],
        }

    return app


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    
    return value
