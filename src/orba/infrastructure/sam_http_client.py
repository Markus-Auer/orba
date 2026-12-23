from __future__ import annotations

import asyncio
import base64
import hashlib
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
import logging
from typing import Any
from urllib.parse import urlsplit

from orba.application.prepare_sam_input import PreparedSamInput
from orba.application.segmentation_ports import DEFAULT_SAM_POINTS_PER_SIDE, SamExemplarBox
from orba.application.sam_ports import (
    SamGatewayError,
    SamGridUnconfirmedError,
    SamInvalidResponseError,
    SamSegmentationResponse,
    SamServerHealth,
    SamServerHttpError,
    SamServerTimeoutError,
    SamServerUnavailableError,
    SamPromptPoint, SamPointPrediction, SamPointUnsupportedError, sam_backend_identity,
)
from orba.infrastructure.sam_response_mapping import InvalidSamResponseError, map_sam_response, map_point_response


logger = logging.getLogger(__name__)


class AsyncHttpSamGateway:
    def __init__(self, base_url: str, *, timeout_seconds: float = 300.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds

    async def segment(self, prepared_input: PreparedSamInput, *,
                      points_per_side: int = DEFAULT_SAM_POINTS_PER_SIDE) -> SamSegmentationResponse:
        result = await self._segment(prepared_input, {"points_per_side": points_per_side})
        if sam_backend_identity(result.model_name) == "sam3":
            raise SamServerHttpError(400, "Connect to an updated SAM3 server and provide an exemplar box.")
        effective_grid = result.metadata.get("points_per_side")
        if type(effective_grid) is not int or effective_grid != points_per_side:
            raise SamGridUnconfirmedError(points_per_side)
        return result

    async def segment_exemplar(self, prepared_input: PreparedSamInput, *,
                               exemplar_box: SamExemplarBox) -> SamSegmentationResponse:
        result = await self._segment(prepared_input, {"exemplar_box_xyxy": list(exemplar_box)})
        metadata = result.metadata
        provenance = metadata.get("model_provenance")
        returned_count = metadata.get("returned_mask_count")
        if (not isinstance(provenance, dict) or provenance.get("backend") != "sam3"
                or metadata.get("exemplar_box_xyxy") != list(exemplar_box)
                or metadata.get("width") != prepared_input.prepared_width_px
                or metadata.get("height") != prepared_input.prepared_height_px
                or type(returned_count) is not int or returned_count < len(result.masks)):
            raise SamInvalidResponseError()
        return result

    async def _segment(self, prepared_input: PreparedSamInput,
                       settings: dict[str, object]) -> SamSegmentationResponse:
        httpx = _import_httpx()
        payload = _prepared_input_to_payload(prepared_input)
        payload["settings"] = settings
        endpoint = f"{self._base_url}/segment"
        safe_origin = _safe_origin(self._base_url)

        try:
            async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                response = await client.post(endpoint, json=payload)
                response.raise_for_status()

        except httpx.TimeoutException as error:
            logger.warning(
                "SAM request timed out origin=%s timeout_type=%s",
                safe_origin,
                type(error).__name__,
            )
            raise SamServerTimeoutError() from error
        except httpx.RequestError as error:
            logger.warning(
                "SAM request failed origin=%s error_type=%s",
                safe_origin,
                type(error).__name__,
            )
            raise SamServerUnavailableError() from error
        
        except httpx.HTTPStatusError as error:
            logger.warning(
                "SAM service returned an error origin=%s status=%s",
                safe_origin,
                error.response.status_code,
            )
            detail = None
            if error.response.status_code == 400:
                try:
                    server_detail = error.response.json().get("detail")
                except (ValueError, AttributeError):
                    server_detail = None
                if isinstance(server_detail, str):
                    detail = server_detail
            if detail is None and "exemplar_box_xyxy" in settings and error.response.status_code == 404:
                detail = "Connect to a SAM3 server that supports exemplar boxes."
            raise SamServerHttpError(error.response.status_code, detail) from error

        try:
            result = map_sam_response(
                response.json(),
                expected_width_px=prepared_input.prepared_width_px,
                expected_height_px=prepared_input.prepared_height_px,
            )
        except (ValueError, TypeError, OverflowError, InvalidSamResponseError) as error:
            logger.warning(
                "SAM service returned an invalid response origin=%s reason=%s",
                safe_origin,
                str(error),
            )
            raise SamInvalidResponseError() from error

        return result

    async def health(self) -> SamServerHealth:
        httpx = _import_httpx()

        try:
            async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                response = await client.get(f"{self._base_url}/health")
                response.raise_for_status()

        except httpx.TimeoutException:
            return _unreachable_health(
                "The SAM segmentation service did not respond in time."
            )
        except httpx.RequestError:
            return _unreachable_health(
                "The SAM segmentation service could not be reached."
            )
        
        except httpx.HTTPStatusError:
            return _incompatible_health(
                "The service at this address does not expose a usable SAM health endpoint."
            )

        try:
            payload = response.json()
        except (TypeError, ValueError):
            return _incompatible_health(
                "The service returned an invalid SAM health response."
            )

        return _map_health_payload(payload)

    async def segment_points(self, prepared_input: PreparedSamInput, points: tuple[SamPromptPoint, ...],
                             *, multimask_output: bool = True) -> SamPointPrediction:
        httpx = _import_httpx()
        request_id = str(uuid4())
        payload = _prepared_input_to_payload(prepared_input)
        payload.update(request_id=request_id, points_api_version=1, multimask_output=multimask_output,
                       points=[{"x": p.x, "y": p.y, "label": p.label} for p in points])
        try:
            async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                response = await client.post(f"{self._base_url}/segment/points", json=payload)
                response.raise_for_status()
        except httpx.TimeoutException as error:
            raise SamServerTimeoutError() from error
        except httpx.RequestError as error:
            raise SamServerUnavailableError() from error
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                raise SamPointUnsupportedError() from error
            try:
                code = error.response.json().get("detail", {}).get("code")
            except (ValueError, AttributeError, TypeError):
                code = None
            if code == "backend_busy":
                raise SamGatewayError("SAM is processing another request. Retry when it finishes.") from error
            raise SamServerHttpError(error.response.status_code) from error
        try:
            return map_point_response(
                response.json(), request_id=request_id,
                width=prepared_input.prepared_width_px, height=prepared_input.prepared_height_px,
                image_digest=hashlib.sha256(prepared_input.rgb_bytes).hexdigest(),
            )
        except (ValueError, TypeError, OverflowError) as error:
            raise SamInvalidResponseError() from error


class HttpSamGateway:
    def __init__(self, base_url: str, *, timeout_seconds: float = 300.0) -> None:
        self._async_gateway = AsyncHttpSamGateway(base_url, timeout_seconds=timeout_seconds)

    def segment(self, prepared_input: PreparedSamInput, *,
                points_per_side: int = DEFAULT_SAM_POINTS_PER_SIDE) -> SamSegmentationResponse:
        return _run_async(self._async_gateway.segment(prepared_input, points_per_side=points_per_side))

    def segment_exemplar(self, prepared_input: PreparedSamInput, *,
                         exemplar_box: SamExemplarBox) -> SamSegmentationResponse:
        return _run_async(self._async_gateway.segment_exemplar(prepared_input, exemplar_box=exemplar_box))

    def health(self) -> SamServerHealth:
        return _run_async(self._async_gateway.health())

    def segment_points(self, prepared_input: PreparedSamInput, points: tuple[SamPromptPoint, ...],
                       *, multimask_output: bool = True) -> SamPointPrediction:
        return _run_async(self._async_gateway.segment_points(prepared_input, points, multimask_output=multimask_output))


def _prepared_input_to_payload(prepared_input: PreparedSamInput) -> dict[str, Any]:
    return {
        "width": prepared_input.prepared_width_px,
        "height": prepared_input.prepared_height_px,
        "mode": prepared_input.mode,
        "rgb_base64": base64.b64encode(prepared_input.rgb_bytes).decode("ascii"),
        "settings": {},
        "metadata": {
            "original_width_px": prepared_input.original_width_px,
            "original_height_px": prepared_input.original_height_px,
            "preprocessor_settings": prepared_input.settings,
        },
    }


def _run_async(awaitable):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)

    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(lambda: asyncio.run(awaitable)).result()


def _import_httpx():
    try:
        import httpx
    except ImportError as error:
        raise SamGatewayError("httpx is required for SAM HTTP communication") from error

    return httpx


def _safe_origin(base_url: str) -> str:
    parsed = urlsplit(base_url)
    hostname = parsed.hostname or "<invalid>"
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    try:
        port = parsed.port
    except ValueError:
        port = None
    return f"{parsed.scheme}://{hostname}" + (f":{port}" if port is not None else "")


def _map_health_payload(payload: object) -> SamServerHealth:
    if not isinstance(payload, dict):
        return _incompatible_health(
            "The service returned an invalid SAM health response."
        )

    compatible = (
        payload.get("service") == "dna-origami-analysis-sam"
        and payload.get("api_version") == 1
    )
    available = payload.get("available")
    model_loaded = payload.get("model_loaded")
    if (
        not compatible
        or not isinstance(available, bool)
        or not isinstance(model_loaded, bool)
        or available is not model_loaded
    ):
        return _incompatible_health(
            "The service is reachable but is not a compatible SAM service."
        )

    model_name = payload.get("model_name")
    model_name = model_name if isinstance(model_name, str) else None
    backend = sam_backend_identity(model_name, payload.get("backend"))
    detail = payload.get("detail")
    capabilities = payload.get("capabilities")
    capabilities = capabilities if isinstance(capabilities, dict) else {}
    exemplar_version = capabilities.get("exemplar_boxes")
    point_version = capabilities.get("point_prompts")
    usable = available and model_loaded
    if usable and backend == "sam3" and (type(exemplar_version) is not int or exemplar_version != 1):
        usable = False
        detail = "Update the SAM3 server to a version that supports user-drawn exemplar boxes."
    return SamServerHealth(
        reachable=True,
        compatible=True,
        model_loaded=model_loaded,
        usable=usable,
        model_name=model_name,
        detail=(
            detail
            if isinstance(detail, str)
            else ("ok" if usable else "The SAM model is not loaded.")
        ),
        point_prompts_version=1 if type(point_version) is int and point_version == 1 else None,
        backend=backend,
        exemplar_boxes_version=1 if type(exemplar_version) is int and exemplar_version == 1 else None,
    )


def _unreachable_health(detail: str) -> SamServerHealth:
    return SamServerHealth(
        reachable=False,
        compatible=False,
        model_loaded=False,
        usable=False,
        model_name=None,
        detail=detail,
    )


def _incompatible_health(detail: str) -> SamServerHealth:
    return SamServerHealth(
        reachable=True,
        compatible=False,
        model_loaded=False,
        usable=False,
        model_name=None,
        detail=detail,
    )
