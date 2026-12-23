import asyncio
import base64
from contextlib import nullcontext
from threading import Lock
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from orba.application.sam_ports import (
    SamPromptPoint, SamInvalidResponseError, SamPointUnsupportedError,
    SamServerTimeoutError, SamGatewayError,
)
from orba.application.prepare_sam_input import PreparedSamInput, SamImageGeometry
from orba.application.predict_sam_points import predict_sam_points
from orba.infrastructure.sam_http_client import HttpSamGateway
from orba.infrastructure.sam_server.app import create_app
from orba.infrastructure.sam_server.backends import (
    Sam2AutomaticMaskBackend, SamServerBackendError, SamServerBusyError, UnavailableSamBackend,
)


class Predictor:
    def __init__(self, model):
        self.model = model
        self.encodings = 0
        self.resets = 0
        self.calls = []
        self.fail = False

    def reset_predictor(self):
        self.resets += 1

    def set_image(self, image):
        self.shape = image.shape[:2]
        self.encodings += 1

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("private failure")
        masks = np.zeros((3, *self.shape), dtype=bool)
        masks[0, 1:4, 1:4] = True
        masks[1, 2:6, 2:6] = True
        return masks, np.array([0.7, 0.95, 0.5]), None


@pytest.fixture
def backend():
    backend = Sam2AutomaticMaskBackend.__new__(Sam2AutomaticMaskBackend)
    backend._np = np
    backend._torch = SimpleNamespace(inference_mode=nullcontext)
    backend._model = object()
    backend._point_predictor_factory = Predictor
    backend._point_predictor = None
    backend._point_image_key = None
    backend._inference_lock = Lock()
    backend.model_name = "test-model"
    backend._points_per_side = 32
    backend._mask_generator = SimpleNamespace(predictor=Predictor(backend._model), generate=lambda image: [])
    return backend


def prediction(backend, data=None, width=8, height=8):
    return backend.segment_points(width=width, height=height, rgb_bytes=data or bytes(width * height * 3),
                                  points=(SamPromptPoint(2, 2, 1), SamPromptPoint(5, 5, 0)),
                                  multimask_output=True)


def test_backend_multiple_proposals_cache_isolation_and_automatic_eviction(backend):
    first = prediction(backend)
    assert len(first["masks"]) == 2
    assert first["default_mask_index"] == 1
    assert first["warnings"]
    assert not first["embedding_cache_hit"]
    predictor = backend._point_predictor
    assert predictor.model is backend._model
    assert prediction(backend)["embedding_cache_hit"]
    assert predictor.encodings == 1
    assert predictor.calls[-1]["point_labels"].tolist() == [1, 0]
    assert predictor.calls[-1]["point_coords"].tolist() == [[2, 2], [5, 5]]
    assert not prediction(backend, bytes([1]) * 192)["embedding_cache_hit"]
    assert not prediction(backend)["embedding_cache_hit"]
    backend.segment(width=8, height=8, rgb_base64=base64.b64encode(bytes(192)), points_per_side=32)
    assert backend._point_image_key is None
    assert not prediction(backend)["embedding_cache_hit"]


def test_backend_busy_and_failure_release_lock_and_clear_state(backend):
    backend._inference_lock.acquire()
    with pytest.raises(SamServerBusyError):
        prediction(backend)
    backend._inference_lock.release()
    prediction(backend)
    backend._point_predictor.fail = True
    with pytest.raises(SamServerBackendError, match="Check the SAM server log"):
        prediction(backend)
    assert backend._point_image_key is None
    backend._point_predictor.fail = False
    assert not prediction(backend)["embedding_cache_hit"]


def payload():
    return {"request_id": "test", "points_api_version": 1, "width": 8, "height": 8,
            "mode": "RGB", "rgb_base64": base64.b64encode(bytes(192)).decode(),
            "points": [{"x": 2, "y": 2, "label": 1}]}


def request(backend, data, endpoint="/segment/points"):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(backend)), base_url="http://test") as client:
            return await client.post(endpoint, json=data)
    return asyncio.run(run())


@pytest.mark.parametrize("changes", [
    {"width": True}, {"height": 0}, {"mode": "L"}, {"rgb_base64": "%%%"},
    {"rgb_base64": "AAAA"}, {"points": []}, {"points": [{"x": 8, "y": 2, "label": 1}]},
    {"points": [{"x": True, "y": 2, "label": 1}]},
    {"points": [{"x": 2, "y": 2, "label": True}]},
    {"points": [{"x": 2, "y": 2, "label": 0}]}, {"multimask_output": 1},
    {"points_api_version": True}, {"request_id": ""},
])
def test_endpoint_rejects_invalid_requests(backend, changes):
    response = request(backend, {**payload(), **changes})
    assert response.status_code == 400
    assert backend._point_predictor is None


def test_http_client_server_roundtrip_and_source_geometry(backend, monkeypatch):
    real_client = httpx.AsyncClient
    transport = httpx.ASGITransport(app=create_app(backend))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real_client(transport=transport, **kwargs))
    prepared = PreparedSamInput(SamImageGeometry(30, 30, 10, 10, 16, 16, 8, 8), bytes(192), "RGB",
                                {"roi_mode": "automatic", "preprocessor_version": 3})
    gateway = HttpSamGateway("http://test")
    assert gateway.health().point_prompts_version == 1
    result = predict_sam_points("job", prepared, (SamPromptPoint(14, 14, 1),), gateway)
    assert len(result.candidates) == 2 and result.default_index == 1
    assert min(x for x, y in result.candidates[1].contour_points) == 14
    assert result.candidates[1].area_px == 64
    assert result.candidates[1].source == "sam_points"
    assert result.prompt_metadata["points"] == [{"x": 14, "y": 14, "label": 1}]
    assert gateway.segment(prepared).masks == []


def test_roi_inverse_bounds_and_edges():
    geometry = SamImageGeometry(30, 30, 10, 10, 16, 16, 8, 8)
    assert geometry.map_point_to_prepared((10, 10)) == (0, 0)
    assert geometry.map_point_to_prepared((25, 25)) == (7.5, 7.5)
    for point in ((9, 10), (26, 10), (10, float("nan"))):
        with pytest.raises(ValueError):
            geometry.map_point_to_prepared(point)


def test_empty_proposals_and_backend_shutdown(backend):
    prediction(backend)
    backend._point_predictor.predict = lambda **kwargs: (np.zeros((1, 8, 8)), [0.9], None)
    response = request(backend, payload())
    assert response.status_code == 200
    assert response.json()["masks"] == []
    assert response.json()["metadata"]["default_mask_index"] is None
    assert response.json()["metadata"]["no_proposal_reason"] == "no_valid_mask"
    backend.close()
    assert backend._point_image_key is None


def test_unavailable_busy_and_backend_error_contracts(backend):
    response = request(UnavailableSamBackend("private model path"), payload())
    assert response.status_code == 503
    assert "private" not in response.text
    backend._inference_lock.acquire()
    try:
        response = request(backend, payload())
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "backend_busy"
    finally:
        backend._inference_lock.release()
    prediction(backend)
    backend._point_predictor.fail = True
    response = request(backend, payload())
    assert response.status_code == 503 and "private failure" not in response.text


@pytest.mark.parametrize("change", ["identity", "digest", "default", "score", "bounds"])
def test_client_rejects_corrupted_point_response(backend, monkeypatch, change):
    from orba.infrastructure import sam_http_client
    real_client = httpx.AsyncClient
    transport = httpx.ASGITransport(app=create_app(backend))
    class CorruptClient:
        def __init__(self, **kwargs):
            self.inner = real_client(transport=transport, **kwargs)
        async def __aenter__(self):
            await self.inner.__aenter__()
            return self
        async def __aexit__(self, *args):
            return await self.inner.__aexit__(*args)
        async def post(self, url, json):
            response = await self.inner.post(url, json=json)
            value = response.json()
            if change == "identity":
                value["request_id"] = "other"
            elif change == "digest":
                value["metadata"]["prepared_rgb_sha256"] = "other"
            elif change == "default":
                value["metadata"]["default_mask_index"] = True
            elif change == "score":
                value["masks"][0]["confidence"] = 2
            else:
                value["masks"][0]["contour_points"][0][0] = -0.1
            return httpx.Response(200, json=value, request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "AsyncClient", CorruptClient)
    prepared = PreparedSamInput(SamImageGeometry(8, 8, 0, 0, 8, 8, 8, 8), bytes(192), "RGB", {})
    with pytest.raises(SamInvalidResponseError):
        HttpSamGateway("http://test").segment_points(prepared, (SamPromptPoint(2, 2, 1),))


@pytest.mark.parametrize("failure, expected", [("unsupported", SamPointUnsupportedError),
                                               ("busy", SamGatewayError), ("timeout", SamServerTimeoutError)])
def test_client_maps_point_failures(monkeypatch, failure, expected):
    class Client:
        def __init__(self, **kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def post(self, url, json):
            if failure == "timeout":
                raise httpx.ReadTimeout("timeout")
            return httpx.Response(404 if failure == "unsupported" else 503,
                                  json={"detail": {"code": "backend_busy"}}, request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "AsyncClient", Client)
    prepared = PreparedSamInput(SamImageGeometry(8, 8, 0, 0, 8, 8, 8, 8), bytes(192), "RGB", {})
    with pytest.raises(expected):
        HttpSamGateway("http://test").segment_points(prepared, (SamPromptPoint(2, 2, 1),))
