from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from orba.application.prepare_sam_input import PreparedSamInput, SamImageGeometry
from orba.application.sam_ports import (
    SamGridUnconfirmedError,
    SamInvalidResponseError,
    SamServerHttpError,
    SamServerTimeoutError,
    SamServerUnavailableError,
    SamServerHealth,
)
from orba.infrastructure import sam_http_client
from orba.infrastructure.sam_http_client import HttpSamGateway


class FakeResponse:
    def __init__(
        self,
        payload: object = None,
        *,
        json_error: Exception | None = None,
        status_code: int = 200,
    ) -> None:
        self._payload = payload
        self._json_error = json_error
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "http://sam.test/segment")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError(
                "service error",
                request=request,
                response=response,
            )

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._payload


class RecordingAsyncClient:
    def __init__(self, state, timeout) -> None:
        self._state = state
        state.timeouts.append(timeout)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def post(self, url, json):
        self._state.posts.append((url, json))
        result = self._state.result
        if isinstance(result, Exception):
            raise result
        return result

    async def get(self, url):
        if not hasattr(self._state, "gets"):
            self._state.gets = []
        self._state.gets.append(url)
        result = self._state.result
        if isinstance(result, Exception):
            raise result
        return result


@pytest.mark.parametrize("side", [16, 32, 64, 128])
def test_segment_posts_expected_payload_with_finite_timeout(monkeypatch, side) -> None:
    state = SimpleNamespace(
        timeouts=[],
        posts=[],
        result=FakeResponse(
            {
                "model_name": "test-sam",
                "metadata": {"width": 2, "height": 1, "points_per_side": side},
                "masks": [],
            }
        ),
    )
    _install_client(monkeypatch, state)

    result = HttpSamGateway("http://sam.test/", timeout_seconds=30.0).segment(
        _prepared_input(), points_per_side=side
    )

    assert result.model_name == "test-sam"
    assert result.masks == []
    assert state.timeouts == [30.0]
    endpoint, payload = state.posts[0]
    assert endpoint == "http://sam.test/segment"
    assert payload["width"] == 2
    assert payload["height"] == 1
    assert payload["mode"] == "RGB"
    assert payload["rgb_base64"] == "AAAAAAAA"
    assert payload["settings"] == {"points_per_side": side}
    assert payload["metadata"]["preprocessor_settings"] == {"profile": "test"}


@pytest.mark.parametrize("requested, metadata", [
    (32, {}), (64, {}), (64, {"points_per_side": 32}),
    (64, {"points_per_side": 64.0}), (64, {"points_per_side": "64"}),
])
def test_rejects_unconfirmed_grid_from_remote_server(monkeypatch, requested, metadata):
    state = SimpleNamespace(timeouts=[], posts=[], result=FakeResponse({"metadata": metadata, "masks": []}))
    _install_client(monkeypatch, state)
    with pytest.raises(SamGridUnconfirmedError, match=f"{requested} × {requested}"):
        HttpSamGateway("http://sam.test").segment(_prepared_input(), points_per_side=requested)


@pytest.mark.parametrize(
    ("error", "expected_type"),
    [
        (
            httpx.ConnectError(
                "connection refused",
                request=httpx.Request("POST", "http://sam.test/segment"),
            ),
            SamServerUnavailableError,
        ),
        (
            httpx.ReadTimeout(
                "read timed out",
                request=httpx.Request("POST", "http://sam.test/segment"),
            ),
            SamServerTimeoutError,
        ),
    ],
)
def test_segment_classifies_network_failures(
    monkeypatch, error, expected_type
) -> None:
    state = SimpleNamespace(timeouts=[], posts=[], result=error)
    _install_client(monkeypatch, state)

    with pytest.raises(expected_type):
        HttpSamGateway("http://sam.test").segment(_prepared_input())


def test_segment_maps_http_failure_without_response_body(monkeypatch) -> None:
    state = SimpleNamespace(
        timeouts=[],
        posts=[],
        result=FakeResponse(status_code=500),
    )
    _install_client(monkeypatch, state)

    with pytest.raises(SamServerHttpError) as raised:
        HttpSamGateway("http://sam.test").segment(_prepared_input())

    assert raised.value.status_code == 500
    assert "service error" not in str(raised.value)


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(json_error=ValueError("not JSON")),
        FakeResponse({"model_name": "sam", "metadata": {}, "predictions": []}),
        FakeResponse(
            {
                "model_name": "sam",
                "metadata": {"width": 99, "height": 1},
                "masks": [],
            }
        ),
    ],
)
def test_segment_rejects_invalid_json_and_payloads(monkeypatch, response) -> None:
    state = SimpleNamespace(timeouts=[], posts=[], result=response)
    _install_client(monkeypatch, state)

    with pytest.raises(SamInvalidResponseError):
        HttpSamGateway("http://sam.test").segment(_prepared_input())


def test_network_error_does_not_expose_credentials(monkeypatch, caplog) -> None:
    error = httpx.ConnectError(
        "connection refused",
        request=httpx.Request("POST", "http://user:secret@sam.test/segment"),
    )
    state = SimpleNamespace(timeouts=[], posts=[], result=error)
    _install_client(monkeypatch, state)

    with pytest.raises(SamServerUnavailableError) as raised:
        HttpSamGateway("http://user:secret@sam.test").segment(_prepared_input())

    assert "secret" not in str(raised.value)
    assert "secret" not in caplog.text


def test_health_requires_compatible_loaded_service(monkeypatch) -> None:
    state = SimpleNamespace(
        timeouts=[],
        gets=[],
        result=FakeResponse(
            {
                "service": "dna-origami-analysis-sam",
                "api_version": 1,
                "available": True,
                "model_loaded": True,
                "model_name": "test-sam",
                "detail": "ok",
            }
        ),
    )
    _install_client(monkeypatch, state)

    health = HttpSamGateway("http://sam.test", timeout_seconds=3.0).health()

    assert health == SamServerHealth(
        reachable=True,
        compatible=True,
        model_loaded=True,
        usable=True,
        model_name="test-sam",
        detail="ok",
    )
    assert state.gets == ["http://sam.test/health"]
    assert state.timeouts == [3.0]


def test_health_does_not_accept_reachable_server_with_unloaded_model(
    monkeypatch,
) -> None:
    state = SimpleNamespace(
        timeouts=[],
        gets=[],
        result=FakeResponse(
            {
                "service": "dna-origami-analysis-sam",
                "api_version": 1,
                "available": False,
                "model_loaded": False,
                "model_name": "unavailable",
                "detail": "No SAM2 checkpoint was configured",
            }
        ),
    )
    _install_client(monkeypatch, state)

    health = HttpSamGateway("http://sam.test").health()

    assert health.reachable
    assert health.compatible
    assert not health.model_loaded
    assert not health.usable
    assert health.detail == "No SAM2 checkpoint was configured"


@pytest.mark.parametrize(
    "payload",
    [
        "not an object",
        {},
        {
            "service": "other-service",
            "api_version": 1,
            "available": True,
            "model_loaded": True,
        },
        {
            "service": "dna-origami-analysis-sam",
            "api_version": 1,
            "available": "true",
            "model_loaded": True,
        },
        {
            "service": "dna-origami-analysis-sam",
            "api_version": 1,
            "available": True,
            "model_loaded": False,
        },
    ],
)
def test_health_rejects_incompatible_or_malformed_payload(monkeypatch, payload) -> None:
    state = SimpleNamespace(
        timeouts=[], gets=[], result=FakeResponse(payload)
    )
    _install_client(monkeypatch, state)

    health = HttpSamGateway("http://sam.test").health()

    assert health.reachable
    assert not health.compatible
    assert not health.usable


def test_health_classifies_network_failure_as_unreachable(monkeypatch) -> None:
    state = SimpleNamespace(
        timeouts=[],
        gets=[],
        result=httpx.ConnectError(
            "connection refused",
            request=httpx.Request("GET", "http://sam.test/health"),
        ),
    )
    _install_client(monkeypatch, state)

    health = HttpSamGateway("http://sam.test").health()

    assert not health.reachable
    assert not health.compatible
    assert not health.usable


def _install_client(monkeypatch, state) -> None:
    fake_httpx = SimpleNamespace(
        AsyncClient=lambda timeout: RecordingAsyncClient(state, timeout),
        TimeoutException=httpx.TimeoutException,
        RequestError=httpx.RequestError,
        HTTPStatusError=httpx.HTTPStatusError,
    )
    monkeypatch.setattr(sam_http_client, "_import_httpx", lambda: fake_httpx)


def _prepared_input() -> PreparedSamInput:
    return PreparedSamInput(
        geometry=SamImageGeometry(
            original_width_px=2,
            original_height_px=1,
            roi_x_px=0,
            roi_y_px=0,
            roi_width_px=2,
            roi_height_px=1,
            prepared_width_px=2,
            prepared_height_px=1,
        ),
        rgb_bytes=b"\x00" * 6,
        mode="RGB",
        settings={"profile": "test"},
        runtime_metadata={},
    )
