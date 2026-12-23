from __future__ import annotations

import base64
import pytest
from fastapi.testclient import TestClient

from orba.infrastructure.sam_server.app import create_app
from orba.infrastructure.sam_server.backends import (
    AutomaticMaskResult,
    UnavailableSamBackend,
)


def test_health_identifies_usable_sam_service() -> None:
    with TestClient(create_app(LoadedBackend())) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "service": "dna-origami-analysis-sam",
        "api_version": 1,
        "available": True,
        "model_loaded": True,
        "model_name": "test-sam",
        "detail": "ok",
        "capabilities": {},
    }


def test_health_exposes_safe_backend_initialization_failure() -> None:
    with TestClient(
        create_app(UnavailableSamBackend("Checkpoint could not be loaded"))
    ) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["available"] is False
    assert response.json()["model_loaded"] is False
    assert response.json()["detail"] == "Checkpoint could not be loaded"


def test_valid_segmentation_against_unavailable_backend_returns_503():
    with TestClient(create_app(UnavailableSamBackend("Model could not load"))) as client:
        response = client.post("/segment", json={
            "width": 1, "height": 1, "mode": "RGB",
            "rgb_base64": base64.b64encode(bytes(3)).decode("ascii"), "settings": {},
        })
    assert response.status_code == 503
    assert response.json() == {"detail": "Model could not load"}


@pytest.mark.parametrize("changes", [
    {"width": 0}, {"height": -1}, {"mode": "L"},
    {"rgb_base64": None}, {"settings": []},
    {"settings": {"point_per_side": 64}},
    *[{"settings": {"points_per_side": invalid}} for invalid in (None, True, "32", 64.0, 0, 48)],
])
def test_invalid_segmentation_input_returns_400(changes):
    with TestClient(create_app(LoadedBackend())) as client:
        response = client.post("/segment", json={
            "width": 1, "height": 1, "mode": "RGB", "rgb_base64": "AAAA", **changes,
        })
    assert response.status_code == 400


@pytest.mark.parametrize("settings, expected", [
    ({}, 32), ({"points_per_side": 16}, 16), ({"points_per_side": 32}, 32),
    ({"points_per_side": 64}, 64), ({"points_per_side": 128}, 128),
])
def test_segment_returns_grid_used_by_backend(settings, expected):
    with TestClient(create_app(LoadedBackend())) as client:
        response = client.post("/segment", json={
            "width": 1, "height": 1, "mode": "RGB", "rgb_base64": "AAAA", "settings": settings,
        })
    assert response.status_code == 200
    assert response.json()["metadata"]["points_per_side"] == expected


class LoadedBackend:
    model_name = "test-sam"
    model_loaded = True
    health_detail = "ok"

    def segment(self, *, points_per_side, **_kwargs):
        return AutomaticMaskResult([], points_per_side)
