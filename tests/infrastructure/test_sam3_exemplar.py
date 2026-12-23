from __future__ import annotations

import asyncio
from contextlib import nullcontext
from hashlib import sha256
import sys
from types import ModuleType, SimpleNamespace

import httpx
import numpy as np
import pytest

from orba.application.prepare_sam_input import PreparedSamInput, SamImageGeometry
from orba.application.segmentation_ports import InvalidSegmentationConfigurationError
from orba.infrastructure import sam_http_client
from orba.infrastructure.sam_server.app import create_app
from orba.infrastructure.sam_server.backends import build_backend


class Tensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def float(self):
        return self

    def numpy(self):
        return self.value


@pytest.fixture
def fake_sam3(monkeypatch, tmp_path):
    calls = []

    def build(**kwargs):
        calls.append(("build", kwargs))
        return SimpleNamespace(named_parameters=lambda: [("segmentation_head.weight", SimpleNamespace(shape=(4, 2)))])

    class Processor:
        resolution = 1008

        def __init__(self, model, *, device, confidence_threshold):
            calls.append(("processor", device, confidence_threshold))

        def set_image(self, image):
            calls.append(("image", image.size, image.mode))
            return {"size": image.size}

        def add_geometric_prompt(self, *, box, label, state):
            calls.append(("box", box, label))
            width, height = state["size"]
            masks = np.zeros((3, 1, height, width), dtype=bool)
            masks[0, 0, 2:6, 8:12] = True
            masks[2, 0, 0, 0] = True
            return {"masks": Tensor(masks), "scores": Tensor(np.array([0.9, 0.8, 0.7]))}

    package = ModuleType("sam3")
    package.build_sam3_image_model = build
    processor = ModuleType("sam3.model.sam3_image_processor")
    processor.Sam3Processor = Processor
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
        __version__="test-torch", version=SimpleNamespace(cuda="test-cuda"),
        inference_mode=nullcontext, autocast=lambda *args, **kwargs: nullcontext(), bfloat16="bf16",
        is_tensor=lambda value: isinstance(value, np.ndarray),
        load=lambda *_args, **_kwargs: {"model": {
            "detector.segmentation_head.weight": np.empty((4, 2)),
            "detector.backbone.vision_backbone.propagation_convs.weight": np.empty((1,)),
        }},
    )
    for name, value in (
        ("sam3", package), ("sam3.model", ModuleType("sam3.model")),
        ("sam3.model.sam3_image_processor", processor), ("torch", torch),
    ):
        monkeypatch.setitem(sys.modules, name, value)
    checkpoint = tmp_path / "sam3.1_multiplex.pt"
    checkpoint.write_bytes(b"test checkpoint")
    return checkpoint, calls


def test_sam3_http_roundtrip_uses_full_roi_and_real_mask_counts(fake_sam3, monkeypatch):
    checkpoint, calls = fake_sam3
    backend = build_backend(backend="sam3", checkpoint_path=checkpoint, device="cuda")
    assert calls == [
        ("build", {"device": "cuda", "checkpoint_path": str(checkpoint), "load_from_HF": False}),
        ("processor", "cuda", 0.5),
    ]
    app = create_app(backend)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(sam_http_client, "_import_httpx", lambda: SimpleNamespace(
        AsyncClient=lambda **kwargs: real_client(transport=httpx.ASGITransport(app=app), **kwargs),
        TimeoutException=httpx.TimeoutException, RequestError=httpx.RequestError,
        HTTPStatusError=httpx.HTTPStatusError,
    ))
    geometry = SamImageGeometry(40, 30, 4, 6, 32, 16, 16, 8)
    prepared = PreparedSamInput(geometry, bytes(16 * 8 * 3), "RGB", {})
    box = geometry.map_exemplar_to_prepared((8, 8, 16, 14))
    gateway = sam_http_client.HttpSamGateway("http://sam.test")
    health = gateway.health()
    assert health.backend == "sam3"
    assert health.exemplar_boxes_version == 1
    assert health.point_prompts_version is None
    result = gateway.segment_exemplar(prepared, exemplar_box=box)
    assert calls[-2:] == [("image", (16, 8), "RGB"), ("box", [0.25, 0.3125, 0.25, 0.375], True)]
    assert result.metadata["exemplar_box_xyxy"] == [2, 1, 6, 4]
    assert result.metadata["returned_mask_count"] == 3
    assert result.metadata["model_provenance"]["checkpoint_sha256"] == sha256(checkpoint.read_bytes()).hexdigest()
    assert len(result.masks) == 1
    assert result.masks[0].area_px == 16
    assert min(x for x, _ in result.masks[0].contour_points) > box[2]
    with pytest.raises(sam_http_client.SamServerHttpError, match="requires one exemplar"):
        gateway.segment(prepared)

    async def invalid_requests():
        payload = sam_http_client._prepared_input_to_payload(prepared)
        async with real_client(transport=httpx.ASGITransport(app=app), base_url="http://sam.test") as client:
            for settings in (
                {"exemplar_box_xyxy": [0, 0, 17, 8]},
                {"exemplar_box_xyxy": [1, 2, 1, 5]},
                {"exemplar_box_xyxy": [1, 2, 3, 5], "points_per_side": 32},
            ):
                response = await client.post("/segment", json={**payload, "settings": settings})
                assert response.status_code == 400

    asyncio.run(invalid_requests())


def test_exemplar_box_accepts_exclusive_edges_and_rejects_points_outside_roi():
    geometry = SamImageGeometry(40, 30, 4, 6, 32, 16, 16, 8)
    assert geometry.map_exemplar_to_prepared((4, 6, 36, 22)) == (0, 0, 16, 8)
    with pytest.raises(InvalidSegmentationConfigurationError, match="inside"):
        geometry.map_exemplar_to_prepared((3, 6, 36, 22))


def test_sam3_missing_dependencies_and_unsupported_device(fake_sam3, monkeypatch):
    checkpoint, _ = fake_sam3
    monkeypatch.setitem(sys.modules, "sam3", None)
    assert "imported" in build_backend(backend="sam3", checkpoint_path=checkpoint, device="cuda").health_detail
    assert "requires --device cuda" in build_backend(
        backend="sam3", checkpoint_path=checkpoint, device="cpu",
    ).health_detail
    assert "local" in build_backend(backend="sam3", checkpoint_path=None, device="cuda").health_detail


def test_sam3_rejects_partially_loaded_detector(fake_sam3, monkeypatch):
    checkpoint, _ = fake_sam3
    torch = sys.modules["torch"]
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: {
        "detector.backbone.vision_backbone.propagation_convs.weight": np.empty((1,)),
    })
    backend = build_backend(backend="sam3", checkpoint_path=checkpoint, device="cuda")
    assert not backend.model_loaded
    assert "does not cover" in backend.health_detail


@pytest.mark.parametrize("scalp, expected_loaded", [(1, True), (0, False)])
def test_sam3_allows_missing_weights_only_for_the_discarded_neck_level(
    fake_sam3, monkeypatch, scalp, expected_loaded,
):
    checkpoint, _ = fake_sam3
    model = SimpleNamespace(
        backbone=SimpleNamespace(
            scalp=scalp, vision_backbone=SimpleNamespace(scale_factors=[4.0, 2.0, 1.0, 0.5]),
        ),
        named_parameters=lambda: [
            ("segmentation_head.weight", SimpleNamespace(shape=(4, 2))),
            ("backbone.vision_backbone.convs.3.conv_1x1.weight", SimpleNamespace(shape=(1,))),
        ],
    )
    monkeypatch.setattr(sys.modules["sam3"], "build_sam3_image_model", lambda **_kwargs: model)

    backend = build_backend(backend="sam3", checkpoint_path=checkpoint, device="cuda")
    assert backend.model_loaded is expected_loaded
    if expected_loaded:
        assert "backbone.vision_backbone.convs.3.conv_1x1.weight" in backend.model_provenance["unused_detector_weights_missing"]
