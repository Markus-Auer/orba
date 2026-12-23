from __future__ import annotations

import base64
import logging
from math import isfinite
from pathlib import Path
from threading import Lock

from orba.application.segmentation_ports import SamExemplarBox
from orba.infrastructure.sam_server.backends import (
    SamMaskGeometryError, SamServerBackendError, _mask_geometry, checkpoint_identity, implementation_identity,
)

logger = logging.getLogger(__name__)


class Sam3ExemplarBackend:
    backend_name = "sam3"
    model_name = "sam3:sam3.1_multiplex"
    model_loaded = True
    health_detail = "ok"

    def __init__(self, *, checkpoint_path: Path, device: str) -> None:
        if device != "cuda":
            raise SamServerBackendError("SAM 3.1 exemplar segmentation requires --device cuda.")
        if not checkpoint_path.is_file():
            raise SamServerBackendError("The SAM 3.1 Multiplex checkpoint must be a readable local file.")
        try:
            checkpoint = checkpoint_identity(checkpoint_path)
        except OSError as error:
            raise SamServerBackendError("The SAM 3.1 Multiplex checkpoint could not be read.") from error
        try:
            import numpy as np
            from PIL import Image
            import torch
            import sam3
            from sam3.model.sam3_image_processor import Sam3Processor
        except (ImportError, OSError, RuntimeError) as error:
            raise SamServerBackendError(
                f"The SAM3 runtime could not be imported in the server's Python environment ({error})."
            ) from error
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise SamServerBackendError("SAM 3.1 requires available CUDA with bfloat16 support.")

        score_threshold = 0.5
        try:
            detector_shapes = _multiplex_detector_shapes(torch, checkpoint_path)
            # Use the same image detector and processor as the AFM experiment.
            model = sam3.build_sam3_image_model(
                device=device, checkpoint_path=str(checkpoint_path), load_from_HF=False,
            )
            # Meta's image builder loads with strict=False. Check the active detector
            # parameters so a successful call cannot hide uninitialized weights.
            uncovered = {
                name for name, param in model.named_parameters()
                if detector_shapes.get(name) != tuple(param.shape)
            }
            absent_unused = uncovered & _discarded_neck_weights(model).difference(detector_shapes)
            missing = sorted(uncovered - absent_unused)
            if missing:
                logger.error("Incompatible SAM3 image detector parameter keys: %s", missing[:10])
                raise SamServerBackendError(
                    "The checkpoint does not cover the installed SAM3 image detector. "
                    "Use the SAM3 runtime revision that matches the checkpoint. See the server log."
                )
            self._processor = Sam3Processor(model, device=device, confidence_threshold=score_threshold)
        except SamServerBackendError:
            raise
        except Exception as error:
            raise SamServerBackendError(
                "Could not load the SAM 3.1 Multiplex checkpoint with the installed SAM3 image model. "
                "Check the checkpoint, CUDA memory and server log."
            ) from error

        self._np = np
        self._image = Image
        self._torch = torch
        self._inference_lock = Lock()
        self.model_provenance = {
            "backend": self.backend_name,
            "model_version": "SAM 3.1 Multiplex checkpoint",
            "predictor": "build_sam3_image_model / Sam3Processor",
            "device": device,
            "precision": "bfloat16_autocast",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            **({"unused_detector_weights_missing": sorted(absent_unused)} if absent_unused else {}),
            "inference_settings": {
                "prompt": "positive_exemplar_box",
                "score_threshold": score_threshold,
                "score_kind": "detection_confidence",
                "input_resolution": self._processor.resolution,
            },
            **checkpoint,
            **({"implementation_version": sam3.__version__} if hasattr(sam3, "__version__") else {}),
            **implementation_identity("sam3"),
        }

    def segment_exemplar(self, *, width: int, height: int, rgb_base64: str,
                         exemplar_box: SamExemplarBox) -> tuple[list[dict[str, object]], int]:
        rgb = base64.b64decode(rgb_base64, validate=True)
        if len(rgb) != width * height * 3:
            raise ValueError("RGB payload length does not match width and height.")
        x0, y0, x1, y1 = exemplar_box
        normalized_box = [
            (x0 + x1) / (2 * width), (y0 + y1) / (2 * height),
            (x1 - x0) / width, (y1 - y0) / height,
        ]
        image = self._image.frombytes("RGB", (width, height), rgb)
        try:
            with self._inference_lock, self._torch.inference_mode(), self._torch.autocast(
                "cuda", dtype=self._torch.bfloat16,
            ):
                state = self._processor.set_image(image)
                state = self._processor.add_geometric_prompt(box=normalized_box, label=True, state=state)
                masks = state["masks"].cpu().numpy()
                scores = state["scores"].float().cpu().numpy()
        except Exception as error:
            logger.exception("SAM3 exemplar inference failed")
            raise SamServerBackendError("SAM3 exemplar inference failed. Check the server log.") from error

        if masks.ndim != 4 or masks.shape[1:] != (1, height, width) or scores.shape != (len(masks),):
            raise SamServerBackendError("SAM3 returned inconsistent mask shapes or scores.")

        payloads = []
        for mask, score in zip(masks[:, 0], scores, strict=True):
            if not isfinite(score) or not 0 <= score <= 1 or mask.dtype != self._np.bool_:
                raise SamServerBackendError("SAM3 returned an invalid binary mask or score.")
            if not mask.any():
                continue
            try:
                contour, area = _mask_geometry({"segmentation": mask})
            except SamMaskGeometryError as error:
                logger.debug("Omitted SAM3 mask without usable geometry: %s", error)
                continue
            payloads.append({"contour_points": contour, "area_px": area, "confidence": float(score)})
        return payloads, len(masks)


def _discarded_neck_weights(model) -> set[str]:
    # The Multiplex checkpoint has a three-level detector neck. The image
    # builder creates a fourth, lower-resolution level and slices it off
    # in SAM3VLBackbone.forward_image before either head can use it.
    backbone = getattr(model, "backbone", None)
    neck = getattr(backbone, "vision_backbone", None)
    if getattr(backbone, "scalp", None) != 1 or getattr(neck, "scale_factors", ()) not in (
        (4.0, 2.0, 1.0, 0.5), [4.0, 2.0, 1.0, 0.5],
    ):
        return set()
    prefix = "backbone.vision_backbone.convs.3."
    return {
        f"{prefix}{layer}.{parameter}"
        for layer in ("conv_1x1", "conv_3x3")
        for parameter in ("weight", "bias")
    }


def _multiplex_detector_shapes(torch, checkpoint_path: Path) -> dict[str, tuple[int, ...]]:
    state = torch.load(checkpoint_path, map_location="meta", weights_only=True, mmap=True)
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        state = state["model"]
    if not isinstance(state, dict):
        raise SamServerBackendError("The SAM 3.1 Multiplex checkpoint has no model weights.")
    shapes = {
        key.removeprefix("detector."): tuple(value.shape)
        for key, value in state.items()
        if isinstance(key, str) and key.startswith("detector.") and torch.is_tensor(value)
    }
    if not any(key.startswith("backbone.vision_backbone.propagation_convs.") for key in shapes):
        raise SamServerBackendError(
            "The selected file does not contain a SAM 3.1 Multiplex detector. Choose the Multiplex checkpoint."
        )
    return shapes
