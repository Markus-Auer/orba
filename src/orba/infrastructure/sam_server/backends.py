from __future__ import annotations

import base64
import logging
import hashlib
import json
from importlib.metadata import distribution, PackageNotFoundError
from math import isfinite
import sys
from threading import Lock
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Protocol
from orba.application.sam_ports import SamPromptPoint
from orba.application.segmentation_ports import DEFAULT_SAM_POINTS_PER_SIDE


logger = logging.getLogger(__name__)


class SamServerBackendError(RuntimeError):
    pass


class SamServerBusyError(SamServerBackendError):
    pass


class SamMaskGeometryError(SamServerBackendError):
    pass


@dataclass(frozen=True)
class AutomaticMaskResult:
    masks: list[dict[str, object]]
    points_per_side: int


def checkpoint_identity(checkpoint_path: Path) -> dict[str, object]:
    with checkpoint_path.open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    return {"checkpoint_basename": checkpoint_path.name, "checkpoint_sha256": digest}


def implementation_identity(package_name: str) -> dict[str, object]:
    try:
        package = distribution(package_name)
    except PackageNotFoundError:
        return {}
    identity: dict[str, object] = {"implementation_version": package.version}
    try:
        origin = json.loads(package.read_text("direct_url.json") or "{}")
        revision = origin.get("vcs_info", {}).get("commit_id")
    except (OSError, ValueError, AttributeError):
        revision = None
    if isinstance(revision, str):
        identity["implementation_revision"] = revision
    return identity


class SamServerBackend(Protocol):
    model_name: str

    @property
    def health_detail(self) -> str:
        raise NotImplementedError

    @property
    def model_loaded(self) -> bool:
        raise NotImplementedError

    def segment(self, *, width: int, height: int, rgb_base64: str, points_per_side: int) -> AutomaticMaskResult:
        raise NotImplementedError


@dataclass
class UnavailableSamBackend:
    detail: str
    model_name: str = "unavailable"
    backend_name: str | None = None

    @property
    def model_loaded(self) -> bool:
        return False

    @property
    def health_detail(self) -> str:
        return self.detail

    def segment(self, *, width: int, height: int, rgb_base64: str, points_per_side: int) -> AutomaticMaskResult:
        raise SamServerBackendError(self.detail)


class Sam2AutomaticMaskBackend:
    backend_name = "sam2"

    def __init__(self, *, repo_path: Path | None, checkpoint_path: Path, config_path: Path | str, device: str, apply_postprocessing: bool, ) -> None:
        try:
            import numpy as np
            import torch
        except ImportError as error:
            raise SamServerBackendError("torch and numpy are required to run the SAM2 backend") from error

        if repo_path is not None and str(repo_path) not in sys.path:
            sys.path.insert(0, str(repo_path))

        try:
            import sam2 as sam2_package
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as error:
            raise SamServerBackendError(f"Could not import SAM2 from repo path {repo_path}. Install SAM2 or pass --sam-repo-path.") from error

        model_cfg = _sam2_config_name(repo_path, config_path, package_path=Path(sam2_package.__file__).parent)

        sam2 = build_sam2(model_cfg, str(checkpoint_path), device=device, apply_postprocessing=apply_postprocessing,)

        self._np = np
        self._torch = torch
        self._model = sam2
        self._mask_generator_factory = SAM2AutomaticMaskGenerator
        self._points_per_side = DEFAULT_SAM_POINTS_PER_SIDE
        self._mask_generator = self._mask_generator_factory(sam2, points_per_side=self._points_per_side)
        self._point_predictor_factory = SAM2ImagePredictor
        self._point_predictor = None
        self._point_image_key = None
        self._inference_lock = Lock()
        self.model_name = f"sam2:{Path(model_cfg).stem}"
        self.device = device
        self.model_provenance = {
            "backend": self.backend_name,
            "model_version": Path(model_cfg).stem,
            "model_config": model_cfg,
            "device": device,
            "torch_version": getattr(torch, "__version__", None),
            "apply_postprocessing": apply_postprocessing,
            **implementation_identity("SAM-2"),
        }
        try:
            self.model_provenance.update(checkpoint_identity(checkpoint_path))
        except OSError:
            logger.warning("Could not read the SAM2 checkpoint for provenance")
        logger.info(
            "SAM2 loaded model=%s device=%s torch=%s cuda_build=%s cuda_available=%s checkpoint=%s",
            self.model_name, device, getattr(torch, "__version__", "unknown"),
            getattr(getattr(torch, "version", None), "cuda", None),
            torch.cuda.is_available() if hasattr(torch, "cuda") else False,
            checkpoint_path,
        )

    @property
    def model_loaded(self) -> bool:
        return True

    @property
    def health_detail(self) -> str:
        return "ok"

    def segment(self, *, width: int, height: int, rgb_base64: str, points_per_side: int) -> AutomaticMaskResult:
        rgb_bytes = base64.b64decode(rgb_base64)
        expected_length = width * height * 3

        if len(rgb_bytes) != expected_length:
            raise SamServerBackendError("RGB payload length does not match width and height")

        image = self._np.frombuffer(rgb_bytes, dtype=self._np.uint8).reshape((height, width, 3))

        with self._inference_lock, self._torch.inference_mode():
            self._clear_point_state()
            if points_per_side != self._points_per_side:
                self._mask_generator = self._mask_generator_factory(self._model, points_per_side=points_per_side)
                self._points_per_side = points_per_side
            effective_grid = self._points_per_side
            try:
                masks = self._mask_generator.generate(image)
            finally:
                self._mask_generator.predictor.reset_predictor()

        return AutomaticMaskResult(_masks_to_payloads(masks), effective_grid)

    def _clear_point_state(self) -> None:
        self._point_image_key = None
        if self._point_predictor is not None:
            self._point_predictor.reset_predictor()

    def close(self) -> None:
        with self._inference_lock:
            self._clear_point_state()
            self._mask_generator.predictor.reset_predictor()

    def segment_points(self, *, width: int, height: int, rgb_bytes: bytes,
                       points: tuple[SamPromptPoint, ...], multimask_output: bool) -> dict[str, object]:
        if not self._inference_lock.acquire(blocking=False):
            raise SamServerBusyError("SAM is processing another request. Try again.")
        try:
            digest = hashlib.sha256(rgb_bytes).hexdigest()
            key = (width, height, digest)
            hit = self._point_image_key == key
            with self._torch.inference_mode():
                if self._point_predictor is None:
                    self._point_predictor = self._point_predictor_factory(self._model)
                if not hit:
                    self._clear_point_state()
                    image = self._np.frombuffer(rgb_bytes, dtype=self._np.uint8).reshape(height, width, 3)
                    self._point_predictor.set_image(image)
                    self._point_image_key = key
                masks, scores, _logits = self._point_predictor.predict(
                    point_coords=self._np.asarray([(p.x, p.y) for p in points], dtype=self._np.float32),
                    point_labels=self._np.asarray([p.label for p in points], dtype=self._np.int32),
                    multimask_output=multimask_output, normalize_coords=True,
                )
            proposals = []
            warnings = []
            if len(masks) != len(scores):
                raise SamServerBackendError("Point predictor returned inconsistent scores")
            for mask, score in zip(masks, scores):
                try:
                    if not isfinite(float(score)) or not 0 <= float(score) <= 1:
                        raise ValueError("Invalid quality score")
                    if mask.shape != (height, width):
                        raise ValueError("Invalid mask dimensions")
                    proposal = _mask_to_payload({"segmentation": mask, "predicted_iou": float(score)})
                    import cv2
                    contours, _hierarchy = cv2.findContours(_binary_mask(mask), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                    if len(contours) > 1:
                        warnings.append("Only the largest exterior contour is represented; holes or disconnected regions are omitted.")
                    proposals.append(proposal)
                except (ValueError, TypeError, SamServerBackendError):
                    warnings.append("An invalid or empty mask proposal was omitted.")
            default = max(range(len(proposals)), key=lambda i: proposals[i]["confidence"]) if proposals else None
            return {"masks": proposals, "default_mask_index": default,
                    "warnings": list(dict.fromkeys(warnings)), "embedding_cache_hit": hit}
        except Exception as error:
            self._clear_point_state()
            logger.exception("SAM point prediction failed")
            raise SamServerBackendError("Point prediction failed. Check the SAM server log.") from error
        finally:
            self._inference_lock.release()


def build_backend(*, backend: str, checkpoint_path: Path | None, device: str, sam_repo_path: Path | None = None, model_config: Path | str | None = None, apply_postprocessing: bool = False,) -> SamServerBackend:
    if backend == "sam3":
        try:
            from orba.infrastructure.sam_server.sam3_backend import Sam3ExemplarBackend
        except ModuleNotFoundError as error:
            if error.name != "orba.infrastructure.sam_server.sam3_backend":
                raise
            return UnavailableSamBackend(
                "Install ORBA and SAM3 into a separate Python environment to run SAM3.", backend_name=backend,
            )

        if checkpoint_path is None:
            return UnavailableSamBackend("Choose a local SAM 3.1 Multiplex checkpoint.", backend_name=backend)
        try:
            return Sam3ExemplarBackend(checkpoint_path=checkpoint_path, device=device)
        except SamServerBackendError as error:
            logger.exception("SAM3 backend initialization failed")
            return UnavailableSamBackend(str(error), backend_name=backend)

    if backend == "sam2":
        if checkpoint_path is None:
            return UnavailableSamBackend("No SAM2 checkpoint was configured")

        if model_config is None:
            return UnavailableSamBackend("No SAM2 model config was configured")

        try:
            return Sam2AutomaticMaskBackend(repo_path=sam_repo_path, checkpoint_path=checkpoint_path, config_path=model_config, device=device, apply_postprocessing=apply_postprocessing,)
        except Exception as error:
            # Resource/configuration and model-builder failures must remain visible
            # through health checks, without substituting another backend.
            logger.exception("SAM2 backend initialization failed (device=%s)", device)
            return UnavailableSamBackend(str(error))

    return UnavailableSamBackend(f"Unknown SAM backend: {backend}")


def _masks_to_payloads(masks: list[dict[str, object]]) -> list[dict[str, object]]:
    payloads: list[dict[str, object]] = []

    for index, mask in enumerate(masks):
        try:
            payloads.append(_mask_to_payload(mask))
        except (SamServerBackendError, TypeError, ValueError) as error:
            raise SamServerBackendError(
                f"SAM generated an invalid mask at index {index}"
            ) from error

    return payloads


def _mask_to_payload(mask: dict[str, object]) -> dict[str, object]:
    contour, area = _mask_geometry(mask)
    confidence = mask.get("predicted_iou", mask.get("stability_score", 0.0))

    return {
        "confidence": float(confidence) if isinstance(confidence, Real) else 0.0,
        "area_px": area,
        "contour_points": contour,
    }


def _mask_geometry(mask: dict[str, object]) -> tuple[list[list[int]], float | None]:
    if "segmentation" not in mask or mask.get("segmentation") is None:
        area = mask.get("area")
        return _bbox_to_contour(mask.get("bbox")), float(area) if isinstance(area, Real) else None

    binary_mask = _binary_mask(mask.get("segmentation"))
    contour = _largest_external_contour(binary_mask)
    area_px = float(_foreground_area(binary_mask))
    return contour, area_px


def _binary_mask(raw_mask: object):
    try:
        import numpy as np
    except ImportError as error:
        raise SamServerBackendError("numpy is required to extract SAM mask contours") from error

    value = raw_mask
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()

    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise SamServerBackendError("SAM segmentation mask must be array-like") from error

    if array.ndim != 2:
        raise SamServerBackendError("SAM segmentation mask must be a 2D array")

    if array.size == 0:
        raise SamServerBackendError("SAM segmentation mask must not be empty")

    try:
        binary = (array > 0).astype(np.uint8)
    except (TypeError, ValueError) as error:
        raise SamServerBackendError("SAM segmentation mask must contain numeric or boolean values") from error

    if int(binary.sum()) == 0:
        raise SamServerBackendError("SAM segmentation mask did not include foreground pixels")

    return binary * 255


def _largest_external_contour(binary_mask) -> list[list[int]]:
    try:
        import cv2
    except ImportError as error:
        raise SamServerBackendError("opencv-python-headless is required to extract SAM mask contours") from error

    contours, _hierarchy = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [
        contour
        for contour in contours
        if len(_contour_points(contour)) >= 3 and cv2.contourArea(contour) > 0
    ]

    if not valid_contours:
        raise SamMaskGeometryError("SAM segmentation mask did not include a valid external contour")

    largest = max(valid_contours, key=cv2.contourArea)
    points = _contour_points(largest)
    if len(set(points)) < 3:
        raise SamMaskGeometryError("SAM segmentation contour must contain at least three unique points")

    return [[int(x), int(y)] for x, y in points]


def _contour_points(contour) -> list[tuple[int, int]]:
    return [(int(x), int(y)) for x, y in contour.reshape(-1, 2)]


def _foreground_area(binary_mask) -> int:
    try:
        import numpy as np
    except ImportError as error:
        raise SamServerBackendError("numpy is required to calculate SAM mask area") from error

    return int(np.count_nonzero(binary_mask))


def _bbox_to_contour(raw_bbox: object) -> list[list[int]]:
    if not isinstance(raw_bbox, list | tuple) or len(raw_bbox) != 4:
        raise SamServerBackendError("SAM mask did not include a valid bbox")

    x, y, width, height = [round(float(value)) for value in raw_bbox]
    right = x + max(1, width)
    bottom = y + max(1, height)
    return [[x, y], [right, y], [right, bottom], [x, bottom]]


def _sam2_config_name(repo_path: Path | None, config_path: Path | str, *, package_path: Path | None = None) -> str:
    config = Path(config_path)

    if not config.is_absolute():
        return config.as_posix()

    sam2_package_path = repo_path / "sam2" if repo_path is not None else package_path
    
    if sam2_package_path is None:
        return str(config)
    try:
        return config.relative_to(sam2_package_path).as_posix()
    except ValueError:
        return str(config)
