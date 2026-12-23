"""Reciprocal SAM splitting with contour validation."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import product
from math import isfinite
from time import perf_counter
from typing import Protocol

from orba.application.prepare_sam_input import PreparedSamInput, SamImageGeometry
from orba.application.predict_sam_box import predict_sam_box
from orba.application.sam_ports import (
    SamGateway, SamGatewayError, SamPointGateway, SamPointUnsupportedError, SamPromptPoint,
)
from orba.application.segmentation_ports import SamExemplarBox
from orba.domain.segmentation import SegmentationCandidate, polygon_area


@dataclass(frozen=True)
class SplitSeedHypothesis:
    anchors: tuple[tuple[float, float], tuple[float, float]]
    source: str
    evidence: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SplitSeedSuggestion:
    anchors: tuple[tuple[float, float], tuple[float, float]] | None
    reason: str = ""
    hypotheses: tuple[SplitSeedHypothesis, ...] = ()

    @property
    def proposals(self) -> tuple[SplitSeedHypothesis, ...]:
        if self.hypotheses:
            return self.hypotheses[:3]
        return (SplitSeedHypothesis(self.anchors, "distance"),) if self.anchors else ()


@dataclass(frozen=True)
class SplitValidationPolicy:
    duplicate_iou: float = 0.80
    manual_minimum_area_px: float | None = None


@dataclass(frozen=True)
class SplitValidationReport:
    hard_errors: tuple[str, ...]
    warnings: tuple[str, ...]
    metrics: dict[str, float]

    @property
    def valid(self) -> bool:
        return not self.hard_errors


class SplitGeometryAnalyzer(Protocol):
    def suggest_seeds(self, parent: SegmentationCandidate,
                      prepared: PreparedSamInput) -> SplitSeedSuggestion: ...

    def validate(self, parent: SegmentationCandidate,
                 children: tuple[SegmentationCandidate, SegmentationCandidate],
                 anchors: tuple[tuple[float, float], tuple[float, float]] | None,
                 prepared: PreparedSamInput, *,
                 policy: SplitValidationPolicy) -> SplitValidationReport: ...


@dataclass(frozen=True)
class SplitCandidatePrediction:
    parent: SegmentationCandidate
    children: tuple[SegmentationCandidate, SegmentationCandidate]
    anchors: tuple[tuple[float, float], tuple[float, float]] | None
    prompt_sets: tuple[tuple[SamPromptPoint, ...], tuple[SamPromptPoint, ...]]
    prompt_metadata: tuple[dict[str, object], dict[str, object]]
    validation: SplitValidationReport
    method: str
    inference_seconds: float
    request_count: int = 2
    automatic_attempts: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True)
class AutomaticSplitResult:
    prediction: SplitCandidatePrediction | None
    attempts: tuple[dict[str, object], ...]
    request_count: int
    inference_seconds: float


class SplitPredictionFailure(Exception):
    """Preserve request accounting, including failed child requests."""

    def __init__(self, error: Exception, request_count: int, inference_seconds: float):
        super().__init__(str(error))
        self.error = error
        self.request_count = request_count
        self.inference_seconds = inference_seconds


class SplitPredictionCancelled(Exception):
    """A discarded split must not send further SAM requests or save a result."""


def validate_manual_split_anchors(
    geometry: SamImageGeometry,
    anchors: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    first, second = (geometry.map_point_to_prepared(point) for point in anchors)
    if tuple(map(int, first)) == tuple(map(int, second)):
        raise ValueError("Choose a different point inside the second DNAO.")


def predict_automatic_sam_split(*, suggestion: SplitSeedSuggestion, job_id: str,
                               parent: SegmentationCandidate, prepared: PreparedSamInput,
                               gateway: SamPointGateway, analyzer: SplitGeometryAnalyzer,
                               cancelled: Callable[[], bool] | None = None) -> AutomaticSplitResult:
    """Try at most three distinct seed pairs; return the first usable pair's best masks."""
    started = perf_counter()
    attempts = []
    request_count = 0

    class CountingGateway:
        def segment_points(self, *args, **kwargs):
            nonlocal request_count
            request_count += 1
            return gateway.segment_points(*args, **kwargs)

    seen = set()
    for hypothesis in suggestion.proposals:
        if cancelled is not None and cancelled():
            raise SplitPredictionFailure(SplitPredictionCancelled(), request_count, perf_counter()-started)
        key = tuple(sorted(tuple(round(v) for v in prepared.geometry.map_point_to_prepared(p))
                           for p in hypothesis.anchors))
        if key in seen or key[0] == key[1]:
            continue
        seen.add(key)
        try:
            prediction = predict_sam_split(job_id=job_id, parent=parent, prepared=prepared,
                gateway=CountingGateway(), analyzer=analyzer,
                anchors=hypothesis.anchors, cancelled=cancelled)
        except SplitPredictionFailure as failure:
            if not isinstance(failure.error, ValueError):
                raise SplitPredictionFailure(failure.error, request_count, perf_counter()-started) from failure
            attempts.append({"source": hypothesis.source, "anchors": hypothesis.anchors,
                             "evidence": hypothesis.evidence, "reasons": [str(failure.error)]})
            continue
        attempts.append({"source": hypothesis.source, "anchors": hypothesis.anchors,
                         "evidence": hypothesis.evidence, "reasons": [],
                         "metrics": prediction.validation.metrics})
        elapsed = perf_counter()-started
        prediction = replace(prediction, request_count=request_count,
                             inference_seconds=elapsed, automatic_attempts=tuple(attempts))
        return AutomaticSplitResult(prediction, tuple(attempts), request_count, elapsed)
    return AutomaticSplitResult(None, tuple(attempts), request_count, perf_counter()-started)


def predict_sam_split(*, job_id: str, parent: SegmentationCandidate, prepared: PreparedSamInput,
                      anchors: tuple[tuple[float, float], tuple[float, float]],
                      gateway: SamPointGateway, analyzer: SplitGeometryAnalyzer,
                      policy: SplitValidationPolicy = SplitValidationPolicy(),
                      cancelled: Callable[[], bool] | None = None) -> SplitCandidatePrediction:
    """Rank usable combinations from two reciprocal multimask predictions."""
    started = perf_counter()
    if job_id != parent.job_id:
        raise ValueError("Split requires a candidate from the current job")
    manual = policy.manual_minimum_area_px is not None
    geometry = prepared.geometry
    if manual:
        validate_manual_split_anchors(geometry, anchors)
    elif anchors[0] == anchors[1]:
        raise ValueError("Split requires the current job and two distinct seed points")
    prompt_sets = tuple((SamPromptPoint(*anchors[i], 1), SamPromptPoint(*anchors[1-i], 0))
                        for i in (0, 1))
    proposals = []
    request_count = 0
    model_identity = None
    for prompts in prompt_sets:
        if cancelled is not None and cancelled():
            raise SplitPredictionFailure(SplitPredictionCancelled(), request_count, perf_counter()-started)
        mapped = tuple(SamPromptPoint(*geometry.map_point_to_prepared((p.x, p.y)), p.label) for p in prompts)
        request_count += 1
        try:
            response = gateway.segment_points(prepared, mapped, multimask_output=True)
            if prepared.runtime_metadata.get("required_point_backend") == "sam2" and response.backend_identity != "sam2":
                raise SamPointUnsupportedError("Connect explicitly to a point-capable SAM2 server to correct this SAM3 job.")
        except (SamGatewayError, ValueError) as error:
            raise SplitPredictionFailure(error, request_count, perf_counter()-started) from error
        response_identity = (response.model_name, response.model_provenance)
        if model_identity is not None and model_identity != response_identity:
            raise SplitPredictionFailure(
                ValueError("The SAM model changed between split predictions."),
                request_count, perf_counter() - started,
            )
        model_identity = response_identity
        usable = []
        for index, mask in enumerate(response.masks[:3]):
            try:
                if any(not isfinite(v) for p in mask.contour_points for v in p) or any(
                    not (0 <= x < prepared.prepared_width_px and 0 <= y < prepared.prepared_height_px)
                    for x, y in mask.contour_points
                ):
                    continue
                contour = tuple(geometry.map_point_to_original(p) for p in mask.contour_points)
                if len(set(contour)) < 3 or polygon_area(contour) <= 0 or any(
                    not geometry.contains_original_point(p) for p in contour
                ):
                    continue
                child = SegmentationCandidate.create(job_id=job_id, contour_points=contour,
                    confidence=mask.confidence, source="sam_split")
            except (ValueError, TypeError, OverflowError):
                continue
            metadata = {
                "points": [{"x": p.x, "y": p.y, "label": p.label} for p in prompts],
                "preprocessing": {"roi_mode": prepared.settings.get("roi_mode"),
                    "version": prepared.settings.get("preprocessor_version"), "geometry": geometry.as_dict()},
                "model_name": response.model_name, "proposal_index": index,
                "model_provenance": response.model_provenance,
                "warnings": list(response.warnings),
            }
            usable.append((child, metadata))
        if not usable:
            raise SplitPredictionFailure(ValueError("SAM2 returned no usable mask for one DNAO"),
                                         request_count, perf_counter()-started)
        proposals.append(usable)
    if cancelled is not None and cancelled():
        raise SplitPredictionFailure(SplitPredictionCancelled(), request_count, perf_counter()-started)
    best = None
    best_rank = None
    for first, second in product(*proposals):
        children = first[0], second[0]
        report = analyzer.validate(parent, children, anchors, prepared, policy=policy)
        if not report.valid:
            continue
        metrics = report.metrics
        parent_fit = metrics["parent_coverage"] - metrics["union_excess"] - metrics["child_iou"]
        confidence = min(child.confidence for child in children)
        rank = (parent_fit, confidence) if manual else (
            metrics["prompt_agreement"], confidence, parent_fit
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = SplitCandidatePrediction(parent, children, anchors, prompt_sets,
                (first[1], second[1]), report, "manual" if manual else "automatic",
                perf_counter()-started, request_count)
    if best is None:
        raise SplitPredictionFailure(ValueError("SAM2 returned duplicate or unusable DNAOs"),
                                     request_count, perf_counter()-started)
    return replace(best, inference_seconds=perf_counter()-started)


def predict_sam_box_split(*, job_id: str, parent: SegmentationCandidate, prepared: PreparedSamInput,
                          boxes: tuple[SamExemplarBox, SamExemplarBox], gateway: SamGateway,
                          analyzer: SplitGeometryAnalyzer, policy: SplitValidationPolicy,
                          cancelled: Callable[[], bool] | None = None) -> SplitCandidatePrediction:
    """Predict one spatially matched mask per box and validate the pair before replacement."""
    started = perf_counter()
    if job_id != parent.job_id or boxes[0] == boxes[1]:
        raise ValueError("Split requires the current candidate and two distinct boxes")
    for box in boxes:
        prepared.geometry.map_exemplar_to_prepared(box)
    predictions = []
    request_count = 0
    try:
        for box in boxes:
            if cancelled is not None and cancelled():
                raise SplitPredictionCancelled()
            request_count += 1
            prediction = predict_sam_box(job_id, prepared, box, gateway, source="sam_split")
            if not prediction.candidates:
                raise ValueError("SAM3 returned no unambiguous mask for one DNAO")
            predictions.append(prediction)
        if cancelled is not None and cancelled():
            raise SplitPredictionCancelled()
        first, second = predictions
        for key in ("model_name", "model_provenance"):
            if first.prompt_metadata[key] != second.prompt_metadata[key]:
                raise ValueError("The SAM model changed between split predictions.")
        children = (first.candidates[0], second.candidates[0])
        # Box matching replaces click agreement. Retain the manual size and parent-fit checks.
        report = analyzer.validate(parent, children, None, prepared, policy=policy)
        if not report.valid:
            raise ValueError("SAM3 returned duplicate or unusable DNAOs")
    except (SamGatewayError, ValueError, SplitPredictionCancelled) as error:
        raise SplitPredictionFailure(error, request_count, perf_counter()-started) from error
    return SplitCandidatePrediction(parent, children, None, ((), ()),
        (first.prompt_metadata, second.prompt_metadata), report, "manual", perf_counter()-started, request_count)
