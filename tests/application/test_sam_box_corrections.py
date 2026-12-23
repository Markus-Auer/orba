import pytest

from orba.application.prepare_sam_input import PreparedSamInput, SamImageGeometry
from orba.application.predict_sam_box import predict_sam_box
from orba.application.sam_ports import SamMaskCandidate, SamSegmentationResponse
from orba.application.segmentation_corrections import (
    SplitPredictionFailure, SplitValidationPolicy, predict_sam_box_split,
)
from orba.domain.segmentation import SegmentationCandidate
from orba.infrastructure.split_geometry import OpenCvSplitGeometryAnalyzer


def mask(left, top, right, bottom, confidence=.8):
    return SamMaskCandidate(((left, top), (right, top), (right, bottom), (left, bottom)), confidence)


class Gateway:
    def __init__(self, masks):
        self.masks = masks
        self.calls = []

    def segment_exemplar(self, prepared, *, exemplar_box):
        self.calls.append((prepared, exemplar_box))
        return SamSegmentationResponse("sam3:sam3.1_multiplex", self.masks,
                                       {"model_provenance": {"backend": "sam3"}})


def test_box_selects_local_match_and_maps_source_coordinates():
    prepared = PreparedSamInput(SamImageGeometry(100, 80, 10, 20, 60, 40, 30, 20),
                                bytes(30*20*3), "RGB", {})
    selected = mask(5, 5, 12, 12)
    gateway = Gateway([mask(20, 5, 27, 12, .99), selected, mask(1, 1, 25, 18, .99)])
    result = predict_sam_box("job", prepared, (20, 30, 36, 46), gateway)
    assert gateway.calls == [(prepared, (5, 5, 13, 13))]
    assert result.default_index == 0
    candidate, = result.candidates
    assert candidate.source == "sam_box"
    assert candidate.contour_points == ((20, 30), (34, 30), (34, 44), (20, 44))
    assert result.prompt_metadata["returned_mask_index"] == 1
    assert result.prompt_metadata["source_box_xyxy"] == [20, 30, 36, 46]


@pytest.mark.parametrize("masks", [[], [mask(20, 20, 35, 35)], [mask(0, 0, 25, 25)],
                                   [mask(5, 5, 14, 14), mask(5, 5, 14, 14, .9)],
                                   [SamMaskCandidate(((5, 5), (10, 10), (14, 14)), .9)]])
def test_box_rejects_empty_distant_merged_ambiguous_and_degenerate_masks(masks):
    prepared = PreparedSamInput(SamImageGeometry(40, 40, 0, 0, 40, 40, 40, 40), bytes(40*40*3), "RGB", {})
    result = predict_sam_box("job", prepared, (5, 5, 15, 15), Gateway(masks))
    assert not result.candidates
    assert result.default_index is None
    assert result.warnings


def test_box_split_uses_two_full_scan_requests_and_existing_geometry_validation():
    prepared = PreparedSamInput(SamImageGeometry(60, 40, 0, 0, 60, 40, 60, 40), bytes(60*40*3), "RGB", {})
    first, second = mask(10, 10, 19, 19), mask(21, 10, 30, 19)
    original = SegmentationCandidate.create(job_id="job", source="sam", confidence=.9,
                                             contour_points=mask(10, 10, 30, 19).contour_points)
    gateway = Gateway([first, second])
    args = dict(job_id="job", parent=original, prepared=prepared, gateway=gateway,
                analyzer=OpenCvSplitGeometryAnalyzer(), policy=SplitValidationPolicy(manual_minimum_area_px=10))
    boxes = ((10, 10, 20, 20), (21, 10, 31, 20))
    result = predict_sam_box_split(boxes=boxes, **args)
    assert gateway.calls == [(prepared, box) for box in boxes]
    assert result.validation.valid
    assert result.anchors is None
    assert tuple(child.contour_points for child in result.children) == (first.contour_points, second.contour_points)
    assert all(child.source == "sam_split" for child in result.children)
    assert result.validation.metrics["child_iou"] == 0
    # Distinct but almost identical boxes can select the same mask; the split must fail.
    gateway.masks = [first]
    with pytest.raises(SplitPredictionFailure, match="duplicate or unusable"):
        predict_sam_box_split(boxes=(boxes[0], (9, 10, 20, 20)), **args)
