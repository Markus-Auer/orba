from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from orba.application.prepare_sam_input import PreparedSamInput, SamImageGeometry
from orba.application.sam_ports import SamMaskCandidate, SamPointPrediction, SamServerUnavailableError
from orba.application.segmentation_corrections import (
    SplitPredictionCancelled, SplitPredictionFailure, SplitSeedHypothesis,
    SplitSeedSuggestion, SplitValidationPolicy, predict_sam_split, predict_automatic_sam_split,
)
from orba.domain.segmentation import SegmentationCandidate, polygon_area
from orba.infrastructure.split_geometry import OpenCvSplitGeometryAnalyzer


FIRST = ((10, 10), (29, 10), (29, 30), (10, 30))
SECOND = ((31, 10), (50, 10), (50, 30), (31, 30))
ANCHORS = ((18., 20.), (42., 20.))


def prepared():
    return PreparedSamInput(SamImageGeometry(80, 60, 0, 0, 80, 60, 80, 60),
                            bytes(80*60*3), "RGB", {"roi_mode": "full_image"})


def parent():
    return SegmentationCandidate.create(job_id="job", source="sam", confidence=.9,
        contour_points=((10, 10), (50, 10), (50, 30), (10, 30)))


class Gateway:
    def __init__(self, responses=None):
        self.calls = []
        self.responses = responses or (
            SamPointPrediction("unlisted-model", (SamMaskCandidate(FIRST, .2, 420),), 0),
            SamPointPrediction("unlisted-model", (SamMaskCandidate(SECOND, .1, 420),), 0),
        )

    def segment_points(self, prepared, points, *, multimask_output=True):
        self.calls.append((points, multimask_output))
        return self.responses[(len(self.calls)-1) % len(self.responses)]


def predict(gateway=None, **kwargs):
    return predict_sam_split(job_id="job", parent=parent(), prepared=prepared(), anchors=ANCHORS,
        gateway=gateway or Gateway(), analyzer=OpenCvSplitGeometryAnalyzer(), **kwargs)


def automatic(gateway=None, suggestion=None, **kwargs):
    return predict_automatic_sam_split(job_id="job", parent=parent(), prepared=prepared(),
        gateway=gateway or Gateway(), analyzer=OpenCvSplitGeometryAnalyzer(),
        suggestion=suggestion or SplitSeedSuggestion(ANCHORS), **kwargs)


def test_reciprocal_multimask_requests_produce_automatic_candidates_without_calibration():
    gateway = Gateway()
    result = automatic(gateway)
    assert result.prediction.validation.valid
    assert result.prediction.method == "automatic"
    assert result.request_count == len(gateway.calls) == 2
    assert all(multimask for _, multimask in gateway.calls)
    assert [[p.label for p in points] for points, _ in gateway.calls] == [[1, 0], [1, 0]]
    assert result.prediction.children[0].candidate_id != result.prediction.children[1].candidate_id
    assert all(child.source == "sam_split" for child in result.prediction.children)


def test_multimask_selection_skips_duplicate_defaults_and_ranks_usable_pairs():
    gateway = Gateway((
        SamPointPrediction("test", (SamMaskCandidate(FIRST, .95), SamMaskCandidate(SECOND, .7)), 0),
        SamPointPrediction("test", (SamMaskCandidate(FIRST, .99), SamMaskCandidate(SECOND, .8)), 0),
    ))
    result = predict(gateway)
    assert result.children[0].contour_points == FIRST
    assert result.children[1].contour_points == SECOND
    assert [m["proposal_index"] for m in result.prompt_metadata] == [0, 1]


def test_manual_split_prefers_parent_fit_over_higher_model_scores():
    smaller_first = ((12, 12), (25, 12), (25, 24), (12, 24))
    smaller_second = ((35, 12), (47, 12), (47, 24), (35, 24))
    gateway = Gateway((
        SamPointPrediction("test", (SamMaskCandidate(smaller_first, .99), SamMaskCandidate(FIRST, .5)), 0),
        SamPointPrediction("test", (SamMaskCandidate(smaller_second, .99), SamMaskCandidate(SECOND, .5)), 0),
    ))

    result = predict(gateway, policy=SplitValidationPolicy(manual_minimum_area_px=100))

    assert result.method == "manual"
    assert tuple(child.contour_points for child in result.children) == (FIRST, SECOND)
    assert result.validation.metrics["prompt_agreement"] == 4
    assert result.validation.metrics["minimum_child_area_px"] == 100


@pytest.mark.parametrize("contours", [
    (FIRST, ((41, 19), (43, 19), (43, 21), (41, 21))),
    (SECOND, FIRST),
    (((10, 10), (17, 10), (17, 30), (10, 30)), SECOND),
    (((10, 10), (50, 10), (50, 30), (10, 30)), SECOND),
    (FIRST, FIRST),
])
def test_manual_split_rejects_fragments_duplicates_and_prompt_mismatches(contours):
    # The server area includes all foreground, including any omitted components.
    gateway = Gateway(tuple(SamPointPrediction(
        "test", (SamMaskCandidate(contour, .99, 500),), 0
    ) for contour in contours))

    with pytest.raises(SplitPredictionFailure, match="duplicate or unusable"):
        predict(gateway, policy=SplitValidationPolicy(manual_minimum_area_px=100))
    assert len(gateway.calls) == 2


def test_manual_split_accepts_unequal_children_outside_the_parent():
    larger_first = ((4, 4), (30, 4), (30, 30), (4, 30))
    gateway = Gateway(tuple(SamPointPrediction(
        "test", (SamMaskCandidate(contour, .1),), 0
    ) for contour in (larger_first, SECOND)))

    result = predict(gateway, policy=SplitValidationPolicy(manual_minimum_area_px=380))

    assert result.validation.metrics["union_excess"] > 0
    assert result.validation.metrics["first_child_unique_parent_area_px"] >= 380
    assert result.validation.metrics["second_child_unique_parent_area_px"] >= 380
    assert tuple(child.area_px for child in result.children) == (676, 380)


def test_manual_split_rejects_detached_child_above_minimum_area():
    detached = ((54, 10), (70, 10), (70, 30), (54, 30))
    gateway = Gateway(tuple(SamPointPrediction(
        "test", (SamMaskCandidate(contour, .9),), 0
    ) for contour in (FIRST, detached)))

    with pytest.raises(SplitPredictionFailure, match="unusable"):
        predict_sam_split(job_id="job", parent=parent(), prepared=prepared(),
            anchors=(ANCHORS[0], (60., 20.)), gateway=gateway,
            analyzer=OpenCvSplitGeometryAnalyzer(),
            policy=SplitValidationPolicy(manual_minimum_area_px=100))
    assert len(gateway.calls) == 2


@pytest.mark.parametrize("minimum_area, accepted", [(231, True), (232, False)])
def test_manual_split_counts_only_parent_pixels_exclusive_to_each_child(minimum_area, accepted):
    first = ((10, 10), (39, 10), (39, 30), (10, 30))
    second = ((35, 10), (70, 10), (70, 30), (35, 30))
    gateway = Gateway(tuple(SamPointPrediction(
        "test", (SamMaskCandidate(contour, .9),), 0
    ) for contour in (first, second)))
    args = dict(job_id="job", parent=parent(), prepared=prepared(),
                anchors=(ANCHORS[0], (58., 20.)), gateway=gateway,
                analyzer=OpenCvSplitGeometryAnalyzer(),
                policy=SplitValidationPolicy(manual_minimum_area_px=minimum_area))

    if accepted:
        prediction = predict_sam_split(**args)
        assert prediction.validation.metrics["second_child_unique_parent_area_px"] == 231
    else:
        with pytest.raises(SplitPredictionFailure, match="unusable"):
            predict_sam_split(**args)


def test_manual_split_rejects_pair_that_adds_more_outside_area_than_parent_area():
    oversized = ((31, 0), (79, 0), (79, 59), (31, 59))
    gateway = Gateway((
        SamPointPrediction("test", (SamMaskCandidate(FIRST, .9),), 0),
        SamPointPrediction("test", (SamMaskCandidate(oversized, .9),), 0),
    ))

    with pytest.raises(SplitPredictionFailure, match="unusable"):
        predict(gateway, policy=SplitValidationPolicy(manual_minimum_area_px=100))
    assert len(gateway.calls) == 2


def test_manual_split_rejects_near_duplicates_even_when_prompts_agree():
    first = ((10, 10), (47, 10), (47, 30), (10, 30))
    second = ((13, 10), (50, 10), (50, 30), (13, 30))
    gateway = Gateway(tuple(SamPointPrediction(
        "test", (SamMaskCandidate(contour, .9),), 0
    ) for contour in (first, second)))

    with pytest.raises(SplitPredictionFailure, match="duplicate"):
        predict_sam_split(job_id="job", parent=parent(), prepared=prepared(),
            anchors=((11., 20.), (49., 20.)), gateway=gateway,
            analyzer=OpenCvSplitGeometryAnalyzer(),
            policy=SplitValidationPolicy(manual_minimum_area_px=0))


def test_manual_split_rejects_two_source_anchors_in_one_prepared_pixel():
    source = PreparedSamInput(SamImageGeometry(200, 140, 20, 10, 160, 120, 80, 60),
                              bytes(80*60*3), "RGB", {})
    gateway = Gateway()
    with pytest.raises(ValueError, match="different point"):
        predict_sam_split(job_id="job", parent=parent(), prepared=source,
            anchors=((56., 50.), (57., 51.)), gateway=gateway,
            analyzer=OpenCvSplitGeometryAnalyzer(),
            policy=SplitValidationPolicy(manual_minimum_area_px=100))
    assert not gateway.calls


def test_low_coverage_quality_overlap_and_topology_warnings_do_not_block_saving():
    first = ((12, 12), (22, 12), (22, 22), (12, 22))
    second = ((17, 12), (27, 12), (27, 22), (17, 22))
    warning = "Only the largest exterior contour is represented; holes or disconnected regions are omitted."
    gateway = Gateway(tuple(SamPointPrediction("test", (SamMaskCandidate(c, 0),), 0, (warning,))
                            for c in (first, second)))
    result = predict(gateway)
    assert result.validation.valid
    assert result.validation.metrics["parent_coverage"] < .3
    assert result.validation.metrics["overlap_of_smaller_child"] > .4
    assert all(m["warnings"] == [warning] for m in result.prompt_metadata)
    assert all(c.area_px == polygon_area(c.contour_points) for c in result.children)


@pytest.mark.parametrize("contour", [(), ((1, 1), (2, 2), (3, 3)),
    ((1, 1), (1, 1), (1, 1)), ((-1, 1), (20, 1), (20, 20)),
    ((1, 1), (80, 1), (20, 20)), ((1, 1), (float('nan'), 1), (20, 20))])
def test_invalid_first_mask_stops_without_requesting_second_child(contour):
    gateway = Gateway((SamPointPrediction("test", (SamMaskCandidate(contour, .9),), 0),))
    with pytest.raises(SplitPredictionFailure):
        predict(gateway)
    assert len(gateway.calls) == 1


def test_invalid_alternative_does_not_hide_usable_mask():
    bad = SamMaskCandidate(((1, 1), (2, 2), (3, 3)), .99)
    gateway = Gateway(tuple(SamPointPrediction("test", (bad, SamMaskCandidate(c, .1)), 0)
                            for c in (FIRST, SECOND)))
    result = predict(gateway)
    assert result.validation.valid
    assert all(m["proposal_index"] == 1 for m in result.prompt_metadata)


def test_empty_masks_fail_without_requesting_second_child():
    gateway = Gateway((SamPointPrediction("test", (), None),))
    with pytest.raises(SplitPredictionFailure) as error:
        predict(gateway)
    assert error.value.request_count == len(gateway.calls) == 1


@pytest.mark.parametrize("second", [FIRST, ((11, 10), (30, 10), (30, 30), (11, 30))])
def test_identical_and_near_duplicate_masks_are_rejected(second):
    gateway = Gateway(tuple(SamPointPrediction("test", (SamMaskCandidate(c, .9),), 0)
                            for c in (FIRST, second)))
    with pytest.raises(SplitPredictionFailure, match="duplicate"):
        predict(gateway)


@pytest.mark.parametrize("minimum_area", [None, 100])
def test_source_mapping_uses_original_coordinates_without_clipping(minimum_area):
    source = PreparedSamInput(SamImageGeometry(200, 140, 20, 10, 160, 120, 80, 60),
                              bytes(80*60*3), "RGB", {})
    gateway = Gateway()
    source_parent = SegmentationCandidate.create(
        job_id="job", source="sam", confidence=.9,
        contour_points=tuple(source.geometry.map_point_to_original(p) for p in parent().contour_points),
    )
    result = predict_sam_split(job_id="job", parent=source_parent, prepared=source,
        anchors=((56., 50.), (104., 50.)), gateway=gateway, analyzer=OpenCvSplitGeometryAnalyzer(),
        policy=SplitValidationPolicy(manual_minimum_area_px=minimum_area))
    assert result.children[0].contour_points == ((40, 30), (78, 30), (78, 70), (40, 70))
    assert [[(p.x, p.y, p.label) for p in points] for points, _ in gateway.calls] == [
        [(18., 20., 1), (42., 20., 0)],
        [(42., 20., 1), (18., 20., 0)],
    ]
    assert result.children[0].area_px == 1520


def test_seed_proposals_include_flat_and_scan_boundary_candidates():
    analyzer = OpenCvSplitGeometryAnalyzer()
    for contour in [((10, 10), (50, 10), (50, 30), (10, 30)),
                    ((0, 5), (20, 5), (20, 20), (0, 20))]:
        candidate = replace(parent(), contour_points=contour)
        suggestion = analyzer.suggest_seeds(candidate, prepared())
        assert suggestion.proposals
        assert suggestion.anchors[0] != suggestion.anchors[1]
        assert all(prepared().geometry.contains_original_point(p) for p in suggestion.anchors)


@pytest.mark.skipif(
    not (Path(__file__).parents[1] / "fixtures/splits/reported_pair.json").is_file(),
    reason="Recorded AFM crop is unavailable in the publication repository",
)
def test_image_trough_proposals_precede_axis_fallback_on_reported_pair():
    import base64
    import zlib
    fixture = json.loads((Path(__file__).parents[1]/"fixtures/splits/reported_pair.json").read_text())
    value = fixture['parent']
    value['created_at'] = datetime.fromisoformat(value['created_at'])
    value['contour_points'] = tuple(map(tuple, value['contour_points']))
    crop = fixture['prepared_crop']
    pixels = np.zeros((514, 514, 3), np.uint8)
    left, top = crop['source_origin'][0]-33, crop['source_origin'][1]-30
    width, height = crop['size']
    pixels[top:top+height, left:left+width] = np.frombuffer(
        zlib.decompress(base64.b64decode(crop['rgb_zlib_base64'])), np.uint8).reshape(height, width, 3)
    source = PreparedSamInput(SamImageGeometry(655, 544, 33, 30, 514, 514, 514, 514), pixels.tobytes(), "RGB", {})
    suggestion = OpenCvSplitGeometryAnalyzer().suggest_seeds(SegmentationCandidate(**value), source)
    assert suggestion.proposals[0].source == 'image_trough'
    assert suggestion.anchors[0][1] < 380 < suggestion.anchors[1][1]


@pytest.mark.skipif(
    not all((Path(__file__).parents[1] / "fixtures/splits" / name).is_file()
            for name in ("reported_pair.json", "reported_sam2.json")),
    reason="Recorded AFM geometry and SAM2 responses are unavailable in the publication repository",
)
def test_recorded_real_sam_pair_is_usable_despite_coverage_and_topology_warning():
    fixtures = Path(__file__).parents[1]/"fixtures/splits"
    value = json.loads((fixtures/'reported_pair.json').read_text())['parent']
    value['created_at'] = datetime.fromisoformat(value['created_at'])
    value['contour_points'] = tuple(map(tuple, value['contour_points']))
    original = SegmentationCandidate(**value)
    recorded = json.loads((fixtures/'reported_sam2.json').read_text())
    responses = tuple(SamPointPrediction('test', tuple(SamMaskCandidate(
        tuple(map(tuple, m['contour_points'])), m['confidence'], m['area_px']) for m in call['masks']),
        0, tuple(call['warnings'])) for call in recorded['calls'])
    result = predict_sam_split(job_id=original.job_id, parent=original,
        prepared=PreparedSamInput(SamImageGeometry(655, 544, 33, 30, 514, 514, 514, 514), bytes(514*514*3), 'RGB', {}),
        anchors=tuple(map(tuple, recorded['anchors'])), gateway=Gateway(responses), analyzer=OpenCvSplitGeometryAnalyzer())
    assert result.validation.valid
    assert result.validation.metrics['parent_coverage'] == pytest.approx(.8594, abs=.001)


def test_bounded_hypotheses_deduplicate_stop_on_success_and_do_not_retry_service_failures():
    hypothesis = SplitSeedHypothesis(ANCHORS, 'test')
    gateway = Gateway()
    assert automatic(gateway, SplitSeedSuggestion(ANCHORS, hypotheses=(hypothesis, hypothesis))).request_count == 2
    duplicate = SamPointPrediction('test', (SamMaskCandidate(FIRST, .9),), 0)
    gateway = Gateway((duplicate,))
    hypotheses = tuple(SplitSeedHypothesis(((18.+i, 20.), (42., 20.)), 'test') for i in range(5))
    result = automatic(gateway, SplitSeedSuggestion(ANCHORS, hypotheses=hypotheses))
    assert result.prediction is None
    assert result.request_count == len(gateway.calls) == 6
    class FailingGateway(Gateway):
        def segment_points(self, *args, **kwargs):
            super().segment_points(*args, **kwargs)
            raise SamServerUnavailableError()
    gateway = FailingGateway()
    with pytest.raises(SplitPredictionFailure) as error:
        automatic(gateway)
    assert error.value.request_count == len(gateway.calls) == 1


@pytest.mark.parametrize('cancel_after', [1, 2])
def test_cancellation_during_either_child_stops_further_requests_and_discards_results(cancel_after):
    cancelled = Event()
    class CancellingGateway(Gateway):
        def segment_points(self, *args, **kwargs):
            value = super().segment_points(*args, **kwargs)
            if len(self.calls) == cancel_after:
                cancelled.set()
            return value
    gateway = CancellingGateway()
    with pytest.raises(SplitPredictionFailure) as error:
        automatic(gateway, cancelled=cancelled.is_set)
    assert isinstance(error.value.error, SplitPredictionCancelled)
    assert error.value.request_count == len(gateway.calls) == cancel_after
