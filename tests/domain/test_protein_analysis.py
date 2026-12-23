import pytest

from orba.domain.protein_analysis import ProteinAnalysisSettings, SiteMeasurement


@pytest.mark.parametrize("valid,bright,reason,ratio", [
    (100, 100, None, 1.), (90, 0, None, 0.), (100, 75, None, .75),
    (89, 75, "insufficient_site_coverage", None), (0, 0, "insufficient_site_coverage", None),
])
def test_score_and_coverage_are_derived_from_counts(valid, bright, reason, ratio):
    m = SiteMeasurement("site", 5, 1, 2, 100, valid, bright, valid-bright, reason)
    assert m.coverage == valid/100 and m.score == ratio


@pytest.mark.parametrize("counts", [(9, 10, 5, 5), (10, 10, 3, 6), (10, 10, -1, 11),
                                    (10, 8, 8, 0), (10, 10, 1, None)])
def test_inconsistent_measurements_rejected(counts):
    with pytest.raises(ValueError):
        SiteMeasurement("site", 2, 0, 0, *counts)


def test_unknown_threshold_and_unmappable_site_have_distinct_support():
    flat = SiteMeasurement("site", 2, 0, 0, 13, 13, reason="uniform_corrected_body")
    missing = SiteMeasurement("site", 2, reason="missing_or_unusable_alignment")
    assert flat.score is missing.score is flat.bright_pixels is None
    assert flat.coverage == 1 and missing.coverage is None


def test_unsupported_representation():
    with pytest.raises(ValueError):
        ProteinAnalysisSettings(representation="height")
