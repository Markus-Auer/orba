from types import SimpleNamespace

import pytest

from orba.application.alignment_ports import AlignmentCancelled, CancellationToken
from orba.application.manage_protein_analysis import RunProteinAnalysis
from orba.domain.protein_analysis import ProteinAnalysisSettings


def test_explicit_run_captures_settings_computes_and_publishes_one_snapshot():
    events, snapshot, result = [], object(), object()
    def capture(image_id, job_id, settings, **options):
        events.append(('capture', image_id, job_id, settings, options)); return snapshot
    def compute(source, settings, cancel, progress):
        assert source is snapshot
        events.append(('compute',)); return result
    def publish(source, run, cancel):
        assert source is snapshot and run is result
        events.append(('publish',)); return result
    settings = ProteinAnalysisSettings(representation="rendered_luminance")
    handler = RunProteinAnalysis(SimpleNamespace(capture=capture, publish=publish), SimpleNamespace(compute=compute))
    assert handler.handle('image', 'job', settings, acknowledge_outdated=True) is result
    assert [event[0] for event in events] == ['capture', 'compute', 'publish']
    assert events[0][4]['acknowledge_outdated']


def test_cancellation_after_compute_does_not_publish():
    cancel = CancellationToken()
    def compute(*args):
        cancel.cancel(); return object()
    store = SimpleNamespace(capture=lambda *a, **k: object(), publish=lambda *a: pytest.fail('Cancelled result published'))
    with pytest.raises(AlignmentCancelled):
        RunProteinAnalysis(store, SimpleNamespace(compute=compute)).handle('image', 'job', ProteinAnalysisSettings(), cancel=cancel)


def test_fatal_computation_failure_does_not_publish():
    def compute(*args):
        raise ValueError('unreadable intensity')
    store = SimpleNamespace(capture=lambda *a, **k: object(), publish=lambda *a: pytest.fail('Failed result published'))
    with pytest.raises(ValueError, match='intensity'):
        RunProteinAnalysis(store, SimpleNamespace(compute=compute)).handle('image', 'job', ProteinAnalysisSettings())
