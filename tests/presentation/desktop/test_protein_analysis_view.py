import json
import threading
import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsSimpleTextItem
from PySide6.QtWidgets import QFileDialog, QMessageBox

from orba.domain.protein_analysis import ProteinAnalysisSettings
from orba.presentation.desktop.composition import compose_desktop


def idle(desk, qtbot):
    p = desk.protein_analysis_presenter
    qtbot.waitUntil(lambda: not p.busy and not p.executor.is_active and not p.preview_executor.is_active
                   and not p.pending_reload, timeout=20000)


@pytest.fixture
def protein_desktop(protein_project, qapp, qtbot):
    service, _, image, _, _ = protein_project
    desk = compose_desktop(qapp, database_path=service.store.path, artifact_root=service.store.artifact_root)
    qtbot.addWidget(desk.window, before_close_func=lambda _: desk.shutdown())
    assert desk.attempt_default_project_connection()
    desk.presenter.image_selected(image.image_id)
    desk.window.resize(1400, 950); desk.window.show()
    view = desk.window.protein_analysis_view
    assert view.tabs.currentWidget() is view.automatic_occupancy
    view.tabs.setCurrentWidget(view.baseline_page)
    desk.window.center_tabs.setCurrentIndex(3)
    idle(desk, qtbot)
    yield desk
    desk.shutdown(); desk.window.close()


def run(desk, qtbot):
    desk.window.protein_analysis_view.run_button.click()
    idle(desk, qtbot)
    assert desk.protein_analysis_presenter.saved_run is not None, desk.window.protein_analysis_view.status.text()


def test_explicit_run_matrix_selection_overlay_and_saved_reopen(protein_desktop, protein_project, qtbot):
    desk = protein_desktop
    p, v = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    assert desk.window.center_tabs.tabText(3) == 'Particle Analysis'
    assert p.saved_run is None
    assert v.run_button.isEnabled()
    run(desk, qtbot)
    analysis_id = p.saved_run.analysis_id
    assert v.matrix.rowCount() == 2 and v.matrix.columnCount() == 3
    assert v.matrix.horizontalHeaderItem(2).text() == 'Site 7 evidence'
    assert v.canvas.layers['expected_footprints'] and not v.canvas.layers['bright_pixels']
    assert not hasattr(v, 'regions')
    assert p.preview is not None
    # Independent pixel-center oracle: pixmap cell (.5,.5) is source crop origin.
    from orba.domain.alignment import RigidTransform
    geometry = next(c for c in p.saved_run.manifest['candidates'] if c['candidate_id'] == p.selected_candidate)
    expected = RigidTransform(**geometry['transform']).apply(p.preview[1])
    pixmap = next(item for item in v.canvas.scene().items() if isinstance(item, QGraphicsPixmapItem))
    projected = pixmap.mapToScene(QPointF(.5, .5))
    assert (projected.x(), projected.y()) == pytest.approx(expected)
    label = next(item for item in v.canvas.scene().items() if isinstance(item, QGraphicsSimpleTextItem))
    before = label.deviceTransform(v.canvas.viewportTransform()).mapRect(label.boundingRect()).size()
    v.canvas.scale(2, 2)
    after = label.deviceTransform(v.canvas.viewportTransform()).mapRect(label.boundingRect()).size()
    assert (before.width(), before.height()) == pytest.approx((after.width(), after.height()))
    v.matrix.setCurrentCell(1, 2)
    idle(desk, qtbot)
    assert p.selected_candidate == p.saved_run.candidates[1].candidate_id

    assert p.selected_site == p.saved_run.manifest['sites'][1]['site_id']
    assert 'Site 7' in v.selection_status.text()
    assert 'Orientation uncertain' in v.selection_status.text()
    desk.window.center_tabs.setCurrentIndex(0)
    desk.window.center_tabs.setCurrentIndex(3)
    idle(desk, qtbot)
    assert p.saved_run.analysis_id == analysis_id
    assert len(p.state.runs) == 1


def test_radius_edit_cross_tab_uses_saved_definition_and_explains_mismatch(protein_desktop, qtbot):
    desk = protein_desktop
    run(desk, qtbot)
    original = desk.protein_analysis_presenter.saved_run
    sid = original.manifest['sites'][0]['site_id']
    desk.window.center_tabs.setCurrentIndex(2)
    shape = desk.shape_reference_presenter
    qtbot.waitUntil(lambda: shape.state is not None and not shape.busy and not shape.saving
        and not shape.executor.is_active and not shape.pending_reload, timeout=15000)
    shape.select(sid)
    view = desk.window.shape_reference_view
    view.radius.setValue(1)
    view.save.click()
    qtbot.waitUntil(lambda: not shape.saving and not shape.dirty, timeout=15000)
    desk.window.center_tabs.setCurrentIndex(3)
    idle(desk, qtbot)
    assert desk.protein_analysis_presenter.state.currentness == 'outdated'
    run(desk, qtbot)
    p = desk.protein_analysis_presenter
    site = next(s for s in p.saved_run.manifest['sites'] if s['site_id'] == sid)
    assert site['radius'] == 1
    assert next(s for s in original.manifest['sites'] if s['site_id'] == sid)['radius'] == 5
    candidate = p.saved_run.candidates[0]
    measurement = next(m for m in candidate.measurements if m.site_id == sid)
    assert measurement.score == 1 and measurement.valid_pixels == 5
    assert candidate.diagnostics['threshold'] == original.candidates[0].diagnostics['threshold']
    p.select_candidate(candidate.candidate_id)
    p.select_site(sid)
    assert '5 of 5 valid pixels bright' in desk.window.protein_analysis_view.selection_status.text()
    assert desk.window.protein_analysis_view.canvas.layers['expected_footprints']


def test_unreviewed_provisional_results_are_visible_and_exportable(protein_desktop, qtbot, tmp_path, monkeypatch):
    import csv
    from dataclasses import replace
    from orba.infrastructure.sqlalchemy_alignment_repository import SqlAlchemyAlignmentRepository
    desk = protein_desktop
    p, v = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    with p.service.store._session(write=True) as session:
        repo = SqlAlchemyAlignmentRepository(session)
        collection = repo.get(p.context[2])
        for row in collection.alignments:
            repo.save_alignment(replace(row, quality='ambiguous', revision=row.revision+1))
    monkeypatch.setattr(p.service, 'save_reviews', lambda *_a, **_k: pytest.fail('No review action is required'))
    monkeypatch.setattr(QMessageBox, 'exec', lambda *_a: pytest.fail('No review dialog'))
    run(desk, qtbot)
    saved = p.saved_run
    assert all(c.orientation_required for c in saved.candidates)
    assert not saved.orientation_reviews
    for row, candidate in enumerate(saved.candidates):
        assert v.matrix.item(row, 0).data(Qt.ItemDataRole.UserRole) == candidate.candidate_id
        for column, site in enumerate(saved.manifest['sites'], 1):
            measurement = next(m for m in candidate.measurements if m.site_id == site['site_id'])
            assert v.matrix.item(row, column).text() == f'{measurement.score:.4f}'
            assert v.matrix.item(row, column).data(Qt.ItemDataRole.UserRole) == site['site_id']
    assert 'scores provisional' in v.selection_status.text()
    assert not v.canvas.layers['bright_pixels']
    labels = [i.text() for i in v.canvas.scene().items() if isinstance(i, QGraphicsSimpleTextItem)]
    assert set(labels) == {'1', '7'}
    destination = tmp_path/'provisional.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(destination), 'CSV'))
    v.export.click(); idle(desk, qtbot)
    details = list(csv.DictReader((tmp_path/'provisional.details.csv').open()))
    assert all(r['orientation_required'] == 'True' and r['orientation_acknowledged'] == 'False' for r in details)
    metadata = json.loads((tmp_path/'provisional.metadata.json').read_text())
    assert all(site['measured'] == len(saved.candidates) for site in metadata['summary']['sites'].values())
    matrix = list(csv.DictReader(destination.open()))
    for exported, candidate in zip(matrix, saved.candidates):
        assert exported['candidate_id'] == candidate.candidate_id
        for site in saved.manifest['sites']:
            measurement = next(m for m in candidate.measurements if m.site_id == site['site_id'])
            assert exported[f"site_{site['number']}_score"] == f'{measurement.score:.6f}'
    v.next.click(); v.refresh.click(); idle(desk, qtbot)
    assert p.saved_run == saved and v.export.isEnabled()


def test_removed_controls_and_defaults_with_historical_custom_settings(protein_desktop, qtbot):
    desk = protein_desktop
    p, v = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    for name in ('advanced', 'review_mode', 'reveal', 'assessment', 'note', 'orientation',
                 'save_reviews', 'discard_reviews', 'use_saved_settings', 'minimum_sigma'):
        assert not hasattr(v, name)
    custom = ProteinAnalysisSettings()
    historical = p.service.run(p.context[1], p.context[2], custom)
    p.refresh(historical.analysis_id); idle(desk, qtbot)
    assert p.saved_run.settings == custom
    assert v.canvas.layers['expected_footprints'][0].rect().width() == 10
    run(desk, qtbot)
    assert p.saved_run.settings == ProteinAnalysisSettings()
    assert p.saved_run.analysis_id != historical.analysis_id
    assert p.service.store.get(historical.analysis_id).settings == custom
    assert v.canvas.layers['expected_footprints'][0].rect().width() == 10


def test_actual_export_action_writes_matrix_details_and_metadata(protein_desktop, qtbot, tmp_path, monkeypatch):
    desk = protein_desktop
    run(desk, qtbot)
    destination = tmp_path/'scores.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(destination), 'CSV'))
    desk.window.protein_analysis_view.export.click(); idle(desk, qtbot)
    assert destination.exists()
    metadata = json.loads((tmp_path/'scores.metadata.json').read_text())
    assert metadata['analysis_id'] == desk.protein_analysis_presenter.saved_run.analysis_id
    assert metadata['calibration_state'] == 'uncalibrated'
    assert (tmp_path/'scores.details.csv').exists()


def test_worker_cancellation_preserves_run_and_gui_heartbeat(protein_desktop, qtbot, monkeypatch):
    desk = protein_desktop
    run(desk, qtbot)
    p, v = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    accepted = p.saved_run.analysis_id
    entered = threading.Event()
    def slow(snapshot, settings, cancel, progress):
        entered.set()
        while not cancel._event.wait(.01):
            progress(0, 100, 'Synthetic cancellation checkpoint')
        cancel.check()
    monkeypatch.setattr(p.service.processor, 'compute', slow)
    heartbeats = []
    timer = QTimer(); timer.timeout.connect(lambda: heartbeats.append(1)); timer.start(10)
    v.run_button.click()
    qtbot.waitUntil(entered.is_set)
    qtbot.waitUntil(lambda: len(heartbeats) >= 3)
    v.cancel.click(); idle(desk, qtbot); timer.stop()
    assert p.saved_run.analysis_id == accepted
    assert len(p.service.load(p.context[1], p.context[2]).runs) == 1


def test_historical_reviews_are_preserved_without_an_editor(protein_desktop, qtbot, tmp_path, monkeypatch):
    desk = protein_desktop
    run(desk, qtbot)
    p, v = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    original = p.saved_run
    candidate = original.candidates[1]
    reviewed = p.service.save_reviews(original.analysis_id, expected_revision=0,
        assessments=[dict(candidate_id=candidate.candidate_id, site_id=original.manifest['sites'][0]['site_id'],
                          assessment='absent', note='historical', unblinded=True)],
        orientations=[dict(candidate_id=candidate.candidate_id, acknowledged=True)])
    p.refresh(); idle(desk, qtbot)
    assert p.saved_run == reviewed
    assert [(m.score, m.coverage) for c in original.candidates for m in c.measurements] == [
        (m.score, m.coverage) for c in reviewed.candidates for m in c.measurements]
    destination = tmp_path/'reviewed.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(destination), 'CSV'))
    v.export.click(); idle(desk, qtbot)
    metadata = json.loads((tmp_path/'reviewed.metadata.json').read_text())
    assert metadata['assessments'][0]['note'] == 'historical'
    assert metadata['orientation_reviews'][0]['acknowledged'] is True
    desk.window.center_tabs.setCurrentIndex(0)
    desk.window.center_tabs.setCurrentIndex(3)
    idle(desk, qtbot)
    assert p.saved_run == reviewed


def test_late_job_results_cannot_replace_new_context(protein_desktop, qtbot, monkeypatch):
    desk = protein_desktop
    run(desk, qtbot)
    p = desk.protein_analysis_presenter
    started, release = threading.Event(), threading.Event()
    original = p.service.load
    def delayed(*args, **kwargs):
        started.set(); release.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(p.service, 'load', delayed)
    p.refresh(); qtbot.waitUntil(started.is_set)
    p.set_context(None, None, None)
    release.set(); idle(desk, qtbot)
    assert p.saved_run is None


def test_context_switch_during_preview_retries_current_candidate(protein_desktop, qtbot, monkeypatch):
    desk = protein_desktop
    run(desk, qtbot)
    p = desk.protein_analysis_presenter
    analysis_id = p.saved_run.analysis_id
    context = p.context
    result = desk.presenter._current_segmentation_result
    import orba.presentation.desktop.protein_analysis_presenter as module
    original = module.render_candidate
    started, release = threading.Event(), threading.Event()
    def delayed(*args):
        started.set(); release.wait(5)
        return original(*args)
    monkeypatch.setattr(module, 'render_candidate', delayed)
    p.request_preview(); qtbot.waitUntil(started.is_set)
    p.set_context(None, None, None)
    p.set_context(context[0], context[1], result)
    qtbot.waitUntil(lambda: p.saved_run is not None and not p.busy)
    release.set(); idle(desk, qtbot)
    assert p.saved_run.analysis_id == analysis_id
    assert p.preview is not None


def test_image_without_segmentation_shows_color_notice_but_cannot_run(protein_desktop, qtbot, tmp_path):
    from PIL import Image
    from orba.infrastructure.project_database import register_image_in_existing_project
    desk = protein_desktop
    p, v = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    path = tmp_path / 'rendered.png'
    Image.new('RGBA', (32, 24), (100, 60, 20, 255)).save(path)
    image = register_image_in_existing_project(p.context[0], path)
    p.set_context(p.context[0], image.image_id, None)
    idle(desk, qtbot)
    assert p.state.source_info.representation == 'rendered_luminance'
    assert 'not AFM height' in v.representation_note.text()
    assert not v.run_button.isEnabled()
    assert p.state.prerequisite_error
    assert p.saved_run is None


@pytest.mark.parametrize('protein_project', ['rgb'], indirect=True)
def test_color_notice_preserves_measurements_and_truthful_provenance(protein_desktop, qtbot, monkeypatch):
    desk = protein_desktop
    p, v = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    assert p.state.source_info.representation == 'rendered_luminance'
    assert 'not AFM height' in v.representation_note.text() and v.representation_note.isVisible()
    monkeypatch.setattr(QMessageBox, 'exec', lambda *_a: pytest.fail('Color analysis uses a notice'))
    settings = ProteinAnalysisSettings(representation='rendered_luminance')
    historical = p.service.run(p.context[1], p.context[2], settings, rendered_luminance_acknowledged=True)
    run(desk, qtbot)
    saved = p.saved_run
    assert saved.manifest['desktop_rendered_luminance_acknowledged'] is False
    assert saved.settings == historical.settings
    assert saved.input_fingerprint == historical.input_fingerprint
    assert saved.candidates == historical.candidates
    assert p.service.store.get(historical.analysis_id).manifest['desktop_rendered_luminance_acknowledged'] is True
    run(desk, qtbot)
    assert p.saved_run.manifest['desktop_rendered_luminance_acknowledged'] is False
    assert len(p.state.runs) == 3


def test_tab_return_reuses_validated_representation_and_preview(protein_desktop, qtbot, monkeypatch):
    from PIL import Image
    desk = protein_desktop
    run(desk, qtbot)
    p = desk.protein_analysis_presenter
    preview, info = p.preview, p.state.source_info
    assert preview is not None and info is not None
    import orba.infrastructure.candidate_crops as source_module
    with monkeypatch.context() as patch:
        patch.setattr(Image, 'open', lambda *_a, **_k: pytest.fail('tab return decoded the source again'))
        patch.setattr(source_module, 'sha256', lambda: pytest.fail('tab return hashed the source again'))
        desk.window.center_tabs.setCurrentIndex(0)
        desk.window.center_tabs.setCurrentIndex(3)
        idle(desk, qtbot)
    assert p.state.source_info is info
    assert p.preview is preview


def test_changed_source_blocks_new_runs_but_retains_historical_settings(protein_desktop, qtbot):
    from pathlib import Path
    desk = protein_desktop
    run(desk, qtbot)
    p, v = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    saved = p.saved_run
    path = Path(saved.manifest['image']['original_path'])
    original = path.read_bytes()
    try:
        path.write_bytes(original + b'changed')
        p.refresh(); idle(desk, qtbot)
        assert p.state.source_error
        assert p.state.source_error and not v.run_button.isEnabled()
        assert p.saved_run.analysis_id == saved.analysis_id
        assert p.saved_run.settings == saved.settings
        assert v.export.isEnabled() and v.matrix.rowCount() == len(saved.candidates)
    finally:
        path.write_bytes(original)


def test_file_watcher_invalidates_same_size_restored_mtime_changes(protein_desktop, qtbot, tmp_path):
    import os
    from PIL import Image
    from orba.infrastructure.project_database import register_image_in_existing_project
    desk = protein_desktop
    p, v = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    path = tmp_path / 'watched.png'
    Image.new('RGB', (32, 24)).save(path, compress_level=0)
    image = register_image_in_existing_project(p.context[0], path)
    p.set_context(p.context[0], image.image_id, None)
    idle(desk, qtbot)
    assert p.state.source_info.representation == 'rendered_luminance'
    stat = path.stat()
    Image.new('RGB', (32, 24), 'red').save(path, compress_level=0)
    assert path.stat().st_size == stat.st_size
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    qtbot.waitUntil(lambda: p.state is not None and bool(p.state.source_error), timeout=5000)
    idle(desk, qtbot)
    assert p.state.source_error and not v.run_button.isEnabled()


def test_missing_source_and_current_prerequisites_do_not_block_saved_export(protein_desktop, qtbot, tmp_path, monkeypatch):
    from pathlib import Path
    desk = protein_desktop
    run(desk, qtbot)
    p, v = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    saved = p.saved_run
    source = Path(saved.manifest['image']['original_path'])
    original = source.read_bytes()
    try:
        source.unlink()
        p.refresh(); idle(desk, qtbot)
        assert not v.run_button.isEnabled()
        assert p.saved_run == saved
        assert v.matrix.rowCount() == len(saved.candidates) and v.export.isEnabled()
        v.next.click(); idle(desk, qtbot)
        assert p.selected_candidate == saved.candidates[1].candidate_id
        destination = tmp_path/'historical.csv'
        monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(destination), 'CSV'))
        prompts = []
        def acknowledge(_view, title, *_a, **_k):
            prompts.append(title)
            return QMessageBox.StandardButton.Yes
        monkeypatch.setattr(QMessageBox, 'question', acknowledge)
        v.export.click(); idle(desk, qtbot)
        assert destination.is_file() and prompts == ['Export historical/unverifiable results?']
        metadata = json.loads((tmp_path/'historical.metadata.json').read_text())
        assert metadata['currentness'] == 'source_unverifiable' and metadata['warnings']
        assert metadata['orientation_reviews'] == []
    finally:
        source.write_bytes(original)


def test_table_missing_values_remain_distinct_from_zero(protein_desktop, qtbot):
    from dataclasses import replace
    from orba.domain.protein_analysis import SiteMeasurement
    desk = protein_desktop
    run(desk, qtbot)
    p, v = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    saved = p.saved_run
    first, second = (next(m for m in saved.candidates[0].measurements if m.site_id == site["site_id"])
                     for site in saved.manifest["sites"])
    candidate = replace(saved.candidates[0], measurements=(
        SiteMeasurement(first.site_id, first.radius, reason='no observations'),
        SiteMeasurement(second.site_id, second.radius, 0, 0, 81, 81, 0, 81)))
    p.state = replace(p.state, run=replace(saved, candidates=(candidate, *saved.candidates[1:])))
    p.populate_matrix()
    assert v.matrix.item(0, 1).text() == '—'
    assert v.matrix.item(0, 2).text() == '0.0000'
    assert v.matrix.item(0, 1).data(Qt.ItemDataRole.UserRole) == first.site_id
    assert v.matrix.item(0, 2).data(Qt.ItemDataRole.UserRole) == second.site_id


def test_reflected_particle_image_and_contour_use_same_saved_mapping(protein_project, qtbot):
    from dataclasses import replace
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsPolygonItem
    from orba.application.alignment_ports import ImageBuffer
    from orba.domain.protein_analysis import ProteinAnalysisSettings
    from orba.presentation.desktop.protein_analysis_canvas import ProteinAnalysisCanvas
    service, _, image, job, _ = protein_project
    run = service.run(image.image_id, job.job_id, ProteinAnalysisSettings())
    geometry = dict(run.manifest['candidates'][0], transform={'angle': 0, 'x': 48, 'y': -48, 'reflected': True})
    run = replace(run, manifest=dict(run.manifest, candidates=[geometry, *run.manifest['candidates'][1:]]))
    canvas = ProteinAnalysisCanvas(); qtbot.addWidget(canvas)
    preview = ImageBuffer(3, 2, bytes([80, 100, 120, 255])*6)
    canvas.draw_result(run, run.candidates[0], None, (preview, (30, 40)))
    pixel_item = next(item for item in canvas.scene().items() if isinstance(item, QGraphicsPixmapItem))
    matrix = pixel_item.sceneTransform()
    assert matrix.determinant() == pytest.approx(-1)
    center = matrix.map(QPointF(.5, .5))
    assert (center.x(), center.y()) == pytest.approx((18, -8))
    outline = next(item for item in canvas.scene().items() if isinstance(item, QGraphicsPolygonItem))
    expected = [(48-x, y-48) for x, y in geometry['contour']]
    assert [(p.x(), p.y()) for p in outline.polygon()] == expected


def test_optional_overlay_matches_counts_and_preserves_zoom(protein_desktop, qtbot):
    import numpy as np
    desk = protein_desktop
    run(desk, qtbot)
    p, view = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    saved, canvas = p.saved_run, view.canvas
    candidate = saved.candidates[0]
    site = saved.manifest['sites'][0]
    assert not view.show_bright.isChecked() and not canvas.layers['bright_pixels']
    assert len(canvas.layers['expected_footprints']) == len(saved.manifest['sites'])
    canvas.scale(1.5, 1.5)
    transform = canvas.transform()
    view.show_bright.click()
    idle(desk, qtbot)
    for selected in saved.manifest['sites']:
        p.select_site(selected['site_id'])
        idle(desk, qtbot)
        m = next(m for m in candidate.measurements if m.site_id == selected['site_id'])
        sid, overlay, origin = p.preview[2]
        assert sid == selected['site_id']
        assert np.count_nonzero(np.frombuffer(overlay.rgba, np.uint8)[3::4]) == m.bright_pixels
        item, = canvas.layers['bright_pixels']
        assert item.transformationMode() == Qt.TransformationMode.FastTransformation
        assert canvas.transform() == transform
    canvas.site_selected.emit(site['site_id'])
    idle(desk, qtbot)
    assert view.matrix.currentColumn() == 1
    view.show_bright.click()
    assert not canvas.layers['bright_pixels']
    canvas.fit()
    view.next.click()
    idle(desk, qtbot)
    assert canvas.candidate_id == saved.candidates[1].candidate_id
    assert p.preview is not None


def test_display_navigation_leaves_saved_science_database_and_exports_unchanged(protein_desktop, qtbot, monkeypatch):
    import sqlite3
    from orba.infrastructure.protein_analysis_export import export_payloads
    desk = protein_desktop
    run(desk, qtbot)
    p, view = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    saved = p.saved_run
    before_exports = export_payloads(saved, 'current')
    def database_dump():
        with sqlite3.connect(f'file:{p.service.store.path}?mode=ro', uri=True) as connection:
            return tuple(connection.iterdump())
    before_database = database_dump()
    monkeypatch.setattr(p.service.processor, 'compute', lambda *_a, **_k: pytest.fail('Display must not run detection'))
    for candidate in saved.candidates:
        p.select_candidate(candidate.candidate_id)
        idle(desk, qtbot)
        for site in saved.manifest['sites']:
            p.select_site(site['site_id'])
            view.canvas.scale(1.2, 1.2)
            view.canvas.centerOn(0, 0)
            view.canvas.fit()
    assert p.saved_run == saved == p.service.store.get(saved.analysis_id)
    after_exports = export_payloads(p.saved_run, 'current')
    assert after_exports[:2] == before_exports[:2]
    before_metadata, after_metadata = (json.loads(payload[2]) for payload in (before_exports, after_exports))
    for metadata in (before_metadata, after_metadata):
        # Each export has its own publication identity and time.
        metadata.pop('export_id')
        metadata.pop('exported_at')
    assert after_metadata == before_metadata
    assert database_dump() == before_database


def open_manual(desk, qtbot):
    presenter, view = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    view.tabs.setCurrentWidget(view.manual_page)
    idle(desk, qtbot)
    return presenter, view


def click_manual(view, site_id, qtbot):
    canvas = view.manual_canvas
    point = canvas.mapFromScene(canvas.site_points[site_id])
    qtbot.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=point)


def test_shared_overlay_toggle_preserves_view_and_pauses_manual_editing(protein_desktop, qtbot):
    desk = protein_desktop
    presenter, view = desk.protein_analysis_presenter, desk.window.protein_analysis_view
    run(desk, qtbot)
    automatic_page = view.tabs.currentWidget()
    assert view.show_overlays.isChecked()
    view.show_bright.setChecked(True)
    idle(desk, qtbot)
    bright, = view.canvas.layers["bright_pixels"]
    assert bright.isVisible()
    view.canvas.scale(2, 2)
    view.canvas.centerOn(view.canvas.site_points[presenter.selected_site])
    viewport = view.canvas.viewportTransform()

    view.show_overlays.setChecked(False)
    assert view.show_bright.isChecked() and not view.show_bright.isEnabled()
    assert view.canvas.viewportTransform() == viewport
    assert not any(item.isVisible() for layer in view.canvas.layers.values() for item in layer)
    assert any(isinstance(item, QGraphicsPixmapItem) and item.isVisible() for item in view.canvas.scene().items())
    view.show_overlays.setChecked(True)
    assert bright.isVisible() and view.show_bright.isEnabled()
    assert view.canvas.viewportTransform() == viewport

    view.show_overlays.setChecked(False)
    open_manual(desk, qtbot)
    view.next.click()
    idle(desk, qtbot)
    canvas = view.manual_canvas
    sid = presenter.selected_site
    row, col = view.manual_matrix.currentRow(), view.manual_matrix.currentColumn()
    assert canvas.layers["outline"] and canvas.footprints
    assert not any(item.isVisible() for layer in canvas.layers.values() for item in layer)
    assert view.manual_matrix.item(row, col).text() == "0"
    click_manual(view, sid, qtbot)
    idle(desk, qtbot)
    assert view.manual_matrix.item(row, col).text() == "0"

    view.show_overlays.setChecked(True)
    assert canvas.layers["outline"][0].isVisible()
    assert canvas.footprints[sid].isVisible() and canvas.layers["site_labels"][0].isVisible()
    assert not any(item.isVisible() for item in canvas.layers["sites"])
    click_manual(view, sid, qtbot)
    idle(desk, qtbot)
    assert view.manual_matrix.item(row, col).text() == "1"
    view.tabs.setCurrentWidget(automatic_page)
    idle(desk, qtbot)
    assert view.canvas.layers["bright_pixels"][0].isVisible()


def test_manual_clicks_selection_reopen_and_committed_csv(protein_desktop, qtbot, monkeypatch, tmp_path):
    import csv
    desk = protein_desktop
    v = desk.window.protein_analysis_view
    manual_index = v.tabs.indexOf(v.manual_page)
    automatic_page = v.tabs.currentWidget()
    assert v.tabs.isTabVisible(manual_index) and not v.manual_active
    p, v = open_manual(desk, qtbot)
    assert not v.export_manual.isEnabled() and not v.manual_matrix.rowCount()
    run(desk, qtbot)
    historical = p.saved_run
    cid = p.selected_candidate
    sid, other = (s["site_id"] for s in historical.manifest["sites"])
    score = v.matrix.item(0, 1).text()
    new_run = p.service.run(p.context[1], p.context[2], ProteinAnalysisSettings())
    monkeypatch.setattr(p.service.processor, "compute", lambda *_: pytest.fail("Unexpected recalculation"))
    canvas = v.manual_canvas
    def color():
        return canvas.footprints[sid].brush().color()
    assert color().red() > color().green() and 0 < color().alpha() < 255
    assert v.manual_matrix.item(0, 1).text() == "0"
    click_manual(v, sid, qtbot)
    idle(desk, qtbot)
    assert v.manual_matrix.item(0, 1).text() == "1" and color().green() > color().red()
    for _ in range(3):
        click_manual(v, sid, qtbot)
    idle(desk, qtbot)
    assert v.manual_matrix.item(0, 1).text() == "0"
    click_manual(v, sid, qtbot)
    idle(desk, qtbot)
    v.manual_matrix.setCurrentCell(1, 2)
    idle(desk, qtbot)
    assert p.selected_candidate == historical.candidates[1].candidate_id and p.selected_site == other
    assert canvas.footprints[other].pen().widthF() > canvas.footprints[sid].pen().widthF()
    assert v.manual_matrix.item(1, 2).text() == "0"
    v.previous.click()
    idle(desk, qtbot)
    assert p.selected_candidate == cid
    v.tabs.setCurrentWidget(automatic_page)
    assert not v.manual_active and v.tabs.isTabVisible(manual_index)
    assert v.matrix.item(0, 1).text() == score
    open_manual(desk, qtbot)
    p.refresh(new_run.analysis_id)
    idle(desk, qtbot)
    assert v.manual_matrix.item(0, 1).text() == "0"
    v.runs.setCurrentIndex(v.runs.findData(historical.analysis_id))
    idle(desk, qtbot)
    assert v.manual_matrix.item(0, 1).text() == "1"
    assert p.saved_run == historical
    # An independently committed change must appear in the CSV even before UI refresh.
    p.service.set_manual_presence(historical, cid, other, True)
    destination = tmp_path / "manual.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(destination), "CSV"))
    v.export_manual.click()
    idle(desk, qtbot)
    with destination.open(newline="") as stream:
        assert list(csv.reader(stream)) == [
            ["candidate_id", "candidate_number", "site_1", "site_7"],
            [cid, "1", "1", "1"], [historical.candidates[1].candidate_id, "2", "0", "0"]]
    assert list(tmp_path.glob("manual.*")) == [destination]
    destination.write_text("keep existing")
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.No)
    v.export_manual.click()
    assert destination.read_text() == "keep existing"
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    v.export_manual.click()
    idle(desk, qtbot)
    assert destination.read_text().splitlines()[0] == "candidate_id,candidate_number,site_1,site_7"


def test_manual_failure_reloads_committed_value_and_stops_queue(protein_desktop, qtbot, monkeypatch):
    desk = protein_desktop
    run(desk, qtbot)
    p, v = open_manual(desk, qtbot)
    sid, cid = p.selected_site, p.selected_candidate
    original = p.service.set_manual_presence
    calls = []
    def fail(*args, **kwargs):
        calls.append(args)
        raise OSError("disk full")
    monkeypatch.setattr(p.service, "set_manual_presence", fail)
    click_manual(v, sid, qtbot)
    click_manual(v, sid, qtbot)
    assert v.manual_matrix.item(0, 1).text() == "0"
    idle(desk, qtbot)
    assert len(calls) == 1 and "disk full" in v.status.text()
    assert not p.service.store.read_manual_matrix(p.context[1], p.saved_run.analysis_id).value(cid, sid)
    assert v.manual_matrix.item(0, 1).text() == "0"
    monkeypatch.setattr(p.service, "set_manual_presence", original)
    click_manual(v, sid, qtbot)
    idle(desk, qtbot)
    assert v.manual_matrix.item(0, 1).text() == "1"


def test_context_change_cancels_manual_write_and_queued_clicks(protein_desktop, qtbot, monkeypatch):
    desk = protein_desktop
    run(desk, qtbot)
    p, v = open_manual(desk, qtbot)
    service, saved = p.service, p.saved_run
    started, release = threading.Event(), threading.Event()
    original = service.set_manual_presence
    def delayed(*args, **kwargs):
        started.set()
        release.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(service, "set_manual_presence", delayed)
    click_manual(v, p.selected_site, qtbot)
    qtbot.waitUntil(started.is_set)
    click_manual(v, p.selected_site, qtbot)
    p.set_context(None, None, None)
    release.set()
    idle(desk, qtbot)
    assert p.saved_run is None and not v.manual_matrix.rowCount()
    assert not service.store.read_manual_matrix(saved.image_id, saved.analysis_id).present


def test_manual_source_loss_retains_matrix_and_export(protein_desktop, qtbot, tmp_path, monkeypatch):
    from pathlib import Path
    desk = protein_desktop
    run(desk, qtbot)
    p, v = open_manual(desk, qtbot)
    sid = p.selected_site
    click_manual(v, sid, qtbot)
    idle(desk, qtbot)
    Path(p.saved_run.manifest["image"]["original_path"]).unlink()
    p.refresh(reinspect=True)
    qtbot.waitUntil(lambda: p.state.source_error is not None)
    idle(desk, qtbot)
    assert not v.manual_canvas.editable_sites and v.manual_matrix.item(0, 1).text() == "1"
    click_manual(v, sid, qtbot)
    assert not p.busy
    target = tmp_path / "unavailable.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(target), "CSV"))
    v.export_manual.click()
    idle(desk, qtbot)
    assert target.read_text().splitlines()[1].endswith(",1,1,0")


def test_manual_canvas_overlap_boundary_drag_and_frozen_transform(protein_project, qtbot):
    from dataclasses import replace
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication
    from orba.application.alignment_ports import ImageBuffer
    from orba.presentation.desktop.protein_analysis_canvas import ManualParticleCanvas
    from orba.infrastructure.protein_analysis_rendering import visible_footprints

    service, _, image, job, _ = protein_project
    saved = service.run(image.image_id, job.job_id, ProteinAnalysisSettings())
    # 90-degree rotation after reflection maps native (4, 6) to (14, 26).
    geometry = dict(saved.manifest["candidates"][0], transform=dict(angle=90, x=20, y=30, reflected=True))
    sites = [dict(site_id="second", number=7, x=16, y=26, radius=5),
             dict(site_id="first", number=1, x=14, y=26, radius=5),
             dict(site_id="missing", number=9, x=40, y=26, radius=5)]
    run = replace(saved, manifest=dict(saved.manifest, candidates=[geometry], sites=sites))
    candidate = run.candidates[0]
    preview = ImageBuffer(1, 1, bytes((80, 80, 80, 255))), (4, 6)
    matrix = service.store.read_manual_matrix(saved.image_id, saved.analysis_id)
    canvas = ManualParticleCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(600, 420)
    canvas.show()
    visible = visible_footprints(preview, geometry, sites)
    assert visible == {"first", "second"}
    assert not visible_footprints(preview, dict(geometry, unalignable=True), sites)
    transparent = ImageBuffer(1, 1, bytes((255, 255, 255, 0))), (4, 6)
    assert not visible_footprints(transparent, geometry, sites)
    canvas.display(run, candidate, "first", preview, matrix, visible)
    # Exact integer scene-to-viewport mapping for the closed boundary and tie.
    canvas.resetTransform()
    canvas.scale(10, 10)
    canvas.centerOn(15, 26)
    def position(x, y):
        return canvas.mapFromScene(QPointF(x, y))
    pixmap = next(item for item in canvas.scene().items() if isinstance(item, QGraphicsPixmapItem))
    projected = pixmap.mapToScene(QPointF(.5, .5))
    assert (projected.x(), projected.y()) == pytest.approx((14, 26))
    assert canvas.site_at(position(15, 26)) == "first"
    assert canvas.site_at(position(16, 26)) == "second"
    assert canvas.site_at(position(9, 26)) == "first"
    assert canvas.site_at(position(8, 26)) is None
    clicked = []
    canvas.site_clicked.connect(clicked.append)
    viewport = canvas.viewport()
    qtbot.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=position(8, 26))
    qtbot.mouseClick(viewport, Qt.MouseButton.RightButton, pos=position(14, 26))
    qtbot.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=position(40, 26))
    center = position(14, 26)
    qtbot.mousePress(viewport, Qt.MouseButton.LeftButton, pos=center)
    qtbot.mouseMove(viewport, center + QPoint(QApplication.startDragDistance()+2, 0))
    qtbot.mouseMove(viewport, center)
    qtbot.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=center)
    assert clicked == []
    qtbot.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=position(15, 26))
    assert clicked == ["first"]


def test_switch_run_during_save_drops_pending_edits(protein_desktop, qtbot, monkeypatch):
    desk = protein_desktop
    run(desk, qtbot)
    p, v = open_manual(desk, qtbot)
    first = p.saved_run
    second = p.service.run(first.image_id, first.job_id, ProteinAnalysisSettings())
    p.refresh(first.analysis_id)
    idle(desk, qtbot)
    started, release = threading.Event(), threading.Event()
    original = p.service.set_manual_presence
    def delayed(*args, **kwargs):
        started.set()
        release.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(p.service, "set_manual_presence", delayed)
    click_manual(v, p.selected_site, qtbot)
    qtbot.waitUntil(started.is_set)
    click_manual(v, p.selected_site, qtbot)
    v.runs.setCurrentIndex(v.runs.findData(second.analysis_id))
    release.set()
    qtbot.waitUntil(lambda: p.saved_run.analysis_id == second.analysis_id, timeout=5000)
    idle(desk, qtbot)
    for saved in (first, second):
        assert not p.service.store.read_manual_matrix(saved.image_id, saved.analysis_id).present
    assert v.manual_matrix.item(0, 1).text() == "0"


def test_manual_failed_recovery_disables_editing_until_reload(protein_desktop, qtbot, monkeypatch):
    desk = protein_desktop
    run(desk, qtbot)
    p, v = open_manual(desk, qtbot)
    def unavailable(*args, **kwargs):
        raise OSError("project unavailable")
    with monkeypatch.context() as patch:
        patch.setattr(p.service, "set_manual_presence", unavailable)
        patch.setattr(p.service.store, "read_manual_matrix", unavailable)
        click_manual(v, p.selected_site, qtbot)
        idle(desk, qtbot)
        assert "Reload failed" in v.status.text()
        assert not v.manual_matrix.rowCount() and not v.manual_canvas.editable_sites
        p.manual_click(p.selected_site)
        assert not p.busy
    v.refresh.click()
    idle(desk, qtbot)
    assert v.manual_matrix.item(0, 1).text() == "0"
    assert p.selected_site in v.manual_canvas.editable_sites


@pytest.mark.parametrize("protein_project", ["rgb"], indirect=True)
def test_protein_detection_tab_detects_lists_and_exports(protein_desktop, protein_project, qtbot, monkeypatch, tmp_path):
    desk = protein_desktop
    v, p = desk.window.protein_analysis_view, desk.automatic_proteins_presenter
    page = v.automatic_proteins
    v.tabs.setCurrentWidget(page)
    assert v.tabs.tabText(v.tabs.indexOf(page)) == 'Protein Detection' and not v.run_header.isVisible()
    qtbot.waitUntil(lambda: not p.busy and p.state is not None, timeout=20000)
    assert page.status.text().startswith('No proteins detected yet') and not page.export.isEnabled()
    assert [page.tree.topLevelItem(i).text(0) for i in range(2)] == ['Candidate 1', 'Candidate 2']
    page.scan_size.setValue(192)
    page.detect.click()
    qtbot.waitUntil(lambda: not p.busy and p.document is not None, timeout=20000)
    assert [page.tree.topLevelItem(i).text(1) for i in range(2)] == ['1', '0']
    first, second = (identity for _, identity, _ in p.state.dnaos)
    # As in the other particle tabs: one candidate at a time, linked to the segmentation selection.
    page.tree.setCurrentItem(page.tree.topLevelItem(0).child(0))
    assert (p.selected_candidate, p.selected_protein) == (first, 1)
    assert page.canvas.candidate_id == first and len(page.canvas.layers['proteins']) == 1
    assert page.selection_status.text().startswith('Candidate 1 · Protein 1 · center')
    assert desk.window.image_view.selected_candidate_id == first
    def whole_candidate_visible():
        canvas = page.canvas
        return canvas.mapToScene(canvas.viewport().rect()).boundingRect().contains(canvas.sceneRect())
    assert whole_candidate_visible()
    page.canvas.scale(3, 3)
    assert not whole_candidate_visible()
    page.fit.click()
    assert whole_candidate_visible()
    page.show_overlays.setChecked(False)
    assert not any(item.isVisible() for items in page.canvas.layers.values() for item in items)
    page.show_overlays.setChecked(True)
    page.next.click()
    assert p.selected_candidate == second and page.canvas.candidate_id == second
    assert not page.canvas.layers['proteins'] and desk.window.image_view.selected_candidate_id == second
    desk.presenter.select_candidate(first)
    assert p.selected_candidate == first and page.tree.currentItem().text(0) == 'Candidate 1'
    destination = tmp_path / 'proteins.json'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(destination), 'JSON'))
    page.export.click()
    assert json.loads(destination.read_text()) == p.document
    v.tabs.setCurrentWidget(v.baseline_page)
    assert v.run_header.isVisible()


def test_automatic_occupancy_updates_after_detection_edits(protein_desktop, qtbot, monkeypatch, tmp_path):
    desk = protein_desktop
    view = desk.window.protein_analysis_view
    detection, occupancy = desk.automatic_proteins_presenter, desk.automatic_occupancy_presenter
    page = view.automatic_occupancy
    view.tabs.setCurrentWidget(page)
    qtbot.waitUntil(lambda: not occupancy.busy and occupancy.state is not None, timeout=10000)
    assert not page.export.isEnabled() and not view.run_header.isVisible()
    page.detect.click()
    assert view.tabs.currentWidget() is view.automatic_proteins
    qtbot.waitUntil(lambda: not detection.busy and detection.state is not None, timeout=10000)
    view.automatic_proteins.scan_size.setValue(192)
    view.automatic_proteins.detect.click()
    qtbot.waitUntil(lambda: not detection.busy and occupancy.result is not None and not occupancy.busy, timeout=10000)
    view.tabs.setCurrentWidget(page)
    qtbot.waitUntil(lambda: not occupancy.busy and occupancy.state.current, timeout=10000)
    assert page.matrix.rowCount() == 2 and page.matrix.columnCount() == 3
    assert [page.matrix.item(0, column).text() for column in (1, 2)] == ["1", "0"]
    page.matrix.setCurrentCell(0, 1)
    assert len(page.canvas.layers["expected_footprints"]) == 2
    assert len(page.canvas.layers["proteins"]) == 1
    assert "Protein 1" in page.selection_status.text()
    original = occupancy.result.input_fingerprint
    view.tabs.setCurrentWidget(view.automatic_proteins)
    detection.select_candidate(occupancy.selected_candidate, 1)
    view.automatic_proteins.remove.click()
    qtbot.waitUntil(lambda: not occupancy.busy and occupancy.result.input_fingerprint != original, timeout=10000)
    view.tabs.setCurrentWidget(page)
    qtbot.waitUntil(lambda: not occupancy.busy and occupancy.state.current, timeout=10000)
    assert page.matrix.item(0, 1).text() == "0"
    assert not page.canvas.layers["proteins"]
    assert "edited by hand" in page.status.text()
    destination = tmp_path / "automatic.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(destination), "CSV"))
    page.export.click()
    qtbot.waitUntil(lambda: not occupancy.busy and destination.exists(), timeout=10000)
    assert destination.read_text().splitlines()[0].endswith("site_1_occupied,site_7_occupied")


def test_protein_detection_click_add_remove_and_redetect(protein_desktop, qtbot, monkeypatch):
    from PySide6.QtTest import QTest
    from orba.infrastructure import automatic_proteins
    desk = protein_desktop
    v, p = desk.window.protein_analysis_view, desk.automatic_proteins_presenter
    page = v.automatic_proteins
    v.tabs.setCurrentWidget(page)
    qtbot.waitUntil(lambda: not p.busy and p.state is not None, timeout=20000)
    assert not page.add.isEnabled() and not page.remove.isEnabled()
    page.scan_size.setValue(192)
    page.detect.click()
    qtbot.waitUntil(lambda: not p.busy and p.document is not None, timeout=20000)
    canvas = page.canvas
    def click(x, y):
        qtbot.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=canvas.mapFromScene(QPointF(x, y)))
    click(48, 48)
    assert p.selected_protein == 1 and page.tree.currentItem().text(0) == 'Protein 1' and page.remove.isEnabled()
    click(25, 70)
    assert p.selected_protein is None and page.tree.currentItem().text(0) == 'Candidate 1'
    page.add.setChecked(True)
    click(9, 9)
    assert len(p.proteins()[p.selected_candidate]) == 1 and 'inside the candidate outline' in page.status.text()
    click(25, 70)
    click(70, 25)
    proteins = p.proteins()[p.selected_candidate]
    assert [q['number'] for q in proteins] == [1, 2, 3] and proteins[1]['manual'] and p.selected_protein == 3
    assert page.tree.topLevelItem(0).text(1) == '3' and page.status.text().endswith('edited by hand.')
    saved = automatic_proteins.result_path(p.artifact_root, p.context[2])
    assert json.loads(saved.read_text()) == p.document
    page.add.setChecked(False)
    click(25, 70)
    assert p.selected_protein == 2
    desk.window.activateWindow()
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key.Key_Delete)
    proteins = p.proteins()[p.selected_candidate]
    assert [q['number'] for q in proteins] == [1, 2] and proteins[1]['center'] == pytest.approx([70, 25], abs=.5)
    assert p.selected_protein is None and json.loads(saved.read_text()) == p.document
    monkeypatch.setattr(QMessageBox, 'question', lambda *_: QMessageBox.StandardButton.No)
    page.detect.click()
    assert not p.busy and len(p.proteins()[p.selected_candidate]) == 2
    monkeypatch.setattr(QMessageBox, 'question', lambda *_: QMessageBox.StandardButton.Yes)
    page.detect.click()
    qtbot.waitUntil(lambda: not p.busy, timeout=20000)
    assert len(p.proteins()[p.selected_candidate]) == 1 and 'edited_at' not in p.document
