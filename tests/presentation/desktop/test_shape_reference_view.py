from dataclasses import replace
import threading

import pytest
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtWidgets import QMessageBox

from orba.application.alignment_ports import CancellationToken
from orba.domain.binding_sites import PointPosition
from orba.presentation.desktop.composition import compose_desktop


@pytest.fixture
def shape_desktop(shape_project, qapp, qtbot):
    service, image, job, candidates = shape_project
    desk = compose_desktop(qapp, database_path=service.store.path, artifact_root=service.store.artifact_root)
    qtbot.addWidget(desk.window, before_close_func=lambda widget: desk.shutdown())
    assert desk.attempt_default_project_connection()
    desk.presenter.image_selected(image.image_id)
    desk.window.resize(1300, 900)
    desk.window.show()
    desk.window.center_tabs.setCurrentIndex(2)
    idle(desk, qtbot)
    yield desk, service, image, job, candidates
    desk.shutdown()
    desk.window.close()


def idle(desk, qtbot):
    presenter = desk.shape_reference_presenter
    qtbot.waitUntil(lambda: not presenter.busy and not presenter.saving
                   and not presenter.executor.is_active and not presenter.pending_reload, timeout=15000)


def generate(desk, qtbot):
    desk.window.shape_reference_view.generate.click()
    idle(desk, qtbot)
    assert desk.shape_reference_presenter.computation is not None


def test_overlay_controls_are_immediate_and_scientifically_inert(shape_desktop, qtbot, monkeypatch):
    from pathlib import Path
    from orba.presentation.desktop.shape_reference_rendering import render_png
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    assert view.overlay_visible.isChecked() and view.overlay_visible.isEnabled()
    assert view.overlay_opacity.value() == 45 and view.overlay_opacity.isEnabled()
    view.free_placement.setChecked(True)
    presenter.place(1, 1)
    view.save.click()
    idle(desk, qtbot)
    layer, draft = view.canvas.layer, presenter.draft
    transform, bounds = view.canvas.transform(), view.canvas.sceneRect()
    snapshot, computation = presenter.state.snapshot, presenter.computation
    before_database = Path(service.store.path).read_bytes()
    before_png = render_png(computation, draft)
    monkeypatch.setattr(presenter.service.overlay_preparer, 'prepare', lambda *args: pytest.fail('appearance must reuse pixels'))
    view.canvas.set_drag_preview(draft.sites[0].position, PointPosition(2, 2), True)
    drag = view.canvas.drag_preview
    for value in (0, 45, 100, *range(100)):
        view.overlay_opacity.setValue(value)
    assert view.overlay_percentage.text() == '99%'
    view.overlay_visible.setChecked(False)
    assert not view.overlay_opacity.isEnabled()
    view.overlay_visible.setChecked(True)
    assert view.overlay_opacity.isEnabled()
    assert view.canvas.layer is layer
    assert view.canvas.drag_preview == drag
    assert view.canvas.transform() == transform and view.canvas.sceneRect() == bounds
    assert presenter.draft == draft and not presenter.dirty
    assert presenter.state.snapshot == snapshot and presenter.computation == computation
    assert Path(service.store.path).read_bytes() == before_database
    assert render_png(computation, draft) == before_png


def test_overlay_tab_switches_reuse_pixels_and_verified_source(shape_desktop, qtbot, monkeypatch):
    from orba.infrastructure import project_shape_reference as module
    desk, _, _, _, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    cached = view.canvas.layer.overlay
    monkeypatch.setattr(presenter.service.overlay_preparer, 'prepare', lambda *args: pytest.fail('tab switch must reuse overlay'))
    original_verify, signatures = module.verify_source, []
    def verify(image, cancel=None, *, cached_signature=None):
        signatures.append(cached_signature)
        return original_verify(image, cancel, cached_signature=cached_signature)
    monkeypatch.setattr(module, 'verify_source', verify)
    for _ in range(3):
        desk.window.center_tabs.setCurrentIndex(1)
        qtbot.waitUntil(lambda: not desk.alignment_presenter.executor.is_active)
        desk.window.center_tabs.setCurrentIndex(2)
        idle(desk, qtbot)
        assert view.canvas.layer.overlay is cached
    assert len(signatures) == 3 and all(signatures)


def test_overlay_uses_frozen_frame_and_allows_outdated_geometry(shape_desktop, qtbot):
    from orba.infrastructure.sqlalchemy_alignment_repository import SqlAlchemyAlignmentRepository
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    cached = view.canvas.layer.overlay
    with service.store._session(write=True) as session:
        repo = SqlAlchemyAlignmentRepository(session)
        row = repo.get(job.job_id).alignments[0]
        repo.save_alignment(row.corrected(27, reflected=True))
    presenter.source_changed()
    idle(desk, qtbot)
    assert presenter.state.outdated and view.warning.isVisible()
    assert view.canvas.layer.overlay is cached
    service.store.rotate_frame(image.image_id, job.job_id, 90, generation=presenter.state.snapshot.collection.generation)
    presenter.source_changed()
    assert view.canvas.layer.overlay is None
    idle(desk, qtbot)
    assert not view.overlay_visible.isEnabled()
    assert 'frame changed' in view.overlay_note.text()
    view.generate.click()
    idle(desk, qtbot)
    assert presenter.preview and view.canvas.layer.overlay is not None
    view.discard.click()
    assert view.canvas.layer.overlay is None
    assert 'frame changed' in view.overlay_note.text()


def test_overlay_missing_source_keeps_sites_editable_and_recovers(shape_desktop, qtbot):
    from pathlib import Path
    desk, _, image, _, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    source = Path(image.original_path)
    original = source.read_bytes()
    source.unlink()
    qtbot.waitUntil(lambda: not view.overlay_visible.isEnabled())
    idle(desk, qtbot)
    assert presenter.site_editable
    assert view.canvas.layer.overlay is None
    assert 'unavailable' in view.overlay_note.text().lower()
    view.free_placement.setChecked(True)
    presenter.place(1, 1)
    assert len(presenter.draft.sites) == 1
    source.write_bytes(original)
    qtbot.waitUntil(lambda: view.overlay_visible.isEnabled(), timeout=15000)
    idle(desk, qtbot)
    assert len(presenter.draft.sites) == 1


def test_overlay_preferences_restore_and_invalid_values_default(tmp_path):
    from PySide6.QtCore import QSettings
    from orba.presentation.desktop.shape_reference_preferences import QtShapeReferencePreferences
    settings = QSettings(str(tmp_path/'overlay.ini'), QSettings.Format.IniFormat)
    preferences = QtShapeReferencePreferences(settings)
    assert preferences.load() == (True, 45)
    preferences.save(False, 73)
    settings.sync()
    assert QtShapeReferencePreferences(QSettings(str(tmp_path/'overlay.ini'), QSettings.Format.IniFormat)).load() == (False, 73)
    settings.setValue(f'{preferences.PREFIX}/visible', 'invalid')
    settings.setValue(f'{preferences.PREFIX}/opacity', 'invalid')
    assert preferences.load() == (True, 45)


def test_failed_overlay_preparation_leaves_saved_shape_and_editing_available(shape_desktop, qtbot, monkeypatch):
    from orba.infrastructure.reference_image_overlay import ReferenceOverlayResult
    desk, _, _, _, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    saved = presenter.computation
    presenter._overlay_images.clear()
    monkeypatch.setattr(presenter.service.overlay_preparer, 'prepare',
                        lambda *args: ReferenceOverlayResult(reason='Reference pixels could not be decoded.'))
    presenter.update_overlay(prepare=True)
    idle(desk, qtbot)
    assert presenter.computation == saved and presenter.site_editable
    assert view.overlay_note.text() == 'Reference pixels could not be decoded.'
    assert not view.overlay_visible.isEnabled()
    view.free_placement.setChecked(True)
    presenter.place(1, 1)
    assert len(presenter.draft.sites) == 1


def test_delayed_overlay_result_cannot_leak_into_a_new_context(shape_desktop, qtbot, monkeypatch):
    desk, _, _, _, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    presenter._overlay_images.clear()
    original = presenter.service.overlay_preparer.prepare
    started, release = threading.Event(), threading.Event()
    def delayed(*args):
        result = original(*args)
        started.set()
        assert release.wait(10)
        return result
    monkeypatch.setattr(presenter.service.overlay_preparer, 'prepare', delayed)
    presenter.update_overlay(prepare=True)
    try:
        qtbot.waitUntil(started.is_set)
        presenter.set_context(None, None, None)
    finally:
        release.set()
    idle(desk, qtbot)
    assert view.canvas.layer is None
    assert not presenter._overlay_images and not view.overlay_visible.isEnabled()


def test_overlay_preferences_and_image_restore_when_project_reopens(shape_desktop, qtbot):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    shape_id = presenter.computation.shape.shape_id
    view.overlay_opacity.setValue(67)
    view.overlay_visible.setChecked(False)
    result = desk.presenter._current_segmentation_result
    presenter.set_context(None, None, None)
    presenter.set_context(service.store.path, image.image_id, result)
    idle(desk, qtbot)
    assert presenter.computation.shape.shape_id == shape_id
    assert view.canvas.layer.overlay is not None
    assert not view.overlay_visible.isChecked() and view.overlay_opacity.value() == 67
    assert presenter.preferences.load() == (False, 67)


def test_overlay_does_not_change_particle_runs_or_csv_exports(protein_project, qapp, qtbot):
    from orba.domain.protein_analysis import ProteinAnalysisSettings
    from orba.infrastructure.protein_analysis_export import export_payloads
    protein, shape, image, job, _ = protein_project
    run = protein.run(image.image_id, job.job_id, ProteinAnalysisSettings())
    before_csv = export_payloads(run, 'current')[:2]
    desk = compose_desktop(qapp, database_path=shape.store.path, artifact_root=shape.store.artifact_root)
    qtbot.addWidget(desk.window, before_close_func=lambda widget: desk.shutdown())
    try:
        assert desk.attempt_default_project_connection()
        desk.presenter.image_selected(image.image_id)
        desk.window.show()
        desk.window.center_tabs.setCurrentIndex(2)
        idle(desk, qtbot)
        view = desk.window.shape_reference_view
        assert view.overlay_visible.isEnabled()
        for opacity in (0, 45, 100):
            view.overlay_opacity.setValue(opacity)
            view.overlay_visible.setChecked(not view.overlay_visible.isChecked())
        loaded = protein.store.get(run.analysis_id)
        assert loaded == run
        assert export_payloads(loaded, 'current')[:2] == before_csv
    finally:
        desk.shutdown()
        desk.window.close()


@pytest.mark.parametrize('opacity', [0, 45, 100])
@pytest.mark.parametrize('dpr', [1, 2])
def test_overlay_rendering_preserves_markers_boundary_and_pixel_coordinates(shape_desktop, qtbot, opacity, dpr):
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QImage, QPainter
    from PySide6.QtWidgets import QStyleOptionGraphicsItem
    from orba.presentation.desktop.shape_reference_rendering import canvas_rect
    desk, _, _, _, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(1, 1)
    # An opaque black reference stresses contrast for grid, labels and boundaries.
    raster = presenter.computation.raster
    overlay = QImage(raster.width, raster.height, QImage.Format.Format_RGBA8888)
    overlay.fill(QColor('black'))
    # A known red source pixel at scientific coordinate (-5, 0).
    overlay.setPixelColor(-5-raster.origin[0], -raster.origin[1], QColor('red'))
    view.canvas.set_reference_overlay(overlay)
    view.canvas.set_overlay_appearance(True, opacity)
    view.canvas.layer.definition = replace(presenter.draft, grid=replace(presenter.draft.grid, visible=False))
    rect, scale = canvas_rect(raster), 10
    image = QImage(raster.width*scale*dpr, raster.height*scale*dpr, QImage.Format.Format_ARGB32)
    image.setDevicePixelRatio(dpr)
    image.fill(QColor('white'))
    painter = QPainter(image)
    painter.scale(scale, scale)
    painter.translate(-rect.left(), -rect.top())
    option = QStyleOptionGraphicsItem()
    option.exposedRect = QRectF(rect)
    view.canvas.layer.paint(painter, option)
    painter.end()
    def color(x, y):
        return image.pixelColor(round((x-rect.left())*scale*dpr), round((y-rect.top())*scale*dpr))
    assert color(1, 1) == QColor('#157ca5')  # marker remains fully opaque
    expected = round(220*(1-opacity/100)+255*opacity/100)
    assert abs(color(-5, 0).red()-expected) <= 1
    assert color(-10, 0) == QColor(55, 65, 70)  # consensus boundary is redrawn above AFM
    assert view.canvas._hit(view.canvas.mapFromScene(QPointF(1, 1))) == presenter.draft.sites[0].site_id


def test_complete_generate_place_save_reopen_and_spacing_stability(shape_desktop, qtbot):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    assert desk.window.center_tabs.tabText(2) == 'Shape && Binding Sites'
    generate(desk, qtbot)
    assert presenter.computation.shape.diagnostics['contributing_count'] == 3
    assert view.status.text() == 'Average shape ready.'
    assert any(row.quality == 'ambiguous' for row in presenter.state.snapshot.collection.alignments)
    view.spacing.setValue(2)
    # Exercise actual mouse-to-scientific mapping, independent of viewport dimensions.
    point = view.canvas.mapFromScene(QPointF(1.1, 1.1))
    qtbot.mouseClick(view.canvas.viewport(), Qt.MouseButton.LeftButton, pos=point)
    assert presenter.draft.sites[0].position == PointPosition(1, 1)
    site = presenter.draft.sites[0]
    view.spacing.setValue(4)
    assert presenter.draft.sites[0] == site
    view.free_placement.setChecked(True)
    presenter.place(-2.125, 1.75)
    assert presenter.draft.sites[-1].position == PointPosition(-2.125, 1.75)
    view.save.click()
    idle(desk, qtbot)
    assert not presenter.dirty
    loaded = service.load(image.image_id, job.job_id)
    assert loaded.definition.sites == presenter.draft.sites
    before = presenter.draft.sites
    desk.window.resize(1100, 800)
    view.canvas.scale(1.5, 1.5)
    assert presenter.draft.sites == before


def test_radius_preview_preserves_overlay_and_viewport_and_saves_or_discards(shape_desktop, qtbot, monkeypatch):
    desk, service, image, job, _ = shape_desktop
    p, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    p.place(-2, 0)
    p.place(3, 0)
    view.save.click()
    idle(desk, qtbot)
    baseline = p.draft
    p.select(baseline.sites[0].site_id)
    assert view.radius.value() == 5
    layer, overlay = view.canvas.layer, view.canvas.layer.overlay
    transform = view.canvas.transform()
    monkeypatch.setattr(p.service.overlay_preparer, 'prepare', lambda *args: pytest.fail('radius must reuse overlay'))
    view.radius.setValue(8)
    assert p.dirty and p.draft.sites[0].radius == 8
    assert p.draft.sites[1].radius == 5
    assert view.canvas.layer is layer and view.canvas.layer.overlay is overlay
    assert view.canvas.transform() == transform
    assert service.load(image.image_id, job.job_id).definition == baseline
    view.discard.click()
    assert not p.dirty and p.draft == baseline and view.radius.value() == 5
    view.radius.setValue(9)
    view.save.click()
    idle(desk, qtbot)
    assert not p.dirty
    assert service.load(image.image_id, job.job_id).definition.sites[0].radius == 9


@pytest.mark.parametrize('zoom,mode', [(0.6, 'grid'), (2., 'free')])
def test_radius_handle_updates_only_draft_and_keeps_overlay_cached(shape_desktop, qtbot, monkeypatch, zoom, mode):
    from PySide6.QtCore import QCoreApplication, QEvent, QPoint
    from PySide6.QtGui import QMouseEvent
    desk, service, image, job, _ = shape_desktop
    p, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    p.place(-2, 0)
    p.place(3, 0)  # Overlapping expected circles remain individually editable.
    view.save.click(); idle(desk, qtbot)
    saved = p.draft
    p.select(saved.sites[0].site_id)
    (view.snap_to_grid if mode == 'grid' else view.free_placement).setChecked(True)
    canvas = view.canvas
    canvas._fit = False  # Programmatic zoom must leave automatic fitting, like wheel zoom.
    canvas.scale(zoom, zoom)
    qtbot.wait(1)  # Settle scrollbar/viewport geometry before locating the handle.
    layer, overlay, image_cache = canvas.layer, canvas.layer.overlay, canvas.layer.image
    computation, snapshot = p.computation, p.state.snapshot
    transform = canvas.transform()
    handle = canvas.resize_handle_rect()
    assert (handle.width(), handle.height()) == (8, 8)
    start = handle.center().toPoint()
    assert canvas.viewport().rect().contains(start), (canvas.viewport().rect(), handle)
    # Another site's center lies on this circle's boundary; it stays selectable.
    qtbot.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton,
        pos=canvas.mapFromScene(QPointF(3, 0)))
    assert p.selected == saved.sites[1].site_id
    p.select(saved.sites[0].site_id)
    dx = round(3*transform.m11())
    destination = start+QPoint(dx, 0)
    with monkeypatch.context() as guard:
        def forbidden(*_a, **_k):
            pytest.fail('Radius dragging must reuse images and scientific computation')
        guard.setattr(p.service.overlay_preparer, 'prepare', forbidden)
        guard.setattr(p.service.processor, 'compute', forbidden)
        guard.setattr(canvas, 'display', forbidden)
        # Send a real hover event without the offscreen platform's global
        # cursor limits (the window can exceed its virtual screen at 200%).
        hover = QMouseEvent(QEvent.Type.MouseMove, QPointF(start),
            QPointF(canvas.viewport().mapToGlobal(start)), Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
        QCoreApplication.sendEvent(canvas.viewport(), hover)
        assert canvas.viewport().cursor().shape() == Qt.CursorShape.SizeHorCursor
        qtbot.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=start)
        qtbot.mouseMove(canvas.viewport(), destination)
        assert p.dirty
        assert p.draft.sites[0].radius == pytest.approx(5+dx/transform.m11(), abs=.1)
        assert view.radius.value() == p.draft.sites[0].radius
        assert view.table.item(0, 5).text() == f'{view.radius.value():.2f}'
        assert p.draft.sites[0].position == saved.sites[0].position
        assert p.draft.sites[1] == saved.sites[1]
        assert service.load(image.image_id, job.job_id).definition == saved
        qtbot.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=destination)
    assert canvas.layer is layer and canvas.layer.overlay is overlay and canvas.layer.image is image_cache
    assert p.computation is computation and p.state.snapshot is snapshot
    assert canvas.transform() == transform
    assert canvas.resize_handle_rect().size() == handle.size()
    view.discard.click()
    assert p.draft == saved and view.radius.value() == 5
    # Numeric editing moves the same handle; the next drag starts at that size.
    view.radius.setValue(7)
    start = canvas.resize_handle_rect().center().toPoint()
    qtbot.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=start)
    destination = start+QPoint(round(2*canvas.transform().m11()), 0)
    qtbot.mouseMove(canvas.viewport(), destination)
    qtbot.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=destination)
    final_radius = p.draft.sites[0].radius
    view.save.click(); idle(desk, qtbot)
    reopened = type(service)(service.store.path, service.store.artifact_root)
    assert reopened.load(image.image_id, job.job_id).definition.sites[0].radius == final_radius
    assert not p.dirty


@pytest.mark.parametrize('cancel', ['escape', 'focus', 'context', 'return'])
def test_radius_handle_cancellation_never_persists_partial_drag(shape_desktop, qtbot, cancel):
    from PySide6.QtCore import QPoint
    desk, service, image, job, _ = shape_desktop
    p, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    p.place(0, 0)
    view.save.click(); idle(desk, qtbot)
    saved = p.draft
    canvas = view.canvas
    desk.window.activateWindow()
    canvas.setFocus()
    start = canvas.resize_handle_rect().center().toPoint()
    destination = start+QPoint(round(3*canvas.transform().m11()), 0)
    qtbot.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseMove(canvas.viewport(), destination)
    assert p.draft != saved
    if cancel == 'escape':
        qtbot.keyClick(canvas, Qt.Key.Key_Escape)
    elif cancel == 'focus':
        view.radius.setFocus()
    elif cancel == 'return':
        qtbot.mouseMove(canvas.viewport(), start)
        destination = start
    else:
        p.set_context(None, None, None)
    qtbot.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=destination)
    if cancel == 'context':
        assert p.draft is None and canvas.layer is None
    else:
        assert p.draft == saved and view.radius.value() == 5
        assert not p.dirty
    assert p._radius_drag is None and canvas._resize_id is None
    assert service.load(image.image_id, job.job_id).definition == saved


def test_radius_handle_limits_and_center_drag_remain_independent(shape_desktop, qtbot):
    from math import floor, hypot
    from PySide6.QtCore import QPoint
    desk, _, _, _, _ = shape_desktop
    p, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    p.place(0, 0)
    canvas = view.canvas
    # A tiny displayed circle retains a separate, constant-size handle.
    view.radius.setValue(1)
    canvas.scale(.1, .1)
    center = canvas.mapFromScene(QPointF(0, 0))
    assert not canvas._hit_resize_handle(center)
    assert canvas.resize_handle_rect().size().width() == 8
    canvas.scale(10, 10)
    view.radius.setValue(5)
    radius = p.draft.sites[0].radius
    destination = canvas.mapFromScene(QPointF(2, 0))
    qtbot.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=canvas.mapFromScene(QPointF(0, 0)))
    qtbot.mouseMove(canvas.viewport(), destination)
    qtbot.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=destination)
    assert p.draft.sites[0].radius == radius
    assert p.draft.sites[0].position.x == pytest.approx(2., abs=.1)
    # Move inward almost to the center: clamp at one source pixel.
    start = canvas.resize_handle_rect().center().toPoint()
    qtbot.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=start)
    destination = start-QPoint(round(4.9*canvas.transform().m11()), 0)
    qtbot.mouseMove(canvas.viewport(), destination)
    qtbot.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=destination)
    assert p.draft.sites[0].radius == 1
    start = canvas.resize_handle_rect().center().toPoint()
    qtbot.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=start)
    destination = start+QPoint(10000, 0)
    qtbot.mouseMove(canvas.viewport(), destination)
    qtbot.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=destination)
    limit = floor(hypot(p.computation.raster.width, p.computation.raster.height)*100)/100
    assert p.draft.sites[0].radius == limit
    assert view.radius.value() == limit


def test_unselected_center_drag_and_empty_circle_click_keep_existing_placement(shape_desktop, qtbot):
    desk, _, _, _, _ = shape_desktop
    p, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    p.place(0, 0)
    p.place(3, 0)
    first, second = p.draft.sites
    assert p.selected == second.site_id
    canvas = view.canvas
    start = canvas.mapFromScene(QPointF(0, 0))
    destination = canvas.mapFromScene(QPointF(-3, 0))
    qtbot.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseMove(canvas.viewport(), destination)
    assert canvas.drag_preview is not None and p.selected == first.site_id
    qtbot.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=destination)
    moved = p.draft.sites[0]
    assert moved.position.x == pytest.approx(-3., abs=.1)
    assert moved.radius == first.radius
    assert p.draft.sites[1] == second
    # Within the expected circle, away from its center/handle, a click adds a
    # site through the established placement path rather than resizing.
    qtbot.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton,
        pos=canvas.mapFromScene(QPointF(-6, 2)))
    assert len(p.draft.sites) == 3
    assert p.draft.sites[0] == moved
    assert p.draft.sites[2].radius == 5


def test_regeneration_preview_preserves_sites_until_reviewed_adoption(shape_desktop, qtbot):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(1.25, 1.5)
    view.save.click()
    idle(desk, qtbot)
    old = presenter.state.definition
    view.generate.click()
    idle(desk, qtbot)
    assert presenter.preview is not None
    assert presenter.draft.sites == old.sites
    assert service.load(image.image_id, job.job_id).definition == old
    assert view.adopt.isEnabled()
    assert view.save.isHidden()
    view.adopt.click()
    idle(desk, qtbot)
    assert presenter.preview is None
    assert presenter.state.definition.shape_id != old.shape_id
    assert presenter.draft.sites == old.sites


def test_outside_review_site_blocks_adoption_and_discard_preserves_saved_map(shape_desktop, qtbot):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(1, 1)
    view.save.click()
    idle(desk, qtbot)
    saved = presenter.state.definition
    view.generate.click()
    idle(desk, qtbot)
    presenter.draft = replace(presenter.draft, sites=(replace(saved.sites[0], position=PointPosition(500, 500)),))
    presenter.redraw()
    assert not view.adopt.isEnabled()
    view.discard.click()
    assert presenter.draft == saved
    assert service.load(image.image_id, job.job_id).definition == saved


def test_guard_cancel_discard_and_background_save(shape_desktop, qtbot, monkeypatch):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(0, 0)
    monkeypatch.setattr(view, 'save_choice', lambda: QMessageBox.StandardButton.Cancel)
    assert not presenter.guard()
    assert presenter.dirty
    monkeypatch.setattr(view, 'save_choice', lambda: QMessageBox.StandardButton.Save)
    assert presenter.guard()
    assert not presenter.dirty
    presenter.place(1, 1)
    monkeypatch.setattr(view, 'save_choice', lambda: QMessageBox.StandardButton.Discard)
    assert presenter.guard()
    assert len(presenter.draft.sites) == 1


def test_failed_save_retains_draft(shape_desktop, qtbot, monkeypatch):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(0, 0)
    draft = presenter.draft
    def fail(*args, **kwargs):
        raise OSError('disk unavailable')
    monkeypatch.setattr(presenter.service, 'save', fail)
    view.save.click()
    idle(desk, qtbot)
    assert presenter.draft == draft and presenter.dirty
    assert 'draft retained' in view.status.text()


def test_diagnostic_warning_refresh_without_computing_again(shape_desktop, qtbot, monkeypatch):
    from orba.infrastructure.sqlalchemy_alignment_repository import SqlAlchemyAlignmentRepository
    desk, service, image, job, _ = shape_desktop
    presenter = desk.shape_reference_presenter
    generate(desk, qtbot)
    shape_id = presenter.computation.shape.shape_id
    with service.store._session(write=True) as session:
        repository = SqlAlchemyAlignmentRepository(session)
        row = repository.get(job.job_id).alignments[0]
        repository.save_alignment(replace(row, quality='needs_review', score=.1, revision=row.revision+1))
    monkeypatch.setattr(presenter.service.processor, 'compute', lambda *args: pytest.fail('metadata must not recompute'))
    presenter.source_changed()
    idle(desk, qtbot)
    assert presenter.computation.shape.shape_id == shape_id
    assert not presenter.state.outdated
    assert presenter.state.snapshot.collection.alignments[0].quality == 'needs_review'
    assert presenter.view.status.text() == 'Average shape ready.'


def test_cancellation_keeps_saved_reference_and_gui_responsive(shape_desktop, qtbot, monkeypatch):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    saved = presenter.state.definition
    started = threading.Event()
    def slow(image_id, definition, cancel, progress):
        started.set()
        while True:
            cancel.check()
            threading.Event().wait(.005)
    monkeypatch.setattr(presenter.service, 'generate', slow)
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(5)
    view.generate.click()
    qtbot.waitUntil(started.is_set)
    qtbot.waitUntil(lambda: len(ticks) > 2)
    view.cancel.click()
    idle(desk, qtbot)
    timer.stop()
    assert presenter.state.definition == saved
    assert presenter.preview is None


def test_external_saved_map_cannot_grant_its_revision_to_an_old_draft(shape_desktop, qtbot):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(0, 0)
    old_revision = presenter.draft.revision
    external = service.load(image.image_id, job.job_id)
    service.save(image.image_id, replace(external.definition, grid=replace(external.definition.grid, spacing=5)),
                 expected_revision=external.definition.revision)
    presenter.source_changed()
    idle(desk, qtbot)
    assert presenter.external_change
    assert presenter.draft.revision == old_revision
    view.save.click()
    idle(desk, qtbot)
    assert presenter.dirty and not presenter.last_save_ok
    assert service.load(image.image_id, job.job_id).definition.sites == ()
    presenter.discard()
    assert not presenter.dirty
    assert presenter.draft.grid.spacing == 5


def test_reference_suggestions_require_explicit_use_and_review(shape_desktop, qtbot, monkeypatch):
    from orba.infrastructure.sqlalchemy_alignment_repository import SqlAlchemyAlignmentRepository
    desk, service, image, job, candidates = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(8, 2)
    view.save.click()
    idle(desk, qtbot)
    old_site = presenter.draft.sites[0]
    with service.store._session(write=True) as session:
        repo = SqlAlchemyAlignmentRepository(session)
        collection = repo.get(job.job_id)
        bridge = next(a for a in collection.alignments if a.candidate_id == candidates[1].candidate_id)
        reference = replace(collection.reference, candidate_id=bridge.candidate_id, contour=candidates[1].contour_points,
                            center=bridge.center, angle=90)
        repo.save_collection(replace(collection, reference=reference, generation=collection.generation+1))
        from orba.domain.alignment import RigidTransform
        for row in collection.alignments:
            repo.save_alignment(row.reframe(RigidTransform(90)))
    presenter.source_changed()
    idle(desk, qtbot)
    view.generate.click()
    idle(desk, qtbot)
    assert presenter.suggestion is not None
    assert presenter.draft.sites[0] == old_site
    assert service.load(image.image_id, job.job_id).definition.sites[0] == old_site
    assert view.canvas.layer.ghosts[0].position.x == pytest.approx(-2)
    view.suggest.click()
    assert presenter.draft.sites[0].position.x == pytest.approx(-2)
    assert presenter.draft.sites[0].position.y == pytest.approx(8)
    assert presenter.draft.sites[0].site_id == old_site.site_id
    assert view.adopt.isEnabled()
    monkeypatch.setattr(view, "confirm_frame_sites", lambda: True)
    view.adopt.click()
    idle(desk, qtbot)
    saved = service.load(image.image_id, job.job_id).definition
    assert saved.sites[0].position.y == pytest.approx(8)
    assert saved.review['reviewed']


def test_actual_export_action_writes_saved_png_and_json(shape_desktop, qtbot, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog
    import json
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    destination = tmp_path / 'export.png'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args, **kwargs: (str(destination), 'PNG'))
    monkeypatch.setattr(view, 'export_options', lambda: True)
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.Yes)
    view.export.click()
    qtbot.waitUntil(destination.exists, timeout=10000)
    idle(desk, qtbot)
    document = json.loads(destination.with_suffix('.json').read_text())
    assert document['shape_id'] == presenter.state.definition.shape_id
    assert document['map_revision'] == presenter.state.definition.revision


def test_context_switch_rejects_late_generation(shape_desktop, qtbot, monkeypatch):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    gate = threading.Event()
    started = threading.Event()
    original = presenter.service.generate
    def deferred(*args):
        started.set()
        gate.wait(2)
        return original(*args)
    monkeypatch.setattr(presenter.service, 'generate', deferred)
    view.generate.click()
    qtbot.waitUntil(started.is_set)
    presenter.set_context(None, None, None)
    gate.set()
    qtbot.waitUntil(lambda: not presenter.executor.is_active)
    assert presenter.computation is None and presenter.context is None
    assert service.load(image.image_id, job.job_id).definition.shape_id is None


def test_exact_rotation_action_preserves_point_identity(shape_desktop, qtbot, monkeypatch):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(8, 2)
    view.save.click()
    idle(desk, qtbot)
    previous = presenter.draft.sites[0]
    collection = presenter.state.snapshot.collection
    service.store.rotate_frame(image.image_id, job.job_id, 90, generation=collection.generation)
    presenter.source_changed()
    idle(desk, qtbot)
    assert view.rotate.isEnabled() and view.rotate.isVisible()
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.Yes)
    view.rotate.click()
    idle(desk, qtbot)
    transformed = presenter.state.definition.sites[0]
    assert transformed.site_id == previous.site_id and transformed.number == previous.number
    assert transformed.position.x == pytest.approx(-2)
    assert transformed.position.y == pytest.approx(8)
    assert not presenter.state.outdated


def test_historical_saved_reference_is_available_after_new_segmentation_job(shape_desktop, qtbot):
    from orba.domain.segmentation import SegmentationJob
    from orba.infrastructure.sqlalchemy_repositories import SqlAlchemySegmentationJobRepository
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    shape_id = presenter.state.definition.shape_id
    new_job = SegmentationJob.create(image_id=image.image_id, strategy_name='mock', settings={}).mark_running().mark_completed()
    with service.store._session(write=True) as session:
        SqlAlchemySegmentationJobRepository(session).add(new_job)
    desk.presenter.refresh_requested()
    idle(desk, qtbot)
    assert presenter.context[2] == new_job.job_id
    old_index = view.references.findData(job.job_id)
    assert old_index >= 1
    view.references.setCurrentIndex(old_index)
    idle(desk, qtbot)
    assert presenter.historical
    assert presenter.computation.shape.shape_id == shape_id
    assert view.export.isEnabled() and not view.generate.isEnabled()


@pytest.mark.parametrize('saved', [False, True])
@pytest.mark.parametrize('image_first', [False, True])
def test_startup_shape_canvas_has_useful_allocation(shape_project, qapp, qtbot, saved, image_first):
    service, image, job, _ = shape_project
    if saved:
        state = service.load(image.image_id, job.job_id)
        comp = service.generate(image.image_id, state.definition, CancellationToken(), lambda *_: None)
        service.save(image.image_id, replace(state.definition, shape_id=comp.shape.shape_id),
                     expected_revision=0, computation=comp)
    desk = compose_desktop(qapp, database_path=service.store.path, artifact_root=service.store.artifact_root)
    qtbot.addWidget(desk.window, before_close_func=lambda _: desk.shutdown())
    try:
        assert desk.attempt_default_project_connection()
        desk.window.resize(1300, 900)
        desk.window.show()
        view = desk.window.shape_reference_view
        if image_first:
            desk.presenter.image_selected(image.image_id)
        desk.window.center_tabs.setCurrentIndex(2)
        qtbot.waitUntil(lambda: view._splitter_initialized)
        if not image_first:
            assert 'Select a registered image' in view.status.text()
            assert view.canvas.width() > view.splitter.width() * .4
            desk.presenter.image_selected(image.image_id)
        idle(desk, qtbot)
        assert view.canvas.width() > view.splitter.width() * .4
        assert view.canvas.height() > 200
        assert (view.canvas.layer is not None) == saved
        view.splitter.setSizes([450, 400])
        chosen = view.splitter.sizes()
        desk.window.center_tabs.setCurrentIndex(0)
        desk.window.center_tabs.setCurrentIndex(2)
        idle(desk, qtbot)
        assert view.splitter.sizes() == pytest.approx(chosen, abs=2)
    finally:
        desk.shutdown()
        desk.window.close()


def test_contributors_numbering_previews_and_locate(shape_desktop, qtbot, monkeypatch):
    from orba.presentation.desktop.shape_contributors_dialog import ShapeContributorsDialog
    desk, service, image, job, candidates = shape_desktop
    presenter = desk.shape_reference_presenter
    original_exec = ShapeContributorsDialog.exec
    observed = []
    def execute(dialog):
        QTimer.singleShot(2000, dialog.reject)
        def interact():
            ordered = list(desk.window._candidates_by_id.values())
            for row, candidate in enumerate(sorted(ordered, key=lambda c: c.review_number)):
                assert dialog.table.item(row, 2).text() == candidate.display_text
                assert dialog.table.item(row, 0).data(Qt.ItemDataRole.UserRole) == candidate.candidate_id
            assert dialog.width() > 500 and dialog.height() > 400
            assert dialog.width() <= dialog.screen().availableGeometry().width()
            dialog.table.selectRow(1)
            item = dialog.table.item(1, 0)
            observed.append(item.data(Qt.ItemDataRole.UserRole))
            item.setCheckState(Qt.CheckState.Unchecked)
            dialog.resize(dialog.width()-20, dialog.height()-20)
            dialog.locate_button.click()
        QTimer.singleShot(30, interact)
        return original_exec(dialog)
    monkeypatch.setattr(ShapeContributorsDialog, 'exec', execute)
    from orba.infrastructure.project_alignment import ProjectAlignmentService
    dialog = ShapeContributorsDialog(presenter.state.snapshot, presenter.draft,
        ProjectAlignmentService(service.store.path), presenter.locate_candidate, presenter.view)
    execute(dialog)
    assert tuple(dialog.excluded_ids()) == tuple(observed)
    dialog.shutdown()
    dialog.deleteLater()
    assert presenter.draft.excluded_ids == ()
    assert desk.presenter._selected_candidate_id == observed[0]
    assert desk.window.candidate_list.currentItem().data(Qt.ItemDataRole.UserRole) == observed[0]
    assert service.load(image.image_id, job.job_id).definition.excluded_ids == ()


@pytest.mark.parametrize('source_available', [True, False])
def test_contributor_visible_row_lazy_bounded_identity_previews(shape_desktop, qtbot, source_available):
    from types import SimpleNamespace
    from orba.presentation.desktop.shape_contributors_dialog import ShapeContributorsDialog
    desk, _, _, _, _ = shape_desktop
    state = desk.shape_reference_presenter.state
    template, alignment = state.snapshot.candidates[0], state.snapshot.collection.alignments[0]
    candidates = tuple(replace(template, candidate_id=f'candidate-{n:03d}') for n in range(150))
    rows = tuple(replace(alignment, candidate_id=c.candidate_id) for c in candidates)
    snapshot = replace(state.snapshot, candidates=candidates, collection=replace(state.snapshot.collection, alignments=rows))
    rendered = []
    class Renderer:
        def render(self, snapshot, ids, cancel, update):
            if not source_available:
                raise OSError('source missing')
            for identity in ids:
                cancel.check()
                rendered.append(identity)
                color = int(identity.rsplit('-', 1)[1])
                buffer = SimpleNamespace(width=192, height=192, rgba=bytes((color, 20, 40, 255))*192*192)
                update(('image', identity, alignment.revision, buffer, None))
    dialog = ShapeContributorsDialog(snapshot, state.definition, Renderer(), lambda _: None, desk.window)
    dialog.cache_budget = 6 * 192 * 192 * 4
    qtbot.addWidget(dialog, before_close_func=lambda _: dialog.shutdown())
    dialog.show()
    qtbot.waitUntil(lambda: bool(dialog.cache) and not dialog.executor.is_active)
    assert len(dialog.cache) < 30
    assert len(rendered) < 30
    identity = dialog.selected_id
    image, geometry_only = dialog.cache[identity]
    assert geometry_only != source_available
    if source_available:
        assert image.toImage().pixelColor(0, 0).red() == int(identity.rsplit('-', 1)[1])
    else:
        assert 'Geometry-only' in dialog.details.text()
    dialog.table.selectRow(75)
    dialog.table.scrollToItem(dialog.table.item(75, 0))
    qtbot.waitUntil(lambda: candidates[75].candidate_id in dialog.cache and not dialog.executor.is_active)
    dialog.table.selectRow(149)
    dialog.table.scrollToItem(dialog.table.item(149, 0))
    qtbot.waitUntil(lambda: candidates[-1].candidate_id in dialog.cache and not dialog.executor.is_active)
    assert sum(v[0].width()*v[0].height()*4 for v in dialog.cache.values()) <= dialog.cache_budget
    assert dialog.table.item(0, 1).icon().isNull()
    dialog.reject()


@pytest.mark.parametrize('outcome', ['preview_discard', 'cancel_generation'])
def test_save_recalculate_keeps_approved_exclusions_after_cancel_or_discard(shape_desktop, qtbot, monkeypatch, outcome):
    desk, service, image, job, candidates = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    accepted_shape = presenter.state.definition.shape_id
    excluded = candidates[0].candidate_id
    presenter.draft = replace(presenter.draft, excluded_ids=(excluded,))
    presenter.redraw()
    assert presenter.dirty_categories == ('contributor selections',)
    monkeypatch.setattr(view, 'recalculate_choice', lambda first=False: True)
    started = threading.Event()
    if outcome == 'cancel_generation':
        def slow(image_id, definition, cancel, progress):
            assert definition.excluded_ids == (excluded,)
            started.set()
            while True:
                cancel.check()
                threading.Event().wait(.005)
        monkeypatch.setattr(presenter.service, 'generate', slow)
    view.generate.click()
    if outcome == 'cancel_generation':
        qtbot.waitUntil(started.is_set)
        view.cancel.click()
    idle(desk, qtbot)
    if outcome == 'preview_discard':
        assert presenter.preview.shape.diagnostics['contributing_count'] == 2
        assert view.save.isHidden()
        assert view.discard.text() == 'Discard Preview'
        view.discard.click()
    saved = service.load(image.image_id, job.job_id)
    assert saved.definition.excluded_ids == (excluded,)
    assert saved.definition.shape_id == accepted_shape
    assert saved.outdated and not presenter.dirty
    assert view.warning.isVisible()


@pytest.mark.parametrize('failure', ['cancel', 'save', 'external'])
def test_recalculate_never_continues_with_unapproved_inputs(shape_desktop, qtbot, monkeypatch, failure):
    desk, service, image, job, candidates = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    presenter.draft = replace(presenter.draft, excluded_ids=(candidates[0].candidate_id,))
    draft = presenter.draft
    monkeypatch.setattr(view, 'recalculate_choice', lambda first=False: failure != 'cancel')
    monkeypatch.setattr(presenter.service, 'generate', lambda *args: pytest.fail('must not generate'))
    if failure == 'save':
        def fail(*args, **kwargs):
            raise OSError('disk unavailable')
        monkeypatch.setattr(presenter.service, 'save', fail)
    if failure == 'external':
        external = service.load(image.image_id, job.job_id)
        service.save(image.image_id, replace(external.definition, threshold=.6), expected_revision=external.definition.revision)
    view.generate.click()
    idle(desk, qtbot)
    assert presenter.draft == draft and presenter.dirty
    assert presenter.preview is None
    assert service.load(image.image_id, job.job_id).definition.excluded_ids == ()


def test_one_apply_publishes_empty_preview_and_clears_dirty_state(shape_desktop, qtbot):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    revision = presenter.draft.revision
    view.generate.click()
    idle(desk, qtbot)
    shape_id = presenter.preview.shape.shape_id
    assert view.adopt.isEnabled()
    assert not hasattr(view, 'reviewed')
    view.adopt.click()
    idle(desk, qtbot)
    assert not presenter.dirty and presenter.preview is None
    assert presenter.draft.revision == revision+1
    assert service.load(image.image_id, job.job_id).definition.shape_id == shape_id
    assert not view.save.isEnabled() and not view.save.isHidden()


def test_removed_occupancy_ui_preserves_editing_and_outdated_banner_lifecycle(shape_desktop, qtbot, monkeypatch):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    assert view.fit.text() == 'Fit to View'
    assert not hasattr(view, 'occupancy') and not hasattr(view, 'diagnostics')
    assert view.canvas.editable
    assert presenter.site_editable
    collection = presenter.state.snapshot.collection
    service.store.rotate_frame(image.image_id, job.job_id, 90, generation=collection.generation)
    desk.window.center_tabs.setCurrentIndex(1)
    desk.window.center_tabs.setCurrentIndex(2)
    idle(desk, qtbot)
    assert view.warning.isVisible()
    assert 'Average shape is outdated' in view.warning_text.text()
    view.recalculate_warning.click()
    idle(desk, qtbot)
    assert presenter.preview and view.warning.isVisible()
    view.discard.click()
    assert view.warning.isVisible()
    view.generate.click()
    idle(desk, qtbot)
    view.adopt.click()
    idle(desk, qtbot)
    assert not view.warning.isVisible()


@pytest.mark.parametrize('mode', [0, 1])
def test_live_drag_preview_is_transient_and_invalid_drop_restores_site(shape_desktop, qtbot, mode):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(1, 1)
    view.spacing.setValue(2)
    view.save.click()
    idle(desk, qtbot)
    saved = presenter.draft
    (view.snap_to_grid if mode == 0 else view.free_placement).setChecked(True)
    view.canvas.scale(1.25, 1.25)
    origin = view.canvas.mapFromScene(QPointF(1, 1))
    destination = view.canvas.mapFromScene(QPointF(4.2, 2.2))
    qtbot.mousePress(view.canvas.viewport(), Qt.MouseButton.LeftButton, pos=origin)
    qtbot.mouseMove(view.canvas.viewport(), pos=destination)
    assert view.canvas.drag_preview is not None
    preview = view.canvas.drag_preview
    assert preview[2]
    if mode == 0:
        assert preview[1] == PointPosition(5, 3)
    else:
        mapped = view.canvas.mapToScene(destination)
        assert (preview[1].x, preview[1].y) == pytest.approx((mapped.x(), mapped.y()))
    assert presenter.draft == saved
    assert service.load(image.image_id, job.job_id).definition == saved
    qtbot.mouseRelease(view.canvas.viewport(), Qt.MouseButton.LeftButton, pos=destination)
    assert presenter.dirty and view.canvas.drag_preview is None
    moved = presenter.draft.sites[0]
    origin = view.canvas.mapFromScene(QPointF(moved.position.x, moved.position.y))
    invalid = view.canvas.mapFromScene(QPointF(20, 20))
    qtbot.mousePress(view.canvas.viewport(), Qt.MouseButton.LeftButton, pos=origin)
    qtbot.mouseMove(view.canvas.viewport(), pos=invalid)
    assert not view.canvas.drag_preview[2]
    qtbot.mouseRelease(view.canvas.viewport(), Qt.MouseButton.LeftButton, pos=invalid)
    assert presenter.draft.sites[0] == moved
    assert service.load(image.image_id, job.job_id).definition == saved


def test_site_context_actions_use_uuid_and_shortcuts_leave_text_fields_alone(shape_desktop, qtbot, monkeypatch):
    from PySide6.QtGui import QContextMenuEvent
    from PySide6.QtWidgets import QApplication, QInputDialog, QMenu
    desk, _, _, _, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(-2, 1)
    presenter.place(3, 1)
    first, second = presenter.draft.sites
    menus = []
    def close_menu():
        menu = QApplication.activePopupWidget()
        if menu is not None:
            menus.append([a.text() for a in menu.actions()])
            menu.close()
    QTimer.singleShot(0, close_menu)
    point = view.canvas.mapFromScene(QPointF(first.position.x, first.position.y))
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, view.canvas.viewport().mapToGlobal(point))
    QApplication.sendEvent(view.canvas.viewport(), event)
    assert presenter.selected == first.site_id
    assert menus[-1] == ['Edit Site Number…', 'Edit Site Position…', 'Delete Site']
    monkeypatch.setattr(QInputDialog, 'getInt', lambda *args, **kwargs: (7, True))
    desk.window.activateWindow()
    view.canvas.setFocus()
    qtbot.waitUntil(view.canvas.hasFocus)
    qtbot.keyClick(view.canvas, Qt.Key.Key_F2)
    assert next(s for s in presenter.draft.sites if s.site_id == first.site_id).number == 7
    monkeypatch.setattr(QInputDialog, 'getText', lambda *args, **kwargs: ('-3, 2', True))
    qtbot.keyClick(view.canvas, Qt.Key.Key_E, Qt.KeyboardModifier.ControlModifier)
    assert presenter.draft.sites[0].position == PointPosition(-3, 2)
    line = view.spacing.lineEdit()
    line.setFocus()
    qtbot.keyClick(line, Qt.Key.Key_Delete)
    qtbot.keyClick(line, Qt.Key.Key_F2)
    assert len(presenter.draft.sites) == 2
    view.table.setFocus()
    view.table.selectRow(1)
    qtbot.keyClick(view.table, Qt.Key.Key_Delete)
    assert tuple(s.site_id for s in presenter.draft.sites) == (first.site_id,)


def test_recalculated_smaller_silhouette_requires_explicit_site_repair(shape_desktop, qtbot, monkeypatch):
    desk, service, image, job, candidates = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    collection = presenter.state.snapshot.collection
    vertical = tuple(c.candidate_id for c in candidates[1:])
    for identity in vertical:
        row = next(a for a in collection.alignments if a.candidate_id == identity)
        service.store.set_correction(image.image_id, job.job_id, identity, 90,
                                     revision=row.revision, generation=collection.generation)
    presenter.source_changed()
    idle(desk, qtbot)
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(0, 8)
    view.save.click()
    idle(desk, qtbot)
    site = presenter.draft.sites[0]
    presenter.draft = replace(presenter.draft, excluded_ids=tuple(sorted(vertical)))
    presenter.redraw()
    monkeypatch.setattr(view, 'recalculate_choice', lambda first=False: True)
    view.generate.click()
    idle(desk, qtbot)
    assert '1 site(s) outside' in view.preview_note.text()
    assert not view.adopt.isEnabled()
    assert not presenter.adopt()
    assert service.load(image.image_id, job.job_id).definition.sites[0] == site
    presenter.place(0, 2, site.site_id)
    assert view.adopt.isEnabled()
    view.adopt.click()
    idle(desk, qtbot)
    saved = service.load(image.image_id, job.job_id).definition.sites[0]
    assert (saved.site_id, saved.number) == (site.site_id, site.number)
    assert saved.position == PointPosition(0, 2)


@pytest.mark.parametrize('choice', [QMessageBox.StandardButton.Save, QMessageBox.StandardButton.Discard, QMessageBox.StandardButton.Cancel])
def test_leaving_preview_uses_the_same_apply_discard_cancel(shape_desktop, qtbot, monkeypatch, choice):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    original = presenter.state.definition
    view.generate.click()
    idle(desk, qtbot)
    preview_id = presenter.preview.shape.shape_id
    assert presenter.suggestion is None
    monkeypatch.setattr(view, 'save_choice', lambda: choice)
    assert presenter.guard() == (choice != QMessageBox.StandardButton.Cancel)
    loaded = service.load(image.image_id, job.job_id).definition
    if choice == QMessageBox.StandardButton.Save:
        assert loaded.shape_id == preview_id
        assert not presenter.dirty
    else:
        assert loaded == original
        assert (presenter.preview is not None) == (choice == QMessageBox.StandardButton.Cancel)


def test_failed_preview_publication_retains_preview_and_sites(shape_desktop, qtbot, monkeypatch):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(1, 1)
    view.save.click()
    idle(desk, qtbot)
    original = presenter.state.definition
    view.generate.click()
    idle(desk, qtbot)
    preview = presenter.preview
    def fail(*args, **kwargs):
        raise OSError('disk unavailable')
    monkeypatch.setattr(presenter.service, 'save', fail)
    view.adopt.click()
    idle(desk, qtbot)
    assert presenter.preview == preview and presenter.dirty
    assert presenter.draft.sites == original.sites
    assert service.load(image.image_id, job.job_id).definition == original


def test_pan_then_drag_escape_leaves_draft_and_database_unchanged(shape_desktop, qtbot):
    from PySide6.QtCore import QPoint
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(1, 1)
    view.save.click()
    idle(desk, qtbot)
    saved = presenter.draft
    canvas = view.canvas
    desk.window.activateWindow()
    center = canvas.viewport().rect().center()
    qtbot.mousePress(canvas.viewport(), Qt.MouseButton.MiddleButton, pos=center)
    qtbot.mouseMove(canvas.viewport(), center+QPoint(20, 20))
    qtbot.mouseRelease(canvas.viewport(), Qt.MouseButton.MiddleButton, pos=center+QPoint(20, 20))
    assert not canvas._fit
    origin = canvas.mapFromScene(QPointF(1, 1))
    destination = canvas.mapFromScene(QPointF(-4, 2))
    qtbot.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=origin)
    qtbot.mouseMove(canvas.viewport(), destination)
    assert canvas.drag_preview[2]
    qtbot.keyClick(canvas, Qt.Key.Key_Escape)
    qtbot.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=destination)
    assert canvas.drag_preview is None
    assert presenter.draft == saved
    assert service.load(image.image_id, job.job_id).definition == saved


def test_table_and_keyboard_site_context_menus(shape_desktop, qtbot):
    from PySide6.QtGui import QContextMenuEvent
    from PySide6.QtWidgets import QApplication
    desk, _, _, _, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    view.free_placement.setChecked(True)
    presenter.place(1, 1)
    presenter.place(3, 2)
    first, second = presenter.draft.sites
    selected = []
    def close_menu():
        menu = QApplication.activePopupWidget()
        if menu is not None:
            selected.append(presenter.selected)
            menu.close()
    position = view.table.visualItemRect(view.table.item(0, 0)).center()
    QTimer.singleShot(0, close_menu)
    view.table_menu(position)
    assert selected == [first.site_id]
    assert presenter.selected != second.site_id
    QTimer.singleShot(0, close_menu)
    event = QContextMenuEvent(QContextMenuEvent.Reason.Keyboard, position, view.canvas.mapToGlobal(position))
    QApplication.sendEvent(view.canvas.viewport(), event)
    assert selected == [first.site_id, first.site_id]


def test_hidden_shape_configuration_is_preserved_on_recalculate(shape_desktop, qtbot):
    desk, service, image, job, candidates = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    assert not hasattr(view, 'contributors') and not hasattr(view, 'advanced')
    saved = service.save(image.image_id, replace(presenter.draft, excluded_ids=(candidates[0].candidate_id,), threshold=.65),
                         expected_revision=presenter.draft.revision)
    presenter.refresh(); idle(desk, qtbot)
    generate(desk, qtbot)
    assert presenter.draft.excluded_ids == saved.definition.excluded_ids
    assert presenter.draft.threshold == .65
    assert presenter.computation.shape.diagnostics['contributing_count'] == 2
    view.generate.click(); idle(desk, qtbot)
    assert presenter.preview.shape.diagnostics['contributing_count'] == 2
    view.adopt.click(); idle(desk, qtbot)
    restored = service.load(image.image_id, job.job_id).definition
    assert restored.threshold == .65 and restored.excluded_ids == saved.definition.excluded_ids


def test_contributor_preview_does_not_force_dialog_beyond_small_screen(shape_desktop, qtbot):
    from orba.presentation.desktop.shape_contributors_dialog import ShapeContributorsDialog
    from orba.infrastructure.project_alignment import ProjectAlignmentService
    desk, service, _, _, _ = shape_desktop
    state = desk.shape_reference_presenter.state
    dialog = ShapeContributorsDialog(state.snapshot, state.definition, ProjectAlignmentService(service.store.path),
                                     lambda _: None, desk.window)
    qtbot.addWidget(dialog, before_close_func=lambda _: dialog.shutdown())
    dialog.resize(360, 360)
    dialog.show()
    qtbot.waitUntil(lambda: dialog.isVisible())
    assert dialog.width() <= 360 and dialog.height() <= 360
    assert dialog.preview_scroll.horizontalScrollBar().maximum() > 0
    dialog.reject()


def test_placement_modes_are_independent_of_grid_visibility_and_keep_validation(shape_desktop, qtbot):
    desk, service, image, job, _ = shape_desktop
    presenter, view = desk.shape_reference_presenter, desk.window.shape_reference_view
    generate(desk, qtbot)
    assert view.placement_mode() == 'grid'
    view.spacing.setValue(2)
    view.grid_visible.setChecked(False)
    presenter.place(-1.2, 1.2)
    first = presenter.draft.sites[0]
    assert first.position == PointPosition(-1, 1)
    assert first.positioning['mode'] == 'grid'
    presenter.place(-1.2, 1.2)
    assert presenter.draft.sites == (first,)
    assert 'already exists' in view.status.text()
    view.free_placement.click()
    assert view.placement_mode() == 'free' and not view.grid_visible.isChecked()
    presenter.place(2.25, 1.75)
    second = presenter.draft.sites[-1]
    assert second.position == PointPosition(2.25, 1.75)
    draft = presenter.draft
    presenter.place(10000, 10000)
    assert presenter.draft == draft
    assert 'inside' in view.status.text()
    view.save.click(); idle(desk, qtbot)
    assert service.load(image.image_id, job.job_id).definition.sites == draft.sites
    # Removing occupancy inspection must not bypass save validation for an invalid draft.
    presenter.draft = replace(presenter.draft, sites=(replace(first, position=PointPosition(10000, 10000)), second))
    presenter.redraw()
    view.save.click(); idle(desk, qtbot)
    assert 'outside' in view.status.text()
    assert service.load(image.image_id, job.job_id).definition.sites == draft.sites
    view.discard.click()
    presenter.historical = True
    presenter.update_controls()
    assert not presenter.site_editable and not view.canvas.editable
    presenter.historical = False
    presenter.update_controls()
