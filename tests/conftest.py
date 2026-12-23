from __future__ import annotations

import pytest
from platformdirs import windows


@pytest.fixture(autouse=True)
def isolate_managed_storage(tmp_path, monkeypatch):
    """Tests must never bootstrap a researcher's real default project or logs."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "user-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "user-state"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    # Native Windows can use Known Folder APIs instead of LOCALAPPDATA. Intercept
    # that boundary too so tests never access real user data/state/log directories.
    monkeypatch.setattr(windows, "get_win_folder", lambda _name: str(tmp_path / "local-app-data"))


@pytest.fixture
def shape_project(tmp_path):
    """Known source geometry and saved transforms, without running registration."""
    from hashlib import sha256
    import numpy as np
    from PIL import Image
    from orba.domain.alignment import AlignmentCollection, CandidateAlignment, ReferenceSnapshot
    from orba.domain.images import RegisteredImage
    from orba.domain.segmentation import SegmentationCandidate, SegmentationJob
    from orba.infrastructure.database import create_sqlite_engine, create_session_factory, session_scope
    from orba.infrastructure.project_initialization import upgrade_project_database
    from orba.infrastructure.sqlalchemy_repositories import SqlAlchemyImageRepository, SqlAlchemySegmentationJobRepository, SqlAlchemySegmentationCandidateRepository
    from orba.infrastructure.sqlalchemy_alignment_repository import SqlAlchemyAlignmentRepository
    from orba.infrastructure.project_shape_reference import ProjectShapeReferenceService
    path, root, source = tmp_path / 'project.sqlite3', tmp_path / 'artifacts', tmp_path / 'source.tif'
    values = np.ones((80, 140), np.float32)
    Image.fromarray(values).save(source)
    image = RegisteredImage.create(original_path=str(source), display_name='synthetic', content_sha256=sha256(source.read_bytes()).hexdigest(),
        file_size_bytes=source.stat().st_size, width_px=140, height_px=80, image_format='tif')
    job = SegmentationJob.create(image_id=image.image_id, strategy_name='mock', settings={}).mark_running().mark_completed()
    candidates = tuple(SegmentationCandidate.create(job_id=job.job_id, contour_points=((x, 20), (x+20, 20), (x+20, 30), (x, 30)),
                       confidence=.9, source='sam') for x in (15, 55, 95))
    rows = tuple(CandidateAlignment(c.candidate_id, job.job_id, (x+10., 25.), quality='ambiguous' if n == 1 else 'aligned')
                 for n, (c, x) in enumerate(zip(candidates, (15, 55, 95))))
    collection = AlignmentCollection(job.job_id, image.content_sha256, 1, 'rigid-masked-v1', {},
        ReferenceSnapshot(candidates[0].candidate_id, candidates[0].contour_points, rows[0].center, 0), 'automatic', 50, rows)
    upgrade_project_database(path)
    engine = create_sqlite_engine(path)
    with session_scope(create_session_factory(engine)) as session:
        SqlAlchemyImageRepository(session).add(image)
        session.flush()
        SqlAlchemySegmentationJobRepository(session).add(job)
        session.flush()
        SqlAlchemySegmentationCandidateRepository(session).add_many(list(candidates))
        session.flush()
        repo = SqlAlchemyAlignmentRepository(session)
        repo.save_collection(collection)
        for row in rows:
            repo.save_alignment(row)
    engine.dispose()
    return ProjectShapeReferenceService(path, root), image, job, candidates


@pytest.fixture
def protein_project(tmp_path, request):
    """Two native scalar DNAOs with a planted feature and independently saved poses."""
    from dataclasses import replace
    from hashlib import sha256
    import numpy as np
    from PIL import Image
    from orba.application.alignment_ports import CancellationToken
    from orba.domain.alignment import AlignmentCollection, CandidateAlignment, ReferenceSnapshot
    from orba.domain.binding_sites import BindingSite, PointPosition
    from orba.domain.images import RegisteredImage, new_id
    from orba.domain.segmentation import SegmentationCandidate, SegmentationJob
    from orba.infrastructure.database import create_sqlite_engine, create_session_factory, session_scope
    from orba.infrastructure.project_initialization import upgrade_project_database
    from orba.infrastructure.sqlalchemy_repositories import SqlAlchemyImageRepository, SqlAlchemySegmentationJobRepository, SqlAlchemySegmentationCandidateRepository
    from orba.infrastructure.sqlalchemy_alignment_repository import SqlAlchemyAlignmentRepository
    from orba.infrastructure.project_shape_reference import ProjectShapeReferenceService
    from orba.infrastructure.project_protein_analysis import ProjectProteinAnalysisService
    path, root, source = tmp_path/'protein.sqlite3', tmp_path/'artifacts', tmp_path/'protein.tif'
    yy, xx = np.indices((96, 192))
    values = 10+.01*xx+.015*yy+np.random.default_rng(43).normal(0, .15, xx.shape)
    values += 12*np.exp(-((xx-48)**2+(yy-48)**2)/(2*3.5**2))
    if getattr(request, "param", "scalar") == "rgb":
        source = tmp_path / 'protein.png'
        gray = np.clip(values * 8, 0, 255).astype(np.uint8)
        Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(source)
    else:
        Image.fromarray(values.astype(np.float32)).save(source)
    image = RegisteredImage.create(original_path=str(source), display_name='Synthetic proteins',
        content_sha256=sha256(source.read_bytes()).hexdigest(), file_size_bytes=source.stat().st_size,
        width_px=192, height_px=96, image_format=source.suffix.lstrip('.'))
    job = SegmentationJob.create(image_id=image.image_id, strategy_name='sam', settings={}).mark_running().mark_completed()
    candidates = tuple(SegmentationCandidate.create(job_id=job.job_id,
        contour_points=((12+x, 12), (83+x, 12), (83+x, 83), (12+x, 83)), confidence=.9, source='sam') for x in (0, 96))
    rows = tuple(CandidateAlignment(c.candidate_id, job.job_id, (48.+x, 48.),
        quality='aligned' if x == 0 else 'ambiguous') for c, x in zip(candidates, (0, 96)))
    collection = AlignmentCollection(job.job_id, image.content_sha256, 1, 'rigid-masked-v1', {},
        ReferenceSnapshot(candidates[0].candidate_id, candidates[0].contour_points, rows[0].center, 0), 'automatic', 120, rows)
    upgrade_project_database(path)
    engine = create_sqlite_engine(path)
    with session_scope(create_session_factory(engine)) as session:
        SqlAlchemyImageRepository(session).add(image); session.flush()
        SqlAlchemySegmentationJobRepository(session).add(job); session.flush()
        SqlAlchemySegmentationCandidateRepository(session).add_many(list(candidates)); session.flush()
        repo = SqlAlchemyAlignmentRepository(session); repo.save_collection(collection)
        for row in rows:
            repo.save_alignment(row)
    engine.dispose()
    shape_service = ProjectShapeReferenceService(path, root)
    definition = shape_service.load(image.image_id, job.job_id).definition
    computation = shape_service.generate(image.image_id, definition, CancellationToken(), lambda *_: None)
    definition = replace(definition, shape_id=computation.shape.shape_id, sites=tuple(
        BindingSite(new_id(), number, PointPosition(x, 0), 'free', {'mode': 'free'}, '', '', radius=5.0) for number, x in ((1, 0), (7, -20))))
    shape_service.save(image.image_id, definition, expected_revision=0, computation=computation)
    return ProjectProteinAnalysisService(path, root), shape_service, image, job, candidates
