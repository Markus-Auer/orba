from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json

from PIL import Image
import pytest

from orba.application.alignment_ports import CancellationToken
from orba.application.manage_binding_sites import position_site
from orba.domain.binding_sites import GridSettings, PointPosition
from orba.infrastructure.shape_reference_export import export_paths, publish_reference, reference_document
from orba.presentation.desktop.shape_reference_rendering import render_png


def test_export_png_json_coordinate_mapping_and_mask_roundtrip(shape_project, qapp, tmp_path):
    service, image, job, _ = shape_project
    state = service.load(image.image_id, job.job_id)
    computation = service.generate(image.image_id, state.definition, CancellationToken(), lambda *_: None)
    definition = replace(state.definition, shape_id=computation.shape.shape_id, grid=GridSettings(2))
    definition = position_site(definition, computation.raster, PointPosition(1.1, 1.1), 'grid')
    definition = replace(definition, sites=(replace(definition.sites[0], radius=12.),))
    png, transform = render_png(computation, definition)
    document = reference_document(computation, definition, computation.shape.manifest, False, transform, png)
    destination = tmp_path / 'reference.png'
    paths = publish_reference(destination, png, document, artifact_root=service.store.artifact_root,
                              protected=(service.store.path, image.original_path))
    saved = json.loads(paths[1].read_text())
    assert saved['png_sha256'] == sha256(paths[0].read_bytes()).hexdigest()
    assert saved['grid']['snapping'] == 'clicked-cell-center'
    decoded = bytearray()
    for index, length in enumerate(saved['shape_mask']['runs']):
        decoded.extend(bytes([index % 2])*length)
    assert bytes(decoded) == computation.raster.consensus
    export = Image.open(BytesIO(png)).convert('RGB')
    assert max(export.size) == 1200
    assert export.getpixel((0, 0)) == (255, 255, 255)
    x = round(transform['scale'] + transform['offset_x'])
    y = round(transform['scale'] + transform['offset_y'])
    red, green, blue = export.getpixel((x, y))
    assert blue > red and green > red
    assert saved['sites'][0]['geometry_type'] == 'circle'
    assert saved['schema'] == 'dnao-binding-reference-v2'
    assert saved['sites'][0]['radius'] == 12.
    site = definition.sites[0]
    for coordinate, offset, dimension in ((site.position.x, transform['offset_x'], transform['width']),
                                          (site.position.y, transform['offset_y'], transform['height'])):
        assert (coordinate-site.radius)*transform['scale']+offset >= 19.99
        assert (coordinate+site.radius)*transform['scale']+offset <= dimension-19.99
    with pytest.raises(FileExistsError):
        publish_reference(destination, png, document, artifact_root=service.store.artifact_root, protected=())


def test_protected_export_paths(shape_project):
    service, image, job, _ = shape_project
    for destination in (service.store.artifact_root / 'x.png', service.store.path.with_suffix('.png')):
        protected = (service.store.path, destination)
        with pytest.raises(ValueError):
            export_paths(destination, service.store.artifact_root, protected)


def test_pair_publication_failure_restores_previous_files(tmp_path, monkeypatch):
    import orba.infrastructure.shape_reference_export as module
    png, sidecar = tmp_path / 'reference.png', tmp_path / 'reference.json'
    png.write_bytes(b'old-png')
    sidecar.write_bytes(b'old-json')
    original = module.os.replace
    failed = [False]
    def replace_file(source, destination):
        if destination == sidecar and not failed[0]:
            failed[0] = True
            raise OSError('second file publication failed')
        return original(source, destination)
    monkeypatch.setattr(module.os, 'replace', replace_file)
    with pytest.raises(OSError):
        publish_reference(png, b'new', {'schema': 'test'}, artifact_root=tmp_path / 'artifacts',
                          protected=(), replace_existing=True)
    assert png.read_bytes() == b'old-png'
    assert sidecar.read_bytes() == b'old-json'
    assert not list(tmp_path.glob('.dnao-reference-*'))
