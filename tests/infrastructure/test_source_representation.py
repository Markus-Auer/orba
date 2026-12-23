"""Representation follows the measurement decoder, not image filenames or colors."""
from hashlib import sha256
import os

import pytest
from PIL import Image

from orba.application.alignment_ports import AlignmentSourceError, CancellationToken
from orba.domain.images import RegisteredImage
from orba.infrastructure.candidate_crops import inspect_source, load_source


def registered(path):
    with Image.open(path) as image:
        width, height = image.size
    return RegisteredImage.create(original_path=str(path), display_name=path.name,
        content_sha256=sha256(path.read_bytes()).hexdigest(), file_size_bytes=path.stat().st_size,
        width_px=width, height_px=height, image_format=path.suffix.lstrip('.'))


@pytest.mark.parametrize('mode,extension,expected', [
    ('L', 'png', 'scalar'), ('RGB', 'png', 'rendered_luminance'),
    ('RGBA', 'png', 'rendered_luminance'), ('P', 'png', 'rendered_luminance'),
    ('LA', 'png', 'rendered_luminance'), ('P', 'tif', 'rendered_luminance'),
    ('RGB', 'tif', 'rendered_luminance'), ('CMYK', 'tif', 'rendered_luminance'),
    ('I;16', 'tif', 'scalar'), ('I;16B', 'tif', 'scalar'), ('I', 'tif', 'scalar'), ('F', 'tif', 'scalar'),
])
def test_decoded_representation_matches_measurement_source(tmp_path, mode, extension, expected):
    path = tmp_path / ('source.' + extension)
    image = Image.new(mode, (12, 8))
    if mode == 'P':
        image.info['transparency'] = 0
    image.save(path)
    source = registered(path)
    info = inspect_source(source, CancellationToken())
    assert info.representation == expected
    pixels = load_source(source, CancellationToken())
    assert (pixels.values.shape[2] == 1) == (expected == 'scalar')


def test_cache_reuse_and_explicit_reinspection_after_same_size_restored_mtime_edit(tmp_path, monkeypatch):
    path = tmp_path / 'source.png'
    Image.new('RGB', (12, 8)).save(path, compress_level=0)
    source = registered(path)
    info = inspect_source(source, CancellationToken())
    import orba.infrastructure.candidate_crops as module
    with monkeypatch.context() as patch:
        patch.setattr(module.Image, 'open', lambda *_: pytest.fail('unnecessary decode'))
        patch.setattr(module, 'sha256', lambda: pytest.fail('unnecessary hash'))
        assert inspect_source(source, CancellationToken(), info) is info
    stat = path.stat()
    Image.new('RGB', (12, 8), 'red').save(path, compress_level=0)
    assert path.stat().st_size == stat.st_size
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(AlignmentSourceError, match='changed since registration'):
        inspect_source(source, CancellationToken())
    path.unlink()
    with pytest.raises(AlignmentSourceError, match='missing or unreadable'):
        inspect_source(source, CancellationToken(), info)


def test_first_tiff_frame_and_dimension_convention(tmp_path):
    path = tmp_path / 'multi.tif'
    Image.new('L', (8, 12)).save(path, save_all=True, append_images=[Image.new('RGB', (8, 12))])
    assert inspect_source(registered(path), CancellationToken()).representation == 'scalar'
