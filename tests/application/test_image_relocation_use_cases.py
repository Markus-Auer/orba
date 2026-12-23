from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from orba.application.image_relocation import ImageFile, FindMissingImages, RelocateRegisteredImages
from orba.domain.images import RegisteredImage


class Store:
    def __init__(self, images):
        self.images = {image.image_id: image for image in images}

    def list_images(self):
        return list(self.images.values())

    def list(self):
        return self.list_images()

    def update_original_path(self, image_id, new_path):
        self.images[image_id] = replace(self.images[image_id], original_path=new_path)

    @contextmanager
    def transaction(self):
        yield self


class Filesystem:
    def __init__(self, directory, candidates):
        self.directory = directory
        self.candidates = {directory / name: (size, digest) for name, size, digest in candidates}
        self.hashes = Counter()

    def available(self, path):
        return Path(path) in self.candidates

    def path_key(self, path):
        return path

    def discover(self, directory, recursive, check, progress):
        return [ImageFile(path, (0, 0, size, 0, 0)) for path, (size, _) in self.candidates.items()], []

    def unchanged(self, file):
        return True

    def digest(self, file, check):
        self.hashes[file.path.name] += 1
        return self.candidates[file.path][1]


def registered(name, digest):
    return RegisteredImage.create(original_path='/old/' + name, display_name=name,
                                  content_sha256=digest, file_size_bytes=100,
                                  width_px=10, height_px=10, image_format='png')


def test_matching_policy_without_sql_or_qt(tmp_path):
    a, b = 'a' * 64, 'b' * 64
    store = Store([registered('first.png', a), registered('second.png', b)])
    filesystem = Filesystem(tmp_path, [
        ('z-copy.png', 100, a), ('first.png', 100, 'c' * 64), ('maybesize.png', 200, a),
        ('second.png', 100, b), ('a-copy.png', 100, a),
    ])
    assert FindMissingImages(store, filesystem).handle().available == 0
    assert not filesystem.hashes
    result = RelocateRegisteredImages(store, filesystem).handle(tmp_path)
    assert result.availability.available == 2
    assert {Path(entry.new_path).name for entry in result.relocated} == {'second.png', 'a-copy.png'}
    # The incorrect original-name candidate may be encountered in both passes,
    # but is only hashed once. Unrelated sizes are ignored entirely.
    assert filesystem.hashes['first.png'] == 1
    assert not filesystem.hashes['maybesize.png']
    assert all(count == 1 for count in filesystem.hashes.values())
