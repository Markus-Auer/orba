"""Restore access to registered images using their existing content identity."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import ContextManager, Protocol

from orba.domain.images import RegisteredImage
from orba.domain.repositories import ImageRepository


class RelocationCancelled(Exception):
    pass


@dataclass(frozen=True)
class ImageAvailability:
    total: int
    missing: tuple[RegisteredImage, ...]

    @property
    def available(self) -> int:
        return self.total - len(self.missing)


@dataclass(frozen=True)
class ImageFile:
    path: Path
    signature: tuple[int, ...]

    @property
    def size(self) -> int:
        return self.signature[2]


@dataclass(frozen=True)
class RelocatedImage:
    image_id: str
    old_path: str
    new_path: str


@dataclass(frozen=True)
class RelocationResult:
    availability: ImageAvailability
    relocated: tuple[RelocatedImage, ...] = ()
    errors: tuple[str, ...] = ()


class RelocationFilesystem(Protocol):
    def available(self, path: str) -> bool: ...
    def path_key(self, path: str) -> str: ...
    def discover(self, directory: Path, recursive: bool, check: Callable[[], None],
                 progress: Callable[[str], None]) -> tuple[list[ImageFile], list[str]]: ...
    def digest(self, file: ImageFile, check: Callable[[], None]) -> str: ...
    def unchanged(self, file: ImageFile) -> bool: ...


class RelocationStore(Protocol):
    def list_images(self) -> list[RegisteredImage]: ...
    def transaction(self) -> ContextManager[ImageRepository]: ...


class FindMissingImages:
    def __init__(self, store: RelocationStore, filesystem: RelocationFilesystem):
        self.store, self.filesystem = store, filesystem

    def handle(self, check: Callable[[], None] = lambda: None) -> ImageAvailability:
        return self.inspect(self.store.list_images(), check)

    def inspect(self, images: list[RegisteredImage], check: Callable[[], None]) -> ImageAvailability:
        missing = []
        for image in images:
            check()
            if not self.filesystem.available(image.original_path):
                missing.append(image)
        return ImageAvailability(len(images), tuple(missing))


def original_filename(path: str) -> str:
    # Windows registration uses drive/UNC paths with backslashes. POSIX filenames
    # can themselves contain backslashes, so preserve those for POSIX paths.
    if path.startswith('/'):
        return PurePosixPath(path).name
    return PureWindowsPath(path).name


class RelocateRegisteredImages:
    def __init__(self, store: RelocationStore, filesystem: RelocationFilesystem):
        self.store, self.filesystem = store, filesystem
        self.find = FindMissingImages(store, filesystem)

    def handle(self, directory: Path, recursive: bool = True, *,
               check: Callable[[], None] = lambda: None,
               progress: Callable[[str], None] = lambda _: None) -> RelocationResult:
        images = self.store.list_images()
        availability = self.find.inspect(images, check)
        if not availability.missing:
            return RelocationResult(availability)
        files, errors = self.filesystem.discover(directory, recursive, check, progress)
        files.sort(key=lambda file: (str(file.path).casefold(), str(file.path)))
        by_size = defaultdict(list)
        by_name = defaultdict(list)
        for file in files:
            check()
            by_size[file.size].append(file)
            by_name[(file.size, file.path.name.casefold())].append(file)
        owners = self._owners(images)
        claimed = set()
        digests = {}
        matches = {}
        conflicts = defaultdict(set)
        # Give all original-name matches priority over renamed copies.
        for named in (True, False):
            for image in availability.missing:
                check()
                if image.image_id in matches:
                    continue
                name = original_filename(image.original_path)
                candidates = (by_name[(image.file_size_bytes, name.casefold())] if named
                              else by_size[image.file_size_bytes])
                if named:
                    candidates = sorted(candidates, key=lambda file: file.path.name != name)
                for file in candidates:
                    check()
                    key = self.filesystem.path_key(str(file.path))
                    if key in claimed or owners.get(key, set()) - {image.image_id}:
                        if named:
                            conflicts[image.image_id].add(str(file.path))
                        continue
                    if key not in digests:
                        progress(f"Verifying {file.path.name}…")
                        try:
                            digests[key] = self.filesystem.digest(file, check)
                        except OSError as error:
                            errors.append(f"{file.path}: {error}")
                            digests[key] = None
                    if digests[key] == image.content_sha256.lower():
                        matches[image.image_id] = (image, file)
                        claimed.add(key)
                        break
        for image in availability.missing:
            if image.image_id not in matches:
                for path in sorted(conflicts[image.image_id]):
                    errors.append(f"{image.display_name}: destination already registered or selected: {path}")
        check()
        if not matches:
            return RelocationResult(self.find.handle(check), errors=tuple(errors))

        progress("Saving verified image paths…")
        relocated = []
        with self.store.transaction() as repository:
            current = repository.list()
            current_by_id = {image.image_id: image for image in current}
            current_availability = self.find.inspect(current, check)
            missing_ids = {image.image_id for image in current_availability.missing}
            owners = self._owners(current)
            for image, file in matches.values():
                check()
                key = self.filesystem.path_key(str(file.path))
                if (current_by_id.get(image.image_id) != image or image.image_id not in missing_ids
                        or owners.get(key, set()) - {image.image_id}
                        or not self.filesystem.unchanged(file)):
                    errors.append(f"{image.display_name}: image or destination changed during the search")
                    continue
                repository.update_original_path(image.image_id, str(file.path))
                relocated.append(RelocatedImage(image.image_id, image.original_path, str(file.path)))
                owners.setdefault(key, set()).add(image.image_id)
            # A large batch may take time even after hashing. Recheck all
            # selected destinations before committing, discarding changed files.
            verified = []
            for entry in relocated:
                check()
                if self.filesystem.unchanged(matches[entry.image_id][1]):
                    verified.append(entry)
                else:
                    repository.update_original_path(entry.image_id, entry.old_path)
                    errors.append(f"{entry.new_path}: file changed before saving")
            relocated = verified
            check()  # Last cancellation point before the transaction commits.
        relocated_ids = {entry.image_id for entry in relocated}
        remaining = tuple(image for image in current_availability.missing if image.image_id not in relocated_ids)
        return RelocationResult(ImageAvailability(current_availability.total, remaining), tuple(relocated), tuple(errors))

    def _owners(self, images: list[RegisteredImage]) -> dict[str, set[str]]:
        owners = defaultdict(set)
        for image in images:
            owners[self.filesystem.path_key(image.original_path)].add(image.image_id)
        return owners
