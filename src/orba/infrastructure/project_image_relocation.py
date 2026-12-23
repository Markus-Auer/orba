"""Existing-project access and filesystem operations for image relocation."""
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
from stat import S_ISREG
from typing import ContextManager

from sqlalchemy import text

from orba.application.image_relocation import (
    ImageAvailability, ImageFile, FindMissingImages, RelocateRegisteredImages, RelocationResult,
)
from orba.domain.images import RegisteredImage
from orba.infrastructure.database import create_session_factory, session_scope
from orba.infrastructure.image_discovery import discover_relocation_paths
from orba.infrastructure.project_database import (
    _validate_path, _validate_project_database, _create_existing_sqlite_engine,
    _create_existing_writable_sqlite_engine,
)
from orba.infrastructure.sqlalchemy_repositories import SqlAlchemyImageRepository


def _signature(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class ImageRelocationFilesystem:
    def available(self, path: str) -> bool:
        source = Path(path)
        try:
            if not source.is_absolute() or not S_ISREG(source.stat().st_mode):
                return False
            with source.open('rb') as stream:
                if not S_ISREG(os.fstat(stream.fileno()).st_mode):
                    return False
                stream.read(1)
                return True
        except (OSError, ValueError, RuntimeError):
            return False

    def path_key(self, path: str) -> str:
        source = Path(path)
        if not source.is_absolute():
            return path
        try:
            return os.path.normcase(str(source.resolve()))
        except (OSError, RuntimeError, ValueError):
            return os.path.normcase(str(source))

    def discover(self, directory: Path, recursive: bool, check: Callable[[], None],
                 progress: Callable[[str], None]) -> tuple[list[ImageFile], list[str]]:
        paths, errors = discover_relocation_paths(directory, recursive, check, progress)
        files = []
        for path in paths:
            check()
            try:
                info = path.stat()
                if S_ISREG(info.st_mode):
                    files.append(ImageFile(path, _signature(info)))
            except OSError as error:
                errors.append(f"{path}: {error}")
        return files, errors

    def digest(self, file: ImageFile, check: Callable[[], None]) -> str:
        digest = sha256()
        if not self.unchanged(file):
            raise OSError("File changed during discovery")
        with file.path.open('rb') as stream:
            if _signature(os.fstat(stream.fileno())) != file.signature:
                raise OSError("File changed before verification")
            while chunk := stream.read(1024 * 1024):
                check()
                digest.update(chunk)
            if _signature(os.fstat(stream.fileno())) != file.signature or not self.unchanged(file):
                raise OSError("File changed during verification")
        return digest.hexdigest()

    def unchanged(self, file: ImageFile) -> bool:
        try:
            if file.path.resolve(strict=True) != file.path or _signature(file.path.stat()) != file.signature:
                return False
            with file.path.open('rb') as stream:
                return (_signature(os.fstat(stream.fileno())) == file.signature
                        and _signature(file.path.stat()) == file.signature)
        except (OSError, ValueError, RuntimeError):
            return False


class ProjectImageRelocationStore:
    def __init__(self, database_path: Path | str) -> None:
        self.path = Path(database_path).expanduser().resolve()

    @contextmanager
    def _session(self, *, write=False) -> Iterator[SqlAlchemyImageRepository]:
        _validate_path(self.path)
        engine = (_create_existing_writable_sqlite_engine if write else _create_existing_sqlite_engine)(self.path)
        try:
            _validate_project_database(engine, self.path)
            with session_scope(create_session_factory(engine)) as session:
                if write:
                    session.execute(text('BEGIN IMMEDIATE'))
                yield SqlAlchemyImageRepository(session)
        finally:
            engine.dispose()

    def list_images(self) -> list[RegisteredImage]:
        with self._session() as repository:
            return repository.list()

    def transaction(self) -> ContextManager[SqlAlchemyImageRepository]:
        return self._session(write=True)


def find_missing_images(database_path: Path | str, check: Callable[[], None] = lambda: None) -> ImageAvailability:
    return FindMissingImages(ProjectImageRelocationStore(database_path), ImageRelocationFilesystem()).handle(check)


def relocate_images(database_path: Path | str, directory: Path | str, recursive: bool = True, *,
                    check: Callable[[], None] = lambda: None,
                    progress: Callable[[str], None] = lambda _: None) -> RelocationResult:
    return RelocateRegisteredImages(ProjectImageRelocationStore(database_path), ImageRelocationFilesystem()).handle(
        Path(directory), recursive, check=check, progress=progress)
