from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import stat

from orba.domain.images import normalize_image_format


class ImageFolderDiscoveryError(Exception):
    """The selected folder could not be inspected safely."""


def discover_supported_image_paths(folder_path: Path | str) -> tuple[Path, ...]:
    try:
        folder = Path(folder_path).expanduser().resolve()
    except (OSError, RuntimeError) as error:
        raise ImageFolderDiscoveryError(
            "The selected image folder could not be resolved"
        ) from error

    try:
        if not folder.exists() or not folder.is_dir():
            raise ImageFolderDiscoveryError(
                "The selected image folder is not an accessible directory"
            )
        entries = tuple(folder.iterdir())
    except ImageFolderDiscoveryError:
        raise
    except OSError as error:
        raise ImageFolderDiscoveryError(
            "The selected image folder could not be inspected"
        ) from error

    candidates = []
    for entry in entries:
        try:
            normalize_image_format(entry.suffix)
        except ValueError:
            continue
        if entry.is_file():
            candidates.append(entry)

    return tuple(
        sorted(
            candidates,
            key=lambda path: (path.name.casefold(), path.name, str(path)),
        )
    )


def discover_relocation_paths(
    folder: Path, recursive: bool, check: Callable[[], None], progress: Callable[[str], None],
) -> tuple[list[Path], list[str]]:
    """Discover regular image files, including file links within the chosen tree."""

    try:
        root = folder.expanduser().resolve(strict=True)
        if not root.is_dir():
            raise OSError("The selected path is not a directory")
        # Fail explicitly for an inaccessible root, including nonrecursive searches.
        with os.scandir(root):
            pass
    except (OSError, RuntimeError) as error:
        raise ImageFolderDiscoveryError(f"Could not inspect {folder}: {error}") from error
    errors = []
    paths = []

    def failed(error):
        errors.append(str(error))

    for directory, folders, filenames in os.walk(root, followlinks=False, onerror=failed):
        check()
        progress(f"Searching {directory}…")
        allowed = []
        if recursive:
            for name in sorted(folders):
                check()
                path = Path(directory) / name
                try:
                    info = path.lstat()
                    reparse = getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    if not path.is_symlink() and not reparse:
                        allowed.append(name)
                except OSError as error:
                    failed(error)
        folders[:] = allowed
        for name in filenames:
            check()
            path = Path(directory) / name
            try:
                normalize_image_format(path.suffix)
            except ValueError:
                continue
            try:
                target = path.resolve(strict=True)
                if not target.is_relative_to(root):
                    continue
                normalize_image_format(target.suffix)
                if stat.S_ISREG(target.stat().st_mode):
                    paths.append(target)
            except (OSError, RuntimeError) as error:
                failed(error)
            except ValueError:
                continue
    return sorted(set(paths), key=lambda path: (str(path).casefold(), str(path))), errors
