from __future__ import annotations

from pathlib import Path

import pytest

from orba.infrastructure.image_discovery import (
    ImageFolderDiscoveryError,
    discover_supported_image_paths,
)


def test_discovers_only_supported_regular_files_in_deterministic_order(
    tmp_path: Path,
) -> None:
    for name in ("b.PNG", "A.png", "a.TIFF", "c.tif", "notes.txt", "db.sqlite3"):
        (tmp_path / name).write_bytes(b"data")
    (tmp_path / "folder.png").mkdir()

    result = discover_supported_image_paths(tmp_path)

    assert tuple(path.name for path in result) == (
        "A.png",
        "a.TIFF",
        "b.PNG",
        "c.tif",
    )


def test_discovery_is_non_recursive_and_accepts_hidden_supported_files(
    tmp_path: Path,
) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "nested.png").write_bytes(b"nested")
    (tmp_path / ".hidden.png").write_bytes(b"hidden")
    (tmp_path / ".DS_Store").write_bytes(b"ignored")

    result = discover_supported_image_paths(tmp_path)

    assert tuple(path.name for path in result) == (".hidden.png",)


def test_empty_and_unsupported_only_folders_have_no_candidates(tmp_path: Path) -> None:
    assert discover_supported_image_paths(tmp_path) == ()
    (tmp_path / "photo.jpg").write_bytes(b"ignored")
    assert discover_supported_image_paths(tmp_path) == ()


def test_file_symlink_is_included_but_directory_and_broken_links_are_not(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.png"
    target.write_bytes(b"image")
    link = tmp_path / "link.png"
    link.symlink_to(target)
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "nested-link.png").symlink_to(nested, target_is_directory=True)
    (tmp_path / "broken.png").symlink_to(tmp_path / "missing.png")

    result = discover_supported_image_paths(tmp_path)

    assert tuple(path.name for path in result) == ("link.png", "target.png")


@pytest.mark.parametrize("kind", ["missing", "file"])
def test_invalid_folder_is_reported(tmp_path: Path, kind: str) -> None:
    selected = tmp_path / kind
    if kind == "file":
        selected.write_bytes(b"not a directory")

    with pytest.raises(ImageFolderDiscoveryError):
        discover_supported_image_paths(selected)
