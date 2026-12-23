from __future__ import annotations

from pathlib import Path

import pytest

from orba.application.remove_registered_image import (
    SegmentationArtifactReference,
)
from orba.infrastructure.project_artifacts import (
    ArtifactCleanupIssueReason,
    cleanup_segmentation_artifacts,
)


def test_cleanup_removes_managed_overlay_and_empty_job_directory(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    overlay = artifact_root / "segmentations" / "job-1" / "overlay.png"
    overlay.parent.mkdir(parents=True)
    overlay.write_bytes(b"overlay")

    result = cleanup_segmentation_artifacts(
        artifact_root,
        (_reference("job-1", overlay),),
    )

    assert result.removed_file_count == 1
    assert result.issues == ()
    assert not overlay.exists()
    assert not overlay.parent.exists()
    assert artifact_root.exists()


def test_cleanup_treats_missing_overlay_as_clean_and_removes_empty_directory(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    job_directory = artifact_root / "segmentations" / "job-1"
    job_directory.mkdir(parents=True)

    result = cleanup_segmentation_artifacts(
        artifact_root,
        (_reference("job-1", job_directory / "overlay.png"),),
    )

    assert result.removed_file_count == 0
    assert result.issues == ()
    assert not job_directory.exists()


@pytest.mark.parametrize(
    ("job_id", "stored_path"),
    [
        ("../outside", "outside.png"),
        ("job-1", "outside.png"),
        ("job-1", "artifacts/segmentations/job-2/overlay.png"),
    ],
)
def test_cleanup_refuses_unsafe_references(
    tmp_path: Path,
    job_id: str,
    stored_path: str,
) -> None:
    external = tmp_path / "outside.png"
    external.write_bytes(b"keep")
    path = external if stored_path == "outside.png" else tmp_path / stored_path

    result = cleanup_segmentation_artifacts(
        tmp_path / "artifacts",
        (_reference(job_id, path),),
    )

    assert result.removed_file_count == 0
    assert result.issues[0].reason is ArtifactCleanupIssueReason.UNSAFE_REFERENCE
    assert external.read_bytes() == b"keep"


def test_cleanup_refuses_symlink_overlay(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    external = tmp_path / "source.png"
    external.write_bytes(b"source")
    overlay = artifact_root / "segmentations" / "job-1" / "overlay.png"
    overlay.parent.mkdir(parents=True)
    overlay.symlink_to(external)

    result = cleanup_segmentation_artifacts(
        artifact_root,
        (_reference("job-1", overlay),),
    )

    assert result.removed_file_count == 0
    assert result.issues[0].reason is (
        ArtifactCleanupIssueReason.UNEXPECTED_FILE_TYPE
    )
    assert overlay.is_symlink()
    assert external.read_bytes() == b"source"


def test_cleanup_reports_nonempty_job_directory_without_recursive_deletion(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    job_directory = artifact_root / "segmentations" / "job-1"
    overlay = job_directory / "overlay.png"
    unexpected = job_directory / "keep.txt"
    job_directory.mkdir(parents=True)
    overlay.write_bytes(b"overlay")
    unexpected.write_bytes(b"keep")

    result = cleanup_segmentation_artifacts(
        artifact_root,
        (_reference("job-1", overlay),),
    )

    assert result.removed_file_count == 1
    assert result.issues[0].reason is (
        ArtifactCleanupIssueReason.DIRECTORY_DELETE_FAILED
    )
    assert unexpected.read_bytes() == b"keep"


def test_cleanup_reports_unlink_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact_root = tmp_path / "artifacts"
    overlay = artifact_root / "segmentations" / "job-1" / "overlay.png"
    overlay.parent.mkdir(parents=True)
    overlay.write_bytes(b"overlay")
    original_unlink = Path.unlink

    def fail_overlay_unlink(path: Path, *args, **kwargs) -> None:
        if path == overlay:
            raise PermissionError("denied")
        original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_overlay_unlink)

    result = cleanup_segmentation_artifacts(
        artifact_root,
        (_reference("job-1", overlay),),
    )

    assert result.removed_file_count == 0
    assert result.issues[0].reason is (
        ArtifactCleanupIssueReason.FILE_DELETE_FAILED
    )
    assert overlay.exists()


def _reference(job_id: str, path: Path) -> SegmentationArtifactReference:
    return SegmentationArtifactReference(job_id, str(path))
