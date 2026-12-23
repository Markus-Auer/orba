from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from stat import S_ISREG

from orba.application.remove_registered_image import (
    SegmentationArtifactReference,
)


class ArtifactCleanupIssueReason(str, Enum):
    ROOT_UNAVAILABLE = "root_unavailable"
    UNSAFE_REFERENCE = "unsafe_reference"
    UNEXPECTED_FILE_TYPE = "unexpected_file_type"
    FILE_DELETE_FAILED = "file_delete_failed"
    DIRECTORY_DELETE_FAILED = "directory_delete_failed"


@dataclass(frozen=True)
class ArtifactCleanupIssue:
    job_id: str
    reason: ArtifactCleanupIssueReason


@dataclass(frozen=True)
class ArtifactCleanupResult:
    removed_file_count: int
    issues: tuple[ArtifactCleanupIssue, ...]


def cleanup_segmentation_artifacts(
    artifact_root: Path | str,
    artifacts: tuple[SegmentationArtifactReference, ...],
) -> ArtifactCleanupResult:
    try:
        root = Path(artifact_root).expanduser().resolve(strict=False)
        segmentation_root = (root / "segmentations").resolve(strict=False)
    except OSError:
        return ArtifactCleanupResult(
            removed_file_count=0,
            issues=tuple(
                ArtifactCleanupIssue(
                    artifact.job_id,
                    ArtifactCleanupIssueReason.ROOT_UNAVAILABLE,
                )
                for artifact in artifacts
            ),
        )

    removed_file_count = 0
    issues: list[ArtifactCleanupIssue] = []
    for artifact in artifacts:
        issue, removed = _cleanup_artifact(segmentation_root, artifact)
        removed_file_count += int(removed)
        if issue is not None:
            issues.append(issue)

    return ArtifactCleanupResult(
        removed_file_count=removed_file_count,
        issues=tuple(issues),
    )


def _cleanup_artifact(
    segmentation_root: Path,
    artifact: SegmentationArtifactReference,
) -> tuple[ArtifactCleanupIssue | None, bool]:
    if not _is_safe_job_id(artifact.job_id):
        return _issue(artifact, ArtifactCleanupIssueReason.UNSAFE_REFERENCE), False

    try:
        job_directory = (
            segmentation_root / artifact.job_id
        ).resolve(strict=False)
        expected_path = job_directory / "overlay.png"
        stored_candidate = Path(artifact.visualization_path).expanduser()
        stored_path = (
            stored_candidate.parent.resolve(strict=False)
            / stored_candidate.name
        )
    except OSError:
        return _issue(artifact, ArtifactCleanupIssueReason.UNSAFE_REFERENCE), False

    if (
        job_directory.parent != segmentation_root
        or not job_directory.is_relative_to(segmentation_root)
        or stored_path != expected_path
    ):
        return _issue(artifact, ArtifactCleanupIssueReason.UNSAFE_REFERENCE), False

    try:
        mode = stored_path.lstat().st_mode
    except FileNotFoundError:
        return _remove_empty_job_directory(job_directory, artifact), False
    except OSError:
        return _issue(artifact, ArtifactCleanupIssueReason.FILE_DELETE_FAILED), False

    if not S_ISREG(mode):
        return _issue(
            artifact,
            ArtifactCleanupIssueReason.UNEXPECTED_FILE_TYPE,
        ), False

    try:
        stored_path.unlink()
    except OSError:
        return _issue(artifact, ArtifactCleanupIssueReason.FILE_DELETE_FAILED), False

    return _remove_empty_job_directory(job_directory, artifact), True


def _remove_empty_job_directory(
    job_directory: Path,
    artifact: SegmentationArtifactReference,
) -> ArtifactCleanupIssue | None:
    try:
        job_directory.rmdir()
    except FileNotFoundError:
        return None
    except OSError:
        return _issue(
            artifact,
            ArtifactCleanupIssueReason.DIRECTORY_DELETE_FAILED,
        )
    return None


def _is_safe_job_id(job_id: str) -> bool:
    return (
        bool(job_id)
        and job_id not in {".", ".."}
        and "/" not in job_id
        and "\\" not in job_id
    )


def _issue(
    artifact: SegmentationArtifactReference,
    reason: ArtifactCleanupIssueReason,
) -> ArtifactCleanupIssue:
    return ArtifactCleanupIssue(job_id=artifact.job_id, reason=reason)
