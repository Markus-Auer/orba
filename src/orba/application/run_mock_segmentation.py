from __future__ import annotations

from dataclasses import dataclass

from orba.application.run_segmentation import (RunSegmentation, RunSegmentationCommand, RunSegmentationResult,)
from orba.application.segmentation_ports import SegmentationStrategy
from orba.domain.repositories import (ImageRepository, SegmentationCandidateRepository, SegmentationJobRepository,)
from orba.domain.segmentation import SegmentationCandidate, SegmentationJob


@dataclass(frozen=True)
class RunMockSegmentationCommand:
    image_id: str


@dataclass(frozen=True)
class RunMockSegmentationResult:
    job: SegmentationJob
    candidates: list[SegmentationCandidate]


class RunMockSegmentation:
    def __init__(self, image_repository: ImageRepository, job_repository: SegmentationJobRepository, candidate_repository: SegmentationCandidateRepository, segmentation_strategy: SegmentationStrategy,) -> None:
        self._image_repository = image_repository
        self._job_repository = job_repository
        self._candidate_repository = candidate_repository
        self._segmentation_strategy = segmentation_strategy

    def handle(self, command: RunMockSegmentationCommand) -> RunMockSegmentationResult:
        handler = RunSegmentation(self._image_repository, self._job_repository, self._candidate_repository, self._segmentation_strategy,)
        result: RunSegmentationResult = handler.handle(RunSegmentationCommand(image_id=command.image_id))
        return RunMockSegmentationResult(job=result.job, candidates=result.candidates)
