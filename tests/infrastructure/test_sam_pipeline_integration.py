from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest

from orba.application.segmentation_ports import SamRoiMode
from orba.application.run_segmentation import (
    RunSegmentation,
    RunSegmentationCommand,
)
from orba.application.sam_ports import (
    SamMaskCandidate,
    SamSegmentationResponse,
)
from orba.domain.images import RegisteredImage, utc_now
from orba.infrastructure.sam_preprocessing import (
    PillowSamInputPreprocessor,
)
from orba.infrastructure.sam_strategy import SamSegmentationStrategy
from orba.infrastructure.visualization import (
    PillowSegmentationVisualizationWriter,
)


class InMemoryImageRepository:
    def __init__(self, image: RegisteredImage) -> None:
        self.image = image

    def get(self, image_id: str) -> RegisteredImage | None:
        return self.image if image_id == self.image.image_id else None


class InMemoryJobRepository:
    def __init__(self) -> None:
        self.jobs = {}

    def add(self, job) -> None:
        self.jobs[job.job_id] = job

    def update(self, job) -> None:
        self.jobs[job.job_id] = job


class InMemoryCandidateRepository:
    def __init__(self) -> None:
        self.candidates = []

    def add_many(self, candidates) -> None:
        self.candidates.extend(candidates)


class RecordingSamGateway:
    def __init__(self) -> None:
        self.prepared_inputs = []

    def segment(self, prepared_input, *, points_per_side):
        self.prepared_inputs.append(prepared_input)
        return SamSegmentationResponse(
            model_name="test-sam",
            metadata={
                "points_per_side": points_per_side,
                "width": prepared_input.prepared_width_px,
                "height": prepared_input.prepared_height_px,
            },
            masks=[
                SamMaskCandidate(
                    contour_points=((10, 10), (20, 10), (20, 20), (10, 20)),
                    confidence=0.9,
                    area_px=100.0,
                ),
                SamMaskCandidate(
                    contour_points=((0, 0), (79, 0), (79, 79), (0, 79)),
                    confidence=0.99,
                    area_px=6200.0,
                ),
            ],
        )


@pytest.mark.parametrize("roi_mode", list(SamRoiMode))
def test_complete_rendered_image_is_mapped_back_for_overlay(
    tmp_path: Path, roi_mode: SamRoiMode,
) -> None:
    source_path = tmp_path / "rendered-afm.png"
    source = Image.new("RGBA", (120, 100), (0, 0, 0, 0))
    source.paste(Image.new("RGBA", (80, 80), (60, 30, 10, 255)), (10, 10))
    source.paste(Image.new("RGBA", (5, 80), (255, 220, 0, 255)), (100, 10))
    source.save(source_path)
    original_bytes = source_path.read_bytes()
    image = _registered_image(source_path)
    gateway = RecordingSamGateway()
    strategy = SamSegmentationStrategy(
        preprocessor=PillowSamInputPreprocessor(roi_mode=roi_mode),
        gateway=gateway,
    )
    jobs = InMemoryJobRepository()
    candidates = InMemoryCandidateRepository()
    artifact_root = tmp_path / "artifacts"

    result = RunSegmentation(
        InMemoryImageRepository(image),
        jobs,
        candidates,
        strategy,
        PillowSegmentationVisualizationWriter(),
        artifact_root,
    ).handle(
        RunSegmentationCommand(image_id=image.image_id, write_visualization=True)
    )

    assert len(gateway.prepared_inputs) == 1
    prepared = gateway.prepared_inputs[0]
    automatic = roi_mode is SamRoiMode.AUTOMATIC
    width, height = (80, 80) if automatic else (120, 100)
    offset = 10 if automatic else 0
    assert (prepared.prepared_width_px, prepared.prepared_height_px) == (width, height)
    assert (prepared.geometry.roi_x_px, prepared.geometry.roi_y_px) == (offset, offset)
    assert len(result.candidates) == 1
    assert result.candidates[0].contour_points == (
        (10 + offset, 10 + offset),
        (20 + offset, 10 + offset),
        (20 + offset, 20 + offset),
        (10 + offset, 20 + offset),
    )
    assert candidates.candidates == result.candidates

    persisted_job = jobs.jobs[result.job.job_id]
    assert persisted_job.settings["preprocessing_result"]["roi"] == {
        "x": offset,
        "y": offset,
        "width": width,
        "height": height,
    }
    assert persisted_job.settings["preprocessing_result"]["coordinate_transform"] == {
        "type": "axis_aligned_scale_translate",
        "offset_x_px": offset,
        "offset_y_px": offset,
        "scale_x": 1.0,
        "scale_y": 1.0,
    }
    assert persisted_job.settings["sam_result"] == {"model_name": "test-sam", "points_per_side": 32}
    assert persisted_job.settings["preprocessing"]["roi_mode"] == roi_mode.value
    assert source_path.read_bytes() == original_bytes

    assert result.visualization_path is not None
    with Image.open(result.visualization_path) as overlay:
        assert overlay.mode == "RGBA"
        assert overlay.size == (120, 100)
        assert overlay.getpixel((0, 0)) == source.getpixel((0, 0))
        assert overlay.getpixel((119, 99)) == source.getpixel((119, 99))
        assert overlay.getpixel((102, 50)) == source.getpixel((102, 50))
        candidate_center = (15 + offset, 15 + offset)
        assert overlay.getpixel(candidate_center) != source.getpixel(candidate_center)


def _registered_image(path: Path) -> RegisteredImage:
    return RegisteredImage(
        image_id="image-1",
        original_path=str(path),
        display_name=path.name,
        content_sha256="a" * 64,
        file_size_bytes=path.stat().st_size,
        width_px=120,
        height_px=100,
        image_format="png",
        registered_at=utc_now(),
    )
