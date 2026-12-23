"""Array-free contracts for native-pixel protein analysis."""
from dataclasses import dataclass
from typing import Protocol

from orba.application.alignment_ports import AlignmentInput, CancellationToken, Progress
from orba.application.average_shape_ports import ShapeRaster
from orba.domain.binding_sites import BindingSiteMap
from orba.domain.protein_analysis import ProteinAnalysisRun, ProteinAnalysisSettings


class StaleProteinAnalysisError(ValueError):
    pass


@dataclass(frozen=True)
class ProteinAnalysisInput:
    alignment: AlignmentInput
    definition: BindingSiteMap
    raster: ShapeRaster
    manifest: dict
    input_fingerprint: str
    latest_analysis_id: str | None


@dataclass(frozen=True)
class AutomaticOccupancyInput:
    alignment: AlignmentInput
    definition: BindingSiteMap
    manifest: dict
    document: dict
    input_fingerprint: str


class ProteinAnalysisProcessor(Protocol):
    def compute(self, snapshot: ProteinAnalysisInput, settings: ProteinAnalysisSettings,
                cancel: CancellationToken, progress: Progress) -> ProteinAnalysisRun: ...


class ProteinAnalysisStore(Protocol):
    def capture(self, image_id: str, job_id: str, settings: ProteinAnalysisSettings,
                *, acknowledge_outdated: bool = False, cancel: CancellationToken | None = None,
                rendered_luminance_acknowledged: bool | None = None) -> ProteinAnalysisInput: ...

    def publish(self, snapshot: ProteinAnalysisInput, run: ProteinAnalysisRun,
                cancel: CancellationToken) -> ProteinAnalysisRun: ...
