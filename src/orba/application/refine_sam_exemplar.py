from __future__ import annotations

from collections.abc import Callable

from orba.application.prepare_sam_input import (
    PrepareSamInput,
    PrepareSamInputCommand,
    PreparedSamInput,
)
from orba.application.segmentation_ports import SamExemplarBox, SamExemplarRefinement


class RefineSamExemplar:
    def __init__(
        self,
        prepare_input: PrepareSamInput,
        refine: Callable[[PreparedSamInput, SamExemplarBox], SamExemplarRefinement],
    ) -> None:
        self._prepare_input = prepare_input
        self._refine = refine

    def handle(self, image_id: str, original_box: SamExemplarBox) -> SamExemplarRefinement:
        prepared = self._prepare_input.handle(PrepareSamInputCommand(image_id))
        return self._refine(prepared, original_box)
