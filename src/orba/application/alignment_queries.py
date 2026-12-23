from __future__ import annotations

from orba.application.alignment_ports import AlignmentInput, AlignmentStore


class GetAlignmentCollection:
    def __init__(self, store: AlignmentStore) -> None:
        self.store = store

    def handle(self, image_id: str, job_id: str) -> AlignmentInput:
        """Return collection metadata together with its current image/candidate context."""
        return self.store.snapshot(image_id, job_id)
