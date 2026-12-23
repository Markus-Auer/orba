"""Alignment orchestration and reference-frame policy, independent of Qt/SQL/image libraries."""
from __future__ import annotations

from orba.application.alignment_ports import (
    ALGORITHM_VERSION, AlignmentSettings, AlignmentStore, AlignmentProcessor,
    CancellationToken, Progress, StaleAlignmentError, AlignmentRecipeError,
)
from orba.domain.alignment import AlignmentCollection, ReferenceSnapshot, RigidTransform, reference_frame_change, wrap_angle


def reference_orientation_delta(collection: AlignmentCollection | None) -> float | None:
    """Difference between the saved displayed reference and its frozen anchor."""
    if collection:
        row = next((a for a in collection.alignments if a.candidate_id == collection.reference.candidate_id), None)
        if row and row.quality != "unalignable":
            delta = wrap_angle(row.final_angle - collection.reference.angle)
            return delta if abs(delta) > 1e-8 or row.final_reflected != collection.reference.reflected else None
    return None


class RunAlignment:
    def __init__(self, store: AlignmentStore, processor: AlignmentProcessor) -> None:
        self.store, self.processor = store, processor

    def handle(self, image_id: str, job_id: str, *, mode: str = "missing",
               candidate_id: str | None = None, desired_reference_angle: float | None = None,
               adopt_reference_orientation: bool = False,
               expected_generation: int | None = None, expected_reference_revision: int | None = None,
               settings: AlignmentSettings | None = None,
               cancel: CancellationToken | None = None,
               progress: Progress = lambda *_: None) -> AlignmentCollection | None:
        if mode not in {"missing", "selected", "all", "reference"}:
            raise ValueError("Unknown alignment execution mode")
        cancel = cancel or CancellationToken()
        cancel.check()
        snapshot = self.store.snapshot(image_id, job_id)
        old = snapshot.collection
        if expected_generation is not None and (old is None or old.generation != expected_generation):
            raise StaleAlignmentError("Collection changed after confirmation; review and retry")
        if expected_reference_revision is not None:
            bridge = next((a for a in old.alignments if a.candidate_id == candidate_id), None) if old else None
            if bridge is None or bridge.revision != expected_reference_revision:
                raise StaleAlignmentError("Reference was edited after confirmation; review and retry")
        if adopt_reference_orientation and (mode != "reference" or old is None
                or candidate_id != old.reference.candidate_id or desired_reference_angle is not None):
            raise ValueError("Displayed-frame adoption requires the current reference and its saved displayed angle")
        if not snapshot.candidates:
            return old
        if old and mode in {"missing", "selected"} and old.algorithm_version != ALGORITHM_VERSION:
            raise AlignmentRecipeError("Use Recalculate All Alignments to update this collection's algorithm recipe")
        recipe = settings or (AlignmentSettings(**old.settings) if old else AlignmentSettings())
        if old and recipe.as_dict() != AlignmentSettings(**old.settings).as_dict() and mode != "all":
            raise ValueError("Changing the recipe requires an explicit collection re-run")
        present = {a.candidate_id for a in old.alignments} if old else set()
        ids = tuple(c.candidate_id for c in snapshot.candidates
                    if mode != "missing" or c.candidate_id not in present)
        if mode == "selected":
            ids = tuple(i for i in ids if i == candidate_id)
            if not ids:
                raise ValueError("Select an active candidate")
        if not ids:
            return old
        reference = old.reference if old else None
        frame = RigidTransform()
        reference_mode = old.reference_mode if old else "automatic"
        if mode == "reference":
            previous = next((a for a in old.alignments if a.candidate_id == candidate_id), None) if old else None
            candidate = next((c for c in snapshot.candidates if c.candidate_id == candidate_id), None)
            if previous is None or candidate is None or previous.quality == "unalignable":
                raise ValueError("A reference requires a valid saved alignment of an active candidate")
            angle = previous.final_angle if desired_reference_angle is None else desired_reference_angle
            frame = reference_frame_change(previous, angle)
            if adopt_reference_orientation:
                # Transfer from the OLD frozen orientation, not the edited row.
                frame = RigidTransform(angle, reflected=previous.final_reflected).compose(
                    RigidTransform(old.reference.angle, reflected=old.reference.reflected).inverse())
            reference = ReferenceSnapshot(candidate.candidate_id, candidate.contour_points,
                                          previous.center, angle,
                                          tuple(c.contour_points for c in snapshot.candidates if c != candidate), snapshot.roi,
                                          reflected=previous.final_reflected)
            reference_mode = "manual"
        reference, canvas, estimates = self.processor.compute(snapshot, ids, recipe, reference, cancel, progress)
        cancel.check()
        collection = AlignmentCollection(job_id, snapshot.image.content_sha256,
                                         old.generation + 1 if old else 1,
                                         ALGORITHM_VERSION, recipe.as_dict(), reference,
                                         reference_mode, canvas, estimates)
        return self.store.publish(snapshot, collection, cancel, mode=mode, frame=frame)


class SetAlignmentCorrection:
    def __init__(self, store: AlignmentStore) -> None:
        self.store = store

    def handle(self, image_id: str, job_id: str, candidate_id: str, correction: float,
               *, revision: int, generation: int, reset: bool = False,
               reflected: bool | None = None) -> AlignmentCollection:
        return self.store.set_correction(image_id, job_id, candidate_id, correction,
                                         revision=revision, generation=generation, reset=reset, reflected=reflected)


class RotateAlignmentFrame:
    def __init__(self, store: AlignmentStore) -> None:
        self.store = store

    def handle(self, image_id: str, job_id: str, angle: float, *, generation: int) -> AlignmentCollection:
        return self.store.rotate_frame(image_id, job_id, angle, generation=generation)
