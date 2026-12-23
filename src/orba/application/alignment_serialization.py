"""Portable pose snapshots, retaining the historical non-reflected wire shape."""
from orba.domain.alignment import RigidTransform


def transform_payload(transform: RigidTransform) -> dict:
    value = {"angle": transform.angle, "x": transform.x, "y": transform.y}
    if transform.reflected:
        value["reflected"] = True
    return value


def saved_alignment_transform(row: dict) -> RigidTransform:
    reflected = row.get("manual_reflection_override")
    if reflected is None:
        reflected = row.get("automatic_reflected", False)
    return RigidTransform(row["automatic_angle"] + row["manual_correction"],
                          *row["translation"], reflected).compose(
                              RigidTransform(0, -row["center"][0], -row["center"][1]))


def saved_reference_transform(reference: dict) -> RigidTransform:
    return RigidTransform(reference["angle"], reflected=reference.get("reflected", False)).compose(
        RigidTransform(0, -reference["center"][0], -reference["center"][1]))


def frozen_frame(source_sha256: str, reference: dict) -> dict:
    value = {"source_sha256": source_sha256, **{key: reference[key]
             for key in ("candidate_id", "contour", "center", "angle", "roi")}}
    if reference.get("reflected", False):
        value["reflected"] = True
    return value
