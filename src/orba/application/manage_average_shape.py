"""Generation and conservative coordinate reconciliation, without image/Qt imports."""
from dataclasses import asdict, replace
from math import isclose

from orba.application.alignment_ports import CancellationToken
from orba.application.alignment_serialization import saved_alignment_transform, saved_reference_transform
from orba.application.average_shape_ports import ShapeProcessor, ShapeReferenceStore
from orba.domain.alignment import RigidTransform
from orba.domain.binding_sites import PointPosition
from orba.domain.images import utc_now


class GenerateAverageShape:
    def __init__(self, store: ShapeReferenceStore, processor: ShapeProcessor):
        self.store, self.processor = store, processor

    def handle(self, image_id, definition, *, cancel=None, progress=lambda *_: None):
        cancel = cancel or CancellationToken()
        snapshot = self.store.snapshot(image_id, definition.job_id)
        return self.processor.compute(snapshot, definition, cancel, progress)


def reference_suggestion(saved_manifest: dict, current_manifest: dict) -> tuple[RigidTransform, str] | None:
    old, new = saved_manifest["geometry"], current_manifest["geometry"]
    if any(old[k] != new[k] for k in ("image_id", "job_id", "source_sha256", "dimensions", "roi")):
        return None
    collection = current_manifest["provenance"]["collection"]
    if not collection:
        return None
    ref = collection["reference"]
    candidate = next((c for c in old["candidates"] if c["candidate_id"] == ref["candidate_id"]), None)
    old_collection = saved_manifest["provenance"]["collection"]
    bridge = next((a for a in old_collection["alignments"] if a["candidate_id"] == ref["candidate_id"]), None) if old_collection else None
    if candidate is None or candidate["contour"] != ref["contour"] or bridge is None or bridge["quality"] == "unalignable":
        return None
    previous = saved_alignment_transform(bridge)
    desired = saved_reference_transform(ref)
    return desired.compose(previous.inverse()), ref["candidate_id"]


def exact_quarter_turn(saved_manifest: dict, current_manifest: dict) -> int | None:
    old, new = saved_manifest["geometry"], current_manifest["geometry"]
    if any(old[k] != new[k] for k in old if k != "candidates"):
        return None
    oc, nc = saved_manifest["provenance"]["collection"], current_manifest["provenance"]["collection"]
    if not oc or not nc or any(oc[k] != nc[k] for k in ("settings", "algorithm_version", "reference_mode")):
        return None
    if any(oc["reference"][k] != nc["reference"][k] for k in oc["reference"] if k != "angle"):
        return None
    if oc["reference"].get("reflected", False) != nc["reference"].get("reflected", False):
        return None
    delta = RigidTransform(nc["reference"]["angle"] - oc["reference"]["angle"]).angle
    turns = round(delta / 90) % 4
    if turns == 0 or not isclose(delta, RigidTransform(turns * 90).angle, abs_tol=1e-8):
        return None
    if len(old["candidates"]) != len(new["candidates"]):
        return None
    for a, b in zip(old["candidates"], new["candidates"]):
        if any(a[k] != b[k] for k in a if k != "transform"):
            return None
    previous_rows = {a["candidate_id"]: a for a in oc["alignments"]}
    current_rows = {a["candidate_id"]: a for a in nc["alignments"]}
    if previous_rows.keys() != current_rows.keys():
        return None
    frame = RigidTransform(turns * 90)
    for identity, a in previous_rows.items():
        b = current_rows[identity]
        if (a.get("automatic_reflected", False) != b.get("automatic_reflected", False)
                or saved_alignment_transform(a).reflected != saved_alignment_transform(b).reflected):
            return None
        if a["center"] != b["center"] or a["manual_correction"] != b["manual_correction"] or a["manual_override"] != b["manual_override"]:
            return None
        expected_angle = RigidTransform(a["automatic_angle"] + turns * 90).angle
        if abs(RigidTransform(b["automatic_angle"] - expected_angle).angle) > 1e-8:
            return None
        if any(abs(x-y) > 1e-8 for x, y in zip(frame.apply(a["translation"]), b["translation"])):
            return None
    return turns


def transform_sites(definition, frame, *, kind, bridge_id=None, quarter_turns=None):
    now = utc_now().isoformat()
    sites = []
    for site in definition.sites:
        history = {"mode": kind, "previous": site.positioning, "transform": asdict(frame), "bridge_id": bridge_id}
        if quarter_turns is not None and site.positioning.get("mode") == "grid":
            history = dict(site.positioning)
            i, j = history["column"], history["row"]
            for _ in range(quarter_turns % 4):
                i, j = -j - 1, i
            history.update(column=i, row=j)
        sites.append(replace(site, position=PointPosition(*frame.apply((site.position.x, site.position.y))),
                             positioning=history, updated_at=now))
    return replace(definition, sites=tuple(sites), review={"method": kind, "transform": asdict(frame), "bridge_id": bridge_id})
