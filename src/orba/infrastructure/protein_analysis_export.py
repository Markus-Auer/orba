"""Automatic score matrix and explicit status/review/provenance companions."""
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
import csv
import json
import os
from pathlib import Path
import tempfile

from orba.domain.images import new_id, utc_now
from orba.domain.protein_analysis import summarize


def export_paths(destination, artifact_root, protected, *, manual=False):
    matrix = Path(destination).expanduser().absolute()
    if matrix.suffix.lower() != ".csv":
        raise ValueError("Choose a .csv matrix filename")
    paths = (matrix,) if manual else (matrix, matrix.with_name(matrix.stem+".details.csv"), matrix.with_name(matrix.stem+".metadata.json"))
    root = Path(artifact_root).expanduser().resolve()
    for path in paths:
        resolved = path.resolve()
        if path.is_symlink() or resolved.is_relative_to(root):
            raise ValueError("Export outside project artifacts and symbolic links")
        for item in protected:
            other = Path(item).expanduser()
            if resolved == other.resolve() or (path.exists() and other.exists() and path.samefile(other)):
                raise ValueError("Export must not replace a project database or source image")
        if path.exists() and not path.is_file():
            raise ValueError("Export destination is not a regular file")
    return paths


def manual_csv(matrix):
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["candidate_id", "candidate_number", *(f"site_{number}" for _, number in matrix.sites)])
    for candidate_id, number in matrix.candidates:
        writer.writerow([candidate_id, number, *(matrix.value(candidate_id, sid) for sid, _ in matrix.sites)])
    return output.getvalue().encode("utf-8")


def occupancy_payloads(result):
    sites = result.manifest["geometry"]["sites"]
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["candidate_id", "candidate_number", *(f"site_{s['number']}_occupied" for s in sites)])
    for candidate in result.candidates:
        values = {site.site_id: site.occupied for site in candidate.sites}
        writer.writerow([candidate.candidate_id, candidate.candidate_number, *(values[s["site_id"]] for s in sites)])
    matrix = output.getvalue().encode("utf-8")
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["candidate_id", "candidate_number", "site_id", "site_number", "occupied", "source_x", "source_y",
                     "radius_px", "assigned_protein_numbers", "assigned_coverage_fractions", "unavailable_reason"])
    for candidate in result.candidates:
        values = {site.site_id: site for site in candidate.sites}
        for definition in sites:
            site = values[definition["site_id"]]
            writer.writerow([candidate.candidate_id, candidate.candidate_number, site.site_id, definition["number"],
                site.occupied, site.source_x, site.source_y, site.radius,
                json.dumps([a.protein_number for a in site.assignments]),
                json.dumps([a.coverage for a in site.assignments]), site.reason])
    details = output.getvalue().encode("utf-8")
    metadata = {"schema": "dnao-automatic-occupancy-v1", "job_id": result.job_id, "image_id": result.image_id,
        "created_at": result.created_at, "exported_at": utc_now().isoformat(), "input_fingerprint": result.input_fingerprint,
        "manifest": result.manifest, "matrix_sha256": sha256(matrix).hexdigest(), "details_sha256": sha256(details).hexdigest()}
    return matrix, details, (json.dumps(metadata, indent=2, allow_nan=False)+"\n").encode("utf-8")


def export_payloads(run, currentness, warnings=()):
    sites = sorted(run.manifest["sites"], key=lambda s: s["number"])
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["candidate_id", "candidate_number", *(f"site_{s['number']}_score" for s in sites)])
    for candidate in run.candidates:
        measurements = {m.site_id: m for m in candidate.measurements}
        writer.writerow([candidate.candidate_id, candidate.candidate_number,
            *("" if measurements[s["site_id"]].score is None else f"{measurements[s['site_id']].score:.6f}" for s in sites)])
    matrix = output.getvalue().encode("utf-8")
    output = StringIO(newline="")
    columns = ("analysis_id", "candidate_id", "candidate_number", "site_id", "site_number", "score",
        "source_x", "source_y", "expected_radius_px", "nominal_pixels", "valid_pixels", "bright_pixels",
        "dark_pixels", "coverage", "otsu_threshold", "unavailable_reason", "orientation_required",
        "orientation_acknowledged", "development", "manual_assessment", "manual_note", "manual_unblinded",
        "manual_updated_at")
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    for candidate in run.candidates:
        measurements = {m.site_id: m for m in candidate.measurements}
        review = next((r for r in run.orientation_reviews if r["candidate_id"] == candidate.candidate_id), {})
        for site in sites:
            m = measurements[site["site_id"]]
            assessment = next((a for a in run.assessments if a["candidate_id"] == candidate.candidate_id
                               and a["site_id"] == site["site_id"]), {})
            writer.writerow({"analysis_id": run.analysis_id, "candidate_id": candidate.candidate_id,
                "candidate_number": candidate.candidate_number, "site_id": m.site_id, "site_number": site["number"],
                "score": m.score, "source_x": m.source_x, "source_y": m.source_y, "expected_radius_px": m.radius,
                "nominal_pixels": m.nominal_pixels, "valid_pixels": m.valid_pixels, "bright_pixels": m.bright_pixels,
                "dark_pixels": m.dark_pixels, "coverage": m.coverage, "otsu_threshold": candidate.diagnostics["threshold"],
                "unavailable_reason": m.reason, "orientation_required": candidate.orientation_required,
                "orientation_acknowledged": review.get("acknowledged", False), "development": candidate.development,
                "manual_assessment": assessment.get("assessment"), "manual_note": assessment.get("note"),
                "manual_unblinded": assessment.get("unblinded"), "manual_updated_at": assessment.get("updated_at")})
    details = output.getvalue().encode("utf-8")
    metadata = {"schema": "dnao-protein-analysis-v3", "export_id": new_id(), "exported_at": utc_now().isoformat(),
        "analysis_id": run.analysis_id, "created_at": run.created_at, "review_revision": run.review_revision,
        "currentness": currentness, "warnings": list(warnings), "calibration_state": "uncalibrated",
        "matrix_semantics": run.manifest["interpretation"], "settings": asdict(run.settings),
        "input_fingerprint": run.input_fingerprint, "manifest": run.manifest, "summary": summarize(run),
        "assessments": run.assessments, "orientation_reviews": run.orientation_reviews,
        "candidate_diagnostics": {c.candidate_id: {"reasons": c.reasons, **c.diagnostics} for c in run.candidates},
        "matrix_sha256": sha256(matrix).hexdigest(), "details_sha256": sha256(details).hexdigest()}
    return matrix, details, (json.dumps(metadata, indent=2, allow_nan=False)+"\n").encode("utf-8")


def publish_export(paths, payloads, *, replace_existing=False):
    if not replace_existing and any(path.exists() for path in paths):
        raise FileExistsError("Export files exist; confirm replacement")
    staged, backups, published = [], {}, []
    recovery_failed = False
    try:
        for path, payload in zip(paths, payloads):
            fd, name = tempfile.mkstemp(prefix=".dnao-protein-", dir=path.parent)
            staged.append(Path(name))
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        for path in paths:
            if path.exists():
                if not replace_existing:
                    raise FileExistsError("Export appeared during preparation")
                fd, name = tempfile.mkstemp(prefix=".dnao-protein-backup-", dir=path.parent)
                backups[path] = Path(name)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(path.read_bytes())
        for path, temporary in zip(paths, staged):
            if replace_existing:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
            published.append(path)
    except Exception as error:
        failures = []
        for path in reversed(published):
            try:
                if path in backups:
                    os.replace(backups.pop(path), path)
                else:
                    path.unlink()
            except OSError:
                failures.append(str(path))
        if failures:
            recovery_failed = True
            raise OSError("Export recovery incomplete: "+", ".join(failures)
                          +"; retained backups: "+", ".join(str(p) for p in backups.values())) from error
        raise
    finally:
        for path in (*staged, *(backups.values() if not recovery_failed else ())):
            path.unlink(missing_ok=True)
    return paths
