"""Portable reference serialization and staged paired-file publication."""
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

from orba.domain.images import new_id


def mask_runs(mask: bytes):
    runs, previous, length = [], 0, 0
    for value in mask:
        value = int(bool(value))
        if value != previous:
            runs.append(length)
            length, previous = 0, value
        length += 1
    runs.append(length)
    return runs


def reference_document(computation, definition, current_manifest, outdated, image_transform, png):
    shape, raster = computation.shape, computation.raster
    return {"schema": "dnao-binding-reference-v2", "export_id": new_id(),
            "map_id": definition.map_id, "map_revision": definition.revision,
            "shape_id": shape.shape_id, "job_id": shape.job_id,
            "created_at": definition.created_at, "updated_at": definition.updated_at,
            "semantics": "expected circular particle footprints in native source pixels",
            "coordinates": {"units": "uncalibrated_source_pixels", "x": "right", "y": "down",
                            "angles": "clockwise_positive", "sampling": "pixel_centers"},
            "canvas": {"origin": list(raster.origin), "width": raster.width, "height": raster.height},
            "shape_mask": {"encoding": "row-major-rle-background-first", "runs": mask_runs(raster.consensus)},
            "grid": dict(asdict(definition.grid), snapping="clicked-cell-center"),
            "sites": [dict(asdict(site), geometry_type="circle") for site in definition.sites],
            "preferences": {"excluded_ids": definition.excluded_ids, "threshold": definition.threshold},
            "geometry_fingerprint": shape.geometry_fingerprint,
            "generation_manifest": shape.manifest, "current_manifest": current_manifest,
            "diagnostics": shape.diagnostics, "review": definition.review,
            "outdated": bool(outdated), "export_transform": image_transform,
            "png_sha256": sha256(png).hexdigest()}


def export_paths(destination, artifact_root, protected):
    png = Path(destination).expanduser().absolute()
    if png.suffix.lower() != ".png":
        raise ValueError("Choose a .png export filename")
    paths = (png, png.with_suffix(".json"))
    root = Path(artifact_root).expanduser().resolve()
    for path in paths:
        resolved = path.resolve()
        if path.is_symlink() or resolved.is_relative_to(root):
            raise ValueError("Choose an export outside project artifacts and symbolic links")
        for item in protected:
            item = Path(item).expanduser()
            if resolved == item.resolve() or (path.exists() and item.exists() and path.samefile(item)):
                raise ValueError("Export must not replace a project database or source image")
        if path.exists() and not path.is_file():
            raise ValueError("Export destination is not a regular file")
    return paths


def publish_reference(destination, png, document, *, artifact_root, protected, replace_existing=False):
    paths = export_paths(destination, artifact_root, protected)
    if not replace_existing and any(path.exists() for path in paths):
        raise FileExistsError("PNG or JSON already exists; confirm replacement of both export files")
    payloads = (png, (json.dumps(document, indent=2, allow_nan=False)+"\n").encode())
    temporary, backups, published = [], {}, []
    recovery_failed = False
    try:
        for path, payload in zip(paths, payloads):
            fd, name = tempfile.mkstemp(prefix=".dnao-reference-", dir=path.parent)
            temporary.append(Path(name))
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        # Preserve old bytes before publication; explicit replacement is the caller's decision.
        for path in paths:
            if path.exists():
                if not replace_existing:
                    raise FileExistsError("Export appeared during preparation; choose another filename")
                fd, name = tempfile.mkstemp(prefix=".dnao-reference-backup-", dir=path.parent)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(path.read_bytes())
                backups[path] = Path(name)
        for path, staged in zip(paths, temporary):
            if replace_existing:
                os.replace(staged, path)
            else:
                # Link publication fails atomically if another writer won the destination.
                os.link(staged, path)
            published.append(path)
    except Exception as error:
        failures = []
        for path in reversed(published):
            try:
                if path in backups:
                    os.replace(backups[path], path)
                    del backups[path]
                else:
                    path.unlink()
            except OSError:
                failures.append(str(path))
        if failures:
            recovery_failed = True
            raise OSError("Export failed and recovery is incomplete: " + ", ".join(failures)
                          + "; retained backups: " + ", ".join(str(p) for p in backups.values())) from error
        raise
    finally:
        for path in (*temporary, *(backups.values() if not recovery_failed else ())):
            path.unlink(missing_ok=True)
    return paths
