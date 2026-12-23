"""Validated numeric artifacts, restricted to explicitly owned shape paths."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

import numpy as np

from orba.infrastructure.mask_shape_averaging import consensus_mask, make_raster, raster_arrays


def artifact_path(root, job_id, shape_id):
    if any(not value or value in {".", ".."} or "/" in value or "\\" in value for value in (job_id, shape_id)):
        raise ValueError("Unsafe shape artifact identity")
    base = Path(root).expanduser().resolve() / "shape-references"
    path = base / job_id / shape_id / "shape.npz"
    if path.resolve().parent != path.parent or not path.resolve().is_relative_to(base) or path.is_symlink():
        raise ValueError("Unsafe shape artifact path")
    return path


def write_artifact(root, computation):
    shape, raster = computation.shape, computation.raster
    if (shape.origin, shape.width, shape.height) != (raster.origin, raster.width, raster.height):
        raise ValueError("Shape metadata and raster canvas disagree")
    path = artifact_path(root, shape.job_id, shape.shape_id)
    mask, foreground, support = raster_arrays(raster)
    validate_arrays(shape, mask, foreground, support)
    buffer = BytesIO()
    np.savez_compressed(buffer, consensus=mask, foreground=foreground, support=support)
    data = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=False)
    try:
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
    except Exception:
        path.unlink(missing_ok=True)
        path.parent.rmdir()
        raise
    return path, sha256(data).hexdigest()


def validate_arrays(shape, mask, foreground, support):
    expected = (shape.height, shape.width)
    if any(a.shape != expected for a in (mask, foreground, support)):
        raise ValueError("Shape artifact dimensions do not match metadata")
    if mask.dtype != np.uint8 or foreground.dtype != np.dtype("uint32") or support.dtype != np.dtype("uint32"):
        raise ValueError("Unexpected shape artifact array types")
    count = shape.diagnostics["contributing_count"]
    threshold = shape.manifest["geometry"]["parameters"]["threshold"]
    if (count < 1 or np.any(foreground > support) or np.any(support > count)
            or not np.array_equal(mask, consensus_mask(foreground, support, count, threshold)) or not mask.any()):
        raise ValueError("Shape artifact counts or consensus are inconsistent")


def read_artifact(root, shape, stored_path, digest):
    path = artifact_path(root, shape.job_id, shape.shape_id)
    if Path(stored_path).absolute() != path:
        raise ValueError("Saved shape artifact is outside its owned path")
    try:
        if path.stat().st_size > shape.width * shape.height * 9 + 4096:
            raise ValueError("Oversized shape artifact")
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Saved shape artifact checksum differs")
        with np.load(BytesIO(data), allow_pickle=False) as arrays:
            # Bound decompression before loading array payloads using the known byte budget.
            with zipfile.ZipFile(BytesIO(data)) as archive:
                if (set(archive.namelist()) != {"consensus.npy", "foreground.npy", "support.npy"}
                        or sum(i.file_size for i in archive.infolist()) > shape.width * shape.height * 9 + 4096):
                    raise ValueError("Unexpected or oversized shape artifact")
            mask, foreground, support = (arrays[k] for k in ("consensus", "foreground", "support"))
            validate_arrays(shape, mask, foreground, support)
            return make_raster(shape.origin, mask, foreground, support)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"Saved shape artifact is missing or corrupt: {error}") from error


def cleanup_artifact(root, job_id, shape_id):
    path = artifact_path(root, job_id, shape_id)
    if path.exists() and not path.is_file():
        raise ValueError("Shape artifact is not a regular file")
    path.unlink(missing_ok=True)
    for parent in (path.parent, path.parent.parent):
        try:
            parent.rmdir()
        except FileNotFoundError:
            pass
        except OSError:
            # Other owned files/references may remain; never recursively delete them.
            break
