"""Owned numeric reference snapshots, independent of live shape replacement."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

import numpy as np


def artifact_path(root, job_id, analysis_id):
    for value in (job_id, analysis_id):
        if not value or value in {".", ".."} or "/" in value or "\\" in value:
            raise ValueError("Unsafe protein artifact identity")
    base = Path(root).expanduser().resolve()/"protein-analyses"
    path = base/job_id/analysis_id/"reference.npz"
    if path.resolve() != path or not path.resolve().is_relative_to(base):
        raise ValueError("Unsafe protein artifact path")
    return path


def write_reference(root, job_id, analysis_id, raster):
    path = artifact_path(root, job_id, analysis_id)
    data = BytesIO()
    np.savez_compressed(data, consensus=np.frombuffer(raster.consensus, np.uint8).reshape(raster.height, raster.width))
    payload = data.getvalue()
    path.parent.mkdir(parents=True, exist_ok=False)
    try:
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
    except Exception:
        cleanup_reference(root, job_id, analysis_id)
        raise
    return sha256(payload).hexdigest()


def read_reference(root, run, digest):
    path = artifact_path(root, run.job_id, run.analysis_id)
    shape = run.manifest["shape"]
    width, height = shape["width"], shape["height"]
    if min(width, height) < 1 or max(width, height) > 8192 or width*height > 16_777_216:
        raise ValueError("Invalid protein reference dimensions")
    budget = width*height+4096
    if path.stat().st_size > budget:
        raise ValueError("Oversized protein reference")
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Protein reference checksum differs")
    with zipfile.ZipFile(BytesIO(data)) as archive:
        if archive.namelist() != ["consensus.npy"] or sum(i.file_size for i in archive.infolist()) > budget:
            raise ValueError("Invalid protein reference archive")
    with np.load(BytesIO(data), allow_pickle=False) as arrays:
        mask = arrays["consensus"]
        if mask.dtype != np.uint8 or mask.shape != (height, width) or np.any(mask > 1):
            raise ValueError("Invalid protein reference array")
        return mask.copy()


def cleanup_reference(root, job_id, analysis_id):
    path = artifact_path(root, job_id, analysis_id)
    path.unlink(missing_ok=True)
    for parent in (path.parent, path.parent.parent):
        try:
            parent.rmdir()
        except OSError:
            break
