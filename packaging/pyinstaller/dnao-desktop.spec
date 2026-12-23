"""Native Windows desktop-only onedir build; use the PowerShell wrapper."""

import argparse
import sys
from pathlib import Path

if sys.platform != "win32":
    raise RuntimeError("Build this Windows bundle with native Windows Python, not Linux/WSL.")

from PyInstaller.utils.hooks import collect_data_files

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--debug-console", action="store_true")
options = parser.parse_args()

repository_root = Path(SPECPATH).resolve().parents[1]
source_root = repository_root / "src"
bundle_name = "DNAO-Analysis-debug" if options.debug_console else "DNAO-Analysis"

# Alembic loads these scripts from disk, rather than through the PYZ importer.
# Keep the package hierarchy used by RuntimePaths.migration_directory.
migration_data = collect_data_files(
    "orba.infrastructure.migrations",
    include_py_files=True,
    includes=["env.py", "versions/*.py"],
)

# Standard PySide6 hooks collect Qt platform/image-format plugins and dependencies;
# Pillow and SQLAlchemy hooks handle image plugins and dynamic dialect imports.
# Do not collect the whole application package: it also contains the SAM service.
analysis = Analysis(
    [str(source_root / "orba" / "presentation" / "desktop" / "main.py")],
    pathex=[str(source_root)],
    datas=migration_data,
    hiddenimports=["logging.config"],
    excludes=[
        "orba.infrastructure.sam_server",
        "orba.presentation.cli",
        "torch",
        "torchvision",
        "sam2",
        "sam3",
        "fastapi",
        "uvicorn",
        "pytest",
        "_pytest",
        "pytestqt",
    ],
)
archive = PYZ(analysis.pure)
executable = EXE(
    archive,
    analysis.scripts,
    exclude_binaries=True,
    name="DNAO-Analysis",
    console=options.debug_console,
    disable_windowed_traceback=False,
    contents_directory="_internal",
    upx=False,
)
bundle = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    name=bundle_name,
    upx=False,
)
