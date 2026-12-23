"""Ubuntu x86_64 desktop runtime; assembled with SAM by build-deb.sh."""
import sys
from pathlib import Path

if sys.platform != "linux":
    raise RuntimeError("Build Linux bundles on Ubuntu, using build-desktop.sh.")

from PyInstaller.utils.hooks import collect_data_files

repository_root = Path(SPECPATH).resolve().parents[1]
source_root = repository_root / "src"
migrations = collect_data_files(
    "orba.infrastructure.migrations", include_py_files=True,
    includes=["env.py", "versions/*.py"],
)
analysis = Analysis(
    [str(source_root / "orba/presentation/desktop/main.py")],
    pathex=[str(source_root)], datas=migrations, hiddenimports=["logging.config"],
    excludes=[
        "orba.infrastructure.sam_server",
        "orba.presentation.cli", "torch", "torchvision", "sam2", "sam3",
        "fastapi", "uvicorn", "pytest", "_pytest", "pytestqt",
    ],
)
archive = PYZ(analysis.pure)
executable = EXE(
    archive, analysis.scripts, exclude_binaries=True, name="DNAO-Analysis",
    console=True, contents_directory="_internal", upx=False,
)
bundle = COLLECT(executable, analysis.binaries, analysis.datas, name="DNAO-Analysis", upx=False)
