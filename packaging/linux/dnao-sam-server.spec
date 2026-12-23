"""Independent Ubuntu SAM runtime; no desktop Python or Qt dependencies."""
import pkgutil
import runpy
import sys
from pathlib import Path

if sys.platform != "linux":
    raise RuntimeError("Build Linux bundles on Ubuntu, using build-sam-server.sh.")

from PyInstaller.utils.hooks import collect_data_files, get_package_paths

repository_root = Path(SPECPATH).resolve().parents[1]
source_root = repository_root / "src"
rules = runpy.run_path(str(repository_root / "packaging/linux/build_tools.py"))
testing_runtime = rules["TORCH_TESTING_RUNTIME_MODULES"]
testing_sources = rules["TORCH_TESTING_RUNTIME_SOURCES"]
torch_directory = Path(get_package_paths("torch")[1])
testing_exclusions = []
for package in ("torch.testing._internal", "torch.testing._internal.distributed"):
    directory = torch_directory.joinpath(*package.split(".")[1:])
    testing_exclusions.extend(
        f"{package}.{module.name}" for module in pkgutil.iter_modules([str(directory)])
        if f"{package}.{module.name}" not in testing_runtime
    )

# Retain upstream hooks for SAM2 YAML/dynamic targets, TorchScript and NVIDIA
# wheel libraries. Hydra additionally needs its physical package initializer.
analysis = Analysis(
    [str(source_root / "orba/infrastructure/sam_server/cli.py")],
    pathex=[str(source_root)],
    datas=collect_data_files("hydra.conf", include_py_files=True, includes=["__init__.py"]),
    excludes=[
        "orba.presentation", "orba.infrastructure.migrations",
        "sam3", "orba.infrastructure.sam_server.sam3_backend",
        "PySide6", "shiboken6", "PyQt5", "PyQt6", "pytest", "_pytest", "pytestqt", "tests",
        "torch.test", "torch.fx.passes.tests", "torchvision.tests", "mpmath.tests", "sam2._C",
        *testing_exclusions,
    ],
)
analysis.datas = [
    item for item in analysis.datas
    if "tests" not in Path(item[0]).parts
    and not item[0].startswith(("torch/test/", "sam2/configs/sam2.1_training/"))
    and (not item[0].startswith("torch/testing/") or item[0] in testing_sources)
]
archive = PYZ(analysis.pure)
executable = EXE(
    archive, analysis.scripts, exclude_binaries=True, name="dnao-sam-server",
    console=True, contents_directory="_internal", upx=False,
)
bundle = COLLECT(executable, analysis.binaries, analysis.datas, name="DNAO-SAM-Server", upx=False)
