"""Native Windows standalone SAM onedir build; use build-sam-server.ps1."""

import pkgutil
import runpy
import sys
from pathlib import Path

if sys.platform != "win32":
    raise RuntimeError("Build this Windows bundle with native Windows Python, not Linux/WSL.")

from PyInstaller.utils.hooks import collect_data_files, get_package_paths

repository_root = Path(SPECPATH).resolve().parents[1]
source_root = repository_root / "src"

# Share the verified Torch 2.11 runtime boundary with the artifact auditor.
# The upstream hook already collects these modules and their Python sources;
# no extra hidden imports or replacement torch hook are needed.
build_rules = runpy.run_path(str(repository_root / "packaging/windows/sam_server_build.py"))
testing_runtime = build_rules["TORCH_TESTING_RUNTIME_MODULES"]
testing_sources = build_rules["TORCH_TESTING_RUNTIME_SOURCES"]
torch_directory = Path(get_package_paths("torch")[1])
testing_exclusions = []
for package in ("torch.testing._internal", "torch.testing._internal.distributed"):
    directory = torch_directory.joinpath(*package.split(".")[1:])
    testing_exclusions.extend(
        f"{package}.{module.name}"
        for module in pkgutil.iter_modules([str(directory)])
        if f"{package}.{module.name}" not in testing_runtime
    )

# The pinned sam2 hook collects YAML, dynamic modules, source files, and enum.py.
# Torch/torchvision hooks retain DLLs, native ops, and TorchScript sources;
# Hydra and Uvicorn hooks collect plugins/configs and dynamic protocol imports.
# Hydra 1.3.2 ImportlibResourcesConfigSource.available() also requires a physical
# hydra/conf/__init__.py, which hook-hydra's ordinary data collection omits.
hydra_initializer = collect_data_files(
    "hydra.conf", include_py_files=True, includes=["__init__.py"],
)

analysis = Analysis(
    [str(source_root / "orba" / "infrastructure" / "sam_server" / "cli.py")],
    pathex=[str(source_root)],
    datas=hydra_initializer,
    excludes=[
        "orba.presentation",
        "orba.infrastructure.migrations",
        "sam3", "orba.infrastructure.sam_server.sam3_backend",
        "PySide6", "shiboken6", "PyQt5", "PyQt6",
        "pytest", "_pytest", "pytestqt", "tests",
        "torch.test", "torch.fx.passes.tests", "torchvision.tests",
        *testing_exclusions,
        # Excluding the package also excludes its runtests module and descendants.
        "mpmath.tests",
        # Not used: connected-components CUDA extension (AMG region area is zero).
        "sam2._C",
    ],
)

# Upstream torch/sam2 data collectors are deliberately broad. Do not distribute
# their test data or training configs; keep production modules and inference YAML.
analysis.datas = [
    item for item in analysis.datas
    if "tests" not in Path(item[0].replace("\\", "/")).parts
    and not item[0].replace("\\", "/").startswith((
        "torch/test/", "sam2/configs/sam2.1_training/",
    ))
    and (not item[0].replace("\\", "/").startswith("torch/testing/")
         or item[0].replace("\\", "/") in testing_sources)
]

archive = PYZ(analysis.pure)
executable = EXE(
    archive, analysis.scripts,
    exclude_binaries=True,
    name="dnao-sam-server",
    console=True,
    contents_directory="_internal",
    upx=False,
)
bundle = COLLECT(
    executable, analysis.binaries, analysis.datas,
    name="DNAO-SAM-Server",
    upx=False,
)
