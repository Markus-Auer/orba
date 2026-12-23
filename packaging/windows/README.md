# ORBA — Native Windows packaging

Current source version: **0.5.0**. Native acceptance described below refers to earlier
development builds. Rebuild and verify the ORBA desktop and SAM2 server before
releasing a new installer. SAM3 requires the separately provisioned runtime
in the [ORBA README](../../README.md#sam-31).

## Desktop build

The desktop spec builds only `dnao-desktop` as a PyInstaller **onedir** application
for Windows 10/11 x64 using native CPython 3.11. Its output contains no local
SAM server, Torch, SAM2, or checkpoints. Existing HTTP SAM connections and
`Continue without SAM` use the existing desktop behavior.

**Desktop verification:** the project owner reports successful native onedir
packaging and clean Windows 11 acceptance without Python, Conda, Git, or a checkout.
This included PNG/TIFF, migrations, mock segmentation, overlays/export, restart
restoration, removal without deleting originals, unrelated CWD, and explicit
project-path validation. Record Windows 10 acceptance separately.
The configuration and simulated frozen-runtime tests can be reviewed/run under
Linux/WSL. PyInstaller is not a cross-compiler: do not use Linux Python to attempt
this Windows build. WSL tests do not establish Windows executable compatibility.

## Prepare and build

Open Windows PowerShell 5.1 or PowerShell 7 on Windows, enter the checkout, and
use native Windows x64 CPython 3.11. Start with a fresh environment containing no
SAM2 or Torch installation. Dependency installation is explicit:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[desktop,test,packaging]"
python -m pip check

.\packaging\windows\build-desktop.ps1
.\dist\DNAO-Analysis\DNAO-Analysis.exe
```

The `packaging` extra pins PyInstaller 6.22.3 and pyinstaller-hooks-contrib 2026.8.
Other dependencies retain the project's current ranges. The wrapper resolves
the active `python` once, verifies its platform/version/architecture, checks
packaging versions and installation from this checkout, and runs `pip check`.
It never installs dependencies. The spec also rejects non-Windows Python.

The wrapper enters its own repository root and restores the caller's directory.
It accepts paths containing spaces. It cleans only the selected variant's work
and application output directories. Ordinary wheel output and the other variant
are preserved. Python failures terminate the build; success requires the expected
executable to exist.

```text
dist/DNAO-Analysis/
├── DNAO-Analysis.exe
├── licenses/                    ORBA and dependency license notices
└── _internal/

build/pyinstaller/windows/release/
├── build-info.json
├── requirements-build.txt
└── dnao-desktop/                 PyInstaller analysis/warnings
```

Distribute/copy the **whole `dist/DNAO-Analysis` directory**, including `_internal`.
The executable alone is insufficient. `build/`, `dist/`, and `.venv/` are ignored;
the spec and scripts are checked in.

## Debug console and diagnostics

One spec supports both modes. The opt-in debug build leaves release output intact:

```powershell
.\packaging\windows\build-desktop.ps1 -DebugConsole

$env:QT_DEBUG_PLUGINS = "1"
.\dist\DNAO-Analysis-debug\DNAO-Analysis.exe
Remove-Item Env:QT_DEBUG_PLUGINS
```

Debug work/records live under `build/pyinstaller/windows/debug/`. The debug bundle
uses the same executable name and `_internal` layout, with a console enabled.
Normal builds suppress the console and retain PyInstaller windowed exception
tracebacks. Existing handled errors remain available through the desktop UI.

Inspect `warn-dnao-desktop.txt`, `xref-dnao-desktop.html`, and analysis `.toc` files
in the selected work directory after build failures. Not every optional-import
warning is a failure; check whether the missing module belongs to an exercised
desktop workflow. Qt plugin diagnostics help identify dependency-loading failures.
Do not add arbitrary DLLs or a custom hook without identifying the missing dependency.

## Reproduce a build

Keep the source revision (and any local diff), the selected variant's
`build-info.json`, and `requirements-build.txt` with the validation record.
The JSON records Python/Windows versions, interpreter, architecture, project
version, packaging-tool versions, and build variant. The requirements file uses
`pip freeze --all --exclude-editable`; install the same project checkout separately.
Records are saved after PyInstaller cleans its work files, including on build failure.

For a rebuild, use the same native interpreter version/architecture and source:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r C:\build-records\requirements-build.txt
python -m pip install --no-deps -e ".[desktop,test,packaging]"
python -m pip check
.\packaging\windows\build-desktop.ps1
```

Replace the example snapshot location with your archived record. Its dependencies
must still be available; local package references require their original inputs.
This records the resolved environment without introducing a Windows dependency
lock or promising byte-identical binaries. Preserve records before rebuilding,
because the selected variant's previous work/output is replaced.

## Configuration and source-level checks

On Windows, parse the PowerShell script before executing it:

```powershell
$tokens = $null
$parseErrors = $null
$scriptPath = (Resolve-Path .\packaging\windows\build-desktop.ps1).Path
$null = [System.Management.Automation.Language.Parser]::ParseFile(
    $scriptPath, [ref]$tokens, [ref]$parseErrors
)
if ($parseErrors.Count -gt 0) { throw ($parseErrors | Out-String) }
```

Run the focused Windows-compatible source checks, retaining TIFF coverage:

```powershell
python -m pytest -q `
  tests/infrastructure/test_runtime_paths.py::test_frozen_discovery_uses_bundle_package_and_user_directories `
  tests/infrastructure/test_project_initialization.py::test_frozen_managed_bootstrap_uses_copied_migrations_from_unrelated_cwd `
  tests/infrastructure/test_project_initialization.py::test_missing_frozen_migrations_do_not_publish_managed_database `
  tests/infrastructure/test_sam_launch.py::test_frozen_windows_without_server_never_invokes_desktop_as_python `
  tests/presentation/desktop/test_frozen_desktop_startup.py `
  tests/presentation/desktop/test_image_view.py `
  tests/presentation/desktop/test_candidate_preview.py `
  tests/infrastructure/test_visualization.py `
  tests/infrastructure/test_sam_http_client.py
```

The test fixture redirects both environment-based storage and the Windows Known
Folder resolver to temporary directories. The full source suite remains
`python -m pytest -q`. Some existing tests assume
Linux paths/POSIX permissions or require symlink privileges on Windows. Record
such portability failures separately; do not weaken TIFF tests. Simulated runtime
tests validate path/bootstrap/capability behavior but cannot verify frozen imports,
the bootloader, or bundled DLLs.

For build-wrapper acceptance, invoke its absolute path from an unrelated directory
and a checkout path containing spaces; verify the caller's CWD is restored.
Switch to an incompatible interpreter and confirm failure before output cleanup.
Verify a genuine PyInstaller failure returns failure rather than printing success.
Build both variants and verify debug preserves release output.

## Inspect the native bundle

The spec analyzes the existing desktop entry point. It uses standard Qt, Pillow,
and SQLAlchemy hooks, with no custom hooks or broad package collection.
`logging.config` is an intentional hidden import: Alembic dynamically executes
the packaged migration `env.py`, so static analysis misses that import.
The wrapper deliberately selects only the first Python application returned by
`Get-Command`, which may return multiple executables. Preserve both validated fixes.
NumPy/OpenCV/FastAPI/Uvicorn remain declared project dependencies
for source workflows; installation does not imply their collection into this client.

Check the actual collection before accepting the build:

- `_internal/orba/infrastructure/migrations/env.py` and every
  `versions/*.py` revision must exist. Alembic executes them from disk.
- Qt's Windows platform plugin (`qwindows.dll`) and TIFF image plugin (`qtiff.dll`)
  must be collected with their resolved dependencies. Check the PySide6 plugin tree
  and analysis records. PNG decoding can be built into Qt; do not require `qpng.dll`.
- Inspect the executable's embedded archive recursively using the active environment:

  ```powershell
  python -m PyInstaller.utils.cliutils.archive_viewer -l -r .\dist\DNAO-Analysis\DNAO-Analysis.exe
  ```

- Review archive entries and collected files for the excluded SAM service package,
  Torch, torchvision, SAM2, pytest, and pytest-qt. Check that no checkpoints,
  training datasets, or repository documentation were added as runtime resources.
- Exercise first-start migrations to verify SQLAlchemy/Alembic imports, rather
  than relying only on file presence. Application metadata is not currently queried
  dynamically, so the spec does not copy the project's distribution metadata.

## Native Windows manual acceptance

The 2026-10-28 source addition for SAM2 point prompts/candidate removal requires
fresh rebuilt desktop/server acceptance. Previous Windows 11 acceptance does not
cover this workflow. Verify [candidate editing](../../README.md#analysis-workflow),
including point alternatives, refinement, splitting, removals, restart persistence,
overlay export and rerun warnings. Bundle audits require `sam2.sam2_image_predictor`.

Use a disposable Windows user account with no existing managed database; preserve
research data in your usual account. Record Windows 10 and Windows 11 results
separately, including the build records, source revision, and TIFF encodings used.

1. **Launch and first-start storage:** double-click the release executable. Verify
   no unintended console, successful project connection, and creation of
   `%LOCALAPPDATA%\DNAO-Analysis\analysis.sqlite3` plus the artifact directory.
   Choose `Continue without SAM`. Confirm data is written to per-user storage,
   not the bundle or working directory.
2. **PNG/TIFF:** register and display PNG, `.tif`, and `.tiff` files representative
   of supported AFM images. Test main-view zoom/fit and candidate preview decoding.
   Pillow accepting a file does not prove Qt can display it.
3. **Mock and overlay:** run mock segmentation, inspect the candidate list/vectors
   and preview, export with `Save Overlay Image As...`, and open that PNG independently.
4. **Restoration:** close/reopen the desktop. Verify the same registered images,
   then select them and confirm persisted candidates/results and overlay export restore.
5. **Removal:** remove a disposable registered image; verify its project entry and
   associated result disappear while its original source image remains intact.
6. **Unrelated CWD:** resolve the executable from the checkout, then launch from
   a different working directory:

   ```powershell
   $desktopExe = (Resolve-Path .\dist\DNAO-Analysis\DNAO-Analysis.exe).Path
   Start-Process -FilePath $desktopExe -WorkingDirectory $env:TEMP -Wait
   ```

   Verify the same managed data and results are available, with no repository/root
   `alembic.ini` dependency. Later clean-machine validation also removes the checkout.
7. **Existing projects:** close the desktop, copy its compatible database to a
   separate test location, reopen, and use `Open Project...`. Also verify:

   ```powershell
   & $desktopExe --db-path "C:\DNAO acceptance\existing.sqlite3"
   & $desktopExe --db-path "C:\DNAO acceptance\absent parent\missing.sqlite3"
   ```

   Supply your test paths. The existing project opens; the missing one reports an
   error and creates neither database nor parent directory. For the next build, test a disposable populated revision-0002
   project. Verify the managed default upgrades on startup and the selected
   project offers Cancel and Update and Open Project. Check the retained backup,
   the registered images after restart and the original artifact paths.
8. **SAM modes:** confirm `Start SAM locally` is disabled with its unavailable
   explanation, and visible-terminal launch is absent. Continuing without SAM
   remains usable. Connect to an independently running compatible HTTP SAM service
   with a loaded model, confirm connection, and exercise remote segmentation with
   suitable input. No local server/checkpoint should be created or downloaded.
9. **Shutdown:** finish work, close cleanly, and confirm the independently running
   SAM service remains alive. The desktop does not acquire ownership of that server.
10. **Clean Windows machine:** copy the entire release directory to a separate
    Windows environment with no Python, Conda, Git, source checkout, or activated
    virtual environment. Repeat first-start creation, PNG/TIFF display, mock
    segmentation, restart restoration, overlay export, explicit project opening,
    unrelated-CWD launch, remote SAM connection, and clean shutdown.

Fresh managed defaults initialize at Alembic head and are validated before use.
Supported older managed databases are backed up and upgraded. Opening an explicit missing
database never creates it. The current hard-link publication fails safely on a
filesystem without support; verify the actual Windows target filesystem.

The known Linux/WSL TIFF failure is missing `libtiff.so.5` for `libqtiff.so`. That
does not justify skipping TIFF or copying Linux libraries into a Windows bundle.
A Windows TIFF failure must be investigated against its Windows plugin/DLL chain.

## Completion boundary

**Repository work complete:** spec, wrapper, pinned prerequisites, behavioral tests,
and documentation are reviewable; checks and environment limitations are reported.

**Native Windows packaging verified:** both variants build, required resources and
exclusions are inspected, normal GUI launch works, and the manual checklist passes
on the recorded Windows targets and on a clean machine without Python.

The standalone SAM server is described below. The project owner reports that its
native packaging and manual acceptance are complete. The
[Windows installer](#windows-installer) is also owner-accepted on Windows 11.
Linux packaging is documented separately; release CI, signing and updates remain out of scope.

## Standalone SAM server

**Status: the project owner reports manually accepted native Windows PyInstaller
desktop/server builds, CPU/CUDA inference, model-bearing defaults, relocation,
offline loading, clean-machine execution and desktop integration/process ownership.
Windows 10 acceptance remains pending; Windows 11 installer acceptance is recorded below.**
Do not infer Windows executable compatibility from Linux/WSL tests. The server
and desktop are independent processes and independent onedir distributions.

### Prepare the server environment

Use native Windows 10/11 x64 CPython 3.11, never WSL or Conda. Keep the ML build
environment separate from the desktop build environment. No desktop/test extras,
SAM2 notebook/demo/training extras, torchaudio, compiler, or CUDA Toolkit are needed.
The build wrapper never installs dependencies or downloads models.

From the repository root in PowerShell:

```powershell
py -3.11 -m venv build\sam-server-env
.\build\sam-server-env\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel

$constraints = (Resolve-Path .\packaging\windows\sam-server-constraints.txt).Path
python -m pip install -c $constraints `
  torch==2.11.0+cu128 torchvision==0.26.0+cu128 `
  --index-url https://download.pytorch.org/whl/cu128

$env:SAM2_BUILD_CUDA = '0'
try {
    python -m pip install --no-build-isolation -c $constraints `
      'SAM-2 @ https://github.com/facebookresearch/sam2/archive/2b90b9f5ceec907a1c18123530e92e794ad901a4.zip'
    if ($LASTEXITCODE -ne 0) { throw 'SAM2 installation failed.' }
}
finally { Remove-Item Env:SAM2_BUILD_CUDA }

python -m pip install -c $constraints -e '.[packaging]'
python -m pip check
```

Check each installation command's exit status before continuing. SAM2 must be
non-editable and installed from the exact official archive; its `SAM-2==1.0`
version alone does not identify the source. Preflight checks its `direct_url.json`
archive URL/hash. Git is optional on the build machine and unnecessary at runtime.
Build isolation is disabled for SAM2 so it uses the selected torch installation.

The candidate baseline is torch 2.11.0+cu128, torchvision 0.26.0+cu128,
Hydra 1.3.2, OmegaConf 2.3.0, and the immutable SAM2 revision above. Native
acceptance must establish this combination; changing it requires reviewing the
constraints and documenting new results. Existing project dependency ranges and
the `packaging` extra are unchanged.

This single CUDA-capable package also accepts `--device cpu`; CPU stays the CLI
default. There is no automatic CUDA-to-CPU or SAM-to-mock fallback. Expect several
GB of libraries, plus optional weights; measure the audited size before distribution.
CUDA inference needs an NVIDIA driver compatible with the GPU and bundled CUDA
12.8 runtime. Use a current supported RTX 5080 driver and record its exact version.
PyTorch wheels supply user-space CUDA libraries; do not copy a system CUDA Toolkit
or GPU driver into the distribution. See the [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/)
and [runtime guidance](https://discuss.pytorch.org/t/should-i-install-the-extra-cudatoolkit-and-cudnn/194528/2).

SAM2's optional `sam2._C` connected-components extension is deliberately absent.
The current automatic-mask generator uses `min_mask_region_area=0` and does not
call it. `--apply-postprocessing` enables model stability overrides, a separate
operation. Do not disable TorchScript, patch scientific behavior, or install a
Toolkit to bypass a packaging failure. See [SAM2 installation guidance](https://github.com/facebookresearch/sam2/blob/main/INSTALL.md).

### Gate A: prove unfrozen native inference first

Before diagnosing PyInstaller, run the installed source server on Windows with
a genuine matching checkpoint. No repository override is needed:

```powershell
dnao-sam-server --model-checkpoint 'C:\DNAO models\sam2.1_hiera_large.pt' `
  --model-config configs/sam2.1/sam2.1_hiera_l.yaml --device cuda --port 8008
```

In a second terminal, require usable health and run the real request below.
Repeat on CPU and with `--apply-postprocessing`. Confirm the equivalent
`dnao sam serve` command still works. Record GPU identity, `nvidia-smi` driver,
torch/torchvision versions, `torch.version.cuda`, `torch.cuda.is_available()`,
selected device, checkpoint SHA-256, model config, and successful real inference.
Use `Get-FileHash -Algorithm SHA256` for the checkpoint. The project owner reports
accepted CPU/CUDA inference; preserve those records when distributing the existing
artifacts. A successful import or `/health` alone is not inference acceptance.

Prepare a request once from a representative already cropped/normalized AFM PNG
known to produce masks. This fixture exercises the HTTP RGB contract; the desktop
integration test separately exercises its normal scientific preprocessing.

```powershell
New-Item -ItemType Directory -Force .\build\sam-acceptance | Out-Null
@'
import base64, json
from pathlib import Path
from PIL import Image
with Image.open(r"C:\DNAO acceptance\prepared-afm.png") as source:
    image = source.convert("RGB")
    payload = {"width": image.width, "height": image.height, "mode": "RGB",
               "rgb_base64": base64.b64encode(image.tobytes()).decode("ascii"), "settings": {}}
Path("build/sam-acceptance/afm-request.json").write_text(json.dumps(payload), encoding="utf-8")
'@ | python -

Invoke-RestMethod http://127.0.0.1:8008/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8008/segment `
  -ContentType application/json -InFile .\build\sam-acceptance\afm-request.json -TimeoutSec 300
```

Health must report `service=dna-origami-analysis-sam`, `api_version=1`,
`available=true`, `model_loaded=true`, and a `sam2:` model name. Segmentation must
return that model name, the input width/height, and nonempty masks with valid
contours, positive area, and confidence. Compare the same fixture in source and
frozen runs. Do not substitute mock segmentation. Measure cold startup and CPU
inference against the current desktop 300-second limits; report excessive time or
memory before proposing behavior changes.

### Gate B: build and inspect

After Gate A passes:

```powershell
.\packaging\windows\build-sam-server.ps1
.\dist\DNAO-SAM-Server\dnao-sam-server.exe --help
```

Default output contains no weights. Optional model-bearing output is explicit:

```powershell
.\packaging\windows\build-sam-server.ps1 `
  -ModelCheckpoint 'C:\DNAO models\sam2.1_hiera_large.pt' `
  -ModelConfig configs/sam2.1/sam2.1_hiera_l.yaml
```

Both parameters are required together. Config must select an installed inference
YAML identifier, not an external file or shorthand basename. Preflight composes
all inference YAML and imports their Hydra targets, runs CPU NMS and TorchScript
transform construction, validates dependency pins and SAM2 provenance, and runs
`pip check` before cleanup. It does not establish checkpoint compatibility; Gate C does.

```text
dist/DNAO-SAM-Server/
├── dnao-sam-server.exe
├── _internal/                    Python, SAM2/YAML, Hydra, torch/torchvision DLLs
├── licenses/                     installed dependency license notices
└── models/                       only with explicit model staging
    ├── checkpoint.pt
    └── defaults.json

build/pyinstaller/windows/sam-server/
├── build-info.json
├── requirements-build.txt
├── build-transcript.txt
├── bundle-audit.json             module inventory, file count, measured size
└── dnao-sam-server/              warnings, xref, TOC files
```

Copy the whole distribution. The spec uses upstream pinned hooks for SAM2,
torch, torchvision, Hydra and Uvicorn, with no `collect_all()` or custom hooks.
The SAM2 hook collects YAML, dynamic model imports, source files, and `enum.py`;
torch/torchvision retain TorchScript sources and native libraries. One explicit
resource supplements Hydra's hook: `hydra/conf/__init__.py`, required by its
resource source's availability check. The audit checks physical resources, the
embedded PYZ, all recorded torch DLLs, CUDA runtime, and torchvision native ops.
It rejects desktop/test modules and checkpoints under `_internal`. Preserve its
report and investigate missing dependencies rather than copying arbitrary DLLs.

The wrapper resolves the first active Python application once, requires native
CPython 3.11 x64, restores caller CWD, and cleans only the SAM work/output
directories. It preserves desktop variants and wheel output. Relative checkpoint
input resolves against caller CWD. Checkpoints inside the two cleaned SAM output
directories are rejected before cleanup, so an input model cannot be deleted by
its own build. Optional copying verifies SHA-256 after staging.
Failures return non-zero; build inputs and dependency snapshots are saved even
after PyInstaller fails. Preflight failures leave prior output untouched.

The Python helper `sam_server_build.py` holds preflight/audit logic for readability
and reuse by native artifact tests. The build records source revision/dirty state
when Git is available, SAM2 archive provenance, tool/dependency/hook identities,
CUDA build/availability and driver information, and optional model hash/config.
Archive the source revision/diff and records before rebuilding. Recreate the same
native interpreter, install the recorded dependency snapshot under the same
constraints with `SAM2_BUILD_CUDA=0` and SAM2 build isolation disabled, then install
the project checkout separately. No byte-identical binary guarantee is made.

Before native execution, parse the new PowerShell script using the Parser example
above with `build-sam-server.ps1`. Also test Windows PowerShell 5.1 and PowerShell 7,
an absolute script path from another CWD, a checkout/model path containing spaces,
multiple Python PATH entries, a wrong interpreter, missing dependencies, and a
genuine build failure. Confirm failure precedes cleanup where applicable and that
desktop output remains intact. Review `warn-dnao-sam-server.txt`,
`xref-dnao-sam-server.html`, TOCs, and the transcript; optional-import warnings need
investigation in context, not arbitrary hidden imports.

### Resources and diagnostics

The optional `models/defaults.json` is server-owned:

```json
{
  "checkpoint_path": "checkpoint.pt",
  "model_config": "configs/sam2.1/sam2.1_hiera_l.yaml"
}
```

It resolves relative to the server executable, independently of CWD and `_internal`.
Checkpoint paths must remain within `models`, including after symlink resolution.
An absent manifest supplies no defaults. Source execution ignores adjacent
manifests. Explicit CLI fields override defaults independently; complete explicit
checkpoint/config arguments bypass an unused malformed manifest. Needed malformed
defaults, missing/unusable weights, or bad config retain unavailable health and
503 on valid segmentation requests. No network download or fallback occurs.

Leave `models` external to `_internal` so the later installer can add a model
component. A checkpoint/config pair must match. Do not infer redistribution rights
from successful copying: record model origin/terms separately, preserve license
notices, and review distribution obligations before shipping weights. No weights
or developer absolute model paths are checked into this repository.

The normal server is a console executable; direct CLI output and tracebacks remain
visible and can be redirected with `*> server.log`. It logs successful model/device/
torch/CUDA information and initialization failures. No debug executable is needed.
The desktop already uses `CREATE_NO_WINDOW`, sanitized DLL search paths, and a
unique per-user stdout/stderr log. It never uses the frozen client as Python.

### Gate C: native frozen real-model acceptance

Launch from the distribution using the Gate A arguments, replacing the command
with `dnao-sam-server.exe`. Repeat real health/inference on RTX 5080 CUDA and CPU,
then from an unrelated CWD. Run `--apply-postprocessing`. Test absent resources,
nonexistent weights, incompatible weights, invalid config, and unavailable CUDA.
Backend failures must return HTTP 200 health with `available=false`,
`model_loaded=false`, meaningful detail, and HTTP 503 for a valid RGB request.
Malformed request fields remain HTTP 400. Stop each test process before the next.

Repeat with the model-bearing bundle without checkpoint/config arguments, and
with explicit overrides. Relocate the whole directory and repeat both forms.

The automated native artifact suite requires all inputs explicitly. Install only
the already approved pytest dependency in the server environment for this check:

```powershell
python -m pip install pytest
$env:DNAO_SAM_SERVER_EXE = (Resolve-Path .\dist\DNAO-SAM-Server\dnao-sam-server.exe).Path
$env:DNAO_SAM_CHECKPOINT = 'C:\DNAO models\sam2.1_hiera_large.pt'
$env:DNAO_SAM_CONFIG = 'configs/sam2.1/sam2.1_hiera_l.yaml'
$env:DNAO_SAM_REQUEST_JSON = (Resolve-Path .\build\sam-acceptance\afm-request.json).Path
$env:DNAO_SAM_DEVICE = 'cuda'
python -m pytest -q tests/packaging/test_windows_sam_server_bundle.py
$env:DNAO_SAM_DEVICE = 'cpu'
python -m pytest -q tests/packaging/test_windows_sam_server_bundle.py
```

Selecting this file/directory without inputs or on Linux fails; ordinary source
suite collection skips it unless enabled. Tests inspect the archive, perform real
inference, copy the entire bundle into a path containing spaces, exercise optional
defaults, and reject invalid resources. They remove development Python/Conda/CUDA
PATH inputs and stop only their retained children. Logs remain in pytest temporary
directories. Clear `DNAO_SAM_*` acceptance variables before normal source-suite runs.
Run the full source suite in the normal separate test environment; keep TIFF tests.

### Clean-machine acceptance

Copy the full directory to a Windows 11 non-NVIDIA machine with no Python, Conda,
Git, source/SAM2 checkout, activated environment, or CUDA Toolkit. For a default
build the single external model input is the matching checkpoint `.pt`; select
the bundled config by identifier. Copy the request JSON as a validation fixture.
Use PowerShell's `Invoke-RestMethod`; Python/pytest is not needed on this machine.

Verify `--help`, CPU loaded health, real nonempty segmentation, invalid resources,
direct logs, an unrelated CWD, relocation, and offline model loading. Repeat with
optional packaged defaults. A CUDA wheel must import and execute CPU inference
without NVIDIA hardware/drivers. Repeat on an NVIDIA machine with only its
compatible GPU driver for GPU execution. Record Windows 10 x64 and Windows 11 x64
results independently, including memory/time and measured bundle size. If a VC
runtime prerequisite remains, identify it honestly and either bundle permitted
runtime libraries or document the prerequisite before declaring acceptance.

### Desktop staging and ownership smoke test

Use a copy of the validated desktop output. Copy the **contents** of
`DNAO-SAM-Server` into `DNAO-Analysis/server`, yielding:

```text
DNAO-Analysis/
├── DNAO-Analysis.exe
├── _internal/                    unchanged desktop runtime
└── server/
    ├── dnao-sam-server.exe
    ├── _internal/                independent server runtime
    ├── licenses/
    └── models/                   optional
```

Do not add a nested `server/DNAO-SAM-Server` directory. Do not rerun the desktop
build over this staging copy; its selected output is intentionally replaced.

1. Verify local startup becomes enabled and remains Direct-only. Leave repository
   blank; supply absolute checkpoint and packaged config identifier for weight-free
   output, or clear resource fields for model-bearing output.
2. Start CUDA SAM without a visible console, verify readiness and the per-user log,
   and perform real desktop AFM segmentation/overlay review.
3. Close the desktop; its spawned server must exit and free its port. Windows
   termination is classified forced; bounded termination/kill behavior is unchanged.
4. Start the server externally, connect via existing-server mode, and close the
   desktop; the external server must survive. Repeat using local preflight reuse.
5. Test occupied non-SAM port, failed load, cancellation, readiness timeout, and
   cleanup. The desktop must never terminate another process by port or PID lookup.
6. Remove the staged server and confirm local startup disables while external
   connections, Continue without SAM, mock segmentation, and project workflows work.

### Server milestone completion

Repository checks alone are insufficient. Acceptance requires recorded native
CPU/CUDA inference, both model layouts after relocation, clean non-NVIDIA CPU
execution, Windows 10/11 target results, collected-resource/dependency audit,
desktop ownership/readiness/logging tests, and relevant source regressions.
The project owner reports the native Windows packaging slice manually accepted;
record Windows 10 acceptance separately. Installer build/acceptance is tracked
below. Linux packages, signing, CI, automatic updates, downloads, protocol redesign
and scientific changes remain outside the installer slice.

## Windows installer

**Status: owner reports Windows 11 installer compilation, installation, real SAM
segmentation, repair, component modification and uninstallation accepted. Windows
10 acceptance remains pending.** These are owner-reported native results, not
Windows checks rerun in the Linux source-preparation environment.

### Installation choices and layout

One offline Inno Setup package supports Windows 10/11 **native x64**. Windows 10
is intended, with native acceptance pending; x86 and ARM64 are rejected.

| Preset | Desktop | Local SAM | Bundled SAM2.1 large model |
|---|---|---|---|
| Client + local SAM server + bundled model (default/recommended) | Yes | Yes | Yes |
| Client only | Yes | No | No |
| SAM server only | No | Yes | Yes |
| Custom | Optional | Optional | Optional, requires SAM |

At least Desktop or SAM must be selected. In the default installation choose
`Start SAM locally` in the existing desktop workflow, leaving repository,
checkpoint and config fields blank. The installer does not change startup or
scientific behavior. No resources are downloaded at install time or startup.
Custom SAM without weights requires an explicit external checkpoint/config pair.

Installation requires no administrator rights and defaults to
`%LOCALAPPDATA%\Programs\DNAO-Analysis`, separate from per-user application data.
There is one installation identity per user across versions and presets:
`DNAO-Analysis.Windows.x64`. SAM-only uses the same layout so reinstall can add
the desktop without moving the server:

```text
<install directory>/
├── DNAO-Analysis.exe             desktop component
├── _internal/                   independent desktop runtime
├── licenses/                    ORBA and desktop dependency notices
├── README-installation.txt
├── dnao-installation.ini        installer ownership/version marker
├── unins000.exe / unins000.dat
└── server/
    ├── dnao-sam-server.exe
    ├── _internal/               independent SAM runtime and packaged YAML
    ├── licenses/
    └── models/                  optional, selected by default with SAM
        ├── checkpoint.pt
        └── defaults.json
```

There is no `server/DNAO-SAM-Server/` nesting. The existing defaults manifest and
checkpoint are copied unchanged. Desktop `_internal` and server `_internal` are
never merged. SAM-only omits the desktop executable/runtime.

ORBA Start Menu shortcuts are enabled by default; the Desktop shortcut is optional
and unchecked. With bundled weights, `SAM Server (CPU)` launches a console server
using its existing localhost:8008 defaults. Stop it with Ctrl+C. This is an
externally started process: desktop shutdown must leave it alive. A server usage
shortcut remains available without weights. CUDA/external-resource CLI examples
are in the installed instructions. Nothing is launched automatically, registered
as a service or added to PATH, firewall rules or autostart. Publisher/author fields
are omitted because the repository does not establish them; no icon was invented.

### First native installer build

Use the **existing accepted release outputs**, not a manually combined staging
copy. Do not rerun their PyInstaller wrappers merely to build the installer.
Required defaults:

```text
dist/DNAO-Analysis/                           pristine release desktop
dist/DNAO-SAM-Server/                         accepted model-bearing server
build/pyinstaller/windows/release/build-info.json
build/pyinstaller/windows/sam-server/build-info.json
build/pyinstaller/windows/sam-server/bundle-audit.json
```

Keep the original build records with relocated input artifacts. The helper checks
project versions, Windows x64 executable headers, release GUI/console modes,
desktop migrations, Python runtimes, server licenses, model/default pairing and
checkpoint hash. It reruns the existing SAM archive/resource auditor and compares
the recorded inventory/size. The accepted SAM build record lacks an architecture
field; executable PE inspection provides that check without requiring a rebuild.
The model must be the accepted SAM2.1 large `checkpoint.pt` paired with
`configs/sam2.1/sam2.1_hiera_l.yaml`. Extra staged/nested content is rejected.

Prepare a stable compiler from the [official Inno Setup downloads](https://jrsoftware.org/isdl.php)
on native Windows. Choose the actual installed `ISCC.exe` explicitly for the first
build. There is no exact release pin; the helper runs `ISCC.exe --version`, requires
exit code zero and parses the complete numeric stdout. It records the executable
path, actual version, version source and SHA-256. Windows `FileVersion` may be
`0.0.0.0` and does not override successful command output. For legacy Inno Setup 6
only, an explicit `Unknown option: --version` response with the Inno 6 banner and
exit code 1 permits a validated matching Windows file-version fallback. Other
probe failures and malformed versions are rejected. A feature floor of Inno Setup
6.3 is needed for `x64os` selection.
Record the actual selected compiler and successful native build before treating
that compiler as validated. Neither build script installs tools/dependencies.

In Windows PowerShell 5.1 or PowerShell 7, adjust the first two paths to your
checkout and prepared compiler. Reuse the desktop packaging environment, which
already supplies native Python and PyInstaller's read-only archive reader; the
installer needs no Torch/SAM2 build environment:

```powershell
$repo = (Resolve-Path -LiteralPath 'C:\ORBA work\orba').Path
$iscc = (Resolve-Path -LiteralPath 'C:\Program Files\Inno Setup 7\ISCC.exe').Path
# If you prepared a compiler in another location, supply that actual path.
& $iscc --version
if ($LASTEXITCODE -ne 0) { throw 'Compiler version probe failed; review legacy Inno 6 fallback guidance above if applicable.' }

& (Join-Path $repo '.venv\Scripts\Activate.ps1')
python --version
python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }

$tokens = $null
$parseErrors = $null
$wrapper = Join-Path $repo 'packaging\windows\build-installer.ps1'
$null = [System.Management.Automation.Language.Parser]::ParseFile(
    $wrapper, [ref]$tokens, [ref]$parseErrors
)
if ($parseErrors.Count -gt 0) { throw ($parseErrors | Out-String) }

python -m pytest -q (Join-Path $repo 'tests\infrastructure\test_windows_installer_build.py')
if ($LASTEXITCODE -ne 0) { throw 'Installer helper tests failed.' }

$callerDirectory = (Get-Location).Path
& $wrapper -IsccPath $iscc
if ((Get-Location).Path -ne $callerDirectory) { throw 'Caller directory was not restored.' }
```

Alternatively run the wrapper's absolute path from an unrelated directory. All
default inputs still resolve from the script's checkout. Explicit relative inputs
resolve against caller CWD; spaces are supported. Optional overrides are:

```powershell
& $wrapper -IsccPath $iscc `
  -DesktopBundle 'D:\Accepted artifacts\DNAO-Analysis' `
  -SamBundle 'D:\Accepted artifacts\DNAO-SAM-Server' `
  -DesktopBuildInfo 'D:\Accepted records\desktop\build-info.json' `
  -SamBuildInfo 'D:\Accepted records\server\build-info.json' `
  -SamBundleAudit 'D:\Accepted records\server\bundle-audit.json'
```

Without `-IsccPath`, discovery checks PATH, then conventional Inno Setup 6/7
locations under Program Files and per-user Programs, choosing the highest file
version there. A nonstandard compiler location requires an explicit path.
Compiler failure is nonzero and leaves the previous published output intact.
Validation precedes cleanup of installer work output. Input bundles are read-only;
do not run another artifact build while compiling their installer.

### Output and versioning

`pyproject.toml` is the maintained version source (currently `0.5.0`).
Build records for both runtimes must match the checkout's source version.
Numeric `major.minor.patch` becomes Windows version `major.minor.patch.0`.
Application executable version resources are unchanged; installers do not rebuild
or patch the accepted executables. Both artifact records must match this version.

```text
dist/installer/0.5.0/
├── DNAO-Analysis-0.5.0-windows-x64-setup.exe
├── DNAO-Analysis-0.5.0-windows-x64-setup-1.bin
├── ... additional numbered .bin slices
├── installer-build-info.json
└── SHA256SUMS

build/installer/windows/0.5.0/
├── compiler.log
├── installer-build-info.json
└── dnao-installation.ini
```

Distribute the EXE **and every adjacent numbered BIN**, plus build records/hashes.
The package uses 2 GB slices and non-solid compression for component installation;
Client-only users still download the full offline package. Missing/gapped output
slices are rejected. Successful builds record the compiler identity, project/input
records, complete input-file hashes/destinations/components, model hash, installer
source hashes and output hashes. `SHA256SUMS` also covers the build-info JSON.
Reproduction means known inputs/tool versions and names, not byte-identical output.

Compile into work output, verify/hash the complete result, then publish it. The
previous version directory is moved aside during publication and restored if the
new directory rename fails. A leftover `dist/installer/<version>.previous` after
an interrupted publication requires manual review of the published/previous
records before removing or restoring that directory; it is not silently deleted.
Other versions, PyInstaller outputs and ordinary wheel output are untouched.

### Repair, component changes and uninstall

Run Setup again to repair or change components. Previous directory/components/tasks
are remembered. Same-version repair is supported; downgrades are rejected. Close
the installed desktop and server until Setup finishes. Narrow WMI checks compare
executable paths before modification/uninstall; no process is terminated. Servers
at other inspectable paths do not block. If WMI fails or a matching process's path
cannot be inspected, Setup refuses safely before cleanup. Native acceptance must
exercise this check as a standard Windows user.

A fresh install requires an empty, separate program directory. Reinstall requires
a matching ownership marker; copying a portable tree is not adoption. To relocate,
uninstall and reinstall. Installation paths and managed folders must not contain
symbolic links/junctions. The stamped marker also supports retry after an interrupted
installation has begun copying payloads but has not published its uninstall entry.

Reinstall removes only known executables, runtime/model/license folders and known
shortcuts, then installs selected components. Cleanup is verified before copying
new payloads. This explicitly handles Client-only ↔ combined, SAM-only ↔ combined,
and deselecting weights. Resources are private to this application and replaced
regardless of DLL version. Unrelated files outside these managed folders survive.
Keep custom models outside the install directory. Folder replacement is not
transactional: a failed or interrupted upgrade may require rerunning Setup.

Uninstall removes files recorded by Inno and empty program directories. It never
sweeps the install root or deletes per-user application data. There is no purge
option. Installed instructions and uninstall messaging explain retention of:

- `%LOCALAPPDATA%\DNAO-Analysis\analysis.sqlite3` and `artifacts\`.
- `%LOCALAPPDATA%\DNAO-Analysis\Logs\sam\` and other per-user state.
- Existing QSettings preferences, normally
  `HKCU\Software\DNA Origami Analysis\DNA Origami Analysis`.
- Explicit projects, external checkpoints and original source images.

Uninstall/reinstall leaves existing data usable subject to existing application
schema validation. Installation never opens, initializes, upgrades or relocates
databases. A retained unrelated file inside the program root makes it nonempty;
move that file to its intended data location or choose an empty directory before
a fresh install. Data in the normal per-user storage needs no such movement.

### Recovering the 0.1.0 unknown-constant uninstaller

The original script used `ExpandConstant('{userprofile}')` in `DirectoryProblem`,
called by both `PrepareToInstall` and `InitializeUninstall`. Pascal string
constants are expanded at runtime, so successful compilation did not detect it.
The corrected script uses the supported `GetEnv('USERPROFILE')` API and refuses
modification/uninstall if the value is missing, relative or nonexistent, before
normalizing paths. Profile roots/ancestors remain forbidden. Local application
data and shortcut paths still use documented shell-folder constants. All existing
ownership, registry-location, version, reparse-point and process checks remain.

Repair the installed 0.1.0 **before attempting uninstall again**:

1. Preserve the original installer/build records and back up research data using
   your usual backup procedure. Keep the installed ownership marker, uninstall
   EXE/DAT and uninstall registry entry intact. Do not manually delete the program
   or user data, and do not run a registry cleaner.
2. Rebuild **only the installer** using the accepted, pristine independent desktop
   and SAM artifacts and their records, as shown in [First native installer
   build](#first-native-installer-build). Select **Inno Setup 7.1.0**, matching the
   broken installer, explicitly with `-IsccPath`; check `--version` and the new
   `installer-build-info.json`. Do not use an older compiler for this repair.
   No application version bump or PyInstaller rebuild is needed. Keep the new
   setup EXE and all its newly generated BIN slices together; never mix builds.
3. Close the installed desktop and all servers from this installation. Sign into
   the **same Windows account that installed it**, and run corrected Setup normally
   (no Run as administrator, alternate credentials or changed environment).
   For example, from an unrelated working directory:

   ```powershell
   & 'C:\ORBA work\orba\dist\installer\0.1.0\DNAO-Analysis-0.1.0-windows-x64-setup.exe' '/LOG=C:\Users\YOUR-USER\Desktop\dnao-repair.log'
   ```

   Adjust both paths. Keep version **0.1.0**, the existing installation directory
   and the existing selected components/tasks, including the model. Check these
   selections in the wizard. Let repair finish successfully before launching apps.
   A missing/mismatched marker, inaccessible process or profile error requires
   investigation; do not bypass validation or choose a new directory.
4. Check the repair log for errors, verify the original uninstall-log name remains
   (normally `unins000.dat`) without a second numbered uninstall log, and retain
   the log as evidence. The DAT is expected to change as records are appended.
   Confirm desktop launch, bundled SAM initialization and real segmentation.
5. Close the applications again, then uninstall through Windows Programs and
   Features in that same account. Confirm removal of installed program files and
   shortcuts, with database/artifacts/logs/preferences and external projects,
   models and source images retained. Unrelated files can leave the root nonempty.

This recovery relies on Inno's documented behavior: the same AppId and directory
reuse and [append to the existing uninstall log](https://jrsoftware.org/ishelp/topic_appendnotes.htm)
(`UninstallLogMode=append` is the unchanged default). Only one
[uninstall Pascal script](https://jrsoftware.org/ishelp/topic_scriptuninstall.htm)
runs, normally from the most recent installation; a compiler downgrade can cause
the older broken script to remain selected. The corrected full installer keeps
AppId `DNAO-Analysis.Windows.x64`, application version, layout and components
unchanged, and does not invoke the broken uninstaller during repair. Thus a
same-version over-install with the same compiler is the supported recovery path;
it still needs the native recovery acceptance below, rather than assuming that
compilation or source tests establish runtime behavior.

### Licenses and runtime prerequisites

ORBA-authored software and documentation are licensed under CC BY-NC 4.0
(`CC-BY-NC-4.0`). Both native bundles include the complete
[ORBA license](../../LICENSE) at `licenses/ORBA/LICENSE`, the CPython license,
and available license files from installed runtime and transitive dependencies.
The installer includes the desktop and server notice directories with their
respective components. The desktop also carries Qt for Python's upstream LGPL
and GPL texts in `licenses/Qt/`.

Before distributing binaries, review the actual bundled libraries. Qt/PySide6
requires the applicable upstream notices, corresponding source availability and
user library replacement rights under LGPL, or appropriate alternative terms.
Check the exact Qt modules, including plugins, for their licensing terms. See
[Qt's LGPL obligations](https://www.qt.io/development/open-source-lgpl-obligations).
Review the bundled OpenCV/FFmpeg and numerical-library dependencies for any
LGPL, GPL with runtime exceptions, or other source and redistribution obligations.
Preserve the MPL-2.0 terms and source availability for any covered certifi files.
Any GPL-covered combined work requiring licensing as a whole under the GPL
would conflict with ORBA's non-commercial restriction.
Verify PyTorch/torchvision notices and redistribution terms for each bundled
NVIDIA CUDA component using its matching [NVIDIA license](https://docs.nvidia.com/cuda/eula/index.html).

The pinned [SAM2 README](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/README.md#license)
identifies its checkpoints as Apache 2.0 licensed. Preserve the accompanying SAM2
notices and record the origin and hash of the actual checkpoint. SAM3 is externally
provisioned under [Meta's SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE).
The ORBA license applies to ORBA-authored material for which the authors hold
the necessary rights. All third-party components retain their upstream terms
and recipients retain the rights granted by those licenses. Reinstall this
checkout in each build environment before producing new bundles so that the
installed project license metadata is current. Collected notices are one
part of binary redistribution review; assess any additional component-specific
notices and source obligations for the final artifacts.

No prerequisite installer was added. Existing bundles include Python/runtime DLLs;
the SAM audit verifies Torch CPU/CUDA runtime libraries. Actual VC++ dependencies
cannot be inferred completely from the specs or Linux tests. On native Windows,
inspect executable/DLL imports (for example using build-machine `dumpbin /DEPENDENTS`
when available), record installed VC++ runtime versions and test on a clean system.
If a missing runtime is demonstrated, review permitted app-local redistribution
or an explicit prerequisite separately. CPU must work without an NVIDIA GPU/driver;
CUDA requires a compatible GPU driver, but no CUDA Toolkit. No Python, Conda, Git
or SAM2 source installation is an end-user requirement.

### Focused installer acceptance

Source checks, using existing test dependencies:

```powershell
python -m pytest -q `
  tests/infrastructure/test_windows_installer_script.py `
  tests/infrastructure/test_windows_installer_build.py `
  tests/infrastructure/test_runtime_paths.py `
  tests/infrastructure/test_sam_server_configuration.py `
  tests/infrastructure/test_sam_launch.py `
  tests/infrastructure/test_sam_server_packaging.py
```

Helper tests exercise artifact rejection, destination inventory, compiler version
recording, input preservation, missing output slices, compiler failure and publication
recovery. They stub the compiler/archive boundary and do not compile an installer.
Script tests also audit all declarative constants and Pascal string constants
against a narrow documented inventory, and guard fail-closed profile resolution.
They do not execute Pascal code or establish runtime constant expansion.

After a native build, use a **disposable standard Windows account** with no existing
ORBA installer registration. The opt-in test installs real payloads several times
and creates/removes real per-user shortcuts and uninstall registration:

```powershell
$env:DNAO_INSTALLER_DISPOSABLE_USER = '1'
$env:DNAO_INSTALLER_EXE = (Resolve-Path -LiteralPath '.\dist\installer\0.5.0\DNAO-Analysis-0.5.0-windows-x64-setup.exe').Path
python -m pytest -q tests/packaging/test_windows_installer.py
```

It checks setup/uninstall logs for runtime errors and unknown constants even when
the process exits successfully, rejects missing/relative profile values in both
lifecycle paths, and checks same-version repair reuses and appends to the uninstall
log before successful uninstall. It also verifies output hashes, default full installation, installed file hashes,
component transitions, stale-resource cleanup, shortcut changes, refusal while an
explicitly started installed server runs, uninstall and root-file retention. It
does not establish real segmentation, desktop launch, QSettings/per-user research
data retention or native compiler success. Selecting it without the required
native/disposable-user inputs fails; ordinary source-suite collection skips it.

Record this focused manual matrix separately on Windows 11 and Windows 10:

| Scenario | Required result |
|---|---|
| Default combined installation as standard user | No UAC; Start Menu launch; blank resources resolve bundled large model; offline real CPU segmentation |
| Client-only → combined → Client-only | Local capability follows server executable; data/preferences retained; no stale server/model files |
| SAM-only, then add desktop | CPU shortcut serves real inference; desktop discovers unchanged `server/` layout |
| Custom SAM without weights | Explicit external checkpoint/config works; packaged weights/defaults absent |
| Spaced path and unrelated CWD | Installer wrapper restores CWD; executable/shortcut paths and defaults work |
| Owned vs external SAM | Desktop-owned child stops; console/external and preflight-reused servers survive desktop shutdown; occupied non-SAM port remains untouched |
| Active installed processes | Modify and uninstall refuse before cleanup; no termination; another installation's server survives |
| Repair and version change | Same-version repair, stale-file removal, component/task retention and downgrade refusal |
| Broken 0.1.0 recovery in a disposable account | Install archived original 7.1.0-built package; reproduce unknown constant/uninstall refusal; repair with corrected 7.1.0-built 0.1.0 in the same path/account/components; original DAT reused, no second uninstall log; uninstall succeeds and research data/preferences survive |
| Interactive runtime and path safety | No startup/wizard/uninstall runtime dialogs; profile root/ancestors, Windows, application-data overlap, unrelated nonempty directory, mismatched marker and linked paths all refused before cleanup; normal default and spaced paths succeed |
| Uninstall/reinstall | Real database, overlays/artifacts, logs and QSettings retained and usable; explicit projects/source images unchanged |
| Clean machine | No Python/Conda/Git/checkout/CUDA Toolkit; CPU without NVIDIA hardware; separate CUDA test with compatible driver |
| Unsupported architecture / missing BIN | Clear refusal on x86/ARM64 or incomplete offline package |

Keep installer hashes, input/source revision records, compiler version, Windows
version, VC++ runtime inventory and GPU/driver information with the results.
Windows 11 installer acceptance is owner-reported above. Windows 10 and each
untested compiler/PowerShell combination remain separate checks; the report does
not identify all tool versions. Do not infer them from source tests.
