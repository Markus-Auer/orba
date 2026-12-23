# ORBA — Native Ubuntu application packaging

Status: **ORBA 0.5.0 packaging configuration; native rebuild and acceptance pending.**
Historical owner-reported acceptance on Ubuntu 22.04 WSL2 and Ubuntu 24.04 VirtualBox
is recorded in [acceptance.md](acceptance.md) and the
[historical Linux preview notes](release-notes-v0.2.0.md). Those results predate the
publication repository. Physical native CUDA, Ubuntu 22.04 outside WSL2 and Linux
uninstall/data preservation remain unverified. The Debian-packaged SAM runtime is SAM2.
SAM 3.1 requires an independently provisioned environment or remote service as
described in the [ORBA README](../../README.md#sam-31) and
[third-party licensing notice](../../THIRD_PARTY_NOTICES.md).

The deliverable is the complete installed application: desktop, independent SAM
runtime, and the SAM2.1 large checkpoint/config. Desktop and SAM environments are
separate build inputs, not separate acceptance milestones. No AppImage, portable
archives, root-run application, background service, or startup downloads are used.

## Build host and dependencies

Build on **Ubuntu 22.04 x86_64**, using Linux CPython 3.11.17. **Ubuntu 22.04.5
under WSL2 is supported and is the primary development build environment.** Native
Ubuntu and dedicated Ubuntu VMs are also supported. The wrappers retain Ubuntu
version, architecture, CPython 3.11 and dependency validation; WSL1/unidentified
WSL kernels remain unsupported. They install nothing and do not replace system Python.

In WSL2, run these commands inside the Ubuntu 22.04 distribution, using its Linux
tools. Keep the checkout, environments and build outputs on its Linux filesystem
(for example under `~/orba`), not `/mnt/c` or another Windows drive.
Windows-hosted checkpoint inputs can be read and copied into the bundle, but must
not become runtime references. Windows PATH entries are filtered from build
subprocesses; Windows executables and bundled or linked WSL-only libraries/search
paths are rejected. WSL's NVIDIA driver shims must not be packaged.

The audit distinguishes a **bundled driver** (always rejected) from the portable
host driver ABI `libcuda.so.1`. `ldd` may resolve that SONAME to WSL's shim on the
builder or to a native NVIDIA driver on Linux. This external driver is recorded
per consuming ELF in `elf-audit.json` under `host_driver_dependencies`; it is not
copied or turned into an NVIDIA-driver Debian dependency. A missing external
`libcuda.so.1` is recorded as null on CPU-only hosts. Other unresolved libraries,
WSL-only dependencies/search paths, Windows binaries and bundled driver files
still fail the audit. CUDA user-space libraries remain required in the bundle.

Build records retain the kernel and mark `build_environment` as `wsl2` or
`native-linux`. The Debian manifest records component build environments and the
assembly host. A successful WSL2 build, WSLg launch or WSL CUDA smoke test establishes
WSL-specific evidence only. Clean Ubuntu 24.04 VirtualBox CPU acceptance is
owner-reported separately; Ubuntu 22.04 outside WSL2 and physical native CUDA
remain unverified. Native CUDA needs native hardware.

Initial pins (full transitive versions are captured in each build record):

| Dependency | Version |
| --- | --- |
| PyInstaller / hooks-contrib | 6.22.3 / 2026.8, from pyproject.toml |
| PySide6 / Essentials / Addons / shiboken6 | 6.11.0 |
| Pillow | 12.2.0 |
| Torch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 |
| Hydra / OmegaConf | 1.3.2 / 2.3.0 |
| SAM-2 | 1.0, official archive revision 2b90b9f5ceec907a1c18123530e92e794ad901a4 |
| Bundled config | configs/sam2.1/sam2.1_hiera_l.yaml |

On the Ubuntu 22.04 builder, install OS build tools and graphical libraries:

```bash
sudo apt update
sudo apt install build-essential binutils dpkg-dev xz-utils ca-certificates curl git \
  libssl-dev libsqlite3-dev libffi-dev libbz2-dev liblzma-dev zlib1g-dev \
  libreadline-dev libncursesw5-dev uuid-dev \
  libgl1 libegl1 libglib2.0-0 libfontconfig1 libfreetype6 libdbus-1-3 \
  libx11-6 libx11-xcb1 libxext6 libxrender1 libsm6 libice6 \
  libxcb1 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
  libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-shm0 libxcb-sync1 \
  libxcb-xfixes0 libxcb-xinerama0 libxcb-xkb1 libxkbcommon0 libxkbcommon-x11-0 \
  libwayland-client0 libwayland-cursor0 libwayland-egl1 libtiff5 \
  fonts-dejavu-core desktop-file-utils
```

This list prepares the builder. The binary audit determines actual package
dependencies from system-provided shared libraries, plus dynamic font/GL/XCB
requirements. Ubuntu 24.04's `libglib2.0-0t64` is an alternative in generated
dependencies. The application does not depend on a system Python, system Qt,
Conda, SAM checkout, PyTorch installation or CUDA Toolkit.

If CPython 3.11.17 is not already available, build the official source in a
user-owned prefix. The shared library and its rpath belong to the build Python;
the frozen application collects its own Python runtime.

```bash
mkdir -p "$HOME/dnao-linux-build"
cd "$HOME/dnao-linux-build"
curl --fail --location --remote-name https://www.python.org/ftp/python/3.11.17/Python-3.11.17.tar.xz
printf '%s  %s\n' \
  bfb74ad39efae27cda510f134ab408e00f9992c56851cfc0b1cdb5646da11599 \
  Python-3.11.17.tar.xz | sha256sum --check
tar -xf Python-3.11.17.tar.xz
cd Python-3.11.17
dnao_prefix="$HOME/dnao-linux-build/python-3.11.17"
./configure --prefix="$dnao_prefix" --enable-shared --with-ensurepip=install \
  LDFLAGS="-Wl,-rpath,$dnao_prefix/lib"
make -j2
make install
cp LICENSE "$dnao_prefix/lib/python3.11/LICENSE.txt"
"$dnao_prefix/bin/python3.11" -c 'import ssl, sqlite3, ctypes, bz2, lzma; print(ssl.OPENSSL_VERSION)'
```

Allow substantial disk space for two environments, both bundles, Debian staging
and compression. Record actual disk use and RAM/swap requirements during native
acceptance rather than assuming Windows sizes or laptop CPU performance.

## Prepare separate environments

From the repository root, use an existing, trusted SAM2.1 large checkpoint outside
`build/` and `dist/`. Verify its hash against the previously accepted model record.
The scripts never fetch a checkpoint, modify it or build SAM2's optional extension.

```bash
dnao_repo="$(pwd)"
dnao_tools="$HOME/dnao-linux-build"
dnao_python="$dnao_tools/python-3.11.17/bin/python3.11"
dnao_model="/absolute/path/to/accepted/sam2.1_hiera_large.pt"

"$dnao_python" -m venv "$dnao_tools/desktop-env"
"$dnao_tools/desktop-env/bin/python" -m pip install --upgrade pip setuptools wheel
"$dnao_tools/desktop-env/bin/python" -m pip install \
  -c "$dnao_repo/packaging/linux/desktop-constraints.txt" -e "$dnao_repo[desktop,packaging]"

"$dnao_python" -m venv "$dnao_tools/sam-env"
"$dnao_tools/sam-env/bin/python" -m pip install --upgrade pip setuptools wheel
"$dnao_tools/sam-env/bin/python" -m pip install \
  torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
SAM2_BUILD_CUDA=0 "$dnao_tools/sam-env/bin/python" -m pip install --no-build-isolation \
  -c "$dnao_repo/packaging/linux/sam-server-constraints.txt" \
  'SAM-2 @ https://github.com/facebookresearch/sam2/archive/2b90b9f5ceec907a1c18123530e92e794ad901a4.zip'
"$dnao_tools/sam-env/bin/python" -m pip install \
  -c "$dnao_repo/packaging/linux/sam-server-constraints.txt" -e "$dnao_repo[packaging]"
```

Builds pin critical dependencies and save all resolved versions with `pip freeze`.
They do not promise byte-identical rebuilds or a fully locked dependency solve.
For a rebuild, retain the OS/Python baseline, use the accepted build's recorded
requirements and SAM2 archive provenance, then reinstall the same checkout.
Do not upgrade Torch, hooks or Qt as an incidental packaging change.

## Build the complete application

After committing the publication source, build both runtimes and assemble a complete set. The build records require a valid Git HEAD.
The output directory must not exist; archive older outputs/records separately.
Each executable bundle is an intermediate input, not a desktop-only release.
The scripts accept absolute paths containing spaces and can be called from any CWD.
For existing build environments, refresh project metadata after the version bump
without changing accepted dependency versions, then check both environments:

```bash
"$dnao_tools/desktop-env/bin/python" -m pip install --no-deps -e "$dnao_repo[desktop,packaging]"
"$dnao_tools/sam-env/bin/python" -m pip install --no-deps -e "$dnao_repo[packaging]"
"$dnao_tools/desktop-env/bin/python" -m pip check
"$dnao_tools/sam-env/bin/python" -m pip check
```

Run these three build/assembly steps, stopping on any failure:

```bash
DNAO_BUILD_PYTHON="$dnao_tools/desktop-env/bin/python" \
  bash "$dnao_repo/packaging/linux/build-desktop.sh"
DNAO_BUILD_PYTHON="$dnao_tools/sam-env/bin/python" \
  bash "$dnao_repo/packaging/linux/build-sam-server.sh" --model-checkpoint "$dnao_model"
DNAO_BUILD_PYTHON="$dnao_tools/desktop-env/bin/python" \
  bash "$dnao_repo/packaging/linux/build-deb.sh" \
  --maintainer 'YOUR NAME <YOUR EMAIL>' \
  --output-dir "$dnao_repo/dist/linux/deb-v0.5.0"
```

Replace the maintainer value with the actual package maintainer. Optional
`--desktop-bundle`, `--sam-bundle`, `--desktop-build-info`, and `--sam-build-info`
select other explicit Linux inputs. `--debian-revision` defaults to `1~linux1`.
Change that packaging revision for a subsequent packaging build; the source
application version is read from `pyproject.toml` (currently **0.5.0**).

After a packaging-only SAM audit fix, rerun `build-sam-server.sh` with the same
checkpoint, then `build-deb.sh`; the accepted desktop bundle does not need rebuilding.
Assembly still requires both recorded application versions and source fingerprints
to match the checkout and verifies both bundle inventories/audits. Packaging-only
Git revisions may differ and are retained separately in manifest `source_revisions`.

Builds clean only their own Linux component outputs after preflight. They record
the source revision/dirty state, Python/OS/dependency versions, model hash/config,
hook hashes, CUDA build/availability and driver diagnostics when available.
They preserve logs and failed-build records. Debian assembly refuses existing
output directories and mismatched/tampered bundles, stages copies and publishes
the output only after every compressed package passes the asset-size check.

The accepted build produced five packages, including the size-triggered CUDA
package. The listing below shows the expected release set; actual output and
splitting remain determined by audited compressed sizes.

Artifacts and records:

```text
dist/linux/DNAO-Analysis/                  intermediate desktop runtime
dist/linux/DNAO-SAM-Server/                intermediate model-bearing SAM runtime
build/pyinstaller/linux/{desktop,sam}/
    build-info.json                      inventory, hashes, provenance, dependency snapshot
    requirements-build.txt
    build-transcript.txt
    elf-audit.json                       every ELF, ldd results and system dependencies
dist/linux/deb-v0.5.0/
    dnao-analysis_0.5.0-1~linux1_linux_amd64.deb
    dnao-desktop_0.5.0-1~linux1_linux_amd64.deb
    dnao-sam-server_0.5.0-1~linux1_linux_amd64.deb
    dnao-sam-model_0.5.0-1~linux1_linux_amd64.deb
    dnao-sam-cuda_0.5.0-1~linux1_linux_amd64.deb
    SHA256SUMS
    linux-build-manifest.json
    {desktop,sam}-build-info.json
    {desktop,sam}-elf-audit.json
```

The metapackage `dnao-analysis` has exact-version dependencies on desktop, SAM
and model. These component packages keep downloads below GitHub's **strictly
under 2 GiB per asset** limit without fragmenting a `.deb`. If the compressed SAM
runtime still exceeds the limit, the assembler moves its complete `nvidia/`
library tree into `dnao-sam-cuda`, retaining all installed paths and symlinks and
adding an exact-version dependency. Ownership transitions declare Breaks/Replaces.
If any individual package is still too large, assembly fails without publishing
a partial set; another coherent Debian library package would need review.

The manifest reports each actual compressed package size, combined download
size, original bundle sizes and hashes. No estimated sizes are treated as output.
Inspect with `dpkg-deb --info FILE.deb` and `dpkg-deb --contents FILE.deb`.

## Installation, launch and removal

Targets are Ubuntu 22.04/24.04 x86_64 with a graphical desktop session. Ubuntu
24.04 CPU has clean-VM acceptance; Ubuntu 22.04 runtime acceptance is WSL2 only.
No system Python, Conda, SAM2 checkout or CUDA Toolkit is required. Provide disk
space for both frozen runtimes and the large checkpoint; exact size/RAM/time
measurements were not supplied in the acceptance report.

Copy all five matching-version packages and `SHA256SUMS` to the target. From that
directory, verify hashes and install the complete set together:

```bash
sha256sum --check SHA256SUMS
sudo apt install ./dnao-{analysis,desktop,sam-server,sam-model,sam-cuda}_0.5.0-1~linux1_linux_amd64.deb
dnao-analysis
```

Replace the revision in the command if needed. For a future build that does not
produce a separate CUDA package, install its complete manifest-listed set instead.
Do not mix package versions or use a directory containing older package sets.

APT resolves system library requirements using the configured Ubuntu repositories
if they are not already installed. All application, model and ML runtime files
are local. A fully offline OS installation needs its system prerequisites already
installed or otherwise available to apt. There is no application-startup download.

The standard Applications menu entry is **ORBA**. Run as the
logged-in user, without sudo. `/usr/bin/dnao-analysis` forwards all arguments to
the desktop; `/usr/bin/dnao-sam-server` forwards all arguments to the server.

```text
/opt/dnao-analysis/
    DNAO-Analysis
    _internal/                          independent desktop Python, Qt, migrations
    licenses/
    server/
        dnao-sam-server
        _internal/                      independent SAM Python, torch, NVIDIA libraries
        licenses/
        models/checkpoint.pt
        models/defaults.json
/usr/bin/{dnao-analysis,dnao-sam-server}
/usr/share/applications/dnao-analysis.desktop
/usr/share/icons/hicolor/scalable/apps/dnao-analysis.svg
/usr/share/doc/dnao-*/
```

### Licenses and redistribution

ORBA-authored software and documentation are licensed under CC BY-NC 4.0
(`CC-BY-NC-4.0`). Both runtime bundles include the complete
[ORBA license](../../LICENSE) at `licenses/ORBA/LICENSE`, the CPython license,
and available notices from installed dependencies. Desktop bundles also include
upstream Qt for Python LGPL and GPL license texts. Every Debian package includes
the ORBA license under `/usr/share/doc/<package>/LICENSE`; separate model and CUDA
packages also carry the SAM runtime's notice collection.

Review the actual binary contents before distribution. Confirm Qt/PySide6 module
licenses, corresponding source availability, library replacement rights and
additional notices under [Qt's LGPL obligations](https://www.qt.io/development/open-source-lgpl-obligations).
Review the bundled OpenCV/FFmpeg and numerical-library dependencies for any
LGPL, GPL with runtime exceptions, or other source and redistribution obligations.
Preserve the MPL-2.0 terms and source availability for any covered certifi files.
Any GPL-covered combined work requiring licensing as a whole under the GPL
would conflict with ORBA's non-commercial restriction.
Check the applicable licenses for PyTorch and each bundled CUDA component using
[NVIDIA's license information](https://docs.nvidia.com/cuda/eula/index.html).
The official [SAM2 checkpoint license](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/README.md#license)
is Apache 2.0; retain the upstream notices and actual model provenance. SAM3 is
provisioned separately under [Meta's SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE).
Third-party components retain their respective upstream terms.
The ORBA license applies to ORBA-authored material for which the authors hold
the necessary rights. Recipients retain the rights granted by each third-party
license. Reinstall this checkout in each build environment before producing
new bundles so that the installed project license metadata is current.


No database, settings or writable runtime state live under `/opt`. Existing
platformdirs data/state/log locations and the QSettings namespace are unchanged.
SAM runs in the user's state directory, with stdout/stderr in the user's SAM log.
Default discovery uses `/opt/dnao-analysis/server/dnao-sam-server`; blank model
fields use the server's own bundled defaults, never CWD or a source checkout.

CPU is the default and requires no NVIDIA GPU/driver. CUDA requires compatible
native hardware and a driver supporting the bundled CUDA 12.8 components and GPU.
Use a current supported driver and record the exact version; do not infer RTX
5080 support from CUDA 12.x's generic minor-compatibility minimum. No driver or
Toolkit is shipped. Selecting unavailable CUDA produces an explicit failure;
there is no silent CPU or mock fallback.

Client-only: install just `./dnao-desktop_*.deb`. It supports mock and external
HTTP SAM. SAM-only: install the server and model packages, plus the CUDA package
if this build generated one. The complete set remains the recommended install.
SAM without bundled weights can use explicit checkpoint/config CLI arguments.

Before upgrades or removal, close the desktop and manually launched servers.
Install a newer exact-version package set together with `sudo apt install`.
Do not replace frozen files manually. The package manager owns application
resources; no maintainer scripts scan for processes or touch home directories.
Removing a required component also removes the complete-application metapackage.

```bash
sudo apt remove dnao-analysis dnao-desktop dnao-sam-model dnao-sam-server
# Only when that optional package was installed:
sudo apt remove dnao-sam-cuda
```

The declarative package design preserves databases, original images, generated artifacts,
logs and settings in every user's home, as well as explicitly selected projects.
Actual Linux uninstall/purge and user-data preservation remain unverified.
After reinstallation the desktop checks the managed project at startup and backs up
supported older databases before upgrading. An explicitly opened project asks for confirmation.

## Verification and acceptance

Focused automated source/package checks (offscreen Qt, in a test environment):

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q \
  tests/infrastructure/test_linux_packaging.py \
  tests/infrastructure/test_sam_launch.py \
  tests/infrastructure/test_sam_server_configuration.py \
  tests/presentation/desktop/test_frozen_desktop_startup.py \
  tests/presentation/desktop/test_sam_connection.py
```

The Debian tests construct and extract **synthetic** packages without root. They
verify dependencies, installed paths/modes/symlinks, hashes, size-driven CUDA
separation and no user-data payload or lifecycle scripts. They do not prove
installation, package-manager upgrades/removal or real inference.

Use [acceptance.md](acceptance.md) for owner-reported results and remaining checks.
An optional real-server check is in `tests/packaging/test_linux_bundles.py`.
Keep native Ubuntu CPU, native CUDA, WSL supplementary results and Windows
acceptance distinct. Clean Ubuntu 24.04 VM startup and real CPU masks have been
owner-accepted for the historical release. Recheck installed startup and real masks
for the current rebuilt artifacts. If native CUDA hardware is unavailable, record
CUDA as unverified. Release tags are platform-independent; asset names identify
Linux and amd64. Publish any new binary release only after owner review of the
matching source, package set and acceptance results.
