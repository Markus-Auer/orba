ORBA - Windows installation

Recommended: Client + local SAM server + bundled model.
This includes the independent desktop and SAM runtimes and the validated SAM2.1
large checkpoint/configuration. In the desktop choose Start SAM locally; leave
repository, checkpoint and config fields blank to use bundled defaults. Select
CPU, or CUDA when a compatible NVIDIA GPU/driver is available. Nothing is
downloaded during installation or startup. Python, Conda, Git, a SAM2 checkout
and CUDA Toolkit are not required on the researcher's machine.

Client only can connect to an existing HTTP SAM service or continue without SAM.
SAM 3.1 is independently provisioned. To start it locally, install ORBA and
SAM3 in a separate Python 3.12 environment, obtain the checkpoint, then select
SAM 3.1 Multiplex and the environment's Python executable in SAM Setup.
See licenses/ORBA/THIRD_PARTY_NOTICES.md (or server/licenses/ORBA/ in a
server-only installation) for the applicable licensing notice.
SAM server only installs the same server/ directory used by combined installs.
Custom can omit bundled weights; explicit checkpoint/config paths are then
required. CPU is the standalone server's default; no automatic CUDA fallback
or mock segmentation fallback is introduced.

The optional Start Menu SAM Server (CPU) shortcut opens a console server on
127.0.0.1:8008 using bundled defaults. Stop that console server with Ctrl+C.
It is an external server: the desktop does not own or stop it. To select CUDA
or external resources, open PowerShell in the installation directory and run:

  & '.\server\dnao-sam-server.exe' --device cuda
  & '.\server\dnao-sam-server.exe' --model-checkpoint 'C:\DNAO models\sam2.1_hiera_large.pt' --model-config configs/sam2.1/sam2.1_hiera_l.yaml --device cpu

Installation is per user; the default program directory is
%LOCALAPPDATA%\Programs\DNAO-Analysis. No service, autostart entry, firewall rule,
PATH entry or prerequisite installer is added. Intended targets: Windows 10/11
x64. Native Windows 10 and installer acceptance must be recorded separately.

Run Setup again to repair or change components. Close the desktop and server
from this installation before modifying it or uninstalling. Setup never stops
processes. The desktop still stops only SAM processes it actually launched.
Older versions cannot replace a newer installed version. To move the program,
uninstall and reinstall; no project relocation or import is performed.

_internal/, licenses/, server/_internal/, server/licenses/ and server/models/
are replaceable program resources. Do not keep custom models or research data
there: keep external models outside the installation and supply their paths.
An interrupted upgrade can require rerunning Setup; folder replacement is not
transactional. Keep programs closed until Setup finishes.

UNINSTALL RETAINS USER DATA
Normal uninstall removes installed program files and shortcuts, and keeps:
  %LOCALAPPDATA%\DNAO-Analysis\analysis.sqlite3
  %LOCALAPPDATA%\DNAO-Analysis\artifacts\
  %LOCALAPPDATA%\DNAO-Analysis\Logs\sam\
  Other per-user application state and existing QSettings preferences
  Explicit project databases/artifacts and original source images
The Windows QSettings namespace is organization/application "DNA Origami
Analysis" (normally HKCU\Software\DNA Origami Analysis\DNA Origami Analysis).
There is no purge option. Installation never opens or migrates databases.
Unrelated files outside managed resource folders are left in place.

ORBA-authored software and documentation are licensed under the Creative
Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0),
to the extent the authors hold the necessary licensing rights. The complete
license is installed at licenses/ORBA/LICENSE for the desktop and
server/licenses/ORBA/LICENSE for the SAM server. Dependency notices accompany
each runtime. Recipients retain the rights granted by the upstream licenses
of third-party components. Qt/PySide6 components retain their upstream license
terms, including the LGPL where applicable. See licenses/Qt/ for the upstream
license texts.

Meta's official SAM 2 repository identifies its checkpoints as Apache 2.0:
https://github.com/facebookresearch/sam2#license
The packaged inference code uses the pinned SAM2 revision recorded with the
server build. Preserve accompanying server/licenses/ and any desktop notices.
Third-party notice/license completeness, including Qt/PySide and bundled CUDA
libraries, remains part of release review; this installer grants no new rights.

The offline installer consists of its setup EXE and all adjacent numbered BIN
files. Keep them together. Installer compilation is not native acceptance;
record actual installation and real segmentation results before release.
