# Historical native Ubuntu application acceptance

Status recorded **2026-10-22**: focused Linux acceptance **passed as reported by
the project owner**. This is the report date, not an inferred execution date.
The report concerns the earlier v0.2.0 Linux Preview and predates the ORBA
publication repository. Current ORBA binaries require fresh acceptance.

## Reported results

| Environment | Verified in the owner's report |
| --- | --- |
| Ubuntu 22.04 WSL2 | Complete distribution built; all five Debian packages assembled and installed; desktop launches; bundled SAM2 starts; real CPU and CUDA segmentation succeed; automatically spawned SAM stops when desktop closes. |
| Clean Ubuntu 24.04 VirtualBox VM | Fresh OS without Python/Conda/SAM2 development environment; SHA-256 checks passed for all five packages; complete distribution installs; desktop launches; bundled SAM2 starts; real CPU segmentation completes on a test image. |
| Native physical Ubuntu CUDA | Not independently verified. WSL CUDA does not establish this. |
| Ubuntu 22.04 outside WSL2 | Not independently verified. |
| Linux uninstall and user-data preservation | Not independently verified. Preservation is a design/test property pending installed lifecycle acceptance. |
| Windows | Existing Windows 11 packaging/installer owner-accepted separately. Windows 10 remains pending. Published Windows v0.1.0 remains unchanged. |

The three explicit unverified Linux scenarios do **not** block the first preview.
Broader checklist items below remain unverified unless the report specifically
covers them. In particular, successful segmentation does not establish every
TIFF variant, failure path, upgrade, reconnect or graphical-session scenario.

Package hashes, exact tested application/Debian revision, model hash, execution
dates, detailed host/tool versions, test-image identity, screenshots/logs, timings,
and resource measurements were not supplied with this report. Do not fabricate
these values or attribute the report to the newly rebuilt 0.2.0 packages. Archive
the final build manifest/hashes and repeat focused installed checks after rebuild.

## Detailed follow-up checklist

Source update 2026-10-28 adds candidate removal and SAM2 point prompts. Earlier
owner acceptance does not cover these changes. After rebuilding both runtimes,
verify [candidate editing](../../README.md#analysis-workflow),
including point alternatives, refinement, splitting, restart persistence, exports and
rerun warnings. Native CPU, native CUDA and WSL results remain separate.

For future checks record: date, operator, native/VM/WSL, Ubuntu/kernel/glibc/session type, CPU/RAM,
package version and SHA-256 manifest, model hash/config, Torch/CUDA versions,
GPU/driver where applicable, peak memory, disk sizes and inference duration.

| Check | Expected result | Evidence/result |
| --- | --- | --- |
| Clean target | No development Python/Conda/SAM2 environment required. | Clean 24.04 VM accepted; full tool inventory not supplied |
| APT installation | Complete package set installs; dependencies resolve; resources are root-owned and ordinary users can read/execute them. | Installation passed in WSL2 and clean 24.04 VM; detailed ownership checks not reported |
| Launcher | Applications menu and `dnao-analysis` open as a standard user from unrelated CWD; no root access is needed. | Desktop launch passed in both environments; menu/unrelated-CWD details not reported |
| First start | Missing managed database initializes with packaged Alembic scripts in per-user storage. Existing data is validated without replacement/migration. | Pending |
| PNG/TIFF | Register and view representative PNG, TIF and TIFF; decoded image rendering works. | Pending |
| Mock/persistence/export | Explicit mock segmentation, candidates and overlay save work; reopen and confirm persisted results. | Pending |
| Bundled SAM defaults | Local Direct mode, CPU, blank repository/checkpoint/config fields: server starts independently, health becomes ready, log appears in per-user storage. | Bundled server starts in both environments; blank-field/log details not reported |
| Real CPU | Bundled SAM2.1 large returns real masks for the known AFM fixture; desktop persists and displays results/overlay. Record time and peak RAM. | Real CPU inference passed in WSL2 and clean 24.04 VM; metrics/result-restoration details not supplied |
| Owned shutdown | Close after successful launch and after reconnecting: retained desktop-launched SAM stops, port is released, no descendants remain. No process-group cleanup is claimed. | Basic close stops spawned SAM in WSL2; reconnect/descendant/VM checks not reported |
| Existing-server ownership | Start `dnao-sam-server --device cpu --port 8010` manually. Connect explicitly and through local preflight reuse; closing desktop preserves it. Stop it manually afterwards. | Pending |
| Failure paths | Occupied unrelated port blocks launch without killing its listener. Missing/non-executable server, invalid checkpoint/config and startup timeout show useful errors/logs and clean up only launched children. Use a disposable copy for file faults. | Pending |
| Resource separation | Running from paths/CWD with spaces succeeds; installation is not writable by ordinary users; user data does not appear there. | Pending |
| Upgrade/reinstall | With closed processes, install a newer Debian packaging revision; retain data/settings and matching component versions. Reinstall same set and verify opening. | Pending |
| Removal/purge | After closing processes, remove all application packages; launchers/resources disappear. Databases, images, artifacts, logs, settings and explicit projects remain; reinstall can open them. | Pending |
| Ubuntu graphical sessions | Record normal Wayland-session behavior and X11/XWayland fallback on supported targets. Offscreen tests do not establish this. | Pending |
| Native CUDA | On compatible non-WSL GPU/driver: explicit CUDA inference produces masks; CPU remains usable. Record GPU capability, driver, Torch CUDA build and duration. | Unverified; physical native CUDA evidence not supplied |
| WSL2 | Ubuntu 22.04 x86_64 build host supported; build/runtime smoke checks never count as native GUI, installation or CUDA acceptance. | WSL2 build/install/CPU/CUDA/shutdown passed; does not establish non-WSL 22.04 or physical native CUDA |
| Windows | Earlier Windows 11 acceptance remains separate from current ORBA packaging. Windows 10 is not inferred from Windows 11. | Owner reports Windows 11 accepted; Windows 10 pending |

For the optional headless real-server check, use an existing test environment
outside the installed application. Create the JSON fixture from the same prepared
RGB AFM image used for real acceptance; do not change the scientific pipeline:

```bash
python - <<'PY'
import base64, json
from pathlib import Path
from PIL import Image
with Image.open('/absolute/path/to/prepared-afm.png') as source:
    image = source.convert('RGB')
    payload = {'width': image.width, 'height': image.height, 'mode': 'RGB',
               'rgb_base64': base64.b64encode(image.tobytes()).decode(), 'settings': {}}
Path('/tmp/dnao-afm-request.json').write_text(json.dumps(payload))
PY
DNAO_LINUX_SAM_EXECUTABLE=/opt/dnao-analysis/server/dnao-sam-server \
DNAO_LINUX_SAM_REQUEST=/tmp/dnao-afm-request.json DNAO_LINUX_SAM_DEVICE=cpu \
  python -m pytest -q tests/packaging/test_linux_bundles.py
```

Repeat with `DNAO_LINUX_SAM_DEVICE=cuda` only on compatible native Linux hardware.
Retain resulting logs. Readiness and HTTP success without actual candidate masks
are not real-inference acceptance. Record blockers rather than marking skipped
or unavailable hardware checks passed.
