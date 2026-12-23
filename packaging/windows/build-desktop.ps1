#Requires -Version 5.1
[CmdletBinding()]
param(
    [switch]$DebugConsole
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ($env:OS -ne 'Windows_NT') {
    throw 'Run this script in native Windows PowerShell with native Windows Python.'
}

$repositoryRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$pythonExecutable = (Get-Command python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$variant = if ($DebugConsole) { 'debug' } else { 'release' }
$bundleName = if ($DebugConsole) { 'DNAO-Analysis-debug' } else { 'DNAO-Analysis' }
$workPath = Join-Path $repositoryRoot "build\pyinstaller\windows\$variant"
$distPath = Join-Path $repositoryRoot 'dist'
$bundlePath = Join-Path $distPath $bundleName
$executablePath = Join-Path $bundlePath 'DNAO-Analysis.exe'
$buildInfoPath = Join-Path $workPath 'build-info.json'
$requirementsPath = Join-Path $workPath 'requirements-build.txt'

# Feed Python through stdin to avoid native argument-quoting differences between
# Windows PowerShell 5.1 and PowerShell 7. Nothing is installed by this script.
$preflightCode = @'
import importlib.util
import json
import platform
import struct
import sys
from pathlib import Path

if (sys.platform != 'win32' or sys.implementation.name != 'cpython'
        or sys.version_info[:2] != (3, 11)
        or struct.calcsize('P') != 8
        or platform.machine().lower() not in ('amd64', 'x86_64')):
    raise SystemExit('Required: native Windows x64 CPython 3.11 in the active environment.')

import tomllib
from importlib import metadata
from packaging.requirements import Requirement

root = Path(sys.argv[1]).resolve()
project = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))['project']
tools = {}
for extra in ('desktop', 'packaging'):
    for declaration in project['optional-dependencies'][extra]:
        requirement = Requirement(declaration)
        version = metadata.version(requirement.name)
        if not requirement.specifier.contains(version, prereleases=True):
            raise SystemExit(f'{requirement.name}=={version} does not satisfy {declaration}.')
        if extra == 'packaging':
            tools[requirement.name] = version

package = importlib.util.find_spec('orba')
expected = root / 'src' / 'orba' / '__init__.py'
if package is None or package.origin is None or Path(package.origin).resolve() != expected:
    raise SystemExit('Install this checkout with python -m pip install -e ".[desktop,test,packaging]".')
project_version = metadata.version(project['name'])
if project_version != project['version']:
    raise SystemExit('Installed project metadata is stale; reinstall this checkout.')

sys.path.insert(0, str(root / 'packaging'))
from orba_license_notices import collect_license_files

license_files = collect_license_files(
    root, project['dependencies'] + project['optional-dependencies']['desktop']
    + project['optional-dependencies']['packaging'],
    python_license=Path(sys.base_prefix) / 'LICENSE.txt', desktop=True,
)

print(json.dumps({
    'python_version': sys.version,
    'python_executable': sys.executable,
    'implementation': sys.implementation.name,
    'platform': sys.platform,
    'windows_version': platform.version(),
    'architecture': platform.machine(),
    'project_version': project_version,
    'packaging_tools': tools,
    'variant': sys.argv[2],
    'license_files': license_files,
}, indent=2))
'@

Push-Location -LiteralPath $repositoryRoot
try {
    $buildInfo = @($preflightCode | & $pythonExecutable - $repositoryRoot $variant)
    if ($LASTEXITCODE -ne 0) {
        throw "Python build preflight failed (exit $LASTEXITCODE). No build output was cleaned."
    }
    # Validate the record before changing any output directories.
    $record = ($buildInfo -join [Environment]::NewLine) | ConvertFrom-Json

    & $pythonExecutable -m pip check
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency check failed (exit $LASTEXITCODE). No build output was cleaned."
    }
    $requirements = @(& $pythonExecutable -m pip freeze --all --exclude-editable)
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency snapshot failed (exit $LASTEXITCODE). No build output was cleaned."
    }

    # Preserve ordinary wheel builds and the other desktop build variant.
    foreach ($outputPath in @($workPath, $bundlePath)) {
        if (Test-Path -LiteralPath $outputPath) {
            Remove-Item -LiteralPath $outputPath -Recurse -Force
        }
    }
    $null = New-Item -ItemType Directory -Path $workPath -Force

    $buildArguments = @(
        '-m', 'PyInstaller',
        '--clean', '--noconfirm',
        '--workpath', $workPath,
        '--distpath', $distPath,
        (Join-Path $repositoryRoot 'packaging\pyinstaller\dnao-desktop.spec')
    )
    if ($DebugConsole) {
        $buildArguments += @('--', '--debug-console')
    }

    try {
        & $pythonExecutable @buildArguments
        if ($LASTEXITCODE -ne 0) {
            throw "PyInstaller failed (exit $LASTEXITCODE). Review its warnings and use -DebugConsole."
        }
        foreach ($license in $record.license_files) {
            $target = Join-Path $bundlePath $license.destination
            $null = New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force
            Copy-Item -LiteralPath $license.source -Destination $target
        }
    }
    finally {
        # --clean may remove work files; write records afterwards, also on failure.
        $null = New-Item -ItemType Directory -Path $workPath -Force
        $utf8 = [System.Text.UTF8Encoding]::new($false)
        [System.IO.File]::WriteAllText(
            $buildInfoPath, ($buildInfo -join [Environment]::NewLine) + [Environment]::NewLine, $utf8
        )
        [System.IO.File]::WriteAllText(
            $requirementsPath, ($requirements -join [Environment]::NewLine) + [Environment]::NewLine, $utf8
        )
        Write-Host "Build environment: $buildInfoPath"
        Write-Host "Dependency snapshot: $requirementsPath"
    }

    if (-not (Test-Path -LiteralPath $executablePath -PathType Leaf)) {
        throw "PyInstaller returned success but the expected executable is missing: $executablePath"
    }
    Write-Host "Desktop output: $bundlePath"
    Write-Host "Executable: $executablePath"
}
finally {
    Pop-Location
}
