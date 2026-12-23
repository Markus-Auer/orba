#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$IsccPath,
    [string]$DesktopBundle,
    [string]$SamBundle,
    [string]$DesktopBuildInfo,
    [string]$SamBuildInfo,
    [string]$SamBundleAudit
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') {
    throw 'Run this script in native Windows PowerShell 5.1 or PowerShell 7.'
}
$repositoryRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$pythonExecutable = (Get-Command python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source

function Resolve-InstallerInput([string]$Value, [string]$DefaultRelativePath) {
    if (-not $Value) { $Value = Join-Path $repositoryRoot $DefaultRelativePath }
    # Resolve explicit relative inputs against the caller's CWD.
    return (Resolve-Path -LiteralPath $Value -ErrorAction Stop).Path
}

$desktopPath = Resolve-InstallerInput $DesktopBundle 'dist\DNAO-Analysis'
$samPath = Resolve-InstallerInput $SamBundle 'dist\DNAO-SAM-Server'
$desktopInfoPath = Resolve-InstallerInput $DesktopBuildInfo 'build\pyinstaller\windows\release\build-info.json'
$samInfoPath = Resolve-InstallerInput $SamBuildInfo 'build\pyinstaller\windows\sam-server\build-info.json'
$samAuditPath = Resolve-InstallerInput $SamBundleAudit 'build\pyinstaller\windows\sam-server\bundle-audit.json'

if ($IsccPath) {
    $compilerPath = (Resolve-Path -LiteralPath $IsccPath -ErrorAction Stop).Path
}
else {
    # Prefer an explicit PATH selection. Otherwise choose the highest installed
    # compiler version in the conventional native Windows installation locations.
    $compilerCommand = Get-Command ISCC.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($compilerCommand) { $compilerPath = $compilerCommand.Source }
    else {
        $candidates = @()
        foreach ($programRoot in @($env:ProgramFiles, ${env:ProgramFiles(x86)}, (Join-Path $env:LOCALAPPDATA 'Programs'))) {
            if ($programRoot) {
                foreach ($major in @(6, 7)) {
                    $candidate = Join-Path $programRoot "Inno Setup $major\ISCC.exe"
                    if (Test-Path -LiteralPath $candidate -PathType Leaf) { $candidates += Get-Item -LiteralPath $candidate }
                }
            }
        }
        $selected = $candidates | Sort-Object -Property { $_.VersionInfo.FileMajorPart }, { $_.VersionInfo.FileMinorPart }, { $_.VersionInfo.FileBuildPart } -Descending | Select-Object -First 1
        if (-not $selected) {
            throw 'Inno Setup compiler not found. Prepare a stable native compiler, then supply -IsccPath with its ISCC.exe path.'
        }
        $compilerPath = $selected.FullName
    }
}

# Modern compilers are identified by ISCC --version in the helper. Windows
# FileVersion can be 0.0.0.0; pass it only as a legacy Inno Setup 6 fallback.
$compilerVersionInfo = (Get-Item -LiteralPath $compilerPath).VersionInfo
$compilerFileVersion = '{0}.{1}.{2}.{3}' -f $compilerVersionInfo.FileMajorPart, $compilerVersionInfo.FileMinorPart, $compilerVersionInfo.FileBuildPart, $compilerVersionInfo.FilePrivatePart
$arguments = @(
    (Join-Path $PSScriptRoot 'installer_build.py'),
    '--root', $repositoryRoot,
    '--desktop', $desktopPath,
    '--server', $samPath,
    '--desktop-info', $desktopInfoPath,
    '--server-info', $samInfoPath,
    '--server-audit', $samAuditPath,
    '--iscc', $compilerPath,
    '--compiler-version', $compilerFileVersion
)
Push-Location -LiteralPath $repositoryRoot
try {
    & $pythonExecutable @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Installer build failed (exit $LASTEXITCODE). Prior published installer output was not replaced by an incomplete build."
    }
}
finally {
    Pop-Location
}
