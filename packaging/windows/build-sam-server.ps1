#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$ModelCheckpoint,
    [string]$ModelConfig
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ($env:OS -ne 'Windows_NT') {
    throw 'Run this script in native Windows PowerShell with native Windows Python.'
}
if ([bool]$ModelCheckpoint -ne [bool]$ModelConfig) {
    throw 'Supply both -ModelCheckpoint and -ModelConfig, or neither.'
}

$repositoryRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$pythonExecutable = (Get-Command python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$helperPath = Join-Path $PSScriptRoot 'sam_server_build.py'
$workPath = Join-Path $repositoryRoot 'build\pyinstaller\windows\sam-server'
$distPath = Join-Path $repositoryRoot 'dist'
$bundlePath = Join-Path $distPath 'DNAO-SAM-Server'
$executablePath = Join-Path $bundlePath 'dnao-sam-server.exe'
$buildInfoPath = Join-Path $workPath 'build-info.json'
$requirementsPath = Join-Path $workPath 'requirements-build.txt'
$preflightArguments = @($helperPath, 'preflight', $repositoryRoot)
if ($ModelCheckpoint) {
    # Resolve relative user input against the caller's CWD, before Push-Location.
    $checkpointPath = (Resolve-Path -LiteralPath $ModelCheckpoint).Path
    $preflightArguments += @('--checkpoint', $checkpointPath, '--config', $ModelConfig)
}

Push-Location -LiteralPath $repositoryRoot
try {
    $buildInfo = @(& $pythonExecutable @preflightArguments)
    if ($LASTEXITCODE -ne 0) {
        throw "SAM build preflight failed (exit $LASTEXITCODE). No build output was cleaned."
    }
    $record = ($buildInfo -join [Environment]::NewLine) | ConvertFrom-Json
    & $pythonExecutable -m pip check
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency check failed (exit $LASTEXITCODE). No build output was cleaned."
    }
    $requirements = @(& $pythonExecutable -m pip freeze --all --exclude-editable)
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency snapshot failed (exit $LASTEXITCODE). No build output was cleaned."
    }

    # Never replace desktop variants, ordinary wheel output, or the source model.
    foreach ($outputPath in @($workPath, $bundlePath)) {
        if (Test-Path -LiteralPath $outputPath) {
            Remove-Item -LiteralPath $outputPath -Recurse -Force
        }
    }
    $null = New-Item -ItemType Directory -Path $workPath -Force
    $utf8 = [System.Text.UTF8Encoding]::new($false)
    $transcriptStarted = $false
    try {
        $null = Start-Transcript -LiteralPath (Join-Path $workPath 'build-transcript.txt')
        $transcriptStarted = $true
        $buildArguments = @(
            '-m', 'PyInstaller', '--clean', '--noconfirm',
            '--workpath', $workPath, '--distpath', $distPath,
            (Join-Path $repositoryRoot 'packaging\pyinstaller\dnao-sam-server.spec')
        )
        & $pythonExecutable @buildArguments
        if ($LASTEXITCODE -ne 0) {
            throw "PyInstaller failed (exit $LASTEXITCODE). Review warnings/xref and the build transcript."
        }
        if (-not (Test-Path -LiteralPath $executablePath -PathType Leaf)) {
            throw "PyInstaller returned success but the executable is missing: $executablePath"
        }

        if ($null -ne $record.model) {
            $modelDirectory = Join-Path $bundlePath 'models'
            $null = New-Item -ItemType Directory -Path $modelDirectory -Force
            $stagedCheckpoint = Join-Path $modelDirectory 'checkpoint.pt'
            Copy-Item -LiteralPath $record.model.source -Destination $stagedCheckpoint
            $copiedHash = (Get-FileHash -LiteralPath $stagedCheckpoint -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($copiedHash -ne $record.model.sha256) {
                throw 'The staged checkpoint differs from the preflight input. Build not accepted.'
            }
            $defaults = [ordered]@{
                checkpoint_path = 'checkpoint.pt'
                model_config = $record.model.model_config
            } | ConvertTo-Json
            [System.IO.File]::WriteAllText((Join-Path $modelDirectory 'defaults.json'), $defaults, $utf8)
        }
        foreach ($license in $record.license_files) {
            $target = Join-Path $bundlePath $license.destination
            $null = New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force
            Copy-Item -LiteralPath $license.source -Destination $target
        }

        # Save the input record now for the auditor, and again in finally on failure.
        [System.IO.File]::WriteAllText($buildInfoPath, ($buildInfo -join [Environment]::NewLine), $utf8)
        $audit = @(& $pythonExecutable $helperPath audit $bundlePath --build-info $buildInfoPath)
        if ($LASTEXITCODE -ne 0) {
            throw "Bundle resource/dependency audit failed (exit $LASTEXITCODE)."
        }
        [System.IO.File]::WriteAllText(
            (Join-Path $workPath 'bundle-audit.json'), ($audit -join [Environment]::NewLine), $utf8
        )
        $auditRecord = ($audit -join [Environment]::NewLine) | ConvertFrom-Json
        & $executablePath --help
        if ($LASTEXITCODE -ne 0) {
            throw "Frozen --help failed (exit $LASTEXITCODE). Review console output and DLL dependencies."
        }
        Write-Host "Server output: $bundlePath"
        Write-Host "Bundle bytes: $($auditRecord.bundle_bytes)"
        Write-Host 'Build checks passed. Native real-model and clean-machine acceptance are still required.'
    }
    finally {
        if ($transcriptStarted) { $null = Stop-Transcript }
        $null = New-Item -ItemType Directory -Path $workPath -Force
        [System.IO.File]::WriteAllText(
            $buildInfoPath, ($buildInfo -join [Environment]::NewLine) + [Environment]::NewLine, $utf8
        )
        [System.IO.File]::WriteAllText(
            $requirementsPath, ($requirements -join [Environment]::NewLine) + [Environment]::NewLine, $utf8
        )
        Write-Host "Build environment: $buildInfoPath"
        Write-Host "Dependency snapshot: $requirementsPath"
    }
}
finally {
    Pop-Location
}
