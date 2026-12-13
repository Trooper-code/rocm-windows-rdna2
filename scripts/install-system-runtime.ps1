<#
.SYNOPSIS
  Copies the ROCm runtime out of a Python environment into a system-wide folder
  and adds it to your user PATH, so native Windows apps (like llama.cpp) can use ROCm.

.DESCRIPTION
  The ROCm nightly Python packages contain a complete user-mode runtime. This script
  copies two folders out of the environment's site-packages:
    _rocm_sdk_core                      (about 1.8 GB)
    _rocm_sdk_libraries_gfx103X_dgpu    (about 787 MB)
  into <Destination>\bin and <Destination>\libraries\bin, then sets these USER
  environment variables: ROCM_PATH, HIP_PATH, and adds both bin folders to PATH.

  Your old user PATH is saved to <Destination>\user-path-backup.txt first.
  To undo everything, run uninstall-system-runtime.ps1.

.PARAMETER SitePackages
  Full path to the site-packages folder of the ROCm Python environment, for example:
  C:\path\to\RCOm-windows-gfx1030\.venv-nightly\Lib\site-packages

.PARAMETER Destination
  Where to put the runtime. Default: C:\ROCm\7.12

.EXAMPLE
  .\install-system-runtime.ps1 -SitePackages "C:\test\RCOm-windows-gfx1030\.venv-nightly\Lib\site-packages"
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$SitePackages,

    [string]$Destination = "C:\ROCm\7.12"
)

$ErrorActionPreference = "Stop"

$coreBin = Join-Path $SitePackages "_rocm_sdk_core\bin"
$libsBin = Join-Path $SitePackages "_rocm_sdk_libraries_gfx103X_dgpu\bin"

if (-not (Test-Path $coreBin) -or -not (Test-Path $libsBin)) {
    Write-Host ""
    Write-Host "Could not find the ROCm files in:" -ForegroundColor Red
    Write-Host "  $SitePackages"
    Write-Host ""
    Write-Host "Check that:"
    Write-Host "  1. The path ends with ...\.venv-nightly\Lib\site-packages"
    Write-Host "  2. You finished setup-nightly.bat (Part 1 of docs\SETUP.md)"
    Write-Host "  3. You are using the gfx103X nightly environment"
    exit 1
}

Write-Host "Copying ROCm runtime to $Destination (about 2.6 GB, this can take a minute)..."
New-Item -ItemType Directory -Force -Path "$Destination\bin", "$Destination\libraries\bin" | Out-Null
Copy-Item -Path "$coreBin\*" -Destination "$Destination\bin" -Recurse -Force
Copy-Item -Path "$libsBin\*" -Destination "$Destination\libraries\bin" -Recurse -Force

# Back up the current user PATH before changing it.
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$backup = Join-Path $Destination "user-path-backup.txt"
Set-Content -Path $backup -Value $userPath
Write-Host "Saved your old user PATH to $backup"

[Environment]::SetEnvironmentVariable("ROCM_PATH", $Destination, "User")
[Environment]::SetEnvironmentVariable("HIP_PATH", $Destination, "User")

$parts = @()
if ($userPath) { $parts = @($userPath -split ';' | Where-Object { $_ }) }
foreach ($p in @("$Destination\libraries\bin", "$Destination\bin")) {
    if ($parts -notcontains $p) { $parts = @($p) + $parts }
}
[Environment]::SetEnvironmentVariable("Path", ($parts -join ';'), "User")

Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host "Open a NEW terminal window, then run:  hipInfo.exe"
Write-Host "You should see your Radeon card listed (for example gfx1030)."
