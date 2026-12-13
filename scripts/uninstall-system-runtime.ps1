<#
.SYNOPSIS
  Undoes install-system-runtime.ps1: removes the ROCm folders from your user PATH
  and clears ROCM_PATH / HIP_PATH if they point at the install folder.

.DESCRIPTION
  By default this only edits your user environment variables and leaves the files in place.
  Add -RemoveFiles to also delete the install folder.

  NOTE: written after the install script and not yet tested on a real machine.
  Read it before running it, and check docs\TEST-REPORTS.md for results.

.PARAMETER Destination
  The folder the runtime was installed to. Default: C:\ROCm\7.12

.PARAMETER RemoveFiles
  Also delete the Destination folder.

.EXAMPLE
  .\uninstall-system-runtime.ps1
  .\uninstall-system-runtime.ps1 -RemoveFiles
#>
param(
    [string]$Destination = "C:\ROCm\7.12",
    [switch]$RemoveFiles
)

$ErrorActionPreference = "Stop"

$remove = @("$Destination\bin", "$Destination\libraries\bin")

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath) {
    $kept = @($userPath -split ';' | Where-Object { $_ -and ($remove -notcontains $_) })
    [Environment]::SetEnvironmentVariable("Path", ($kept -join ';'), "User")
    Write-Host "Removed the ROCm folders from your user PATH."
}

foreach ($name in @("ROCM_PATH", "HIP_PATH")) {
    $value = [Environment]::GetEnvironmentVariable($name, "User")
    if ($value -eq $Destination) {
        [Environment]::SetEnvironmentVariable($name, $null, "User")
        Write-Host "Cleared $name."
    } elseif ($value) {
        Write-Host "Left $name alone because it points somewhere else: $value"
    }
}

if ($RemoveFiles) {
    if (Test-Path $Destination) {
        Remove-Item -Path $Destination -Recurse -Force
        Write-Host "Deleted $Destination."
    }
} else {
    Write-Host "Files in $Destination were left in place. Add -RemoveFiles to delete them."
}

Write-Host ""
Write-Host "Done. Open a NEW terminal window for the changes to take effect." -ForegroundColor Green
