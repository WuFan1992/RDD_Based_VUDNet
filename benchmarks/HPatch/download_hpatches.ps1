<#!
Download the HPatches sequence release needed by evaluate_posa_hpatches.py.

Usage:
  powershell -ExecutionPolicy Bypass -File .\benchmarks\HPatch\download_hpatches.ps1 -Destination D:\datasets
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Destination
)

$ErrorActionPreference = 'Stop'
$url = 'https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip'
$destinationPath = [System.IO.Path]::GetFullPath($Destination)
$archive = Join-Path $destinationPath 'hpatches-sequences-release.zip'
$output = Join-Path $destinationPath 'hpatches-sequences-release'

if (Test-Path -LiteralPath $output -PathType Container) {
    Write-Host "Already extracted: $output"
    exit 0
}

New-Item -ItemType Directory -Force -Path $destinationPath | Out-Null
Write-Host "Downloading HPatches sequence release to: $archive"
Invoke-WebRequest -Uri $url -OutFile $archive
Write-Host "Extracting to: $destinationPath"
Expand-Archive -LiteralPath $archive -DestinationPath $destinationPath
Write-Host "Done. Dataset root: $output"
Write-Host 'The evaluator excludes the eight ALIKE/D2-Net high-resolution sequences by default.'
