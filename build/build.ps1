param([string]$Dotnet = "dotnet", [string]$Reference)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
& "$PSScriptRoot\build-cd.ps1" -Dotnet $Dotnet -Reference $Reference
& $python -m PyInstaller "$PSScriptRoot\portable.spec" --distpath "$root\dist" --workpath "$root\.pyi-work"
if ($LASTEXITCODE) { throw "PyInstaller failed." }
& $python "$PSScriptRoot\package.py" "$root\dist\DiscImageRealHolo"
if ($LASTEXITCODE) { throw "Packaging failed." }
