[CmdletBinding()]
param([string] $BuildDir = (Join-Path $PSScriptRoot '..\build\windows'))

$ErrorActionPreference = 'Stop'
$BuildDir = [IO.Path]::GetFullPath($BuildDir)
$stage = Join-Path $BuildDir 'package'
$wixBin = if ($env:WIX) { Join-Path $env:WIX 'bin' } else { Split-Path (Get-Command candle.exe).Source }

cmake -S $PSScriptRoot -B $BuildDir -G "Visual Studio 17 2022" -A x64
if ($LASTEXITCODE) { throw "CMake configure failed ($LASTEXITCODE)" }
cmake --build $BuildDir --config Release --parallel
if ($LASTEXITCODE) { throw "CMake build failed ($LASTEXITCODE)" }
cmake --install $BuildDir --config Release --prefix $stage
if ($LASTEXITCODE) { throw "CMake install failed ($LASTEXITCODE)" }

$object = Join-Path $BuildDir 'installer.wixobj'
$package = Join-Path $BuildDir 'Pixelarter-Windows-x64.msi'
& (Join-Path $wixBin 'candle.exe') -nologo -arch x64 "-dStage=$stage" -out $object (Join-Path $PSScriptRoot 'installer.wxs')
if ($LASTEXITCODE) { throw "WiX compile failed ($LASTEXITCODE)" }
& (Join-Path $wixBin 'light.exe') -nologo -out $package $object
if ($LASTEXITCODE) { throw "WiX link failed ($LASTEXITCODE)" }
Write-Host "Installer: $package"
