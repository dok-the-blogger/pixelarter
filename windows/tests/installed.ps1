[CmdletBinding()]
param(
    [string] $BuildDir = (Join-Path $PSScriptRoot '..\..\build\windows'),
    [string] $PreviousMsi
)

$ErrorActionPreference = 'Stop'
$BuildDir = [IO.Path]::GetFullPath($BuildDir)
$package = Join-Path $BuildDir 'Pixelarter-Windows-x64.msi'
$check = Join-Path $BuildDir 'Release\wic_check.exe'
$fixtures = Join-Path $BuildDir ("fixtures-" + [Guid]::NewGuid().ToString('N'))
python (Join-Path $PSScriptRoot 'fixtures.py') $fixtures
if ($LASTEXITCODE) { throw 'Could not generate reference images' }

function Invoke-Msi([string] $option, [string] $msi, [string] $log) {
    $argsLine = "$option `"$msi`" /qn /norestart /l*v `"$BuildDir\$log`""
    $p = Start-Process msiexec.exe -ArgumentList $argsLine -Wait -PassThru
    if ($p.ExitCode -notin 0, 3010) {
        Get-Content (Join-Path $BuildDir $log) -Tail 80
        throw "msiexec $option returned $($p.ExitCode)"
    }
}

if ($PreviousMsi) {
    Invoke-Msi '/i' (Resolve-Path -LiteralPath $PreviousMsi).Path 'baseline-install.log'
}
Invoke-Msi '/i' $package 'install.log'
try {
    & $check $fixtures
    if ($LASTEXITCODE) { throw 'Installed WIC/Shell check failed' }
    & (Join-Path $PSScriptRoot 'open-viewer.ps1') -Image (Join-Path $fixtures 'shell.pixelart')
} finally {
    Invoke-Msi '/x' $package 'uninstall.log'
}
& $check --removed
if ($LASTEXITCODE) { throw 'Uninstall check failed' }
$provider = 'HKLM:\SOFTWARE\Classes\SystemFileAssociations\.pixelart\ShellEx\{E357FCCD-A995-4576-B01F-234630154E96}'
if ((Get-Item $provider -ErrorAction SilentlyContinue) -and (Get-Item $provider).GetValue('')) {
    throw 'Installed thumbnail association remains after uninstall'
}
