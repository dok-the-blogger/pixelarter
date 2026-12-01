[CmdletBinding()]
param([Parameter(Mandatory)][string] $Image)

$ErrorActionPreference = 'Stop'
$dll = Join-Path $env:ProgramFiles 'Windows Photo Viewer\PhotoViewer.dll'
if (!(Test-Path -LiteralPath $dll -PathType Leaf)) {
    Write-Host 'Classic Windows Photo Viewer is absent on this image; opening its window was not exercised.'
    return
}

$classes = 'Registry::HKEY_CLASSES_ROOT'
$progId = (Get-Item -LiteralPath "$classes\.pixelart").GetValue('')
if ($progId -ne 'Pixelarter.Image') { throw "Unexpected .pixelart association: $progId" }
$registered = (Get-Item -LiteralPath "$classes\$progId\shell\open\command").GetValue('')
$expected = '"{0}\rundll32.exe" "{1}",ImageView_Fullscreen %1' -f [Environment]::SystemDirectory, $dll
if ($registered -ne $expected) { throw "Unexpected Photo Viewer open command: $registered" }

# A unique title distinguishes this file from an already-open viewer or an Open With dialog.
$name = 'Pixelarter test ' + [char]0x0416 + ' ' + [Guid]::NewGuid().ToString('N')
$sample = Join-Path (Split-Path $Image) ($name + '.pixelart')
Copy-Item -LiteralPath $Image -Destination $sample
$launch = New-Object System.Diagnostics.ProcessStartInfo
$launch.FileName = $sample
$launch.Verb = 'open'
$launch.UseShellExecute = $true
$process = [Diagnostics.Process]::Start($launch)
if ($process) { $process.Dispose() }

$deadline = [datetime]::UtcNow.AddSeconds(20)
do {
    $viewer = Get-Process -Name rundll32,dllhost -ErrorAction SilentlyContinue |
        Where-Object { $_.MainWindowHandle -ne 0 -and $_.MainWindowTitle.Contains($name) } |
        Select-Object -First 1
    if ($viewer) {
        Write-Host "Shell open displayed the image: $($viewer.MainWindowTitle)"
        [void]$viewer.CloseMainWindow()
        return
    }
    Start-Sleep -Milliseconds 250
} while ([datetime]::UtcNow -lt $deadline)
throw 'The registered open verb did not produce a Windows Photo Viewer window for the test file.'
