$ErrorActionPreference = 'Stop'
$nvcc = (Get-Command nvcc).Source
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vsdir = & $vswhere -products '*' -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -latest -property installationPath
if (-not $vsdir) { throw 'Visual Studio 2022 with the x64 C++ tools is required.' }
$vcvars = Join-Path $vsdir 'VC\Auxiliary\Build\vcvars64.bat'
$bin = New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot 'bin') -Force
Push-Location -LiteralPath $bin.FullName
try {
    # Build in the output directory so NVCC also puts intermediate objects here.
    $command = 'call "{0}" >nul && "{1}" -allow-unsupported-compiler -std=c++17 -O3 -arch=sm_89 -Xptxas=-v --shared "..\conv96.cu" "..\endpoints.cu" "..\luma_io.cu" -o artcnn_sm89.dll 2>&1' -f $vcvars, $nvcc
    & cmd.exe /d /c $command
    if ($LASTEXITCODE -ne 0) { throw "NVCC exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
