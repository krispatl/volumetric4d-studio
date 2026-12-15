param(
    [string]$CondaExe = ''
)

$ErrorActionPreference = 'Stop'
$backendRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$toolkitPrefix = Join-Path $backendRoot '.cuda-toolkit'
$packageCache = Join-Path $backendRoot '.conda-pkgs'
$nvcc = Join-Path $toolkitPrefix 'Library\bin\nvcc.exe'

if ([string]::IsNullOrWhiteSpace($CondaExe)) {
    $condaCommand = Get-Command conda.exe -ErrorAction SilentlyContinue
    if ($null -ne $condaCommand) {
        $CondaExe = $condaCommand.Source
    } else {
        $CondaExe = Join-Path $env:USERPROFILE 'miniconda3\Scripts\conda.exe'
    }
}

if (Test-Path -LiteralPath $nvcc) {
    & $nvcc --version
    Write-Host "CUDA compiler already present at $nvcc"
    exit 0
}
if (-not (Test-Path -LiteralPath $CondaExe)) {
    throw "Conda executable not found: $CondaExe"
}

# Keep the compiler/cache isolated inside this project. Disabling plugins
# avoids touching the user's global Conda notices/ToS cache, which can also be
# read-only in sandboxed desktop sessions. NVIDIA packages retain their own
# EULA metadata; installing them constitutes use under that license.
$env:CONDA_NO_PLUGINS = 'true'
$env:CONDA_SOLVER = 'classic'
$env:CONDA_NUMBER_CHANNEL_NOTICES = '0'
$env:CONDA_PKGS_DIRS = $packageCache

& $CondaExe create `
    --prefix $toolkitPrefix `
    --override-channels `
    -c nvidia `
    -c defaults `
    'cuda-nvcc=12.8.93' `
    -y
if ($LASTEXITCODE -ne 0) {
    throw "CUDA 12.8 toolchain installation failed with exit code $LASTEXITCODE"
}

& $nvcc --version
Write-Host 'Next: .venv\Scripts\python.exe tools\gsplat_smoke.py'
