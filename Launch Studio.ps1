param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$studioRoot = $PSScriptRoot
$backendRoot = Join-Path $studioRoot 'backend'
$frontendRoot = Join-Path $studioRoot 'frontend'
$runtimeRoot = Join-Path $backendRoot '.runtime'
New-Item -ItemType Directory -Path $runtimeRoot -Force | Out-Null

function Test-StudioBackend {
    try { return (Invoke-RestMethod 'http://127.0.0.1:8000/health' -TimeoutSec 2).app -eq 'volumetric4d-studio' }
    catch { return $false }
}
function Assert-PortFree([int]$Port) {
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
        throw "Port $Port belongs to another process. Close it explicitly; Studio will not stop another app."
    }
}
if (-not (Test-StudioBackend)) {
    Assert-PortFree 8000
    $pythonPath = Join-Path $backendRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Backend environment missing. Follow README setup first.' }
    Start-Process -FilePath $pythonPath -ArgumentList '-m uvicorn app.main:app --host 127.0.0.1 --port 8000' -WorkingDirectory $backendRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $runtimeRoot 'backend.out.log') -RedirectStandardError (Join-Path $runtimeRoot 'backend.err.log') | Out-Null
    $deadline = (Get-Date).AddSeconds(30)
    while (-not (Test-StudioBackend)) {
        if ((Get-Date) -gt $deadline) { throw "Backend did not become healthy. See $runtimeRoot\backend.err.log" }
        Start-Sleep -Milliseconds 500
    }
}
$frontendReady = $false
try { $frontendReady = (Invoke-WebRequest 'http://127.0.0.1:5173/' -UseBasicParsing -TimeoutSec 2).Content -match 'Volumetric4D Studio' } catch { }
if (-not $frontendReady) {
    Assert-PortFree 5173
    $vitePath = Join-Path $frontendRoot 'node_modules\vite\bin\vite.js'
    if (-not (Test-Path -LiteralPath $vitePath)) { throw 'Frontend dependencies missing. Run npm install in frontend first.' }
    $nodePath = (Get-Command node.exe -ErrorAction Stop).Source
    Start-Process -FilePath $nodePath -ArgumentList @(('"' + $vitePath + '"'), '--host', '127.0.0.1', '--port', '5173', '--strictPort') -WorkingDirectory $frontendRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $runtimeRoot 'frontend.out.log') -RedirectStandardError (Join-Path $runtimeRoot 'frontend.err.log') | Out-Null
    $deadline = (Get-Date).AddSeconds(20)
    do {
        try { $frontendReady = (Invoke-WebRequest 'http://127.0.0.1:5173/' -UseBasicParsing -TimeoutSec 2).Content -match 'Volumetric4D Studio' } catch { }
        if ((Get-Date) -gt $deadline) { throw "Frontend did not become ready. See $runtimeRoot\frontend.err.log" }
        if (-not $frontendReady) { Start-Sleep -Milliseconds 500 }
    } while (-not $frontendReady)
}
Write-Host 'Volumetric4D Studio is ready: http://127.0.0.1:5173/'
if (-not $NoBrowser) { Start-Process 'http://127.0.0.1:5173/' }
