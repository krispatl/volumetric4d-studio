param(
 [ValidateSet('CompileCheck','RenderCheck','BuildAndroid','SourceViewCheck')][string]$Mode='CompileCheck',
 [string]$Unity='C:/Program Files/Unity/Hub/Editor/6000.3.9f1/Editor/Unity.exe',
 [string]$ProjectPath='',
 [switch]$Candidate,
 [switch]$DualCapture,
 [switch]$SharpComparison,
 [string]$CaptureFolder='',
 [string]$OppositeCaptureFolder='',
 [int]$TimeoutMinutes=45,
 [string]$ApkOutput='',
 [string]$AndroidExport='',
 [string]$ImageGate=''
)
$ErrorActionPreference='Stop'
if($SharpComparison -and (!$Candidate -or !$CaptureFolder -or !$OppositeCaptureFolder)){throw 'SHARP comparison requires two explicit staged Lab captures.'}
$env:V4D_SHARP_COMPARISON=if($SharpComparison){'1'}else{'0'}
if($DualCapture -and !$Candidate){throw 'Two-capture mode is restricted to Fidelity Lab; Preview is never replaced.'}
if($CaptureFolder -and (!$Candidate -or $DualCapture)){throw 'A single-capture override is Lab-only and cannot be combined with two-capture mode.'}
if($CaptureFolder -and $CaptureFolder -notmatch '^Assets/SingleCaptures/[a-f0-9]{12}$'){throw 'Use a staged single capture under Assets/SingleCaptures/<session id>.'}
if($CaptureFolder){$env:V4D_SINGLE_CAPTURE_FOLDER=$CaptureFolder}else{Remove-Item Env:V4D_SINGLE_CAPTURE_FOLDER -ErrorAction SilentlyContinue}
if($OppositeCaptureFolder -and (!$CaptureFolder -or !$Candidate -or $DualCapture)){throw 'An explicit pair requires a staged primary capture and Fidelity Lab.'}
if($OppositeCaptureFolder -and ($OppositeCaptureFolder -notmatch '^Assets/SingleCaptures/[a-f0-9]{12}$' -or $OppositeCaptureFolder -eq $CaptureFolder)){throw 'Use a distinct staged opposite capture.'}
if($OppositeCaptureFolder){$env:V4D_OPPOSITE_CAPTURE_FOLDER=$OppositeCaptureFolder}else{Remove-Item Env:V4D_OPPOSITE_CAPTURE_FOLDER -ErrorAction SilentlyContinue}
$validationProject=if($ProjectPath){[IO.Path]::GetFullPath($ProjectPath)}else{Join-Path $PSScriptRoot 'ValidationProject'}
if($Mode -eq 'BuildAndroid') {
 $buildDrive=[System.IO.DriveInfo]::new([System.IO.Path]::GetPathRoot($validationProject))
 $taskMinimum=if($AndroidExport){4GB}else{6GB}
 if($buildDrive.AvailableFreeSpace -lt $taskMinimum){throw "Android build phase requires $($taskMinimum/1GB) GB free. Preserve captures; relocate generated caches before retrying."}
}
if($AndroidExport -and (!$Candidate -or (!$DualCapture -and !$CaptureFolder))){throw 'Export recovery is restricted to explicitly staged Lab captures'}
if($AndroidExport){$env:V4D_ANDROID_EXPORT=[IO.Path]::GetFullPath($AndroidExport)}else{Remove-Item Env:V4D_ANDROID_EXPORT -ErrorAction SilentlyContinue}
$logPath=Join-Path $validationProject "Builds/$Mode.log"
New-Item -ItemType Directory -Force -Path (Join-Path $validationProject 'Builds') | Out-Null
$env:GRADLE_USER_HOME=Join-Path $validationProject '.gradle-cache'
$env:V4D_CANDIDATE_BUILD=if($Candidate){'1'}else{'0'}
$env:V4D_DUAL_CAPTURE=if($DualCapture){'1'}else{'0'}
if($ApkOutput){$env:V4D_APK_OUTPUT=[IO.Path]::GetFullPath($ApkOutput)}else{Remove-Item Env:V4D_APK_OUTPUT -ErrorAction SilentlyContinue}
if($ImageGate){$env:V4D_IMAGE_GATE=[IO.Path]::GetFullPath($ImageGate)}
$graphics=if($Mode -in @('RenderCheck','SourceViewCheck')){'-force-d3d11'}else{'-nographics'}
$target=if($Mode -eq 'BuildAndroid'){'-buildTarget Android'}else{''}
$method=if($Mode -eq 'SourceViewCheck'){'SourceViewCheck.Run'}else{"ValidateCapture.$Mode"}
$arguments="-batchmode -quit $graphics $target -projectPath `"$validationProject`" -executeMethod $method -logFile `"$logPath`""
$validationProcess=Start-Process -FilePath $Unity -ArgumentList $arguments -WindowStyle Hidden -PassThru
# Wait for Unity itself, not a surviving SDK adb daemon in its process tree.
if(!$validationProcess.WaitForExit($TimeoutMinutes*60000)){
 Stop-Process -Id $validationProcess.Id -Force
 throw "Unity $Mode timed out after $TimeoutMinutes minutes; logs retained at $logPath"
}
$validationProcess.Refresh()
if($validationProcess.ExitCode -ne 0){throw "Unity $Mode failed; see $logPath"}
Write-Host "Unity $Mode succeeded. See $logPath"
