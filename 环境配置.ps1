param(
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"

$root = $PSScriptRoot
$pythonVersion = "3.12.16"
$pythonDirectory = "python312"
$pythonArchive = "cpython-3.12.16+20261123-x86_64-pc-windows-msvc-install_only.tar.gz"
$pythonUrl = "https://github.com/astral-sh/python-build-standalone/releases/download/20261123/cpython-3.12.16%2B20261123-x86_64-pc-windows-msvc-install_only.tar.gz"
$pythonSha256 = "93584a7bee14bf6b91a03efdbb128419147279a64934fbc95934c9f53e1191e5"
$pythonInnerDirectory = "python"
$packageIndex = "https://pypi.tuna.tsinghua.edu.cn/simple"
$pyDir = Join-Path $root $pythonDirectory
$pyExe = Join-Path $pyDir "python.exe"
$requirements = @'
aliyun-python-sdk-alimt==3.2.0
aliyun-python-sdk-core==2.16.1
cffi==2.1.1
colorama==0.4.6
cryptography==50.0.2
flatbuffers==25.12.19
jaraco.classes==3.4.0
jaraco.context==6.1.2
jaraco.functools==4.6.0
jmespath==1.1.0
keyring==25.7.0
more-itertools==11.2.1
numpy==2.5.5
onnxruntime==1.32.0
opencv-python==5.1.0.95
opencv-python-headless==5.1.0.95
packaging==26.4
pillow==13.0.0
protobuf==7.36.2
pyclipper==1.4.0
pycparser==3.12
PySide6_Addons==6.12.0
PySide6_Essentials==6.12.0
pywin32-ctypes==0.2.3
PyYAML==6.0.4
rapidocr-onnxruntime==1.4.4
shapely==2.2.0
shiboken6==6.12.0
six==1.17.0
tqdm==4.70.1
'@

function Write-Step([string]$text) {
    Write-Host ""
    Write-Host "== $text" -ForegroundColor Cyan
}

function Stop-WithError([string]$text) {
    Write-Host ""
    Write-Host "FAILED: $text" -ForegroundColor Red
    Write-Host "See README.md for the environment repair command." -ForegroundColor Yellow
    exit 1
}

function Get-PythonVersion {
    if (-not (Test-Path -LiteralPath $pyExe)) {
        return $null
    }

    $output = & $pyExe -c "import sys, encodings, pathlib, ssl, sqlite3; print('%d.%d.%d' % sys.version_info[:3])" 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $output) {
        return $null
    }
    return $output.Trim()
}

function Test-RequiredModules {
    param([switch]$Quiet)

    $probe = @'
import PySide6.QtCore, PySide6.QtMultimedia
import numpy, cv2, rapidocr_onnxruntime, PIL, keyring
import aliyunsdkcore, aliyunsdkalimt
'@
    & $pyExe -c $probe 2>$null
    $ok = $LASTEXITCODE -eq 0
    if (-not $ok -and -not $Quiet) {
        Write-Host "One or more application dependencies cannot be imported." -ForegroundColor Yellow
    }
    return $ok
}

function Install-Dependencies([string]$requirementFile, [switch]$Force) {
    $pipArgs = @("install", "-r", $requirementFile)
    if ($Force) {
        $pipArgs += @("--force-reinstall", "--no-cache-dir")
    }

    $mirrorArgs = @($pipArgs)
    if ($packageIndex) {
        $mirrorArgs += @("--index-url", $packageIndex)
    }
    & $pyExe -m pip @mirrorArgs
    if ($LASTEXITCODE -eq 0) {
        return
    }

    Write-Host "Package mirror failed; retrying with the default PyPI index ..." -ForegroundColor Yellow
    & $pyExe -m pip @pipArgs
    if ($LASTEXITCODE -ne 0) {
        Stop-WithError "pip could not install the pinned dependencies."
    }
}

if ($CheckOnly) {
    Write-Step "Environment check"
    $actualVersion = Get-PythonVersion
    if ($actualVersion -ne $pythonVersion) {
        Write-Host "Python runtime missing, broken, or not $pythonVersion." -ForegroundColor Red
        exit 1
    }
    if (-not (Test-RequiredModules)) {
        Write-Host "Run this script without -CheckOnly to repair the environment." -ForegroundColor Yellow
        exit 1
    }

    Write-Host "Python $actualVersion and required modules are ready." -ForegroundColor Green
    if (-not (Test-Path -LiteralPath (Join-Path $root "vendor\ffmpeg\ffmpeg.exe"))) {
        Write-Host "FFmpeg is not bundled. Select an installed ffmpeg.exe in Settings for video export." -ForegroundColor Yellow
    }
    exit 0
}

Write-Step "Portable Python $pythonVersion"
$actualVersion = Get-PythonVersion
$needsPython = $actualVersion -ne $pythonVersion
if ($needsPython) {
    $stamp = Get-Date -Format "yyyyMMddHHmmss"
    if (Test-Path -LiteralPath $pyDir) {
        $backupName = "python_broken_$stamp"
        try {
            Rename-Item -LiteralPath $pyDir -NewName $backupName
            Write-Host "Preserved the unusable runtime as $backupName."
        } catch {
            Stop-WithError "Cannot replace python312. Close the application and try again."
        }
    }

    $archivePath = Join-Path $root "_runtime_download.tar.gz"
    $extractDir = Join-Path $root "_runtime_extract"
    Write-Host "Downloading $pythonArchive ..."
    $oldProgress = $ProgressPreference
    $ProgressPreference = "SilentlyContinue"
    try {
        Invoke-WebRequest -UseBasicParsing -Uri $pythonUrl -OutFile $archivePath
    } catch {
        Stop-WithError "Python download failed: $($_.Exception.Message)"
    } finally {
        $ProgressPreference = $oldProgress
    }

    Write-Host "Verifying SHA-256 ..."
    $archiveHash = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLower()
    if ($archiveHash -ne $pythonSha256) {
        Remove-Item -LiteralPath $archivePath -Force
        Stop-WithError "Python archive SHA-256 does not match the pinned value."
    }

    if (Test-Path -LiteralPath $extractDir) {
        Remove-Item -LiteralPath $extractDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $extractDir -Force | Out-Null
    $tar = Join-Path $env:SystemRoot "System32\tar.exe"
    if (-not (Test-Path -LiteralPath $tar)) {
        Stop-WithError "Windows tar.exe is unavailable; Windows 10 1803 or newer is required."
    }
    & $tar -xzf $archivePath -C $extractDir
    if ($LASTEXITCODE -ne 0) {
        Stop-WithError "Could not extract the Python archive."
    }

    $innerDirectory = Join-Path $extractDir $pythonInnerDirectory
    if (-not (Test-Path -LiteralPath (Join-Path $innerDirectory "python.exe"))) {
        Stop-WithError "The downloaded archive has an unexpected directory layout."
    }
    Move-Item -LiteralPath $innerDirectory -Destination $pyDir
    Remove-Item -LiteralPath $extractDir -Recurse -Force
    Remove-Item -LiteralPath $archivePath -Force
    Write-Host "Python installed." -ForegroundColor Green
} else {
    Write-Host "Python $actualVersion is ready." -ForegroundColor Green
}

Write-Step "Pinned dependencies"
$tempRequirements = Join-Path $env:TEMP "ManualVideoTrans-requirements-$PID.txt"
[System.IO.File]::WriteAllText(
    $tempRequirements,
    $requirements.Trim() + [Environment]::NewLine,
    [System.Text.Encoding]::ASCII
)
try {
    $repairPackages = -not (Test-RequiredModules -Quiet)
    if ($repairPackages) {
        Write-Host "Dependency check found missing modules; reinstalling the pinned set." -ForegroundColor Yellow
    }

    & $pyExe -m pip install --upgrade pip --quiet
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Could not upgrade pip; continuing with the bundled version." -ForegroundColor Yellow
    }
    Install-Dependencies -requirementFile $tempRequirements -Force:$repairPackages
} finally {
    Remove-Item -LiteralPath $tempRequirements -Force -ErrorAction SilentlyContinue
}

Write-Step "Self-check"
if (-not (Test-RequiredModules)) {
    Stop-WithError "Required Python modules are still unavailable after installation."
}

$ui = Join-Path $root "manual_video_trans\ui\main_window.ui"
if (-not (Test-Path -LiteralPath $ui)) {
    Stop-WithError "The main UI form is missing: manual_video_trans\ui\main_window.ui."
}
if (-not (Test-Path -LiteralPath (Join-Path $root "vendor\ffmpeg\ffmpeg.exe"))) {
    Write-Host "FFmpeg is not bundled; configure an installed ffmpeg.exe in Settings to export video." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Environment is ready. Start the application with 启动.bat." -ForegroundColor Green
