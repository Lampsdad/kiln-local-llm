@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0..\.."

echo ============================================================
echo  Local Model Runtime - Windows Install
echo ============================================================
echo.

:: ------------------------------------------------------------
::  llama.cpp binaries
::
::  update.bat installs them: the newest build for the driver's CUDA
::  version, checked to run before it counts. It says why it failed. Its
::  pauses are for a double-click, so they read an empty stdin here.
:: ------------------------------------------------------------
set "FAILED="
set "WHOLE="
:: The CUDA build needs its runtime too. One for another kind of GPU, put
:: there by hand, is kept as well.
if exist "llama-bin\ggml-cuda.dll" if exist "llama-bin\cudart64_*.dll" set "WHOLE=1"
for %%B in (vulkan hip sycl) do if exist "llama-bin\ggml-%%B.dll" set "WHOLE=1"
if not exist "llama-bin\llama-server.exe" goto :llama
if not defined WHOLE goto :llama
llama-bin\llama-server.exe --version >nul 2>&1
if errorlevel 1 goto :llama
echo [OK] llama-bin\ already populated, skipping download.
llama-bin\llama-server.exe --help 2>&1 | findstr /C:"draft-mtp" >nul
if errorlevel 1 (
    echo.
    echo [WARN] This build predates MTP speculative decoding
    echo        ^(merged in b9180, 2026-05-16^). Qwen3.8-27B will
    echo        run but you lose a large generation speedup.
    echo        Run: kiln update
)
goto :cloudflared
:llama
call "%~dp0update.bat" <nul
if errorlevel 1 set "FAILED=llama.cpp"

:: ------------------------------------------------------------
::  cloudflared, under a name of its own until all of it is there
:: ------------------------------------------------------------
:cloudflared
set "CF_DIR=C:\Program Files (x86)\cloudflared"
set "CF_EXE=%CF_DIR%\cloudflared.exe"
:: One on PATH will do, as from winget. start.bat looks there too.
if not exist "%CF_EXE%" for %%I in (cloudflared.exe) do if not "%%~$PATH:I"=="" set "CF_EXE=%%~$PATH:I"

if exist "%CF_EXE%" (
    echo [OK] cloudflared already installed.
) else (
    echo [*] Downloading cloudflared...
    mkdir "%CF_DIR%" 2>nul
    set "KILN_PS_FILE=%CF_EXE%"
    powershell -NoProfile -Command ^
        "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; $new = $env:KILN_PS_FILE + '.new';" ^
        "try { Invoke-WebRequest 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe' -OutFile $new -UseBasicParsing;" ^
        "Move-Item -LiteralPath $new -Destination $env:KILN_PS_FILE -Force; Write-Host 'cloudflared installed.' }" ^
        "catch { Write-Host $_.Exception.Message; Remove-Item -LiteralPath $new -ErrorAction SilentlyContinue; exit 1 }"

    if errorlevel 1 (
        echo ERROR: Failed to download cloudflared.
        echo Download from: https://github.com/cloudflare/cloudflared/releases/latest
        rem !CF_EXE!, not %CF_EXE%: the path holds "(x86)", and a ) that
        rem is expanded before the block is parsed closes the block.
        echo Place cloudflared.exe at: !CF_EXE!
        echo Only an Administrator prompt can write to that folder. Run kiln
        echo setup from one, or put cloudflared.exe in a folder on your PATH.
        if defined FAILED (set "FAILED=!FAILED! and cloudflared") else set "FAILED=cloudflared"
    )
)

:: ------------------------------------------------------------
::  models dir
:: ------------------------------------------------------------
if not exist "models\" mkdir models
echo [OK] models\ directory ready.

:: ------------------------------------------------------------
::  kiln on PATH
::  A kiln.cmd shim in the user's .local\bin, the folder the macOS
::  and Linux installers link kiln into, and that folder on the user
::  PATH. Not fatal: kiln still runs from this folder without it.
:: ------------------------------------------------------------
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kiln_path.ps1"
if errorlevel 1 echo [WARN] kiln is not on PATH. kiln path tries again.

:: ------------------------------------------------------------
::  GPU check
:: ------------------------------------------------------------
echo.
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>nul
if errorlevel 1 echo [WARN] nvidia-smi not found -- is the NVIDIA driver installed?

if defined FAILED (
    echo.
    echo ERROR: %FAILED% could not be installed; see above. Everything else
    echo is in place. Run kiln setup again to try once more.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Setup complete. Next steps:
echo    kiln update      -- upgrade llama.cpp if MTP is unavailable
echo    kiln get both    -- stock and abliterated weights
echo    kiln start       -- pick one and serve it
echo.
echo  Or just run  kiln  to open the TUI. kiln status prints the board.
echo ============================================================
echo.
pause
:: Not what nvidia-smi said above: no NVIDIA card is no failed setup.
exit /b 0
