@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0..\.."

:: ============================================================
::  Update llama.cpp binaries to the latest GitHub release.
::
::  Qwen3.8-27B needs a build with MTP speculative decoding,
::  which merged in b9180 (2026-05-16, PR #22673). Builds older
::  than that will load the model but silently lose the ~1.5-2x
::  MTP speedup -- `--spec-type draft-mtp` is rejected outright.
::
::  Gemma 4 needs b11059 or newer for its draft head, vision and
::  tool-call fixes.
::
::  Target: the newest win-cuda-*-x64 build the release ships whose
::  CUDA major version the driver speaks (13.5 as of b12600; the RTX
::  5090 / Blackwell needs 12.8+), with the cudart zip of the SAME
::  CUDA version. The minor version moves: pinning 13.3 broke this
::  script the day llama.cpp went to 13.4.
::
::  The build it replaces is kept by its number, in llama-bin-bNNNNN\,
::  as on Linux and macOS.
:: ============================================================

echo ============================================================
echo  Update llama.cpp binaries
echo ============================================================
echo.

:: ---- current version ----
:: Cleared first: a CURRENT left in the environment would be compared
:: with the latest build below.
set "CURRENT="
if exist "llama-bin\llama-server.exe" (
    rem The "version:" line is the one we want. /C:"build" also matches
    rem "built with Clang ..." and yields "with".
    rem Take everything AFTER "version:" rather than a fixed token: the
    rem format changed from "version: 8679 (94ca829b6)" to
    rem "version: 0.4.0-dev (build 10901, commit 28ff09582)", so tokens=2
    rem now reports "0.4.0-dev" instead of a build number.
    for /f "tokens=1,* delims= " %%V in ('llama-bin\llama-server.exe --version 2^>^&1 ^| findstr /C:"version:"') do set CURRENT=%%W
    echo  Installed build : !CURRENT!
) else (
    echo  Installed build : none
)

:: ---- latest build tag ----
:: NOT /releases/latest. Since 2026-09 that resolves to the v0.N.N
:: stable line, which ships no win-cuda-13.3-x64 asset, so the
:: download 404s. The nightly builds are still tagged bNNNN, and the
:: list endpoint returns them newest-first.
::
:: Three landmines here, all silent:
::  - a BARE | works inside a for /f backquote; escaping it as ^| passes
::    the caret through to PowerShell and the call dies.
::  - Select-Object -First 1 is dropped on this path -- every tag comes
::    back regardless. So take the first line in batch with
::    'if not defined TAG' instead of trying to limit it in PowerShell.
::  - Windows PowerShell 5.1 sends Invoke-RestMethod's JSON array down
::    the pipe as ONE object, so a Where-Object right after it keeps
::    every tag, v0.N.N included. The parentheses unroll it first.
:: Keep the for /f on ONE line and outside any if-block.
echo  Querying GitHub for the latest build...
set "TAG="
for /f "usebackq delims=" %%T in (`powershell -NoProfile -Command "((Invoke-RestMethod 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30') | Where-Object { $_.tag_name -like 'b*' }).tag_name"`) do if not defined TAG set "TAG=%%T"

if "%TAG%"=="" (
    echo  ERROR: could not reach the GitHub API.
    pause & exit /b 1
)
echo  Latest build    : %TAG%
echo.

:: ---- the driver's CUDA major version ----
:: A CUDA build runs on any driver of its own major version (CUDA
:: minor version compatibility: b12600's 13.5 build ran on a driver
:: reporting 13.4, 2026-11-21). By NVIDIA's rules a 13.x build cannot
:: start on a 12.x driver (not tested here). nvidia-smi prints "CUDA Version: 13.4", or "CUDA UMD
:: Version: 13.4" from 615.65 on. When it cannot be read, every build
:: counts, as before.
set "KILN_CUDA_MAJOR="
for /f "usebackq delims=" %%M in (`powershell -NoProfile -Command "try { $t = (nvidia-smi) -join ' ' } catch { $t = '' }; if ($t -match 'CUDA (UMD )?Version: *([0-9]+)\.') { $Matches[2] }"`) do set "KILN_CUDA_MAJOR=%%M"
if defined KILN_CUDA_MAJOR echo  Driver CUDA     : %KILN_CUDA_MAJOR%.x

:: ---- which build of it ----
:: Each line PowerShell prints is "<sort key> <llama zip> <cudart
:: zip>", best CUDA version first; the first line wins. Only builds
:: whose matching cudart zip is in the same release count -- a
:: llama-server without its own CUDA runtime loads and then cannot
:: see the GPU. The parentheses keep the second set inside the if:
:: `if COND set A & set B` would run set B for every line.
set "ZIP="
set "CUDART="
for /f "usebackq tokens=2,3" %%A in (`powershell -NoProfile -Command "$r = Invoke-RestMethod 'https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/%TAG%'; $n = @($r.assets | ForEach-Object { $_.name }); $n | Where-Object { $_ -match '^llama-b[0-9]+-bin-win-cuda-[0-9]+\.[0-9]+-x64\.zip$' } | Where-Object { -not $env:KILN_CUDA_MAJOR -or [int]($_ -replace '^.*-cuda-([0-9]+)\..*$','$1') -le [int]$env:KILN_CUDA_MAJOR } | ForEach-Object { $v = $_ -replace '^.*-cuda-([0-9]+\.[0-9]+)-x64\.zip$','$1'; $c = 'cudart-llama-bin-win-cuda-' + $v + '-x64.zip'; if ($n -contains $c) { '{0:D3}{1:D3} {2} {3}' -f [int]$v.Split('.')[0], [int]$v.Split('.')[1], $_, $c } } | Sort-Object -Descending"`) do if not defined ZIP (set "ZIP=%%A" & set "CUDART=%%B")
if not defined ZIP (
    echo  ERROR: %TAG% has no Windows x64 CUDA build with a matching
    echo  cudart zip. See https://github.com/ggml-org/llama.cpp/releases
    if defined KILN_CUDA_MAJOR echo  The driver speaks CUDA %KILN_CUDA_MAJOR%.x. A newer NVIDIA driver may help.
    pause & exit /b 1
)
if "%KILN_CUDA_MAJOR%"=="12" (
    echo  The driver speaks CUDA 12, so this is a CUDA 12 build: %ZIP%
    echo  An RTX 50 series card needs one for CUDA 12.8 or newer. If this
    echo  is older, update the NVIDIA driver ^(580 or newer speaks CUDA 13^)
    echo  and run kiln update again.
)

:: ---- already on it? ----
:: Skip the download only when the install also looks whole: kiln
:: update is how a damaged llama-bin\ gets repaired too. --version
:: still answers with the CUDA runtime DLLs gone; llama-server then
:: just finds no GPU (tested 2026-12-07). So also check by name for
:: ggml-cuda.dll and the three DLLs the cudart zip brings, for the
:: CUDA major version picked above. A driver that has moved from CUDA
:: 12 to 13 since the last update then gets the 13 build.
:: The build number follows "(build " in the newer --version format
:: and is the first word in the older one.
set "CUR_BUILD="
if defined CURRENT set "CUR_BUILD=!CURRENT:*(build =!"
if defined CUR_BUILD for /f "tokens=1 delims=, " %%B in ("!CUR_BUILD!") do set "CUR_BUILD=%%B"

:: ---- where the build it replaces goes ----
:: A folder named after it, llama-bin-b13019\: a model can run faster
:: on one build than another, so the old one is there to go back to,
:: and the next update keeps its own build beside it, not over it. A
:: build whose number cannot be read goes to llama-bin-backup\. With
:: digits as the only delimiters, the x on the end is the first token
:: only when everything before it is a digit.
set "BACKUP=llama-bin-backup"
if defined CUR_BUILD for /f "delims=0123456789" %%X in ("%CUR_BUILD%x") do if "%%X"=="x" set "BACKUP=llama-bin-b%CUR_BUILD%"

set "ZIP_CUDA="
for /f "tokens=6 delims=-" %%C in ("%ZIP%") do for /f "delims=." %%D in ("%%C") do set "ZIP_CUDA=%%D"
set "WHOLE=1"
for %%F in (ggml-cuda.dll cudart64_%ZIP_CUDA%.dll cublas64_%ZIP_CUDA%.dll cublasLt64_%ZIP_CUDA%.dll) do if not exist "llama-bin\%%F" set "WHOLE=0"
if "%CUR_BUILD%"=="%TAG:~1%" if "%WHOLE%"=="1" (
    echo  Already on the newest llama.cpp build ^(%TAG%^). Nothing to download.
    pause & exit /b 0
)
if "%CUR_BUILD%"=="%TAG:~1%" echo  %TAG% is installed but some of its DLLs are missing. Reinstalling it.
set URL=https://github.com/ggml-org/llama.cpp/releases/download/%TAG%/%ZIP%

:: ---- can llama-bin\ be moved aside? ----
:: Windows will not move a folder while a llama-server from it is
:: running, or while a file in it is held open. The extraction below
:: would then write over that build in place, and its restore delete
:: what it could of it. So try now, before the 400 MB download, and
:: stop with llama-bin\ untouched. kiln get runs this for a model that
:: needs a newer build, often while another model is being served.
:: goto rather than an outer if-block: an exit /b 1 in a block nested
:: in another, with more of the outer one after it, comes back to
:: cmd /c as 0 (tested 2026-12-10), and kiln reads that code.
if not exist "llama-bin\llama-server.exe" goto :download
set "PROBE=llama-bin.probe%RANDOM%"
move "llama-bin" "%PROBE%" >nul 2>&1
if exist "llama-bin\llama-server.exe" (
    echo  ERROR: llama-bin\ could not be moved aside, so nothing was changed.
    echo  A running llama-server holds it: stop it with kiln stop, then
    echo  run kiln update again.
    pause & exit /b 1
)
move "%PROBE%" "llama-bin" >nul 2>&1
if not exist "llama-bin\llama-server.exe" (
    echo  ERROR: llama-bin\ was moved to %PROBE%\ to check that it is
    echo  free, and could not be moved back. Rename it to llama-bin,
    echo  then run kiln update again.
    pause & exit /b 1
)

:download
:: ---- download ----
echo  Downloading %ZIP% ...
set "KILN_PS_FILE=%TEMP%\%ZIP%"
powershell -NoProfile -Command ^
    "$ProgressPreference='SilentlyContinue'; try { Invoke-WebRequest -Uri '%URL%' -OutFile $env:KILN_PS_FILE } catch { Write-Host $_.Exception.Message; exit 1 }"
if errorlevel 1 (
    echo  ERROR: download failed. Asset may not exist for this release:
    echo    %URL%
    pause & exit /b 1
)

:: ---- keep the existing install ----
:: A copy already kept under the same name (the same build reinstalled
:: to repair it) goes to %BACKUP%.prior, and is deleted only once the
:: new build runs. A server started during the download would hold
:: llama-bin\ again, so this checks the move once more.
set "HAD_OLD="
if not exist "llama-bin\llama-server.exe" goto :extract
echo  Keeping the current llama-bin\ as %BACKUP%\ ...
if exist "%BACKUP%.prior" rmdir /S /Q "%BACKUP%.prior"
if exist "%BACKUP%" move "%BACKUP%" "%BACKUP%.prior" >nul 2>&1
if exist "%BACKUP%" (
    echo  ERROR: the copy already in %BACKUP%\ could not be moved aside
    echo  to make room, so nothing was changed.
    del "%TEMP%\%ZIP%" >nul 2>&1
    pause & exit /b 1
)
move "llama-bin" "%BACKUP%" >nul 2>&1
if exist "llama-bin\llama-server.exe" (
    if exist "%BACKUP%.prior" move "%BACKUP%.prior" "%BACKUP%" >nul 2>&1
    echo  ERROR: llama-bin\ could not be moved aside, so nothing was changed.
    echo  A running llama-server holds it: stop it with kiln stop, then
    echo  run kiln update again.
    del "%TEMP%\%ZIP%" >nul 2>&1
    pause & exit /b 1
)
set "HAD_OLD=1"

:extract
:: ---- extract ----
echo  Extracting to llama-bin\ ...
if not exist "llama-bin" mkdir "llama-bin"
set "KILN_PS_FILE=%TEMP%\%ZIP%"
powershell -NoProfile -Command ^
    "Expand-Archive -LiteralPath $env:KILN_PS_FILE -DestinationPath 'llama-bin' -Force"
if errorlevel 1 (
    echo  ERROR: extraction failed. Putting the previous build back...
    call :restore
    del "%TEMP%\%ZIP%" >nul 2>&1
    pause & exit /b 1
)

:: Some releases nest everything one level deep -- flatten it.
if exist "llama-bin\build\bin\llama-server.exe" (
    move /Y "llama-bin\build\bin\*" "llama-bin\" >nul 2>&1
)

:: ---- CUDA runtime DLLs ----
:: The main zip omits cudart. Fetch the zip built for the same CUDA
:: version; only if that fails, carry the old DLLs over from the
:: backup, which works when the major version did not change.
echo  Downloading %CUDART% ...
set "KILN_PS_FILE=%TEMP%\%CUDART%"
powershell -NoProfile -Command ^
    "$ProgressPreference='SilentlyContinue'; try { Invoke-WebRequest -Uri 'https://github.com/ggml-org/llama.cpp/releases/download/%TAG%/%CUDART%' -OutFile $env:KILN_PS_FILE; Expand-Archive -LiteralPath $env:KILN_PS_FILE -DestinationPath 'llama-bin' -Force } catch { Write-Host $_.Exception.Message; exit 1 }"
del "%TEMP%\%CUDART%" >nul 2>&1
if not exist "llama-bin\cudart64_13.dll" if not exist "llama-bin\cudart64_12.dll" (
    if exist "%BACKUP%\cudart64_13.dll" (
        echo  Carrying CUDA runtime DLLs over from the previous install...
        copy /Y "%BACKUP%\cublas64_13.dll"   "llama-bin\" >nul 2>&1
        copy /Y "%BACKUP%\cublasLt64_13.dll" "llama-bin\" >nul 2>&1
        copy /Y "%BACKUP%\cudart64_13.dll"   "llama-bin\" >nul 2>&1
    ) else (
        echo.
        echo  WARNING: no CUDA runtime DLLs found. If the server fails to
        echo  start, download and extract this into llama-bin\ :
        echo    https://github.com/ggml-org/llama.cpp/releases/download/%TAG%/%CUDART%
    )
)

del "%TEMP%\%ZIP%" >nul 2>&1

:: ---- verify ----
echo.
echo  Verifying new build...
:: Looked for first: a pipe from an exe that is not there ends the
:: whole batch file, with 255, before the build can be put back.
set "RUNS="
if exist "llama-bin\llama-server.exe" (
    llama-bin\llama-server.exe --version 2>&1 | findstr /C:"version:"
    if not errorlevel 1 set "RUNS=1"
)
if not defined RUNS (
    echo  ERROR: the new binary failed to run. Putting the previous build back...
    call :restore
    pause & exit /b 1
)
if exist "%BACKUP%.prior" rmdir /S /Q "%BACKUP%.prior"

echo.
echo  Checking MTP speculative-decoding support...
llama-bin\llama-server.exe --help 2>&1 | findstr /C:"draft-mtp" >nul
if errorlevel 1 (
    echo    [WARN] this build does NOT support --spec-type draft-mtp.
    echo           Qwen3.8 will run, but without the MTP speedup.
) else (
    echo    [OK]   --spec-type draft-mtp is supported.
)

echo.
echo ============================================================
:: The name to set the new build aside under, to go back: one not taken
:: yet, since going back once before can have left llama-bin-%TAG%\.
set "ASIDE=llama-bin-%TAG%"
if exist "%ASIDE%" set "ASIDE=llama-bin-%TAG%.new"
if not defined HAD_OLD (
    echo  Installed llama.cpp %TAG% to llama-bin\
) else if /i "%BACKUP%"=="llama-bin-%TAG%" (
    echo  Reinstalled %TAG%. The copy it replaced is in %BACKUP%\
    echo  Delete it once this one works.
) else (
    echo  Updated to %TAG%. The build it replaced is in %BACKUP%\
    echo  A model can run faster on one build than another. To go back
    echo  to it, run kiln stop, rename llama-bin to %ASIDE%, and
    echo  rename %BACKUP% to llama-bin.
    echo  Delete %BACKUP%\ once you no longer need it.
)
echo ============================================================
:: Without it llama-server runs and finds no GPU, so kiln setup must not
:: call that complete. Only on a PC whose NVIDIA driver answered above.
if defined KILN_CUDA_MAJOR if not exist "llama-bin\cudart64_*.dll" (
    echo  ERROR: the CUDA runtime could not be downloaded, so the server
    echo  cannot use the GPU yet. Run kiln update again to fetch it.
    pause & exit /b 1
)
pause
exit /b 0

:: Put the build that was moved aside back in llama-bin\, and the copy
:: of it kept before back under its name. Without one, it only clears
:: what was extracted.
:restore
rmdir /S /Q "llama-bin" 2>nul
if not defined HAD_OLD exit /b 0
move "%BACKUP%" "llama-bin" >nul 2>&1
if exist "%BACKUP%.prior" move "%BACKUP%.prior" "%BACKUP%" >nul 2>&1
exit /b 0
