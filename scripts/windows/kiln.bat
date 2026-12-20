@echo off
:: A folder name with an exclamation mark, a percent sign or a square
:: bracket breaks this script: cmd strips the first from every path once
:: delayed expansion is on, call reads the second again, and PowerShell
:: resolves relative paths from the wrong folder when there is a bracket.
:: Refuse it here, before any path is used.
echo "%~dp0"| findstr /L "! %% [ ]" >nul
if errorlevel 1 goto :path_ok
echo.
echo  kiln cannot run from a folder whose path contains ! or %% or [ or ].
echo    "%~dp0"
echo  Move or rename the folder, then run kiln again.
echo.
exit /b 1
:path_ok
setlocal enabledelayedexpansion
:: The feature switches are read afresh by each kiln (:features), never
:: taken from the window or from the kiln that started this one.
set "FEATURES_READ="
cd /d "%~dp0..\.."
call "%~dp0lib_ui.bat"

:: ============================================================
::  kiln -- one front door for this repo.
::
::    kiln                 full-screen TUI
::    kiln switch 9b       wait for active replies and change models
::    kiln share           prepare a report of measured speeds to post
::    kiln optimize        show working launch settings
::    kiln doctor          check the setup and the local model
::    kiln status          status board
::    kiln setup           llama.cpp + cloudflared + models\
::    kiln get [VARIANT|both]
::    kiln rm VARIANT      delete a model's files
::    kiln start [VARIANT]
::    kiln default [VARIANT|none]  the model a start picks first
::    kiln slots [N]       conversations the server runs at once
::    kiln stop            stop server and tunnel
::    kiln key [show|rotate|set <key>]
::    kiln hardware        what this machine can run
::    kiln update          upgrade llama.cpp
::    kiln cursor          point Cursor at the model, and keep it there
::    kiln opencode        list the local models in OpenCode
::    kiln pi              list the local models in pi
::    kiln judge           allow / ask / deny check on tool calls
::    kiln self-update     update kiln itself from GitHub
::    kiln tui             full-screen app, with a benchmark
::    kiln bench | quality | clean | help
::    kiln path [--remove] put kiln on PATH, for any folder
::    kiln features        which features are on
::    kiln enable NAME | disable NAME
::
::  Everything here delegates to the existing scripts, and none
::  of them changed to accommodate it -- any of them can still be
::  run directly. This is a front door, not a rewrite.
:: ============================================================

set "BINARY=llama-bin\llama-server.exe"
set "CF_EXE=C:\Program Files (x86)\cloudflared\cloudflared.exe"
set "CF_LOG=cloudflared-err.log"

set "CMD=%~1"
set "ARG=%~2"
set "ARG2=%~3"

if not defined CMD        goto :cmd_default
if /I "%CMD%"=="switch"   goto :cmd_switch
if /I "%CMD%"=="optimize" goto :cmd_optimize
if /I "%CMD%"=="share"    goto :cmd_share
if /I "%CMD%"=="doctor"   goto :cmd_doctor
if /I "%CMD%"=="status"   goto :cmd_status
if /I "%CMD%"=="setup"    goto :cmd_setup
if /I "%CMD%"=="get"      goto :cmd_get
if /I "%CMD%"=="download" goto :cmd_get
if /I "%CMD%"=="start"    goto :cmd_start
if /I "%CMD%"=="run"      goto :cmd_start
if /I "%CMD%"=="stop"     goto :cmd_stop
if /I "%CMD%"=="rm"       goto :cmd_rm
if /I "%CMD%"=="remove"   goto :cmd_rm
if /I "%CMD%"=="delete"   goto :cmd_rm
if /I "%CMD%"=="default"  goto :cmd_default_model
if /I "%CMD%"=="slots"    goto :cmd_slots
if /I "%CMD%"=="key"      goto :cmd_key
if /I "%CMD%"=="update"   goto :cmd_update
if /I "%CMD%"=="hardware" goto :cmd_hardware
if /I "%CMD%"=="hw"       goto :cmd_hardware
if /I "%CMD%"=="cursor"   goto :cmd_cursor
if /I "%CMD%"=="opencode" goto :cmd_opencode
if /I "%CMD%"=="pi"       goto :cmd_pi
if /I "%CMD%"=="judge"    goto :cmd_judge
if /I "%CMD%"=="self-update" goto :cmd_self_update
if /I "%CMD%"=="tui"      goto :cmd_tui
if /I "%CMD%"=="bench"    goto :cmd_bench
if /I "%CMD%"=="quality"  goto :cmd_quality
if /I "%CMD%"=="clean"    goto :cmd_clean
if /I "%CMD%"=="path"     goto :cmd_path
if /I "%CMD%"=="features" goto :cmd_features
if /I "%CMD%"=="enable"   goto :cmd_features
if /I "%CMD%"=="disable"  goto :cmd_features
if /I "%CMD%"=="help"     goto :cmd_help
if /I "%CMD%"=="-h"       goto :cmd_help
if /I "%CMD%"=="--help"   goto :cmd_help

echo.
echo  %C_ERR%Unknown command:%C_0% %CMD%
:: The help still prints, but the exit says it failed, so a typo in a
:: script is not mistaken for success.
call :cmd_help
exit /b 1


:: ============================================================
::  no arguments: the TUI, same launch as `kiln tui`
::  No Python, or not a terminal, cannot run it. Say why and
::  print the board.
:: ============================================================
:cmd_default
call "%~dp0lib_python.bat"
if not defined PY_EXE (
    echo.
    echo  %C_ERR%Python not found.%C_0% The TUI needs it. Showing the status board.
    echo.
    goto :cmd_status
)
:: With the TUI turned off (kiln disable tui) the board is what kiln
:: shows, so it does not say why.
call :features
if "%FEATURE_TUI%"=="0" goto :cmd_status
:: Do not redirect stdout here: that would make isatty() false.
%PY_EXE% -c "import sys; raise SystemExit(0 if sys.stdin.isatty() and sys.stdout.isatty() else 1)" 2>nul
if errorlevel 1 (
    echo.
    echo  kiln: not a terminal, so the TUI cannot start. Showing the status board.
    echo.
    goto :cmd_status
)
goto :cmd_tui


:: ============================================================
::  status board
:: ============================================================
:cmd_status
call :banner
call :gather
call :board
exit /b 0

:banner
echo.
if defined ESC <nul set /p "=%C_AC%%C_B%"
type "%~dp0..\banner.txt"
if defined ESC <nul set /p "=%C_0%"
echo.
exit /b 0

:board
call :rule
call :row "kiln"         "%ST_KILN_S%"
call :row "llama.cpp"    "%ST_BIN_S%"
call :row "MTP support"  "%ST_MTP_S%"
if not "%FEATURE_TUNNEL%"=="0" call :row "cloudflared"  "%ST_CF_S%"
call :row "GPU"          "%ST_GPU_S%"
call :row "profile"      "%ST_TIER_S%"
call :row "disk free"    "%ST_FREE_S%"
call :rule
call :row "Qwen4-35B-A3B" "%ST_Q4_S%"
if defined ST_Q4A_S call :row " abliterated" "%ST_Q4A_S%"
call :row "Qwen3.8-27B"  "%ST_BASE_S%"
call :row " abliterated" "%ST_ABL_S%"
call :row " 9B distill"  "%ST_9B_S%"
call :row " 4B distill"  "%ST_4B_S%"
if defined ST_GEMMA_S call :row "Gemma 4" "%ST_GEMMA_S%"
if defined ST_INK_S call :row "Inkling 2 Mini" "%ST_INK_S%"
if defined ST_INKA_S call :row " abliterated" "%ST_INKA_S%"
if defined ST_GLIM_S call :row "Muse Glimmer" "%ST_GLIM_S%"
if not defined ST_SHARED_HIDE call :row "shared files" "%ST_SHARED_S%"
call :rule
call :row "server"       "%ST_RUN_S%"
call :row "API key"      "%ST_KEY_S%"
if not "%FEATURE_TUNNEL%"=="0" call :row "tunnel"       "%ST_URL_S%"
call :rule
echo.
if defined ST_NEXT echo  %C_HL%Next:%C_0%  %ST_NEXT%
if defined ST_NEXT echo.
exit /b 0

:rule
echo  %C_MU%------------------------------------------------------------%C_0%
exit /b 0

:: :row <label> <value, may carry its own colour>
:row
set "L=%~1                "
echo   %C_MU%!L:~0,14!%C_0% %~2
exit /b 0


:: ============================================================
::  state gathering -- shared by the board and the "Next:" hint
:: ============================================================
:gather
set "ST_NEXT="

:: ---- llama.cpp ----
set "ST_BIN=0"
set "ST_BIN_S=%C_ERR%not installed%C_0%"
call "%~dp0lib_python.bat"
:: Which features are on, for the rows and the Next hint below.
call :features
:: hardware.py reads both forms llama-server prints: "version: 8679
:: (94ca829b6)" and, from newer builds, "version: 0.4.0-dev (build
:: 10901, ...)". The findstr fallback below handles only the first.
:: Outside the block: a backquoted for/f inside one can misparse.
set "BUILD=0"
if exist "%BINARY%" if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" hardware --build "%BINARY%" 2^>nul`) do set "%%A=%%B"
if exist "%BINARY%" (
    set "ST_BIN=1"
    set "ST_BUILD=!BUILD!"
    rem Do NOT match /C:"build" - that also hits the "built with
    rem Clang" line and reports the build as the word "with".
    if "!BUILD!"=="0" for /f "tokens=2 delims= " %%V in ('llama-bin\llama-server.exe --version 2^>^&1 ^| findstr /C:"version:"') do set "ST_BUILD=%%V"
    set "ST_BIN_S=%C_OK%installed%C_0%  %C_MU%build !ST_BUILD!%C_0%"
)

:: ---- MTP support, merged in b9180 ----
set "ST_MTP=0"
set "ST_MTP_S=%C_MU%-%C_0%"
if "%ST_BIN%"=="1" (
    "%BINARY%" --help 2>&1 | findstr /C:"draft-mtp" >nul
    if errorlevel 1 (
        set "ST_MTP_S=%C_WARN%unavailable%C_0%  %C_MU%build predates b9180%C_0%"
    ) else (
        set "ST_MTP=1"
        set "ST_MTP_S=%C_OK%available%C_0%"
    )
)

:: ---- cloudflared ----
if exist "%CF_EXE%" (
    set "ST_CF_S=%C_OK%installed%C_0%"
) else (
    set "ST_CF_S=%C_WARN%missing%C_0%  %C_MU%local only, no tunnel%C_0%"
)

:: ---- GPU ----
set "ST_GPU_S=%C_WARN%nvidia-smi not found%C_0%"
:: Each option quoted whole: inside a for/f backquote cmd re-parses
:: the line and treats the comma as an argument separator, so the
:: bare form reaches nvidia-smi as two options it does not know.
for /f "usebackq delims=" %%G in (`nvidia-smi "--query-gpu=name,memory.total" "--format=csv,noheader" 2^>nul`) do set "ST_GPU_S=%C_HL%%%G%C_0%"

:: ---- hardware profile ----
:: What this card can actually run, so the board answers the
:: first question a new user has without them going to the README
:: and comparing GPU names by hand.
set "ST_TIER_S=%C_MU%unknown%C_0%"
set "REC_FAMILY="
set "REC_QUANT="
set "REC_CTX=0"
set "TIER_LABEL="
if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" hardware --recommend 2^>nul`) do set "%%A=%%B"
if defined TIER_LABEL (
    if defined REC_QUANT (
        set /a TIER_KCTX=!REC_CTX!/1024
        rem NO ">" in this value, escaped or not. :row passes it
        rem through %~2, and percent-expansion runs BEFORE cmd parses
        rem redirection -- so a ">" that arrives that way redirects
        rem the row into a file and the line silently disappears from
        rem the board. (Delayed expansion is safe for the same reason
        rem it is late: !var! is substituted after that parse.)
        set "ST_TIER_S=%C_HL%!TIER_LABEL!%C_0%  %C_MU%runs !REC_FAMILY! !REC_QUANT! at !TIER_KCTX!K ctx%C_0%"
    ) else (
        set "ST_TIER_S=%C_HL%!TIER_LABEL!%C_0%  %C_WARN%nothing here fits%C_0%"
    )
)

:: ---- kiln itself ----
:: The checkout's version, and whether GitHub has a newer one.
:: selfupdate.py asks at most once a day and gives up after a few
:: seconds offline, so this is free on almost every render. It
:: strips anything cmd would parse out of what it prints.
set "KILN_VERSION="
set "KILN_UPDATE="
set "ST_KILN_S=%C_MU%unknown%C_0%"
if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" selfupdate --notice 2^>nul`) do set "%%A=%%B"
if defined KILN_VERSION set "ST_KILN_S=%C_HL%!KILN_VERSION!%C_0%"
if defined KILN_UPDATE set "ST_KILN_S=!ST_KILN_S!  %C_WARN%!KILN_UPDATE! available%C_0%  %C_MU%kiln self-update%C_0%"

:: ---- disk ----
:: The drive the checkout is on, not always C:. Only the drive letter
:: goes to PowerShell, and it goes in the environment.
set "ST_FREE_S=%C_MU%unknown%C_0%"
set "KILN_DRIVE=%CD:~0,2%"
for /f "usebackq delims=" %%F in (`powershell -NoProfile -Command "[math]::Round((Get-PSDrive -Name $env:KILN_DRIVE.Substring(0,1)).Free/1GB,0)"`) do set "ST_FREE_S=%C_HL%%%F GB%C_0%  %C_MU%on %KILN_DRIVE%%C_0%"

:: ---- weights ----
call :probe base  Q_BASE
call :probe ablit Q_ABL
call :probe 9b    Q_9B
call :probe 4b    Q_4B
if defined Q_BASE (set "ST_BASE_S=%C_OK%!Q_BASE!%C_0%") else (set "ST_BASE_S=%C_MU%not downloaded%C_0%")
if defined Q_ABL  (set "ST_ABL_S=%C_OK%!Q_ABL!%C_0%")  else (set "ST_ABL_S=%C_MU%not downloaded%C_0%")
if defined Q_9B   (set "ST_9B_S=%C_OK%!Q_9B!%C_0%")    else (set "ST_9B_S=%C_MU%not downloaded%C_0%")
if defined Q_4B   (set "ST_4B_S=%C_OK%!Q_4B!%C_0%")    else (set "ST_4B_S=%C_MU%not downloaded%C_0%")

:: Gemma 4 is opt-in, so it has a row only once something is on
:: disk. Its MTP heads and projectors are named mtp-gemma-4-* and
:: mmproj-gemma-4-*, so this wildcard only finds weights.
set "ST_GEMMA_S="
if exist "models\gemma-4-*.gguf" (
    call :probe gemma-31b Q_G31
    call :probe gemma-26b Q_G26
    call :probe gemma-12b Q_G12
    call :probe gemma-e4b Q_GE4
    if defined Q_G31 set "ST_GEMMA_S=!ST_GEMMA_S!%C_OK%31B !Q_G31!%C_0%  "
    if defined Q_G26 set "ST_GEMMA_S=!ST_GEMMA_S!%C_OK%26B-A4B !Q_G26!%C_0%  "
    if defined Q_G12 set "ST_GEMMA_S=!ST_GEMMA_S!%C_OK%12B !Q_G12!%C_0%  "
    if defined Q_GE4 set "ST_GEMMA_S=!ST_GEMMA_S!%C_OK%E4B !Q_GE4!%C_0%  "
)

:: Inkling 2 Mini likewise. Its projectors are mmproj-Inkling-*. The
:: wildcard also finds the abliterated build (Inkling-2-Mini-abliterated-*),
:: which gets the row under it. With only that one on disk the stock row
:: says "not downloaded", so the abliterated row is not read as Gemma's.
set "ST_INK_S="
set "ST_INKA_S="
set "Q_INK="
set "Q_INKA="
if exist "models\Inkling-2-Mini-*.gguf" (
    call :probe inkling-mini Q_INK
    call :probe inkling-mini-ablit Q_INKA
)
if defined Q_INK set "ST_INK_S=%C_OK%!Q_INK!%C_0%"
if defined Q_INKA set "ST_INKA_S=%C_OK%!Q_INKA!%C_0%"
if defined ST_INKA_S if not defined ST_INK_S set "ST_INK_S=%C_MU%not downloaded%C_0%"

:: Muse Glimmer likewise. Its drafter is dflash-Muse-Glimmer-* and its
:: projector mmproj-Muse-Glimmer-*, so this wildcard only finds weights.
:: Both go on its row, as Qwen4's do.
set "ST_GLIM_S="
set "Q_GLIM="
if exist "models\Muse-Glimmer-1.5-30B-*.gguf" call :probe glimmer-30b Q_GLIM
set "GLIM_DRAFT=%C_MU%no DFlash drafter%C_0%"
if exist "models\dflash-Muse-Glimmer-1.5-30B-*.gguf" set "GLIM_DRAFT=%C_OK%DFlash drafter%C_0%"
set "GLIM_VIS=%C_MU%no vision%C_0%"
if exist "models\mmproj-Muse-Glimmer-1.5-30B-*.gguf" set "GLIM_VIS=%C_OK%vision%C_0%"
if defined Q_GLIM set "ST_GLIM_S=%C_OK%!Q_GLIM!%C_0%   !GLIM_DRAFT!   !GLIM_VIS!"

:: Qwen4 leads the board, so its stock row is always there; the
:: abliterated build (Qwen4-35B-A3B-Uncensored-*) gets the row under it
:: once it is on disk. Its heads and projector are mtp-Qwen4-* and
:: mmproj-Qwen4-*, and no Qwen3.8 file starts with Qwen4.
set "ST_Q4_S="
set "ST_Q4A_S="
set "Q_Q4="
set "Q_Q4A="
if exist "models\Qwen4-35B-A3B-*.gguf" (
    call :probe qwen4-35b Q_Q4
    call :probe qwen4-35b-ablit Q_Q4A
)
if defined Q_Q4 set "ST_Q4_S=%C_OK%!Q_Q4!%C_0%"
if defined Q_Q4A set "ST_Q4A_S=%C_OK%!Q_Q4A!%C_0%"
:: ST_Q4_ON: either build is on disk, for the checks below; the row
:: itself is there either way.
set "ST_Q4_ON="
if defined Q_Q4 set "ST_Q4_ON=1"
if defined Q_Q4A set "ST_Q4_ON=1"
if not defined ST_Q4_S set "ST_Q4_S=%C_MU%not downloaded%C_0%"

:: Both builds share these two, so they are their own row rather
:: than being counted against either one.
:: Wildcards, not exact names: the MTP head ships as Q8_0 or
:: Q4_0 and the projector as F16 or Q8_0, and kiln downloads
:: whichever the card had room for. Matching only the large ones
:: reported "no MTP head" on exactly the 24 GB machines that were
:: correctly given the small one.
::
:: Qwen's projector only: mmproj-F16.gguf is the name unsloth gave
:: it, and a bare mmproj-* would also count Gemma's.
set "ST_SHARED_S=%C_MU%no MTP head%C_0%"
if exist "models\mtp-Qwen3.8-27B-*.gguf" set "ST_SHARED_S=%C_OK%MTP head%C_0%"
set "QWEN_VISION="
if exist "models\mmproj-F16.gguf" set "QWEN_VISION=1"
if exist "models\mmproj-Qwen3.8-27B-*.gguf" set "QWEN_VISION=1"
if defined QWEN_VISION (set "ST_SHARED_S=!ST_SHARED_S!   %C_OK%vision%C_0%") else (set "ST_SHARED_S=!ST_SHARED_S!   %C_MU%no vision%C_0%")
:: That row is the 27B's pair. With Qwen4 on disk and no 27B, it would
:: say "no MTP head" about files Qwen4 never uses, so it goes.
set "ST_SHARED_HIDE="
if defined ST_Q4_ON if not defined Q_BASE if not defined Q_ABL set "ST_SHARED_HIDE=1"

:: Qwen4's two builds share their own head and projector, named
:: mtp-Qwen4-* and mmproj-Qwen4-*; they go on its row.
set "Q4_MTP=%C_MU%no MTP head%C_0%"
if exist "models\mtp-Qwen4-35B-A3B-*.gguf" set "Q4_MTP=%C_OK%MTP head%C_0%"
set "Q4_VIS=%C_MU%no vision%C_0%"
if exist "models\mmproj-Qwen4-35B-A3B-*.gguf" set "Q4_VIS=%C_OK%vision%C_0%"
if defined Q_Q4 set "ST_Q4_S=!ST_Q4_S!   !Q4_MTP!   !Q4_VIS!"
if defined Q_Q4A if not defined Q_Q4 set "ST_Q4A_S=!ST_Q4A_S!   !Q4_MTP!   !Q4_VIS!"

:: ---- server ----
set "ST_RUN=0"
set "ST_RUN_S=%C_MU%stopped%C_0%"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kiln_server.ps1" -Port 8080 >nul 2>&1
if not errorlevel 1 (
    set "ST_RUN=1"
    set "ST_RUN_S=%C_OK%running%C_0%  %C_MU%port 8080%C_0%"
)

:: ---- key ----
set "ST_KEY_S=%C_MU%not generated yet%C_0%"
if exist "api_key.txt" (
    set "K="
    set /p K=<api_key.txt
    set "ST_KEY_S=%C_HL%!K:~0,6!%C_0%%C_MU%...!K:~-4!   kiln key show%C_0%"
)

:: ---- tunnel: only meaningful while a server is up ----
:: The log's path goes in the environment and PowerShell reads it
:: literally, so no character in it can end a string or match a wildcard.
set "ST_URL_S=%C_MU%none%C_0%"
set "KILN_PS_FILE=%CD%\%CF_LOG%"
if "%ST_RUN%"=="1" if exist "%CF_LOG%" (
    for /f "usebackq delims=" %%U in (`powershell -NoProfile -Command "(Select-String -LiteralPath $env:KILN_PS_FILE -Pattern 'https://\S+trycloudflare\.com').Matches.Value | Select-Object -Last 1"`) do set "ST_URL_S=%C_HL%%%U/v1%C_0%"
)

:: ---- the one thing to do next ----
:: Ordered by dependency, first match wins, so the hint is always
:: the step that unblocks the rest.
if "%ST_BIN%"=="0" set "ST_NEXT=%C_AC%kiln setup%C_0%    install llama.cpp and cloudflared"
if not defined ST_NEXT if "%ST_MTP%"=="0" set "ST_NEXT=%C_AC%kiln update%C_0%   upgrade llama.cpp for MTP speculative decoding"
if not defined ST_NEXT if not defined Q_BASE if not defined Q_ABL if not defined Q_9B if not defined Q_4B if not defined ST_GEMMA_S if not defined ST_INK_S if not defined ST_GLIM_S if not defined ST_Q4_ON set "ST_NEXT=%C_AC%kiln get%C_0%      download the weights kiln hardware recommends"
:: Gemma 4, Inkling 2 Mini, Qwen4 and Muse Glimmer refuse to start on
:: a build older than their minimum. Newest minimum first: Muse
:: Glimmer, Qwen4, Inkling, Gemma.
set "V_MIN_BUILD=0"
set "NEED_LABEL="
if defined ST_GLIM_S if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" hardware --variant glimmer-30b 2^>nul`) do if "%%A"=="V_MIN_BUILD" set "V_MIN_BUILD=%%B"
if defined ST_GLIM_S set "NEED_LABEL=Muse Glimmer 1.5"
if not defined NEED_LABEL if defined ST_Q4_ON if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" hardware --variant qwen4-35b 2^>nul`) do if "%%A"=="V_MIN_BUILD" set "V_MIN_BUILD=%%B"
if not defined NEED_LABEL if defined ST_Q4_ON set "NEED_LABEL=Qwen4-35B-A3B"
if not defined NEED_LABEL if defined ST_INK_S if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" hardware --variant inkling-mini 2^>nul`) do if "%%A"=="V_MIN_BUILD" set "V_MIN_BUILD=%%B"
if not defined NEED_LABEL if defined ST_INK_S set "NEED_LABEL=Inkling 2 Mini"
if not defined NEED_LABEL if defined ST_GEMMA_S if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" hardware --variant gemma-12b 2^>nul`) do if "%%A"=="V_MIN_BUILD" set "V_MIN_BUILD=%%B"
if not defined NEED_LABEL if defined ST_GEMMA_S set "NEED_LABEL=Gemma 4"
if not defined ST_NEXT if not "%BUILD%"=="0" if %BUILD% LSS %V_MIN_BUILD% set "ST_NEXT=%C_AC%kiln update%C_0%   %NEED_LABEL% needs llama.cpp b%V_MIN_BUILD% or newer"
if not defined ST_NEXT if "%ST_RUN%"=="0" set "ST_NEXT=%C_AC%kiln start%C_0%    start a model"
if not defined ST_NEXT call :next_hint
exit /b 0

:: :next_hint  The Next line for a server that is up: the first hint a
:: feature that is on gives (features.py next_hint), OpenCode, pi, then
:: Cursor. Python strips anything cmd would parse, and NEXT_GAP pads
:: the verb to the column the lines above use.
:next_hint
if not defined PY_EXE goto :next_hint_shell
set "NEXT_VERB="
set "NEXT_TEXT="
set "NEXT_GAP=0"
for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" next --kv bat 2^>nul`) do (
    if "%%A"=="NEXT_VERB" set "NEXT_VERB=%%B"
    if "%%A"=="NEXT_TEXT" set "NEXT_TEXT=%%B"
    if "%%A"=="NEXT_GAP" set "NEXT_GAP=%%B"
)
if not defined NEXT_VERB exit /b 0
set "NPAD=             "
set "NPAD=!NPAD:~0,%NEXT_GAP%!"
set "ST_NEXT=%C_AC%kiln !NEXT_VERB!%C_0%!NPAD! !NEXT_TEXT!"
exit /b 0
:: No Python, so no switches either: every feature is on.
:: OpenCode or pi on PATH but never connected: kiln start names them
:: too. A findstr, not a parse; kiln opencode and kiln pi check.
:next_hint_shell
call :unwired opencode && set "ST_NEXT=%C_AC%kiln opencode%C_0% connect OpenCode (installed here)"
if not defined ST_NEXT call :unwired pi && set "ST_NEXT=%C_AC%kiln pi%C_0%       connect pi (installed here)"
if not defined ST_NEXT if not exist ".kiln\cursor.json" set "ST_NEXT=%C_AC%kiln cursor%C_0%   connect Cursor to the server"
exit /b 0

:: :features  FEATURE_<NAME>=1 or 0 for every feature, from
:: .kiln/config.json (kiln enable / kiln disable; features.py). Read
:: once. Without Python every feature counts as on, and so does one
:: kiln has no line for. Only FEATURE_ names are set.
:features
if defined FEATURES_READ exit /b 0
set "FEATURES_READ=1"
for /f "delims==" %%V in ('set FEATURE_ 2^>nul') do set "%%V="
if not defined PY_EXE call "%~dp0lib_python.bat"
if not defined PY_EXE exit /b 0
for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" features --kv`) do (
    set "FK=%%A"
    if "!FK:~0,8!"=="FEATURE_" set "%%A=%%B"
)
exit /b 0

:: :need_feature <NAME> <name>  errorlevel 1, after saying how to turn
:: it back on, when feature <name> is off. features.py knows which
:: switch that is: its own, or the one of a feature it needs (kiln tui
:: needs bench). It strips anything cmd would parse.
:need_feature
call :features
if not "!FEATURE_%~1!"=="0" exit /b 0
set "OFF_WHAT=%~2 is turned off here."
set "OFF_FIX=Turn it on with: kiln enable %~2"
for /f "usebackq tokens=1,* delims=|" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" features --why %~2 2^>nul`) do (
    set "OFF_WHAT=%%A"
    set "OFF_FIX=%%B"
)
echo  %C_ERR%!OFF_WHAT!%C_0% !OFF_FIX!
exit /b 1

:: :unwired <opencode|pi>  errorlevel 0 when the tool is on PATH and
:: its config holds no "kiln" provider, the way kiln opencode and
:: kiln pi write one.
:unwired
where %1 >nul 2>&1 || exit /b 1
set "UW_CFG="
if /i "%~1"=="pi" (
    if defined PI_CODING_AGENT_DIR (set "UW_CFG=!PI_CODING_AGENT_DIR!\models.json") else set "UW_CFG=%USERPROFILE%\.pi\agent\models.json"
) else (
    if defined XDG_CONFIG_HOME (set "UW_D=!XDG_CONFIG_HOME!\opencode") else set "UW_D=%USERPROFILE%\.config\opencode"
    for %%F in (opencode.jsonc opencode.json config.json) do if not defined UW_CFG if exist "!UW_D!\%%F" set "UW_CFG=!UW_D!\%%F"
)
if not defined UW_CFG exit /b 0
findstr /r /c:"\"kiln\" *:" "%UW_CFG%" >nul 2>&1 && exit /b 1
exit /b 0

:: :probe <variant id> <out var>
:: Best quant present, in the same order start.bat picks, so the
:: board names the file that would actually load. The ladder comes
:: from the registry rather than being spelled out here.
::
:: setlocal so probing one variant does not clobber the V_* of
:: another -- the board probes several in a row.
:probe
setlocal
call "%~dp0lib_variants.bat" "%~1" >nul 2>&1
set "FOUND="
for %%Q in (%V_QUANTS%) do (
    if not defined FOUND if exist "models\%V_PREFIX%-%%Q%V_SPLIT%.gguf" set "FOUND=%%Q"
)
endlocal & set "%~2=%FOUND%"
exit /b 0


:: ============================================================
::  commands
:: ============================================================
:cmd_setup
call :step "Installing llama.cpp, cloudflared and models\"
call "%~dp0install.bat"
exit /b %errorlevel%

:cmd_update
call :step "Upgrading llama.cpp"
call "%~dp0update.bat"
exit /b %errorlevel%

:: The exit stays out of any if-block: errorlevel inside a block is read
:: when the block is parsed, before the call runs.
:cmd_get
if /I "%ARG%"=="both" goto :get_both
if not defined ARG goto :get_default
call "%~dp0download.bat" "%ARG%"
exit /b %errorlevel%

:get_default
call "%~dp0download.bat"
exit /b %errorlevel%

:get_both
:: Stock first on purpose: it brings down the MTP head and the
:: vision projector, which the abliterated run then finds already
:: present and skips. The other order costs the same but reads as
:: if the second download were mysteriously smaller.
call :step "1 of 2   Qwen3.8-27B -- weights, MTP head, vision projector"
call "%~dp0download.bat" base
if errorlevel 1 exit /b 1
call :step "2 of 2   Qwen3.8-27B abliterated -- weights only"
call "%~dp0download.bat" ablit
exit /b %errorlevel%

:cmd_start
if not defined ARG goto :start_default
call "%~dp0start.bat" "%ARG%" "%ARG2%"
exit /b %errorlevel%

:start_default
call "%~dp0launch.bat"
exit /b %errorlevel%

:: No pause, unlike cleanup.bat: kiln tui runs this too, with --yes.
:cmd_rm
call :need_python "to delete a model."
if errorlevel 1 exit /b 1
%PY_EXE% "%~dp0..\..\kiln\__main__.py" tools rm windows %2 %3
exit /b %errorlevel%

:: The model a start with none named goes to: what Enter picks in the
:: picker, and what start.bat runs on its own. Kept in
:: .kiln\config.json. (:cmd_default is kiln with no command.)
:cmd_default_model
call :need_python "to set the default model."
if errorlevel 1 exit /b 1
%PY_EXE% "%~dp0..\..\kiln\__main__.py" tools default windows %2 %3
exit /b %errorlevel%

:: How many conversations the server runs at once. Kept in
:: .kiln\config.json; start.bat reads it where it sizes the window
:: (hardware --size-model).
:cmd_slots
call :need_python "to set the slots."
if errorlevel 1 exit /b 1
%PY_EXE% "%~dp0..\..\kiln\__main__.py" tools slots windows %2 %3
exit /b %errorlevel%

:cmd_stop
call :step "Stopping llama-server and cloudflared"
set "HIT=0"
:: Only the server on start.bat's port 8080. Other llama-server.exe
:: processes are not ours to stop. See kiln_server.ps1.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kiln_server.ps1" -Port 8080 -Stop
if not errorlevel 1 set "HIT=1"
:: Only kiln's own tunnel, the one to start.bat's port 8080. Other
:: cloudflared.exe processes, such as a named tunnel run as a service,
:: are not ours to stop.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kiln_tunnel.ps1" -Port 8080 -Stop
if not errorlevel 1 set "HIT=1"
if "%HIT%"=="1" (
    echo   %C_OK%stopped%C_0%
) else (
    echo   %C_MU%nothing was running%C_0%
)
:: The stop hooks (features.py): with no tunnel, Cursor's OpenAI
:: override points nowhere, so it is off until the next start, if kiln
:: cursor set it up. The tunnel above is stopped even when the tunnel is
:: turned off: one may be left from before.
call "%~dp0lib_python.bat"
if defined PY_EXE %PY_EXE% "%~dp0..\..\kiln\__main__.py" hooks stop
echo.
exit /b 0

:cmd_key
if /I "%ARG%"=="rotate" goto :key_rotate
if /I "%ARG%"=="set"    goto :key_set

call "%~dp0lib_api_key.bat"
if errorlevel 1 exit /b 1
echo.
echo  %C_MU%API key -- paste into Cursor's OpenAI API Key field%C_0%
echo.
echo    %C_HL%%API_KEY%%C_0%
echo.
echo  %C_MU%Stored in api_key.txt, readable only by %USERNAME%.%C_0%
echo.
exit /b 0

:key_rotate
del "api_key.txt" >nul 2>&1
call "%~dp0lib_api_key.bat"
if errorlevel 1 exit /b 1
echo.
echo   %C_OK%new key%C_0%  %C_HL%%API_KEY%%C_0%
echo   %C_WARN%Update it in Cursor, then restart the server to load it.%C_0%
echo.
exit /b 0

:key_set
:: The third argument, not ARG2: ARG2 was set with delayed expansion on, which
:: has already stripped every exclamation mark and caret from the key.
:: Delayed expansion is off until the endlocal below, so the key
:: reaches the environment exactly as it was typed.
setlocal DisableDelayedExpansion
set "KILN_NEWKEY=%~3"
set "KILN_KEYFILE=%~dp0..\..\api_key.txt"
if not defined KILN_NEWKEY (
    echo  %C_ERR%Usage:%C_0% kiln key set "YOUR-KEY"
    echo  The key is empty, so there is nothing to set.
    endlocal
    exit /b 1
)
:: Your own passphrase instead of the generated one. llama-server
:: compares it verbatim, so anything without a newline works.
:: PowerShell takes the key from its environment, never from the
:: command line, so cmd does no quoting of it. The file is written as
:: UTF-8 without a byte order mark or a newline, read back, and
:: compared case-sensitively (-cne). Exit 2 means a double quote,
:: which cmd cannot pass reliably.
powershell -NoProfile -Command "if ($env:KILN_NEWKEY.Contains([char]34)) { exit 2 }; [IO.File]::WriteAllText($env:KILN_KEYFILE, $env:KILN_NEWKEY, (New-Object Text.UTF8Encoding $false)); if ([IO.File]::ReadAllText($env:KILN_KEYFILE) -cne $env:KILN_NEWKEY) { exit 1 }"
if errorlevel 2 (
    echo  %C_ERR%A key cannot contain a double quote.%C_0% cmd cannot pass one reliably.
    endlocal
    exit /b 1
)
if errorlevel 1 (
    echo  %C_ERR%api_key.txt could not be written, or did not read back the same.%C_0%
    endlocal
    exit /b 1
)
icacls "api_key.txt" /inheritance:r /grant:r "%USERNAME%:F" >nul 2>&1
echo.
echo   %C_OK%key set%C_0%
echo   %C_WARN%Restart the server to load it.%C_0%
echo.
endlocal
exit /b 0

:cmd_hardware
:: Full readout: what is in the machine, and what it should run.
:: Deliberately its own command rather than more rows on the board
:: -- this is the answer to "will it run on my GPU", and it should
:: be quotable into a hardware report.
call :banner
call :need_python "to size a launch."
if errorlevel 1 exit /b 1
:: hardware.py words it as this file always has; --color for lib_ui's palette.
set "HW_COLOR="
if defined ESC set "HW_COLOR=--color"
%PY_EXE% "%~dp0..\..\kiln\__main__.py" hardware --report windows %HW_COLOR% 2>nul
exit /b 0

:cmd_cursor
call :need_python "to edit Cursor's settings."
if errorlevel 1 exit /b 1
call :need_feature CURSOR cursor
if errorlevel 1 exit /b 1
:: The key to paste into Cursor has to exist first.
call "%~dp0lib_api_key.bat"
if errorlevel 1 exit /b 1
:: Raw positional args, as in :cmd_opencode below.
%PY_EXE% "%~dp0..\..\kiln\__main__.py" cursor %2 %3 %4 %5
exit /b %errorlevel%

:cmd_opencode
call :need_python "to write the OpenCode config."
if errorlevel 1 exit /b 1
call :need_feature OPENCODE opencode
if errorlevel 1 exit /b 1
:: The config references api_key.txt rather than copying it, and
:: OpenCode will not start if that file is missing.
call "%~dp0lib_api_key.bat"
if errorlevel 1 exit /b 1
:: Raw positional args rather than ARG/ARG2: those had their quotes
:: stripped, and a --config path with spaces needs them.
%PY_EXE% "%~dp0..\..\kiln\__main__.py" opencode %2 %3 %4 %5
exit /b %errorlevel%

:cmd_pi
call :need_python "to write pi's models.json."
if errorlevel 1 exit /b 1
call :need_feature PI pi
if errorlevel 1 exit /b 1
:: pi reads api_key.txt on its first request to the server, so make
:: sure there is one to read.
call "%~dp0lib_api_key.bat"
if errorlevel 1 exit /b 1
:: Raw positional args, as in :cmd_opencode above.
%PY_EXE% "%~dp0..\..\kiln\__main__.py" pi_agent %2 %3 %4 %5
exit /b %errorlevel%

:cmd_switch
call :need_python "to switch models."
if errorlevel 1 exit /b 1
call :need_feature SWITCH switch
if errorlevel 1 exit /b 1
%PY_EXE% "%~dp0..\..\kiln\__main__.py" switch %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%

:cmd_optimize
call :need_python "to manage working launch settings."
if errorlevel 1 exit /b 1
call :need_feature OPTIMIZE optimize
if errorlevel 1 exit /b 1
%PY_EXE% "%~dp0..\..\kiln\__main__.py" optimize %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%

:: kiln share: a report of what the benchmark (b in kiln tui) measured,
:: to post by hand.
:cmd_share
call :need_python "to prepare a report."
if errorlevel 1 exit /b 1
call :need_feature COMMUNITY community
if errorlevel 1 exit /b 1
%PY_EXE% "%~dp0..\..\kiln\__main__.py" community %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%

:cmd_doctor
call :need_python "to check the local setup."
if errorlevel 1 exit /b 1
call :need_feature DOCTOR doctor
if errorlevel 1 exit /b 1
%PY_EXE% "%~dp0..\..\kiln\__main__.py" doctor %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%

:: The judge: off until kiln enable judge. kiln\features\judge.py.
:cmd_judge
call :need_python "to run the judge."
if errorlevel 1 exit /b 1
call :need_feature JUDGE judge
if errorlevel 1 exit /b 1
:: Raw positional args, as in :cmd_opencode above.
%PY_EXE% "%~dp0..\..\kiln\__main__.py" judge %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%

:cmd_self_update
call :need_python "to update itself." "Install Python 3.8+ from https://python.org, or update by hand: git pull"
if errorlevel 1 exit /b 1
:: The update rewrites this file while it is running. cmd does not
:: hold a batch file in memory: it re-opens it for every line and
:: resumes at a saved byte offset, so once the file has changed
:: underneath it, the next line it reads starts partway through
:: whatever now sits at that offset. The exit is on the same line
:: as the update so it is parsed before the file changes, and it
:: uses delayed expansion so it returns Python's exit code, not the
:: one from before Python ran.
%PY_EXE% "%~dp0..\..\kiln\__main__.py" selfupdate %2 %3 & exit /b !errorlevel!

:cmd_tui
call :need_python "for the TUI." "Install Python 3.9+ from https://python.org"
if errorlevel 1 exit /b 1
call :need_feature TUI tui
if errorlevel 1 exit /b 1
:: Takes over this window until you quit it. A model started from it
:: keeps serving afterwards -- every verb runs detached. U in it runs
:: kiln self-update, which can rewrite this file, so the exit shares
:: the line for the same reason as in :cmd_self_update above.
%PY_EXE% "%~dp0..\..\kiln\__main__.py" tui %2 %3 %4 %5 & exit /b !errorlevel!

:cmd_bench
call :need_feature BENCH bench
if errorlevel 1 exit /b 1
call "%~dp0benchmark.bat"
exit /b %errorlevel%

:cmd_quality
call :need_feature BENCH bench
if errorlevel 1 exit /b 1
call "%~dp0quality.bat"
exit /b %errorlevel%

:: kiln features lists them; kiln enable NAME / kiln disable NAME switch
:: one, in .kiln\config.json (kiln\core\features.py).
:cmd_features
call :need_python "to switch features."
if errorlevel 1 exit /b 1
%PY_EXE% "%~dp0..\..\kiln\__main__.py" %1 %2 %3
if errorlevel 1 exit /b %errorlevel%
if /I not "%~1 %~2"=="disable tunnel" exit /b 0
:: Off means no public URL from here on, so a tunnel that is up goes
:: now, and Cursor with it (the stop hooks), as on kiln stop.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kiln_tunnel.ps1" -Port 8080 -Stop
if errorlevel 1 exit /b 0
echo  stopped cloudflared: the tunnel that was up is closed
%PY_EXE% "%~dp0..\..\kiln\__main__.py" hooks stop
exit /b 0

:cmd_clean
call "%~dp0cleanup.bat"
exit /b %errorlevel%

:: A kiln.cmd shim in the user's .local\bin, and that folder on the
:: user PATH. kiln setup runs this too.
:cmd_path
set "PATH_FLAG="
if /I "%ARG%"=="--remove" set "PATH_FLAG=-Remove"
if defined ARG if not defined PATH_FLAG (
    echo  %C_ERR%Usage:%C_0% kiln path [--remove]
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kiln_path.ps1" %PATH_FLAG%
exit /b %errorlevel%

:: :need_python "<what for>" ["<how to get it>"] -- finds Python, or says
:: why the verb needs it and returns errorlevel 1.
:need_python
call "%~dp0lib_python.bat"
if defined PY_EXE exit /b 0
echo  %C_ERR%Python not found.%C_0% kiln needs it %~1
if "%~2"=="" (echo  Install Python 3.8+ from https://python.org) else echo  %~2
exit /b 1

:step
echo.
echo  %C_AC%::%C_0%  %C_HL%%~1%C_0%
echo.
exit /b 0

:cmd_help
call :banner
echo  %C_HL%Usage:%C_0%  kiln COMMAND [ARGUMENT]
echo.
echo   %C_AC%status%C_0%                  what is installed, downloaded and running
echo   %C_AC%doctor%C_0% [--no-inference] [--json]
echo                           check the setup, clients, chat and tool calling
echo   %C_AC%switch%C_0% [VARIANT ^| --back ^| --cancel] [--no-mtp] [--quant NAME]
echo                           list installed models or switch after replies finish
echo   %C_AC%optimize%C_0% [--reset ^| --restore]
echo                           show or forget working windows, or restore a build
echo   %C_AC%share%C_0% [--json]          a report of the speeds the benchmark (b in
echo                           kiln tui) measured, with a link to post it for
echo                           others; sends nothing itself
echo   %C_AC%setup%C_0%                   one-time: llama.cpp, cloudflared, models\
echo   %C_AC%update%C_0%                  upgrade llama.cpp, needed for MTP
echo   %C_AC%get%C_0%   [VARIANT^|both]    download weights; no argument takes the
echo                           build this GPU is sized for
echo   %C_AC%rm%C_0%    VARIANT [--yes]   delete a model's files, after asking; a head
echo                           or projector another model on disk uses is kept
echo   %C_AC%start%C_0% [VARIANT]         serve a model; no argument opens the picker
echo                           add %C_AC%--no-mtp%C_0% to trade the MTP head for a
echo                           larger context window ^(slower generation^)
echo   %C_AC%default%C_0% [VARIANT^|none]  the model Enter picks in that picker; no
echo                           argument shows it, %C_AC%none%C_0% goes back to
echo                           kiln's own pick
echo   %C_AC%slots%C_0% [N]               how many conversations the server runs at once,
echo                           in one shared window, so subagents do not wait
echo                           their turn; no argument shows it and what kiln
echo                           suggests here, %C_AC%1%C_0% is one at a time
echo   %C_AC%stop%C_0%                    stop the server and the tunnel
echo   %C_AC%key%C_0%   [show^|rotate^|set] manage the API key
echo   %C_AC%hardware%C_0%                what this GPU can run, and at what context
echo   %C_AC%cursor%C_0%                  point Cursor at the model and keep it there across
echo                           restarts ^(%C_AC%--off%C_0% to undo, %C_AC%--status%C_0%, %C_AC%--print%C_0%,
echo                           %C_AC%--url URL%C_0% for a tunnel of your own^)
echo   %C_AC%opencode%C_0%                list the local models in OpenCode on this machine;
echo                           each start then moves it to the model served
echo                           %C_AC%--print%C_0% to preview, %C_AC%--remove%C_0% to undo,
echo                           %C_AC%--url URL%C_0% to pin the server address
echo   %C_AC%pi%C_0%                      the same for pi
echo                           ^(the same %C_AC%--print%C_0%, %C_AC%--remove%C_0% and %C_AC%--url%C_0%^)
echo   %C_AC%judge%C_0% [test^|start^|stop] a local allow / ask / deny check on each tool
echo                           call, for OpenCode's auto-approve; off until
echo                           %C_AC%kiln enable judge%C_0%. %C_AC%test%C_0% scores the model served
echo   %C_AC%self-update%C_0%             update kiln itself to the newest release
echo                           %C_AC%--main%C_0% to follow every change on main,
echo                           %C_AC%--release%C_0% to go back to releases,
echo                           %C_AC%--check%C_0% to only report what is available
echo   %C_AC%tui%C_0%                     full-screen app, with an interactive benchmark
echo                           ^(the default: kiln with no command does this^)
echo   %C_AC%bench%C_0%                   quant speed and throughput sweep
echo   %C_AC%quality%C_0%                 KL-divergence of each quant vs Q8_0
echo   %C_AC%clean%C_0%                   reclaim disk from superseded GGUFs
echo   %C_AC%path%C_0%  [--remove]        put kiln on PATH, so it runs from any folder
echo                           ^(setup does this; %C_AC%--remove%C_0% undoes it^)
echo   %C_AC%features%C_0%                which features are on, and what each one is
echo   %C_AC%enable%C_0%  NAME            turn a feature on
echo   %C_AC%disable%C_0% NAME            turn one off: its commands, its rows on the
echo                           status board and its keys in kiln tui go with it
echo.
echo  %C_HL%Variants:%C_0%
echo   %C_AC%qwen4-35b%C_0%               Qwen4-35B-A3B: MoE, 3B active, MTP, vision,
echo   %C_AC%qwen4-35b-ablit%C_0%         stock or abliterated. kiln's pick on NVIDIA
echo                           cards of 32 GB and up. Needs llama.cpp b13005+.
echo   %C_AC%base ablit 9b 4b%C_0%        Qwen3.8: 27B, 27B abliterated, 9B and 4B
echo                           distills. kiln's pick on smaller cards.
echo   %C_AC%gemma-31b gemma-26b%C_0%     Gemma 4: 31B dense, 26B-A4B MoE, 12B and
echo   %C_AC%gemma-12b gemma-e4b%C_0%     E4B. Opt-in. Needs llama.cpp b11059+.
echo   %C_AC%inkling-mini%C_0%            Inkling 2 Mini: 26B MoE, 3.4B active, 24 GB
echo   %C_AC%inkling-mini-ablit%C_0%      and up on NVIDIA, stock or abliterated. Opt-in.
echo                           Needs llama.cpp b12942+.
echo   %C_AC%glimmer-30b%C_0%             Muse Glimmer 1.5: 30B dense, DFlash drafter,
echo                           vision, 24 GB and up. Opt-in. Needs llama.cpp
echo                           b13489+.
echo.
echo  %C_MU%With no command, kiln opens the TUI.%C_0%
echo  %C_MU%kiln status prints the status board.%C_0%
echo  %C_MU%If the TUI cannot start, kiln prints the board instead.%C_0%
echo  %C_MU%Set NO_COLOR=1 to disable colour.%C_0%
echo.
exit /b 0
