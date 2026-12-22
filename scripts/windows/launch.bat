@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0..\.."

:: ============================================================
::  Model picker.
::
::    launch.bat            interactive menu
::    launch.bat qwen4-35b  Qwen4-35B-A3B, no prompt (and
::                          qwen4-35b-ablit, its abliterated build)
::    launch.bat base       stock Qwen3.8-27B
::    launch.bat ablit      abliterated build, no prompt
::    launch.bat 9b         Qwen3.8-9B distill
::    launch.bat 4b         Qwen3.8-4B distill
::    launch.bat gemma-26b  Gemma 4 26B-A4B (and gemma-31b,
::                          gemma-12b, gemma-e4b)
::    launch.bat inkling-mini  Inkling 2 Mini (and inkling-mini-ablit,
::                          its abliterated build)
::    launch.bat glimmer-30b  Muse Glimmer 1.5 30B
::
::  All builds use the same port, and start.bat kills any running
::  server before starting -- so this switches between them rather
::  than running several. What actually changes is the weights
::  file and the --alias Cursor sees.
::
::  The two 27B builds share the MTP head and vision projector;
::  the distills have neither. Each Gemma 4 build has its own.
::  The two Inkling 2 Mini builds share a projector and have no MTP
::  head. The two Qwen4 builds share Qwen4's own MTP heads and
::  projector. Muse Glimmer has a DFlash drafter in place of an MTP
::  head, and a projector.
::
::  Variant definitions live in lib_variants.bat, which reads them
::  from kiln\core\hardware.py.
:: ============================================================

set "PICK=%~1"
if defined PICK goto :resolve

:menu
:: Which build suits this machine? Marked in the menu so the user
:: is not left comparing their card against a table in the README.
set "REC_FAMILY="
set "TIER_LABEL="
call "%~dp0lib_python.bat"
if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" hardware --recommend 2^>nul`) do set "%%A=%%B"

:: The quant of each model on disk, as HAVE_<id>. Without Python only the
:: two 27B builds have a name to look for.
for /f "delims==" %%V in ('set HAVE_ 2^>nul') do set "%%V="
if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" board quants 2^>nul`) do set "%%A=%%B"
if not defined PY_EXE call :probe base HAVE_base
if not defined PY_EXE call :probe ablit HAVE_ablit

:: The MTP head and the vision projector serve both 27B variants,
:: so whichever you fetch first pays for them and the second is
:: weights-only. Say which case you are in rather than quoting a
:: number that is wrong half the time.
set "SHARED= + ~4 GB shared MTP/vision"
if exist "models\mtp-Qwen3.8-27B-*.gguf" if exist "models\mmproj-*.gguf" set "SHARED="

set "N=0"
for %%S in ("36-52 GB" "39-62 GB" "20 GB!SHARED!" "21 GB!SHARED!" "6-10 GB" "3-5 GB" "11-35 GB" "10-28 GB" "4-14 GB" "4-9 GB" "18-29 GB" "18-29 GB" "16-19 GB") do (
    set /a N+=1
    set "S!N!=not downloaded, ~%%~S"
)
:: Menu order: the Nth name is choice N.
set "N=0"
set "HAVE_ANY="
for %%P in (qwen4-35b qwen4-35b-ablit base ablit 9b 4b gemma-31b gemma-26b gemma-12b gemma-e4b inkling-mini inkling-mini-ablit glimmer-30b) do (
    set /a N+=1
    set "ID!N!=%%P"
    if defined HAVE_%%P (
        set "S!N!=installed: !HAVE_%%P!"
        set "HAVE_ANY=1"
    )
)

set "M1= " & set "M2= " & set "M3= " & set "M4= " & set "M5= " & set "M6= "
if "%REC_FAMILY%"=="qwen4-35b" set "M1=*"
if "%REC_FAMILY%"=="base"  set "M3=*"
if "%REC_FAMILY%"=="ablit" set "M4=*"
if "%REC_FAMILY%"=="9b"    set "M5=*"
if "%REC_FAMILY%"=="4b"    set "M6=*"

echo ============================================================
echo  Which model do you want to serve?
if defined TIER_LABEL echo  This machine: %TIER_LABEL%
echo ============================================================
echo.
echo     Qwen4 -- Qwen's newest, released 2026-12-03. Both builds
echo     have an MTP head and vision, and need llama.cpp b13005 or
echo     newer.
echo.
echo  %M1% [1] Qwen4-35B-A3B
echo        %S1%
echo        mixture of experts, 3B active; 32 GB and up
echo        Cursor model name: qwen4-35b-a3b
echo.
echo  %M2% [2] Qwen4-35B-A3B abliterated
echo        %S2%
echo        OpenUncensored's ablation, with refusals removed and no
echo        safety evaluation
echo        Cursor model name: qwen4-35b-a3b-abliterated
echo.
echo     Qwen3.8 -- a dense 27B, and two small distills for smaller
echo     cards.
echo.
echo  %M3% [3] Qwen3.8-27B
echo        %S3%
echo        stock Qwen release; refusal behaviour intact
echo        Cursor model name: qwen3.8-27b
echo.
echo  %M4% [4] Qwen3.8-27B abliterated
echo        %S4%
echo        huihui-ai ablation of the same unsloth quants, with
echo        refusals removed and no safety evaluation
echo        Cursor model name: qwen3.8-27b-abliterated
echo.
echo  %M5% [5] Qwen3.8-9B distill
echo        %S5%
echo        third-party distillation of Qwen3.8-2.4T into the
echo        Qwen3.5-9B architecture; text-only, no MTP
echo        Cursor model name: qwen3.8-9b
echo.
echo  %M6% [6] Qwen3.8-4B distill
echo        %S6%
echo        the same, at 4B; for 8 GB cards
echo        Cursor model name: qwen3.8-4b
echo.
echo     Gemma 4 -- Google's open models. kiln never picks these on
echo     its own; each has its own MTP head and vision projector and
echo     needs llama.cpp b11059 or newer.
echo.
echo    [7] Gemma 4 31B
echo        %S7%
echo        dense; the quality pick for 32 GB and up
echo        Cursor model name: gemma-4-31b
echo.
echo    [8] Gemma 4 26B-A4B
echo        %S8%
echo        mixture of experts, 3.8B active; fast, fits 24 GB
echo        Cursor model name: gemma-4-26b-a4b
echo.
echo    [9] Gemma 4 12B
echo        %S9%
echo        dense; for 12-16 GB cards
echo        Cursor model name: gemma-4-12b
echo.
echo   [10] Gemma 4 E4B
echo        %S10%
echo        small and quick, but weak at tool calls
echo        Cursor model name: gemma-4-e4b
echo.
echo     Inkling 2 Mini -- Thinking Machines' open model, new on
echo     2026-11-20. Also never picked on its own; it has vision, no
echo     MTP head, and needs llama.cpp b12942 or newer.
echo.
echo   [11] Inkling 2 Mini
echo        %S11%
echo        mixture of experts, 3.4B active; 24 GB and up
echo        Cursor model name: inkling-2-mini
echo.
echo   [12] Inkling 2 Mini abliterated
echo        %S12%
echo        mrfakename's ablation of the same ggml-org quants, with
echo        refusals removed and no safety evaluation
echo        Cursor model name: inkling-2-mini-abliterated
echo.
echo     Muse Glimmer 1.5 -- Meta's open model, new on 2026-12-18.
echo     Also never picked on its own; it has vision and a DFlash
echo     drafter in place of an MTP head, and needs llama.cpp b13489
echo     or newer.
echo.
echo   [13] Muse Glimmer 1.5 30B
echo        %S13%
echo        dense, trained for 4 bits; 24 GB and up
echo        Cursor model name: muse-glimmer-1.5-30b
echo.
echo    [Q] quit
echo.
if defined REC_FAMILY echo    * = fits this machine best
echo.

if not defined HAVE_ANY (
    echo  Nothing downloaded yet -- picking one will fetch it.
    echo.
)

set "SEL="
:: The user's own default (kiln default), where one is saved, is what
:: Enter picks. With none, the prompt and the pick are as they were.
set "DEFAULT_MODEL="
if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" tools default windows --kv 2^>nul`) do if "%%A"=="DEFAULT_MODEL" set "DEFAULT_MODEL=%%B"
set "ENTER=recommended"
if defined DEFAULT_MODEL set "ENTER=%DEFAULT_MODEL%, your default"
set /p SEL="Enter choice [1-13, Q] (default=%ENTER%): "
if not defined SEL (
    set "PICK=%DEFAULT_MODEL%"
    if not defined PICK set "PICK=%REC_FAMILY%"
    if not defined PICK set "PICK=base"
)
if /I "!SEL!"=="Q" exit /b 0
for /L %%N in (1,1,13) do if "!SEL!"=="%%N" set "PICK=!ID%%N!"
if not defined PICK (
    echo.
    echo  Not a choice. Try again.
    echo.
    goto :menu
)

:resolve
call "%~dp0lib_variants.bat" "%PICK%"
if errorlevel 1 (
    echo  ERROR: unknown variant "%PICK%" -- see kiln help for the list.
    pause & exit /b 1
)

:: ---- present? ----------------------------------------------
call :probe "%V_ID%" HAVE
if defined HAVE goto :go

echo.
echo  %V_LABEL% is not downloaded yet.
echo.
choice /C YN /M "Download it now"
if errorlevel 2 exit /b 0

call "%~dp0download.bat" "%V_ID%"

:: Re-probe rather than trusting the exit code: the download
:: script offers a "continue anyway" path past its free-space
:: check, and a cancelled fetch there still returns 0.
call :probe "%V_ID%" HAVE
if not defined HAVE (
    echo.
    echo  No %V_LABEL% weights in models\ -- the download did not finish.
    pause & exit /b 1
)

:go
echo.
echo  Launching %V_LABEL% (%HAVE%)...
echo.
call "%~dp0start.bat" "%V_ID%"
exit /b %errorlevel%

:: ------------------------------------------------------------
:: :probe <variant-id> <out-var>
:: Sets <out-var> to the best quant present for that variant, or
:: clears it. The ladder comes from the registry, in the same
:: order start.bat picks, so the menu reports the quant that would
:: actually load.
::
:: Uses a nested call rather than reading V_* directly: the caller may
:: already hold another variant, so it must not clobber V_PREFIX in
:: place.
:probe
setlocal
call "%~dp0lib_variants.bat" "%~1" >nul 2>&1
set "FOUND="
for %%Q in (%V_QUANTS%) do (
    if not defined FOUND (
        if exist "models\%V_PREFIX%-%%Q%V_SPLIT%.gguf" call :has_bytes "models\%V_PREFIX%-%%Q%V_SPLIT%.gguf" && set "FOUND=%%Q"
    )
)
endlocal & set "%~2=%FOUND%"
exit /b 0

:: :has_bytes <file>  errorlevel 0 when it is not empty. cmd gives a
:: symlink's own size, 0, so one counts as not empty.
:has_bytes
if not "%~z1"=="0" exit /b 0
set "ATTR=%~a1"
if not "%ATTR:l=%"=="%ATTR%" exit /b 0
exit /b 1
