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
::  from kiln\core\hardware.py. The menu's words are in
::  kiln\core\menus.py, shared with kiln get's menu.
:: ============================================================

set "PICK=%~1"
if defined PICK goto :resolve

:menu
:: The menu, from kiln\core\menus.py: a line T|TEXT is shown, and
:: V|NAME=VALUE is set. COUNT choices, the Nth being model IDn; the
:: model this machine is sized for, REC_FAMILY; and the user's own
:: default (kiln default), DEFAULT_MODEL, where one is saved.
set "COUNT="
set "REC_FAMILY="
set "DEFAULT_MODEL="
call "%~dp0lib_python.bat"
if defined PY_EXE for /f "usebackq tokens=1,* delims=|" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" board picker 2^>nul`) do if "%%A"=="V" (set "%%B") else echo(%%B
if not defined COUNT goto :two_builds
set "CHOICES=1-%COUNT%"

:: Enter picks the user's own default, or else the recommended build.
:ask
set "SEL="
set "ENTER=recommended"
if defined DEFAULT_MODEL set "ENTER=%DEFAULT_MODEL%, your default"
set /p SEL="Enter choice [%CHOICES%, Q] (default=%ENTER%): "
if not defined SEL (
    set "PICK=%DEFAULT_MODEL%"
    if not defined PICK set "PICK=%REC_FAMILY%"
    if not defined PICK set "PICK=base"
)
if /I "!SEL!"=="Q" exit /b 0
for /L %%N in (1,1,%COUNT%) do if "!SEL!"=="%%N" set "PICK=!ID%%N!"
if not defined PICK (
    echo.
    echo  Not a choice. Try again.
    echo.
    goto :menu
)
goto :resolve

:: Without Python, or with one too old to run kiln: the two builds
:: lib_variants.bat knows by itself, under the numbers they always have.
:two_builds
call :probe base HAVE_base
call :probe ablit HAVE_ablit
for %%V in (base ablit) do (
    set "S_%%V=not downloaded"
    if defined HAVE_%%V set "S_%%V=installed: !HAVE_%%V!"
)
echo ============================================================
echo  Which model do you want to serve?
echo ============================================================
echo.
echo  kiln needs Python 3.8 or newer to list every model, and to
echo  download one. Without it, it can start these two:
echo.
echo    [3] Qwen3.8-27B
echo        %S_base%
echo    [4] Qwen3.8-27B abliterated
echo        %S_ablit%
echo.
echo    [Q] quit
echo.
set "COUNT=4"
set "CHOICES=3, 4"
for %%N in (1 2) do set "ID%%N="
set "ID3=base"
set "ID4=ablit"
goto :ask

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
