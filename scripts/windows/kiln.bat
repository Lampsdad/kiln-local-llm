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
:: Where kiln was typed: a relative --config or --db is meant from there.
set "KILN_CWD=!CD!"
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
::    kiln get [VARIANT|both] [--dry-run] [--yes]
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

set "CMD=%~1"
set "ARG=%~2"
set "ARG2=%~3"

if not defined CMD        goto :cmd_default
if defined ARG call :check_args
if defined ARG if errorlevel 2 exit /b 1
if defined ARG if errorlevel 1 exit /b 0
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

:: :check_args  Answers --help for the verbs read here, and refuses an
:: argument to one that takes none: `kiln stop --help` once stopped the
:: server. errorlevel 1 after printing help, 2 after refusing. The verbs
:: Python reads answer --help themselves.
:check_args
set "USE="
for %%V in (status setup update stop hardware hw bench quality clean) do if /I "%CMD%"=="%%V" set "USE=%%V"
set "TAKES_NONE=%USE%"
for %%V in (rm remove delete) do if /I "%CMD%"=="%%V" set "USE=rm VARIANT [--yes|--dry-run]"
for %%V in (start run) do if /I "%CMD%"=="%%V" set "USE=start [VARIANT] [--no-mtp]"
if /I "%CMD%"=="default" set "USE=default [VARIANT|none]"
if /I "%CMD%"=="slots" set "USE=slots [N]"
if /I "%CMD%"=="path" set "USE=path [--remove]"
if /I "%CMD%"=="key" set "USE=key [show|rotate|set KEY]"
if not defined USE exit /b 0
set "ASKED="
if /I "%ARG%"=="--help" set "ASKED=1"
if /I "%ARG%"=="-h" set "ASKED=1"
if "%ARG%"=="/?" set "ASKED=1"
if /I "%CMD%"=="key" if /I "%ARG2%"=="--help" set "ASKED=1"
if /I "%CMD%"=="key" if /I "%ARG2%"=="-h" set "ASKED=1"
if /I "%CMD%"=="key" if "%ARG2%"=="/?" set "ASKED=1"
if not defined ASKED if not defined TAKES_NONE exit /b 0
if not defined ASKED echo  %C_ERR%kiln %TAKES_NONE% takes no arguments.%C_0%
echo  %C_HL%Usage:%C_0%  kiln !USE!
if not defined ASKED exit /b 2
echo  kiln help says what each command does.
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
:: kiln\core\board.py prints it. Without Python, what a batch file can say.
call "%~dp0lib_python.bat"
set "BOARD_COLOR="
if defined ESC set "BOARD_COLOR=--color"
if defined PY_EXE %PY_EXE% "%~dp0..\..\kiln\__main__.py" board windows %BOARD_COLOR% && exit /b 0
set "ST_NEXT="
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kiln_server.ps1" -Port 8080 >nul 2>&1
if errorlevel 1 (
    set "ST_NEXT=start"
    echo   server         stopped
) else echo   server         running
if not exist "models\*.gguf" set "ST_NEXT=get"
for %%F in ("models\*.gguf") do echo   on disk        %%~nxF
if not exist "%BINARY%" (
    set "ST_NEXT=setup"
    echo   llama.cpp      not installed
) else echo   llama.cpp      installed
echo.
if defined ST_NEXT echo  %C_HL%Next:%C_0%  %C_AC%kiln %ST_NEXT%%C_0%
if defined ST_NEXT echo.
exit /b 0

:banner
echo.
if defined ESC <nul set /p "=%C_AC%%C_B%"
type "%~dp0..\banner.txt"
if defined ESC <nul set /p "=%C_0%"
echo.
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

:: get [VARIANT|both] [--dry-run] [--yes], in any order. --yes takes
:: every default, as kiln tui does: the prompts read an empty stdin.
:cmd_get
set "WANT="
set "PREVIEW="
set "ASK="
:get_args
if "%~2"=="" goto :get_go
if /I "%~2"=="--help" goto :get_help
if /I "%~2"=="-h" goto :get_help
if /I "%~2"=="help" goto :get_help
if "%~2"=="/?" goto :get_help
set "GOT="
if /I "%~2"=="--dry-run" (set "GOT=1" & set "PREVIEW=--dry-run")
if /I "%~2"=="--yes" (set "GOT=1" & set "ASK=no")
if /I "%~2"=="-y" (set "GOT=1" & set "ASK=no")
if not defined GOT if defined WANT goto :get_usage
if not defined GOT set "WANT=%~2"
if "!WANT:~0,1!"=="-" goto :get_usage
:: /2: a bare shift would move %0, and %~dp0 with it.
shift /2
goto :get_args

:get_usage
echo Usage: kiln get [VARIANT^|both] [--dry-run] [--yes]
exit /b 1

:get_help
call :need_python "to download."
if errorlevel 1 exit /b 1
%PY_EXE% "%~dp0..\..\kiln\__main__.py" download windows --help
exit /b %errorlevel%

:: The exits stay out of any if-block: errorlevel inside a block is read
:: when the block is parsed, before the call runs.
:get_go
if defined PREVIEW goto :get_preview
if /I "%WANT%"=="both" goto :get_both
call :download "%WANT%"
exit /b %errorlevel%

:download
if defined ASK (call "%~dp0download.bat" "%~1" <nul) else call "%~dp0download.bat" "%~1"
exit /b %errorlevel%

:get_preview
call :need_python "to preview a download."
if errorlevel 1 exit /b 1
%PY_EXE% "%~dp0..\..\kiln\__main__.py" download windows "%WANT%" --dry-run
exit /b %errorlevel%

:get_both
:: Stock first on purpose: it brings down the MTP head and the
:: vision projector, which the abliterated run then finds already
:: present and skips. The other order costs the same but reads as
:: if the second download were mysteriously smaller.
call :step "1 of 2   Qwen3.8-27B -- weights, MTP head, vision projector"
call :download base
if errorlevel 1 exit /b 1
call :step "2 of 2   Qwen3.8-27B abliterated -- weights only"
call :download ablit
exit /b %errorlevel%

:cmd_start
if not defined ARG goto :start_default
call "%~dp0start.bat" %2 %3 %4 %5
exit /b %errorlevel%

:start_default
call "%~dp0launch.bat"
exit /b %errorlevel%

:: No pause, unlike cleanup.bat: kiln tui runs this too, with --yes.
:cmd_rm
call :need_python "to delete a model."
if errorlevel 1 exit /b 1
%PY_EXE% "%~dp0..\..\kiln\__main__.py" tools rm windows %2 %3 %4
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
if defined ARG if /I not "%ARG%"=="show" (
    echo  %C_ERR%Usage:%C_0% kiln key [show^|rotate^|set KEY]
    exit /b 1
)

call "%~dp0lib_api_key.bat"
if errorlevel 1 exit /b 1
echo.
echo  %C_MU%API key -- paste into Cursor's OpenAI API Key field%C_0%
echo.
:: !API_KEY!, not %API_KEY%: a key of your own may hold an & or a |,
:: which cmd would run or eat.
echo    %C_HL%!API_KEY!%C_0%
echo.
if defined API_KEY_PRIVATE echo  %C_MU%Stored in api_key.txt, readable only by %USERNAME%.%C_0%
if not defined API_KEY_PRIVATE call :key_not_private
echo.
exit /b 0

:key_not_private
echo  %C_WARN%api_key.txt could not be made private: other accounts on this PC%C_0%
echo  %C_WARN%may be able to read it.%C_0%
exit /b 0

:key_rotate
del "api_key.txt" >nul 2>&1
:: Read-only, or held open. The old key would be read back as the new one.
if exist "api_key.txt" (
    echo  %C_ERR%api_key.txt could not be deleted, so the key is still the old one.%C_0%
    echo  Check that it is not read-only or open in another program.
    exit /b 1
)
call "%~dp0lib_api_key.bat"
if errorlevel 1 exit /b 1
echo.
echo   %C_OK%new key%C_0%  %C_HL%!API_KEY!%C_0%
echo   %C_WARN%Update it in Cursor, then restart the server to load it.%C_0%
if not defined API_KEY_PRIVATE call :key_not_private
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
:: No quotes round this one: the line has its own, and they protect an &.
set KILN_RAW=%*
if not defined KILN_NEWKEY (
    echo  %C_ERR%Usage:%C_0% kiln key set "YOUR-KEY"
    echo  The key is empty, so there is nothing to set.
    endlocal
    exit /b 1
)
:: With no quotes, cmd cuts a key at a space, a comma or an = sign.
if not "%~4"=="" (
    echo  %C_ERR%kiln key set takes one key.%C_0% Put quotes around one with spaces: kiln key set "KEY"
    endlocal
    exit /b 1
)
:: Your own passphrase instead of the generated one. llama-server
:: compares it byte for byte, while HTTP clients, kiln's own among them,
:: drop a space at either end and send an accented letter in an encoding
:: of their own, so exit 3 refuses both.
:: PowerShell takes the key from its environment, never from the
:: command line, so cmd does no quoting of it. The file is written as
:: UTF-8 without a byte order mark or a newline, read back, and
:: compared case-sensitively (-cne). Exit 2 means a double quote,
:: which cmd cannot pass reliably.
:: Exit 4: cmd drops an = sign, a comma or a semicolon that ends an unquoted
:: key, and most base64 keys end in one. A quoted key ends in its quote.
powershell -NoProfile -Command "if ($env:KILN_RAW -match '[=,;]\s*$') { exit 4 }; if ($env:KILN_NEWKEY.Contains([char]34)) { exit 2 }; if ($env:KILN_NEWKEY -cmatch '^ | $|[^ -~]') { exit 3 }; [IO.File]::WriteAllText($env:KILN_KEYFILE, $env:KILN_NEWKEY, (New-Object Text.UTF8Encoding $false)); if ([IO.File]::ReadAllText($env:KILN_KEYFILE) -cne $env:KILN_NEWKEY) { exit 1 }"
if errorlevel 4 (
    echo  %C_ERR%cmd drops an = sign at the end of a key.%C_0% Put quotes around it: kiln key set "KEY"
    endlocal
    exit /b 1
)
if errorlevel 3 (
    echo  %C_ERR%A key has to be plain ASCII letters, digits and signs, with no space at either end.%C_0%
    endlocal
    exit /b 1
)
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
:: Makes the file private, as for a key kiln made.
call "%~dp0lib_api_key.bat"
echo.
echo   %C_OK%key set%C_0%
echo   %C_WARN%Restart the server to load it.%C_0%
if not defined API_KEY_PRIVATE call :key_not_private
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
call :make_key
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
call :make_key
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
call :make_key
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
call "%~dp0sweep.bat" bench
exit /b %errorlevel%

:cmd_quality
call :need_feature BENCH bench
if errorlevel 1 exit /b 1
call "%~dp0sweep.bat" quality
exit /b %errorlevel%

:: kiln features lists them; kiln enable NAME / kiln disable NAME switch
:: one, in .kiln\config.json (kiln\core\features.py).
:cmd_features
call :need_python "to switch features."
if errorlevel 1 exit /b 1
:: Python knows the verb by its lower-case name only.
for %%V in (features enable disable) do if /I "%CMD%"=="%%V" set "CMD=%%V"
%PY_EXE% "%~dp0..\..\kiln\__main__.py" %CMD% %2 %3
if errorlevel 1 exit /b %errorlevel%
:: disable tunnel --help has turned nothing off.
if not "%~3"=="" exit /b 0
if /I not "%CMD% %~2"=="disable tunnel" exit /b 0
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

:: :make_key  api_key.txt, if there is none yet. Not when they ask for
:: help, which changes nothing. No arguments: call would answer a /?.
:make_key
if /I "!ARG!"=="--help" exit /b 0
if /I "!ARG!"=="-h" exit /b 0
if /I "!ARG2!"=="--help" exit /b 0
if /I "!ARG2!"=="-h" exit /b 0
call "%~dp0lib_api_key.bat"
exit /b %errorlevel%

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
echo   %C_AC%get%C_0%   [VARIANT^|both] [--dry-run] [--yes]
echo                           download weights or preview the files and size;
echo                           %C_AC%--yes%C_0% takes every default without asking
echo   %C_AC%rm%C_0%    VARIANT [--yes^|--dry-run]
echo                           preview with --dry-run, or delete files; a head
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
