@echo off
:: ============================================================
::  Sets PY_EXE to a Python that actually runs, or leaves it
::  undefined. Called, not run:   call "%~dp0lib_python.bat"
::
::  "python" on a stock Windows can be the App Execution Alias
::  stub that opens the Store and prints nothing, so check that it
::  answers.
::
::  The .exe is named: pyenv-win puts a python.bat first on PATH, and
::  a batch file run without call never comes back, so kiln ended
::  there without a word.
::
::  %PY_EXE% must be used UNQUOTED inside a for/f backquote: cmd
::  re-parses that command line, and a quoted program name followed
::  by further quoted arguments breaks the re-parse silently -- no
::  error, no output. This only ever yields a bare name, so that is
::  safe.
:: ============================================================
set "PY_EXE="
for %%P in (python.exe python3.exe py.exe) do (
    if not defined PY_EXE (
        %%P -c "import sys" >nul 2>&1 && set "PY_EXE=%%P"
    )
)
exit /b 0
