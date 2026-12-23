@echo off
:: Free disk space: superseded GGUFs, deleted only when DELETE is typed.
:: The steps are in kiln\core\tools.py; the pause stays here. %~d0 is the
:: drive the free space is reported for.
setlocal
cd /d "%~dp0..\.."

call "%~dp0lib_python.bat"
if not defined PY_EXE (
    echo  %C_ERR%Python not found.%C_0% kiln needs it to reclaim disk space.
    echo  Install Python 3.8+ from https://python.org
    pause & exit /b 1
)
%PY_EXE% "%~dp0..\..\kiln\__main__.py" tools clean windows %~d0
pause
exit /b 0
