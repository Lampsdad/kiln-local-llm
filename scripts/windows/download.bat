@echo off
:: Download a build's weights, MTP head and vision projector, sized to
:: this machine. Argument 1 is the variant ("base", "9b", ...); without
:: it, the user is asked. launch.bat supplies it. The steps are in
:: kiln\core\download.py; the pause stays here, where it always was.
setlocal
cd /d "%~dp0..\.."

call "%~dp0lib_python.bat"
if not defined PY_EXE (
    echo  ERROR: Python not found. Install Python 3.8+ from https://python.org
    pause & exit /b 1
)
%PY_EXE% "%~dp0..\..\kiln\__main__.py" download windows "%~1"
:: 2: the user stopped for lack of space, with no pause.
if errorlevel 2 exit /b 1
if errorlevel 1 (
    pause
    exit /b 1
)
pause
exit /b 0
