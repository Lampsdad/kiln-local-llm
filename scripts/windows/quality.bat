@echo off
:: The quality cost of each Qwen3.8-27B quant on your own copies of the
:: files: KL-divergence against Q8_0. The steps are in kiln\features\sweep.py;
:: the server stop and the pause stay here.
setlocal
cd /d "%~dp0..\.."

call "%~dp0lib_python.bat"
if not defined PY_EXE (
    echo  %C_ERR%Python not found.%C_0% kiln needs it to measure quant quality.
    echo  Install Python 3.8+ from https://python.org
    pause & exit /b 1
)
%PY_EXE% "%~dp0..\..\kiln\__main__.py" sweep quality windows check
if errorlevel 1 (
    pause
    exit /b 1
)

echo Stopping any running llama-server to free VRAM...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kiln_server.ps1" -Port 8080 -Stop >nul 2>&1
%PY_EXE% "%~dp0..\..\kiln\__main__.py" sweep quality windows
set "RC=%errorlevel%"
pause
exit /b %RC%
