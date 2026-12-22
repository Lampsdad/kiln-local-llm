@echo off
:: sweep.bat bench    speed: quant, ubatch, KV precision and depth
:: sweep.bat quality  each quant's KL-divergence against Q8_0
:: of Qwen3.8-27B on this machine. The steps are in
:: kiln\features\sweep.py; the server stop and the pause stay here.
setlocal
cd /d "%~dp0..\.."

call "%~dp0lib_python.bat"
if not defined PY_EXE (
    echo  %C_ERR%Python not found.%C_0% kiln %~1 needs it.
    echo  Install Python 3.8+ from https://python.org
    pause & exit /b 1
)
%PY_EXE% "%~dp0..\..\kiln\__main__.py" sweep %~1 windows check
if errorlevel 1 (
    pause
    exit /b 1
)

echo Stopping any running llama-server to free VRAM...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kiln_server.ps1" -Port 8080 -Stop >nul 2>&1
%PY_EXE% "%~dp0..\..\kiln\__main__.py" sweep %~1 windows
set "RC=%errorlevel%"
pause
exit /b %RC%
