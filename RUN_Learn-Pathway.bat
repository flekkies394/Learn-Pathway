@echo off
setlocal
title Learn-Pathway
cd /d "%~dp0"
if not exist ".venv-build\Scripts\pythonw.exe" goto :nobuild
start "" ".venv-build\Scripts\pythonw.exe" Learn-Pathway.pyw
goto :eof
:nobuild
echo Run BUILD_WINDOWS_EXE.bat first (it prepares the libraries).
pause
