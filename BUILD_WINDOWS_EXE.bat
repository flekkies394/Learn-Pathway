@echo off
setlocal
title Learn-Pathway - build the Windows program and installer
cd /d "%~dp0"
echo.
echo  ===========================================================================
echo    Learn-Pathway - build the Windows program and its installer
echo    First build: about 10-20 minutes. Rebuilds: a few minutes.
echo  ===========================================================================
echo.

if not exist "Learn-Pathway.spec" goto :notextracted
if not exist "src\pathways\pipeline.py" goto :notextracted

echo  [1/6] Looking for Python 3.10, 3.11 or 3.12 (64-bit)...
set "PY="
call :trylauncher 3.11
call :trylauncher 3.12
call :trylauncher 3.10
if not defined PY call :trypath "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined PY call :trypath "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY call :trypath "%ProgramFiles%\Python311\python.exe"
if not defined PY call :trypath "%ProgramFiles%\Python312\python.exe"
if defined PY goto :havepython
echo        No suitable Python found. Trying to install Python 3.11 automatically...
where winget >nul 2>nul
if errorlevel 1 goto :nopython
winget install -e --id Python.Python.3.11 --scope user --silent --accept-package-agreements --accept-source-agreements
call :trypath "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined PY goto :nopython
:havepython
echo        Using: %PY%

echo.
echo  [2/6] Preparing the build environment (.venv-build)...
if exist ".venv-build\Scripts\python.exe" ".venv-build\Scripts\python.exe" -c "import sys" >nul 2>nul
if exist ".venv-build\Scripts\python.exe" if errorlevel 1 rmdir /s /q ".venv-build"
if not exist ".venv-build\Scripts\python.exe" %PY% -m venv .venv-build
if not exist ".venv-build\Scripts\python.exe" goto :failed
set "VPY=.venv-build\Scripts\python.exe"

echo.
echo  [3/6] Installing libraries...
fc /b "requirements-desktop.txt" ".venv-build\installed-requirements.txt" >nul 2>nul
if not errorlevel 1 goto :libsdone
"%VPY%" -m pip install --disable-pip-version-check --upgrade pip
"%VPY%" -m pip install --disable-pip-version-check --prefer-binary -r requirements-desktop.txt
if errorlevel 1 goto :failed
"%VPY%" -m pip install --disable-pip-version-check --prefer-binary -r requirements-optional.txt
if errorlevel 1 echo        PM4Py could not be installed. Continuing - formal process models will be skipped.
copy /y "requirements-desktop.txt" ".venv-build\installed-requirements.txt" >nul
goto :libsready
:libsdone
echo        Libraries already installed - skipped.
:libsready

echo.
echo  [4/6] Checking that Learn-Pathway starts correctly...
"%VPY%" -c "import sys; sys.path[:0]=['src','.']; import tkinter, pathways.pipeline, desktop.charts, desktop.app, desktop.runner; print('       OK: all Learn-Pathway modules load')"
if errorlevel 1 goto :failed

echo.
echo  [5/6] Building Learn-Pathway.exe...
"%VPY%" -m PyInstaller --noconfirm Learn-Pathway.spec
if errorlevel 1 goto :failed
if not exist "dist\Learn-Pathway\Learn-Pathway.exe" goto :failed
echo        SUCCESS: dist\Learn-Pathway\Learn-Pathway.exe

echo.
echo  [6/6] Creating the installer with Inno Setup...
set "ISCC="
call :tryiscc "%ProgramFiles%\Inno Setup 7\ISCC.exe"
call :tryiscc "%ProgramFiles(x86)%\Inno Setup 7\ISCC.exe"
call :tryiscc "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
call :tryiscc "%ProgramFiles%\Inno Setup 6\ISCC.exe"
call :tryiscc "%LOCALAPPDATA%\Programs\Inno Setup 7\ISCC.exe"
call :tryiscc "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not defined ISCC goto :noinno
"%ISCC%" /Q installer.iss
if errorlevel 1 goto :failed
if not exist "installer\Learn-Pathway-Setup.exe" goto :failed
echo.
echo  ===========================================================================
echo    ALL DONE
echo    Installer : installer\Learn-Pathway-Setup.exe   (give this file to users)
echo    Program   : dist\Learn-Pathway\Learn-Pathway.exe  (runs without installing)
echo  ===========================================================================
start "" explorer "installer"
goto :end

:trylauncher
if defined PY goto :eof
py -%1-64 -c "import sys, tkinter" >nul 2>nul
if errorlevel 1 goto :eof
set "PY=py -%1-64"
goto :eof

:trypath
if defined PY goto :eof
if not exist "%~1" goto :eof
"%~1" -c "import struct, sys, tkinter; sys.exit(0 if struct.calcsize('P') == 8 and sys.version_info[:2] in ((3, 10), (3, 11), (3, 12)) else 1)" >nul 2>nul
if errorlevel 1 goto :eof
set PY="%~1"
goto :eof

:tryiscc
if defined ISCC goto :eof
if exist "%~1" set "ISCC=%~1"
goto :eof

:notextracted
echo  This file must be run from the unzipped Learn-Pathway folder.
echo  In File Explorer, right-click Learn-Pathway.zip, choose "Extract All...",
echo  open the extracted Learn-Pathway folder and double-click BUILD_WINDOWS_EXE.bat there.
goto :end

:nopython
echo.
echo  Python 3.11 (64-bit) is needed to BUILD the program - users of the finished
echo  installer do not need it.
echo  1. Download "Windows installer (64-bit)" for Python 3.11 from
echo     https://www.python.org/downloads/release/python-3119/
echo  2. In the installer, tick "Add python.exe to PATH", then click Install Now.
echo  3. Double-click BUILD_WINDOWS_EXE.bat again.
goto :end

:noinno
echo.
echo  The program was built: dist\Learn-Pathway\Learn-Pathway.exe
echo  Inno Setup was not found, so no installer was made. To make one:
echo  install Inno Setup from https://jrsoftware.org/isdl.php and run this file again.
start "" explorer "dist\Learn-Pathway"
goto :end

:failed
echo.
echo  ***************************************************************************
echo   The build stopped. Scroll up to the FIRST line containing "ERROR" or
echo   "Error" and send a screenshot of that part of this window.
echo  ***************************************************************************

:end
echo.
pause
endlocal
