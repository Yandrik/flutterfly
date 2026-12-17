@echo off
setlocal
cd /d "%~dp0"
set "runner=%~dp0tools\diagnose_native_rendering.py"
py -3 -c "import sys; assert sys.version_info >= (3, 9)" >nul 2>&1
if not errorlevel 1 goto use_py
python.exe -c "import sys; assert sys.version_info >= (3, 9)" >nul 2>&1
if not errorlevel 1 goto use_python
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*" "%ProgramFiles%\Python3*" "%ProgramFiles(x86)%\Python3*") do call :probe_python "%%~D\python.exe"
if defined selected_python goto use_selected
echo Python 3.9 or newer was not found. Install or enable Python, then retry.
set "rc=1"
goto report
:use_py
py -3 "%runner%" %*
set "rc=%ERRORLEVEL%"
goto report
:use_python
python.exe "%runner%" %*
set "rc=%ERRORLEVEL%"
goto report
:use_selected
"%selected_python%" "%runner%" %*
set "rc=%ERRORLEVEL%"
goto report
:probe_python
if defined selected_python exit /b 0
"%~1" -c "import sys; assert sys.version_info >= (3, 9)" >nul 2>&1
if errorlevel 1 exit /b 0
set "selected_python=%~1"
exit /b 0
:report
if not "%rc%"=="0" (
  echo.
  echo FLUTTER diagnostics stopped with exit code %rc%. See the output folder above.
  pause
)
exit /b %rc%
