@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\bootstrap.ps1" %* 2>&1
set "rc=%ERRORLEVEL%"
if not "%rc%"=="0" (
  echo.
  echo FLUTTER stopped with exit code %rc%. See the console and logs above.
  pause
)
exit /b %rc%
