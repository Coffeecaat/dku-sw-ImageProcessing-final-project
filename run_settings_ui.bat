@echo off
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" settings_ui.py
  goto end
)

where python >nul 2>nul
if %errorlevel%==0 (
  python settings_ui.py
  goto end
)

where py >nul 2>nul
if %errorlevel%==0 (
  py settings_ui.py
  goto end
)

echo Python was not found. Run setup.bat after installing Python 3.10 or newer.

:end
pause
