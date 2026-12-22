@echo off
setlocal
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -u "%~dp0scripts\launch_steam_ai.py" --keep-daemons %*
exit /b %ERRORLEVEL%
