@echo off
cd /d "%~dp0"
".venv-gpu\Scripts\python.exe" experiments\mvp_v4\service.py %*
if errorlevel 1 pause
