@echo off
setlocal
cd /d "%~dp0"
set "MANDO_MODE=local"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
if exist ".venv-release\Scripts\python.exe" set "PYTHON=.venv-release\Scripts\python.exe"
echo MANDO local guide: http://127.0.0.1:8000
echo Keep this window open. Press Ctrl+C to stop.
"%PYTHON%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --limit-concurrency 16
if errorlevel 1 pause

