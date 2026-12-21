@echo off
setlocal
cd /d "%~dp0"
set "server_python=.venv\Scripts\python.exe"
if not exist "%server_python%" set "server_python=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not exist "%server_python%" set "server_python=python"
echo Open http://127.0.0.1:8000 after the model loads. Press Ctrl+C here to stop.
"%server_python%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 pause
