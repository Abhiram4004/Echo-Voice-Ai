@echo off
title EchoVoice AI - Multilingual Speech-to-Speech Translation
echo ======================================================================
echo              Starting EchoVoice AI Server
echo   Multilingual Voice-Conditioned Speech Translation System
echo ======================================================================
echo.
echo Activating Python environment (.venv)...
call .venv\Scripts\activate.bat

echo Starting EchoVoice FastAPI Backend on port 8000...
start "EchoVoice AI Backend (Port 8000)" cmd /k "title EchoVoice Backend && .venv\Scripts\python -u -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000"

echo.
echo Waiting 3 seconds for server initialization...
timeout /t 3 /nobreak >nul

echo Opening EchoVoice AI Web Application...
start http://localhost:8000

echo.
echo ======================================================================
echo  EchoVoice AI is active at: http://localhost:8000
echo  Press any key in this window when you wish to close the launcher.
echo ======================================================================
pause
