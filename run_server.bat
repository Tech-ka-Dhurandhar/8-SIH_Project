@echo off
title Vishing Detection Engine Server
echo ===================================================
echo Starting Vishing Detection Backend...
echo ===================================================

:: Ensure execution from the script's directory
cd /d "%~dp0"

:: Check if virtual environment exists
if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment .venv not found!
    echo Please create it before starting.
    pause
    exit /b 1
)

:: Activate virtual environment
call .venv\Scripts\activate.bat

:: Launch Uvicorn server bound to all local interfaces
echo Starting Uvicorn on 0.0.0.0:8000...
uvicorn server:app --host 0.0.0.0 --port 8000 --reload

pause