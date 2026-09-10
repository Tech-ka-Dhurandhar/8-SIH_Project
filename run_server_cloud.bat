@echo off
title Vishing Detection Engine - Cloud Server
echo ===================================================
echo Starting Vishing Detection Backend (Cloud Mode)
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

:: Check if cloudflared is available
where cloudflared >nul 2>&1
if errorlevel 1 (
    echo [ERROR] cloudflared is not installed!
    echo Install it with:  winget install Cloudflare.cloudflared
    echo Or download from: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
    pause
    exit /b 1
)

:: Activate virtual environment
call .venv\Scripts\activate.bat

echo.
echo [1/2] Starting Uvicorn server on 0.0.0.0:8000...
start "Uvicorn Server" cmd /c "call .venv\Scripts\activate.bat && uvicorn server:app --host 0.0.0.0 --port 8000"

:: Wait for server to be ready
echo Waiting for server to start...
timeout /t 4 /nobreak >nul

echo.
echo [2/2] Starting Cloudflare Tunnel...
echo ===================================================
echo IMPORTANT: Look for the line that says:
echo   https://XXXXX.trycloudflare.com
echo.
echo Your app WebSocket URL will be:
echo   wss://XXXXX.trycloudflare.com/ws/stream
echo ===================================================
echo.

cloudflared tunnel --url http://127.0.0.1:8000 --protocol http2

pause
