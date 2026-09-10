@echo off
title Vishing Detection Engine — Master Launcher
echo ===================================================
echo   Vishing Detection Engine — Starting All Models
echo ===================================================
echo.

:: Ensure execution from the script's directory
cd /d "%~dp0"

:: Check if virtual environment exists
if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment .venv not found!
    echo Please create it first with:  python -m venv .venv
    pause
    exit /b 1
)

:: ───────────────────────────────────────────────
:: 1/3  WavLM Deepfake Detector  (port 8001)
:: ───────────────────────────────────────────────
echo [1/3] Starting WavLM Deepfake Detector on port 8001...
start "WavLM Deepfake Detector (port 8001)" cmd /k "cd /d "%~dp0" && call .venv\Scripts\activate.bat && uvicorn WavLM.WavLM:app --host 0.0.0.0 --port 8001"

:: Give WavLM a few seconds to load the model weights
echo      Waiting for WavLM model to initialize...
timeout /t 8 /nobreak >nul

:: ───────────────────────────────────────────────
:: 2/3  Main Server: Whisper + DistilBERT (port 8000)
:: ───────────────────────────────────────────────
echo [2/3] Starting Main Server (Whisper + DistilBERT) on port 8000...
start "Main Server — Whisper + DistilBERT (port 8000)" cmd /k "cd /d "%~dp0" && call .venv\Scripts\activate.bat && uvicorn server:app --host 0.0.0.0 --port 8000"

:: Give the main server time to load Whisper
echo      Waiting for Whisper model to initialize...
timeout /t 6 /nobreak >nul

:: ───────────────────────────────────────────────
:: 3/3  Cloudflare Tunnel (optional)
:: ───────────────────────────────────────────────
:: ───────────────────────────────────────────────
:: 3/3  Cloudflare Tunnel (always-on)
:: ───────────────────────────────────────────────
where cloudflared >nul 2>&1
if errorlevel 1 (
    echo [ERROR] cloudflared is not installed!
    echo Install with:  winget install Cloudflare.cloudflared
    echo Or download from: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
    pause
    exit /b 1
)

echo.
echo [3/3] Starting Cloudflare Tunnel (HTTP/2 mode)...
start "Cloudflare Tunnel" cmd /k "cloudflared tunnel --url http://127.0.0.1:8000 --protocol http2"

:: Wait for tunnel to establish
timeout /t 5 /nobreak >nul

echo.
echo ===================================================
echo   All 3 services are running:
echo.
echo   [Local]
echo     WavLM Deepfake Detector : http://localhost:8001
echo     Main Vishing Server     : http://localhost:8000
echo.
echo   [Public — check the Cloudflare Tunnel window]
echo     Look for: https://XXXXX.trycloudflare.com
echo     WebSocket: wss://XXXXX.trycloudflare.com/ws/stream
echo.
echo   Note: WavLM runs on localhost only (called
echo         internally by the main server).
echo ===================================================
pause
