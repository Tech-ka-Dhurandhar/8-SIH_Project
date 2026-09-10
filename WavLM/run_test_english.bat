@echo off
setlocal

cd /d "%~dp0"

:: 1. Start WavLM server in a separate background window if not already running
start "WavLM Server" cmd /k "..\.venv\Scripts\activate && uvicorn WavLM:app --host 0.0.0.0 --port 8000 --reload"

:: Wait for model to load on GPU
echo Waiting 5 seconds for WavLM server to start...
timeout /t 5 /nobreak >nul

:: 2. Run English Dataset Benchmark
echo Running benchmark on English Dataset (UK & USA)...
..\.venv\Scripts\python test_file_english.py --csv results_english.csv

pause
