@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ========================================================================
echo        SIH 2026: Audio Deepfake & Sample Verification Suite
echo ========================================================================

:: If an audio file was dragged and dropped onto this .bat file
if not "%~1"=="" (
    echo.
    echo [INFO] Detected input audio: "%~1"
    echo Analyzing single audio file with WavLM...
    .venv\Scripts\python WavLM\check_new_samples.py --file "%~1" --details
    goto done
)

:: Interactive Menu
echo.
echo Select an option:
echo   [1] Check NEW sample audios (WavLM\DataSet\Custom data set 2) [Default]
echo   [2] Check NEW sample audios with DETAILED window breakdown (--details)
echo   [3] Check ORIGINAL custom dataset (WavLM\DataSet\Custom data set)
echo   [4] Run FULL Multi-Modal Check: Deepfake + Scam Intent Pipeline (--scam)
echo   [5] Check a specific audio file (Enter path)
echo.
set /p choice="Enter choice [1-5, default 1]: "

if "%choice%"=="" set choice=1
if "%choice%"=="1" (
    .venv\Scripts\python WavLM\check_new_samples.py
    goto done
)
if "%choice%"=="2" (
    .venv\Scripts\python WavLM\check_new_samples.py --details
    goto done
)
if "%choice%"=="3" (
    .venv\Scripts\python WavLM\check_new_samples.py --dir "WavLM\DataSet\Custom data set" --details
    goto done
)
if "%choice%"=="4" (
    .venv\Scripts\python WavLM\check_new_samples.py --scam --details
    goto done
)
if "%choice%"=="5" (
    set /p userfile="Enter audio file path: "
    .venv\Scripts\python WavLM\check_new_samples.py --file "!userfile!" --details
    goto done
)

.venv\Scripts\python WavLM\check_new_samples.py

:done
echo.
echo ========================================================================
echo Analysis finished. Results logged to WavLM\results_new_samples.csv
echo ========================================================================
pause
