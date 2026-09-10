@echo off
setlocal

cd /d "%~dp0"

echo ==========================================================
echo Running WavLM Benchmark on Custom Data Set (In-Process GPU)
echo ==========================================================

..\.venv\Scripts\python test_custom.py --dir "DataSet\Custom data set" --in-process --csv results_custom.csv

pause
