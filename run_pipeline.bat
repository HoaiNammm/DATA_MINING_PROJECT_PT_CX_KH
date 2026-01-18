@echo off
REM Run full pipeline with conda environment

echo =====================================================
echo   Running Full Pipeline with ptcamxuc environment
echo =====================================================
echo.

REM Activate conda and run
call conda activate ptcamxuc
if errorlevel 1 (
    echo ERROR: Could not activate conda environment 'ptcamxuc'
    echo Please run: conda activate ptcamxuc
    pause
    exit /b 1
)

REM Run pipeline
python scripts/run_all.py

echo.
echo =====================================================
echo   Pipeline Completed
echo =====================================================
pause
