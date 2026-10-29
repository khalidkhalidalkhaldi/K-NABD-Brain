@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ============================================================
echo    K-NABD Brain - Live Demo  (Ctrl+C to stop)
echo ============================================================
echo.
python -m experiments.demo_report
echo.
echo ============================================================
echo    Demo finished. Press any key to close this window.
echo ============================================================
pause >nul
