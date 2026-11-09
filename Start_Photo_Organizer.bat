@echo off
title Photo Organizer App - Local Engine
cd /d "%~dp0"
echo ====================================================
echo   Starting Photo Organizer App...
echo ====================================================

python -c "import flask, cv2, PIL" 2>nul
if errorlevel 1 (
    echo Installing required Python packages from requirements.txt...
    pip install -r requirements.txt
)

python app.py
pause
