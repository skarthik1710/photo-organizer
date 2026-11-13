@echo off
title Photo Organizer App - Local Engine
cd /d "%~dp0"

if exist ".git" (
    git pull --ff-only origin main >nul 2>&1
)

python -c "import flask, cv2, PIL, webview" >nul 2>&1
if errorlevel 1 (
    echo Installing required Python packages from requirements.txt...
    pip install -r requirements.txt
)

where pythonw >nul 2>&1
if errorlevel 1 (
    start "" python app.py
) else (
    start "" pythonw app.py
)
exit /b 0
