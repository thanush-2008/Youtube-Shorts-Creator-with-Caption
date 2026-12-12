@echo off
REM Local Shorts Maker - Windows launcher.
REM Activates the local virtual environment, starts the app, and keeps the
REM window open if the app exits with an error.

setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\activate.bat" (
    echo.
    echo Could not find venv\Scripts\activate.bat
    echo.
    echo Create the virtual environment first:
    echo   python -m venv venv
    echo   venv\Scripts\activate
    echo   pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

call "venv\Scripts\activate.bat"

python app.py
if errorlevel 1 (
    echo.
    echo The app exited with an error. See the message above.
    pause
)

endlocal
