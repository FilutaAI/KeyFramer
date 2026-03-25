@echo off
setlocal

cd /d "%~dp0"

if not exist "VENV\Scripts\activate.bat" (
    echo Virtual environment not found at VENV\Scripts\activate.bat
    echo Run install.bat first.
    exit /b 1
)

call "VENV\Scripts\activate.bat"
if errorlevel 1 exit /b %errorlevel%

python app.py
exit /b %errorlevel%