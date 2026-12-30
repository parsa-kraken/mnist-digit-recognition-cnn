@echo off
setlocal
cd /d "%~dp0"
echo ================================================
echo MNIST CNN - Environment Setup
echo ================================================
where py >nul 2>nul
if %errorlevel%==0 (
    py -m venv .venv
) else (
    python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Could not create the virtual environment.
    echo Install 64-bit Python 3.10-3.14 and try again.
    pause
    exit /b 1
)
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto :error
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto :error
echo.
echo Setup completed. Run run.bat to train/evaluate the model.
pause
exit /b 0
:error
echo.
echo ERROR: Package installation failed. Check your internet connection and Python version.
pause
exit /b 1
