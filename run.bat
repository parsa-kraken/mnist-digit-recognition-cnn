@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Environment not found. Run setup.bat first.
    pause
    exit /b 1
)
echo ================================================
echo MNIST CNN - Main Menu
echo ================================================
echo 1. Train CNN model
echo 2. Evaluate trained model
echo 3. Predict a digit from an image
echo 4. Exit
echo.
set /p choice=Choose an option [1-4]: 
if "%choice%"=="1" goto train
if "%choice%"=="2" goto evaluate
if "%choice%"=="3" goto predict
if "%choice%"=="4" exit /b 0
echo Invalid option.
pause
exit /b 1
:train
.venv\Scripts\python.exe -m src.train
pause
exit /b %errorlevel%
:evaluate
.venv\Scripts\python.exe -m src.evaluate
pause
exit /b %errorlevel%
:predict
set /p imagePath=Enter full path to a digit image (PNG/JPG): 
.venv\Scripts\python.exe -m src.predict --image "%imagePath%"
pause
exit /b %errorlevel%
