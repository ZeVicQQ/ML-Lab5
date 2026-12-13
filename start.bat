@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================
echo   Running Lab 5 (CNN with Keras)
echo ============================================

rem TensorFlow 2.22 supports Python 3.10-3.14; pick the newest available
set "PYTHON_CMD="
for %%V in (3.14 3.13 3.12 3.11 3.10) do (
    if not defined PYTHON_CMD (
        py -%%V -c "import sys" >nul 2>nul
        if not errorlevel 1 set "PYTHON_CMD=py -%%V"
    )
)

if not defined PYTHON_CMD (
    python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)" >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=python"
)

if not defined PYTHON_CMD (
    echo [ERROR] Compatible Python 3.10-3.14 not found.
    pause
    exit /b 1
)

echo Using %PYTHON_CMD%

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment .venv ...
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create venv.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Existing .venv uses an unsupported Python version.
    echo Delete the .venv folder and run start.bat again.
    pause
    exit /b 1
)

echo Checking dependencies...
".venv\Scripts\python.exe" -c "import tensorflow, pandas, matplotlib, sklearn, PIL" >nul 2>nul
if errorlevel 1 (
    echo Installing dependencies from requirements.txt...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies. Check requirements.txt
        pause
        exit /b 1
    )
)

echo.
echo Note: on first run the Intel dataset (~352 MB) is downloaded
echo and unpacked automatically into the data folder.
echo.
echo Running lab5.py ...
".venv\Scripts\python.exe" lab5.py %*

echo.
echo Done. Check lab5_results folder.
pause
