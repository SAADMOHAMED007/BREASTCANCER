@echo off
setlocal
title NeuroBreast AI
cd /d "%~dp0" || goto failed
echo Starting NeuroBreast AI...
set "PYTHON_EXE=python"
if exist "%LocalAppData%\Programs\Python\Python313\python.exe" set "PYTHON_EXE=%LocalAppData%\Programs\Python\Python313\python.exe"
if exist "..\.venv\Scripts\python.exe" set "PYTHON_EXE=..\.venv\Scripts\python.exe"
"%PYTHON_EXE%" -B launch.py
if not errorlevel 1 exit /b 0
:failed
echo.
echo NeuroBreast AI could not start. See the error above.
echo To install missing packages, run the following from this folder
echo "%PYTHON_EXE%" -m pip install -r requirements.txt
pause
exit /b 1
