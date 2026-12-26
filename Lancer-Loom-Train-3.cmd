@echo off
setlocal
if not defined NERIAL_PYTHON set "NERIAL_PYTHON=%USERPROFILE%\loom-xpu-env\Scripts\python.exe"
"%NERIAL_PYTHON%" -I -B -X utf8 "%~dp0Loom-Train-3\app.py" %*
if errorlevel 1 pause
