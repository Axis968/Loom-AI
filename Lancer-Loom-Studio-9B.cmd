@echo off
setlocal
if not defined NERIAL_PYTHON set "NERIAL_PYTHON=%USERPROFILE%\loom-xpu-env\Scripts\python.exe"
"%NERIAL_PYTHON%" -E -B -X utf8 "%~dp0loom-studio\portable-9b\start.py" --port 0 %*
if errorlevel 1 pause
