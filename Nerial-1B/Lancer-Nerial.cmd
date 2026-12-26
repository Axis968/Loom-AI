@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not defined NERIAL_PYTHON set "NERIAL_PYTHON=%USERPROFILE%\loom-xpu-env\Scripts\python.exe"
if not exist "%NERIAL_PYTHON%" (
  echo Python introuvable. Consultez LISEZ-MOI.md dans Nerial-1B.
  pause
  exit /b 2
)
echo Demarrage local de Nerial. Le premier chargement peut prendre une minute.
"%NERIAL_PYTHON%" -E -B -X utf8 "%~dp0nerial_chat.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%
