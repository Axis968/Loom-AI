@echo off
setlocal
if not defined NERIAL_PYTHON set "NERIAL_PYTHON=%USERPROFILE%\loom-xpu-env\Scripts\python.exe"
if not exist "%NERIAL_PYTHON%" (
    echo Python introuvable. Definis NERIAL_PYTHON vers un environnement compatible.
    exit /b 1
)
if not exist "%~dp0Nerial-1B\nerial_chat_opti.py" (
    echo Lanceur experimental absent de Nerial-1B.
    exit /b 1
)
"%NERIAL_PYTHON%" -E -B -X utf8 "%~dp0Nerial-1B\nerial_chat_opti.py" --modele 9b --cache-prefixe %*
exit /b %errorlevel%
