@echo off
setlocal
call "%~dp0Lancer-Nerial-9B-Opti.cmd" --device cpu %*
exit /b %errorlevel%
